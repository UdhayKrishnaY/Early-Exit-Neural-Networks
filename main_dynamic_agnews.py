import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchtext.datasets import AG_NEWS
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

import numpy as np
import time, os
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer, Image, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# =====================================================
# 1. SETUP
# =====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

os.makedirs("plots", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# =====================================================
# 2. DATASET + VOCAB
# =====================================================
tokenizer = get_tokenizer("basic_english")

def yield_tokens(data_iter):
    for _, text in data_iter:
        yield tokenizer(text)

train_iter = AG_NEWS(split="train")
vocab = build_vocab_from_iterator(
    yield_tokens(train_iter),
    specials=["<pad>", "<unk>"],
    max_tokens=20000
)
vocab.set_default_index(vocab["<unk>"])

MAX_LEN = 200

def collate_batch(batch):
    texts, labels = [], []
    for label, text in batch:
        tokens = vocab(tokenizer(text))[:MAX_LEN]
        tokens += [0] * (MAX_LEN - len(tokens))
        texts.append(tokens)
        labels.append(label - 1)
    return torch.tensor(texts), torch.tensor(labels)

train_loader = DataLoader(
    AG_NEWS(split="train"),
    batch_size=64,
    shuffle=True,
    collate_fn=collate_batch
)

test_loader = DataLoader(
    AG_NEWS(split="test"),
    batch_size=1,
    shuffle=False,
    collate_fn=collate_batch
)

# =====================================================
# 3. DYNAMIC EARLY-EXIT MODEL
# =====================================================
class DynamicAGNews(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)

        self.lstm1 = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(256, 128, batch_first=True, bidirectional=True)

        self.exit_embed = nn.Linear(128, 4)
        self.exit_lstm1 = nn.Linear(256, 4)
        self.exit_final = nn.Linear(256, 4)

    def forward(self, x, threshold=0.9, eval_mode=False):
        layers_used = 1

        emb = self.embedding(x)
        out1 = self.exit_embed(emb.mean(1))
        if eval_mode and torch.softmax(out1, 1).max().item() >= threshold:
            return out1, layers_used

        layers_used += 1
        h1, _ = self.lstm1(emb)
        out2 = self.exit_lstm1(h1.mean(1))
        if eval_mode and torch.softmax(out2, 1).max().item() >= threshold:
            return out2, layers_used

        layers_used += 1
        h2, _ = self.lstm2(h1)
        out3 = self.exit_final(h2.mean(1))

        return out3, layers_used

# =====================================================
# 4. TRAINING (10 EPOCHS)
# =====================================================
model = DynamicAGNews(len(vocab)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 10
print("\nTraining Dynamic AG News...")
start_train = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    batches = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        emb = model.embedding(x)
        o1 = model.exit_embed(emb.mean(1))
        h1, _ = model.lstm1(emb)
        o2 = model.exit_lstm1(h1.mean(1))
        h2, _ = model.lstm2(h1)
        o3 = model.exit_final(h2.mean(1))

        loss = 0.2*criterion(o1, y) + 0.3*criterion(o2, y) + criterion(o3, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    print(f"Epoch [{epoch+1}/10] | Avg Loss: {total_loss/batches:.4f}")

training_time = time.time() - start_train

# =====================================================
# 5. EVALUATION
# =====================================================
model.eval()
y_true, y_pred, exits, latencies = [], [], [], []
THRESHOLD = 0.9

with torch.no_grad():
    for i, (x, _) in enumerate(test_loader):
        if i > 20:
            break
        _ = model(x.to(device), eval_mode=True)

    for x, y in test_loader:
        x = x.to(device)

        torch.cuda.synchronize()
        start = time.perf_counter()
        out, lvl = model(x, threshold=THRESHOLD, eval_mode=True)
        torch.cuda.synchronize()

        latencies.append((time.perf_counter() - start) * 1000)
        y_pred.append(out.argmax(1).item())
        y_true.append(y.item())
        exits.append(lvl)

acc = accuracy_score(y_true, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")

avg_layers = np.mean(exits)
reduction = (1 - avg_layers / 3) * 100
cold_lat = latencies[0]
steady_lat = np.mean(latencies[1:])

# =====================================================
# 6. CONFUSION MATRIX (ADDED)
# =====================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["World", "Sports", "Business", "Sci/Tech"],
    yticklabels=["World", "Sports", "Business", "Sci/Tech"]
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Dynamic AG News – Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/dynamic_agnews_cm.png")
plt.close()

# =====================================================
# 7. EXIT DISTRIBUTION
# =====================================================
plt.figure(figsize=(6,4))
plt.bar(
    ["Exit-1", "Exit-2", "Final"],
    [exits.count(1), exits.count(2), exits.count(3)],
    color=["#2ecc71", "#f39c12", "#e74c3c"]
)
plt.title("Dynamic AG News Exit Distribution")
plt.ylabel("Samples")
plt.tight_layout()
plt.savefig("plots/dynamic_agnews_exit.png")
plt.close()

# =====================================================
# 8. PDF REPORT (CM ADDED)
# =====================================================
doc = SimpleDocTemplate("reports/Dynamic_AGNEWS_Report.pdf", pagesize=A4)
styles = getSampleStyleSheet()
content = []

content.append(Paragraph("<b>Dynamic AG News Early-Exit Model</b>", styles["Title"]))
content.append(Spacer(1,12))

table = Table([
    ["Metric", "Value"],
    ["Accuracy", f"{acc*100:.2f}%"],
    ["Macro F1", f"{f1:.4f}"],
    ["Avg Layers Used", f"{avg_layers:.2f} / 3"],
    ["Layer Reduction", f"{reduction:.2f}%"],
    ["Cold Latency (ms)", f"{cold_lat:.3f}"],
    ["Steady Latency (ms)", f"{steady_lat:.3f}"],
    ["Training Time (s)", f"{training_time:.2f}"],
    ["Hardware", "RTX 4060 Laptop GPU"]
])

table.setStyle(TableStyle([
    ("GRID",(0,0),(-1,-1),1,colors.black),
    ("BACKGROUND",(0,0),(-1,0),colors.lightgrey),
    ("ALIGN",(0,0),(-1,-1),"CENTER")
]))

content.append(table)
content.append(Spacer(1,16))
content.append(Image("plots/dynamic_agnews_exit.png", 360, 240))
content.append(Spacer(1,12))
content.append(Image("plots/dynamic_agnews_cm.png", 360, 300))

doc.build(content)

print("\n✅ Dynamic AG News PDF generated (CONFUSION MATRIX ADDED)")