import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from torchtext.datasets import AG_NEWS
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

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

NUM_CLASSES = 4
MAX_LEN = 200
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3

# =====================================================
# 2. DATA PIPELINE
# =====================================================
tokenizer = get_tokenizer("basic_english")

def yield_tokens(data_iter):
    for label, text in data_iter:
        yield tokenizer(text)

train_iter_for_vocab = AG_NEWS(split="train")

vocab = build_vocab_from_iterator(
    yield_tokens(train_iter_for_vocab),
    specials=["<pad>", "<unk>"]
)
vocab.set_default_index(vocab["<unk>"])

PAD_IDX = vocab["<pad>"]

def encode(text):
    return torch.tensor(
        vocab(tokenizer(text))[:MAX_LEN],
        dtype=torch.long
    )

def collate_fn(batch):
    labels, texts = [], []
    for label, text in batch:
        labels.append(label - 1)
        texts.append(encode(text))

    texts = pad_sequence(texts, batch_first=True, padding_value=PAD_IDX)
    return texts.to(device), torch.tensor(labels).to(device)

train_loader = DataLoader(
    AG_NEWS(split="train"),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    AG_NEWS(split="test"),
    batch_size=1,  # batch=1 for latency
    shuffle=False,
    collate_fn=collate_fn
)

# =====================================================
# 3. MODEL (MASKED MEAN LSTM)
# =====================================================
class StaticAGNewsModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=PAD_IDX
        )
        self.encoder = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )
        self.classifier = nn.Linear(hidden_dim * 2, NUM_CLASSES)

    def forward(self, x):
        emb = self.embedding(x)              # [B, T, E]
        out, _ = self.encoder(emb)           # [B, T, 2H]

        mask = (x != PAD_IDX).unsqueeze(-1)
        out = out * mask

        summed = out.sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        pooled = summed / lengths

        return self.classifier(pooled)

model = StaticAGNewsModel(len(vocab)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

print("Model initialized.")

# =====================================================
# 4. TRAINING (FIXED LOSS LOGGING)
# =====================================================
start_train = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    batches = 0

    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    avg_loss = total_loss / batches
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Avg Loss: {avg_loss:.4f}")

training_time = time.time() - start_train
print(f"\nTraining Time: {training_time:.2f}s")

# =====================================================
# 5. EVALUATION + LATENCY
# =====================================================
model.eval()
y_true, y_pred = [], []
latencies = []

with torch.no_grad():
    for x, y in test_loader:
        torch.cuda.synchronize()
        start = time.perf_counter()

        out = model(x)
        pred = out.argmax(1)

        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)

        y_true.append(y.item())
        y_pred.append(pred.item())

accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average="macro"
)

cold_latency = latencies[0]
steady_latency = np.mean(latencies[1:])

params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("\n===== STATIC AG NEWS RESULTS =====")
print(f"Accuracy        : {accuracy:.4f}")
print(f"Precision (avg) : {precision:.4f}")
print(f"Recall (avg)    : {recall:.4f}")
print(f"F1-score (avg)  : {f1:.4f}")
print(f"Trainable Params: {params:,}")
print(f"Cold Latency    : {cold_latency:.3f} ms")
print(f"Steady Latency  : {steady_latency:.3f} ms")

# =====================================================
# 6. CONFUSION MATRIX
# =====================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Static AG News Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/static_agnews_cm.png")
plt.close()

# =====================================================
# 7. PDF REPORT
# =====================================================
doc = SimpleDocTemplate(
    "reports/Static_AG_NEWS_Report.pdf",
    pagesize=A4
)

styles = getSampleStyleSheet()
content = []

content.append(Paragraph(
    "<b>Static AG News Text Classification Report</b>",
    styles["Title"]
))
content.append(Spacer(1, 12))

table = Table([
    ["Metric", "Value"],
    ["Accuracy", f"{accuracy*100:.2f}%"],
    ["Macro Precision", f"{precision:.4f}"],
    ["Macro Recall", f"{recall:.4f}"],
    ["Macro F1", f"{f1:.4f}"],
    ["Trainable Parameters", f"{params:,}"],
    ["Cold Start Latency (ms)", f"{cold_latency:.3f}"],
    ["Steady State Latency (ms)", f"{steady_latency:.3f}"],
    ["Training Time (s)", f"{training_time:.2f}"],
    ["Hardware", "RTX 4060 Laptop GPU"]
], colWidths=[200, 200])

table.setStyle(TableStyle([
    ("GRID", (0,0), (-1,-1), 1, colors.black),
    ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
    ("ALIGN", (0,0), (-1,-1), "CENTER"),
]))

content.append(table)
content.append(Spacer(1, 20))
content.append(Image("plots/static_agnews_cm.png", width=350, height=280))

doc.build(content)

print("\n✔ Static AG News PDF generated → reports/Static_AG_NEWS_Report.pdf")
