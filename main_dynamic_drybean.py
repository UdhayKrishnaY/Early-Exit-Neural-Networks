import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import pandas as pd
import time, os

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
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
# 2. LOAD DRY BEAN DATASET (CSV)
# =====================================================
DATA_PATH = "datasets/dry_bean.csv"
df = pd.read_csv(DATA_PATH)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

le = LabelEncoder()
y = le.fit_transform(y)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.long)
)
test_ds = TensorDataset(
    torch.tensor(X_test, dtype=torch.float32),
    torch.tensor(y_test, dtype=torch.long)
)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

INPUT_DIM = X.shape[1]
NUM_CLASSES = len(np.unique(y))

# =====================================================
# 3. DYNAMIC EARLY-EXIT MODEL (TABULAR)
# =====================================================
class DynamicDryBean(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Sequential(nn.Linear(INPUT_DIM, 64), nn.ReLU())
        self.exit1 = nn.Linear(64, NUM_CLASSES)

        self.fc2 = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
        self.exit2 = nn.Linear(32, NUM_CLASSES)

        self.final = nn.Linear(32, NUM_CLASSES)

    def forward(self, x, threshold=0.9, eval_mode=False):
        layers_used = 1

        h1 = self.fc1(x)
        o1 = self.exit1(h1)
        if eval_mode and torch.softmax(o1, 1).max().item() >= threshold:
            return o1, layers_used

        layers_used += 1
        h2 = self.fc2(h1)
        o2 = self.exit2(h2)
        if eval_mode and torch.softmax(o2, 1).max().item() >= threshold:
            return o2, layers_used

        layers_used += 1
        o3 = self.final(h2)
        return o3, layers_used

# =====================================================
# 4. TRAINING (10 EPOCHS — FAIR)
# =====================================================
model = DynamicDryBean().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 10
loss_curve = []

print("\nTraining Dynamic Dry Bean Model...")
start_train = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        h1 = model.fc1(x)
        o1 = model.exit1(h1)
        h2 = model.fc2(h1)
        o2 = model.exit2(h2)
        o3 = model.final(h2)

        loss = (
            0.2 * criterion(o1, y) +
            0.3 * criterion(o2, y) +
            criterion(o3, y)
        )

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    loss_curve.append(avg_loss)
    print(f"Epoch [{epoch+1}/10] | Avg Loss: {avg_loss:.4f}")

training_time = time.time() - start_train

# =====================================================
# 5. EVALUATION (LATENCY IS THE KEY)
# =====================================================
model.eval()
y_true, y_pred, exits, latencies = [], [], [], []
THRESHOLD = 0.9

with torch.no_grad():
    # warmup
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
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("\n===== DYNAMIC DRY BEAN RESULTS =====")
print(f"Accuracy        : {acc*100:.2f}%")
print(f"Macro F1        : {f1:.4f}")
print(f"Avg Layers Used : {avg_layers:.2f} / 3")
print(f"Layer Reduction : {reduction:.2f}%")
print(f"Cold Latency    : {cold_lat:.3f} ms")
print(f"Steady Latency  : {steady_lat:.3f} ms")
print(f"Training Time   : {training_time:.2f} s")

# =====================================================
# 6. CONFUSION MATRIX
# =====================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Dynamic Dry Bean – Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/dynamic_drybean_cm.png")
plt.close()

# =====================================================
# 7. EXIT DISTRIBUTION (COLORED PROPERLY)
# =====================================================
plt.figure(figsize=(6,4))
plt.bar(
    ["Exit-1", "Exit-2", "Final"],
    [exits.count(1), exits.count(2), exits.count(3)],
    color=["#2ecc71", "#f39c12", "#e74c3c"]
)
plt.title("Dynamic Dry Bean Exit Distribution")
plt.ylabel("Samples")
plt.tight_layout()
plt.savefig("plots/dynamic_drybean_exit.png")
plt.close()

# =====================================================
# 8. LOSS CURVE
# =====================================================
plt.figure(figsize=(6,4))
plt.plot(range(1, 11), loss_curve, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Dynamic Dry Bean Training Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/dynamic_drybean_loss.png")
plt.close()

# =====================================================
# 9. PDF REPORT (LATENCY INCLUDED)
# =====================================================
doc = SimpleDocTemplate("reports/Dynamic_DryBean_Report.pdf", pagesize=A4)
styles = getSampleStyleSheet()
content = []

content.append(Paragraph("<b>Dynamic Dry Bean Early-Exit Model</b>", styles["Title"]))
content.append(Spacer(1,12))

table = Table([
    ["Metric", "Value"],
    ["Accuracy", f"{acc*100:.2f}%"],
    ["Macro F1", f"{f1:.4f}"],
    ["Avg Layers Used", f"{avg_layers:.2f} / 3"],
    ["Layer Reduction", f"{reduction:.2f}%"],
    ["Trainable Params", f"{params:,}"],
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
content.append(Spacer(1,14))
content.append(Image("plots/dynamic_drybean_exit.png", 350, 220))
content.append(Spacer(1,10))
content.append(Image("plots/dynamic_drybean_loss.png", 350, 220))
content.append(Spacer(1,10))
content.append(Image("plots/dynamic_drybean_cm.png", 360, 300))

doc.build(content)

print("\n✅ Dynamic Dry Bean PDF generated (LATENCY + CM + COLORED EXITS)")