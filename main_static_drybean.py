import os
import time
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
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

BASE_DIR = os.getcwd()
DATA_PATH = os.path.join(BASE_DIR, "datasets", "dry_bean.csv")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# =====================================================
# 2. LOAD & PREPROCESS DATA
# =====================================================
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"]).values
y = df["Class"].values

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=128,
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=1,
    shuffle=False
)

num_features = X.shape[1]
num_classes = len(np.unique(y))

# =====================================================
# 3. STATIC MLP MODEL
# =====================================================
class StaticDryBeanMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

model = StaticDryBeanMLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 10
loss_curve = []

print("\nTraining Static Dry Bean Model...")
start_train = time.time()

# =====================================================
# 4. TRAINING
# =====================================================
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    batches = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    avg_loss = total_loss / batches
    loss_curve.append(avg_loss)
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Avg Loss: {avg_loss:.4f}")

training_time = time.time() - start_train

# =====================================================
# 5. EVALUATION + LATENCY
# =====================================================
model.eval()
y_true, y_pred, latencies = [], [], []

with torch.no_grad():
    # Warm-up
    for i, (x, _) in enumerate(test_loader):
        if i > 20:
            break
        _ = model(x.to(device))

    for x, y in test_loader:
        x = x.to(device)

        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(x)
        torch.cuda.synchronize()

        latencies.append((time.perf_counter() - start) * 1000)
        y_pred.append(out.argmax(1).item())
        y_true.append(y.item())

accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average="macro"
)

cold_latency = latencies[0]
steady_latency = np.mean(latencies[1:])
params = sum(p.numel() for p in model.parameters())

print("\n===== STATIC DRY BEAN RESULTS =====")
print(f"Accuracy        : {accuracy*100:.2f}%")
print(f"Macro F1        : {f1:.4f}")
print(f"Trainable Params: {params:,}")
print(f"Cold Latency    : {cold_latency:.3f} ms")
print(f"Steady Latency  : {steady_latency:.3f} ms")
print(f"Training Time   : {training_time:.2f} s")

# =====================================================
# 6. PLOTS
# =====================================================
# Loss curve
plt.figure(figsize=(6,4))
plt.plot(range(1, EPOCHS+1), loss_curve, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve (Dry Bean)")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "drybean_static_loss.png"))
plt.close()

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7,6))
sns.heatmap(
    cm, annot=True, fmt="d",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    cmap="Blues"
)
plt.title("Confusion Matrix (Dry Bean – Static)")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "drybean_static_cm.png"))
plt.close()

# =====================================================
# 7. PDF REPORT
# =====================================================
doc = SimpleDocTemplate(
    os.path.join(REPORT_DIR, "Static_DryBean_Report.pdf"),
    pagesize=A4
)

styles = getSampleStyleSheet()
content = []

content.append(Paragraph(
    "<b>Static Dry Bean Classification Report</b>",
    styles["Title"]
))
content.append(Spacer(1, 12))

table = Table([
    ["Metric", "Value"],
    ["Test Accuracy", f"{accuracy*100:.2f}%"],
    ["Macro Precision", f"{precision:.4f}"],
    ["Macro Recall", f"{recall:.4f}"],
    ["Macro F1-score", f"{f1:.4f}"],
    ["Trainable Parameters", f"{params:,}"],
    ["Cold Start Latency", f"{cold_latency:.3f} ms"],
    ["Steady State Latency", f"{steady_latency:.3f} ms"],
    ["Training Time", f"{training_time:.2f} s"],
    ["Hardware", "RTX 4060 Laptop GPU"]
])

table.setStyle(TableStyle([
    ("GRID",(0,0),(-1,-1),1,colors.black),
    ("BACKGROUND",(0,0),(-1,0),colors.lightgrey),
    ("ALIGN",(0,0),(-1,-1),"CENTER"),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold")
]))

content.append(table)
content.append(Spacer(1, 20))
content.append(Image(os.path.join(PLOT_DIR, "drybean_static_loss.png"), 360, 240))
content.append(Spacer(1, 12))
content.append(Image(os.path.join(PLOT_DIR, "drybean_static_cm.png"), 360, 260))

doc.build(content)

print("\n✅ Static Dry Bean PDF generated → reports/Static_DryBean_Report.pdf")