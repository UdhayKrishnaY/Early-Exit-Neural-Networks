import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# -----------------------------------------------------
# Setup
# -----------------------------------------------------
os.makedirs("plots", exist_ok=True)
os.makedirs("reports", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------------------------------
# Dataset
# -----------------------------------------------------
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./datasets", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="./datasets", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)

# -----------------------------------------------------
# Dynamic MNIST Model (STATIC-ALIGNED)
# -----------------------------------------------------
class DynamicMNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.exit1 = nn.Linear(32 * 14 * 14, 10)
        self.exit2 = nn.Linear(64 * 7 * 7, 10)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x, threshold=0.85):
        layers_used = 0

        x1 = self.features[0:3](x)
        layers_used += 1
        out1 = self.exit1(x1.view(x1.size(0), -1))
        conf1 = torch.softmax(out1, dim=1).max(dim=1)[0]

        if conf1.item() >= threshold:
            return out1, layers_used, 1

        x2 = self.features[3:6](x1)
        layers_used += 1
        out2 = self.exit2(x2.view(x2.size(0), -1))
        conf2 = torch.softmax(out2, dim=1).max(dim=1)[0]

        if conf2.item() >= threshold:
            return out2, layers_used, 2

        out_final = self.classifier(x2)
        layers_used += 1
        return out_final, layers_used, 3

# -----------------------------------------------------
# Load static weights
# -----------------------------------------------------
model = DynamicMNISTCNN().to(device)
model.load_state_dict(
    torch.load("static_mnist_weights.pth", map_location=device),
    strict=False
)
print("Static backbone loaded.")

# -----------------------------------------------------
# TRAIN EXIT HEADS (WITH TIME MEASUREMENT)
# -----------------------------------------------------
for p in model.features.parameters():
    p.requires_grad = False
for p in model.classifier.parameters():
    p.requires_grad = False

optimizer = optim.Adam(
    list(model.exit1.parameters()) + list(model.exit2.parameters()),
    lr=0.001
)
criterion = nn.CrossEntropyLoss()

EPOCHS = 5
print("\nTraining early-exit heads...")

start_train = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        x1 = model.features[0:3](x)
        out1 = model.exit1(x1.view(x1.size(0), -1))
        loss1 = criterion(out1, y)

        x2 = model.features[3:6](x1)
        out2 = model.exit2(x2.view(x2.size(0), -1))
        loss2 = criterion(out2, y)

        loss = loss1 + loss2
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Exit Loss: {total_loss/len(train_loader):.4f}")

training_time = time.time() - start_train
print(f"Early-exit Training Time: {training_time:.2f} s")

# -----------------------------------------------------
# Dynamic Evaluation
# -----------------------------------------------------
model.eval()

y_true, y_pred = [], []
layers_used_list = []
exit_counts = {1: 0, 2: 0, 3: 0}
latencies = []

dummy = torch.randn(1,1,28,28).to(device)
for _ in range(20):
    _ = model(dummy)

torch.cuda.synchronize()
start = time.perf_counter()
_ = model(dummy)
torch.cuda.synchronize()
cold_latency = (time.perf_counter() - start) * 1000

for x, y in test_loader:
    x = x.to(device)

    torch.cuda.synchronize()
    start = time.perf_counter()
    out, layers, exit_id = model(x)
    torch.cuda.synchronize()

    latencies.append((time.perf_counter() - start) * 1000)
    y_true.append(y.item())
    y_pred.append(out.argmax(dim=1).item())
    layers_used_list.append(layers)
    exit_counts[exit_id] += 1

# -----------------------------------------------------
# Metrics
# -----------------------------------------------------
acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="macro")
rec  = recall_score(y_true, y_pred, average="macro")
f1   = f1_score(y_true, y_pred, average="macro")

avg_layers = np.mean(layers_used_list)
layer_reduction = (1 - avg_layers / 3) * 100
steady_latency = np.mean(latencies)

print("\nDynamic MNIST Results")
print(f"Accuracy: {acc*100:.2f}%")
print(f"Avg Layers Used: {avg_layers:.2f}/3")
print(f"Layer Reduction: {layer_reduction:.2f}%")

# -----------------------------------------------------
# Confusion Matrix
# -----------------------------------------------------
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Dynamic MNIST Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/dynamic_mnist_cm.png")
plt.close()

plt.bar(["Exit 1", "Exit 2", "Final"], exit_counts.values())
plt.title("Dynamic Exit Distribution")
plt.ylabel("Samples")
plt.tight_layout()
plt.savefig("plots/dynamic_exit_distribution.png")
plt.close()

# -----------------------------------------------------
# PDF Report
# -----------------------------------------------------
doc = SimpleDocTemplate("reports/Dynamic_MNIST_Report.pdf", pagesize=A4)
styles = getSampleStyleSheet()
content = []

content.append(Paragraph(
    "<b>Dynamic MNIST Early-Exit CNN (Trained Exits)</b>",
    styles["Title"]
))
content.append(Spacer(1,12))

table = Table([
    ["Metric", "Value"],
    ["Accuracy", f"{acc*100:.2f}%"],
    ["Macro Precision", f"{prec:.4f}"],
    ["Macro Recall", f"{rec:.4f}"],
    ["Macro F1-score", f"{f1:.4f}"],
    ["Avg Layers Executed", f"{avg_layers:.2f} / 3"],
    ["Layer Reduction", f"{layer_reduction:.2f}%"],
    ["Cold Start Latency (ms)", f"{cold_latency:.3f}"],
    ["Steady State Latency (ms)", f"{steady_latency:.3f}"],
    ["Training Time (s)", f"{training_time:.2f}"],
    ["Hardware", "RTX 4060 Laptop GPU"]
])

table.setStyle(TableStyle([
    ("GRID",(0,0),(-1,-1),1,colors.black),
    ("BACKGROUND",(0,0),(-1,0),colors.lightgrey)
]))

content.append(table)
content.append(Spacer(1,12))
content.append(Image("plots/dynamic_mnist_cm.png", 300, 250))
content.append(Spacer(1,12))
content.append(Image("plots/dynamic_exit_distribution.png", 300, 250))

doc.build(content)

print("\nDynamic MNIST PDF report generated.")