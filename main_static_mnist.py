import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer, Image, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# -------------------------------
# Folders
# -------------------------------
os.makedirs("plots", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------------------
# Dataset
# -------------------------------
transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./datasets", train=True, download=True, transform=transform
)
test_data = datasets.MNIST(
    root="./datasets", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=1, shuffle=False)

# -------------------------------
# Static CNN Model
# -------------------------------
class StaticMNISTCNN(nn.Module):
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
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# -------------------------------
# Model Init
# -------------------------------
model = StaticMNISTCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
print("Model initialized.")

# ===============================
# TRAINING
# ===============================
EPOCHS = 5
start_train = time.perf_counter()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {running_loss/len(train_loader):.4f}")

training_time = time.perf_counter() - start_train
print(f"\nTraining Time: {training_time:.2f} seconds")

# ===============================
# TEST ACCURACY
# ===============================
model.eval()
correct, total = 0, 0

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

test_accuracy = correct / total
print(f"Test Accuracy: {test_accuracy*100:.2f}%")

# ===============================
# SAVE STATIC WEIGHTS (CRITICAL)
# ===============================
torch.save(model.state_dict(), "static_mnist_weights.pth")
print("Static MNIST weights saved.")

# ===============================
# LATENCY MEASUREMENT (GPU)
# ===============================
dummy_input, _ = next(iter(test_loader))
dummy_input = dummy_input.to(device)

# Warm-up
for _ in range(20):
    _ = model(dummy_input)

# Cold start
torch.cuda.synchronize()
start = time.perf_counter()
_ = model(dummy_input)
torch.cuda.synchronize()
cold_latency = (time.perf_counter() - start) * 1000

# Steady state
latencies = []
for _ in range(200):
    torch.cuda.synchronize()
    start = time.perf_counter()
    _ = model(dummy_input)
    torch.cuda.synchronize()
    latencies.append((time.perf_counter() - start) * 1000)

steady_latency = np.mean(latencies)

print("\nLatency Results (batch=1):")
print(f"Cold Start Latency  : {cold_latency:.3f} ms")
print(f"Steady State Latency: {steady_latency:.3f} ms")

# ===============================
# CONFUSION MATRIX
# ===============================
y_true, y_pred = [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        y_pred.append(model(x).argmax(dim=1).cpu().item())
        y_true.append(y.item())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Static MNIST Confusion Matrix")
plt.savefig("plots/static_mnist_cm.png")
plt.close()

# ===============================
# PDF REPORT
# ===============================
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

doc = SimpleDocTemplate("reports/Static_MNIST_Report.pdf", pagesize=A4)
styles = getSampleStyleSheet()
content = []

content.append(Paragraph("<b>Static MNIST CNN – Baseline Report</b>", styles["Title"]))
content.append(Spacer(1, 12))

table = Table([
    ["Metric", "Value"],
    ["Test Accuracy", f"{test_accuracy*100:.2f}%"],
    ["Trainable Parameters", f"{params:,}"],
    ["Cold Start Latency (ms)", f"{cold_latency:.3f}"],
    ["Steady State Latency (ms)", f"{steady_latency:.3f}"],
    ["Training Time (s)", f"{training_time:.2f}"],
    ["Hardware", "RTX 4060 Laptop GPU"],
])

table.setStyle(TableStyle([
    ("GRID",(0,0),(-1,-1),1,colors.black),
    ("BACKGROUND",(0,0),(-1,0),colors.lightgrey),
]))

content.append(table)
content.append(Spacer(1,12))
content.append(Image("plots/static_mnist_cm.png", 300, 250))
doc.build(content)

print("\nStatic MNIST PDF report generated.")
