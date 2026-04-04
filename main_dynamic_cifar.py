import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import time, os

from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer, Image, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# =====================================================
# 1. SETUP & DEVICE
# =====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

os.makedirs("plots", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# =====================================================
# 2. DATA (Optimized for CIFAR-10)
# =====================================================
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

train_loader = DataLoader(datasets.CIFAR10("./datasets", train=True, download=True, transform=transform_train), batch_size=128, shuffle=True)
test_loader = DataLoader(datasets.CIFAR10("./datasets", train=False, download=True, transform=transform_test), batch_size=1, shuffle=False)

# =====================================================
# 3. HIGH-PERFORMANCE DYNAMIC MODEL
# =====================================================
class DynamicCIFARCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Block 1: Input 32x32 -> 16x16
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.exit1_pool = nn.AdaptiveAvgPool2d(2) 
        self.exit1 = nn.Linear(64 * 2 * 2, 10)

        # Block 2: 16x16 -> 8x8
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.exit2_pool = nn.AdaptiveAvgPool2d(2)
        self.exit2 = nn.Linear(128 * 2 * 2, 10)

        # Block 3: 8x8 -> 1x1 (Global Avg Pool)
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.final = nn.Linear(256, 10)

        # Kaiming Normal Initialization for fast convergence
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)

    def forward(self, x, eval_mode=False, threshold=0.85):
        x1 = self.block1(x)
        out1 = self.exit1(self.exit1_pool(x1).view(x1.size(0), -1))
        if eval_mode and torch.softmax(out1, 1).max().item() >= threshold:
            return out1, 1

        x2 = self.block2(x1)
        out2 = self.exit2(self.exit2_pool(x2).view(x2.size(0), -1))
        if eval_mode and torch.softmax(out2, 1).max().item() >= threshold:
            return out2, 2

        x3 = self.block3(x2)
        out3 = self.final(x3.view(x3.size(0), -1))
        return out3, 3

# =====================================================
# 4. TRAINING (STAGE 1)
# =====================================================
model = DynamicCIFARCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

EPOCHS = 10 
start_train_time = time.time()

print(f"\nStarting Joint Training for {EPOCHS} Epochs...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        # Extract features for joint loss calculation
        x1 = model.block1(x)
        o1 = model.exit1(model.exit1_pool(x1).view(x1.size(0), -1))
        x2 = model.block2(x1)
        o2 = model.exit2(model.exit2_pool(x2).view(x2.size(0), -1))
        x3 = model.block3(x2)
        o3 = model.final(x3.view(x3.size(0), -1))

        # Weighted Loss
        loss = 0.2*criterion(o1, y) + 0.3*criterion(o2, y) + 1.0*criterion(o3, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    scheduler.step()
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Avg Loss: {running_loss/len(train_loader):.4f}")

training_time = time.time() - start_train_time

# =====================================================
# 5. HARDWARE-AWARE EVALUATION (STAGE 2)
# =====================================================
model.eval()
y_true, y_pred, layers_list, latencies = [], [], [], []
THRESHOLD = 0.85

print("\nRunning Inference Profiling...")
with torch.no_grad():
    # Warm-up (Standard practice for GPU profiling)
    for i, (x, y) in enumerate(test_loader):
        if i > 50: break
        _ = model(x.to(device), eval_mode=True)

    # Measurement Loop
    for x, y in test_loader:
        x = x.to(device)
        torch.cuda.synchronize()
        start_ts = time.perf_counter()
        
        out, level = model(x, eval_mode=True, threshold=THRESHOLD)
        
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start_ts) * 1000)
        
        y_pred.append(out.argmax(1).item())
        y_true.append(y.item())
        layers_list.append(level)

# Metric Calculations
accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
cold_latency = latencies[0]
steady_latency = np.mean(latencies[1:])
avg_layers = np.mean(layers_list)
reduction = (1 - avg_layers/3) * 100
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n===== RESULTS =====")
print(f"Accuracy: {accuracy*100:.2f}% | F1: {f1:.4f}")
print(f"Latency: Cold {cold_latency:.3f}ms | Steady {steady_latency:.3f}ms")
print(f"Efficiency: {reduction:.2f}% Layer Reduction")

# =====================================================
# 6. PLOTS & PDF REPORT
# =====================================================
# Plot Exit Distribution
plt.figure(figsize=(6,4))
plt.bar(["Exit 1", "Exit 2", "Final"], [layers_list.count(1), layers_list.count(2), layers_list.count(3)], color=['#4CAF50', '#FF9800', '#F44336'])
plt.title("Sample Distribution Across Exits")
plt.ylabel("Count")
plt.savefig("plots/dynamic_cifar_dist.png")

# Plot Confusion Matrix
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("CIFAR-10 Confusion Matrix")
plt.savefig("plots/dynamic_cifar_cm.png")

# Generate PDF
doc = SimpleDocTemplate("reports/Dynamic_CIFAR10_Report.pdf", pagesize=A4)
styles = getSampleStyleSheet()
content = [Paragraph("<b>Dynamic CIFAR-10 Early-Exit CNN Report</b>", styles["Title"]), Spacer(1,12)]

table_data = [
    ["Metric", "Value"],
    ["Test Accuracy", f"{accuracy*100:.2f}%"],
    ["Macro Precision", f"{precision:.4f}"],
    ["Macro Recall", f"{recall:.4f}"],
    ["Macro F1-score", f"{f1:.4f}"],
    ["Trainable Parameters", f"{params:,}"],
    ["Avg Layers Executed", f"{avg_layers:.2f} / 3"],
    ["Layer Reduction (%)", f"{reduction:.2f}%"],
    ["Cold Start Latency", f"{cold_latency:.3f} ms"],
    ["Steady State Latency", f"{steady_latency:.3f} ms"],
    ["Training Time", f"{training_time:.2f} s"],
    ["Hardware", "RTX 4060 Laptop GPU"],
]

t = Table(table_data, colWidths=[180, 180])
t.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 1, colors.black),
    ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
    ('ALIGN', (0,0), (-1,-1), 'CENTER')
]))

content.extend([t, Spacer(1,20), Image("plots/dynamic_cifar_dist.png", 300, 200), Spacer(1,20), Image("plots/dynamic_cifar_cm.png", 350, 280)])
doc.build(content)

print("\nFinal PDF Report Generated.")