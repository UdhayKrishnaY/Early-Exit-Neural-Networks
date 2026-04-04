import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import time, os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support

from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer, Image, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# =====================================================
# 1. SETUP
# =====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("plots", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("weights", exist_ok=True)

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
# 2. MODEL (Identical Backbone to Dynamic)
# =====================================================
class UpgradedStaticCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(256, 10)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x.view(x.size(0), -1))

# =====================================================
# 3. TRAINING (The "Fair" 10 Epochs)
# =====================================================
EPOCHS = 10
model = UpgradedStaticCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.002)

# OneCycleLR helps hit peak accuracy in fewer epochs
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.002, 
                                          steps_per_epoch=len(train_loader), 
                                          epochs=EPOCHS)

epoch_losses = []
start_train_time = time.time()

print(f"\nTraining Static Baseline for {EPOCHS} Epochs...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    epoch_losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f}")

training_time = time.time() - start_train_time
torch.save(model.state_dict(), "weights/static_cifar_weights.pth")

# =====================================================
# 4. EVALUATION & METRICS
# =====================================================
model.eval()
y_true, y_pred, latencies = [], [], []

with torch.no_grad():
    dummy = torch.randn(1, 3, 32, 32).to(device)
    for _ in range(50): _ = model(dummy) # Warm-up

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
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
steady_latency = np.mean(latencies[1:])
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# =====================================================
# 5. VISUALS & PDF
# =====================================================
# Loss Curve
plt.figure(figsize=(6,4))
plt.plot(range(1, EPOCHS+1), epoch_losses, marker='o', color='blue', label='Training Loss')
plt.title("Static CIFAR-10 Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("plots/static_cifar_loss.png")

# Confusion Matrix
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=False, cmap="Blues")
plt.title("Static CIFAR-10 Confusion Matrix")
plt.savefig("plots/static_cifar_cm.png")

# Generate PDF
doc = SimpleDocTemplate("reports/Static_CIFAR10_Report.pdf", pagesize=A4)
styles = getSampleStyleSheet()
content = [Paragraph("<b>Static CIFAR-10 CNN – Baseline Report (10 Epochs)</b>", styles["Title"]), Spacer(1,12)]

table_data = [
    ["Metric", "Value"],
    ["Test Accuracy", f"{accuracy*100:.2f}%"],
    ["Macro Precision", f"{precision:.4f}"],
    ["Macro Recall", f"{recall:.4f}"],
    ["Macro F1-score", f"{f1:.4f}"],
    ["Trainable Parameters", f"{params:,}"],
    ["Steady State Latency", f"{steady_latency:.3f} ms"],
    ["Training Time", f"{training_time:.2f} s"],
    ["Hardware", "RTX 4060 Laptop GPU"],
]

t = Table(table_data, colWidths=[180, 180])
t.setStyle(TableStyle([('GRID', (0,0), (-1,-1), 1, colors.black), ('BACKGROUND', (0,0), (-1,0), colors.lightgrey), ('ALIGN', (0,0), (-1,-1), 'CENTER')]))

content.extend([t, Spacer(1,20), Image("plots/static_cifar_loss.png", 300, 200), Spacer(1,20), Image("plots/static_cifar_cm.png", 350, 280)])
doc.build(content)

print("\nFinal 10-Epoch Static Report Generated.")