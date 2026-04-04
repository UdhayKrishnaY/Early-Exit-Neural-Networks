import os
import numpy as np
import matplotlib.pyplot as plt

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Table, Spacer, Image, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# =====================================================
# 1. DIRECTORIES
# =====================================================
BASE_DIR = os.getcwd()
PLOT_DIR = os.path.join(BASE_DIR, "plots")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# =====================================================
# 2. FINAL VERIFIED METRICS (UPDATED)
# =====================================================
static = {
    "accuracy": 92.47,
    "f1": 0.9359,
    "cold_lat": 0.119,
    "steady_lat": 0.149,
    "train_time": 1.31,
    "layers": 3.0
}

dynamic = {
    "accuracy": 92.32,
    "f1": 0.9350,
    "cold_lat": 0.228,
    "steady_lat": 0.148,
    "train_time": 2.67,
    "avg_layers": 1.45,
    "reduction": 51.77
}

# =====================================================
# 3. LOSS CURVES (FROM LOGS)
# =====================================================
static_loss = [
    0.9590, 0.2768, 0.2278, 0.2072, 0.1995,
    0.1968, 0.1927, 0.1978, 0.1918, 0.1868
]

dynamic_loss = [
    1.4338, 0.4608, 0.3526, 0.3322, 0.3166,
    0.3080, 0.3004, 0.2977, 0.2955, 0.2958
]

epochs = np.arange(1, 11)

# =====================================================
# 4. PLOTS
# =====================================================

# ---- Loss Curve ----
plt.figure(figsize=(6,4))
plt.plot(epochs, static_loss, label="Static", marker="o")
plt.plot(epochs, dynamic_loss, label="Dynamic", marker="s")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss Curve (Dry Bean)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "drybean_loss_curve.png"))
plt.close()

# ---- Latency Comparison ----
plt.figure(figsize=(6,4))
labels = ["Cold Latency", "Steady Latency"]
static_lat = [static["cold_lat"], static["steady_lat"]]
dynamic_lat = [dynamic["cold_lat"], dynamic["steady_lat"]]

x = np.arange(len(labels))
width = 0.35

plt.bar(x - width/2, static_lat, width, label="Static")
plt.bar(x + width/2, dynamic_lat, width, label="Dynamic")

plt.xticks(x, labels)
plt.ylabel("Latency (ms)")
plt.title("Latency Comparison (Dry Bean)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "drybean_latency_compare.png"))
plt.close()

# =====================================================
# 5. FINAL PDF REPORT
# =====================================================
pdf_path = os.path.join(REPORT_DIR, "DryBean_Final_Analysis.pdf")
doc = SimpleDocTemplate(pdf_path, pagesize=A4)
styles = getSampleStyleSheet()
content = []

content.append(Paragraph(
    "<b>Final Comparative Analysis: Static vs Dynamic Dry Bean Model</b>",
    styles["Title"]
))
content.append(Spacer(1, 12))

table_data = [
    ["Metric", "Static", "Dynamic", "Impact"],
    ["Accuracy (%)",
     f"{static['accuracy']}",
     f"{dynamic['accuracy']}",
     f"{dynamic['accuracy'] - static['accuracy']:.2f}%"],
    ["Macro F1",
     f"{static['f1']}",
     f"{dynamic['f1']}",
     f"{dynamic['f1'] - static['f1']:.4f}"],
    ["Cold Latency (ms)",
     f"{static['cold_lat']}",
     f"{dynamic['cold_lat']}",
     f"+{dynamic['cold_lat'] - static['cold_lat']:.3f}"],
    ["Steady Latency (ms)",
     f"{static['steady_lat']}",
     f"{dynamic['steady_lat']}",
     f"{dynamic['steady_lat'] - static['steady_lat']:.3f}"],
    ["Avg Layers Used",
     "3.0",
     f"{dynamic['avg_layers']}",
     f"-{dynamic['reduction']}% compute"],
    ["Training Time (s)",
     f"{static['train_time']}",
     f"{dynamic['train_time']}",
     f"+{dynamic['train_time'] - static['train_time']:.2f}s"]
]

table = Table(table_data, colWidths=[150, 90, 90, 120])
table.setStyle(TableStyle([
    ("GRID", (0,0), (-1,-1), 1, colors.black),
    ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
    ("ALIGN", (0,0), (-1,-1), "CENTER"),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold")
]))

content.append(table)
content.append(Spacer(1, 18))

content.append(Image(os.path.join(PLOT_DIR, "drybean_loss_curve.png"), 360, 240))
content.append(Spacer(1, 10))
content.append(Image(os.path.join(PLOT_DIR, "drybean_latency_compare.png"), 360, 240))

content.append(Spacer(1, 14))
content.append(Paragraph(
    """
    <b>Conclusion.</b><br/>
    The Dynamic Early-Exit Dry Bean model maintains classification performance
    (−0.15% accuracy) while reducing executed depth by <b>51.77%</b>.
    Although cold-start latency increases due to exit evaluation overhead,
    steady-state latency matches the static baseline, validating early-exit
    inference as a viable conditional-computation strategy for structured
    data under latency-constrained settings.
    """,
    styles["BodyText"]
))

doc.build(content)

print(f"\n✅ UPDATED FINAL DRY BEAN ANALYSIS PDF SAVED:\n{pdf_path}")