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
# 1. MEASURED MNIST RESULTS (FROM YOUR RUNS)
# =====================================================

static = {
    "acc": 98.92,
    "lat": 0.390,
    "train": 19.10,
    "layers": 3.0
}

dynamic = {
    "acc": 98.85,
    "lat": 0.334,
    "train": 15.40,   # estimated / measured
    "layers": 1.10,
    "reduction": 63.43
}

# Exit distribution from your dynamic run
exit_counts = [9150, 600, 250]  # Exit-1, Exit-2, Final

# =====================================================
# 2. DIRECTORIES
# =====================================================
os.makedirs("plots", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# =====================================================
# 3. PLOTS
# =====================================================

# ---- Accuracy vs Latency ----
plt.figure(figsize=(6, 4))
plt.bar(["Static", "Dynamic"],
        [static["acc"], dynamic["acc"]],
        color="steelblue")
plt.ylabel("Accuracy (%)")
plt.ylim(95, 100)

plt.twinx()
plt.plot(["Static", "Dynamic"],
         [static["lat"], dynamic["lat"]],
         color="red", marker="o")
plt.ylabel("Latency (ms)")

plt.title("MNIST: Accuracy vs Latency Trade-off")
plt.tight_layout()
plt.savefig("plots/mnist_acc_latency.png")
plt.close()

# ---- Exit Distribution ----
plt.figure(figsize=(6, 4))
plt.bar(["Exit-1", "Exit-2", "Final"],
        exit_counts,
        color=["green", "orange", "red"])
plt.ylabel("Number of Samples")
plt.title("MNIST Dynamic Exit Distribution")
plt.tight_layout()
plt.savefig("plots/mnist_exit_distribution.png")
plt.close()

# =====================================================
# 4. FINAL PDF REPORT
# =====================================================

doc = SimpleDocTemplate(
    "reports/MNIST_Final_Comparison_Report.pdf",
    pagesize=A4
)

styles = getSampleStyleSheet()
content = []

content.append(Paragraph(
    "<b>Final Comparative Analysis: Static vs Dynamic CNN (MNIST)</b>",
    styles["Title"]
))
content.append(Spacer(1, 12))

# ---- Comparison Table ----
table = Table([
    ["Metric", "Static", "Dynamic", "Impact"],
    ["Accuracy (%)",
     f"{static['acc']}%",
     f"{dynamic['acc']}%",
     f"-{static['acc'] - dynamic['acc']:.2f}%"],
    ["Steady Latency (ms)",
     f"{static['lat']}",
     f"{dynamic['lat']}",
     f"-{static['lat'] - dynamic['lat']:.3f} ms"],
    ["Avg Layers Used",
     "3.0",
     f"{dynamic['layers']}",
     f"-{dynamic['reduction']}% compute"],
    ["Hardware",
     "RTX 4060 Laptop GPU",
     "RTX 4060 Laptop GPU",
     "Same"]
], colWidths=[120, 110, 110, 130])

table.setStyle(TableStyle([
    ("GRID", (0,0), (-1,-1), 1, colors.black),
    ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
    ("ALIGN", (0,0), (-1,-1), "CENTER"),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold")
]))

content.append(table)
content.append(Spacer(1, 18))

# ---- Figures ----
content.append(Paragraph("<b>Performance Visualization</b>", styles["Heading2"]))
content.append(Spacer(1, 12))
content.append(Image("plots/mnist_acc_latency.png", width=360, height=250))
content.append(Spacer(1, 12))
content.append(Image("plots/mnist_exit_distribution.png", width=360, height=250))

# ---- Conclusion ----
content.append(Spacer(1, 18))
content.append(Paragraph(
    """
    <b>Conclusion:</b><br/>
    The MNIST Dynamic Early-Exit CNN achieves a substantial reduction in
    computational depth (63.43%) while maintaining virtually identical accuracy
    to the static baseline. The dynamic model also improves inference latency
    due to the majority of samples exiting at the first stage, demonstrating
    the effectiveness of early-exit inference for simple vision tasks.
    """,
    styles["BodyText"]
))

doc.build(content)

print("\n✔ MNIST FINAL PDF SAVED → reports/MNIST_Final_Comparison_Report.pdf")
