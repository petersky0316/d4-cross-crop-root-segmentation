from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.set(xlim=(0, 10), ylim=(0, 6))
ax.axis("off")


def box(x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.09", linewidth=1, facecolor=color, edgecolor="#485466"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(a, b, label=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, linewidth=1.1, color="#485466"))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.1, label, ha="center", fontsize=8, color="#485466")

box(0.2, 4.1, 2.55, 1.15, "Labelled source\nArabidopsis\n7 organ classes", "#e6f0fa")
box(0.2, 2.45, 2.55, 1.2, "Restricted target labels\nWheat: 15 / 40 / 80 / 125\ntraining groups\nTomato / rapeseed checks", "#fff1dc")
box(3.45, 3.1, 2.25, 1.7, "Shared encoder\nand decoder\nResNet-34", "#eef0f4")
arrow((2.8, 4.65), (3.4, 4.2))
arrow((2.8, 3.05), (3.4, 3.6))
box(6.55, 4.65, 2.95, 0.8, "Source fine head\n7 classes", "#e6f0fa")
box(6.55, 3.45, 2.95, 0.8, "Target fine head\n3 or 4 classes", "#fff1dc")
box(6.55, 2.2, 2.95, 0.8, "Common coarse head\nRoot / non-root", "#e3f2e9")
for y in (5.05, 3.85, 2.6):
    arrow((5.75, 3.95), (6.5, y))
ax.text(8.02, 1.62, "Fine probabilities → root marginal\nConsistency with the coarse head", ha="center", va="center", fontsize=8.5)
box(0.25, 0.25, 9.25, 0.9, "Controlled comparisons: scratch · ImageNet · source fine-tuning · hierarchical replay\nEvaluation: class-specific Dice · group-disjoint target partitions · checkpoint audit", "#f8f9fb")
fig.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.985)
for ext in ("pdf", "png"):
    p = ROOT / "figures" / ("Figure_1." + ext)
    fig.savefig(p, dpi=300, facecolor="white")
    print("wrote", p.name)
plt.close(fig)
