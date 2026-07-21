"""Generate the original PC-EHOA method overview figure."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def box(axis, xy, width, height, title, body, color):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=color, edgecolor="#1e3a5f", linewidth=1.4,
    )
    axis.add_patch(patch)
    axis.text(x + width / 2, y + height * 0.70, title, ha="center", va="center", fontsize=12, weight="bold")
    axis.text(x + width / 2, y + height * 0.34, body, ha="center", va="center", fontsize=9.5, linespacing=1.25)


def arrow(axis, start, end, label=""):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=1.5, color="#334155"))
    if label:
        axis.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.025, label, ha="center", fontsize=8.5, color="#475569")


def main():
    figure, axis = plt.subplots(figsize=(12, 6.3))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    box(axis, (0.04, 0.61), 0.20, 0.23, "Chaotic population", "Tent-map positions\nand binary masks", "#dbeafe")
    box(axis, (0.31, 0.61), 0.24, 0.23, "Perturbation-risk fitness", "Clean + Gaussian noise\n+ missing-at-random views\n$\\mu_{BA}-\\rho\\sigma_{BA}$", "#dcfce7")
    box(axis, (0.64, 0.61), 0.29, 0.23, "Elite Bernoulli model", "Feature-wise selection frequency\n$\\pi_j$ among elite masks", "#fef3c7")
    box(axis, (0.16, 0.17), 0.28, 0.23, "Entropy-gated guidance", "Confidence $1-H_2(\\pi_j)$\nGuidance and repair vanish\nwhen elites disagree", "#ede9fe")
    box(axis, (0.57, 0.17), 0.28, 0.23, "Stable archive decoding", "EMA consensus mask preferred\nonly inside a 0.003\nnear-optimal fitness band", "#fee2e2")
    arrow(axis, (0.24, 0.72), (0.31, 0.72), "evaluate")
    arrow(axis, (0.55, 0.72), (0.64, 0.72), "rank")
    arrow(axis, (0.78, 0.61), (0.42, 0.40), "agreement")
    arrow(axis, (0.44, 0.28), (0.57, 0.28), "iterate")
    arrow(axis, (0.16, 0.28), (0.09, 0.61), "feedback")
    axis.text(0.5, 0.94, "PC-EHOA: risk-aware search with uncertainty-selective consensus", ha="center", fontsize=17, weight="bold", color="#0f172a")
    axis.text(0.5, 0.055, "The untouched outer hold-out set is used only after subset selection.", ha="center", fontsize=10.5, color="#475569")
    figure.tight_layout()
    target = Path("paper/figures/method_overview.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
