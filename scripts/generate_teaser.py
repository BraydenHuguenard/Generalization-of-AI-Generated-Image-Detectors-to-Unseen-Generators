"""Generate a simple academic flowchart for the project teaser figure."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

BLUE = "#9DC3E6"
GOLD = "#F0C36E"
GRAY = "#D9E2E7"
GREEN = "#A9D3A8"
RED = "#E7B0AA"
BLACK = "#111111"


def box(ax, x, y, w, h, text, color, *, size=11, bold_first=False, lw=0.8):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color,
                           edgecolor="#AAB2B8", linewidth=lw, zorder=2))
    text_items = []
    if bold_first and ":" in text:
        first, rest = text.split(":", 1)
        text_items.append(ax.text(
            x + w / 2, y + h * 0.62, first + ":", ha="center", va="center",
            fontsize=size, fontweight="bold", family="DejaVu Serif", color=BLACK, zorder=3,
        ))
        text_items.append(ax.text(
            x + w / 2, y + h * 0.31, rest.strip(), ha="center", va="center",
            fontsize=size - 0.5, family="DejaVu Serif", color=BLACK, zorder=3,
        ))
    else:
        text_items.append(ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=size, family="DejaVu Serif", color=BLACK,
            linespacing=1.22, zorder=3,
        ))
    ax._fit_checks.append((x, y, w, h, text_items))


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.35, color=BLACK, shrinkA=0, shrinkB=0, zorder=5,
    ))


def line(ax, xs, ys):
    ax.plot(xs, ys, color=BLACK, linewidth=1.35, zorder=4)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8.8), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.8)
    ax.axis("off")
    ax._fit_checks = []

    box(ax, 3.80, 7.76, 4.40, 0.78,
        "Input Dataset:\nReal + AI-Generated Images", BLUE, size=12)
    arrow(ax, 6.00, 7.76, 6.00, 7.28)

    box(ax, 3.60, 6.48, 4.80, 0.80,
        "Leave-One-Generator-Out Split\n(repeat once per generator)", GOLD, size=11.5)

    line(ax, [6.00, 6.00], [6.48, 6.12])
    line(ax, [3.20, 9.00], [6.12, 6.12])
    arrow(ax, 3.20, 6.12, 3.20, 5.72)
    arrow(ax, 9.00, 6.12, 9.00, 5.72)

    box(ax, 1.05, 4.84, 4.30, 0.88,
        "Training + Validation:\nReal Images + 4 Seen Generators", GOLD, size=10.8, bold_first=True)
    box(ax, 6.85, 4.84, 4.30, 0.88,
        "Complete Test Set:\nReal Images + All 5 Generators", RED, size=10.8, bold_first=True)

    arrow(ax, 3.20, 4.84, 3.20, 4.48)
    line(ax, [3.20, 3.20], [4.48, 4.34])
    line(ax, [1.60, 6.20], [4.34, 4.34])
    arrow(ax, 1.60, 4.34, 1.60, 4.02)
    arrow(ax, 3.90, 4.34, 3.90, 4.02)
    arrow(ax, 6.20, 4.34, 6.20, 4.02)

    box(ax, 0.58, 3.24, 2.04, 0.78,
        "ResNet-50\n(CNN Baseline)", GRAY, size=10.5)
    box(ax, 2.88, 3.24, 2.04, 0.78,
        "ConvNeXt-Tiny\n(Modern CNN)", GRAY, size=10.5)
    box(ax, 5.18, 3.24, 2.04, 0.78,
        "ViT-Small/16\n(Transformer)", GRAY, size=10.5)

    line(ax, [1.60, 1.60], [3.24, 2.96])
    line(ax, [3.90, 3.90], [3.24, 2.96])
    line(ax, [6.20, 6.20], [3.24, 2.96])
    line(ax, [1.60, 6.20], [2.96, 2.96])
    arrow(ax, 3.90, 2.96, 3.90, 2.65)

    box(ax, 2.05, 1.88, 3.70, 0.77,
        "Trained Image Detectors\nOutput: Real or AI-Generated", GREEN, size=10.8)

    line(ax, [9.00, 9.00], [4.84, 2.27])
    arrow(ax, 9.00, 2.27, 8.75, 2.27)
    arrow(ax, 5.75, 2.27, 6.05, 2.27)
    box(ax, 6.05, 1.88, 2.70, 0.77,
        "Evaluate Complete Test Set\nSeen vs. Held-Out Generator", BLUE, size=9.8)

    arrow(ax, 7.40, 1.88, 7.40, 1.60)
    line(ax, [4.55, 9.55], [1.60, 1.60])
    arrow(ax, 4.55, 1.60, 4.55, 1.30)
    arrow(ax, 9.55, 1.60, 9.55, 1.30)

    box(ax, 2.90, 0.62, 3.30, 0.68,
        "Seen-Generator\nMetrics", GRAY, size=10.5)
    box(ax, 7.90, 0.62, 3.30, 0.68,
        "Unseen-Generator\nMetrics", GRAY, size=10.5)

    line(ax, [4.55, 4.55], [0.62, 0.47])
    line(ax, [9.55, 9.55], [0.62, 0.47])
    line(ax, [4.55, 9.55], [0.47, 0.47])
    arrow(ax, 7.05, 0.47, 7.05, 0.36)
    box(ax, 5.10, 0.02, 3.90, 0.34,
        "Measure the Generalization Gap", GREEN, size=10.8)

    # Programmatic fit check: every text label must remain inside its rectangle.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for x, y, w, h, text_items in ax._fit_checks:
        for item in text_items:
            bounds = item.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
            if (bounds.x0 < x + 0.04 or bounds.x1 > x + w - 0.04 or
                    bounds.y0 < y + 0.03 or bounds.y1 > y + h - 0.03):
                raise RuntimeError(f"Text does not fit in box: {item.get_text()!r}")

    png = OUT / "teaser_generalization_pipeline.png"
    pdf = OUT / "teaser_generalization_pipeline.pdf"
    svg = OUT / "teaser_generalization_pipeline.svg"
    fig.savefig(png, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(svg, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(png)
    print(pdf)
    print(svg)


if __name__ == "__main__":
    build()
