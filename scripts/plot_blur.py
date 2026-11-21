"""Plot H2 blur-robustness curves from blur_eval.json files.

One panel per held-out generator set (+ a mean panel over single-generator holdouts).
Color = seen vs unseen generators; line style = training variant
(solid = baseline, dashed = trained with blur augmentation).

Usage: python scripts/plot_blur.py results/holdout_* results/bluraug_* --out results/blur
Writes blur_<metric>.png for roc_auc, recall (AI caught at thr 0.5) and tnr (real kept real).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import GEN_NAMES  # noqa: E402

COLORS = {"seen": "#2a78d6", "unseen": "#eb6834"}
STYLES = {"baseline": "-", "blur-aug": "--"}
LABELS = {"roc_auc": "ROC-AUC", "recall": "Recall on AI images (thr 0.5)",
          "tnr": "Real images classified real (thr 0.5)", "accuracy": "Accuracy (thr 0.5)"}

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--metrics", nargs="+", default=["roc_auc", "recall", "tnr"])
ap.add_argument("--out", default="results/blur")
a = ap.parse_args()

# panel key = held-out tuple; within a panel, one entry per training variant
panels = defaultdict(dict)
for r in map(Path, a.runs):
    if not (r / "blur_eval.json").exists():
        print(f"skip {r}: no blur_eval.json"); continue
    be = json.loads((r / "blur_eval.json").read_text())
    cfg = json.loads((r / "metrics.json").read_text())["config"]
    variant = "blur-aug" if cfg.get("train_blur_prob", 0) > 0 else "baseline"
    panels[tuple(sorted(be["holdout"]))][variant] = be
if not panels:
    sys.exit("no runs with blur_eval.json")


def title(h):
    if tuple(h) == (1, 2, 3):
        return "Held out: SD family"
    return "Held out: " + ", ".join(GEN_NAMES[g] for g in h)


def curve(be, group, metric):
    s = np.array(be["sigmas"], dtype=float)
    return s, np.array([be["by_sigma"][f"{x:g}"][group][metric] for x in s])


keys = sorted(panels, key=lambda h: (len(h), h))
singles = [h for h in keys if len(h) == 1]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

for metric in a.metrics:
    n = len(keys) + (1 if len(singles) > 1 else 0)
    cols = min(n, 4); rows_ = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows_, cols, figsize=(3.3 * cols, 2.9 * rows_), squeeze=False,
                            sharex=True, sharey=True)
    axs = axs.ravel()
    for ax, h in zip(axs, keys):
        for variant, be in sorted(panels[h].items()):
            for grp in ("seen", "unseen"):
                s, y = curve(be, grp, metric)
                ax.plot(s, y, STYLES[variant], color=COLORS[grp], lw=2, marker="o", ms=4,
                        label=f"{grp} · {variant}")
        ax.set_title(title(h), fontsize=10)
    if len(singles) > 1:  # mean over leave-one-generator-out runs
        ax = axs[len(keys)]
        for variant in STYLES:
            bes = [panels[h][variant] for h in singles if variant in panels[h]]
            if len(bes) < 2:
                continue
            for grp in ("seen", "unseen"):
                s = curve(bes[0], grp, metric)[0]
                y = np.mean([curve(b, grp, metric)[1] for b in bes], 0)
                ax.plot(s, y, STYLES[variant], color=COLORS[grp], lw=2, marker="o", ms=4,
                        label=f"{grp} · {variant}")
        ax.set_title(f"Mean of {len(singles)} single holdouts", fontsize=10)
    for ax in axs[n:]:
        ax.axis("off")
    for ax in axs[:n]:
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        lo = min([0.4] + [l.get_ydata().min() for l in ax.get_lines()]) if metric == "roc_auc" else 0
        ax.set_ylim(max(0, lo - 0.03), 1.02)
        if metric == "roc_auc":
            ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    for ax in axs[(rows_ - 1) * cols: n]:
        ax.set_xlabel("Gaussian blur σ (px at 224×224)")
    for r_ in range(rows_):
        axs[r_ * cols].set_ylabel(LABELS.get(metric, metric))
    leg = {}
    for ax in axs[:n]:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            leg.setdefault(lb, hd)
    labels, handles = list(leg), list(leg.values())
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / f"blur_{metric}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / f'blur_{metric}.png'}")
