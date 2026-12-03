"""Report-ready tables (Markdown + LaTeX) from finished runs.

Usage: python scripts/summarize.py results/holdout_* results/bluraug_* --out results
Writes summary.md and summary.tex:
  1. seen vs unseen accuracy / F1 / AUC / recall per run (+ recall at the val-calibrated threshold)
  2. unseen ROC-AUC under each blur sigma (runs that have blur_eval.json)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import GEN_NAMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default="results")
a = ap.parse_args()

runs = []
for r in map(Path, a.runs):
    if (r / "metrics.json").exists():
        m = json.loads((r / "metrics.json").read_text())
        be = json.loads((r / "blur_eval.json").read_text()) if (r / "blur_eval.json").exists() else None
        runs.append((r, m, be))
runs.sort(key=lambda t: (t[1]["config"].get("train_blur_prob", 0) > 0,
                         len(t[1]["config"]["holdout"]), t[1]["config"]["holdout"]))


def name(m):
    h = sorted(m["config"]["holdout"])
    s = "SD family" if h == [1, 2, 3] else ", ".join(GEN_NAMES[g] for g in h)
    return s + (" (blur-aug)" if m["config"].get("train_blur_prob", 0) > 0 else "")


def pct(v):
    return f"{100 * v:.2f}"


hdr = ["Held out", "Seen Acc", "Seen F1", "Seen AUC", "Unseen Acc", "Unseen F1", "Unseen AUC",
       "Unseen Recall", "Unseen Recall (cal.)"]
rows = []
for r, m, _ in runs:
    cal = m.get("calibrated", {}).get("unseen", {}).get("recall", float("nan"))
    rows.append([name(m)] + [pct(m[g][k]) for g in ("seen", "unseen") for k in ("accuracy", "f1", "roc_auc")]
                + [pct(m["unseen"]["recall"]), pct(cal)])
base = [m for _, m, _ in runs if len(m["config"]["holdout"]) == 1 and not m["config"].get("train_blur_prob")]
if len(base) > 1:
    avg = lambda g, k: pct(np.mean([b[g][k] for b in base]))  # noqa: E731
    rows.append(["Average (single holdouts)"] + [avg(g, k) for g in ("seen", "unseen")
                                                 for k in ("accuracy", "f1", "roc_auc")]
                + [avg("unseen", "recall"),
                   pct(np.mean([b.get("calibrated", {}).get("unseen", {}).get("recall", np.nan) for b in base]))])

blur = [(r, m, be) for r, m, be in runs if be]
sig = blur[0][2]["sigmas"] if blur else []
bhdr = ["Held out"] + [f"σ={s:g}" for s in sig]
brows = [[name(m)] + [pct(be["by_sigma"][f"{s:g}"]["unseen"]["roc_auc"]) for s in sig] for _, m, be in blur]


def md(h, rs):
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(x) + " |" for x in rs])


def tex(h, rs, cap):
    lines = [r"\begin{table}[h]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{",
             r"\begin{tabular}{l|" + "c" * (len(h) - 1) + "}", r"\hline",
             " & ".join(x.replace("σ", r"$\sigma$") for x in h) + r" \\", r"\hline"]
    lines += [" & ".join(x) + r" \\" for x in rs]
    lines += [r"\hline", r"\end{tabular}}", rf"\caption{{{cap}}}", r"\end{table}"]
    return "\n".join(lines)


ARCH_NAMES = {"resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny"}
arch_name = ARCH_NAMES.get(runs[0][1]["config"].get("arch", "resnet50"), "Detector") if runs else "Detector"
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
md_txt = "## Seen vs unseen (%)\n\n" + md(hdr, rows)
tex_txt = tex(hdr, rows, f"{arch_name} seen vs.\\ unseen performance (\\%). Calibrated recall uses the "
              "threshold maximizing TPR$-$FPR on seen-generator validation data.")
if brows:
    md_txt += "\n\n## Unseen ROC-AUC under Gaussian blur (%)\n\n" + md(bhdr, brows)
    tex_txt += "\n\n" + tex(bhdr, brows, f"Unseen-generator ROC-AUC (\\%) of {arch_name} on Gaussian-blurred "
                            "test images; $\\sigma$ in pixels at $224\\times224$.")
(out / "summary.md").write_text(md_txt + "\n")
(out / "summary.tex").write_text(tex_txt + "\n")
print(md_txt)
print(f"\nwrote {out / 'summary.md'} and {out / 'summary.tex'}")
