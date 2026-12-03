"""H2: evaluate trained detectors on Gaussian-blurred test images.

Every model is trained on clean images and tested on the same stratified test subset at
several blur strengths. Blur is applied to the 224x224 model input (after resizing), so a
given sigma removes the same spatial frequencies for real and generated images regardless
of their original resolution. sigma = 0 is the clean baseline.

Each batch is loaded once and every (sigma, model) pair is evaluated on it, so evaluating
all runs together is much cheaper than one at a time.

    python blur_eval.py results/holdout_1 results/holdout_2 ... --out results/blur
Writes, per run: blur_eval.json, blur_predictions.npz. In --out: blur_eval.csv, blur_examples.png
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from data_cache import CachedSplit, gaussian_blur, make_loader, to_model_input
from main import GEN_NAMES, evaluate_groups, get_device, load_run_model

DEFAULT_SIGMAS = [0, 0.5, 1, 1.5, 2, 3, 4]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run dirs containing best.pt and metrics.json")
    p.add_argument("--sigmas", type=float, nargs="+", default=DEFAULT_SIGMAS)
    p.add_argument("--per-class", type=int, default=2000,
                   help="test images per class (real + each generator); 7500 = full test set")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default=os.environ.get("DEFACTIFY_CACHE", "cache"))
    p.add_argument("--out", default="results/blur")
    return p.parse_args()


def example_grid(test, sigmas, path, seed=0):
    """One real image and one image per generator, shown at each blur strength."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    rows = [(0, "Real (COCO)")] + [(k, v) for k, v in GEN_NAMES.items()]
    pos = [rng.choice(np.flatnonzero(test.g == gid)) for gid, _ in rows]
    imgs = torch.from_numpy(test.images(pos)).permute(0, 3, 1, 2).float() / 255
    fig, axs = plt.subplots(len(rows), len(sigmas), figsize=(1.6 * len(sigmas), 1.6 * len(rows)))
    for c, s in enumerate(sigmas):
        b = gaussian_blur(imgs, s).clamp(0, 1).permute(0, 2, 3, 1).numpy()
        for r, (_, name) in enumerate(rows):
            ax = axs[r, c]
            ax.imshow(b[r]); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"σ = {s:g}", fontsize=10)
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main():
    a = parse_args()
    device = get_device()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.runs]
    holdouts = [json.loads((r / "metrics.json").read_text())["config"]["holdout"] for r in runs]
    models = [load_run_model(r, device) for r in runs]

    test = CachedSplit(a.cache, "test").stratified(a.per_class, a.seed)
    print(f"{len(runs)} models x {len(a.sigmas)} sigmas on {len(test)} test images "
          f"({a.per_class}/class) device={device}", flush=True)
    example_grid(test, a.sigmas, out / "blur_examples.png", a.seed)

    probs = np.zeros((len(runs), len(a.sigmas), len(test)), dtype=np.float32)
    k, t0 = 0, time.time()
    for bi, (x, _, _) in enumerate(make_loader(test, a.batch_size, False, a.workers)):
        n = len(x)
        for si, s in enumerate(a.sigmas):
            xi = to_model_input(x, device, blur_sigma=s)
            for mi, m in enumerate(models):
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    probs[mi, si, k:k + n] = torch.sigmoid(m(xi).squeeze(1).float()).cpu().numpy()
        k += n
        if bi % 20 == 0:
            print(f"  {k}/{len(test)} ({time.time() - t0:.0f}s)", flush=True)

    labels, gens = test.y.astype(np.float32), test.g
    rows = []
    for mi, (r, h) in enumerate(zip(runs, holdouts)):
        res = {"sigmas": a.sigmas, "per_class": a.per_class, "holdout": h, "by_sigma": {}}
        for si, s in enumerate(a.sigmas):
            ev = evaluate_groups(probs[mi, si], labels, gens, h)
            res["by_sigma"][f"{s:g}"] = ev
            groups = {"overall": ev["overall"], "seen": ev["seen"], "unseen": ev["unseen"],
                      **ev["per_generator"]}
            for gname, mt in groups.items():
                rows.append({"run": r.name, "holdout": "-".join(map(str, h)), "sigma": s,
                             "group": gname, **{k2: v for k2, v in mt.items() if k2 != "held_out"}})
        (r / "blur_eval.json").write_text(json.dumps(res, indent=2))
        np.savez(r / "blur_predictions.npz", probs=probs[mi], labels=labels, gens=gens,
                 sigmas=np.array(a.sigmas))
        auc = [res["by_sigma"][f"{s:g}"]["unseen"]["roc_auc"] for s in a.sigmas]
        print(f"{r.name}: unseen AUC by sigma " + " ".join(f"{v:.3f}" for v in auc))

    with open(out / "blur_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out / 'blur_eval.csv'} and per-run blur_eval.json")


if __name__ == "__main__":
    main()
