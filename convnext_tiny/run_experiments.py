"""Run every experiment for the final report (ResNet-50 or ConvNeXt-Tiny), in priority order. Safe to re-run:
finished runs (metrics.json present) are skipped and unfinished ones resume from last.pt.

Groups:
  baseline  leave-one-generator-out, holdouts 1..5            (Experiments + H1 numbers)
  family    hold out SD 2.1 + SDXL + SD 3 together           (H3)
  bluraug   holdouts 1..5 trained with Gaussian-blur augment (H2 ablation)
  eval      blur robustness eval of every finished run       (H2) + plots + summary tables

    python run_experiments.py --results results --cache cache                 # everything
    python run_experiments.py --results R --cache C --only baseline family    # subset
    python run_experiments.py --arch convnext_tiny --results R/convnext_tiny --cache C   # other backbone

Give each backbone its own --results directory so run names (holdout_1, ...) do not collide.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

RUNS = {  # name -> (group, main.py args); dict order = priority order
    **{f"holdout_{g}": ("baseline", ["--holdout", str(g)]) for g in range(1, 6)},
    "holdout_1-2-3": ("family", ["--holdout", "1", "2", "3"]),
    **{f"bluraug_holdout_{g}": ("bluraug", ["--holdout", str(g), "--train-blur-prob", "0.5"])
       for g in range(1, 6)},
}


def sh(*cmd):
    print("\n$ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--arch", choices=["resnet50", "convnext_tiny"], default="resnet50")
    p.add_argument("--cache", default=os.environ.get("DEFACTIFY_CACHE", "cache"))
    p.add_argument("--only", nargs="+", default=["baseline", "family", "bluraug", "eval"],
                   help="groups and/or run names to do")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-eval", type=int, default=None)
    p.add_argument("--blur-per-class", type=int, default=2000)
    p.add_argument("--redo-blur-eval", action="store_true")
    a = p.parse_args()
    R = Path(a.results); R.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent

    sh(here / "data_cache.py", "--cache", a.cache)

    common = ["--arch", a.arch, "--epochs", a.epochs, "--batch-size", a.batch_size, "--workers", a.workers,
              "--cache", a.cache]
    if a.max_train:
        common += ["--max-train", a.max_train]
    if a.max_eval:
        common += ["--max-eval", a.max_eval]

    for name, (group, args) in RUNS.items():
        if group not in a.only and name not in a.only:
            continue
        out = R / name
        if (out / "metrics.json").exists():
            print(f"{name}: done, skipping")
            continue
        sh(here / "main.py", *args, *common, "--out", out)
        sh(here / "scripts/plot_training.py", out)
        sh(here / "scripts/plot_generators.py", out)

    done = [R / n for n in RUNS if (R / n / "metrics.json").exists()]
    if "eval" in a.only and done:
        todo = [d for d in done if a.redo_blur_eval or not (d / "blur_eval.json").exists()]
        if todo:
            sh(here / "blur_eval.py", *todo, "--cache", a.cache, "--out", R / "blur",
               "--per-class", a.blur_per_class, "--workers", a.workers)
        sh(here / "scripts/plot_blur.py", *done, "--out", R / "blur")
        base = [d for d in done if d.name.startswith("holdout_")]
        sh(here / "scripts/plot_compare.py", *base, "--out", R)
        sh(here / "scripts/summarize.py", *done, "--out", R)


if __name__ == "__main__":
    main()
