# Setup & Running: ResNet-50 experiments

## Environment
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Image cache (once per machine / Colab session)
Defactify (~7.5 GB, 42k train / 9k val / 45k test, 7.5k test images per class) downloads from
Hugging Face. `data_cache.py` decodes and resizes every image to 224×224 **once** and stores them as
a uint8 memmap (~14.5 GB), so training is GPU-bound instead of JPEG-decode-bound. The pixels are
bit-identical to the milestone pipeline (`Resize((224, 224))` on the PIL image). Flip, blur and
normalization run on the GPU.
```bash
python data_cache.py --cache cache        # main.py also builds it automatically if missing
```
Labels: `Label_A` = real/AI, `Label_B` = generator (0 real, 1 SD 2.1, 2 SDXL, 3 SD 3, 4 DALL-E 3, 5 Midjourney v6).

## 2. Run everything
```bash
python run_experiments.py --results results --cache cache                      # all groups
python run_experiments.py --results results --cache cache --only baseline eval  # subset
```
| Group | Runs | Purpose |
|---|---|---|
| `baseline` | `holdout_1` … `holdout_5` | leave-one-generator-out baseline |
| `family` | `holdout_1-2-3` | **H3**: hold out the whole Stable Diffusion family |
| `bluraug` | `bluraug_holdout_1` … `_5` | **H2 ablation**: train with Gaussian-blur augmentation (p=0.5, σ~U(0,3)) |
| `eval` | — | **H2**: blur robustness of every finished run + all plots + summary tables |

Re-running is always safe: runs with `metrics.json` are skipped, and an interrupted run resumes
from `last.pt` (saved every epoch).

Single runs: `python main.py --holdout 4 --out results/holdout_4` (see `python main.py -h`).
Smoke test: `python main.py --holdout 5 --max-train 2000 --max-eval 1000 --epochs 1`.

## Outputs
Per run (`results/<run>/`): `metrics.json` (overall / seen / unseen / per-generator / gap, plus
`calibrated`, the same metrics at a threshold chosen on seen-generator validation data), `history.json`,
`best.pt` (selected on seen-val AUC), `predictions.npz`, `val_predictions.npz`, training/ROC/confusion plots,
and after `eval`: `blur_eval.json`, `blur_predictions.npz`.

Across runs: `results/summary.md` / `summary.tex` (report tables), `results/comparison_roc_auc.png`,
`results/blur/blur_{roc_auc,recall,tnr}.png`, `results/blur/blur_examples.png`, `results/blur/blur_eval.csv`.

**Blur evaluation details:** test subset of 2000 images per class (`--blur-per-class`, same images
for every model), σ ∈ {0, 0.5, 1, 1.5, 2, 3, 4} pixels applied to the 224×224 model input,
kernel radius ⌈3σ⌉ and reflect padding. The checkpoint for any run directory with `best.pt` and
`metrics.json` can be evaluated, including the milestone runs:
`python blur_eval.py results/holdout_1 ... --out results/blur`.

## Google Colab (free T4)
Open https://colab.research.google.com/github/BraydenHuguenard/Generalization-of-AI-Generated-Image-Detectors-to-Unseen-Generators/blob/main/colab.ipynb,
set Runtime → T4 GPU, choose `GROUPS` in the settings cell, and Run all. Results go to
`MyDrive/dl_results_final/`. The cache is on local disk, so it is rebuilt each session (~20 min).
Plan for two sessions: `["baseline", "family", "eval"]`, then `["bluraug", "eval"]`.
Colab only sees what's pushed to GitHub, so push local changes first.

## PACE (ICE)
```bash
# once, on a login node
python -m venv ~/scratch/dl-venv && source ~/scratch/dl-venv/bin/activate && pip install -r requirements.txt
# every time
mkdir -p logs && sbatch pace/resnet.sbatch
sbatch --export=ALL,EXPS="baseline family eval" pace/resnet.sbatch   # subset
tail -f logs/resnet-<jobid>.out
```
HF download and cache live in `~/scratch`. Results land in `results/` in the repo.
