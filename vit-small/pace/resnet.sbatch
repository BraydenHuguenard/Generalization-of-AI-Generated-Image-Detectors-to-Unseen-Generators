#!/bin/bash
# All ResNet-50 experiments on PACE (ICE). From the repo root:
#   mkdir -p logs && sbatch pace/resnet.sbatch
#   sbatch --export=ALL,EXPS="baseline family eval" pace/resnet.sbatch   # subset
# Re-submitting is safe: finished runs are skipped, unfinished ones resume from last.pt.
# Watch progress: tail -f logs/resnet-<jobid>.out
#SBATCH -J resnet
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1                 # any GPU; e.g. --gres=gpu:V100:1 or gpu:A100:1 to pin a type
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3 2>/dev/null || true
# one-time setup (on a login node):  python -m venv ~/scratch/dl-venv && source ~/scratch/dl-venv/bin/activate && pip install -r requirements.txt
source "${VENV:-$HOME/scratch/dl-venv}/bin/activate"

# keep the 7.5 GB download and the 14.5 GB cache in scratch, not the small home quota
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_home}"
CACHE="${CACHE:-$HOME/scratch/defactify_cache}"
RESULTS="${RESULTS:-results}"
EXPS="${EXPS:-baseline family bluraug eval}"

nvidia-smi
python run_experiments.py --results "$RESULTS" --cache "$CACHE" --only $EXPS \
    --workers 6 --epochs 5 --batch-size 64
