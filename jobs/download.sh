#!/bin/bash
#SBATCH --job-name=download
#SBATCH --partition=staging
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-27%4
#SBATCH --output=logs/data_jobs/%x_%A_%a.out

set -euo pipefail
BATCH=$(printf %02d "${SLURM_ARRAY_TASK_ID:-$1}")
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || shift

module load 2025 Python/3.12.3-GCCcore-13.3.0 2>/dev/null || true
source venv/bin/activate

export HF_XET_HIGH_PERFORMANCE=1
export HF_XET_CACHE=${HF_XET_CACHE:-/scratch-shared/$USER/hf_xet_cache}

python pipeline.py step=download batch=$BATCH "$@"
