#!/bin/bash
#SBATCH --job-name=encode
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=4:00:00
#SBATCH --array=0-27
#SBATCH --output=logs/data_jobs/%x_%A_%a.out

set -euo pipefail
BATCH=$(printf %02d "${SLURM_ARRAY_TASK_ID:-$1}")
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || shift

module load 2025 Python/3.12.3-GCCcore-13.3.0 2>/dev/null || true
source venv/bin/activate

python pipeline.py step=encode batch=$BATCH "$@"
