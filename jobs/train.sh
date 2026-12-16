#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_jobs/CLIP_MERU/geometry/%x_%A.out

module load 2025
module load Python/3.12.3-GCCcore-13.3.0
source venv/bin/activate
export TOKENIZERS_PARALLELISM=false

python main.py "$@"