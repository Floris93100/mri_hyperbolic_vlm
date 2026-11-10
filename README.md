module load 2025
module load Python/3.12.3-GCCcore-13.3.0

python -m venv ./venv

source venv/bin/activate

pip install -e .

python scripts/data_inspection/inspect_preprocessing.py --batch 01 --n 30 --spine 15

d=$(sbatch --array=00 --parsable jobs/download.sh)
e=$(sbatch --array=00 --parsable --dependency=aftercorr:$d jobs/encode.sh)
sbatch --array=00 --dependency=aftercorr:$e jobs/cleanup.sh

sbatch --array=14 jobs/encode.sh data.n_studies=200.

Without Slurm: bash jobs/encode.sh 14 data.n_studies=200

sbatch jobs/qc.sh