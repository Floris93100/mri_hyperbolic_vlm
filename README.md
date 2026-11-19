job files only used for specifying logs output directory and GPU, all can be run with python pipeline.py or python main.py 

```

module load 2025
module load Python/3.12.3-GCCcore-13.3.0

python -m venv ./venv

source venv/bin/activate

pip install -e .

python scripts/data_viewing/inspect_preprocessing.py --batch 01 --n 30 --spine 15

python scripts/data_viewing/inspect_preprocessing.py --batch 00 --uids "PEIC2HVIZN"

d=$(sbatch --array=00 --parsable jobs/download.sh)
e=$(sbatch --array=00 --parsable --dependency=aftercorr:$d jobs/encode.sh)
sbatch --array=00 --dependency=aftercorr:$e jobs/cleanup.sh

sbatch --array=14 jobs/encode.sh data.n_studies=200.

Without Slurm: bash jobs/encode.sh 14 data.n_studies=200

sbatch jobs/qc.sh

python -c "from transformers import BertModel, BertTokenizerFast; n='microsoft/BiomedVLP-CXR-BERT-specialized'; BertModel.from_pretrained(n); BertTokenizerFast.from_pretrained(n)"

sbatch jobs/train.sh model.geometry=lorentz optim.epochs=1

for run in "sphere 0" "euclidean 0" "lorentz 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  sbatch jobs/train.sh model.geometry=$1 loss.entail_weight=$2 optim.epochs=0 paths.out="./output/training/CLIP_MERU/val_pre_train" 
done

for run in "sphere 0" "euclidean 0" "lorentz 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for lr in 1e-4 3e-4 1e-3; do
    sbatch jobs/train.sh model.geometry=$1 loss.entail_weight=$2 optim.lr=$lr paths.out="./output/training/CLIP_MERU/lr_tuning"
  done
done

for run in "sphere 0" "euclidean 0" "lorentz 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for seed in 33 42; do
    sbatch jobs/train.sh model.geometry=$1 loss.entail_weight=$2 seed=$seed paths.out="./output/training/CLIP_MERU/geometry"
  done
done


for run in "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for fusion in "attention" "selfattention"; do
    for seed in 14 33 42; do
      sbatch jobs/train_fusion.sh model.geometry=$1 model.fusion=$fusion loss.entail_weight=$2 seed=$seed paths.out="./output/training/CLIP_MERU/fusion"
    done
  done
done

for run in "sphere 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for d in 16 32 128; do
    for seed in 14 33 42; do
      sbatch jobs/train_dim.sh model.geometry=$1 loss.entail_weight=$2 model.dim=$d seed=$seed paths.out="./output/training/CLIP_MERU/dimensions"
    done
  done
done

for run in "sphere 0" "euclidean 0" "lorentz 0"; do
  set -- $run
    for seed in 14 33 42; do
      sbatch jobs/train.sh model.geometry=$1 model.fusion=selfattention loss.entail_weight=$2 seed=$seed paths.out="./output/training/CLIP_MERU/geometry"
  done
done

nog aanpassen:
sbatch jobs/eval.sh mode=eval paths.out="./output/results/CLIP_MERU" run_name=classification_retrieval
```