# **MRHyCLIP: A Hyperbolic Vision-Language Model for 3D Brain MRI**

This repo contains the code to train CLIP-style vision-language models on 3D brain MRI and their radiology reports from [MR-RATE](https://github.com/forithmus/MR-RATE). It compares spherical, Euclidean and hyperbolic embedding spaces. Images are encoded once with a frozen nnFoundation ViT. The contrastive model is then trained on the cached embeddings.

All commands below use plain `python` and require `python >= 3.10`. To run them on a Slurm cluster, see [Running with Slurm](#running-with-slurm).

All settings are [Hydra](https://hydra.cc) configs, so you can override any value on the command line, for example `model.geometry=lorentz optim.lr=1e-3`.



## Repository layout

```text
mri_hyperbolic_vlm/
├── main.py                    # entry point for training and evaluation (Hydra, configs/train.yaml)
├── pipeline.py                # data pipeline: select --> download --> encode --> cleanup --> qc (configs/pipeline.yaml)
├── train.py                   # training loop
├── evaluate.py                # evaluation and analyses
├── pyproject.toml             # package definition and dependencies
├── configs/
│   ├── pipeline.yaml          # data selection, preprocessing, encoder and QC settings
│   └── train.yaml             # model, loss, optimiser and evaluation settings
├── src/mri_hyp_vlm/
│   ├── data.py                # metadata loading, downloading, volume loading
│   ├── selection.py           # per-study series selection (T1w, T2w, FLAIR, SWI, T1wC)
│   ├── encoders.py            # frozen image encoder and embedding pooling
│   ├── qc.py                  # quality control and dataset assembly
│   ├── dataset.py             # training dataset
│   ├── model.py               # image/text encoders and sequence fusion
│   ├── geometry.py            # sphere, Euclidean and Lorentz operations
│   ├── losses.py              # contrastive and entailment losses
│   ├── metrics.py             # evaluation metrics
│   └── analysis/              # geometry, hierarchy, complexity, sequence and spatial analyses
├── scripts/data_inspection/   # metadata download and dataset statistics
├── jobs/                      # Slurm job files (wrap the python commands below)
├── notebooks/
│   └── mri_hyperbolic_vlm_results.ipynb   # tables of the paper
├── data/                      # created by the pipeline: metadata, selections, embeddings, dataset
└── output/                    # created at runtime: training runs, evaluation results, Hydra logs
```


---

## Setup

Create a virtual environment:

```bash
python -m venv ./venv
```

Activate it:

```bash
source venv/bin/activate
```

Install the package and its dependencies:

```bash
pip install -e .
```

---

## Downloading and preprocessing

The pipeline downloads the MR-RATE volumes from Hugging Face in 28 batches (`00` to `27`). For each batch it selects one series per sequence type, encodes the series with the frozen image encoder, and deletes the raw downloads. Raw volumes are written to `paths.scratch_root`, which defaults to `/scratch-shared/$USER/mrrate`. If your machine has no such folder, add `paths.scratch_root=/path/with/space` to every `pipeline.py` command.

### 1. Metadata

Download the metadata, reports, labels and splits:

```bash
python scripts/data_inspection/download_mrrate_meta.py
```

Optional: Compute the dataset statistics:

```bash
python scripts/data_inspection/dataset_stats.py
```

### 2. Optional: test on a small subset

Download 200 studies of batch 14:

```bash
python pipeline.py step=download batch=14 data.n_studies=200
```

Encode them (needs a GPU):

```bash
python pipeline.py step=encode batch=14
```

Cleanup:

```bash
python pipeline.py step=cleanup batch=14
```

**Note:** the download step saves its selection to `data/selection/14.csv` and reuses it on later runs. Delete that file after the test.

### 3. Download, encode and clean up all batches

These environment variables speed up Hugging Face downloads:

```bash
export HF_XET_HIGH_PERFORMANCE=1 HF_XET_CACHE=/scratch-shared/$USER/hf_xet_cache
```

Process all batches one after another (download --> encode --> cleanup):

```bash
for b in $(seq -w 0 27); do
  python pipeline.py step=download batch=$b
  python pipeline.py step=encode   batch=$b
  python pipeline.py step=cleanup  batch=$b
done
```

### 4. Quality filtering

Run this once, after all batches are encoded and the cleanup step has finished. It writes the final dataset to `data/dataset/nnfoundation_vit/`:

```bash
python pipeline.py step=qc batch=all
```

---

## Training

The tokenizer gives warnings when used from several worker processes. Turn off its parallelism before training:

```bash
export TOKENIZERS_PARALLELISM=false
```

### Test run

```bash
python main.py model.geometry=lorentz optim.epochs=1
```

### Monitoring

```bash
tensorboard --logdir=./output/training
```

### Pre-training baseline (evaluation before training)

```bash
for run in "sphere 0" "euclidean 0" "lorentz 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  python main.py model.geometry=$1 loss.entail_weight=$2 optim.epochs=0 \
    paths.out="./output/training/CLIP_MERU/val_pre_train"
done
```

### Learning-rate tuning

```bash
for run in "sphere 0" "euclidean 0" "lorentz 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for lr in 1e-4 3e-4 1e-3 3e-3; do
    python main.py model.geometry=$1 loss.entail_weight=$2 optim.lr=$lr \
      paths.out="./output/training/CLIP_MERU/lr_tuning"
  done
done
```

### Fusion experiment

```bash
for run in "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for fusion in "mean" "attention" "selfattention"; do
    for seed in 14 33 42; do
      python main.py model.geometry=$1 model.fusion=$fusion loss.entail_weight=$2 seed=$seed \
        paths.out="./output/training/CLIP_MERU/fusion"
    done
  done
done
```

### Geometry experiment

```bash
for run in "sphere 0" "euclidean 0" "lorentz 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for seed in 14 33 42; do
    python main.py model.geometry=$1 loss.entail_weight=$2 model.fusion=selfattention seed=$seed \
      paths.out="./output/training/CLIP_MERU/geometry"
  done
done
```

### Dimensionality experiment

```bash
for run in "sphere 0" "euclidean 0.2" "lorentz 0.2"; do
  set -- $run
  for d in 16 32 128 512; do
    for seed in 14 33 42; do
      python main.py model.geometry=$1 loss.entail_weight=$2 model.dim=$d seed=$seed \
        paths.out="./output/training/CLIP_MERU/dimensions" \
        'run_name=${model.geometry}_ent${loss.entail_weight}_${model.fusion}_d${model.dim}_lr${optim.lr}_s${seed}'
    done
  done
done
```

---

## Evaluation

### Main results and geometry audit

```bash
python main.py mode=eval eval.split=test 'eval.analyses=[classification,bootstrap,geometry]' \
  hydra.run.dir="./output/results/CLIP_MERU/geometry"
```

### Fusion

```bash
python main.py mode=eval eval.split=test 'eval.analyses=[classification]' \
  hydra.run.dir="./output/results/CLIP_MERU/fusion" \
  '~eval.runs' \
  +eval.runs.euc_att='./output/training/CLIP_MERU/fusion/euclidean_ent0.2_attention_lr0.001_s*/*' \
  +eval.runs.euc_mean='./output/training/CLIP_MERU/fusion/euclidean_ent0.2_mean_lr0.001_s*/*' \
  +eval.runs.euc_selfatt='./output/training/CLIP_MERU/fusion/euclidean_ent0.2_selfattention_lr0.001_s*/*' \
  +eval.runs.lor_att='./output/training/CLIP_MERU/fusion/lorentz_ent0.2_attention_lr0.001_s*/*' \
  +eval.runs.lor_mean='./output/training/CLIP_MERU/fusion/lorentz_ent0.2_mean_lr0.001_s*/*' \
  +eval.runs.lor_selfatt='./output/training/CLIP_MERU/fusion/lorentz_ent0.2_selfattention_lr0.001_s*/*'
```

### Dimensionality

```bash
python main.py mode=eval eval.split=test \
  hydra.run.dir="./output/results/CLIP_MERU/dimensions" \
  '~eval.runs' \
  +eval.runs.euc_d16='./output/training/CLIP_MERU/dimensions/euclidean_ent0.2_mean_d16_lr0.001_s*/*' \
  +eval.runs.euc_d32='./output/training/CLIP_MERU/dimensions/euclidean_ent0.2_mean_d32_lr0.001_s*/*' \
  +eval.runs.euc_d128='./output/training/CLIP_MERU/dimensions/euclidean_ent0.2_mean_d128_lr0.001_s*/*' \
  +eval.runs.euc_d512='./output/training/CLIP_MERU/dimensions/euclidean_ent0.2_mean_d512_lr0.001_s*/*' \
  +eval.runs.lor_d16='./output/training/CLIP_MERU/dimensions/lorentz_ent0.2_mean_d16_lr0.001_s*/*' \
  +eval.runs.lor_d32='./output/training/CLIP_MERU/dimensions/lorentz_ent0.2_mean_d32_lr0.001_s*/*' \
  +eval.runs.lor_d128='./output/training/CLIP_MERU/dimensions/lorentz_ent0.2_mean_d128_lr0.001_s*/*' \
  +eval.runs.lor_d512='./output/training/CLIP_MERU/dimensions/lorentz_ent0.2_mean_d512_lr0.001_s*/*' \
  +eval.runs.sph_d16='./output/training/CLIP_MERU/dimensions/sphere_ent0_mean_d16_lr0.001_s*/*' \
  +eval.runs.sph_d32='./output/training/CLIP_MERU/dimensions/sphere_ent0_mean_d32_lr0.001_s*/*' \
  +eval.runs.sph_d128='./output/training/CLIP_MERU/dimensions/sphere_ent0_mean_d128_lr0.001_s*/*' \
  +eval.runs.sph_d512='./output/training/CLIP_MERU/dimensions/sphere_ent0_mean_d512_lr0.001_s*/*' \
  eval.contrasts='[[lor_d16, euc_d16], [lor_d32, euc_d32], [lor_d128, euc_d128], [lor_d512, euc_d512]]'
```

### Further ablations (hierarchy, complexity, sequences, spatial)

```bash
python main.py mode=eval eval.split=val 'eval.analyses=[hierarchy,complexity,sequences,spatial]' \
  hydra.run.dir="./output/results/CLIP_MERU/ablations"
```

---

## Results notebook

Once the training and evaluation commands above have finished, open the notebook to rebuild the tables and figures of the paper:

```bash
jupyter notebook notebooks/mri_hyperbolic_vlm_results.ipynb
```

---

## Running with Slurm

The job files in [`jobs/`](jobs/) only add Slurm resources (partition, GPU, time), a log directory, module loading and virtual-environment activation around the same `python` commands. Any extra arguments are passed on as Hydra overrides.

### What to replace

| Plain Python | Slurm |
|---|---|
| `python main.py …` (training/eval) | `sbatch jobs/train.sh …` |
| `python pipeline.py step=<download\|encode\|cleanup> batch=XX …` | `sbatch --array=XX jobs/<step>.sh …` |
| `python pipeline.py step=qc batch=all` | `sbatch jobs/qc.sh` |

For the pipeline jobs, the batch number comes from the array index, so do not pass `batch=`. Without Slurm, the same scripts also run with `bash`, taking the batch as their first argument, e.g. `bash jobs/encode.sh 14`.

### Downloading and preprocessing complete dataset in parallel

The `for` loop over batches becomes three array jobs. Each batch is encoded as soon as its download finishes, and cleaned up as soon as its encoding finishes:

```bash
d=$(sbatch --array=00-27 --parsable jobs/download.sh)
e=$(sbatch --array=00-27 --parsable --dependency=aftercorr:$d jobs/encode.sh)
sbatch --array=00-27 --dependency=aftercorr:$e jobs/cleanup.sh
```

### Before submitting

- **Cluster-specific lines:** change `#SBATCH --partition=…`, `--gpus`, `--time` and the `module load …` lines in each job file to match your cluster.
- **Log folders:** Slurm does not create the folders named in `#SBATCH --output`. Create them first:

  ```bash
  mkdir -p logs/data_jobs logs/eval_jobs logs/train_jobs/CLIP_MERU/{geometry,fusion,dimensions,val_pre_train}
  ```

- **Scratch path:** `download.sh` and `configs/pipeline.yaml` use `/scratch-shared/$USER`. Change it if your cluster's scratch space is somewhere else.
