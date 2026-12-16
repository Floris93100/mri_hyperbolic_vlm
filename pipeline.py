### pipeline.py: data pipeline: select --> download --> encode --> cleanup --> qc (configs/pipeline.yaml) ###

import hashlib
import os
import shutil
import subprocess
import time
import h5py
import hydra
import numpy as np
import pandas as pd
import torch
import yaml

from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from mri_hyp_vlm.data import StudyVolumes, download, load_meta
from mri_hyp_vlm.encoders import ENCODERS, embed
from mri_hyp_vlm.qc import add_qc, load_standardized, read_series, study_table
from mri_hyp_vlm.selection import select



def select_step(cfg) -> pd.DataFrame:
    """Select one series per study and slot, according to config"""
    metadata = load_meta(cfg.paths.meta, cfg.batch, cfg.data.splits)
    selected, dropped = select(metadata, cfg.selection)

    if cfg.data.n_studies:
        selected = selected[selected.study_uid.isin(sorted(selected.study_uid.unique())[: cfg.data.n_studies])]

    Path(cfg.paths.selection).parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(cfg.paths.selection, index=False)
    dropped.to_csv(cfg.paths.dropped, index=False)
    print(f"{selected.study_uid.nunique()} studies selected, series per slot/sequence:\n{selected.slot.value_counts().to_string()}")
    print(f"{len(dropped)} studies dropped:\n{dropped.reason.value_counts().to_string()}")

    return selected



def download_step(cfg):
    """download selected studies into scratch"""
    if Path(cfg.paths.selection).exists():
                                        # reuse the selection, so download and encode always see the same studies
        uids = pd.read_csv(cfg.paths.selection).study_uid.unique()
    else:
        uids = select_step(cfg).study_uid.unique()
    start = time.perf_counter()
    failed = download(uids, cfg.batch, cfg.hf.repo, cfg.hf.revision, cfg.paths.scratch_root, cfg.hf.workers)

    print(f"downloaded {len(uids) - len(failed)}/{len(uids)} studies to {cfg.paths.scratch}, failed: {len(failed)}, "
          f"time: {timedelta(seconds=round(time.perf_counter() - start))}")

    if failed:
        raise SystemExit(f"{len(failed)} downloads failed, rerun step")


def _h5(value):
    """Metadata value as an HDF5 attribute"""
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value)
    return "" if pd.isna(value) else value


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _fingerprint(cfg, checkpoint: str) -> dict:
    """Everything that changes the embeddings. Shards made with a different fingerprint must not be mixed"""
    encoder = {k: v for k, v in OmegaConf.to_container(cfg.encoder).items() if k not in ("batch_size", "num_workers", "checkpoint")}
    meta = [Path(cfg.paths.meta) / "metadata" / f"batch{cfg.batch}_metadata.csv", Path(cfg.paths.meta) / "splits.csv"]
    return {"preprocess": OmegaConf.to_container(cfg.preprocess), "encoder": encoder, "checkpoint_sha256": _sha256(checkpoint),
            "selection": OmegaConf.to_container(cfg.selection), "dataset_revision": cfg.hf.revision,
            "meta_sha256": {p.name: _sha256(p) for p in meta}}


def _environment(device: torch.device) -> dict:
    """Code version, package versions and GPU, recorded but not compared"""
    git = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    packages = {p: version(p) for p in ("torch", "numpy", "nibabel", "h5py", "dynamic_network_architectures", "timm", "huggingface_hub")}
    return {"git": git, "packages": packages, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}


def _check_run(shards: Path, fingerprint: dict, environment: dict):
    """Write run.yaml on the first run, refuse to add shards made with other settings"""
    run = shards / "run.yaml"
    if run.exists():
        previous = yaml.safe_load(run.read_text())
        if previous["fingerprint"] != fingerprint:
            raise SystemExit(f"{shards} was made with other settings than the current config (see {run}), use another paths.embeddings or delete the shards")
    else:
        run.write_text(yaml.safe_dump({"fingerprint": fingerprint, "environment": environment}, sort_keys=False))


def write_study(shards: Path, item: dict, embs: dict | None, brain_frac: dict | None):
    """<shards>/<study_uid>.h5 with /<study_uid>/<sequence>/L<layer>/<pooling> and the study and series metadata as attributes.
    Written to a temporary file and renamed, so a shard is either complete or absent"""
    uid = item["study_uid"]
    rows = item["rows"]
    tmp, final = shards / f"{uid}.h5.tmp", shards / f"{uid}.h5"

    with h5py.File(tmp, "w") as f:
        study = f.create_group(uid)
        study.attrs.update({k: _h5(rows[0][k]) for k in ("patient_uid", "split", "contrast")})
        study.attrs.update({f"qc_{k}": _h5(v) for k, v in item["qc"].items()
                            if k not in ("norm_mean", "norm_std", "brain_coverage")})

        for name, frac in (brain_frac or {}).items():
            study.create_dataset(f"brain_frac/{name}", data=frac.astype(np.float32))

        for j, row in enumerate(rows if embs else []):
            slot = study.create_group(row["slot"])
            slot.attrs.update({k: _h5(v) for k, v in row.items()})
            slot.attrs.update({"qc_norm_mean": item["qc"]["norm_mean"][j],
                               "qc_norm_std": item["qc"]["norm_std"][j],
                               "qc_brain_coverage": item["qc"]["brain_coverage"][j]})
            for name, arr in embs.items():
                slot.create_dataset(name, data=arr[j])

        study.attrs["status"] = item["skip"] or "done"
    os.replace(tmp, final)


def _identity(x):
    return x

def encode_step(cfg):   
    """ encode downloaded studies into one shard per study, write metadata as attributes """
    selected = pd.read_csv(cfg.paths.selection)
    shards = Path(cfg.paths.shards)
    shards.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = ENCODERS[cfg.encoder.name](cfg.encoder.checkpoint, cache_dir=cfg.paths.models).to(device)
    _check_run(shards, _fingerprint(cfg, model.checkpoint), _environment(device))

    to_encode = selected[~selected.study_uid.map(lambda u: (shards / f"{u}.h5").exists())]
    data = StudyVolumes(to_encode, cfg.paths.scratch, cfg.preprocess)
    loader = DataLoader(data, batch_size=None, num_workers=cfg.encoder.num_workers, collate_fn=_identity)

    start, done = time.perf_counter(), 0
    for i, item in enumerate(loader):
        if item["skip"] == "missing zip":
                                    # skip studies that were not downloaded
            print(f"[Encode] no zip for {item['study_uid']}, rerun step=download")
            continue

        embs, brain_frac = (None, None) if item["skip"] else embed(model, item["volumes"], item["brain"], cfg.encoder, device)
        write_study(shards, item, embs, brain_frac)
        done += 1

        if i % 50 == 0:
            print(f"{i + 1}/{len(data)} studies processed", flush=True)
    print(f"encode finished: {done}/{len(data)} studies processed, written to {shards}, time: {timedelta(seconds=round(time.perf_counter() - start))}")


def _validate(group: h5py.Group, keys: list, shapes: dict) -> str | None:
    """None if a study group is complete, else what is wrong"""
    if "status" not in group.attrs:
        return "no status"
    if group.attrs["status"] != "done":
        return None
    slots = [s for s in group if s != "brain_frac"]
    if not slots:
        return "no slots"
    for s in slots:
        for k in keys:
            if k not in group[s]:
                return f"{s}/{k} missing"
            arr = group[s][k][()]
            if arr.shape != shapes[k.split("/")[1]] or not np.isfinite(arr).all():
                return f"{s}/{k} has shape {arr.shape} or non-finite values"
    return None


def cleanup_step(cfg):
    """merge the shards into one h5, validate it, then remove the raw data of the batch and the shards"""
    uids = set(pd.read_csv(cfg.paths.selection).study_uid)
    shards = Path(cfg.paths.shards)
    out = Path(cfg.paths.embeddings)

    missing = {u for u in uids if not (shards / f"{u}.h5").exists()}
    if missing:
        raise SystemExit(f"{len(missing)} studies have no embeddings yet, not deleting {cfg.paths.scratch}")

    run = yaml.safe_load((shards / "run.yaml").read_text())
    enc = run["fingerprint"]["encoder"]
    names = [*enc["poolings"], *[f"brain_{n}" for n in enc["poolings"]]]
    keys = [f"L{l}/{n}" for l in enc["layers"] for n in names]

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".h5.tmp")
    
    with h5py.File(tmp, "w") as f:
        f.attrs["run"] = yaml.safe_dump(run, sort_keys=False)
        for u in sorted(uids):
            with h5py.File(shards / f"{u}.h5", "r") as src:
                src.copy(src[u], f)

    status, errors = {}, {}
    with h5py.File(tmp, "r") as f:
        dim = None
        for u in f:
            if f[u].attrs["status"] != "done":
                continue
            for s in f[u]:
                if s != "brain_frac":
                    dim = f[u][s][keys[0]].shape[-1]
                    break
            if dim is not None:
                break
            
        shapes = {n: (enc["poolings"][n.removeprefix("brain_")] ** 3, dim) for n in names}
        for u in uids:
            status[u] = f[u].attrs["status"]
            if (err := _validate(f[u], keys, shapes)):
                errors[u] = err
    
    if errors:
        raise SystemExit(f"{len(errors)} studies failed validation, e.g. {list(errors.items())[:3]}, delete their shards and rerun step=encode")

    os.replace(tmp, out)
    print(pd.Series(status).value_counts().to_string())
    shutil.rmtree(cfg.paths.scratch, ignore_errors=True)
    shutil.rmtree(shards, ignore_errors=True)
    print(f"cleanup finished: {len(uids)} studies merged into {out}, removed from {cfg.paths.scratch}")


def qc_step(cfg):
    """QC exclusions, study table and standardized features over all merged batches, run once with batch=all"""
    slots = list(cfg.selection.slots)
    required = [s for s, spec in cfg.selection.slots.items() if spec.required]
    out = Path(cfg.paths.dataset)
    out.mkdir(parents=True, exist_ok=True)

    series = add_qc(read_series(cfg.paths.embeddings_dir, slots), cfg.qc.max_z, cfg.qc.min_coverage)
    series[series.excluded].to_csv(out / "qc_excluded_series.csv", index=False)
    print(f"excluded series per slot:\n{series[series.excluded].groupby('slot').size().to_string()}")

    studies = study_table(series, slots, required)
    studies.to_csv(out / "studies.csv") # row i of every array in features.npz is row i of this table
    print(f"studies per split:\n{studies.split.value_counts().to_string()}")

    x, stats = load_standardized(studies, slots, cfg.qc.feature)
    np.savez(out / "features.npz", **{s: x[s].astype(np.float16) for s in slots},
             **{f"{s}_mu": stats[s][0] for s in slots}, **{f"{s}_sigma": stats[s][1] for s in slots})
    print(f"qc finished, written to {out}")


@hydra.main(config_path="configs", config_name="pipeline", version_base=None)
def main(cfg):
    if cfg.carbon_tracking.enabled:
        from codecarbon import EmissionsTracker

        os.makedirs(cfg.carbon_tracking.output_dir, exist_ok = True)
        tracker = EmissionsTracker(
            project_name = cfg.carbon_tracking.project_name,
            output_dir = cfg.carbon_tracking.output_dir,
            output_file = cfg.carbon_tracking.output_file,
            experiment_id = cfg.carbon_tracking.experiment_id,
            log_level = "error",
        )

        tracker.start()
    
    {"select": select_step, "download": download_step, "encode": encode_step, "cleanup": cleanup_step, "qc": qc_step}[cfg.step](cfg)
    if cfg.carbon_tracking.enabled:
        emissions: float = tracker.stop()
        print(f"Estimated CO2 emissions: {emissions:.3f} kg")

if __name__ == "__main__":
    main()