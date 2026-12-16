### qc.py: quality control and dataset assembly ###

from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def read_series(emb_dir, slots) -> pd.DataFrame:
    """One row per encoded series with its split and QC attributes."""
    rows = []
    for path in sorted(Path(emb_dir).glob("*.h5")):
        with h5py.File(path, "r") as f:
            for uid, study in f.items():
                if study.attrs["status"] != "done":
                    continue
                for slot in slots:
                    if slot in study:
                        a = study[slot].attrs
                        rows.append(dict(study_uid=uid, split=study.attrs["split"], slot=slot, file=str(path),
                                         ratio=a["qc_norm_mean"] / a["qc_norm_std"],   
                                         coverage=a["qc_brain_coverage"]))             
                                        # r = mean / std
                                        # #{mask voxels, series != 0} / #{mask voxels}
    return pd.DataFrame(rows)


def add_qc(series: pd.DataFrame, max_z: float, min_coverage: float) -> pd.DataFrame:
    """Add the robust z-score per slot (train statistics) and the exclusion flag."""
    log_r = np.log(series.ratio)
    train = series.split == "train"
    median = log_r[train].groupby(series.slot[train]).median()                                       
                                        # median_train(log r)
    mad = (log_r[train] - series.slot[train].map(median)).abs().groupby(series.slot[train]).median()  
                                        # MAD = median |log r - median|
    series["z"] = (log_r - series.slot.map(median)) / (1.4826 * series.slot.map(mad))               
                                        # z = (log r - median) / (1.4826 MAD)
    series["excluded"] = (series.z.abs() > max_z) | (series.coverage < min_coverage)                
                                        # |z| > max_z  or  coverage < min_coverage
    return series


def study_table(series: pd.DataFrame, slots, required) -> pd.DataFrame:
    """One row per study with a presence mask m_s per slot; train needs all required slots."""
    kept = series[~series.excluded]
    mask = kept.pivot(index="study_uid", columns="slot", values="file").reindex(columns=slots).notna()  
                                        # m_s = 1 if present and passed QC
    split = kept.groupby("study_uid").split.first()
    file = kept.groupby("study_uid").file.first()
    keep = (split != "train") | mask[required].all(axis=1)       
                                        # train: prod_{s required} m_s = 1; val/test: sum_s m_s >= 1
    return mask[keep].assign(split=split[keep], file=file[keep])


def load_standardized(studies: pd.DataFrame, slots, feature: str) -> tuple:
    """Load one feature vector per slot and standardize each slot with train statistics."""
    x = {}
    for i, (uid, row) in enumerate(studies.iterrows()):
        with h5py.File(row.file, "r") as f:
            for s in slots:
                if row[s]:
                    v = f[uid][s][feature][0]
                    x.setdefault(s, np.zeros((len(studies), v.shape[-1]), np.float32))[i] = v   
                                            # x_s = 0 where m_s = 0

    train = (studies.split == "train").to_numpy()
    stats = {}
    for s in slots:
        present = studies[s].to_numpy()
        ref = x[s][train & present]
        mu, sigma = ref.mean(0), ref.std(0) + 1e-6                         
                                        # mu_s, sigma_s over present train series
        x[s] = np.where(present[:, None], (x[s] - mu) / sigma, 0)          
                                        # x~_s = (x_s - mu_s) / sigma_s, 0 if missing
        stats[s] = (mu, sigma)
    return x, stats
