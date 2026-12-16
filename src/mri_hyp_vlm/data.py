### data.py: metadata loading, downloading, volume loading ###

import gzip
import time
import zipfile
import zlib
import nibabel as nib
import numpy as np
import pandas as pd

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download



def load_meta(meta_dir: str, batch: str, splits=None) -> pd.DataFrame:
    """Series-level metadata of one batch, with the study's split"""
    meta = pd.read_csv(Path(meta_dir) / "metadata" / f"batch{batch}_metadata.csv", low_memory=False)
    split = pd.read_csv(Path(meta_dir) / "splits.csv", usecols=["study_uid", "split"])
    meta = meta.merge(split, on="study_uid", how="left")

    return meta[meta.split.isin(splits)] if splits else meta


def zip_path(scratch: str, study_uid: str) -> Path:
    return Path(scratch) / f"{study_uid}_atlas.zip"


def download(study_uids, batch: str, repo: str, revision: str, root: str, workers: int = 8) -> list:
    """Fetch `<study_uid>_atlas.zip` for each study into <root>/mri/batch<batch>/ (hf mirrors the repo layout).
    Existing files are skipped. return failed study_uids"""

    def fetch(uid):
        for attempt in range(4):
            try:
                hf_hub_download(repo, f"mri/batch{batch}/{uid}_atlas.zip", repo_type="dataset", revision=revision, local_dir=root)
                return None
            except Exception as e:
                print(f"[download] {uid} attempt {attempt + 1} failed: {e}")
                time.sleep(30 * 2**attempt)
        return uid

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [uid for uid in ex.map(fetch, study_uids) if uid]


def _read_nifti(zf: zipfile.ZipFile, suffix: str) -> nib.Nifti1Image | None:
    """Read a NIfTI file from a zipfile, None if it is not in the zipfile"""
    name = next((n for n in zf.namelist() if n.endswith(suffix)), None)
    return None if name is None else nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(name)))


def crop_or_pad(x: np.ndarray, size, center, fill: float = 0.0) -> np.ndarray:
    """Box of 'size' around 'center', padded with 'fill' where it leaves the volume."""
    out = np.full(size, fill, dtype=x.dtype)

    src, dst = [], []
    for c, s, n in zip(center, size, x.shape):
        lo = int(round(c)) - s // 2
        a, b = max(lo, 0), min(lo + s, n)
        src.append(slice(a, b))
        dst.append(slice(a - lo, b - lo))

    out[tuple(dst)] = x[tuple(src)]
    return out


def _bbox(mask: np.ndarray) -> tuple:
    """Bounding box of a 3D mask, as slices"""
    box = []
    for axis in range(3):
        idx = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
        box.append(slice(idx[0], idx[-1] + 1))
    return tuple(box)


def world_to_voxel(affine: np.ndarray, xyz) -> list:
    """Voxel coordinates of a world (MNI, mm) point"""
    return list(np.linalg.inv(affine) @ np.array([*xyz, 1.0]))[:3]


def preprocess(vol: np.ndarray, brain: np.ndarray, center, cfg) -> tuple:
    """Crop to cfg.crop around `center` (voxels), then z-score. Returns (crop, (mean, std))"""
    crop = crop_or_pad(vol, cfg.crop, center)
                                        # crop around center

    if cfg.norm_mask == "pretrain":
        ref = vol[_bbox(vol != 0)]
    elif cfg.norm_mask == "nonzero":
        ref = crop[crop != 0]
    elif cfg.norm_mask == "brain":
        ref = crop[crop_or_pad(brain, cfg.crop, center)]
    else:
        ref = crop

    mean, std = float(ref.mean()), max(float(ref.std()), 1e-6)
                                        # padding after normalisation to match nnssl pretraining
    return crop_or_pad((vol - mean) / std, cfg.crop, center), (mean, std)


class StudyVolumes(Dataset):
    """one item (preprocessed volumes of its selected series) per study"""

    def __init__(self, selection: pd.DataFrame, scratch: str, cfg):
        self.studies = [s for _, s in selection.groupby("study_uid")]
        self.scratch = scratch
        self.cfg = cfg

    def __len__(self):
        return len(self.studies)

    def __getitem__(self, i):
        study = self.studies[i]
        uid = study.study_uid.iloc[0]
        rows = study.to_dict("records")
        item = {"study_uid": uid, "rows": rows, "volumes": None, "brain": None, "qc": {}, "skip": None}

        path = zip_path(self.scratch, uid)
        if not path.exists():
            return {**item, "skip": "missing zip"}

        try:
            with zipfile.ZipFile(path) as zf:
                mask_img = _read_nifti(zf, "_brain-mask.nii.gz")
                imgs = [_read_nifti(zf, f"_atlas_{r['series_id']}.nii.gz") for r in rows]
        except (EOFError, OSError, zipfile.BadZipFile, zlib.error) as e:
                                        # corrupt files in the source data
            return {**item, "skip": f" file: {type(e).__name__}: {e}"}

        if mask_img is None or any(img is None for img in imgs):
            return {**item, "skip": "missing file"}
        brain = np.asarray(mask_img.dataobj) > 0
        raw = [img.get_fdata(dtype=np.float32) for img in imgs]

        if any(v.shape != brain.shape for v in raw):
            return {**item, "skip": "shape mismatch"}
        if any(not v.any() for v in raw):
            return {**item, "skip": "empty volume"}

                                        # catch empty masks, spine studies and failed registrations
        voxel_ml = abs(np.linalg.det(mask_img.affine[:3, :3])) / 1000
        brain_ml = float(brain.sum() * voxel_ml)
        center = world_to_voxel(mask_img.affine, self.cfg.crop_center)
        brain_crop = crop_or_pad(brain, self.cfg.crop, center)
        qc = {
            "brain_ml": brain_ml,
            "brain_in_crop": float(brain_crop.sum() / max(brain.sum(), 1)),
            "crop_center_vox": np.round(center, 2),
        }
        lo, hi = self.cfg.brain_ml
        if not lo <= brain_ml <= hi:
            return {**item, "qc": qc, "skip": f"brain volume {brain_ml:.0f} ml"}

        out = [preprocess(v, brain, center, self.cfg) for v in raw]
        qc["norm_mean"] = np.array([s[0] for _, s in out], dtype=np.float32)
        qc["norm_std"] = np.array([s[1] for _, s in out], dtype=np.float32)
        qc["brain_coverage"] = np.array([(brain & (v != 0)).sum() for v in raw], dtype=np.float32) / max(brain.sum(), 1)
                                        # fraction of brain voxels covered by each series

        volumes = np.stack([c for c, _ in out]).transpose(0, 3, 2, 1)
                                        # nibabel gives (x, y, z), transposing because
                                        # nnssl read the pretraining data with SimpleITK, i.e. (z, y, x)
        return {**item, "qc": qc, "volumes": np.ascontiguousarray(volumes), "brain": np.ascontiguousarray(brain_crop.transpose(2, 1, 0))}