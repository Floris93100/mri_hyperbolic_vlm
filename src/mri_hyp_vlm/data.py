import gzip
import zipfile
import nibabel as nib
import numpy as np
import pandas as pd

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download

from .selection import is_spine



def load_meta(meta_dir: str, batch: str, splits=None) -> pd.DataFrame:
    """Series-level metadata of one batch, with the study's split"""
    meta = pd.read_csv(Path(meta_dir) / "metadata" / f"{batch}_metadata.csv", low_memory=False)
    split = pd.read_csv(Path(meta_dir) / "splits.csv", usecols=["study_uid", "split"])
    meta = meta.merge(split, on="study_uid", how="left")
    
    return meta[meta.split.isin(splits)] if splits else meta


def zip_path(scratch: str, batch: str, study_uid: str) -> Path:
    return Path(scratch) / "mri" / batch / f"{study_uid}_atlas.zip"


def download(study_uids, batch: str, repo: str, scratch: str, workers: int = 8) -> list:
    """Fetch `<study_uid>_atlas.zip` for each study into scratch. Existing files are skipped. return failed study_uids"""
    
    def fetch(uid):
        try:
            hf_hub_download(repo, f"mri/{batch}/{uid}_atlas.zip", repo_type="dataset", local_dir=scratch)
        except Exception as e:
            print(f"[download] {uid} failed: {e}")
            return uid    
        
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [uid for uid in ex.map(fetch, study_uids) if uid]
    
    
def _read_nifti(zf: zifpile.ZipFile, suffix: str) -> np.ndarray:
    """Read a NIfTI file from a zipfile and return data array"""
    name = next(n for n in zf.namelist() if n.endswith(suffix))
    img = nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(name)))
    return img.get_fdata(dtype=np.float32)


def crop_or_pad(x: np.ndarray, size, center, fill: float = 0.0) -> np.ndarray:
    """Box of 'size' around 'center', padded with 'fill' where it leaves the volume."""
    out = np.full(size, fill, dtype=x.dtype)
    
    src, dst = [], []
    for c, s, in zip(center, size, x.shape):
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


def preprocess(vol: np.ndarray, brain: np.ndarray, cfg) -> np.ndarray:
    """Crop to cfg.crop (around the brain or the volume centre), then z-score"""
    center = [(s.start + s.stop) / 2 for s in _bbox(brain)] if cfg.crop_center == "brain" else [n / 2 for n in vol.shape]
    crop = crop_or_pad(vol, cfg.crop, center)
                                        # pad with 0s, which is the atlas background value
    
    if cfg.norm_mask == "pretrain"":
        ref = vol[_bbox(vol != 0)]  
    elif cfg.norm_mask == "nonzero":
        ref = crop[crop != 0]
    elif cfg.norm_mask == "brain":
        ref = crop[crop_or_pad(brain, cfg.crop, center)]
    else:
        ref = crop
    
    return (crop - ref.mean()) / max(ref.std(), 1e-6)
    
    
class StudyVolumes(Dataset):
    """one item (preprocessed volumes of its selected series) per study"""
    
    def __init__(self, selection: pd.DataFrame, scratch: str, batch: str, cfg, drop_spine: bool = True):
        self.studies = [s for _, s in selection.groupby("study_uid")]
        self.scratch = scratch
        self.batch = batch
        self.cfg = cfg
        self.drop_spine = drop_spine
        
    def __len__(self):
        return len(self.studies)
        
    def __getitem__(self, i):
        study = self.studies[i]
        uid = study.study_uid.iloc[0]
        rows = study.to_dict("records")
        item = {"study_uid": uid, "rows": rows, "volumes": None, "skip": None}
        
        path = zip_path(self.scratch, self.batch, uid)
        if not path.exists():
            return {**item, "skip": "missing zip"}
            
        with zipfile.ZipFile(path) as zf:
            brain = _read_nifti(zf, "_brain-mask.nii.gz") > 0
            raw = [_read_nifti(zf, f"_atlas_{r['series_id']}.nii.gz") for r in rows]
            
        if self.drop_spine and any(is_spine(r, v) for r, v in zip(rows, raw)):
            return {**item, "skip": "spine"}
        
        return {**item, "volumes": np.stack([preprocess(v, brain, self.cfg) for v in raw])}