"""
select --> download --> preprocess --> encode
"""

import shutil
import h5py
import hydra
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader

from mri_hyp_vlm.data import StudyVolumes, download, load_meta
from mri_hyp_vlm.encoders import ENCODERS, embed
from mri_hyp_vlm.selection import select



def select_step(cfg) -> pd.DataFrame:
    """Select one series per study and slot, according to config"""
    metadata = load_meta(cfg.meta_dir, cfg.batch, cfg.splits)
    selected = select(metadata, cfg.selection)
    
    if cfg.data.n_studies:
        selected = selected[selected.study_uid.isin(sorted(selected.study_uid.unique())[: cfg.data.n_studies])]
        
    Path(cfg.paths.selection).parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(cfg.paths.selection, index=False)
    print(f"{selected.study_uid.nunique()} studies selected, series per slot:\n{selected.slot.value_counts().to_string()}")
    
    return selected



def download_step(cfg):
    """download selected studies into scratch"""
    uids = select_step(cfg).study_uid.unique()
    failed = download(uids, cfg.batch, cfg.repo, cfg.paths.scratch, cfg.hf.workers)
    
    print(f"download {len(uids) - len(failed)/len(uids)} studies to {cfg.paths.scratch}, failed: {len(failed)}")
    
    if failed:
        raise SystemExit(f"{len(failed)} downlaods failed, rerun step")
    
    
def _h5(value):
    """Metadata value as an HDF5 attribute"""
    return "" if pd.isna(value) else value


def write_study(f: h5py.File, item: dict, embs: dict | None):
    """/<study_uid>/<slot>/<pooling>, with the study and series metadata as attributes"""
    uid = item["study_uid"]
    rows = item["rows"]
    
    if uid in f:
        del f[uid]
        
    study = f.create_group(uid)
    study.attrs.update({k: _h5(rows[0][k]) for k in ("patient_uid", "split", "contrast")})
    
    for j, row in enumerate(rows if embs else []):
        slot = study.create_group(row["slot"])
        slot.attrs.update({k: _h5(v) for k, v in row.items()})
        
        for name, arr in embs.items():
            slot.create_dataset(name, data=arr[j])
    
    study.attrs["status"] = item["skip"] or "done"  
    f.flush()

def _identity(x):
    return x
    
def encode_step(cfg):
    """ encode downloaded studies into h5, write metadata as attributes """
    selected = pd.read_csv(cfg.paths.selection)
    out = Path(cfg.paths.embeddings)
    out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = ENCODERS[cfg.encoder.name](cfg.encoder.checkpoint, cache_dir=cfg.paths.models).to(device)
    
    with h5py.File(out, "a") as f:
        to_encode = selected[~selected.study_uid.map(lambda u: u in f and "status" in f[u].attrs)]
        data = StudyVolumes(to_encode, cfg.paths.scratch, cfg.batch, cfg.preprocess, cfg.selection.drop_spine)
        loader = DataLoader(data, batch_size=None, num_workers=cfg.encoder.num_workers, collate_fn=_identity)
        
        for i, item in enumerate(loader):
            if item["skip"] == "missing_zip":
                                        # skip studies that were not downloaded
                print(f"[Encode] no zip for {item['study_uid']}, rerun step=download")
                continue
            
            embs = None if item["skip"] else embed(model, item["volumes"], cfg.encoder, device)
            write_study(f, item, embs)
            
            if i % 50 == 0:
                print(f"{i + 1}/{len(data)} studies processed", flush=True)
    print(f"encode finished: {len(data)} studies processed, written to {out}")
    
def cleanup_step(cfg):
    """remove raw data of embedded batches from scratch"""
    uids = set(pd.read_csv(cfg.paths.selection).study_uid)
    
    with h5py.File(cfg.paths.embeddings, "r") as f:
        status = {u: f[u].attrs.get("status") for u in uids if u in f}
        
    missing = uids - {u for u, s in status.items() if s}
    if missing:
        raise SystemExit(f"{len(missing)} studies have no embeddings yet; not deleting {cfg.paths.scratch}")
    
    print(pd.Series(status).value_counts().to_string())
    shutil.rmtree(cfg.paths.scratch, ignore_errors=True)
    print(f"cleanup finished: {len(uids)} studies removed from {cfg.paths.scratch}")
    
    
@hydra.main(config_path="configs", config_name="pipeline", version_base=None)
def main(cfg):
    {"select": select_step, "download": download_step, "encode": encode_step, "cleanup": cleanup_step}[cfg.step](cfg)

 
if __name__ == "__main__":
    main()
 