import argparse
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mri_hyp_vlm.data import _bbox, _read_nifti, download, zip_path


def _slices(v, c):
    """axial, coronal, sagittal slice through voxel c of an (x, y, z) volume, superior/anterior up"""
    i, j, k = (int(round(x)) for x in c)
    return [v[:, :, k].T, v[:, j, :].T, v[i, :, :].T]


def render(uid: str, rows: list, path: Path, out: Path):
    with zipfile.ZipFile(path) as zf:
        mask_img = _read_nifti(zf, "_brain-mask.nii.gz")
        vols = [_read_nifti(zf, f"_atlas_{r['series_id']}.nii.gz").get_fdata(dtype=np.float32) for r in rows]
    brain = np.asarray(mask_img.dataobj) > 0
    brain_ml = brain.sum() * abs(np.linalg.det(mask_img.affine[:3, :3])) / 1000

    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.4 * len(rows)), squeeze=False)
    for r, v, ax in zip(rows, vols, axes):
        nz = v != 0
        box = _bbox(nz) if nz.any() else tuple(slice(0, s) for s in v.shape)
        center = [(b.start + b.stop) / 2 for b in box]            # centre of the nonzero box, not the MNI crop centre
        lo, hi = np.percentile(v[nz], [1, 99]) if nz.any() else (0, 1)
        for a, s, m in zip(ax, _slices(v, center), _slices(brain, center)):
            a.imshow(s, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            if m.any():
                a.contour(m, levels=[0.5], colors="#e34948", linewidths=0.6)
            a.set_xticks([]); a.set_yticks([]); a.set_facecolor("black")
        ax[0].set_ylabel(f"{r['slot']}  ({r['series_id']})", fontsize=9)
        ax[0].set_title(f"{r.get('SeriesDescription', '')} | {r.get('ProtocolName', '')}", fontsize=8, loc="left")
        ax[2].set_title(f"3D={r.get('is_3d', '')}  plane={r.get('acquisition_plane', '')}  {r.get('array_shape', '')}", fontsize=7, loc="right")

    text = str(rows[0].get("study_text", "")).strip()
    fig.suptitle(f"{uid}   brain mask {brain_ml:.0f} ml   (red = brain mask)\n{text}", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"{uid}.png", dpi=90)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", required=True, help="00 ... 27")
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"))
    p.add_argument("--n", type=int, default=None, help="max number of spine studies (default: all)")
    p.add_argument("--out", default=None)
    p.add_argument("overrides", nargs="*", help="config overrides, e.g. paths.selection=data/selection/03.csv")
    a = p.parse_args()

    cfg = OmegaConf.merge(OmegaConf.load(a.config), {"batch": a.batch, "step": "inspect"}, OmegaConf.from_dotlist(a.overrides))
    out = Path(a.out or f"output/inspection_spine/batch{a.batch}")
    out.mkdir(parents=True, exist_ok=True)

    sel = pd.read_csv(cfg.paths.selection, low_memory=False)
    sel = sel[sel.spine.astype(str).str.strip().str.lower() == "true"]
    uids = sorted(sel.study_uid.unique())[: a.n]
    print(f"{len(uids)} spine-flagged studies in {cfg.paths.selection}")

    missing = [u for u in uids if not zip_path(cfg.paths.scratch, u).exists()]
    failed = download(missing, cfg.batch, cfg.hf.repo, cfg.hf.revision, cfg.paths.scratch_root, cfg.hf.workers) if missing else []

    summary = sel[sel.study_uid.isin(uids)][["study_uid", "slot", "series_id", "SeriesDescription", "ProtocolName", "study_text"]]
    summary.to_csv(out / "spine_series.csv", index=False)

    for uid in uids:
        if uid in failed:
            print(f"[spine] {uid}: download failed")
            continue
        try:
            render(uid, sel[sel.study_uid == uid].to_dict("records"), zip_path(cfg.paths.scratch, uid), out)
            print(f"[spine] {uid}: {out / f'{uid}.png'}")
        except Exception as e:
            print(f"[spine] {uid} failed: {e}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
