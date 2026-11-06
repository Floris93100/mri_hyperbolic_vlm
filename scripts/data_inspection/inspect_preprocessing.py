import argparse
import re
import sys
import zipfile
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mri_hyp_vlm.data import _bbox, _read_nifti, crop_or_pad, download, load_meta, preprocess, world_to_voxel, zip_path
from mri_hyp_vlm.selection import add_columns

MODES = ["pretrain", "nonzero", "brain"]
COLORS = {"pretrain": "#2a78d6", "nonzero": "#eb6834", "brain": "#1baf7a"}     # categorical slots 1-3
INK, MUTED = "#2b2b29", "#8a8984"
FLAG = "#e34948"


def texts(meta: pd.DataFrame, sel_cfg, out: Path):
    """Procedure texts of spine-flagged and kept studies, with the term that matched"""
    meta = add_columns(meta, sel_cfg.columns, sel_cfg.text_columns)
    studies = meta.drop_duplicates("study_uid")
    pattern = re.search(r"contains\('(.+)'\)", sel_cfg.columns.spine).group(1)

    def matched(t):
        return ", ".join(sorted({m.group(0) for m in re.finditer(pattern, t)}))

    for name, part in (("spine", studies[studies.spine]), ("kept", studies[~studies.spine])):
        t = part.study_text.str.strip().value_counts().rename_axis("study_text").reset_index(name="n_studies")
        if name == "spine":
            t["matched"] = t.study_text.map(matched)
        t.to_csv(out / f"text_{name}.csv", index=False)
        print(f"text_{name}.csv: {len(t)} distinct texts over {len(part)} studies")
    return studies


def read_qc(cfg, h5: Path) -> pd.DataFrame:
    """qc attributes of every encoded series, from the merged embeddings file, or else from the shards"""
    files = [h5] if h5.is_file() else sorted(Path(cfg.paths.shards).glob("*.h5"))
    rows = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            for u in f:
                if f[u].attrs.get("status") != "done":
                    continue
                for s in f[u]:
                    if s == "brain_frac":
                        continue
                    a = f[u][s].attrs
                    rows.append({"study_uid": u, "slot": s, "series_id": a.get("series_id", ""),
                                 "manufacturer": a.get("Manufacturer", ""),
                                 "norm_mean": float(a["qc_norm_mean"]), "norm_std": float(a["qc_norm_std"]),
                                 "brain_coverage": float(a.get("qc_brain_coverage", np.nan))})
    print(f"[qc] {len(rows)} encoded series read from {len(files)} file(s)")
    return pd.DataFrame(rows)


def robust_z(x: pd.Series, min_n: int = 8) -> pd.Series:
    """median/MAD z-score on log scale (raw MRI intensities are positive and skewed), NaN for too small groups"""
    x = np.log(x.clip(lower=1e-6))
    if x.notna().sum() < min_n:
        return x * np.nan
    mad = 1.4826 * (x - x.median()).abs().median()
    return (x - x.median()) / max(mad, 1e-6)


def flag_outliers(qc: pd.DataFrame, max_z: float, min_coverage: float) -> pd.DataFrame:
    """Per sequence: robust outliers in the normalisation stats, and series covering too little of the brain"""
    qc = qc.copy()
    qc["norm_ratio"] = qc.norm_mean / qc.norm_std            # scale-free: vendor intensity scaling cancels out
    qc["z_norm_ratio"] = qc.groupby("slot").norm_ratio.transform(robust_z)
    reasons = pd.DataFrame({"norm_ratio": qc.z_norm_ratio.abs() > max_z,
                            "coverage": qc.brain_coverage < min_coverage})
    qc["flagged_by"] = [",".join(reasons.columns[r]) for r in reasons.to_numpy()]
    qc["severity"] = np.fmax(qc.z_norm_ratio.abs() / max_z, (1 - qc.brain_coverage) / (1 - min_coverage))
    return qc


def norm_figure(qc: pd.DataFrame, out: Path, max_z: float, min_coverage: float):
    """Every encoded series as a dot per sequence, flagged series in red"""
    slots = sorted(qc.slot.unique())
    x = qc.slot.map({s: i for i, s in enumerate(slots)}) + np.random.default_rng(0).uniform(-0.25, 0.25, len(qc))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, col, reason, title in [
        (axes[0], "norm_ratio", "norm_ratio", f"Mean / std of the normalisation reference (log)\nred: |robust z| > {max_z} within the sequence"),
        (axes[1], "norm_mean", "norm_ratio", "Normalisation mean (raw intensity, log)\nbands = vendor scaling, red = ratio-flagged"),
        (axes[2], "brain_coverage", "coverage", f"Fraction of the brain covered by the series\nred: below {min_coverage}"),
    ]:
        flag = qc["flagged_by"].str.contains(reason).to_numpy()
        ax.scatter(x[~flag], qc.loc[~flag, col], s=10, color="#2a78d6", alpha=0.5, lw=0, label="series")
        ax.scatter(x[flag], qc.loc[flag, col], s=30, color=FLAG, edgecolor="#fcfcfb", lw=0.8, label="flagged")
        ax.set_xticks(range(len(slots)), slots)
        if col == "brain_coverage":
            ax.axhline(min_coverage, color=MUTED, ls="--", lw=1)
        else:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8, colors=INK)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "qc_norm.png", dpi=100)
    plt.close(fig)


def _slices(v, c):
    """axial, coronal, sagittal slice through voxel c of an (x, y, z) RAS volume, displayed anterior/superior up"""
    i, j, k = (int(round(x)) for x in c)
    return [v[:, :, k].T, v[:, j, :].T, v[i, :, :].T]


def _box(ax, view, c, s):
    """crop box in raw slice coordinates"""
    lo = [x - h // 2 for x, h in zip(c, s)]
    dims = {0: (0, 1), 1: (0, 2), 2: (1, 2)}[view]
    ax.add_patch(plt.Rectangle((lo[dims[0]], lo[dims[1]]), s[dims[0]], s[dims[1]], fill=False, ec="#eda100", lw=1))


def render(uid, rows, path, cfg, out: Path) -> list:
    """One figure per study; returns qc rows"""
    with zipfile.ZipFile(path) as zf:
        mask_img = _read_nifti(zf, "_brain-mask.nii.gz")
        if rows is None:                    # not selected (e.g. spine): show every image in the zip
            names = sorted(n for n in zf.namelist() if n.endswith(".nii.gz") and "_atlas_" in n and "mask" not in n)
            rows = [{"slot": n.rsplit("_atlas_", 1)[1].removesuffix(".nii.gz"), "series_id": n.rsplit("_atlas_", 1)[1].removesuffix(".nii.gz")} for n in names]
        vols = [_read_nifti(zf, f"_atlas_{r['series_id']}.nii.gz").get_fdata(dtype=np.float32) for r in rows]
    brain = np.asarray(mask_img.dataobj) > 0
    center = world_to_voxel(mask_img.affine, cfg.crop_center)
    brain_ml = float(brain.sum() * abs(np.linalg.det(mask_img.affine[:3, :3])) / 1000)
    brain_crop = crop_or_pad(brain, cfg.crop, center)
    inside = crop_or_pad(np.ones(brain.shape, bool), cfg.crop, center)        # crop voxels that are not padding
    mid = [s / 2 for s in cfg.crop]

    fig, axes = plt.subplots(len(rows), 7, figsize=(21, 3.2 * len(rows)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1, 1.3]})
    qc = []
    for r, v, ax in zip(rows, vols, axes):
        nz = v[v != 0]
        lo, hi = np.percentile(nz, [1, 99]) if nz.size else (0, 1)
        for view, s in enumerate(_slices(v, center)):
            ax[view].imshow(s, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            ax[view].contour(_slices(brain, center)[view], levels=[0.5], colors="#e34948", linewidths=0.6)
            _box(ax[view], view, center, cfg.crop)

        z, (mean, std) = preprocess(v, brain, center, cfg)
        cov = float((brain & (v != 0)).sum() / max(brain.sum(), 1))           # same definition as data.py
        for view, s in enumerate(_slices(z, mid)):
            ax[3 + view].imshow(s, cmap="gray", origin="lower", vmin=-3, vmax=3)
            ax[3 + view].contour(_slices(brain_crop, mid)[view], levels=[0.5], colors="#e34948", linewidths=0.6)

        h = ax[6]
        bins = np.linspace(-4, 6, 101)
        h.hist(z[brain_crop].ravel(), bins, density=True, histtype="step", color=COLORS["brain"], lw=2, label="brain")
        h.hist(z[~brain_crop].ravel(), bins, density=True, histtype="step", color=MUTED, lw=2, label="outside brain")
        h.set_yscale("log"); h.legend(fontsize=7, frameon=False); h.tick_params(labelsize=7, colors=INK)
        h.set_xlabel("z", fontsize=7)

        ax[0].set_ylabel(f"{r['slot']}\n{r['series_id']}", fontsize=8)
        title = f"{cfg.norm_mask}: mean {mean:.0f}, std {std:.0f}, brain coverage {cov:.2f}"
        ax[3].set_title(title, fontsize=8, loc="left")
        for a in ax[:6]:
            a.set_xticks([]); a.set_yticks([]); a.set_facecolor("black")

        box = v[_bbox(v != 0)] if nz.size else v
        raw_crop = crop_or_pad(v, cfg.crop, center)
        rec = {"study_uid": uid, "slot": r["slot"], "series_id": r["series_id"], "manufacturer": r.get("Manufacturer", ""),
               "is_3d": r.get("is_3d", ""), "brain_ml": brain_ml, "brain_in_crop": float(brain_crop.sum() / max(brain.sum(), 1)),
               "zero_frac_bbox": float((box == 0).mean()), "norm_mean": mean, "norm_std": std, "brain_coverage": cov}
        for mode in MODES:
            zm, _ = preprocess(v, brain, center, OmegaConf.merge(cfg, {"norm_mask": mode}))
            q25, q50, q75 = np.percentile(zm[brain_crop], [25, 50, 75]) if brain_crop.any() else (np.nan,) * 3
            bg = zm[(raw_crop == 0) & inside]                                  # background inside the volume, not padding
            rec |= {f"{mode}_brain_median": q50, f"{mode}_brain_iqr": q75 - q25, f"{mode}_background": float(bg[0]) if bg.size else np.nan}
        qc.append(rec)

    for a, t in zip(axes[0], ["axial", "coronal", "sagittal", "crop axial", "crop coronal", "crop sagittal", "z histogram"]):
        a.set_title(f"{t}\n{a.get_title(loc='left')}" if a.get_title(loc="left") else t, fontsize=8, loc="left")
    fig.suptitle(f"{uid}   brain {brain_ml:.0f} ml   crop centre MNI {list(cfg.crop_center)}   red = brain mask, yellow = crop", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"{uid}.png", dpi=80)
    plt.close(fig)
    return qc


def summary(qc: pd.DataFrame, cfg, out: Path):
    slots = sorted(qc.slot.unique())
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))

    ax = axes[0]
    for k, mode in enumerate(MODES):
        data = [qc.loc[qc.slot == s, f"{mode}_brain_median"].dropna() for s in slots]
        pos = np.arange(len(slots)) + (k - 1) * 0.27
        b = ax.boxplot(data, positions=pos, widths=0.22, patch_artist=True, showfliers=True,
                       medianprops={"color": INK}, flierprops={"markersize": 3})
        for p in b["boxes"]:
            p.set(facecolor=COLORS[mode], edgecolor=COLORS[mode], alpha=0.8)
        ax.plot([], [], color=COLORS[mode], lw=6, label=mode)
    ax.set_xticks(range(len(slots)), slots); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Median z inside the brain, per sequence\n(narrow boxes = comparable across studies)", fontsize=9, loc="left")

    for ax, col, title, lines, bins in [
        (axes[1], "brain_ml", "Brain-mask volume (ml), one per study", list(cfg.brain_ml), np.linspace(0, 2600, 53)),
        (axes[2], "brain_in_crop", "Fraction of the brain inside the crop", [1.0], np.linspace(0.8, 1.0, 41)),
        (axes[3], "zero_frac_bbox", "Exact zeros in the nonzero box ('pretrain' reference), per series", [], np.linspace(0, 1, 51)),
    ]:
        vals = qc.drop_duplicates("study_uid")[col] if col != "zero_frac_bbox" else qc[col]
        ax.hist(vals.clip(bins[0], bins[-1]), bins=bins, color="#2a78d6", edgecolor="#fcfcfb", linewidth=1)
        for x in lines:
            ax.axvline(x, color=MUTED, ls="--", lw=1)
        ax.set_title(title, fontsize=9, loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8, colors=INK)
    fig.tight_layout()
    fig.savefig(out / "qc.png", dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", required=True, type=str, help="00 ... 27, with prefix 0")
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"))
    p.add_argument("--n", type=int, default=20, help="random selected studies (already downloaded) to render")
    p.add_argument("--spine", type=int, default=0, help="dropped spine studies to download and render")
    p.add_argument("--uids", nargs="*", default=[], help="specific studies to render (downloaded if missing)")
    p.add_argument("--h5", default=None, help="merged embeddings file to check (default paths.embeddings, else the shards)")
    p.add_argument("--max-z", type=float, default=4.0, help="robust z (log scale, per sequence) above which norm stats are flagged")
    p.add_argument("--min-coverage", type=float, default=0.9, help="brain coverage below which a series is flagged")
    p.add_argument("--flagged", type=int, default=10, help="most severe flagged studies to render (downloaded if missing)")
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("overrides", nargs="*", help="config overrides, e.g. paths.meta=/data/meta preprocess.norm_mask=brain")
    a = p.parse_args()

    cfg = OmegaConf.merge(OmegaConf.load(a.config), {"batch": a.batch, "step": "inspect"}, OmegaConf.from_dotlist(a.overrides))
    out = Path(a.out or f"output/inspection_preprocessing/batch{a.batch}")
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    meta = load_meta(cfg.paths.meta, cfg.batch, cfg.data.splits)
    studies = texts(meta, cfg.selection, out)

    sel = pd.read_csv(cfg.paths.selection) if Path(cfg.paths.selection).exists() else pd.DataFrame(columns=["study_uid"])
    on_disk = [u for u in sel.study_uid.unique() if zip_path(cfg.paths.scratch, u).exists()]
    picks = list(rng.choice(on_disk, min(a.n, len(on_disk)), replace=False)) if on_disk else []
    extra = list(a.uids)

    qc_all = read_qc(cfg, Path(a.h5 or cfg.paths.embeddings))
                                        # qc of every encoded series: outliers in the normalisation stats 
                                        # and low brain coverage, per sequence
    if len(qc_all):
        qc_all = flag_outliers(qc_all, a.max_z, a.min_coverage)
        qc_all.to_csv(out / "qc_norm.csv", index=False)
        per_slot = qc_all.groupby("slot").agg(
            n=("study_uid", "size"),
            mean_p50=("norm_mean", "median"), std_p50=("norm_std", "median"),
            cov_p05=("brain_coverage", lambda x: x.quantile(0.05)), cov_min=("brain_coverage", "min"),
            flag_ratio=("flagged_by", lambda x: x.str.contains("norm_ratio").sum()),
            flag_cov=("flagged_by", lambda x: x.str.contains("coverage").sum()))
        print(f"[qc] per sequence:\n{per_slot.round(3).to_string()}")
        print(f"[qc] {(qc_all['flagged_by'] != '').sum()}/{len(qc_all)} series flagged "
              f"(|robust z| > {a.max_z} or brain coverage < {a.min_coverage}), table: {out / 'qc_norm.csv'}")
        norm_figure(qc_all, out, a.max_z, a.min_coverage)
        worst = qc_all[qc_all["flagged_by"] != ""].sort_values("severity", ascending=False).study_uid.drop_duplicates()
        extra += list(worst[: a.flagged])

    spine_uids = studies.loc[studies.spine, "study_uid"].tolist()
    if a.spine and spine_uids:
        extra += list(rng.choice(spine_uids, min(a.spine, len(spine_uids)), replace=False))
    missing = [u for u in dict.fromkeys(extra) if not zip_path(cfg.paths.scratch, u).exists()]
    if missing:
        failed = download(missing, cfg.batch, cfg.hf.repo, cfg.hf.revision, cfg.paths.scratch_root, cfg.hf.workers)
        extra = [u for u in extra if u not in failed]

    qc = []
    for uid in dict.fromkeys([*picks, *extra]):         # flagged studies may also be among the random picks
        rows = sel[sel.study_uid == uid].to_dict("records") or None
        try:
            qc += render(uid, rows, zip_path(cfg.paths.scratch, uid), cfg.preprocess, out / "img")
            print(f"[inspect] {uid}: {'selected' if rows else 'not selected'}")
        except Exception as e:
            print(f"[inspect] {uid} failed: {e}")

    if qc:
        qc = pd.DataFrame(qc)
        qc["spine_flagged"] = qc.study_uid.isin(spine_uids)
        if len(qc_all):
            qc = qc.merge(qc_all[["study_uid", "slot", "flagged_by"]], on=["study_uid", "slot"], how="left")
        qc.to_csv(out / "qc.csv", index=False)
        summary(qc[~qc.spine_flagged], cfg.preprocess, out)
    print(f"written to {out}")


if __name__ == "__main__":
    main()