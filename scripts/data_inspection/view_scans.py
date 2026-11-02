import argparse
import gzip
import zipfile
import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from pathlib import Path

matplotlib.use("Agg")

ap = argparse.ArgumentParser()
ap.add_argument("zips", nargs="+")
ap.add_argument("--out", default="scan_pngs")
args = ap.parse_args()
Path(args.out).mkdir(parents=True, exist_ok=True)

for zip_path in args.zips:
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".nii.gz") or name.endswith("-mask.nii.gz"):
                continue
            img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(name))))
            vol = img.get_fdata(dtype=np.float32)
            dx, dy, dz = img.header.get_zooms()[:3]
            x, y, z = (n // 2 for n in vol.shape)
            lo, hi = np.percentile(vol, [1, 99])

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            views = [("sagittal", vol[x], dz / dy), ("coronal", vol[:, y], dz / dx), ("axial", vol[:, :, z], dy / dx)]
            for ax, (title, slice_2d, aspect) in zip(axes, views):
                ax.imshow(np.rot90(slice_2d), cmap="gray", vmin=lo, vmax=hi, aspect=aspect)
                ax.set_title(title)
                ax.axis("off")
            scan = Path(name).name.removesuffix(".nii.gz")
            fig.suptitle(scan)
            fig.savefig(Path(args.out) / f"{scan}.png", dpi=80, bbox_inches="tight")
            plt.close(fig)
            print(scan)