import argparse
import glob
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta_dir", default="./data/meta")
d = ap.parse_args().meta_dir
pd.set_option("display.width", 300)

meta = pd.concat(map(pd.read_csv, sorted(glob.glob(f"{d}/metadata/*.csv"))), ignore_index=True).copy()
splits = pd.read_csv(f"{d}/splits.csv")
labels_path = f"{d}/pathology_labels/mrrate_labels.csv"
SEQS = ["T1w", "T2w", "FLAIR", "SWI"]


def title(t):
    print(f"\n== {t} ==")


def combos(df):
    """Sequence combination per study, counted over the series in df."""
    present = pd.crosstab(df.study_uid, df.classified_modality) > 0
    return present.apply(lambda r: "+".join(present.columns[r]), axis=1).value_counts()


title("Size")
print(f"patients {meta.patient_uid.nunique():,}   studies {meta.study_uid.nunique():,}   series {len(meta):,}")

title("Series per sequence and plane")
print(pd.crosstab(meta.classified_modality, meta.acquisition_plane, margins=True))

present = pd.crosstab(meta.study_uid, meta.classified_modality) > 0
title("Studies with each sequence")
print((100 * present.mean()).round(1).astype(str) + " %")

title("Most common sequence combinations per study (any plane)")
print(combos(meta).head(10))

title("Most common sequence combinations per study (axial series only)")
ax = meta[meta.acquisition_plane == "AXIAL"]
print(combos(ax).head(10))
print(f"studies without any axial series: {meta.study_uid.nunique() - ax.study_uid.nunique():,}")

meta["dim"] = meta.MRAcquisitionType.fillna("missing")
seq = meta[meta.classified_modality.isin(SEQS)]

title("Series 2D vs 3D per sequence and plane")
print(pd.crosstab([seq.classified_modality, seq.acquisition_plane], seq.dim, margins=True))

title("Per study: which version of each sequence is available")
rows = {}
for m in SEQS:
    s = seq[seq.classified_modality == m]
    has_3d = set(s[s.dim == "3D"].study_uid)
    has_ax = set(s[s.acquisition_plane == "AXIAL"].study_uid)
    rows[m] = {
        "studies": s.study_uid.nunique(),
        "with 3D": len(has_3d),
        "with axial": len(has_ax),
        "only 2D non-axial": s.study_uid.nunique() - len(has_3d | has_ax),
    }
print(pd.DataFrame(rows).T.to_string())

title("Split sizes (studies)")
print(splits.split.value_counts())

if os.path.exists(labels_path):
    labels = pd.read_csv(labels_path).set_index("study_uid")
    title("Pathology label prevalence (% of studies)")
    print((100 * labels.mean()).round(1).sort_values(ascending=False).to_string())
    print(f"\nstudies with no positive label: {100 * (labels.sum(axis=1) == 0).mean():.1f} %")