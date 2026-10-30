import argparse
import glob
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta_dir", default="./data/meta")
d = ap.parse_args().meta_dir

meta = pd.concat(map(pd.read_csv, sorted(glob.glob(f"{d}/metadata/*.csv"))), ignore_index=True)
splits = pd.read_csv(f"{d}/splits.csv")
labels_path = f"{d}/pathology_labels/mrrate_labels.csv"


def title(t):
    print(f"\n== {t} ==")


title("Size")
print(f"patients {meta.patient_uid.nunique():,}   studies {meta.study_uid.nunique():,}   series {len(meta):,}")

title("Series per sequence and plane")
print(pd.crosstab(meta.classified_modality, meta.acquisition_plane, margins=True))

# one row per study, True if the sequence is present
present = pd.crosstab(meta.study_uid, meta.classified_modality) > 0
title("Studies with each sequence")
print((100 * present.mean()).round(1).astype(str) + " %")

title("Most common sequence combinations per study")
combos = present.apply(lambda r: "+".join(present.columns[r]), axis=1)
print(combos.value_counts().head(10))

title("Split sizes (studies)")
print(splits.split.value_counts())

if os.path.exists(labels_path):
    labels = pd.read_csv(labels_path).set_index("study_uid")
    title("Pathology label prevalence (% of studies)")
    print((100 * labels.mean()).round(1).sort_values(ascending=False).to_string())
    print(f"\nstudies with no positive label: {100 * (labels.sum(axis=1) == 0).mean():.1f} %")