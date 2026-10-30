import argparse

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--out_dir", default="./data/meta")
args = ap.parse_args()

path = snapshot_download(
    repo_id="Forithmus/MR-RATE",
    repo_type="dataset",
    local_dir=args.out_dir,
    allow_patterns=["metadata/*.csv", "reports/*.csv", "pathology_labels/*.csv", "splits.csv"],
)
print(f"Downloaded to {path}")