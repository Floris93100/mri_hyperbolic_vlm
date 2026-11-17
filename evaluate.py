import glob
import json
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from omegaconf import OmegaConf
from transformers import BertTokenizerFast

from mri_hyp_vlm.model import VLM
from mri_hyp_vlm.dataset import make_loader
from mri_hyp_vlm.metrics import (auroc_columns, class_scores, embed_images, embed_reports, embed_sentences,
                                 group_scores, paired_bootstrap, recall_at_k)



def load_model(run_dir, device):
    """Trained model of one run, built from the run's own config"""
    used_cfg = OmegaConf.load(Path(run_dir) / ".hydra" / "config.yaml")
    model = VLM(used_cfg).to(device)
    model.load_state_dict(torch.load(Path(run_dir) / "last.pt", map_location=device))
    return model.eval()


def find_runs(patterns):
    """Latest finished run per seed folder (last time folder with last.pt), sorted by seed folder"""
    patterns = [patterns] if isinstance(patterns, str) else patterns
    latest = {}
    for d in sorted((d for p in patterns for d in glob.glob(p)), key=lambda d: Path(d).name):
                                        # time folders YYYYMMDD-HHMMSS sort in time order
        if (Path(d) / "last.pt").exists():
            latest[Path(d).parent.name] = d
                                        # a later time overwrites an earlier one
    return [latest[k] for k in sorted(latest)]


def load_labels(cfg, uids, classes):
    """Group labels (majority vote), class labels (Qwen) and patient ids, in loader order"""
    y_group = pd.read_csv(cfg.paths.group_labels, index_col="study_uid").reindex(uids)[list(cfg.eval.groups)]
    y_class = pd.read_csv(cfg.paths.class_labels, index_col="study_uid").reindex(uids)[classes]
    patients = pd.read_csv(Path(cfg.paths.meta) / "splits.csv", index_col="study_uid").patient_uid.reindex(uids)
    
    return y_group.to_numpy(float), y_class.to_numpy(float), patients.to_numpy()


def train_prevalence(cfg, classes):
    """Fraction of positive train studies per class"""
    studies = pd.read_csv(Path(cfg.paths.dataset) / "studies.csv", index_col="study_uid")
    labels = pd.read_csv(cfg.paths.class_labels, index_col="study_uid")
    pi_c = labels.reindex(studies.index[studies.split == "train"])[classes].mean().to_numpy()
                                        # pi_c = #positive / #labelled train studies
    return pi_c

@torch.no_grad()
def score_run(model, tokenizer, val_loader, test_loader, prompts, names, device):
    """Standardized class scores on test (val statistics) and the test image-report similarity"""
    pos = embed_sentences(model, tokenizer, [prompts[n]["positive"] for n in names], device)
    neg = embed_sentences(model, tokenizer, [prompts[n]["negative"] for n in names], device)
    s_val = class_scores(model, embed_images(model, val_loader, device), pos, neg)
    zi = embed_images(model, test_loader, device)
    s = (class_scores(model, zi, pos, neg) - s_val.mean(0)) / s_val.std(0)
                                        # s~_c = (s_c - mu_c^val) / sigma_c^val
    sim = model.similarity(zi, embed_reports(model, test_loader, device))
                                        # kappa(image i, report j), (N, N)
    return s.cpu().numpy(), sim


def evaluate(cfg, out: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained(cfg.model.text_encoder, do_lower_case=True)
    val_loader = make_loader(cfg, "val", tokenizer, train=False)
    test_loader = make_loader(cfg, cfg.eval.split, tokenizer, train=False)

    prompts = json.load(open(cfg.paths.prompts))["pathologies"]
    groups = json.load(open(cfg.paths.groups))
    names = list(prompts)               # all prompt classes
    classes = [n for n in names if n not in groups["PP_Spinal"] and n not in cfg.eval.drop_classes]
    keep = [names.index(n) for n in classes]
    
    y_group, y_class, patients = load_labels(cfg, test_loader.dataset.uids, classes)
    text_ids = pd.factorize(test_loader.dataset.text)[0]
                                        # identical report texts share an id
    print(1 - len(np.unique(text_ids)) / len(text_ids), "fraction of repeated reports in the test set")
    
    # zero-shot retrieval and R@k                                
    rows, scores = [], {}
    for run, patterns in cfg.eval.runs.items():
        dirs = find_runs(patterns)
        print(f"{run}: {len(dirs)} runs", *dirs, sep="\n  ")
        
        scores[run] = {"group": [], "class": []}
        for run_dir in dirs:
            model = load_model(run_dir, device)
            
            s, sim = score_run(model, tokenizer, val_loader, test_loader, prompts, names, device)
            s_group = group_scores(s, names, groups, cfg.eval.groups)
            s_class = s[:, keep]
            
            auc_group = auroc_columns(y_group, s_group)
            auc_class = auroc_columns(y_class, s_class)
            
            rows.append({
                "run": run, 
                "dir": run_dir,
                "macro_auroc": np.nanmean(auc_group),         
                "class_macro_auroc": np.nanmean(auc_class),   
                **dict(zip(cfg.eval.groups, auc_group)), 
                **dict(zip(classes, auc_class)),
                **recall_at_k(sim, text_ids, cfg.eval.ks)
            })
            
            scores[run]["group"].append(s_group)
            scores[run]["class"].append(s_class)
            
            print(f"{run} {run_dir}: macro AUROC {rows[-1]['macro_auroc']:.4f}")
            del model, sim
            torch.cuda.empty_cache()
        
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    summary = per_seed.drop(columns="dir").groupby("run", sort=False).agg(["mean", "std"])
                                    # mean and std over all seeds
    summary.to_csv(out / "summary.csv")
    
    # seed-averaged difference and paired bootstrap CI
    levels = [
        ("group", y_group, list(cfg.eval.groups), "macro_auroc"),
                                        # 7 PP groups
        ("class", y_class, classes, "class_macro_auroc")
                                        # 27 classes
    ]
    
    contrasts = []
    for a, b in cfg.eval.contrasts:
        for level, y, keys, macro in levels:
            draws = paired_bootstrap(
                                    y, 
                                    np.stack(scores[a][level]), 
                                    np.stack(scores[b][level]),
                                    patients, cfg.eval.n_boot
                                )       # (n_boot, K)
            columns = {macro: np.nanmean(draws, axis=1), **dict(zip(keys, draws.T))}
                                        # macro difference = mean over columns within a resample
            for metric, d in columns.items():
                va = per_seed.loc[per_seed.run == a, metric].to_numpy()
                vb = per_seed.loc[per_seed.run == b, metric].to_numpy()
                diff = va.mean() - vb.mean()            # seed-averaged difference on the full test set
                
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                
                contrasts.append({
                    "contrast": f"{a} - {b}", 
                    "metric": metric, 
                    "diff": diff,
                    "ci_low": lo, 
                    "ci_high": hi,
                    "seeds_agree": bool(np.all(np.sign(va - vb) == np.sign(diff)))
                    })
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)
    