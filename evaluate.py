### evaluate.py: evaluation and analyses ###

import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from types import SimpleNamespace
from transformers import BertTokenizerFast # type: ignore

from mri_hyp_vlm.analysis.runs import load_model, find_runs, groups_from_classes
from mri_hyp_vlm.dataset import make_loader
from mri_hyp_vlm.metrics import (auroc_columns, class_scores, embed_images, embed_reports, embed_sentences,
                                 group_scores, paired_bootstrap, recall_at_k)
from mri_hyp_vlm.analysis.geometry_check import geometry_check
from mri_hyp_vlm.analysis.hierarchy_errors import hierarchy
from mri_hyp_vlm.analysis.sequence_drop import sequence_drop
from mri_hyp_vlm.analysis.spatial import spatial
from mri_hyp_vlm.analysis.complexity import complexity



def load_labels(cfg, uids, classes):
    """Group labels, class labels and patient ids, in loader order"""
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


def setup(cfg):
    """load context and setup for analyses"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained(cfg.model.text_encoder, do_lower_case=True)
    prompt_file = json.load(open(cfg.paths.prompts))
    prompts = prompt_file["pathologies"]
    names = list(prompts)               # all prompt classes
    groups = json.load(open(cfg.paths.groups))
    classes = [n for n in names if n not in groups["PP_Spinal"] and n not in cfg.eval.drop_classes]

    context = SimpleNamespace(
        device=device, 
        tokenizer=tokenizer,
        val_loader=make_loader(cfg, "val", tokenizer, train=False),
        loader=make_loader(cfg, cfg.eval.split, tokenizer, train=False),
                                        # the split that is scored (eval.split)
        prompts=prompts, 
        group_prompts=prompt_file.get("groups", {}),
                                        # group sentence pairs, only needed by hierarchy
        groups=groups, 
        group_names=list(cfg.eval.groups),
        names=names, 
        classes=classes, 
        keep=[names.index(n) for n in classes],
        ks=list(cfg.eval.ks), 
        n_boot=cfg.eval.n_boot, 
        cache={},
    )
    
    context.y_names = pd.read_csv(cfg.paths.class_labels, index_col="study_uid").reindex(context.loader.dataset.uids)[context.names].to_numpy(float)
                                        # labels for all prompt classes
    context.y_group, context.y_class, context.patients = load_labels(cfg, context.loader.dataset.uids, classes)
    context.y_cgroup = groups_from_classes(context.y_class, context.classes, context.groups, context.group_names)
                                        # group truth from the per-class labels
    context.prevalence = train_prevalence(cfg, classes)
    context.text_ids = pd.factorize(context.loader.dataset.text)[0]
                                        # identical report texts share an id
    print(1 - len(np.unique(context.text_ids)) / len(context.text_ids), f"fraction of repeated reports in {cfg.eval.split}")
    return context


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


def classification_retrieval(cfg, ctx, runs, out):
    """classification group/class AUROC and R@K per seed, returns the per-seed results and the scores"""
    rows, scores = [], {}
    for run, dirs in runs.items():
        print(f"{run}: {len(dirs)} runs", *dirs, sep="\n  ")
        scores[run] = {"group": [], "class": []}
        
        for run_dir in dirs:
            model = load_model(run_dir, ctx.device)
            
            s, sim = score_run(model, ctx.tokenizer, ctx.val_loader, ctx.loader, ctx.prompts, ctx.names, ctx.device)
            
            s_group = group_scores(s, ctx.names, ctx.groups, ctx.group_names)
            s_class = s[:, ctx.keep]
            
            auc_group = auroc_columns(ctx.y_group, s_group)
            auc_class = auroc_columns(ctx.y_class, s_class)
            
            recall = recall_at_k(sim, ctx.text_ids, ctx.ks)
            
            rows.append({
                "run": run,
                "dir": run_dir,
                "macro_auroc": np.nanmean(auc_group),
                "class_macro_auroc": np.nanmean(auc_class),
                **dict(zip(ctx.group_names, auc_group)),
                **dict(zip(ctx.classes, auc_class)),
                **recall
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
    return per_seed, scores


def bootstrap_contrasts(cfg, ctx, per_seed, scores, out):
    """Seed-averaged difference and paired bootstrap CI"""
    levels = [
        ("group", ctx.y_group, ctx.group_names, "macro_auroc"),     
                                        # 7 PP groups
        ("class", ctx.y_class, ctx.classes, "class_macro_auroc"),   
                                        # 27 classes
    ]
    
    contrasts = []
    for a, b in cfg.eval.contrasts:
        for level, y, keys, macro in levels:
            draws = paired_bootstrap(
                y, 
                np.stack(scores[a][level]), 
                np.stack(scores[b][level]),
                ctx.patients, 
                cfg.eval.n_boot
            )                           # (n_boot, K)
            
            columns = {macro: np.nanmean(draws, axis=1), **dict(zip(keys, draws.T))}
                                        # macro difference = mean over columns within a resample
            for metric, d in columns.items():
                va = per_seed.loc[per_seed.run == a, metric].to_numpy()
                vb = per_seed.loc[per_seed.run == b, metric].to_numpy()
                
                diff = va.mean() - vb.mean()            
                                        # seed-averaged difference on the full test set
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


def evaluate(cfg, out: Path):
    todo = list(cfg.eval.analyses)

    ctx = setup(cfg)
    runs = {name: find_runs(patterns) for name, patterns in cfg.eval.runs.items()}

    if "classification" in todo or "bootstrap" in todo:
        per_seed, scores = classification_retrieval(cfg, ctx, runs, out)
    if "bootstrap" in todo:
        bootstrap_contrasts(cfg, ctx, per_seed, scores, out)
    if "geometry" in todo:
        geometry_check(cfg, ctx, runs, out)
    if "hierarchy" in todo:
        hierarchy(cfg, ctx, runs, out)
    if "complexity" in todo:
        complexity(cfg, ctx, runs, out)
    if "sequences" in todo:
        sequence_drop(cfg, ctx, runs, out)
    if "spatial" in todo:
        spatial(cfg, ctx, runs, out)