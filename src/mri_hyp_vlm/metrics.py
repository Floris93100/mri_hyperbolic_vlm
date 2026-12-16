### metrics.py: evaluation metrics ###

import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score



@torch.no_grad()
def embed_images(model, loader, device):
    """z_i of every study in the loader, in loader order"""
    return torch.cat([model.embed_image(model.image(x.to(device), m.to(device)).float()) for x, m, _ in loader])


@torch.no_grad()
def embed_sentences(model, tokenizer, sentences, device):
    """z_t of a list of prompt sentences"""
    tokens = tokenizer(sentences, padding=True, return_tensors="pt").to(device)
    return model.embed_text(model.text(tokens).float())


@torch.no_grad()
def embed_reports(model, loader, device):
    """z_t of every report in the loader, in loader order"""
    return torch.cat([model.embed_text(model.text(tokens.to(device)).float()) for _, _, tokens in loader])


@torch.no_grad()
def group_auroc(model, tokenizer, loader, cfg, device):
    """validation Macro AUROC over the PP groups used for: class score, standardized per class, max over the group's members"""
    model.eval()
    prompts = json.load(open(cfg.paths.prompts))["pathologies"] 
    groups = json.load(open(cfg.paths.groups))             
    labels = pd.read_csv(cfg.paths.group_labels, index_col="study_uid").reindex(loader.dataset.uids)

    names = list(prompts)
    zi = embed_images(model, loader, device)
    pos = embed_sentences(model, tokenizer, [prompts[n]["positive"] for n in names], device)
    neg = embed_sentences(model, tokenizer, [prompts[n]["negative"] for n in names], device)
    s = model.similarity(zi, pos) - model.similarity(zi, neg)    
                                        # s_c(i) = kappa(i, t+_c) − kappa(i, t−_c)
    s = ((s - s.mean(0)) / s.std(0)).cpu().numpy()                 
                                        # s~_c = (s_c − mean_c) / std_c
    column = {n: k for k, n in enumerate(names)}
    
    aucs = {}
    for g in cfg.eval.groups:
        known = labels[g].notna().to_numpy()                       
                                        # studies without merged labels are skipped
        score = s[:, [column[n] for n in groups[g]]].max(1)        # g(i) = max_{c in group}(s~_c(i))
        aucs[g] = float(roc_auc_score(labels[g][known].astype(int), score[known]))
    
    auroc = float(np.mean(list(aucs.values()))) 
                                        # macro AUROC = mean over the 7 groups
    return auroc, aucs         


@torch.no_grad()
def class_scores(model, zi, pos, neg):
    """s_c(i) = kappa(i, t+_c) - kappa(i, t-_c), shape (N, C)"""
    return model.similarity(zi, pos) - model.similarity(zi, neg)


def group_scores(s, names, groups, group_names):
    """g(i) = max over the group's members of the standardized class score, shape (N, G)"""
    column = {n: k for k, n in enumerate(names)}
    return np.stack([s[:, [column[n] for n in groups[g]]].max(1) for g in group_names], axis=1)


def auroc_columns(y, s):
    """AUROC per column of y (N, K) and s (N, K)"""
    aucs = []
    for k in range(y.shape[1]):
        known = ~np.isnan(y[:, k])
        yk = y[known, k]
        aucs.append(roc_auc_score(yk, s[known, k]) if 0 < yk.sum() < len(yk) else np.nan)
    return np.array(aucs)


@torch.no_grad()
def recall_at_k(sim, text_ids, ks):
    """R@K both ways; sim[i, j] = kappa(image i, report j)"""
    same = torch.as_tensor(text_ids[:, None] == text_ids[None, :], device=sim.device)
                                        # same[i, j]: report j has the same text as report i
    out = {}
    for direction, S in (("i2t", sim), ("t2i", sim.T)):
        best = S.masked_fill(~same, -torch.inf).max(1).values
                                        # best score among the correct candidates
        rank = (S > best[:, None]).sum(1)
                                        # candidates scored above it
        for k in ks:
            out[f"{direction}_R@{k}"] = (rank < k).float().mean().item()
                                        # R@K = mean 1[rank < K]
    return out


def paired_bootstrap(y, s_a, s_b, patients, n_boot=1000, seed=0):
    """AUROC(a) - AUROC(b) per column on n_boot patient resamples, s_a, s_b: (seeds, N, K)"""
    rng = np.random.default_rng(seed)
    rows = list(pd.Series(np.arange(len(patients))).groupby(patients).indices.values())
                                        # the study rows of each patient
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(len(rows), size=len(rows))
                                        # patients drawn with replacement
        idx = np.concatenate([rows[p] for p in pick])
        auc_a = np.mean([auroc_columns(y[idx], s[idx]) for s in s_a], axis=0)
                                        # AUROC per seed, then mean over seeds
        auc_b = np.mean([auroc_columns(y[idx], s[idx]) for s in s_b], axis=0)
        diffs.append(auc_a - auc_b)
    return np.array(diffs)