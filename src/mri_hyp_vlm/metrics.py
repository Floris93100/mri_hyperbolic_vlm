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
def group_auroc(model, tokenizer, loader, cfg, device):
    """Macro AUROC over the PP groups: class score, standardized per class, max over the group's members"""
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