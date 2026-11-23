import glob
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from omegaconf import OmegaConf
from types import SimpleNamespace

from mri_hyp_vlm.model import VLM
from mri_hyp_vlm.geometry import embed, similarity


@torch.no_grad()
def image_u(model, loader, device, drop=()):
    """Encoder outputs u_I in loader order, slots in drop are masked out (m_s = 0)"""
    us = []
    for x, m, _ in loader:
        m = m.clone()
        m[:, list(drop)] = False
        us.append(model.image(x.to(device), m.to(device)).float())
    return torch.cat(us)


@torch.no_grad()
def text(ctx, model, sentences):
    """Encoder outputs u_T of a list of sentences"""
    tokens = ctx.tokenizer(list(sentences), padding=True, return_tensors="pt").to(ctx.device)
    u_T = model.text(tokens).float()
    return u_T


@torch.no_grad()
def encode_run(ctx, run_dir):
    """Tangent vectors u of one run, computed once and cached in ctx"""
    if run_dir not in ctx.cache:
        model = load_model(run_dir, ctx.device)

        ctx.cache[run_dir] = SimpleNamespace(
            geometry=model.geometry,
            c=model.c.detach(),         # curvature in L, c_a in E
            alpha_i=model.log_alpha_img.exp().detach(),
            alpha_t=model.log_alpha_txt.exp().detach(),
            img=image_u(model, ctx.loader, ctx.device),             
                                        # (N, d) studies of eval.split
            img_val=image_u(model, ctx.val_loader, ctx.device),     
                                        # (N_val, d) for standardizing
            rep=torch.cat([model.text(t.to(ctx.device)).float() for _, _, t in ctx.loader]),
                                        # loader already tokenized (truncated to max_tokens)
                                        # (N, d) each study's own report
            pos=text(ctx, model, [ctx.prompts[n]["positive"] for n in ctx.names]),
            neg=text(ctx, model, [ctx.prompts[n]["negative"] for n in ctx.names]),
            gpos=text(ctx, model, [ctx.group_prompts[g]["positive"] for g in ctx.group_names]) if ctx.group_prompts else None,
            gneg=text(ctx, model, [ctx.group_prompts[g]["negative"] for g in ctx.group_names]) if ctx.group_prompts else None,
        )
        
        del model
        torch.cuda.empty_cache()
    
    return ctx.cache[run_dir]


def z_img(r, u, geometry=None):
    return embed(u, geometry or r.geometry, r.alpha_i, r.c)


def z_txt(r, u, geometry=None):
    return embed(u, geometry or r.geometry, r.alpha_t, r.c)


@torch.no_grad()
def raw_score(u_I, run, u_pos, u_neg, geometry=None):
    zi = z_img(run, u_I, geometry)
    zt_pos = z_txt(run, u_pos, geometry)
    zt_neg = z_txt(run, u_neg, geometry)
    score = (similarity(zi, zt_pos, geometry, run.c) 
             - similarity(zi, zt_neg, geometry, run.c))
                                        # s = kappa(i, t+) - kappa(i, t-)
    return score


@torch.no_grad()
def scores(r, u_img, u_pos, u_neg, u_img_val, geometry=None):
    """Standardized s~ = (kappa(i, t+) - kappa(i, t-) - mu_val) / sigma_val"""
    g = geometry or r.geometry

    s_val = raw_score(u_img_val, r, u_pos, u_neg, g)
    scores = ((raw_score(u_img, r, u_pos, u_neg, g) - s_val.mean(0)) / s_val.std(0)).cpu().numpy()
    return scores


def groups_from_classes(ctx):
    """Group truth from the per-class labels, positive if any member class is"""
    y = pd.DataFrame(ctx.y_class, columns=ctx.classes)
    return np.stack([y[[n for n in ctx.groups[g] if n in ctx.classes]].max(axis=1, skipna=True).to_numpy()
                     for g in ctx.group_names], axis=1)


@torch.no_grad()
def report_rank(sim, text_ids):
    """Rank of each study's own report among all reports"""
    same = torch.as_tensor(text_ids[:, None] == text_ids[None, :], device=sim.device)
    best = sim.masked_fill(~same, -torch.inf).max(1).values
    return (sim > best[:, None]).sum(1).cpu().numpy()


def ci(draws):
    """95% percentile interval of bootstrap draws"""
    return np.nanpercentile(draws, [2.5, 97.5])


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