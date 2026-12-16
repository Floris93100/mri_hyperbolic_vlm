### losses.py: contrastive and entailment losses ###

import torch
import torch.nn.functional as F

from mri_hyp_vlm.geometry import EPS, time_component



def contrastive_loss(sim, tau):
    """Symmetric contrastive loss (CLIP), sim[i, j] = image i, text j similarity"""
    logits = sim / tau                  # kappa(x_i, y_j) / tau
    target = torch.arange(len(sim), device=sim.device)
    L_con = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                                        # L_con = (CE(logits, i) + CE(logits.T, i)) / 2
    return L_con


def half_aperture(t, c, K):
    """Half-aperture of the cone of each report embedding t"""
    ratio = 2 * K / (c.sqrt() * t.norm(dim=-1).clamp_min(EPS))    
                                        # L: 2K/(sqrt(c)||t_s||),  E: R/||t|| with R = 2K/sqrt(c_a)
    return torch.asin(ratio.clamp(max=1 - EPS))                   


def exterior_angle(t, i, geometry, c):
    """Angle at t between the ray origin -> t and t -> i"""
    if geometry == "lorentz":
        t_time = time_component(t, c).squeeze(-1)
        i_time = time_component(i, c).squeeze(-1)
        c_inner = c * ((t * i).sum(-1) - t_time * i_time)                     
                                        # c * <t,i>_L
        cos = (i_time + t_time * c_inner) / (
            t.norm(dim=-1) * torch.sqrt((c_inner ** 2 - 1).clamp_min(EPS))
            )                           # MERU Eq. 11
    else:
        diff = i - t
        diff_norm = (diff ** 2).sum(-1).clamp_min(EPS).sqrt()
        cos = (t * diff).sum(-1) / (t.norm(dim=-1).clamp_min(EPS) * diff_norm)  
                                        # <t, i−t> / (||t|| ||i−t||)
    return torch.acos(cos.clamp(-1 + EPS, 1 - EPS))


def entailment_loss(t, i, geometry, c, K):
    """Push every image inside the cone of its own report"""
    L_ent = F.relu(exterior_angle(t, i, geometry, c) - half_aperture(t, c, K)).mean()   
                                        # max(0, ext − aper)
    return L_ent
                                        