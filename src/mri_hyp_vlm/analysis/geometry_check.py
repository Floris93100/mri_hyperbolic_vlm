import numpy as np
import pandas as pd
import torch

from mri_hyp_vlm.geometry import EPS, exp_map0, origin_distance, similarity, time_component
from mri_hyp_vlm.metrics import auroc_columns, group_scores, paired_bootstrap, recall_at_k
from mri_hyp_vlm.analysis.runs import encode_run, z_img, z_txt, scores, ci 



def curvature_curve(run_dir, tag="scalar/c"):
    """Logged c per step, from the run's TensorBoard file"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
                                        # 0 = keep every step
    acc.Reload()
    events = acc.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])


@torch.no_grad()
def distortion(a, b, c):
    """xi_d = d_L(expm0 a, expm0 b) / ||a - b||, row by row, in float64"""
    a, b, c = a.double(), b.double(), c.double()
    x, y = exp_map0(a, c), exp_map0(b, c)
    
    inner = (x * y).sum(-1) - (time_component(x, c) * time_component(y, c)).squeeze(-1)
                                        # <x, y>_L
    d_L = torch.acosh((-c * inner).clamp_min(1 + 1e-12)) / c.sqrt()
    
    xi_d = d_L / (a - b).norm(dim=-1).clamp_min(EPS)
    return xi_d


def classification(ctx, r, geometry=None):
    """Group/class macro AUROC and R@K of one encoded run, optionally with another kappa"""
    g = geometry or r.geometry
    s = scores(r, r.img, r.pos, r.neg, r.img_val, g)
    s_group = group_scores(s, ctx.names, ctx.groups, ctx.group_names)
    
    auc_g = auroc_columns(ctx.y_group, s_group)
    auc_c = auroc_columns(ctx.y_class, s[:, ctx.keep])
    
    sim = similarity(z_img(r, r.img, g), z_txt(r, r.rep, g), g, r.c)
    
    r_at_k = recall_at_k(sim, ctx.text_ids, ctx.ks)
    
    metrics = {
        "macro_auroc": np.nanmean(auc_g), 
        "class_macro_auroc": np.nanmean(auc_c),
        **dict(zip(ctx.group_names, auc_g)),
        **r_at_k,
    }
    return metrics, s_group


def geometry_check(cfg, ctx, runs, out):
    K = cfg.loss.K

    curves = []
    for name in cfg.eval.no_expmap_runs:
        for run_dir in runs[name]:
            step, c = curvature_curve(run_dir)
            curves.append(pd.DataFrame({"run": name, "dir": run_dir, "step": step, "c": c}))
    pd.concat(curves).to_csv(out / "curvature.csv", index=False)

    # where the embeddings sit, cone saturation, distortion
    rows, radii = [], []
    for name in cfg.eval.geometry_runs:
        for run_dir in runs[name]:
            r = encode_run(ctx, run_dir)
            assert r.geometry != "sphere", "no radii or cones on the sphere"
            
            zi = z_img(r, r.img) 
            zt = z_txt(r, r.rep)
            rho_i = origin_distance(zi, r.geometry, r.c)  
            rho_t = origin_distance(zt, r.geometry, r.c)
                                        # rho = d(0, z) = alpha ||u||
            sqrt_c = r.c.sqrt()
            
            row = {
                "run": name, 
                "dir": run_dir, 
                "geometry": r.geometry, 
                "c": r.c.item(),
                "rho_img_median": rho_i.median().item(),
                "rho_rep_median": rho_t.median().item(),
                "frac_report_closer": (rho_t < rho_i).float().mean().item(),
                                        # own report closer to the origin than its image
                "sqrt_c_rho_img_median": (sqrt_c * rho_i).median().item(),
                "sqrt_c_rho_rep_median": (sqrt_c * rho_t).median().item(),
                                        # operating point, only meaningful in L
                "cone_saturated": (sqrt_c * zt.norm(dim=-1) <= 2 * K).float().mean().item(),
                                        # L: sqrt(c)||t_s|| <= 2K,  E: sqrt(c_a)||t|| <= 2K
            }
            
            if r.geometry == "lorentz":
                v_i = r.alpha_i * r.img, 
                v_t = r.alpha_t * r.rep # tangent vectors at the origin
                
                j = torch.randperm(len(v_t), generator=torch.Generator().manual_seed(0)).to(v_t.device)
                
                for pairs, b in {"matched": v_t, "random": v_t[j]}.items():
                    xi = distortion(v_i, b, r.c)
                    row[f"xi_{pairs}_median"] = xi.median().item()
                    row[f"xi_{pairs}_p95"] = xi.quantile(0.95).item()
            
            rows.append(row)
            radii.append(pd.DataFrame({
                "run": name, 
                "dir": run_dir,
                "image": rho_i.cpu().numpy(), 
                "report": rho_t.cpu().numpy()
            }))                         # one row per study: its image and its own report
                                        
    pd.DataFrame(rows).to_csv(out / "geometry.csv", index=False)
    pd.concat(radii).to_csv(out / "radii.csv", index=False)

    # removing the exponential map: kappa = -||alpha u_i - alpha u_t||
    rows, contrasts = [], []
    for name in cfg.eval.no_expmap_runs:
        
        s_l, s_e = [], []
        for run_dir in runs[name]:
            r = encode_run(ctx, run_dir)
            
            m_l, sg_l = classification(ctx, r)
            m_e, sg_e = classification(ctx, r, geometry="euclidean")
            
            rows += [{"run": name, "dir": run_dir, "kappa": "lorentz", **m_l},
                     {"run": name, "dir": run_dir, "kappa": "no_expmap", **m_e}]
            
            s_l.append(sg_l)
            s_e.append(sg_e)
            
        # draws = np.nanmean(paired_bootstrap(ctx.y_group, np.stack(s_l), np.stack(s_e), ctx.patients, ctx.n_boot), axis=1)
        
        # per_seed = pd.DataFrame(rows)
        
        # va = per_seed[(per_seed.run == name) & (per_seed.kappa == "lorentz")].macro_auroc.to_numpy()
        # vb = per_seed[(per_seed.run == name) & (per_seed.kappa == "no_expmap")].macro_auroc.to_numpy()
        
        # lo, hi = ci(draws)
        
        # contrasts.append({
        #     "run": name, 
        #     "metric": "macro_auroc", 
        #     "diff": va.mean() - vb.mean(),
        #     "ci_low": lo, 
        #     "ci_high": hi,
        #     "seeds_agree": bool(np.all(np.sign(va - vb) == np.sign(va.mean() - vb.mean())))
        # })
        
    pd.DataFrame(rows).to_csv(out / "no_expmap_per_seed.csv", index=False)
    # pd.DataFrame(contrasts).to_csv(out / "no_expmap_contrast.csv", index=False)