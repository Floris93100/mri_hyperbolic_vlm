import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from mri_hyp_vlm.metrics import auroc_columns
from mri_hyp_vlm.analysis.runs import encode_run, scores

def ap_skill(y, s):
    """(AP - pi) / (1 - pi) per column, pi = prevalence in the scored split"""
    out = []
    for k in range(y.shape[1]):
        known = ~np.isnan(y[:, k])
        yk = y[known, k]
        pi = yk.mean()

        out.append((average_precision_score(yk, s[known, k]) - pi) / (1 - pi) if 0 < yk.sum() < len(yk) else np.nan)
    
    return np.array(out)


def spatial(cfg, ctx, runs, out):
    tag = {n: t for t, names in cfg.eval.extent.items() for n in names}
    untagged = [n for n in ctx.classes if n not in tag]
    if untagged:
        print("no extent tag for:", untagged)

    side_of = {t: side for side, tags in cfg.eval.extent_test.items() for t in tags}
    side = np.array([side_of.get(tag.get(n)) for n in ctx.classes], dtype=object)
                                        # small / large / None (variant, untagged)
    small, large = side == "small", side == "large"
    
    n_pos = np.nansum(ctx.y_class, axis=0)
    n_known = (~np.isnan(ctx.y_class)).sum(0)

    tables, gaps = [], []
    for name in cfg.eval.ablation_runs:
        
        auc, ap = [], []
        for run_dir in runs[name]:
            r = encode_run(ctx, run_dir)
            score_class = scores(r, r.img, r.pos, r.neg, r.img_val)[:, ctx.keep]
            
            auc.append(auroc_columns(ctx.y_class, score_class))
            ap.append(ap_skill(ctx.y_class, score_class))
            
        tables.append(pd.DataFrame({
            "run": name, 
            "class": ctx.classes, 
            "extent": [tag.get(n) for n in ctx.classes],
            "test": side,
            "train_prevalence": ctx.prevalence, 
            "n_known": n_known.astype(int),
            "n_pos": n_pos.astype(int),
            "auroc_mean": np.mean(auc, axis=0), 
            "auroc_sd": np.std(auc, axis=0, ddof=1),
            "ap_skill_mean": np.mean(ap, axis=0)
        }))

        for metric, m in (("auroc", np.array(auc)), ("ap_skill", np.array(ap))):
            gap = np.nanmean(m[:, small], 1) - np.nanmean(m[:, large], 1)
                                        # mean over small classes - mean over large classes, per seed
            gaps.append({
                "run": name,
                "metric": metric,
                "n_small": int(small.sum()),
                "n_large": int(large.sum()),
                "gap_mean": gap.mean(),
                "gap_sd": gap.std(ddof=1),
                "seeds_agree": bool(np.all(np.sign(gap) == np.sign(gap.mean())))
            })
        
    table = pd.concat(tables).dropna(subset=["extent"])
    table.to_csv(out / "spatial_per_class.csv", index=False)
    table.groupby(["run", "extent"], sort=False)[["auroc_mean", "ap_skill_mean"]].agg(["mean", "std", "count"]).to_csv(out / "spatial.csv")
    pd.DataFrame(gaps).to_csv(out / "spatial_gap.csv", index=False)