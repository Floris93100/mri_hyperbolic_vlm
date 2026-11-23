import numpy as np
import pandas as pd

from mri_hyp_vlm.geometry import similarity
from mri_hyp_vlm.metrics import auroc_columns, group_scores
from mri_hyp_vlm.analysis.runs import encode_run, z_img, z_txt, report_rank, scores

def complexity(cfg, ctx, runs, out):
    n_pos = np.nansum(ctx.y_class, axis=1)                         
                                        # positive classes per study
    bins = {"0": n_pos == 0, "1": n_pos == 1, "2-3": (n_pos >= 2) & (n_pos <= 3), ">=4": n_pos >= 4}

    rows = []
    for name in cfg.eval.ablation_runs:
        for run_dir in runs[name]:
            r = encode_run(ctx, run_dir)
            
            sim = similarity(z_img(r, r.img), z_txt(r, r.rep), r.geometry, r.c)
            rank = report_rank(sim, ctx.text_ids)
            s_group = group_scores(scores(r, r.img, r.pos, r.neg, r.img_val), ctx.names, ctx.groups, ctx.group_names)
            
            for b, in_bin in bins.items():
                y = ctx.y_cgroup.copy()
                y[(y == 1) & ~in_bin[:, None]] = np.nan
                                        # all negatives + positives only from this bin
                auc = auroc_columns(y, s_group)
                
                rows.append({
                    "run": name, 
                    "dir": run_dir, 
                    "bin": b, 
                    "n": int(in_bin.sum()),
                    "median_rank": np.median(rank[in_bin]) + 1,          
                                        # 1 = own report first
                    "R@10": (rank[in_bin] < 10).mean(),
                    "macro_auroc": np.nanmean(auc) if np.isfinite(auc).any() else np.nan,
                    **dict(zip(ctx.group_names, auc))
                })
            
            del sim

    table = pd.DataFrame(rows)
    table.to_csv(out / "complexity_per_seed.csv", index=False)
    table.drop(columns="dir").groupby(["run", "bin"], sort=False).agg(["mean", "std"]).to_csv(out / "complexity.csv")