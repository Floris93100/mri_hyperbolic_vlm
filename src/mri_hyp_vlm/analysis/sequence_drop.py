import torch
import numpy as np
import pandas as pd

from mri_hyp_vlm.dataset import SLOTS
from mri_hyp_vlm.metrics import auroc_columns, group_scores, paired_bootstrap
from mri_hyp_vlm.analysis.runs import encode_run, scores, load_model, image_u, ci 



def sequence_drop(cfg, ctx, runs, out):
    drops = {s: [k] for k, s in enumerate(SLOTS)}
    drops["SWI+T1wC"] = [SLOTS.index("SWI"), SLOTS.index("T1wC")]
    m = ctx.loader.dataset.m            # (N, 5) present slots

    rows = []
    for name in cfg.eval.ablation_runs:
        full, dropped = [], {d: [] for d in drops}
        for run_dir in runs[name]:
            r = encode_run(ctx, run_dir)
            model = load_model(run_dir, ctx.device)
            
            score = lambda u: group_scores(scores(r, u, r.pos, r.neg, r.img_val), ctx.names, ctx.groups, ctx.group_names)
            full.append(score(r.img))
            
            for d, idx in drops.items():
                dropped[d].append(score(image_u(model, ctx.loader, ctx.device, drop=idx)))
            
            del model
            torch.cuda.empty_cache()

        for d, idx in drops.items():
            has = m[:, idx].all(1) & (m.sum(1) > len(idx))
                                        # studies that have the slot(s) and keep at least one other
            y = ctx.y_cgroup[has]
            score_full = np.stack(full)[:, has]
            score_drop = np.stack(dropped[d])[:, has]
            
            auc_full = np.array([auroc_columns(y, s) for s in score_full])   
            auc_drop = np.array([auroc_columns(y, s) for s in score_drop])
                                        # (n_seed, G)
            # draws = paired_bootstrap(y, score_drop, score_full, ctx.patients[has], ctx.n_boot)
                                        # AUROC(dropped) - AUROC(all), (n_boot, G)
            delta = auc_drop - auc_full
            columns = {"macro": (np.nanmean(delta, axis=1)),
                       **{g: (delta[:, k]) for k, g in enumerate(ctx.group_names)}}
            
            for group, (per_seed) in columns.items():
                # lo, hi = ci(d_boot)
                rows.append({
                    "run": name, 
                    "dropped": d, 
                    "n": int(has.sum()), 
                    "group": group,
                    "delta_auroc": np.nanmean(per_seed), 
                    "seeds_agree": bool(np.all(np.sign(per_seed) == np.sign(np.nanmean(per_seed))))
                    })
                
    pd.DataFrame(rows).to_csv(out / "fusion_drop_one.csv", index=False)