import json
import numpy as np
import pandas as pd

from mri_hyp_vlm.metrics import auroc_columns
from mri_hyp_vlm.analysis.runs import encode_run, scores, groups_from_classes



def hierarchy(cfg, ctx, runs, out):
    groups = json.load(open(cfg.paths.hierarchy_groups))
                                        # SNOMED group -> member classes
    group_names = list(groups)
    col = {n: k for k, n in enumerate(ctx.classes)}
                                        # the 27 classes: top-1 class, HCA, severity
    col_all = {n: k for k, n in enumerate(ctx.names)}
                                        # all prompt classes: group truth and member max
    members = {g: [col[n] for n in groups[g] if n in col] for g in group_names}
    members_all = {g: [col_all[n] for n in groups[g]] for g in group_names}
    group_idx = [list(ctx.group_prompts).index(g) for g in group_names]
                                        # position of each group in the encoded group prompts
    
    parent = np.array([next((k for k, g in enumerate(group_names) if c in members[g]), -1)
                       for c in range(len(ctx.classes))])
                                        # group index of each class, -1 = in no SNOMED group
    y_cgroup = groups_from_classes(ctx.y_names, ctx.names, groups, group_names)
    y_class = np.nan_to_num(ctx.y_class) > 0
    y_group = np.nan_to_num(y_cgroup) > 0
    
    pos = y_class.any(1)                # studies with at least one positive class
    in_pos_group = (parent[None, :] >= 0) & y_group[:, np.maximum(parent, 0)]
                                        # [i, c] is True when class c belongs to a group that is positive for study i
                                        # used for sibling test

    auc_rows, grid_rows, contrasts = [], [], []
    for name in cfg.eval.ablation_runs:
        s_sent, s_memb = [], []
        for run_dir in runs[name]:
            r = encode_run(ctx, run_dir)
            score_all = scores(r, r.img, r.pos, r.neg, r.img_val)
                                        # all prompt classes
            score_class = score_all[:, ctx.keep]
            score_group = scores(r, r.img, r.gpos, r.gneg, r.img_val)[:, group_idx]
            score_member = np.stack([score_all[:, members_all[g]].max(1) for g in group_names], axis=1)
                                        # max over the standardized member scores
            s_sent.append(score_group)
            s_memb.append(score_member)
            
            auc_sent = auroc_columns(y_cgroup, score_group)
            auc_memb = auroc_columns(y_cgroup, score_member)
            
            auc_rows += [{
                "run": name, 
                "dir": run_dir, 
                "group": g, 
                "auroc_group_prompt": auc_sent[k],
                "auroc_members": auc_memb[k]
                } for k, g in enumerate(group_names)
            ]

            # 3 x 2 grid: top-1 class correct / sibling / other  x  top-1 group correct / wrong
            i = np.arange(len(y_class))
            c_hat = score_class.argmax(1)
            g_hat = score_group.argmax(1)
            
            correct = y_class[i, c_hat]
            sibling = ~correct & in_pos_group[i, c_hat]
            other = ~correct & ~sibling
            g_ok = y_group[i, g_hat]
            
            hca = (correct & (g_hat == parent[c_hat]))[pos].mean()
                                        # class correct and group = parent(class)
            severity = sibling[pos].sum() / (~correct)[pos].sum()
                                        # share of wrong top-1 classes that are siblings of a true class
            severity_chance = (((~y_class) & in_pos_group).sum(1) / (~y_class).sum(1))[pos & ~correct].mean()
                                        # same share if the wrong class were drawn uniformly
            row = {
                "run": name, 
                "dir": run_dir, 
                "n": int(pos.sum()),
                "top1_class_acc": correct[pos].mean(),
                "hca": hca,
                "severity": severity,
                "severity_chance": severity_chance
            }   
                                    
            for class_name, classs in (("class_correct", correct), ("class_sibling", sibling), ("class_other", other)):
                for group_name, group in (("group_correct", g_ok), ("group_wrong", ~g_ok)):
                    row[f"{class_name}|{group_name}"] = (classs & group)[pos].mean()
            grid_rows.append(row)

    aucs = pd.DataFrame(auc_rows)
    aucs["gap"] = aucs.auroc_members - aucs.auroc_group_prompt
    aucs.to_csv(out / "hierarchy_auroc_per_seed.csv", index=False)
    aucs.drop(columns="dir").groupby(["run", "group"], sort=False).agg(["mean", "std"]).to_csv(out / "hierarchy_auroc.csv")
    pd.DataFrame(contrasts).to_csv(out / "hierarchy_gap_ci.csv", index=False)
    
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "hierarchy_grid_per_seed.csv", index=False)
    grid.drop(columns="dir").groupby("run", sort=False).agg(["mean", "std"]).to_csv(out / "hierarchy_grid.csv")