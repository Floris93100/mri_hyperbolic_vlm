import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read(csv):
    """A CSV path or an already loaded DataFrame"""
    return csv if isinstance(csv, pd.DataFrame) else pd.read_csv(csv)


def finish(fig, save):
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


def first_seed(df, run):
    """Rows of the first seed folder of one run"""
    part = df[df.run == run]
    return part[part.dir == sorted(part.dir.unique())[0]]


def plot_auroc_vs_prevalence(prevalence, aucs, names, path):
    """Per-class AUROC (seed mean) against train prevalence, one colour per run type"""
    import matplotlib
    matplotlib.use("Agg")               # no screen on the cluster
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for run, auc in aucs.items():
        ax.scatter(100 * prevalence, auc, s=18, label=run)
    first = next(iter(aucs.values()))
    for x, y, name in zip(100 * prevalence, first, names):
        ax.annotate(name, (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")   # chance
    ax.set_xscale("log")
    ax.set_xlabel("train prevalence (%, log scale)")
    ax.set_ylabel("test AUROC (mean over seeds)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- geometry check

def curvature(curvature_csv, c_min=0.1, save=None):
    """c per training step, one colour per run, one line per seed (curvature.csv)"""
    df = read(curvature_csv)
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (name, part) in enumerate(df.groupby("run", sort=False)):
        for j, (_, seed) in enumerate(part.groupby("dir")):
            ax.plot(seed.step, seed.c, color=f"C{k}", lw=1, label=name if j == 0 else None)
    ax.axhline(c_min, color="grey", ls="--", lw=1, label="floor")
    ax.set(xlabel="step", ylabel="curvature c", yscale="log")
    ax.legend()
    return finish(fig, save)


def radii(radii_csv, run, save=None):
    """Density of rho = d(0, z) for test images and reports, first seed (radii.csv)"""
    df = first_seed(read(radii_csv), run)
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind in ("image", "report"):
        ax.hist(df[kind], bins=100, density=True, alpha=0.5, label=f"{kind}s")
    ax.set(xlabel=r"$\rho = d(0, z)$", ylabel="density", title=run)
    ax.legend()
    return finish(fig, save)


def distortion_surface(c, r1, r2, theta):
    """xi_d for tangent vectors of norm r1, r2 at angle theta (hyperbolic law of cosines)"""
    sc = math.sqrt(c)
    cosh_d = np.cosh(sc * r1) * np.cosh(sc * r2) - np.sinh(sc * r1) * np.sinh(sc * r2) * np.cos(theta)
    d_L = np.arccosh(np.maximum(cosh_d, 1)) / sc
    d_E = np.sqrt(np.maximum(r1 ** 2 + r2 ** 2 - 2 * r1 * r2 * np.cos(theta), 0))
                                        # ||u - v||
    return np.where(d_E > 1e-6, d_L / np.maximum(d_E, 1e-6), np.nan)


def distortion(geometry_csv, radii_csv, run, save=None):
    """Freek's surface xi_d(r1, r2, theta; c): r1 = median report radius, r2 over the image radii (first seed)"""
    geo = first_seed(read(geometry_csv), run).iloc[0]
    rad = first_seed(read(radii_csv), run)
    r1 = rad.report.median()
    r2, theta = np.meshgrid(np.linspace(*rad.image.quantile([0.01, 0.99]), 60), np.linspace(0, np.pi, 60))
    xi = distortion_surface(geo.c, r1, r2, theta)
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(r2, theta, xi, cmap="viridis")
    ax.set(xlabel=r"$r_2$ (image radius)", ylabel=r"$\theta$", zlabel=r"$\xi_d$",
           title=f"{run}: $r_1$ = {r1:.2f}, c = {geo.c:.2f}")
    return finish(fig, save)


def no_expmap(no_expmap_csv, metric="macro_auroc", save=None):
    """Metric with and without the exponential map, mean and sd over seeds (no_expmap_per_seed.csv)"""
    df = read(no_expmap_csv)
    m = df.groupby(["run", "kappa"], sort=False)[metric].agg(["mean", "std"]).unstack("kappa")
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(m))
    for k, kappa in enumerate(["lorentz", "no_expmap"]):
        ax.bar(x + (k - 0.5) * 0.35, m["mean"][kappa], 0.35, yerr=m["std"][kappa], label=kappa, capsize=3)
    ax.set(xticks=x, xticklabels=m.index, ylabel=metric)
    ax.legend()
    return finish(fig, save)


# ---------------------------------------------------------------- hierarchy and taxonomy

def hierarchy_gap(auroc_csv, save=None):
    """AUROC(members) - AUROC(own sentence) per group, mean and sd over seeds (hierarchy_auroc_per_seed.csv)"""
    df = read(auroc_csv)
    m = df.groupby(["group", "run"], sort=False).gap.agg(["mean", "std"]).unstack("run")
    runs = list(df.run.unique())
    fig, ax = plt.subplots(figsize=(8, 4))
    x, w = np.arange(len(m)), 0.8 / len(runs)
    for k, run in enumerate(runs):
        ax.bar(x + (k - (len(runs) - 1) / 2) * w, m["mean"][run], w, yerr=m["std"][run], label=run, capsize=2)
    ax.axhline(0, color="grey", lw=1)
    ax.set(xticks=x, ylabel="AUROC members - sentence")
    ax.set_xticklabels([g.removeprefix("PP_") for g in m.index], rotation=30, ha="right")
    ax.legend()
    return finish(fig, save)


def mistake_grid(grid_csv, save=None):
    """3 x 2 grid of top-1 class outcome x top-1 group outcome, mean over seeds (hierarchy_grid_per_seed.csv)"""
    df = read(grid_csv)
    rows, cols = ["class_correct", "class_sibling", "class_other"], ["group_correct", "group_wrong"]
    runs = list(df.run.unique())
    fig, axes = plt.subplots(1, len(runs), figsize=(3.5 * len(runs), 3), squeeze=False)
    for ax, run in zip(axes[0], runs):
        part = df[df.run == run]
        grid = np.array([[part[f"{r}|{c}"].mean() for c in cols] for r in rows])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center")
        ax.set(xticks=range(2), yticks=range(3), title=run)
        ax.set_xticklabels(["group\ncorrect", "group\nwrong"])
        ax.set_yticklabels(["class correct", "sibling", "other"])
    return finish(fig, save)


# ---------------------------------------------------------------- complexity

def complexity(complexity_csv, save=None):
    """Median rank, R@10 and macro AUROC per bin of positive classes, one line per run (complexity_per_seed.csv)"""
    df = read(complexity_csv)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name, part in df.groupby("run", sort=False):
        m = part.groupby("bin", sort=False).mean(numeric_only=True)
        for ax, metric in zip(axes, ["median_rank", "R@10", "macro_auroc"]):
            ax.plot(m.index, m[metric], marker="o", label=name)
            ax.set(xlabel="positive classes per study", ylabel=metric)
    axes[0].legend()
    return finish(fig, save)


# ---------------------------------------------------------------- sequence fusion

def fusion_drop(fusion_csv, group="macro", save=None):
    """Delta AUROC when one sequence is dropped, with bootstrap CI (fusion_drop_one.csv)"""
    df = read(fusion_csv)
    df = df[df.group == group]
    runs, drops = list(df.run.unique()), list(df.dropped.unique())
    fig, ax = plt.subplots(figsize=(8, 4))
    x, w = np.arange(len(drops)), 0.8 / len(runs)
    for k, run in enumerate(runs):
        part = df[df.run == run].set_index("dropped").loc[drops]
        err = [part.delta_auroc - part.ci_low, part.ci_high - part.delta_auroc]
        ax.bar(x + (k - (len(runs) - 1) / 2) * w, part.delta_auroc, w, yerr=err, label=run, capsize=2)
    ax.axhline(0, color="grey", lw=1)
    ax.set(xticks=x, xticklabels=drops, xlabel="dropped sequence", ylabel=f"$\\Delta$ AUROC ({group})")
    ax.legend()
    return finish(fig, save)


# ---------------------------------------------------------------- spatial information

def spatial(spatial_csv, save=None):
    """Per-class AUROC against train prevalence, coloured by extent; open = unreliable (spatial_per_class.csv)"""
    df = read(spatial_csv)
    runs = list(df.run.unique())
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4), sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        part = df[df.run == run]
        for k, (extent, sub) in enumerate(part.groupby("extent")):
            ax.scatter(sub.train_prevalence, sub.auroc_mean, label=extent, color=f"C{k}",
                       facecolors=np.where(sub.reliable, f"C{k}", "none"))
                                        # open markers: fewer than 30 positives or 100 studies
        ax.set(xscale="log", xlabel="train prevalence", title=run)
    axes[0, 0].set(ylabel="per-class AUROC")
    axes[0, 0].legend()
    return finish(fig, save)