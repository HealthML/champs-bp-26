"""Scanner and site effects: within-group probes, variance shares, neighbours, UMAP."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bp26.attribute_detection.probe import probe


def within_probes(x, meta, cfg):
    """Scanner within each site and site within each scanner (classes >= min_group slides)."""
    runs = []
    for outer, inner in [("site", "scanner"), ("scanner", "site")]:
        for value, group in meta.groupby(outer):
            counts = group[inner].value_counts()
            kept = counts[counts >= cfg["min_group"]].index
            if len(kept) < 2:
                continue
            sub = group[group[inner].isin(kept)]
            name = f"{inner} within {value}"
            runs.append(probe(x[sub.index], sub[inner], sub.case_id, name, cfg))
    return runs


def variance_explained(pcs, ratio, meta, n=50):
    """Share of the variance in the top `n` PCs explained linearly by each factor."""
    factors = {
        "site": pd.get_dummies(meta.site),
        "scanner": pd.get_dummies(meta.scanner),
        "site+scanner": pd.get_dummies(meta.site + "|" + meta.scanner),
        "log_n_patches": np.log1p(meta.n_patches_h5.values)[:, None],
    }
    out = {}
    for name, factor in factors.items():
        factor = np.asarray(factor, float)
        r2 = [Ridge(1e-6).fit(factor, pcs[:, j]).score(factor, pcs[:, j]) for j in range(n)]
        out[name] = round(float(np.dot(r2, ratio[:n]) / ratio[:n].sum()), 3)
    out["pcs_cover_total_variance"] = round(float(ratio[:n].sum()), 3)
    print(json.dumps({"variance_explained": out}), flush=True)
    return out


def knn_purity(z, meta, k=10, chunk=4096):
    """Share of the k nearest other-case neighbours that share site or scanner, vs chance."""
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    case, site, scan = (meta[c].to_numpy(dtype=object) for c in ["case_id", "site", "scanner"])
    same_site = same_scan = same_scan_in_site = n_in_site = 0
    for start in range(0, len(z), chunk):
        rows = np.arange(start, min(start + chunk, len(z)))
        sim = z[rows] @ z.T
        sim[case[rows][:, None] == case[None, :]] = -np.inf
        nn = np.argpartition(-sim, k, axis=1)[:, :k]
        in_site = site[nn] == site[rows][:, None]
        same_scanner = scan[nn] == scan[rows][:, None]
        same_site += in_site.sum()
        same_scan += same_scanner.sum()
        same_scan_in_site += (same_scanner & in_site).sum()
        n_in_site += in_site.sum()

    def chance(col):
        return float((meta[col].value_counts(normalize=True) ** 2).sum())

    in_site_chance = (
        meta.groupby("site")
        .scanner.apply(lambda s: (s.value_counts(normalize=True) ** 2).sum())
        .mul(meta.site.value_counts(normalize=True))
        .sum()
    )
    n = len(z) * k
    out = {
        "k": k,
        "same_site": round(same_site / n, 3),
        "same_site_chance": round(chance("site"), 3),
        "same_scanner": round(same_scan / n, 3),
        "same_scanner_chance": round(chance("scanner"), 3),
        "same_scanner_among_same_site": round(same_scan_in_site / n_in_site, 3),
        "same_scanner_among_same_site_chance": round(float(in_site_chance), 3),
    }
    print(json.dumps({"knn": out}), flush=True)
    return out


def tissue_amount(x, meta, cfg):
    """How well the embedding predicts log(number of patches), R^2 out of fold."""
    y = np.log1p(meta.n_patches_h5.values)
    pred = np.zeros_like(y)
    for train, test in GroupKFold(cfg["folds"]).split(x, y, meta.case_id.values):
        model = make_pipeline(
            StandardScaler(), PCA(cfg["n_pcs"], random_state=cfg["seed"]), Ridge(10.0)
        )
        pred[test] = model.fit(x[train], y[train]).predict(x[test])
    out = {"log_n_patches_r2": round(float(r2_score(y, pred)), 3)}
    print(json.dumps(out), flush=True)
    return out


def umap_figure(pcs, meta, cfg, path):
    import umap

    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(pcs), min(cfg["umap_points"], len(pcs)), replace=False)
    points = umap.UMAP(
        metric="cosine", random_state=cfg["seed"], n_neighbors=15, min_dist=0.1
    ).fit_transform(pcs[idx])
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, col in zip(axes, ["site", "scanner", "stain"], strict=True):
        labels = meta[col].to_numpy(dtype=object)[idx]
        for value in pd.Series(labels).value_counts().index:
            m = labels == value
            ax.scatter(points[m, 0], points[m, 1], s=1, alpha=0.5, label=f"{value} ({m.sum()})")
        ax.set_title(f"UMAP coloured by {col}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(markerscale=8, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def run(x, meta, cfg, out):
    """All confound analyses on slides with a known scanner group."""
    known = (meta.scanner != "other").to_numpy()
    x, meta = x[known], meta[known].reset_index(drop=True)
    runs = [
        probe(x, meta.site, meta.case_id, "site (all scanners)", cfg),
        probe(x, meta.scanner, meta.case_id, "scanner (all sites)", cfg),
        *within_probes(x, meta, cfg),
    ]
    reducer = make_pipeline(StandardScaler(), PCA(cfg["n_pcs"], random_state=cfg["seed"]))
    pcs = reducer.fit_transform(x)
    ratio = reducer[-1].explained_variance_ratio_
    umap_figure(pcs, meta, cfg, out / "umap_site_scanner_stain.png")
    return {
        "site_by_scanner": pd.crosstab(meta.site, meta.scanner).to_dict(),
        "probes": runs,
        "variance_explained": variance_explained(pcs, ratio, meta),
        "knn": knn_purity(pcs, meta),
        "tissue_amount": tissue_amount(x, meta, cfg),
    }
