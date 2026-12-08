"""Label-free corrections of slide embeddings, each fitted on the training split only."""

import numpy as np
import pandas as pd

from bp26.specialize.baseline import meanpool_virchow2
from bp26.specialize.probe import evaluate


def pca(dim, whiten=True):
    def fit(_, x):
        mu = x.mean(0)
        _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
        scale = np.sqrt(len(x) - 1) / s[:dim] if whiten else 1.0
        return lambda _, v: (v - mu) @ vt[:dim].T * scale

    return fit


def group_centre(columns):
    """Subtract each group's mean (e.g. site). A group unseen in training uses its own mean,
    which needs that group's slides but none of their labels."""

    def fit(train, x):
        key = train[columns].astype(str).agg("|".join, axis=1).to_numpy()
        means = {k: x[key == k].mean(0) for k in np.unique(key)}

        def apply(frame, v):
            k = frame[columns].astype(str).agg("|".join, axis=1).to_numpy()
            out = v.copy()
            for group in np.unique(k):
                rows = k == group
                out[rows] -= means.get(group, v[rows].mean(0))
            return out

        return apply

    return fit


def erase(columns, ridge=1e-3):
    """LEACE-style linear erasure: remove every direction that linearly predicts the columns."""

    def fit(train, x):
        mu = x.mean(0)
        cov = np.cov(x - mu, rowvar=False)
        vals, vecs = np.linalg.eigh(cov + ridge * np.trace(cov) / len(cov) * np.eye(len(cov)))
        white = vecs / np.sqrt(vals) @ vecs.T
        unwhite = vecs * np.sqrt(vals) @ vecs.T
        z = pd.get_dummies(train[columns].astype(str)).to_numpy(float)
        cross = ((x - mu) @ white).T @ (z - z.mean(0)) / len(x)
        basis, s, _ = np.linalg.svd(cross, full_matrices=False)
        basis = basis[:, s > 1e-8 * s[0]]
        project = np.eye(len(cov)) - white @ basis @ basis.T @ unwhite
        return lambda _, v: ((v - mu) @ project + mu).astype(np.float32)

    return fit


VARIANTS = {
    "virchow2_mean_frozen": None,
    "virchow2_mean_pca64": pca(64),
    "virchow2_mean_pca256": pca(256),
    "virchow2_mean_pca1024": pca(1024),
    "virchow2_mean_centre_site": group_centre(["site"]),
    "virchow2_mean_centre_site_source": group_centre(["site", "slide_source"]),
    "virchow2_mean_erase_site": erase(["site"]),
    "virchow2_mean_erase_site_source": erase(["site", "slide_source"]),
}

if __name__ == "__main__":
    import sys

    ids, emb = meanpool_virchow2()
    for name in sys.argv[1:] or VARIANTS:
        evaluate(name, ids, emb, transform=VARIANTS[name])
