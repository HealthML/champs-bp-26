"""Linear probe: scaler -> PCA -> balanced logistic regression, folds grouped by case."""

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model(cfg):
    return make_pipeline(
        StandardScaler(),
        PCA(cfg["n_pcs"], random_state=cfg["seed"]),
        LogisticRegression(max_iter=cfg["max_iter"], class_weight="balanced"),
    )


def probe(x, y, groups, name, cfg, min_class=None):
    """Out-of-fold scores. Classes with fewer than `min_class` slides are left out."""
    y = pd.Series(np.asarray(y, dtype=object))
    groups = np.asarray(groups, dtype=object)
    if min_class:
        keep = y.isin(y.value_counts()[lambda c: c >= min_class].index).to_numpy()
        x, y, groups = x[keep], y[keep], groups[keep]
    classes, yi = np.unique(y.to_numpy(dtype=object), return_inverse=True)
    prob = np.zeros((len(yi), len(classes)))
    fold_scores = []
    folds = StratifiedGroupKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"])
    for train, test in folds.split(x, yi, groups):
        prob[test] = make_model(cfg).fit(x[train], yi[train]).predict_proba(x[test])
        fold_scores.append(balanced_accuracy_score(yi[test], prob[test].argmax(1)))
    pred = prob.argmax(1)
    if len(classes) == 2:
        auroc = roc_auc_score(yi, prob[:, 1])
    else:
        auroc = roc_auc_score(yi, prob, multi_class="ovr", average="macro")
    recall = recall_score(yi, pred, average=None)
    result = {
        "probe": name,
        "classes": len(classes),
        "slides": int(len(yi)),
        "cases": int(pd.Series(groups).nunique()),
        "balanced_accuracy": round(float(np.mean(fold_scores)), 3),
        "balanced_accuracy_sd": round(float(np.std(fold_scores)), 3),
        "balanced_accuracy_pooled": round(float(balanced_accuracy_score(yi, pred)), 3),
        "auroc": round(float(auroc), 3),
        "macro_f1": round(float(f1_score(yi, pred, average="macro")), 3),
        "chance": round(1 / len(classes), 3),
        "recall_per_class": {
            str(c): round(float(r), 3) for c, r in zip(classes, recall, strict=True)
        },
    }
    print(json.dumps(result), flush=True)
    return result
