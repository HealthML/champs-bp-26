"""Fixed evaluation: linear probes on slide embeddings, last year's case-level folds."""

import json
import time
import tomllib
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

CFG = tomllib.loads(Path("configs/specialize/eval.toml").read_text())
OUT = Path(CFG["out_dir"])
META = ["site", "age_group", "sex", "slide_source"]


@cache
def folds(organ: str, design: str) -> list[pd.DataFrame]:
    """One frame per fold: slide, case, split, metadata, label_/mask_ of the study findings."""
    base = Path(CFG["artifacts"]) / "folds/fold_csvs" / f"{organ}_{CFG['variant']}_{design}"
    cols = ["slide_id", "case_id", "wsi_path", "slide_source", "sex", "age_group", "split"]
    out = []
    for path in sorted(base.glob("fold_*.csv")):
        frame = pd.read_csv(path, usecols=lambda c: c in cols or c.startswith(("label_", "mask_")))
        frame["site"] = frame.wsi_path.str.split("/").str[0]
        out.append(frame)
    return out


def cohort_slides() -> pd.DataFrame:
    """Every slide of the lung and liver cohorts with its organ and metadata."""
    parts = [folds(o, "fivefold")[0].assign(organ=o) for o in CFG["findings"]]
    return pd.concat(parts)[["slide_id", "case_id", "organ", *META]].reset_index(drop=True)


def fit_linear(x, y, mask, l2, multiclass=False, iters=80, init=None, *, balanced=False):
    """L2-regularised logistic (masked multi-label) or softmax regression, full-batch LBFGS."""
    x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    y = torch.as_tensor(np.array(y), dtype=torch.long if multiclass else torch.float32)
    n_out = int(y.max()) + 1 if multiclass else y.shape[1]
    w = torch.zeros(x.shape[1], n_out) if init is None else torch.tensor(init[0])
    b = torch.zeros(n_out) if init is None else torch.tensor(init[1])
    w.requires_grad_(), b.requires_grad_()
    mask = None if multiclass else torch.as_tensor(np.array(mask), dtype=torch.float32)
    weights = torch.bincount(y).float().reciprocal() if multiclass and balanced else None
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x @ w + b
        if multiclass:
            loss = torch.nn.functional.cross_entropy(logits, y, weight=weights)
        else:
            cell = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
            loss = ((cell * mask).sum(0) / mask.sum(0).clamp(min=1)).sum()
        loss = loss + 0.5 * l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), b.detach().numpy()


def macro_auc(y, mask, score) -> float:
    aucs = [
        roc_auc_score(y[mask[:, j] == 1, j], score[mask[:, j] == 1, j])
        for j in range(y.shape[1])
        if len(np.unique(y[mask[:, j] == 1, j])) > 1
    ]
    return float(np.mean(aucs))


def standardise(train, *others):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return [(a - mu) / sd for a in (train, *others)]


def run_fold(frame, row_of, emb, findings, transform=None):
    """Fit on train, pick L2 on val, score test. Returns test predictions and the chosen L2."""
    frame = frame[frame.slide_id.isin(row_of)]
    parts = {s: frame[frame.split == s] for s in ("train", "val", "test")}
    x = {s: emb[[row_of[i] for i in p.slide_id]] for s, p in parts.items()}
    if transform is not None:  # fitted on the training split only
        fn = transform(parts["train"], x["train"])
        x = {s: fn(parts[s], v) for s, v in x.items()}
    x["train"], x["val"], x["test"] = standardise(x["train"], x["val"], x["test"])
    y = {s: p[[f"label_{f}" for f in findings]].fillna(0).to_numpy() for s, p in parts.items()}
    m = {s: p[[f"mask_{f}" for f in findings]].to_numpy() for s, p in parts.items()}
    best, fit = (-1.0, None, None), None
    for l2 in sorted(CFG["l2_grid"], reverse=True):  # warm start along the path
        fit = w, b = fit_linear(x["train"], y["train"], m["train"], l2, init=fit)
        val = macro_auc(y["val"], m["val"], x["val"] @ w + b)
        if val > best[0]:
            best = (val, l2, x["test"] @ w + b)
    test = parts["test"][["slide_id", "case_id"]].reset_index(drop=True)
    long = [
        test.assign(finding=f, y=y["test"][:, j], keep=m["test"][:, j], score=best[2][:, j])
        for j, f in enumerate(findings)
    ]
    return pd.concat(long), best[1]


def pooled_and_foldmean(preds: pd.DataFrame) -> tuple[float, float]:
    kept = preds[preds.keep == 1]
    pooled = kept.groupby("finding").apply(lambda g: roc_auc_score(g.y, g.score)).mean()
    per = kept.groupby(["fold", "finding"]).apply(
        lambda g: roc_auc_score(g.y, g.score) if g.y.nunique() > 1 else np.nan
    )
    return float(pooled), float(per.groupby("fold").mean().mean())


def meta_probe(row_of, emb_of, organ="lung", transform=None, only_fold=None) -> dict:
    """How well a linear probe reads site, age group, sex and slide source (fivefold, lung)."""
    out = {}
    for target in META:
        truth, guess = [], []
        for k, frame in enumerate(folds(organ, "fivefold")):
            if only_fold not in (None, k):
                continue
            emb = emb_of(organ, "fivefold", k)
            frame = frame[frame.slide_id.isin(row_of) & frame[target].notna()]
            sizes = frame[target].value_counts()
            frame = frame[frame[target].isin(sizes.index[sizes >= 20])]  # drop tiny classes
            classes = sorted(frame[target].unique())
            code = frame[target].map({c: i for i, c in enumerate(classes)})
            parts = {s: frame[frame.split == s] for s in ("train", "val", "test")}
            x = {s: emb[[row_of[i] for i in p.slide_id]] for s, p in parts.items()}
            if transform is not None:
                fn = transform(parts["train"], x["train"])
                x = {s: fn(parts[s], v) for s, v in x.items()}
            x["train"], x["val"], x["test"] = standardise(x["train"], x["val"], x["test"])
            w, b = fit_linear(x["train"], code[parts["train"].index].to_numpy(), None, 0.1, True)
            truth.append(code[parts["test"].index].to_numpy())
            guess.append((x["test"] @ w + b).argmax(1))
        out[target] = balanced_accuracy_score(np.concatenate(truth), np.concatenate(guess))
    return out


def record(name, preds, summary):
    """Add pooled and fold-mean macro AUROC per organ and design; store predictions and summary."""
    for (organ, design), g in preds.groupby(["organ", "design"]):
        pooled, foldmean = pooled_and_foldmean(g)
        summary[f"{organ}_{design}"] = round(pooled, 4)
        summary[f"{organ}_{design}_foldmean"] = round(foldmean, 4)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT / "preds" / f"{name}.parquet")
    with (OUT / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def evaluate(
    name,
    slide_ids,
    emb,
    designs=("fivefold", "loso_nested"),
    transform=None,
    meta=True,
    only_fold=None,
):
    """Score one embedding set on the fixed evaluation. `emb` is an array aligned to `slide_ids`,
    or a function (organ, design, fold) -> array for embeddings fitted per fold. `only_fold`
    restricts the evaluation to one fold (for encoders tuned on that fold's training split)."""
    start = time.time()
    row_of = {s: i for i, s in enumerate(slide_ids)}
    fixed = None if callable(emb) else np.asarray(emb, dtype=np.float32)
    emb_of = emb if callable(emb) else (lambda *_: fixed)
    summary, all_preds = {"name": name}, []
    for organ, findings in CFG["findings"].items():
        for design in designs:
            for k, frame in enumerate(folds(organ, design)):
                if only_fold not in (None, k):
                    continue
                x = emb_of(organ, design, k)
                p, l2 = run_fold(frame, row_of, x, findings, transform)
                all_preds.append(p.assign(fold=k, l2=l2, organ=organ, design=design))
        covered = folds(organ, "fivefold")[0].slide_id.isin(row_of).mean()
        summary[f"{organ}_coverage"] = round(float(covered), 4)
    summary["dim"] = int(x.shape[1])
    if meta:
        read = meta_probe(row_of, emb_of, transform=transform, only_fold=only_fold)
        summary |= {f"read_{k}": round(v, 4) for k, v in read.items()}
    summary["seconds"] = round(time.time() - start)
    return record(name, pd.concat(all_preds), summary)


def compare(name, baseline, design="fivefold", n_boot=300, seed=0) -> dict:
    """Paired case-level bootstrap of the macro-AUROC difference (name minus baseline)."""
    out = {}
    a = pd.read_parquet(OUT / "preds" / f"{name}.parquet")
    b = pd.read_parquet(OUT / "preds" / f"{baseline}.parquet")
    key = ["organ", "design", "fold", "slide_id", "finding"]
    both = a.merge(b[[*key, "score"]], on=key, suffixes=("", "_base"))
    both = both[(both.keep == 1) & (both.design == design)]
    rng = np.random.default_rng(seed)
    for organ, g in both.groupby("organ"):
        by_case = {c: h for c, h in g.groupby("case_id")}
        cases = list(by_case)
        deltas = []
        for _ in range(n_boot):
            s = pd.concat([by_case[c] for c in rng.choice(cases, len(cases))])
            d = s.groupby("finding").apply(
                lambda h: roc_auc_score(h.y, h.score) - roc_auc_score(h.y, h.score_base)
            )
            deltas.append(d.mean())
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        out[organ] = (round(float(np.mean(deltas)), 4), round(float(lo), 4), round(float(hi), 4))
    return out
