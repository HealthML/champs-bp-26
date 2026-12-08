"""Meta-learning for unseen sites (MLDG, Li et al. 2018) against plain training, same linear model.

Site-held-out folds only. Each step holds some training sites out, takes one gradient step on
the rest, and asks that this step also lowers the loss on the held-out sites.
"""

import sys

import numpy as np
import pandas as pd
import torch

from bp26.specialize.baseline import meanpool_virchow2
from bp26.specialize.probe import CFG, folds, macro_auc, record, standardise
from bp26.specialize.tile_level import masked_bce

STEPS, EVAL_EVERY, LR, DECAY = 300, 25, 1e-3, 1.0


def train(x, y, m, site, x_val, y_val, m_val, meta: bool, seed: int):
    """Adam on a linear model; returns the weights of the best validation checkpoint."""
    torch.manual_seed(seed)
    w = torch.zeros(x.shape[1], y.shape[1], requires_grad=True)
    b = torch.zeros(y.shape[1], requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=LR, weight_decay=DECAY)
    sites, best = torch.unique(site), (-1.0, None)
    for step in range(STEPS):
        if meta and len(sites) > 2:
            held = sites[torch.randperm(len(sites))[: max(1, len(sites) // 3)]]
            away = torch.isin(site, held)
            inner = masked_bce(x[~away] @ w + b, y[~away], m[~away])
            gw, gb = torch.autograd.grad(inner, (w, b), create_graph=True)
            outer = masked_bce(x[away] @ (w - 0.1 * gw) + (b - 0.1 * gb), y[away], m[away])
            loss = inner + outer
        else:
            loss = masked_bce(x @ w + b, y, m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % EVAL_EVERY == 0:
            val = macro_auc(y_val, m_val, (x_val @ w + b).detach().numpy())
            if val > best[0]:
                best = (val, (w.detach().clone(), b.detach().clone()))
    return best[1]


def run(name, meta):
    ids, emb = meanpool_virchow2()
    row_of = {s: i for i, s in enumerate(ids)}
    preds = []
    for organ, findings in CFG["findings"].items():
        for k, frame in enumerate(folds(organ, "loso_nested")):
            frame = frame[frame.slide_id.isin(row_of)]
            parts = {s: frame[frame.split == s] for s in ("train", "val", "test")}
            x = dict(
                zip(
                    parts,
                    standardise(*(emb[[row_of[i] for i in p.slide_id]] for p in parts.values())),
                    strict=True,
                )
            )
            y = {
                s: p[[f"label_{f}" for f in findings]].fillna(0).to_numpy(np.float32)
                for s, p in parts.items()
            }
            m = {
                s: p[[f"mask_{f}" for f in findings]].to_numpy(np.float32) for s, p in parts.items()
            }
            site = torch.tensor(pd.factorize(parts["train"].site)[0])
            w, b = train(
                torch.tensor(x["train"]),
                torch.tensor(y["train"]),
                torch.tensor(m["train"]),
                site,
                torch.tensor(x["val"]),
                y["val"],
                m["val"],
                meta,
                CFG["seed"] + k,
            )
            score = (torch.tensor(x["test"]) @ w + b).numpy()
            test = parts["test"][["slide_id", "case_id"]].reset_index(drop=True)
            preds += [
                test.assign(
                    finding=f,
                    y=y["test"][:, j],
                    keep=m["test"][:, j],
                    score=score[:, j],
                    fold=k,
                    organ=organ,
                    design="loso_nested",
                )
                for j, f in enumerate(findings)
            ]
    record(name, pd.concat(preds), {"name": name})


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    run("virchow2_mean_sgd_plain_loso", meta=False)
    run("virchow2_mean_mldg_loso", meta=True)
