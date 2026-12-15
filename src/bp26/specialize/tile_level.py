"""Specialisation trained on cached tile embeddings (CPU): pooling, attention MIL, slide SSL."""

import argparse
import time
from functools import cache

import numpy as np
import pandas as pd
import torch
from torch import nn

from bp26.specialize.cache_tiles import STATS, open_cache
from bp26.specialize.probe import (
    CFG,
    OUT,
    evaluate,
    fit_linear,
    folds,
    macro_auc,
    record,
    standardise,
)


class Attention(nn.Module):
    """Tile projection, gated attention pooling, linear heads (ABMIL)."""

    def __init__(self, dim, n_out, hidden=256, n_site=0):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.25)
        )
        self.gate_a, self.gate_b = nn.Linear(hidden, 128), nn.Linear(hidden, 128)
        self.score = nn.Linear(128, 1)
        self.head = nn.Linear(hidden, n_out)
        self.site_head = nn.Linear(hidden, n_site) if n_site else None

    def embed(self, tiles):
        h = self.project(tiles)
        a = self.score(torch.tanh(self.gate_a(h)) * torch.sigmoid(self.gate_b(h)))
        return (torch.softmax(a, 1) * h).sum(1)

    def forward(self, tiles):
        return self.head(self.embed(tiles))


def masked_bce(logits, y, mask):
    cell = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (cell * mask).sum() / mask.sum().clamp(min=1)


@cache
def load(encoder):
    """Cache in memory: slide frame, tile sample (float16 tensor), full-slide mean embedding.
    A path to an .npy file (slides x tiles x dim, rows as in the Virchow2 cache) also works."""
    if encoder.endswith(".npy"):
        tiles = torch.from_numpy(np.load(encoder))
        return open_cache("virchow2")[0], tiles, tiles.float().mean(1).numpy()
    slides, tile_map, stats, _ = open_cache(encoder)
    return slides, torch.from_numpy(np.array(tile_map)), np.array(stats[:, 0])


@torch.no_grad()
def embed_all(model, tiles, batch=256):
    model.eval()
    out = [model.embed(tiles[i : i + batch].float()) for i in range(0, len(tiles), batch)]
    return torch.cat(out)


def compress(tiles, train_rows, dim, bits):
    """Smaller tile embeddings: PCA to `dim` (0: none), then rounding to 8 bits or 1 bit per value
    (0: none). Axes and scales are fitted on tiles of the training slides only."""
    sample = tiles[train_rows][:, ::4].float().flatten(0, 1)
    centre = sample.mean(0)
    axes = torch.pca_lowrank(sample - centre, q=dim, center=False, niter=4)[2] if dim else None
    scale = ((sample - centre) @ axes if dim else sample - centre).std(0) + 1e-6
    out = []
    for i in range(0, len(tiles), 500):
        x = tiles[i : i + 500].float() - centre
        x = (x @ axes if dim else x) / scale
        if bits == 8:  # 255 levels over four standard deviations either side
            x = (x.clamp(-4, 4) * 127 / 4).round() * 4 / 127
        elif bits == 1:
            x = torch.sign(x)
        out.append(x.half())
    return torch.cat(out)


def train_attention(tiles, rows, y, mask, site, keep, args, seed):
    """Train on rows['train'], stop early on validation macro AUROC. Returns the best model."""
    torch.manual_seed(seed)
    n_site = int(site.max()) + 1 if args.adversary else 0
    model = Attention(tiles.shape[2], y["train"].shape[1], args.hidden, n_site)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    y_t, m_t = (torch.tensor(a["train"], dtype=torch.float32) for a in (y, mask))
    s_t = torch.tensor(site)
    train = torch.tensor(rows["train"])
    best, best_state, bad = -1.0, None, 0
    for epoch in range(args.epochs):
        epochs_run = epoch + 1
        model.train()
        order = torch.randperm(len(train))
        for i in range(0, len(order), args.batch):
            pick = order[i : i + args.batch]
            sub = torch.randperm(tiles.shape[1])[: args.tiles]
            emb = model.embed(tiles[train[pick]][:, sub].float())
            loss = masked_bce(model.head(emb), y_t[pick], m_t[pick])
            if n_site:  # gradient reversal: the embedding is trained to hide the site
                flipped = emb.detach() + args.adversary * (emb.detach() - emb)
                loss = loss + nn.functional.cross_entropy(model.site_head(flipped), s_t[pick])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = model.head(embed_all(model, tiles[rows["val"]])).detach().numpy()[:, keep]
        auc = macro_auc(y["val"], mask["val"], val)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, best, epochs_run


def run_attention(name, args):
    """Attention MIL per fold: direct test scores, and the pooled embedding for the linear probe."""
    slides, all_tiles, mean = load(args.encoder)
    all_tiles = all_tiles[:, : getattr(args, "first", 0) or None]  # the first tiles of the sample
    pca, bits = getattr(args, "pca", 0), getattr(args, "bits", 0)
    row_of = {s: i for i, s in enumerate(slides.slide_id)}
    embeddings, direct, student, start = {}, [], [], time.time()
    for organ, findings in CFG["findings"].items():
        for design in args.designs:
            for k, frame in enumerate(folds(organ, design)):
                if args.only_fold not in (None, k):
                    continue
                frame = frame[frame.slide_id.isin(row_of)]
                parts = {s: frame[frame.split == s] for s in ("train", "val", "test")}
                rows = {s: [row_of[i] for i in p.slide_id] for s, p in parts.items()}
                tiles = compress(all_tiles, rows["train"], pca, bits) if pca or bits else all_tiles
                labels = args.labels[organ] if args.labels else findings
                y = {
                    s: p[[f"label_{f}" for f in labels]].fillna(0).to_numpy()
                    for s, p in parts.items()
                }
                m = {s: p[[f"mask_{f}" for f in labels]].to_numpy() for s, p in parts.items()}
                keep = [labels.index(f) for f in findings]
                for s in ("val", "test"):  # selection and scores use the study findings only
                    y[s], m[s] = y[s][:, keep], m[s][:, keep]
                site = pd.factorize(parts["train"].site + parts["train"].slide_source)[0]
                model, val, epochs = train_attention(
                    tiles, rows, y, m, site, keep, args, CFG["seed"] + args.seed_offset + k
                )
                if args.labels:
                    model.head.weight.data, model.head.bias.data = (
                        model.head.weight[keep],
                        model.head.bias[keep],
                    )
                emb = embed_all(model, tiles)
                embeddings[organ, design, k] = emb.numpy()
                score = model.head(emb[rows["test"]]).detach().numpy()
                test = parts["test"][["slide_id", "case_id"]].reset_index(drop=True)
                if args.distill:
                    soft = torch.sigmoid(model.head(emb[rows["train"]])).detach().numpy()
                    hard = {"train": y["train"][:, keep], "val": y["val"]}
                    kept = {"train": m["train"][:, keep], "val": m["val"]}
                    pupil = distil(mean, rows, hard, kept, soft)
                    student += [
                        test.assign(
                            finding=f,
                            y=y["test"][:, j],
                            keep=m["test"][:, j],
                            score=pupil[:, j],
                            fold=k,
                            organ=organ,
                            design=design,
                        )
                        for j, f in enumerate(findings)
                    ]
                direct += [
                    test.assign(
                        finding=f,
                        y=y["test"][:, j],
                        keep=m["test"][:, j],
                        score=score[:, j],
                        fold=k,
                        organ=organ,
                        design=design,
                    )
                    for j, f in enumerate(findings)
                ]
                print(
                    f"{name} {organ} {design} fold {k}: val {val:.4f}, {epochs} epochs, {time.time() - start:.0f}s",
                    flush=True,
                )
    record(
        f"{name}_direct",
        pd.concat(direct),
        {"name": f"{name}_direct", "seconds": round(time.time() - start)},
    )
    if student:
        record(f"{name}_distilled_linear", pd.concat(student), {"name": f"{name}_distilled_linear"})
    if args.save:  # per-fold embeddings of every cohort slide, for later analyses
        target = OUT / "embeddings" / name
        target.mkdir(parents=True, exist_ok=True)
        slides.to_csv(target / "slides.csv", index=False)
        for (organ, design, k), emb in embeddings.items():
            np.save(target / f"{organ}_{design}_fold{k}.npy", emb)
    evaluate(
        f"{name}_embedding",
        list(slides.slide_id),
        lambda *key: embeddings[key],
        designs=args.designs,
        only_fold=args.only_fold,
        meta="fivefold" in args.designs,
    )


def distil(mean, rows, y, mask, soft):
    """Student: linear model on the mean-pooled slide embedding, fitted to the teacher's
    probabilities (half weight) and the labels (half weight); L2 chosen on validation labels."""
    x = dict(
        zip(
            ("train", "val", "test"),
            standardise(*(mean[rows[s]] for s in ("train", "val", "test"))),
            strict=True,
        )
    )
    target = np.where(mask["train"] == 1, 0.5 * y["train"] + 0.5 * soft, soft)
    best, fit = (-1.0, None), None
    for l2 in sorted(CFG["l2_grid"], reverse=True):
        fit = w, b = fit_linear(x["train"], target, np.ones_like(target), l2, init=fit)
        val = macro_auc(y["val"], mask["val"], x["val"] @ w + b)
        if val > best[0]:
            best = (val, x["test"] @ w + b)
    return best[1]


class Contrast(nn.Module):
    """Slide encoder for label-free training: attention pooling plus a projection for the loss."""

    def __init__(self, dim, hidden=256):
        super().__init__()
        self.pool = Attention(dim, 1, hidden)
        self.project = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 128))

    def forward(self, tiles):
        return nn.functional.normalize(self.project(self.pool.embed(tiles)), dim=-1)


def train_contrast(tiles, train_rows, groups, args, seed):
    """Two disjoint tile subsets of a slide should agree and differ from other slides (InfoNCE).
    With groups, every batch comes from one site and scanner, so the site cannot solve the task."""
    torch.manual_seed(seed)
    model = Contrast(tiles.shape[2], args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    train = torch.tensor(train_rows)
    pools = (
        [torch.arange(len(train))]
        if groups is None
        else [torch.tensor(np.flatnonzero(groups == g)) for g in np.unique(groups)]
    )
    pools = [p for p in pools if len(p) >= 16]
    steps = args.epochs * len(train) // args.batch
    for _ in range(steps):
        pool = pools[int(torch.randint(len(pools), ()))] if groups is not None else pools[0]
        pick = pool[torch.randperm(len(pool))[: args.batch]]
        sub = torch.randperm(tiles.shape[1])
        batch = tiles[train[pick]]
        a = model(batch[:, sub[: args.tiles // 2]].float())
        b = model(batch[:, sub[args.tiles // 2 : args.tiles]].float())
        logits = a @ b.T / 0.1
        target = torch.arange(len(pick))
        loss = (
            nn.functional.cross_entropy(logits, target)
            + nn.functional.cross_entropy(logits.T, target)
        ) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.pool, loss.item()


def run_contrast(name, args):
    """Label-free slide encoder per fold (training split only), scored with the linear probe."""
    slides, tiles, _ = load(args.encoder)
    row_of = {s: i for i, s in enumerate(slides.slide_id)}
    embeddings, start = {}, time.time()
    for organ in CFG["findings"]:
        for design in args.designs:
            for k, frame in enumerate(folds(organ, design)):
                if args.only_fold not in (None, k):
                    continue
                part = frame[frame.slide_id.isin(row_of) & (frame.split == "train")]
                rows = [row_of[i] for i in part.slide_id]
                groups = (part.site + part.slide_source).to_numpy() if args.within_site else None
                model, loss = train_contrast(
                    tiles, rows, groups, args, CFG["seed"] + args.seed_offset + k
                )
                embeddings[organ, design, k] = embed_all(model, tiles).numpy()
                print(
                    f"{name} {organ} {design} fold {k}: loss {loss:.3f}, {time.time() - start:.0f}s",
                    flush=True,
                )
    evaluate(
        name,
        list(slides.slide_id),
        lambda *key: embeddings[key],
        designs=args.designs,
        only_fold=args.only_fold,
        meta="fivefold" in args.designs,
    )


def run_pooling(encoder):
    """Linear probe on each stored pooling statistic and on the mean of the cached tile sample."""
    slides, tiles, stats, _ = open_cache(encoder)
    ids = list(slides.slide_id)
    pooled = {name: np.asarray(stats[:, i]) for i, name in enumerate(STATS)}
    pooled["mean_of_sample"] = np.asarray(tiles).astype(np.float32).mean(1)
    pooled["mean+max"] = np.hstack([pooled["mean"], pooled["max"]])
    pooled["mean+std"] = np.hstack([pooled["mean"], pooled["std"]])
    for name, emb in pooled.items():
        evaluate(f"{encoder}_pool_{name}", ids, emb, meta=name in ("mean", "max"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["pooling", "attention", "contrast", "smoke"])
    parser.add_argument("--name", default=None)
    parser.add_argument("--encoder", default="virchow2")
    parser.add_argument("--designs", nargs="+", default=["fivefold", "loso_nested"])
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--tiles", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--adversary", type=float, default=0.0)
    parser.add_argument("--all-labels", action="store_true")
    parser.add_argument("--distill", action="store_true")
    parser.add_argument("--within-site", action="store_true")
    parser.add_argument("--only-fold", type=int, default=None)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--first", type=int, default=0, help="use only the first N sampled tiles")
    parser.add_argument("--pca", type=int, default=0, help="reduce tile embeddings to N dimensions")
    parser.add_argument("--bits", type=int, default=0, choices=[0, 1, 8], help="bits per value")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    every = {  # every finding of last year's label configuration, as auxiliary tasks
        organ: [c[6:] for c in folds(organ, "fivefold")[0].columns if c.startswith("label_")]
        for organ in CFG["findings"]
    }
    args.labels = every if args.all_labels else None
    if args.task == "smoke":  # every training path once: one fold, one epoch
        args.only_fold, args.epochs, args.designs, args.distill = 0, 1, ["fivefold"], True
        run_attention("smoke_attention", args)
        args.adversary, args.labels = 1.0, every
        run_attention("smoke_attention_adversary_all_labels", args)
        args.within_site = True
        run_contrast("smoke_contrast_within_site", args)
    elif args.task == "pooling":
        run_pooling(args.encoder)
    elif args.task == "contrast":
        run_contrast(args.name or f"{args.encoder}_contrast", args)
    else:
        run_attention(args.name or f"{args.encoder}_attention", args)
