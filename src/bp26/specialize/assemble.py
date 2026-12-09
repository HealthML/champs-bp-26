"""Join the per-fold runs of one recipe into five-fold results and out-of-fold embeddings.

Each fold's encoder was tuned on that fold's training split, so a slide's out-of-fold embedding
comes from the encoder that had it in the test split.

    python -m bp26.specialize.assemble <tag> [--tiles 24] [--folds 0 1 2 3 4]
"""

import argparse
from functools import cache

import numpy as np
import pandas as pd

from bp26.specialize.probe import CFG, OUT, evaluate, folds, record


def join_predictions(tag, kind, tiles, fold_ids, suffix=""):
    """One record over the folds from the per-fold test predictions."""
    parts = [
        pd.read_parquet(
            OUT / "preds" / f"{tag}_fold{k}_{kind}_{tiles}tiles_fold{k}{suffix}.parquet"
        )
        for k in fold_ids
    ]
    name = f"{tag}_{len(fold_ids)}folds_{kind}_{tiles}tiles{suffix}"
    return record(name, pd.concat(parts), {"name": name, "folds": list(fold_ids)})


def out_of_fold(tag, kind, tiles, fold_ids):
    """Mean tile embedding of every slide from the encoder that never saw its labels."""
    slides = pd.read_csv(OUT / "embeddings" / f"{tag}_fold{fold_ids[0]}" / "slides.csv")
    slides["test_fold"] = -1
    for organ in CFG["findings"]:
        for k in fold_ids:
            frame = folds(organ, "fivefold")[k]
            test = set(frame.slide_id[frame.split == "test"])
            slides.loc[slides.slide_id.isin(test) & (slides.organ == organ), "test_fold"] = k
    out = None
    for k in fold_ids:
        emb = np.load(OUT / "embeddings" / f"{tag}_fold{k}" / f"{kind}_mean{tiles}.npy")
        out = np.zeros_like(emb) if out is None else out
        out[slides.test_fold == k] = emb[slides.test_fold == k]
    target = OUT / "embeddings" / f"{tag}_out_of_fold"
    target.mkdir(parents=True, exist_ok=True)
    slides.to_csv(target / "slides.csv", index=False)
    np.save(target / f"{kind}_mean{tiles}.npy", out)
    print(target, out.shape, slides.test_fold.value_counts().sort_index().to_dict())


def probe_per_fold(tag, kind, tiles, fold_ids):
    """Linear probe and metadata readout over the folds, each fold on its own encoder."""
    slides = pd.read_csv(OUT / "embeddings" / f"{tag}_fold{fold_ids[0]}" / "slides.csv")
    load = cache(
        lambda k: np.load(OUT / "embeddings" / f"{tag}_fold{k}" / f"{kind}_mean{tiles}.npy")
    )
    name = f"{tag}_{len(fold_ids)}folds_{kind}_{tiles}tiles"
    evaluate(name, list(slides.slide_id), lambda organ, design, k: load(k), designs=("fivefold",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--kind", default="tuned")
    parser.add_argument("--tiles", type=int, default=24)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    join_predictions(args.tag, args.kind, args.tiles, args.folds, "_attention_direct")
    if len(args.folds) == 5:
        probe_per_fold(args.tag, args.kind, args.tiles, args.folds)
    else:
        join_predictions(args.tag, args.kind, args.tiles, args.folds)
    out_of_fold(args.tag, args.kind, args.tiles, args.folds)
