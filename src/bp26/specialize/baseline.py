"""Reproduce the baseline: last year's stored MIL scores and our linear probe on frozen Virchow2."""

from pathlib import Path

import h5py
import pandas as pd

from bp26.specialize.probe import CFG, evaluate, pooled_and_foldmean


def last_year() -> pd.DataFrame:
    """Macro AUROC of last year's GPU-trained MIL runs, from their stored test predictions."""
    p = pd.read_parquet(Path(CFG["artifacts"]) / "predictions.parquet")
    p = p[(p.split == "test") & (p.train_fraction == 1.0) & (p.label_variant == CFG["variant"])]
    p = p.rename(columns={"y_true": "y", "mask": "keep"})
    rows = []
    for (organ, design, enc, agg), g in p.groupby(
        ["organ_group", "design", "encoder", "aggregator"]
    ):
        pooled, foldmean = pooled_and_foldmean(g)
        rows.append(
            dict(organ=organ, design=design, encoder=enc, agg=agg, pooled=pooled, foldmean=foldmean)
        )
    return pd.DataFrame(rows).round(4)


def meanpool_virchow2():
    with h5py.File(CFG["meanpool_virchow2"]) as h:
        ids = [s.decode() if isinstance(s, bytes) else s for s in h["slide_ids"][:]]
        return ids, h["embeddings"][:]


if __name__ == "__main__":
    print(last_year().to_string())
    evaluate("virchow2_mean_frozen", *meanpool_virchow2())
