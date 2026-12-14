"""Read pooled frozen embeddings and verify their source against the feature index."""

import os
from pathlib import Path

import lance
import numpy as np
import pandas as pd
import pyarrow as pa

from bp26.inference.meanpool import select_slides
from bp26.probing import ProbeError


def from_lance(
    root: Path, index: Path, resolution: str, encoder: str, slide_ids: pd.Series
) -> dict[str, np.ndarray]:
    """Align both pools to the requested slides, leaving stale or unavailable rows as NaN."""
    dataset = lance.dataset(str(root / f"{encoder}.lance"))
    meta = dataset.schema.metadata or {}
    dim = int(meta.get(b"dim", b"0"))
    names = ("mean", "max")
    if meta.get(b"encoder") != encoder.encode() or dim <= 0:
        raise ProbeError("Invalid Lance encoder or dimension metadata")
    if any(dataset.schema.field(k).type != pa.list_(pa.float32(), dim) for k in names):
        raise ProbeError("Expected fixed-size float32 vectors matching the Lance dimension")

    # Read only the small manifest first, then fetch vectors for the eligible cohort.
    manifest = dataset.to_table(columns=["slide_id", "feature_path", "n_patches"]).to_pandas()
    if manifest.slide_id.isna().any() or not manifest.slide_id.is_unique:
        raise ProbeError("Missing or duplicate slide IDs")
    eligible = slide_ids.reset_index(drop=True).dropna().drop_duplicates(keep=False)
    paths = select_slides(index, resolution, encoder).set_index("slide_id").path
    rows = manifest[manifest.slide_id.isin(eligible) & manifest.n_patches.gt(0)].dropna()
    base = index.resolve().parent
    actual = rows.feature_path.map(lambda path: os.path.normpath(base / path))
    expected = rows.slide_id.map(paths.map(os.path.normpath))
    rows = rows[actual.eq(expected)]
    pools = {k: np.full((len(slide_ids), dim), np.nan, np.float32) for k in names}
    if rows.empty:
        return pools
    table = dataset.take(rows.index.tolist(), columns=["slide_id", *names])
    if table["slide_id"].to_pylist() != rows.slide_id.tolist():
        raise ProbeError("Lance manifest and vector rows disagree")
    output = eligible.index[pd.Index(eligible).get_indexer(rows.slide_id)].to_numpy()
    for k in names:
        values = table[k].combine_chunks()
        matrix = values.values.to_numpy(zero_copy_only=False).reshape(len(rows), dim)
        valid = values.is_valid().to_numpy(zero_copy_only=False) & np.isfinite(matrix).all(axis=1)
        pools[k][output[valid]] = matrix[valid]
    return pools
