"""Cache pooled statistics and a random tile sample of every cohort slide for one encoder."""

import argparse
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bp26.specialize.probe import CFG, OUT, cohort_slides

K = CFG["tiles_per_slide"]
STATS = ("mean", "max", "min", "std")


def newest_paths(encoder: str) -> dict:
    """Per slide, the newest feature file the index does not refuse."""
    index = pd.read_csv(CFG["feature_index"], low_memory=False)
    index = index[(index.encoder == encoder) & ~index.refused.fillna(False).astype(bool)]
    index = index.sort_values("timestamp").drop_duplicates("slide_id", keep="last")
    return dict(zip(index.slide_id, index.path, strict=True))


def cache_dir(encoder: str) -> Path:
    return OUT / "cache" / encoder


def open_cache(encoder: str, mode: str = "r"):
    """Memory maps of the cache: slides frame, tile sample (n, K, D), stats (n, 4, D), tile counts."""
    base = cache_dir(encoder)
    slides = pd.read_csv(base / "slides.csv")
    dim = int((base / "dim.txt").read_text())
    n = len(slides)
    tiles = np.memmap(base / "tiles.f16", np.float16, mode, shape=(n, K, dim))
    stats = np.memmap(base / "stats.f32", np.float32, mode, shape=(n, len(STATS), dim))
    count = np.memmap(base / "count.i32", np.int32, mode, shape=(n,))
    return slides, tiles, stats, count


MAPS = {}


def read_slide(job):
    row, slide_id, path, encoder = job
    if encoder not in MAPS:  # opened once per worker
        MAPS[encoder] = open_cache(encoder, "r+")
    try:
        with h5py.File(path) as handle:
            x = handle["features"][:].astype(np.float32)
    except OSError as error:
        return row, 0, str(error)
    x = x.reshape(-1, x.shape[-1])
    rng = np.random.default_rng(zlib.crc32(slide_id.encode()))
    pick = rng.choice(len(x), K, replace=len(x) < K)
    _, tiles, stats, count = MAPS[encoder]
    tiles[row] = x[pick].astype(np.float16)
    stats[row] = np.stack([x.mean(0), x.max(0), x.min(0), x.std(0)])
    count[row] = len(x)
    return row, len(x), ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="virchow2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    base = cache_dir(args.encoder)
    base.mkdir(parents=True, exist_ok=True)
    paths = newest_paths(args.encoder)
    slides = cohort_slides()
    slides = slides[slides.slide_id.isin(paths)].drop_duplicates("slide_id").reset_index(drop=True)
    if not (base / "slides.csv").exists():
        with h5py.File(paths[slides.slide_id[0]]) as handle:
            dim = handle["features"].shape[-1]
        slides.to_csv(base / "slides.csv", index=False)
        (base / "dim.txt").write_text(str(dim))
        n = len(slides)
        np.memmap(base / "tiles.f16", np.float16, "w+", shape=(n, K, dim)).flush()
        np.memmap(base / "stats.f32", np.float32, "w+", shape=(n, len(STATS), dim)).flush()
        np.memmap(base / "count.i32", np.int32, "w+", shape=(n,)).flush()
    slides, _, _, count = open_cache(args.encoder)
    todo = [(i, s, paths[s], args.encoder) for i, s in enumerate(slides.slide_id) if count[i] == 0][
        : args.limit
    ]
    print(f"{args.encoder}: {len(slides)} cohort slides, {len(todo)} to read", flush=True)
    start, failed = time.time(), 0
    with Pool(args.workers) as pool:
        for done, (_, n, error) in enumerate(pool.imap_unordered(read_slide, todo, 4), 1):
            failed += n == 0
            if error:
                print("failed:", error[:200], flush=True)
            if done % 250 == 0 or done == len(todo):
                print(
                    f"{done}/{len(todo)} read, {failed} failed, {time.time() - start:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
