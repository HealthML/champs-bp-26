"""Store the cached tile sample of every cohort slide as JPEG images in one file.

GPU jobs then read pixels from a local memory map instead of decoding whole-slide images over the
network, which limited fine-tuning to about 85 tiles per second.
"""

import argparse
import io
import multiprocessing
import time
import tomllib
import zlib
from pathlib import Path

import h5py
import numpy as np
import openslide
import pandas as pd
from PIL import Image

from bp26.specialize.cache_tiles import newest_paths, open_cache
from bp26.specialize.probe import CFG, OUT, folds

FT = tomllib.loads(Path("configs/specialize/finetune.toml").read_text())
K, SIDE = CFG["tiles_per_slide"], 224
BASE = OUT / "cache" / "pixels"  # where this module builds the sample
SHARED = Path(CFG["pixels"])  # its copy on the CHAMPS share, read when it exists
PIXELS = SHARED if (SHARED / "index.npy").exists() else BASE


def slide_table() -> pd.DataFrame:
    """Slides of the tile cache, in its row order, with coordinate file and slide path."""
    slides, *_ = open_cache(FT["coords_encoder"])
    slides["coords_path"] = slides.slide_id.map(newest_paths(FT["coords_encoder"]))
    wsi = pd.concat([folds(o, "fivefold")[0] for o in CFG["findings"]]).drop_duplicates("slide_id")
    slides["wsi"] = FT["data_root"] + "/" + slides.slide_id.map(wsi.set_index("slide_id").wsi_path)
    return slides


def read_tiles(job):
    """Sampled tiles first..last of one slide as JPEG bytes, in the order of the embedding cache.
    Tiles are read row by row with a large decode cache: NDPI files decode a full-width strip per
    read, which tiles of the same grid row can share."""
    row, slide_id, coords_path, wsi, quality, first, last = job
    try:
        with h5py.File(coords_path) as handle:
            coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
        rng = np.random.default_rng(zlib.crc32(slide_id.encode()))
        pick = coords[rng.choice(len(coords), K, replace=len(coords) < K)[first:last]]
        slide = openslide.OpenSlide(wsi)
        slide.set_cache(openslide.OpenSlideCache(1 << 28))
        level = slide.get_best_level_for_downsample(size / SIDE + 0.01)
        side = round(size / slide.level_downsamples[level])
        out = [b""] * len(pick)
        for t in np.argsort(pick[:, 1], kind="stable"):
            x, y = pick[t]
            tile = slide.read_region((int(x), int(y)), level, (side, side)).convert("RGB")
            buffer = io.BytesIO()
            tile.resize((SIDE, SIDE)).save(buffer, "JPEG", quality=quality)
            out[t] = buffer.getvalue()
        slide.close()
    except Exception as error:  # a slide that cannot be read stays empty in the index
        return row, [], f"{type(error).__name__}: {error}"
    return row, out, ""


def open_pixels():
    """Index (n, K, 2) of byte offset and length, and the memory-mapped JPEG file."""
    index = np.load(PIXELS / "index.npy")
    return index, np.memmap(PIXELS / "tiles.bin", np.uint8, "r")


def decode(blob, index, row, tile) -> np.ndarray:
    offset, length = index[row, tile]
    return np.asarray(Image.open(io.BytesIO(blob[offset : offset + length])).convert("RGB"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--tiles", type=int, nargs=2, default=[0, K], help="range of the sample")
    args = parser.parse_args()
    first, last = args.tiles
    BASE.mkdir(parents=True, exist_ok=True)
    slides = slide_table()
    if (BASE / "index.npy").exists():
        index = np.load(BASE / "index.npy")
    else:
        index = np.zeros((len(slides), K, 2), np.int64)
    todo = [
        (i, r.slide_id, r.coords_path, r.wsi, args.quality, first, last)
        for i, r in enumerate(slides.itertuples())
        if index[i, first:last, 1].min() == 0
    ][: args.limit]
    print(f"{len(slides)} slides, {len(todo)} to read, tiles {first}-{last}", flush=True)
    start, failed, saved = time.time(), 0, time.time()
    with (
        (BASE / "tiles.bin").open("ab") as blob,
        multiprocessing.get_context("fork").Pool(args.workers) as pool,
    ):
        for done, (row, tiles, error) in enumerate(pool.imap_unordered(read_tiles, todo), 1):
            if error:
                failed += 1
                print("failed:", error[:160], flush=True)
            for t, data in enumerate(tiles):
                index[row, first + t] = blob.tell(), len(data)
                blob.write(data)
            if time.time() - saved > 60 or done == len(todo):
                blob.flush()
                np.save(BASE / "index.tmp.npy", index)
                (BASE / "index.tmp.npy").replace(BASE / "index.npy")
                saved = time.time()
                rate = done * (last - first) / (time.time() - start)
                print(
                    f"{done}/{len(todo)} slides, {failed} failed, {rate:.0f} tiles/s, "
                    f"{blob.tell() / 1e9:.1f} GB",
                    flush=True,
                )
    if not (index[:, :, 1] == 0).any():
        (BASE / "complete").write_text(f"{len(slides)} slides, quality {args.quality}\n")


if __name__ == "__main__":
    main()
