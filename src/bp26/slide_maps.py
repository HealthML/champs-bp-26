"""Whole-slide "fatty liver" heatmaps to look at, from the values that `fine_check score` saved.

The pictures show whole slides: they stay on the cluster, and Claude must not open them.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bp26.fine_check import CFG as FINE
from bp26.fine_check import EXTRA, WORDS, chosen_slides, open_slide, read_tile
from bp26.heatmap import CFG as HEAT_CFG
from bp26.heatmap import tissue_share
from bp26.patch_check import quarters

CFG = HEAT_CFG["slide_maps"]
OUT = Path(CFG["out_dir"])


def corners(coords: np.ndarray, spots: np.ndarray, size: int) -> np.ndarray:
    """Level-0 corner (x, y) of every quarter; quarters count in reading order."""
    half = size // 2
    return coords[spots[:, 0]] + np.stack([spots[:, 1] % 2, spots[:, 1] // 2], 1) * half


def raster(at: np.ndarray, value: np.ndarray, half: int, box, scale: float) -> np.ndarray:
    """Areas drawn on the overview grid (rows, columns); nan where nothing was scored."""
    x0, y0, x1, y1 = box
    shape = (round((y1 - y0) / scale), round((x1 - x0) / scale))
    out = np.full(shape, np.nan, np.float32)
    first = np.floor((at - [x0, y0]) / scale).astype(int)
    last = np.ceil((at + half - [x0, y0]) / scale).astype(int)
    for (c0, r0), (c1, r1), v in zip(first, last, value, strict=True):
        out[r0:r1, c0:c1] = v
    return out


def hottest_apart(value: np.ndarray, at: np.ndarray, distance: float, k: int) -> list[int]:
    """The k hottest areas that are at least `distance` from each other."""
    chosen = []
    for i in np.argsort(-np.nan_to_num(value, nan=-np.inf)):
        if not np.isfinite(value[i]) or len(chosen) == k:
            break
        if all(np.abs(at[i] - at[j]).max() >= distance for j in chosen):
            chosen.append(int(i))
    return chosen


def draw(path, overview, heat, ruled_out, limits, boxes, close_ups, hot: int) -> None:
    """Slide, slide with heatmap, then close-ups. `boxes` are (column, row, side) on the overview,
    the `hot` hottest first; `close_ups` are the images in the same order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    def named(i):
        return f"H{i + 1}" if i < hot else f"R{i - hot + 1}"

    wide = overview.shape[1] >= overview.shape[0]
    fig = plt.figure(figsize=(16, 15), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1])
    axes = top.subplots(2, 1) if wide else top.subplots(1, 2)
    grey = np.where(ruled_out, 0.5, np.nan)
    for ax in axes:
        ax.imshow(overview)
        ax.set(xticks=[], yticks=[])
    axes[0].set_title("The slide")
    axes[1].set_title('Heatmap "fatty liver"\n(grey: looks like ordinary fat tissue, ruled out)')
    axes[1].imshow(grey, cmap="gray", vmin=0, vmax=1, alpha=0.7)
    shown = axes[1].imshow(heat, cmap="inferno", vmin=limits[0], vmax=limits[1], alpha=0.75)
    top.colorbar(shown, ax=axes, shrink=0.6, label="heat (same scale on all slides)")
    for i, (c, r, side) in enumerate(boxes):
        colour = "cyan" if i < hot else "lime"
        axes[0].add_patch(Rectangle((c, r), side, side, fill=False, ec="black", lw=1.2))
        axes[1].add_patch(Rectangle((c, r), side, side, fill=False, ec=colour, lw=1.2))
        axes[1].annotate(named(i), (c + side, r), color=colour, fontsize=11, weight="bold")
    cells = bottom.subplots(2, len(close_ups) // 2)
    for i, (ax, image) in enumerate(zip(cells.ravel(), close_ups, strict=True)):
        ax.imshow(image)
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"{named(i)}: {'hottest' if i < hot else 'random'}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def one_slide(job) -> tuple[float, float]:
    """Draws one slide. Returns the tissue share inside and outside the scored areas: if the map
    were shifted or flipped against the slide, the two would be alike."""
    number, wsi, at, value, allowed, size, limits = job
    half, rng = size // 2, np.random.default_rng(CFG["seed"] + number)
    margin = 2 * size
    x0, y0 = np.maximum(at.min(0) - margin, 0)
    slide, level, side = open_slide(wsi, size)
    x1, y1 = np.minimum(at.max(0) + half + margin, slide.dimensions)
    scale = max(x1 - x0, y1 - y0) / CFG["longest_side"]
    low = slide.get_best_level_for_downsample(scale + 0.01)
    factor = slide.level_downsamples[low]
    region = slide.read_region(
        (int(x0), int(y0)), low, (round((x1 - x0) / factor), round((y1 - y0) / factor))
    )
    from PIL import Image

    # transparent pixels lie outside the scanned area: show them as glass, not black
    paper = Image.new("RGBA", region.size, "white")
    paper.alpha_composite(region)
    box = (x0, y0, x1, y1)
    heat = raster(at, np.where(allowed, value, np.nan), half, box, scale)
    ruled_out = np.isfinite(raster(at[~allowed], value[~allowed], half, box, scale))
    overview = np.asarray(paper.convert("RGB").resize(heat.shape[::-1]))
    hot = hottest_apart(np.where(allowed, value, np.nan), at, CFG["apart"] * half,
                        CFG["close_ups"])  # fmt: skip
    rest = np.setdiff1d(np.arange(len(at)), hot)
    picks = hot + rng.choice(rest, 2 * CFG["close_ups"] - len(hot), replace=False).tolist()
    images = []
    for i in picks:
        # the area may be any quarter: read a full patch from its corner and keep its first quarter
        images.append(quarters(read_tile(slide, level, side, *at[i]))[0])
    slide.close()
    boxes = [(*((at[i] - [x0, y0]) / scale), half / scale) for i in picks]
    draw(
        OUT / f"slide_{number:02d}.png", overview, heat, ruled_out, limits, boxes, images, len(hot)
    )
    scored = np.isfinite(heat) | ruled_out
    return float(tissue_share(overview[scored][None, None])[0]), float(
        tissue_share(overview[~scored][None, None])[0]
    )


def main(workers: int) -> None:
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    proj, _ = load_text_side()
    _, text = load_model(EXTRA)
    fat, normal, adipose = (WORDS.index(w) for w in ("fat", "normal", "adipose"))
    found = []
    for s in chosen_slides().itertuples():
        saved = np.load(Path(FINE["out_dir"]) / "scores" / f"{s.slide_id}.npz")
        with h5py.File(s.bag) as handle:
            stored = handle["features"][:].astype(np.float32) @ proj
            coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
        gate = ((stored @ text.numpy().T) / np.linalg.norm(stored, axis=1, keepdims=True))[
            saved["spots"][:, 0]
        ]
        value = saved["heat"][:, fat] - saved["heat"][:, normal]
        allowed = gate[:, fat] > gate[:, adipose]
        found.append(
            (s.slide_id, s.wsi, corners(coords, saved["spots"], size), value, allowed, size)
        )
    mean = np.array([v[a].mean() if a.any() else -np.inf for *_, v, a, _ in found])
    areas = np.array([len(v) for *_, v, _, _ in found])
    ruled_out = np.array([1 - a.mean() for *_, a, _ in found])
    print(f"{len(found)} slides, {(areas < CFG['min_areas']).sum()} with too few areas; share of areas "
          f"ruled out as fat tissue: median {np.median(ruled_out):.2f}, "
          f"range {ruled_out.min():.2f} to {ruled_out.max():.2f}")  # fmt: skip
    large = np.flatnonzero(areas >= CFG["min_areas"])
    large = large[np.argsort(mean[large])]
    order = large[np.linspace(0, len(large) - 1, CFG["slides"]).round().astype(int)]
    limits = np.percentile(np.concatenate([v[a] for *_, v, a, _ in found]), [5, 99.5])
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, *found[i][1:], limits) for n, i in enumerate(order, 1)]
    pd.DataFrame({"number": range(1, len(order) + 1), "slide_id": [found[i][0] for i in order],
                  "mean_heat": mean[order].round(4), "areas": areas[order],
                  "ruled_out": ruled_out[order].round(3)}).to_csv(OUT / "key.csv", index=False)  # fmt: skip
    with ProcessPoolExecutor(workers) as pool:
        for n, (inside, outside) in enumerate(pool.map(one_slide, jobs), 1):
            print(f"slide_{n:02d}: tissue inside scored areas {inside:.2f}, outside {outside:.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
