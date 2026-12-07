"""Derived data for the PCA deck: a slide sample, image patches and one slide's features.

Raw slides and features are only read. Everything written goes to the cache directory.
"""

import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import openslide
import pandas as pd
from PIL import Image

from bp26.attention.data import load_catalog

READ_THREADS = 8


def sample_slides(config):
    """Liver H&E slides with features, the same number per site (cached)."""
    target = Path(config["cache"]) / "sample.csv"
    if target.exists():
        return pd.read_csv(target)
    with open(config["viewer_config"], "rb") as stream:
        catalog = load_catalog(tomllib.load(stream))
    liver = catalog[(catalog.organ == "liver") & (catalog.stain == "HE") & (catalog.path != "")]
    rng = np.random.default_rng(config["seed"])
    count = config["slides_per_site"]
    picked = [group.iloc[rng.permutation(len(group))[:count]] for _, group in liver.groupby("site")]
    sample = pd.concat(picked)[["slide_id", "site", "case_id", "wsi_path", "path"]]
    target.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(target, index=False)
    return sample


def thumbnail(row, config):
    """Path of a cached JPEG thumbnail of one slide."""
    size = config["tissue_thumbnail_px"]
    target = Path(config["cache"]) / f"thumbnail-{row.slide_id}-{size}.jpg"
    if not target.exists():
        with openslide.OpenSlide(row.wsi_path) as slide:
            slide.get_thumbnail((size, size)).convert("RGB").save(target, quality=92)
    return target


def patch_grid(row):
    """Level-0 corner of every patch of a slide and the patch edge length in level-0 pixels."""
    with h5py.File(row.path, "r") as handle:
        return handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])


def read_patches(row, corners, edge, pixels):
    """Cut patches from a slide and shrink them to `pixels` x `pixels` RGB."""
    with openslide.OpenSlide(row.wsi_path) as slide:
        regions = [slide.read_region((int(x), int(y)), 0, (edge, edge)) for x, y in corners]
    resized = [region.convert("RGB").resize((pixels, pixels), Image.LANCZOS) for region in regions]
    return np.stack([np.asarray(image) for image in resized])


def image_patches(sample, config):
    """Random tissue patches of every sampled slide (cached).

    Returns uint8 images, the index of each patch's slide in `sample`, and its level-0 corner.
    """
    target = Path(config["cache"]) / f"patches{config['patch_px']}.npz"
    if target.exists():
        with np.load(target) as saved:
            return saved["patches"], saved["slide"], saved["coords"]
    seeds = np.random.default_rng(config["seed"]).integers(0, 2**31, len(sample))

    def cut(item):
        index, row = item
        corners, edge = patch_grid(row)
        order = np.random.default_rng(seeds[index]).permutation(len(corners))
        chosen = corners[order[: config["patches_per_slide"]]]
        return read_patches(row, chosen, edge, config["patch_px"]), chosen

    with ThreadPoolExecutor(READ_THREADS) as pool:
        results = list(pool.map(cut, enumerate(sample.itertuples())))
    patches = np.concatenate([stack for stack, _ in results])
    coords = np.concatenate([chosen for _, chosen in results])
    slide = np.concatenate([np.full(len(stack), index) for index, (stack, _) in enumerate(results)])
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, patches=patches, slide=slide, coords=coords)
    return patches, slide, coords


def sharp_patch(row, corner, pixels=224):
    """One patch again, at display resolution."""
    _, edge = patch_grid(row)
    return read_patches(row, [corner], edge, pixels)[0]


def held_out_cases(sample, config):
    """Boolean per sampled slide: its case is held out. Splits by case, never by patch."""
    cases = np.sort(sample.case_id.unique())
    rng = np.random.default_rng(config["seed"])
    count = max(1, round(config["test_fraction"] * len(cases)))
    return sample.case_id.isin(rng.permutation(cases)[:count]).to_numpy()


def slide_features(row):
    """Virchow2 patch features of one slide, with each patch's column and row on the patch grid."""
    with h5py.File(row.path, "r") as handle:
        features = handle["features"][:].astype(np.float64)
        attributes = handle["coords"].attrs
        edge = int(attributes["patch_size_level0"])
        cells = handle["coords"][:] // edge
        shape = (
            int(attributes["level0_height"]) // edge + 1,
            int(attributes["level0_width"]) // edge + 1,
        )
    return features, cells, shape
