"""Public slides for the PCA deck: TCGA-LIHC liver H&E slides from the GDC, with a tissue grid.

Run `pixi run pca-public`. Writes the slides, one HDF5 patch grid per slide and `sample.csv`
to the cache, in the layout `data.py` reads, so the deck code is the same for both sources.
"""

import json
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import openslide
import pandas as pd

GDC = "https://api.gdc.cancer.gov"
THUMB_PX_PER_PATCH = 8
DOWNLOADS = 4
ATTEMPTS = 100


def gdc_slides(project):
    """Open-access diagnostic slides of a GDC project: file id, name, size and case barcode."""
    fields = ["file_id", "file_name", "file_size", "cases.submitter_id"]
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "cases.project.project_id", "value": project}},
            {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
            {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
        ],
    }
    body = {"filters": filters, "fields": ",".join(fields), "size": 5000, "format": "JSON"}
    request = urllib.request.Request(
        f"{GDC}/files", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as response:
        hits = json.load(response)["data"]["hits"]
    return pd.DataFrame(
        {
            "file_id": [hit["file_id"] for hit in hits],
            "slide_id": [hit["file_name"].removesuffix(".svs") for hit in hits],
            "size": [hit["file_size"] for hit in hits],
            "case_id": [hit["cases"][0]["submitter_id"] for hit in hits],
        }
    )


def pick(slides, config):
    """The same number of slides from each of the largest tissue source sites (TCGA-<site>-...)."""
    slides = slides[slides["size"] <= config["max_slide_mb"] * 2**20].copy()
    slides["site"] = slides.case_id.str.split("-").str[1]
    sites = slides.site.value_counts().index[: config["sites"]]
    rng = np.random.default_rng(config["seed"])
    count = config["slides_per_site"]
    picked = [
        group.iloc[rng.permutation(len(group))[:count]]
        for site, group in slides.groupby("site")
        if site in sites
    ]
    return pd.concat(picked).sort_values("slide_id")


def download(file_id, size, target):
    """Fetch a file, resuming after dropped connections (the GDC resets long downloads)."""
    if target.exists():
        return
    partial = target.with_suffix(".part")
    for _ in range(ATTEMPTS):
        done = partial.stat().st_size if partial.exists() else 0
        if done >= size:
            break
        request = urllib.request.Request(
            f"{GDC}/data/{file_id}", headers={"Range": f"bytes={done}-"}
        )
        try:
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                open(partial, "ab") as out,
            ):
                while chunk := response.read(2**22):
                    out.write(chunk)
        except OSError:
            continue
    if partial.stat().st_size != size:
        raise OSError(f"incomplete download: {target.name}")
    partial.rename(target)


def tissue_mask(image, saturation=0.07):
    """Tissue = coloured pixels; glass and background are grey or white."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    high, low = pixels.max(axis=2), pixels.min(axis=2)
    return ((high - low) / np.maximum(high, 1e-6) > saturation) & (high > 0.2)


def tissue_grid(wsi_path, config):
    """Level-0 corners of the patches that are mostly tissue, patch edge, and slide size."""
    with openslide.OpenSlide(wsi_path) as slide:
        mpp = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
        edge = round(config["patch_size_px"] * config["patch_mpp"] / mpp)
        width, height = slide.dimensions
        columns, rows = width // edge, height // edge
        size = (columns * THUMB_PX_PER_PATCH, rows * THUMB_PX_PER_PATCH)
        mask = tissue_mask(slide.get_thumbnail(size).resize(size))
    cells = mask.reshape(rows, THUMB_PX_PER_PATCH, columns, THUMB_PX_PER_PATCH).mean(axis=(1, 3))
    row, column = np.nonzero(cells >= config["min_tissue"])
    return np.stack([column, row], axis=1) * edge, edge, width, height


def write_grid(wsi_path, target, config):
    if target.exists():
        return
    corners, edge, width, height = tissue_grid(wsi_path, config)
    with h5py.File(target, "w") as handle:
        coords = handle.create_dataset("coords", data=corners.astype(np.int64))
        coords.attrs.update(patch_size_level0=edge, level0_width=width, level0_height=height)


def main(config_path):
    with open(config_path, "rb") as stream:
        config = tomllib.load(stream)
    cache = Path(config["cache"])
    folder = cache / "slides"
    folder.mkdir(parents=True, exist_ok=True)
    sample = pick(gdc_slides(config["gdc_project"]), config)

    def fetch(row):
        wsi = folder / f"{row.slide_id}.svs"
        download(row.file_id, row.size, wsi)
        write_grid(wsi, folder / f"{row.slide_id}.h5", config)
        print(row.slide_id, flush=True)

    with ThreadPoolExecutor(DOWNLOADS) as pool:
        list(pool.map(fetch, sample.itertuples()))
    sample["wsi_path"] = [str(folder / f"{slide}.svs") for slide in sample.slide_id]
    sample["path"] = [str(folder / f"{slide}.h5") for slide in sample.slide_id]
    columns = ["slide_id", "site", "case_id", "wsi_path", "path", "file_id"]
    sample[columns].to_csv(cache / "sample.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/pca-slides.toml")
