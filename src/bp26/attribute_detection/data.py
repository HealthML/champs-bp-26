"""Slide embeddings and their labels: site, scanner, stain, organ, age, sex, cause of death."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

STAINS = {"HE", "GRAM", "GMS", "TRICHROME", "IRON", "PAS", "AFB", "ZN", "MUCICARMINE"}
LUNGS = ["left_lung", "right_lung"]


def scanner_label(wsi_path, mpp):
    """Scanner group from file type and pixel spacing; 0.22/0.44 are 40x/20x scans."""
    ext = str(wsi_path).rsplit(".", 1)[-1].lower()
    if ext == "svs" and 0.2 < mpp < 0.3:
        return "Aperio svs 0.25"
    if ext == "ndpi" and 0.4 < mpp < 0.5:
        return "Hamamatsu ndpi 0.44"
    if ext == "ndpi" and 0.2 < mpp < 0.3:
        return "Hamamatsu ndpi 0.22"
    return "other"


def stain_label(slide_id):
    """Stain tag from the slide name; only Aperio slide names carry one."""
    tokens = str(slide_id).upper().replace("-", "_").split("_")
    hits = [token for token in tokens if token in STAINS]
    return hits[0] if hits else "unknown"


def load_embeddings(cfg):
    """Embedding matrix and one metadata row per slide, in the same order."""
    with h5py.File(cfg["embeddings"]) as handle:
        x = handle["embeddings"][:]
        ids = handle["slide_ids"][:].astype(str)
        n_patches = handle["n_patches"][:]
        done = handle["completed"][:]
    meta = pd.read_csv(cfg["slides"])
    inventory = pd.read_csv(cfg["inventory"], usecols=["wsi_path", "mpp_x"])
    meta = meta.merge(inventory.drop_duplicates("wsi_path"), on="wsi_path", how="left")
    meta = meta.set_index("embedding_row").loc[np.arange(len(ids))].reset_index()
    if not (meta.slide_id.values == ids).all():
        raise ValueError("slide order differs between the embedding file and the slide table")
    meta["n_patches_h5"] = n_patches
    meta["scanner"] = [scanner_label(p, m) for p, m in zip(meta.wsi_path, meta.mpp_x, strict=True)]
    meta["stain"] = meta.slide_id.map(stain_label)
    keep = done & np.isfinite(x).all(1) & (n_patches > 0)
    return x[keep], meta[keep].reset_index(drop=True)


def add_labels(meta, cfg):
    """Join organ, age group, sex and underlying cause; unusable values become missing."""
    level2 = Path(cfg["level2"])
    organ = pd.read_parquet(cfg["organ_labels"], columns=["slide_id", "organ"])
    meta = meta.merge(organ.drop_duplicates("slide_id"), on="slide_id", how="left")
    demo = pd.read_csv(
        level2 / "CHAMPS_deid_basic_demographics.csv", usecols=["champs_deid", "sex", "age_group"]
    )
    cause = pd.read_csv(
        level2 / "CHAMPS_deid_decode_results.csv", usecols=["champs_deid", "UC_champs_group_desc"]
    )
    meta = meta.merge(demo.drop_duplicates("champs_deid"), on="champs_deid", how="left")
    meta = meta.merge(cause.drop_duplicates("champs_deid"), on="champs_deid", how="left")
    meta["organ"] = meta.organ.where(meta.organ != "other")
    meta["sex"] = meta.sex.where(meta.sex.isin(["Male", "Female"]))
    top = meta.drop_duplicates("champs_deid").UC_champs_group_desc.value_counts()
    top = top.drop("Undetermined", errors="ignore").index[: cfg["top_causes"]]
    meta["cause"] = meta.UC_champs_group_desc.where(meta.UC_champs_group_desc.isin(top))
    meta["stain_known"] = meta.stain.where(meta.stain != "unknown")
    meta["site"] = meta.site.where(meta.scanner != "other")
    meta["scanner_known"] = meta.scanner.where(meta.scanner != "other")
    return meta
