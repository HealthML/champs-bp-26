"""Join explicit slide labels and align all representations before splitting."""

from pathlib import Path

import numpy as np
import pandas as pd

from bp26.attention.metadata import unique_mapping
from bp26.probing import ProbeError

ATTRIBUTES = {
    "site": ("site",),
    "country": ("country", "site_iso_code"),
    "scanner": ("scanner", "scanner_group"),
    "age_group": ("age_group",),
    "sex": ("sex",),
    "organ": ("organ",),
    "stain": ("stain", "staining"),
}


def read_table(path, columns=None):
    table = pd.read_csv(path, dtype=str, usecols=columns)
    # Leading/trailing spaces distinguish some real slide IDs in both exports.
    table = table.apply(lambda col: col if col.name == "slide_id" else col.str.strip())
    return table.replace(
        r"(?i)^(?:\s*|unknown|not recorded|missing|n/?a|nan|null|none)$", np.nan, regex=True
    )


def slide_table(path, columns=None):
    table = read_table(path, columns)
    if table.slide_id.isna().any() or table.slide_id.duplicated().any():
        raise ProbeError("Missing or duplicate slide IDs")
    return table


def metadata(cfg):
    """Retain row order. One patient may have multiple cases in the same or different organs."""
    table = read_table(Path(cfg["root"]) / cfg["slides"])
    if "labels" in cfg:
        extra = slide_table(cfg["labels"])
        table = table.merge(
            extra, on="slide_id", how="left", validate="m:1", suffixes=(False, False)
        )
    if "mapping" in cfg:
        mapping = read_table(cfg["mapping"], ["study_id", "champs_deid"])
        patients = table.case_id.map(unique_mapping(mapping, "study_id", "champs_deid"))
    else:
        patients = table[cfg["patient_column"]]
    if patients.groupby(table.case_id).nunique().gt(1).any():
        raise ProbeError("A case maps to multiple patients")
    needed = set(cfg["targets"]) | set(cfg.get("within", []))
    if cfg.get("organ"):
        needed.add("organ")
    if (
        "country" in needed
        and cfg["columns"]["country"] == "site_iso_code"
        and "site_iso_code" not in table
    ):
        demo = read_table(cfg["demographics"], ["champs_deid", "site_iso_code"])
        table["site_iso_code"] = patients.map(unique_mapping(demo, "champs_deid", "site_iso_code"))
    # Keep every position until the source arrays have been aligned.
    valid = table.slide_id.notna() & ~table.slide_id.duplicated(keep=False)
    frame = table[["slide_id", "case_id"]].assign(patient=patients, unique_slide=valid)
    for target in sorted(needed):
        column = cfg["columns"].get(target)
        if target == "scanner" and column == "scanner" and column not in table:
            from bp26.probing.scanners import scanner_labels

            frame[target] = scanner_labels(cfg, frame)
            continue
        if (
            column not in ATTRIBUTES[target]
            or column not in table
            or column == cfg.get("patient_column")
        ):
            raise ProbeError(f"Missing or unsupported metadata column for {target}")
        frame[target] = table[column]
        if target == "sex" and "sex_classes" in cfg:
            frame[target] = frame[target].where(frame[target].isin(cfg["sex_classes"]))
    return frame


def read_vectors(folder, pool, slides):
    values = np.load(folder / f"{pool}.npy", mmap_mode="r", allow_pickle=False)
    manifest = folder / "slides.csv"
    ids = slide_table(manifest, ["slide_id"]).slide_id if manifest.is_file() else slides
    if (
        values.ndim != 2
        or not values.shape[1]
        or len(values) != len(ids)
        or values.dtype.kind != "f"
    ):
        raise ProbeError("Expected one floating-point vector per manifest row")
    if ids is slides:
        return np.asarray(values, dtype=np.float32)
    rows = pd.Index(ids).get_indexer(slides)
    aligned = np.full((len(slides), values.shape[1]), np.nan, dtype=np.float32)
    aligned[rows >= 0] = values[rows[rows >= 0]]
    return aligned


def representations(cfg, frame):
    vectors, coverage = {}, {}
    for encoder in cfg["encoders"]:
        source = cfg["sources"][encoder]
        origin = source["provenance"]
        folder = Path(cfg["root"]) / source.get("dir", encoder)
        if origin not in ("frozen", "oof", "allcases"):
            raise ProbeError("Unknown representation provenance")
        if "_allcases" in (encoder + str(folder.resolve())).lower() and origin != "allcases":
            raise ProbeError("Incorrect provenance for allcases vectors")
        pools = cfg["poolings"]
        if "attention" in pools and (
            origin != "frozen" or source.get("attention_training") != "independent"
        ):
            raise ProbeError("Attention requires verified training independent of this cohort")
        attention = Path(source.get("attention_dir", folder)).expanduser()
        if "attention" in pools and (
            "_allcases" in str(attention.resolve()).lower()
            or not (attention / "slides.csv").is_file()
        ):
            raise ProbeError("Attention requires independent vectors with their own slides.csv")
        if "dir" in source and not (folder / "slides.csv").is_file():
            raise ProbeError("Separate exports require their own slides.csv")
        if source.get("lance"):
            from bp26.probing.patches import from_lance

            if origin != "frozen" or "attention" in pools:
                raise ProbeError("Only frozen mean/max Lance vectors are supported")
            pooled = from_lance(
                Path(cfg["lance_root"]),
                Path(cfg["feature_index"]),
                source.get("resolution", cfg["resolution"]),
                encoder,
                frame.slide_id,
            )
        for pool in pools:
            if pool not in ("mean", "max", "attention"):
                raise ProbeError("Unknown pooling")
            path = attention if pool == "attention" else folder
            x = pooled[pool] if source.get("lance") else read_vectors(path, pool, frame.slide_id)
            provenance = "independent" if pool == "attention" else origin
            vectors[encoder, pool, provenance] = x
            coverage[f"{encoder}/{pool}"] = int(np.isfinite(x).all(axis=1).sum())
    if not vectors:
        raise ProbeError("No representations selected")
    keep = frame.unique_slide & frame[["patient", "case_id"]].notna().all(axis=1)
    for x in vectors.values():
        keep &= np.isfinite(x).all(axis=1)
    if cfg.get("organ"):
        keep &= frame.organ.eq(cfg["organ"])
    if not keep.any():
        raise ProbeError("No common slides with patients. Check case mapping, organ and vectors")
    return frame.loc[keep].sort_values("slide_id"), vectors, coverage
