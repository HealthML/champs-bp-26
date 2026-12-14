"""Scanner groups from OpenSlide format detection and recorded pixel spacing."""

from pathlib import Path

import openslide
import pandas as pd

from bp26.inference.meanpool import select_slides


def scanner_labels(cfg, slides) -> pd.Series:
    """Keep exact slide, case and WSI matches. Unknown groups remain missing."""
    inventory = Path(cfg["inventory"])
    keys = ["slide_id", "wsi_path"]
    info = pd.read_csv(
        inventory,
        dtype=str,
        keep_default_na=False,
        usecols=[*keys, "id_conflict", "probe_error", "mpp_x"],
    )
    info = info.loc[
        ~info.duplicated(keys, keep=False)
        & info.id_conflict.str.lower().isin(["", "false", "0"])
        & info.probe_error.eq("")
        & info.wsi_path.str.strip().ne("")
    ]
    features = select_slides(Path(cfg["feature_index"]), cfg["resolution"])
    cases = slides.loc[~slides.slide_id.duplicated(keep=False), ["slide_id", "case_id"]].dropna()
    cases = cases[cases.slide_id.str.strip().ne("") & cases.case_id.str.strip().ne("")]
    rows = cases.merge(
        features[[*keys, "champs_deid"]].rename(columns={"champs_deid": "case_id"}),
        on=["slide_id", "case_id"],
        validate="1:1",
    ).merge(info, on=keys, validate="1:1")
    rows["mpp_x"] = pd.to_numeric(rows.mpp_x, errors="coerce").round(2)
    labels = {}
    for row in rows.itertuples():
        try:
            vendor = openslide.OpenSlide.detect_format(str(inventory.parent.parent / row.wsi_path))
        except OSError, openslide.OpenSlideError:
            continue
        if vendor == "aperio":
            labels[row.slide_id] = "Aperio"
        elif vendor == "hamamatsu" and pd.notna(row.mpp_x) and row.mpp_x in cfg["hamamatsu_mpp"]:
            labels[row.slide_id] = f"Hamamatsu {row.mpp_x:.2f}"
    return slides.slide_id.map(labels).rename("scanner")
