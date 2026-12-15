"""Probes for the attributes, with organ / scanner / data-size controls."""

import numpy as np

from bp26.attribute_detection.data import LUNGS
from bp26.attribute_detection.probe import probe

TARGETS = [
    ("site", "Country"),
    ("scanner_known", "Scanner"),
    ("organ", "Organ"),
    ("stain_known", "Stain (filename tag; Aperio only)"),
    ("age_group", "Age group"),
    ("sex", "Sex"),
    ("cause", "Underlying cause (top groups)"),
]
CONTROLLED = [("age_group", "Age group"), ("sex", "Sex"), ("cause", "Underlying cause")]
CONTROL_SCANNER = "Hamamatsu ndpi 0.44"


def _masks(meta):
    lung = meta.organ.isin(LUNGS).to_numpy()
    return lung, lung & (meta.scanner == CONTROL_SCANNER).to_numpy()


def run(x, meta, cfg):
    """Every attribute on all slides, then the case-level ones on lungs and one scanner."""
    case = meta.case_id.to_numpy(dtype=object)
    runs = []
    for col, name in TARGETS:
        m = meta[col].notna().to_numpy()
        runs.append(probe(x[m], meta[col][m], case[m], name, cfg, cfg["min_class"]))
    lung, lung_one_scanner = _masks(meta)
    for col, name in CONTROLLED:
        for mask, tag in [(lung, "lungs only"), (lung_one_scanner, "lungs, Hamamatsu 0.44 only")]:
            m = mask & meta[col].notna().to_numpy()
            runs.append(
                probe(x[m], meta[col][m], case[m], f"{name} ({tag})", cfg, cfg["min_class"])
            )
    return runs


def size_control(x, meta, cfg):
    """Lungs, all scanners, random subsets the size of the single-scanner set.

    Scores like the single-scanner set mean the drop there came from less data;
    scores like the full lung set mean it came from removing the scanner.
    """
    case = meta.case_id.to_numpy(dtype=object)
    lung, lung_one_scanner = _masks(meta)
    runs = []
    for col, name in CONTROLLED:
        labelled = meta[col].notna().to_numpy()
        pool = np.flatnonzero(lung & labelled)
        size = int((lung_one_scanner & labelled).sum())
        for draw in range(cfg["size_control_draws"]):
            rng = np.random.default_rng(draw)
            idx = np.sort(rng.choice(pool, size, replace=False))
            label = f"{name} (lungs, random {size}, draw {draw})"
            runs.append(probe(x[idx], meta[col].iloc[idx], case[idx], label, cfg, cfg["min_class"]))
    return runs
