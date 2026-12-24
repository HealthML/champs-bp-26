"""A better rule against ordinary fat tissue, chosen and tested on areas the old rule removed."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bp26.fine_check import CFG as FINE
from bp26.fine_check import EXTRA, WORDS, chosen_slides, open_slide, read_tile
from bp26.heatmap import CFG as HEAT_CFG
from bp26.patch_check import quarters, sheets

CFG = HEAT_CFG["grey_check"]
OUT = Path(CFG["out_dir"])


def signals(stored: np.ndarray, heat: np.ndarray, near: np.ndarray, patch: np.ndarray) -> dict:
    """How much each area looks like fat tissue rather than liver (higher: more). `stored` is
    (patches, words), `heat` (areas, words) at the fine zoom, `near` marks neighbouring patches."""
    f, n, a = (WORDS.index(w) for w in ("fat", "normal", "adipose"))
    around = near @ stored / near.sum(1, keepdims=True)
    return {
        "adipose_over_fat": (stored[:, a] - stored[:, f])[patch],  # the old rule: above 0
        "adipose_over_liver": (stored[:, a] - stored[:, [f, n]].max(1))[patch],
        "adipose_over_normal": (stored[:, a] - stored[:, n])[patch],
        "around_adipose_over_fat": (around[:, a] - around[:, f])[patch],
        "around_adipose_over_normal": (around[:, a] - around[:, n])[patch],
        "fine_adipose_over_fat": heat[:, a] - heat[:, f],
    }


def slide_signals(s, text, proj):
    saved = np.load(Path(FINE["out_dir"]) / "scores" / f"{s.slide_id}.npz")
    with h5py.File(s.bag) as handle:
        x = handle["features"][:].astype(np.float32) @ proj
        coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
    stored = x @ text.T / np.linalg.norm(x, axis=1, keepdims=True)
    near = (np.abs(coords[:, None] - coords[None]).max(2) <= 1.5 * size).astype(np.float32)
    spots = saved["spots"]
    return signals(stored, saved["heat"], near, spots[:, 0]), coords, size, spots


def cut(workers: int) -> None:
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    rng = np.random.default_rng(CFG["seed"])
    maps = pd.read_csv(Path(HEAT_CFG["slide_maps"]["out_dir"]) / "key.csv").set_index("number")
    slides = chosen_slides()
    slides = slides[slides.slide_id.ne(maps.slide_id[CFG["flawed_slide"]])]
    proj, text = load_text_side()[0], load_model(EXTRA)[1].numpy()
    rows = []
    for s in slides.sample(frac=1, random_state=rng).itertuples():
        found, coords, size, spots = slide_signals(s, text, proj)
        removed = np.flatnonzero(found["adipose_over_fat"] >= 0)
        if len(removed) < CFG["per_slide"]:
            continue
        for i in rng.choice(removed, CFG["per_slide"], replace=False):
            x, y = coords[spots[i, 0]]
            rows.append({"slide_id": s.slide_id, "wsi": s.wsi, "x": int(x), "y": int(y),
                         "quarter": int(spots[i, 1]), "size": size,
                         **{k: float(v[i]) for k, v in found.items()}})  # fmt: skip
        if len(rows) == CFG["slides"] * CFG["per_slide"]:
            break
    key = pd.DataFrame(rows)
    ids = key.slide_id.unique()
    key["half"] = np.where(key.slide_id.isin(ids[: len(ids) // 2]), "choose", "test")

    def show(r):
        slide, level, side = open_slide(r["wsi"], r["size"])
        with slide:
            return quarters(read_tile(slide, level, side, r["x"], r["y"]))[r["quarter"]]

    with ThreadPoolExecutor(workers) as pool:
        small = list(pool.map(show, key.to_dict("records")))
    order = rng.permutation(len(key))
    OUT.mkdir(parents=True, exist_ok=True)
    key.iloc[order].assign(number=range(1, len(key) + 1)).to_csv(OUT / "key.csv", index=False)
    sheets([small[i] for i in order], OUT)
    print(len(key), "areas from", len(ids), "slides")


def choose(value: np.ndarray, tissue: np.ndarray, liver: np.ndarray) -> tuple[float, float]:
    """Highest limit that still removes `min_removed` of the fat tissue, and the share of liver
    fat it keeps. An area is removed when its value reaches the limit."""
    ranked = np.sort(value[tissue])[::-1]
    limit = float(ranked[int(np.ceil(CFG["min_removed"] * len(ranked))) - 1])
    return limit, float((value[liver] < limit).mean())


def evaluate(liver_fat: str, fat_tissue: str) -> dict:
    key = pd.read_csv(OUT / "key.csv")
    liver, tissue = ({int(n) for n in s.split(",") if n} for s in (liver_fat, fat_tissue))
    key["read"] = np.select([key.number.isin(liver), key.number.isin(tissue)],
                            ["liver", "tissue"], "neither")  # fmt: skip
    report = {"read": key.groupby(["half", "read"]).size().unstack(fill_value=0).to_dict("index")}
    a, b = key[key.half.eq("choose")], key[key.half.eq("test")]
    rules = {}
    for name in [c for c in key.columns if "_over_" in c]:
        limit, kept = choose(a[name].to_numpy(), a["read"].eq("tissue").to_numpy(),
                             a["read"].eq("liver").to_numpy())  # fmt: skip
        rules[name] = {
            "limit": round(limit, 4), "choose_liver_fat_kept": round(kept, 2),
            "test_liver_fat_kept": f"{(b[name][b['read'].eq('liver')] < limit).sum()} of "
                                   f"{b['read'].eq('liver').sum()}",
            "test_fat_tissue_removed": f"{(b[name][b['read'].eq('tissue')] >= limit).sum()} of "
                                       f"{b['read'].eq('tissue').sum()}",
        }  # fmt: skip
    best = max(rules, key=lambda k: rules[k]["choose_liver_fat_kept"])
    report |= {"chosen": best, "rules": rules,
               "answers": {"liver_fat": sorted(liver), "fat_tissue": sorted(tissue)}}  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "answers"}, indent=1))
    return report


if __name__ == "__main__":
    cut(int(sys.argv[2])) if sys.argv[1] == "cut" else evaluate(sys.argv[2], sys.argv[3])
