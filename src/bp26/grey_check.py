"""What the rule against ordinary fat tissue removes, and whether the hottest area needs it."""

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


def write(key: pd.DataFrame, out: Path, rng, workers: int) -> None:
    """Shuffled, numbered sheets of the areas, and the key."""

    def show(r):
        slide, level, side = open_slide(r["wsi"], r["size"])
        with slide:
            return quarters(read_tile(slide, level, side, r["x"], r["y"]))[r["quarter"]]

    with ThreadPoolExecutor(workers) as pool:
        small = list(pool.map(show, key.to_dict("records")))
    order = rng.permutation(len(key))
    out.mkdir(parents=True, exist_ok=True)
    key.iloc[order].assign(number=range(1, len(key) + 1)).to_csv(out / "key.csv", index=False)
    sheets([small[i] for i in order], out)
    print(len(key), "areas from", key.slide_id.nunique(), "slides")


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
    write(pd.DataFrame(rows), OUT, rng, workers)


def cut_with_and_without(workers: int) -> None:
    """Hottest area with and without the rule, on the slides of `fine_check` where they differ."""
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    proj, text = load_text_side()[0], load_model(EXTRA)[1].numpy()
    fat, normal = WORDS.index("fat"), WORDS.index("normal")
    rows = []
    for s in chosen_slides().itertuples():
        found, coords, size, spots = slide_signals(s, text, proj)
        heat = np.load(Path(FINE["out_dir"]) / "scores" / f"{s.slide_id}.npz")["heat"]
        value, allowed = heat[:, fat] - heat[:, normal], found["adipose_over_fat"] < 0
        with_rule = int(np.where(allowed, value, -np.inf).argmax())
        without = int(value.argmax())
        if with_rule != without:
            for arm, i in (("with_rule", with_rule), ("without_rule", without)):
                x, y = coords[spots[i, 0]]
                rows.append({"slide_id": s.slide_id, "arm": arm, "wsi": s.wsi, "size": size,
                             "x": int(x), "y": int(y), "quarter": int(spots[i, 1])})  # fmt: skip
    write(pd.DataFrame(rows), OUT / "rule_or_not", np.random.default_rng(CFG["seed"] + 1), workers)


if __name__ == "__main__":
    {"cut": cut, "compare": cut_with_and_without}[sys.argv[1]](int(sys.argv[2]))
