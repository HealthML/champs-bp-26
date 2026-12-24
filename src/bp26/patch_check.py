"""Blind check on our own slides: does the hottest area show fat more often than a random one?

`cut` picks the areas and writes numbered sheets of small patches without any identifier; the key
stays on the cluster. A reader answers fat / no fat per number; `evaluate` opens the key.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from bp26.heatmap import CFG as HEAT_CFG
from bp26.zeroshot import CFG as TEXT_CFG
from bp26.zeroshot import CLASSES, bag_paths, load_text_side

CFG = HEAT_CFG["patch_check"]
OUT = Path(CFG["out_dir"])
PATCH, QUARTER = CFG["patch"], CFG["patch"] // 2


def pick_slides(frame: pd.DataFrame, rng) -> pd.DataFrame:
    """Random slides with a documented yes or no, never two of one case."""
    frame = frame[frame.mask_steatosis.eq(1)].sample(frac=1, random_state=rng)
    frame = frame.drop_duplicates("case_id")
    return pd.concat([
        frame[frame.label_steatosis.eq(1)].head(CFG["fatty_slides"]),
        frame[frame.label_steatosis.eq(0)].head(CFG["clear_slides"]),
    ])  # fmt: skip


def pick_patches(bag: str, proj, text, seed: int) -> list[tuple[int, int, int]]:
    """Level-0 corner and size of the hottest stored patch and of a random other one."""
    with h5py.File(bag) as handle:
        x = handle["features"][:].astype(np.float32) @ proj
        coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    fat, normal = (text[CLASSES.index(("liver", n))] for n in ("steatosis", "normal"))
    hottest = int((x @ (fat - normal)).argmax())
    others = np.delete(np.arange(len(x)), hottest)
    chosen = (hottest, int(np.random.default_rng(seed).choice(others)))
    return [(int(coords[i][0]), int(coords[i][1]), size) for i in chosen]


def read_patch(job) -> np.ndarray:
    import openslide

    path, x, y, size = job
    with openslide.OpenSlide(path) as slide:
        level = slide.get_best_level_for_downsample(size / PATCH + 0.01)
        side = round(size / slide.level_downsamples[level])
        tile = slide.read_region((x, y), level, (side, side)).convert("RGB")
    return np.asarray(tile.resize((PATCH, PATCH)))


def quarters(tile: np.ndarray) -> np.ndarray:
    q = QUARTER
    return np.stack([tile[r : r + q, c : c + q] for r in (0, q) for c in (0, q)])


def cut(workers: int) -> None:
    from bp26.heatmap import load_model
    from bp26.heatmap_hepass import token_maps
    from bp26.specialize.probe import folds

    rng = np.random.default_rng(CFG["seed"])
    frame = folds("liver", "fivefold")[0]
    bags = bag_paths(frame.slide_id)
    slides = pick_slides(frame[frame.slide_id.isin(bags.index)], rng)
    proj, text = load_text_side()
    rows = []
    for k, s in enumerate(slides.itertuples()):
        spots = pick_patches(bags[s.slide_id], proj, text, CFG["seed"] + k)
        for arm, (x, y, size) in zip(("hottest", "random"), spots, strict=True):
            rows.append((s.slide_id, int(s.label_steatosis), arm, x, y, size,
                         f"{TEXT_CFG['share']}/{s.wsi_path}"))  # fmt: skip
    key = pd.DataFrame(rows, columns=["slide_id", "documented", "arm", "x", "y", "size", "wsi"])
    with ProcessPoolExecutor(workers) as pool:
        jobs = key[["wsi", "x", "y", "size"]].itertuples(index=False, name=None)
        tiles = list(pool.map(read_patch, jobs))
    model, words = load_model()
    small = []
    for tile, arm in zip(tiles, key.arm, strict=True):
        four = quarters(tile)
        if arm == "hottest":
            maps = token_maps(model, words, four)
            small.append(four[int((maps[:, 0] - maps[:, 1]).mean(1).argmax())])
        else:
            small.append(four[rng.integers(4)])
    order = rng.permutation(len(key))
    OUT.mkdir(parents=True, exist_ok=True)
    key.iloc[order].assign(number=range(1, len(key) + 1)).to_csv(OUT / "key.csv", index=False)
    sheets([small[i] for i in order])
    print(len(key), "patches from", len(slides), "slides")


def sheets(patches: list[np.ndarray], columns: int = 5, per_sheet: int = 20) -> None:
    step = QUARTER + 8
    for first in range(0, len(patches), per_sheet):
        part = patches[first : first + per_sheet]
        sheet = Image.new("RGB", (columns * step, -(-len(part) // columns) * step), "white")
        draw = ImageDraw.Draw(sheet)
        for k, patch in enumerate(part):
            left, top = k % columns * step, k // columns * step
            sheet.paste(Image.fromarray(patch), (left, top))
            draw.rectangle([left, top, left + 26, top + 14], fill="black")
            draw.text((left + 4, top + 1), str(first + k + 1), fill="white")
        sheet.save(OUT / f"sheet_{first // per_sheet + 1}.png")


def evaluate(fat_numbers: str) -> dict:
    from scipy.stats import binomtest

    key = pd.read_csv(OUT / "key.csv")
    said = {int(n) for n in fat_numbers.split(",")}
    key["fat"] = key.number.isin(said)
    table = key.pivot(index="slide_id", columns="arm", values="fat")
    label = key.drop_duplicates("slide_id").set_index("slide_id").documented.loc[table.index]
    report = {}
    for name, value in (("documented_fat", 1), ("documented_no_fat", 0)):
        t = table[label.eq(value)]
        only_hot, only_random = (t.hottest & ~t.random).sum(), (~t.hottest & t.random).sum()
        pairs = int(only_hot + only_random)
        report[name] = {
            "slides": len(t), "fat_in_hottest": int(t.hottest.sum()),
            "fat_in_random": int(t.random.sum()), "only_hottest": int(only_hot),
            "only_random": int(only_random),
            "p_sign_test": round(binomtest(int(only_hot), pairs).pvalue, 4) if pairs else None,
        }  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(report | {"said_fat": sorted(said)}, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    cut(int(sys.argv[2])) if sys.argv[1] == "cut" else evaluate(sys.argv[2])
