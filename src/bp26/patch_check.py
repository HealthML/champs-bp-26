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
from bp26.heatmap import tissue_share
from bp26.zeroshot import CFG as TEXT_CFG
from bp26.zeroshot import CLASSES, bag_paths, load_text_side

CFG = HEAT_CFG["patch_check"]
OUT = Path(CFG["out_dir"])
PATCH, QUARTER = CFG["patch"], CFG["patch"] // 2


def pick_slides(frame: pd.DataFrame, rng, plan: dict) -> pd.DataFrame:
    """Random slides with a documented yes or no, never two of one case."""
    frame = frame[frame.mask_steatosis.eq(1)].sample(frac=1, random_state=rng)
    frame = frame.drop_duplicates("case_id")
    return pd.concat([
        frame[frame.label_steatosis.eq(1)].iloc[slice(*plan["fatty"])],
        frame[frame.label_steatosis.eq(0)].iloc[slice(*plan["clear"])],
    ])  # fmt: skip


def ranked_patches(bag: str, proj, text, seed: int) -> dict[str, list[tuple[int, int, int]]]:
    """Level-0 corner and size of the stored patches: from hottest down, and in random order."""
    with h5py.File(bag) as handle:
        x = handle["features"][:].astype(np.float32) @ proj
        coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    fat, normal = (text[CLASSES.index(("liver", n))] for n in ("steatosis", "normal"))
    hot = np.argsort(-(x @ (fat - normal)), kind="stable")
    rng = np.random.default_rng(seed)
    first = rng.choice(np.sort(hot[1:]))
    orders = {"hottest": hot, "random": [first, *rng.permutation(np.sort(hot[1:]))]}
    return {
        arm: [(int(coords[i][0]), int(coords[i][1]), size) for i in order]
        for arm, order in orders.items()
    }


def first_with_tissue(job) -> tuple[tuple[int, int, int], np.ndarray] | None:
    """The first patch of the list that holds enough tissue, and its pixels; None if too rare."""
    import openslide

    path, spots, min_tissue = job
    with openslide.OpenSlide(path) as slide:
        for x, y, size in spots[: CFG["max_tries"]]:
            level = slide.get_best_level_for_downsample(size / PATCH + 0.01)
            side = round(size / slide.level_downsamples[level])
            tile = slide.read_region((x, y), level, (side, side)).convert("RGB")
            tile = np.asarray(tile.resize((PATCH, PATCH)))
            if tissue_share(tile[None])[0] >= min_tissue:
                return (x, y, size), tile
    return None


def quarters(tile: np.ndarray) -> np.ndarray:
    q = QUARTER
    return np.stack([tile[r : r + q, c : c + q] for r in (0, q) for c in (0, q)])


def cut(number: str, workers: int) -> None:
    from bp26.heatmap import load_model
    from bp26.heatmap_hepass import token_maps
    from bp26.specialize.probe import folds

    plan = CFG["rounds"][number]
    rng = np.random.default_rng(CFG["seed"])
    frame = folds("liver", "fivefold")[0]
    bags = bag_paths(frame.slide_id)
    slides = pick_slides(frame[frame.slide_id.isin(bags.index)], rng, plan)
    proj, text = load_text_side()
    rows, jobs = [], []
    for k, s in enumerate(slides.itertuples()):
        path = f"{TEXT_CFG['share']}/{s.wsi_path}"
        for arm, spots in ranked_patches(bags[s.slide_id], proj, text, CFG["seed"] + k).items():
            rows.append((s.slide_id, int(s.label_steatosis), arm, path))
            jobs.append((path, spots, plan["min_tissue"]))
    key = pd.DataFrame(rows, columns=["slide_id", "documented", "arm", "wsi"])
    with ProcessPoolExecutor(workers) as pool:
        found = pd.Series(list(pool.map(first_with_tissue, jobs)))
    whole = found.notna().groupby(key.slide_id).transform("all")  # both areas or none
    print("slides dropped, too little tissue:", key.slide_id[~whole].nunique())
    key = key[whole].reset_index(drop=True)
    spots, tiles = zip(*found[whole], strict=True)
    key[["x", "y", "size"]] = spots
    model, words = load_model()
    small = []
    for tile, arm in zip(tiles, key.arm, strict=True):
        four = quarters(tile)
        four = four[tissue_share(four) >= plan["min_tissue"]]
        if arm == "hottest":
            maps = token_maps(model, words, four)
            small.append(four[int((maps[:, 0] - maps[:, 1]).mean(1).argmax())])
        else:
            small.append(four[rng.integers(len(four))])
    order = rng.permutation(len(key))
    out = OUT / f"round_{number}"
    out.mkdir(parents=True, exist_ok=True)
    key.iloc[order].assign(number=range(1, len(key) + 1)).to_csv(out / "key.csv", index=False)
    sheets([small[i] for i in order], out)
    print(len(key), "patches from", key.slide_id.nunique(), "slides")


def sheets(patches: list[np.ndarray], out: Path, columns: int = 5, per_sheet: int = 20) -> None:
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
        sheet.save(out / f"sheet_{first // per_sheet + 1}.png")


def evaluate(number: str, fat_numbers: str) -> dict:
    from scipy.stats import binomtest

    out = OUT / f"round_{number}"
    key = pd.read_csv(out / "key.csv")
    said = {int(n) for n in fat_numbers.split(",")}
    key["fat"] = key.number.isin(said)
    table = key.pivot(index="slide_id", columns="arm", values="fat")
    label = key.drop_duplicates("slide_id").set_index("slide_id").documented.loc[table.index]
    report = {}
    for name, value in (("documented_fat", 1), ("documented_no_fat", 0)):
        t = table[label.eq(value)]
        if t.empty:
            continue
        only_hot, only_random = (t.hottest & ~t.random).sum(), (~t.hottest & t.random).sum()
        pairs = int(only_hot + only_random)
        report[name] = {
            "slides": len(t), "fat_in_hottest": int(t.hottest.sum()),
            "fat_in_random": int(t.random.sum()), "only_hottest": int(only_hot),
            "only_random": int(only_random),
            "p_sign_test": round(binomtest(int(only_hot), pairs).pvalue, 4) if pairs else None,
        }  # fmt: skip
    (out / "report.json").write_text(json.dumps(report | {"said_fat": sorted(said)}, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    cut(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "cut" else evaluate(*sys.argv[2:4])
