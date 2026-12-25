"""Blind check at the zoom of the public images: is the hottest "fatty liver" area really fat?

`score` reads every tissue quarter of the chosen slides and keeps its mean heat per word (GPU,
resumable). `cut` takes three areas per slide: hottest for "fatty liver", hottest for "blood
vessel", random. `evaluate` opens the key after a reader has answered.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import h5py
import numpy as np
import pandas as pd

from bp26.heatmap import CFG as HEAT_CFG
from bp26.heatmap import tissue_share
from bp26.heatmap_hepass import token_maps
from bp26.patch_check import PATCH, QUARTER, pick_slides, quarters, sheets
from bp26.zeroshot import CFG as TEXT_CFG
from bp26.zeroshot import bag_paths

CFG = HEAT_CFG["fine_check"]
OUT = Path(CFG["out_dir"])
EXTRA = {w: HEAT_CFG["word_panel"]["words"][w] for w in ("adipose", "vessel")}
WORDS = ["fat", "normal", *EXTRA]
READ = 16  # stored patches per read
SMOKE = None  # a number reads only that many patches per slide (set by tests)


def chosen_slides(group: str = "fatty") -> pd.DataFrame:
    """Slides with ("fatty") or without ("clear") documented steatosis; "new": see `fuse_check`."""
    from bp26.specialize.probe import folds

    if group == "new":
        from bp26.fuse_check import new_slides

        return new_slides()

    frame = folds("liver", "fivefold")[0]
    bags = bag_paths(frame.slide_id)
    rng = np.random.default_rng(HEAT_CFG["patch_check"]["seed"])  # the same order as before
    plan = {"fatty": [0, 0], "clear": [0, 0]} | {group: CFG[group]}
    slides = pick_slides(frame[frame.slide_id.isin(bags.index)], rng, plan)
    return slides.assign(
        bag=slides.slide_id.map(bags), wsi=TEXT_CFG["share"] + "/" + slides.wsi_path
    )


def open_slide(path: str, size: int):
    """The slide, and the level and side length that hold one stored patch at 20x or finer."""
    import openslide

    slide = openslide.OpenSlide(path)
    slide.set_cache(openslide.OpenSlideCache(1 << 28))
    level = slide.get_best_level_for_downsample(size / PATCH + 0.01)
    return slide, level, round(size / slide.level_downsamples[level])


def read_tile(slide, level: int, side: int, x: int, y: int) -> np.ndarray:
    tile = slide.read_region((int(x), int(y)), level, (side, side)).convert("RGB")
    return np.asarray(tile.resize((PATCH, PATCH)))


def read_slide(row, queue: Queue) -> None:
    """Tissue quarters of one slide in grid-row order (shares decoded strips); ends with None."""
    try:
        with h5py.File(row.bag) as handle:
            coords = handle["coords"][:]
            size = int(handle["coords"].attrs["patch_size_level0"])
        order = np.lexsort((coords[:, 0], coords[:, 1]))[:SMOKE]
        slide, level, side = open_slide(row.wsi, size)
        for start in range(0, len(order), READ):
            part = order[start : start + READ]
            crops = np.concatenate(
                [quarters(read_tile(slide, level, side, *coords[i])) for i in part]
            )
            where = np.stack([np.repeat(part, 4), np.tile(np.arange(4), len(part))], 1)
            keep = tissue_share(crops) >= CFG["min_tissue"]
            queue.put((row.slide_id, len(part), where[keep], crops[keep]))
        slide.close()
        queue.put((row.slide_id, 0, None, None))
    except Exception as error:  # noqa: BLE001  one unreadable slide is reported, not fatal
        queue.put((row.slide_id, 0, None, f"{type(error).__name__}: {error}"))


def score(workers: int, group: str = "fatty") -> None:
    import torch

    from bp26.heatmap import load_model

    folder = OUT / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    slides = chosen_slides(group)
    counts = {}
    for s in slides.itertuples():
        with h5py.File(s.bag) as handle:
            counts[s.slide_id] = len(handle["coords"])
    todo = slides[[not (folder / f"{s}.npz").exists() for s in slides.slide_id]]
    todo = todo.assign(n=todo.slide_id.map(counts)).sort_values("n", ascending=False)
    total, done, crops_done = int(todo.n.sum()), 0, 0
    print(len(todo), "slides,", total, "stored patches", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, text = load_model(EXTRA)
    model, text = model.to(device), text.to(device)
    queue, parts, left, told = Queue(maxsize=2 * workers), {}, len(todo), 0
    start = time.time()
    pool = ThreadPoolExecutor(workers)
    for row in todo.itertuples():
        pool.submit(read_slide, row, queue)
    while left:
        slide_id, read, where, crops = queue.get()
        if where is None:
            left -= 1
            if crops:
                print("failed:", crops[:160], flush=True)
                continue
            found = parts.pop(slide_id, [])
            spots = np.concatenate([w for w, _ in found]) if found else np.zeros((0, 2), int)
            heat = np.concatenate([h for _, h in found]) if found else np.zeros((0, len(WORDS)))
            np.savez(folder / f"{slide_id}.npz", spots=spots, heat=heat)
            continue
        done += read
        if len(where):
            heat = token_maps(model, text, crops).mean(2)  # (quarters, words)
            parts.setdefault(slide_id, []).append((where, heat))
            crops_done += len(where)
        minutes = (time.time() - start) / 60
        if minutes > told + 1:
            told, expected = minutes, minutes * total / done
            print(f"{minutes:.1f} min: {done}/{total} patches, {crops_done} quarters, "
                  f"expected total {expected:.0f} min", flush=True)  # fmt: skip
            if minutes > 4 and expected > CFG["max_minutes"]:
                pool.shutdown(wait=False, cancel_futures=True)
                raise SystemExit("too slow: stopped; finished slides are kept")
    minutes = (time.time() - start) / 60
    print(f"done in {minutes:.1f} min, {crops_done} quarters, "
          f"{len(list(folder.glob('*.npz')))} slides scored", flush=True)  # fmt: skip


def pick_areas(heat, gate, words, rng) -> tuple[dict[str, int], list[str]]:
    """Quarter per arm. `heat` is (quarters, words) at the fine zoom, `gate` the similarity of the
    stored patch around each quarter. Also returns the words for which no quarter passed."""
    column = {w: i for i, w in enumerate(words)}
    chosen, open_gate = {}, []
    for w in CFG["words"]:
        value = heat[:, column[w]] - heat[:, column["normal"]]
        allowed = gate[:, column[w]] > gate[:, column["adipose"]]
        if not allowed.any():
            open_gate.append(w)
            allowed[:] = True
        chosen[w] = int(np.where(allowed, value, -np.inf).argmax())
    rest = np.setdiff1d(np.arange(len(heat)), list(chosen.values()))
    chosen["random"] = int(rng.choice(rest))
    return chosen, open_gate


def cut(workers: int) -> None:
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    proj, _ = load_text_side()
    _, text = load_model(EXTRA)
    rng = np.random.default_rng(CFG["seed"])
    rows, dropped, opened, same = [], 0, [], 0
    for s in chosen_slides().itertuples():
        path = OUT / "scores" / f"{s.slide_id}.npz"
        if not path.exists() or len(spots := np.load(path)["spots"]) < 3:
            dropped += 1
            continue
        with h5py.File(s.bag) as handle:
            stored = handle["features"][:].astype(np.float32) @ proj
            coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
        stored /= np.linalg.norm(stored, axis=1, keepdims=True)
        gate = (stored @ text.numpy().T)[spots[:, 0]]
        areas, no_gate = pick_areas(np.load(path)["heat"], gate, WORDS, rng)
        opened += no_gate
        same += areas["fat"] == areas["vessel"]
        for arm, q in areas.items():
            x, y = coords[spots[q, 0]]
            rows.append((s.slide_id, arm, int(x), int(y), int(spots[q, 1]), size, s.wsi))
    key = pd.DataFrame(rows, columns=["slide_id", "arm", "x", "y", "quarter", "size", "wsi"])

    def show(r):
        slide, level, side = open_slide(r.wsi, r.size_)
        with slide:
            return quarters(read_tile(slide, level, side, r.x, r.y))[r.quarter]

    with ThreadPoolExecutor(workers) as pool:
        small = list(pool.map(show, key.rename(columns={"size": "size_"}).itertuples()))
    order = rng.permutation(len(key))
    key.iloc[order].assign(number=range(1, len(key) + 1)).to_csv(OUT / "key.csv", index=False)
    sheets([small[i] for i in order], OUT)
    print(f"{len(key)} areas of {QUARTER} px from {key.slide_id.nunique()} slides; dropped "
          f"{dropped}; no area passed the fat-tissue rule: {opened}; same area for both words: "
          f"{same}")  # fmt: skip


def compare(table: pd.DataFrame, a: str, b: str) -> dict:
    from scipy.stats import binomtest

    only_a, only_b = int((table[a] & ~table[b]).sum()), int((~table[a] & table[b]).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else None
    return {f"only_{a}": only_a, f"only_{b}": only_b, "p_sign_test": p and float(f"{p:.2g}")}


def evaluate(liver_fat: str, fat_tissue: str) -> dict:
    """Main question: `fat` against `random`; second: `fat` against `vessel`."""
    key = pd.read_csv(OUT / "key.csv")
    said, tissue = ({int(n) for n in s.split(",") if n} for s in (liver_fat, fat_tissue))
    key["liver_fat"], key["fat_tissue"] = key.number.isin(said), key.number.isin(tissue)
    table = key.pivot(index="slide_id", columns="arm", values="liver_fat")
    report = {
        "slides": len(table),
        "liver_fat": {k: int(v) for k, v in table.sum().items()},
        "fat_tissue": {k: int(v) for k, v in key.groupby("arm").fat_tissue.sum().items()},
        "fat_vs_random": compare(table, "fat", "random"),
        "fat_vs_vessel": compare(table, "fat", "vessel"),
        "answers": {"liver_fat": sorted(said), "fat_tissue": sorted(tissue)},
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "answers"}, indent=1))
    return report


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(int(sys.argv[2]), *sys.argv[3:4])
    elif sys.argv[1] == "cut":
        cut(int(sys.argv[2]))
    else:
        evaluate(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
