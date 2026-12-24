"""Does the heatmap follow the word? Maps of many words on the same images with marked fat."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from bp26.heatmap import CFG, OUT, pixel_auc
from bp26.heatmap_hepass import CROP, HEPASS, corners, stitch, token_maps

PANEL = CFG["word_panel"]
WORDS = ["fat", "normal", *PANEL["words"]]


def pick_images(share: np.ndarray) -> np.ndarray:
    fatty = np.flatnonzero(share >= CFG["min_fat"])
    rng = np.random.default_rng(PANEL["seed"])
    return np.sort(rng.choice(fatty, PANEL["images"], replace=False))


def score_image(image, fat, model, text) -> np.ndarray:
    """(treatments, words): pixel AUROC of each word's map, as it is and minus "normal"."""
    crops = np.stack([image[r : r + CROP, c : c + CROP] for r, c in corners(len(image))])
    maps = token_maps(model, text, crops)
    raw = np.stack([stitch(maps[:, w], len(image)) for w in range(len(text))])
    return np.array([[pixel_auc(m - base, fat) for m in raw] for base in (0, raw[1])])


def score_part(rows: np.ndarray, threads: int) -> np.ndarray:
    import torch

    from bp26.heatmap import load_model

    torch.set_num_threads(threads)
    data = np.load(Path(HEPASS["images"]).expanduser())
    images, fat = data["x"][rows], data["y"][rows]
    model, text = load_model(PANEL["words"])
    return np.stack([score_image(i, f, model, text) for i, f in zip(images, fat, strict=True)])


def main(workers: int, threads: int) -> None:
    share = np.load(Path(HEPASS["images"]).expanduser())["y"].mean((1, 2))
    parts = np.array_split(pick_images(share), workers)
    with ProcessPoolExecutor(workers) as pool:
        auc = np.concatenate(list(pool.map(partial(score_part, threads=threads), parts)))
    rng = np.random.default_rng(PANEL["seed"])
    draws = rng.integers(len(auc), size=(CFG["n_boot"], len(auc)))
    report = {"images": len(auc)}
    for k, name in enumerate(("as_it_is", "minus_normal")):
        a = auc[:, k]
        low, high = np.percentile(a[draws].mean(1), [2.5, 97.5], axis=0)
        order = np.argsort(-a.mean(0))
        report[name] = {
            "auc": {WORDS[w]: [round(float(v), 3) for v in (a[:, w].mean(), low[w], high[w])]
                    for w in order},
            "images_where_fat_is_the_best_word": int((a.argmax(1) == 0).sum()),
        }  # fmt: skip
    # "normal" turned upside down: what the subtraction achieves without any word for fat
    report["only_minus_normal"] = round(float(1 - auc[:, 0, 1].mean()), 3)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "word_panel.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
