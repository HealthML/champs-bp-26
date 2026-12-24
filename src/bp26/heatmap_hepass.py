"""The heatmap chosen on mouse images, tested unchanged on human liver (HEPASS)."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from bp26.heatmap import CFG, OUT, WORDS, pixel_auc, to_pixels

HEPASS = CFG["hepass"]
CROP, SIZE = HEPASS["crop"], HEPASS["input_size"]


def token_maps(model, text, crops: np.ndarray) -> np.ndarray:
    """uint8 crops (n, side, side, 3) -> similarity of every image token with every word."""
    import torch
    from torch.nn.functional import interpolate
    from torchvision.transforms.functional import normalize

    from bp26.heatmap import pool

    visual, device = model.visual, text.device.type
    with torch.inference_mode(), torch.autocast(device, torch.float16, enabled=device == "cuda"):
        x = torch.from_numpy(crops.copy()).to(device).permute(0, 3, 1, 2).float() / 255
        x = interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True)
        x = normalize(x, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        _, _, v = pool(visual, visual.trunk.forward_features(x))
        alone = visual.attn_pool_contrast.to_out(v.transpose(1, 2).flatten(2))
        alone = visual.project(visual.ln_contrast(alone))
        alone = alone[:, visual.trunk.num_prefix_tokens :].float()
        return (alone @ text.T).transpose(1, 2).cpu().numpy()


def corners(side: int) -> list[tuple[int, int]]:
    ends = (0, side - CROP)
    return [(r, c) for r in ends for c in ends]


def stitch(parts: np.ndarray, side: int) -> np.ndarray:
    """Four crop maps -> one map of the whole image; overlaps are averaged."""
    total, count = np.zeros((side, side), np.float32), np.zeros((side, side), np.float32)
    for (r, c), flat in zip(corners(side), parts, strict=True):
        total[r : r + CROP, c : c + CROP] += to_pixels(flat, CROP)
        count[r : r + CROP, c : c + CROP] += 1
    return total / count


def score_part(rows: np.ndarray, threads: int) -> np.ndarray:
    import torch

    from bp26.heatmap import load_model

    torch.set_num_threads(threads)
    images = np.load(Path(HEPASS["images"]).expanduser())["x"][rows]
    model, text = load_model()
    found = []
    for image in images:
        crops = [image[r : r + CROP, c : c + CROP] for r, c in corners(len(image))]
        found.append(token_maps(model, text, np.stack(crops)))
    return np.stack(found).astype(np.float32)


def score(workers: int, threads: int) -> None:
    n = len(np.load(Path(HEPASS["images"]).expanduser())["id"])
    with ProcessPoolExecutor(workers) as pool_:
        parts = list(
            pool_.map(partial(score_part, threads=threads), np.array_split(range(n), workers))
        )
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "hepass_maps.npz", maps=np.concatenate(parts))
    print("images", n)


def evaluate() -> dict:
    from scipy.stats import spearmanr

    from bp26.heatmap import figure

    data = np.load(Path(HEPASS["images"]).expanduser())
    images, fat, tissue = data["x"], data["y"], data["tissue"]
    parts, side = np.load(OUT / "hepass_maps.npz")["maps"], images.shape[1]
    heats = {
        w: np.stack([stitch(p[:, WORDS.index(w)] - p[:, 1] * (w == "fat"), side) for p in parts])
        for w in ("fat", *CFG["control_words"])
    }
    share, bright = fat.mean((1, 2)), images.astype(np.float32).min(-1)
    fatty = np.flatnonzero(share >= CFG["min_fat"])
    white = bright > 200
    rng = np.random.default_rng(CFG["seed"])

    def interval(heat, where=None):
        rows = fatty
        if where is not None:  # only images that also hold other white areas
            rows = [i for i in fatty if (where[i] & ~fat[i]).mean() >= 0.01]
        auc = np.array(
            [pixel_auc(heat[i], fat[i], None if where is None else where[i]) for i in rows]
        )
        auc = auc[np.isfinite(auc)]
        draws = rng.choice(auc, (CFG["n_boot"], len(auc))).mean(1)
        low, high = np.percentile(draws, [2.5, 97.5])
        return {"mean": round(float(auc.mean()), 3), "ci": [round(low, 3), round(high, 3)],
                "images": len(auc)}  # fmt: skip

    inside = white & tissue
    amount = np.array([h[t].mean() if t.any() else np.nan for h, t in zip(heats["fat"], tissue,
                                                                        strict=True)])  # fmt: skip
    known = np.isfinite(amount)
    in_tissue = (fat & tissue).sum((1, 2)) / np.maximum(tissue.sum((1, 2)), 1)
    report = {
        "images": len(images),
        "all_pixels": {**{w: interval(h) for w, h in heats.items()}, "brightness": interval(bright)},
        "white_pixels": {"fat": interval(heats["fat"], white), "brightness": interval(bright, white)},
        "white_pixels_in_tissue": {
            "fat": interval(heats["fat"], inside), "brightness": interval(bright, inside)},
        "rank_correlation_of_mean_heat_with_fat_share": round(
            float(spearmanr(amount[known], in_tissue[known]).statistic), 3),
    }  # fmt: skip
    (OUT / "hepass_report.json").write_text(json.dumps(report, indent=1))
    values = np.array([pixel_auc(heats["fat"][i], fat[i]) for i in fatty])
    figure(images, fat, lambda i, w: heats[w][i], fatty, values, "hepass_examples.png")
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    score(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "score" else evaluate()
