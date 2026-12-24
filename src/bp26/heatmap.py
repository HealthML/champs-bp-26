"""Does a CONCH-Z text heatmap land on the thing the text names? Tested on images with marked fat.

Two maps, both without training. `token`: send each image token alone through the pooling layer
and compare it with the text. `gradcam`: attention of the pooling layer times the gradient of the
image-text similarity, as "Align before Fuse" does with its fusion layers.
"""

import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from bp26.zeroshot import CFG as TEXT_CFG

CFG = tomllib.loads(Path("configs/heatmap.toml").read_text())
OUT = Path(CFG["out_dir"])
WORDS = ["fat", "normal", *CFG["control_words"]]


def load_model(extra: dict[str, list[str]] | None = None):
    """CONCH-Z with strict weights, and one text embedding per word: rows follow WORDS, or
    "fat", "normal" and the `extra` words when those are given."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        str(Path(TEXT_CFG["model"]).expanduser()), trust_remote_code=True
    ).eval()
    names = {w: TEXT_CFG["prompts"]["liver"][k] for w, k in CFG["words"].items()}
    names |= CFG["control_words"] if extra is None else extra
    templates = [t.replace("ORGAN", "liver") for t in TEXT_CFG["templates"]]
    with torch.inference_mode():
        text = model.zero_shot_classifier(list(names.values()), templates).T
    return model, text.clone()


def pool(visual, tokens):
    """The model's pooling layer, returning its attention too: (batch, 768), (batch, heads, n)."""
    p = visual.attn_pool_contrast
    batch = len(tokens)
    q = p.to_q(p.ln_q(p.query).unsqueeze(0).expand(batch, -1, -1))
    k, v = p.to_kv(p.ln_k(tokens)).chunk(2, dim=-1)
    q, k, v = (p._split_heads(t) for t in (q, k, v))
    attn = ((q * p.scale) @ k.transpose(-1, -2)).softmax(-1)
    out = (attn @ v).transpose(1, 2).reshape(batch, -1, p.heads * v.shape[-1])
    return visual.ln_contrast(p.to_out(out)[:, 0]), attn, v


def maps(visual, tokens, text):
    """Image similarity (batch, words) and both maps (batch, words, image tokens)."""
    import torch

    tokens = tokens.detach()
    prefix = visual.trunk.num_prefix_tokens
    with torch.enable_grad():
        feature, attn, v = pool(visual, tokens.requires_grad_())
        sims = visual.project(feature) @ text.T
        cams = []
        for w in range(len(text)):
            grad = torch.autograd.grad(sims[:, w].sum(), attn, retain_graph=True)[0]
            cams.append((attn * grad.clamp(min=0)).mean(1)[:, 0, prefix:])
    with torch.no_grad():
        alone = v.transpose(1, 2).flatten(2)  # each token as if it had all the attention
        alone = visual.project(visual.ln_contrast(visual.attn_pool_contrast.to_out(alone)))
        token = (alone[:, prefix:] @ text.T).transpose(1, 2)
    return sims.detach(), {"token": token, "gradcam": torch.stack(cams, 1).detach()}


def tissue_share(images: np.ndarray) -> np.ndarray:
    """Share of clearly coloured pixels per image; glass is close to grey."""
    x = images.astype(np.float32)
    spread = (x.max(-1) - x.min(-1)) / np.maximum(x.max(-1), 1)
    return (spread > 0.15).mean((1, 2))


def score(batch: int = 8) -> None:
    import torch
    from torch.nn.functional import interpolate
    from torchvision.transforms.functional import normalize

    data = np.load(Path(CFG["images"]).expanduser())
    keep = np.flatnonzero(tissue_share(data["x"]) >= CFG["min_tissue"])
    x = torch.from_numpy(data["x"][keep]).permute(0, 3, 1, 2).float() / 255
    model, text = load_model()
    result = {"keep": keep, "text": text.numpy()}
    for size in CFG["input_sizes"]:
        rows = []
        for start in range(0, len(x), batch):
            y = interpolate(x[start : start + batch], size=(size, size), mode="bilinear",
                            antialias=True)  # fmt: skip
            y = normalize(y, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            with torch.no_grad():
                tokens = model.visual.trunk.forward_features(y)
                expected = model.encode_image(y) @ text.T if start == 0 else None
            sims, found = maps(model.visual, tokens, text)
            if expected is not None:  # the rebuilt pooling must equal the model's own
                assert torch.allclose(sims, expected, atol=1e-4)
            rows.append((sims.numpy(), {k: v.numpy() for k, v in found.items()}))
        result[f"sims_{size}"] = np.concatenate([r[0] for r in rows])
        for method in CFG["methods"]:
            result[f"{method}_{size}"] = np.concatenate([r[1][method] for r in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "maps.npz", **result)
    print("images", len(keep), {k: v.shape for k, v in result.items()})


def to_pixels(flat: np.ndarray, side: int = 256) -> np.ndarray:
    """One map of n x n tokens, smoothly enlarged to the image size."""
    from PIL import Image

    n = round(len(flat) ** 0.5)
    grid = Image.fromarray(flat.reshape(n, n).astype(np.float32))
    return np.asarray(grid.resize((side, side), Image.Resampling.BILINEAR))


def pixel_auc(heat: np.ndarray, fat: np.ndarray, where: np.ndarray | None = None) -> float:
    """How often a fat pixel is hotter than another pixel (0.5: chance); nan if undefined."""
    from sklearn.metrics import roc_auc_score

    y, s = (fat.ravel(), heat.ravel()) if where is None else (fat[where], heat[where])
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def evaluate() -> dict:
    from sklearn.metrics import roc_auc_score

    data, found = np.load(Path(CFG["images"]).expanduser()), np.load(OUT / "maps.npz")
    images, fat = data["x"][found["keep"]], data["y"][found["keep"]]
    share, bright = fat.mean((1, 2)), images.astype(np.float32).min(-1)
    rng = np.random.default_rng(CFG["seed"])
    dev = rng.permutation(len(images)) < len(images) // 2
    fatty = np.flatnonzero(share >= CFG["min_fat"])
    white = bright > 200  # fat, but also vessels and gaps

    def heat(variant, i, word):
        m = found[variant][i]
        # tokens: contrast with the "normal" text; Grad-CAM is already specific to its text
        flat = m[WORDS.index(word)] - (m[1] if variant.startswith("token") else 0)
        return to_pixels(flat)

    def per_image(make, where=None):
        return np.array(
            [pixel_auc(make(i), fat[i], None if where is None else where[i]) for i in fatty]
        )

    def interval(values):
        values = values[np.isfinite(values)]
        draws = rng.choice(values, (CFG["n_boot"], len(values))).mean(1)
        return [round(float(v), 3) for v in (values.mean(), *np.percentile(draws, [2.5, 97.5]))]

    variants = [f"{m}_{s}" for m in CFG["methods"] for s in CFG["input_sizes"]]
    all_pixels = {v: per_image(lambda i, v=v: heat(v, i, "fat")) for v in variants}
    d, t = dev[fatty], ~dev[fatty]
    best = max(variants, key=lambda v: np.nanmean(all_pixels[v][d]))
    enough = np.array([(white[i] & ~fat[i]).mean() >= 0.01 for i in fatty])
    hard = t & enough  # test images that also hold white areas that are not fat
    in_white = per_image(lambda i: heat(best, i, "fat"), white)
    zero, some = share == 0, share >= CFG["min_fat"]
    use = zero | some
    size = best.split("_")[1]
    contrast = found[f"sims_{size}"][:, 0] - found[f"sims_{size}"][:, 1]
    report = {
        "images": {"tissue": len(images), "fatty": len(fatty), "fatty_test": int(t.sum())},
        "chosen_on_dev": best,
        "dev": {v: round(float(np.nanmean(a[d])), 3) for v, a in all_pixels.items()},
        "test_all_pixels": {
            "fat": interval(all_pixels[best][t]),
            "brightness_only": interval(per_image(lambda i: bright[i])[t]),
            **{w: interval(per_image(lambda i, w=w: heat(best, i, w))[t]) for w in WORDS[2:]},
        },
        "test_white_pixels_only": {"images": int(hard.sum()), "fat": interval(in_white[hard]),
            "brightness_only": interval(per_image(lambda i: bright[i], white)[hard])},
        "whole_image_fat_or_not": {
            "fatty": int(some.sum()), "no_fat": int(zero.sum()),
            "conch_z": round(roc_auc_score(some[use], contrast[use]), 3),
            "white_share": round(roc_auc_score(some[use], white.mean((1, 2))[use]), 3)},
    }  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    figure(images, fat, lambda i, w: heat(best, i, w), fatty[t], all_pixels[best][t])
    print(json.dumps(report, indent=1))
    return report


def figure(images, fat, heat, rows, values, name="examples.png") -> None:
    """Six test images, evenly spaced from the worst to the best map (not hand-picked)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(values)
    picks = [int(order[k]) for k in np.linspace(0, len(order) - 1, 6).round().astype(int)]
    titles = ["Image", "Marked fat", 'Heatmap "fat"', 'Heatmap "blood"', 'Heatmap "nuclei"']
    fig, axes = plt.subplots(6, 5, figsize=(12, 14.6), layout="constrained")
    for axs, p in zip(axes, picks, strict=True):
        i = rows[p]
        marked = images[i].copy()
        marked[fat[i]] = [0, 200, 0]
        for ax, img in zip(axs, [images[i], marked, *[images[i]] * 3], strict=True):
            ax.imshow(img)
            ax.set(xticks=[], yticks=[])
        for ax, word in zip(axs[2:], ["fat", "blood", "nuclei"], strict=True):
            ax.imshow(heat(i, word), cmap="inferno", alpha=0.6)
        axs[0].set_ylabel(f"fat hotter: {100 * values[p]:.0f} of 100")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title)
    fig.savefig(OUT / name, dpi=110)


if __name__ == "__main__":
    {"score": score, "evaluate": evaluate}[sys.argv[1]]()
