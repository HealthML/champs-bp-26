"""Fine-tune a pathology encoder on CHAMPS tiles with LoRA, re-embed the cohort, score it (GPU job).

Supervised: tiles -> encoder (LoRA) -> attention pooling -> findings of the slide. The encoder is
tuned on one fold's training split and compared with its frozen self on that fold's test split.
"""

import argparse
import time
import tomllib
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel

from bp26.specialize.cache_tiles import newest_paths, open_cache
from bp26.specialize.probe import CFG, OUT, evaluate, folds, macro_auc
from bp26.specialize.tile_level import Attention, masked_bce

FT = tomllib.loads(Path("configs/specialize/finetune.toml").read_text())
K = CFG["tiles_per_slide"]
IMAGENET = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
# Per model: pixel normalisation, register tokens to skip, embedding rule; for timm models the
# architecture and arguments of the model card. Hugging Face names without "timm" load with
# transformers. The gated models need a token whose account accepted their terms.
PRESETS = {
    "kaiko-ai/midnight": {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "skip": 0,
        "embed": "cls+mean",
    },
    "hf-hub:bioptimus/H-optimus-0": {
        "mean": (0.707223, 0.578729, 0.703617),
        "std": (0.211883, 0.230117, 0.177517),
        "skip": 4,
        "embed": "cls",
        "timm": {"init_values": 1e-5, "dynamic_img_size": False},
        "arch": ("vit_giant_patch14_reg4_dinov2", {"img_size": 224, "init_values": 1e-5}),
    },
    "hf-hub:paige-ai/Virchow2": {
        **IMAGENET,
        "skip": 4,
        "embed": "cls+mean",
        "timm": {"mlp_layer": "SwiGLUPacked", "act_layer": "SiLU"},
    },
}


class LoRA(nn.Module):
    """A frozen linear layer plus a trainable low-rank update that can be switched off."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base, self.enabled = base, True
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        out = self.base(x)
        return out + self.up(self.down(x)) if self.enabled else out


class Encoder(nn.Module):
    """ViT with LoRA on the attention projections of its last blocks. Earlier blocks stay frozen,
    so the backward pass stops at the first tuned block."""

    def __init__(self, name: str, rank: int, blocks: int, pretrained: bool = True):
        super().__init__()
        self.preset = PRESETS[name]
        self.timm = "timm" in self.preset
        if self.timm:
            import timm

            kwargs = dict(self.preset["timm"])
            if "mlp_layer" in kwargs:
                kwargs |= {"mlp_layer": timm.layers.SwiGLUPacked, "act_layer": nn.SiLU}
            if pretrained:
                self.vit = timm.create_model(name, pretrained=True, **kwargs)
            else:  # same architecture with random weights, for smoke tests without a token
                self.vit = timm.create_model(self.preset["arch"][0], **self.preset["arch"][1])
            layers, width = self.vit.blocks, self.vit.embed_dim
        else:
            self.vit = AutoModel.from_pretrained(name)
            layers, width = self.vit.encoder.layer, self.vit.config.hidden_size
        self.vit.requires_grad_(False)
        targets = [
            (parent, child)
            for block in layers[-blocks:]
            for parent in block.modules()
            for child, module in parent.named_children()
            if child in ("query", "value", "q_proj", "v_proj", "qkv")
            and isinstance(module, nn.Linear)
        ]
        assert targets, "no attention projection layers found"
        for parent, child in targets:
            setattr(parent, child, LoRA(getattr(parent, child), rank))
        self.dim = width * (2 if self.preset["embed"] == "cls+mean" else 1)

    def use_lora(self, enabled: bool):
        for module in self.modules():
            if isinstance(module, LoRA):
                module.enabled = enabled

    def checkpoint_activations(self):
        """Trade a second forward pass for memory during training."""
        if self.timm:
            self.vit.set_grad_checkpointing(True)
        else:
            self.vit.gradient_checkpointing_enable()

    def forward(self, pixels):
        if self.timm:
            tokens = self.vit.forward_features(pixels)
        else:
            tokens = self.vit(pixel_values=pixels).last_hidden_state
        patches = tokens[:, 1 + self.preset["skip"] :]
        if self.preset["embed"] == "cls":
            return tokens[:, 0]
        return torch.cat([tokens[:, 0], patches.mean(1)], dim=-1)


class SlideTiles(torch.utils.data.Dataset):
    """Tiles of a slide at the coordinates of the cached sample (same tiles as the CPU cache)."""

    def __init__(self, slides: pd.DataFrame, n_tiles: int, train: bool, targets=None):
        self.slides, self.n_tiles, self.train, self.targets = slides, n_tiles, train, targets

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, i):
        row = self.slides.iloc[i]
        with h5py.File(row.coords_path) as handle:
            coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
        rng = np.random.default_rng(zlib.crc32(row.slide_id.encode()))
        pick = rng.choice(len(coords), K, replace=len(coords) < K)
        pick = np.random.permutation(pick)[: self.n_tiles] if self.train else pick[: self.n_tiles]
        slide = openslide.OpenSlide(row.wsi)
        level = slide.get_best_level_for_downsample(size / 224 + 0.01)  # fewer pixels to decode
        side = round(size / slide.level_downsamples[level])
        tiles = [
            slide.read_region((int(x), int(y)), level, (side, side))
            .convert("RGB")
            .resize((224, 224))
            for x, y in coords[pick]
        ]
        slide.close()
        x = torch.from_numpy(np.stack([np.asarray(t) for t in tiles])).permute(0, 3, 1, 2).float()
        preset = PRESETS[FT["model"]]
        x = (x / 255 - torch.tensor(preset["mean"]).view(3, 1, 1)) / torch.tensor(
            preset["std"]
        ).view(3, 1, 1)
        if self.train:  # flips, quarter turns, mild brightness and contrast jitter
            x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))
            x = x.flip(3) if torch.rand(()) < 0.5 else x
            x = x * (1 + 0.1 * torch.randn(())) + 0.1 * torch.randn(())
        if self.targets is None:
            return i, x
        return i, x, self.targets[0][i], self.targets[1][i]


def cohort(limit=None):
    """Cohort slides of the cache with paths, the fold's split and the label matrix of both organs."""
    slides, *_ = open_cache(FT["coords_encoder"])
    coords = newest_paths(FT["coords_encoder"])
    slides["coords_path"] = slides.slide_id.map(coords)
    slides["row"] = np.arange(len(slides))
    labels = [(o, f) for o, fs in CFG["findings"].items() for f in fs]
    y, mask = (
        np.zeros((len(slides), len(labels)), np.float32),
        np.zeros((len(slides), len(labels)), np.float32),
    )
    slides["split"], slides["wsi"] = "", ""
    for organ in CFG["findings"]:
        frame = folds(organ, "fivefold")[FT["fold"]].set_index("slide_id")
        rows = slides.index[slides.slide_id.isin(frame.index) & (slides.organ == organ)]
        ids = slides.slide_id[rows]
        slides.loc[rows, "split"] = frame.split[ids].to_numpy()
        slides.loc[rows, "wsi"] = (FT["data_root"] + "/" + frame.wsi_path[ids]).to_numpy()
        for j, (o, f) in enumerate(labels):
            if o == organ:
                y[rows, j] = frame[f"label_{f}"][ids].fillna(0).to_numpy()
                mask[rows, j] = frame[f"mask_{f}"][ids].to_numpy()
    if limit:
        slides = slides.groupby(["split", "organ"]).head(limit)
    return slides, y, mask


def loader(dataset, batch, shuffle):
    """Batches read by a thread pool, in completion order: tile decoding releases the GIL, one
    slow slide does not hold back the rest, and no worker process has to import torch."""
    order = np.random.permutation(len(dataset)) if shuffle else np.arange(len(dataset))
    todo, pending, items = iter(order), set(), []
    with ThreadPoolExecutor(FT["workers"]) as pool:
        while True:
            while len(pending) < 4 * FT["workers"] and (i := next(todo, None)) is not None:
                pending.add(pool.submit(dataset.__getitem__, int(i)))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                items.append(future.result())
                if len(items) == batch:
                    yield torch.utils.data.default_collate(items)
                    items = []
    if items and not shuffle:
        yield torch.utils.data.default_collate(items)


def train(encoder, head, slides, y, mask, device, run_dir, max_steps=None):
    """Tune LoRA and the attention head on the training split; keep the best validation epoch."""
    parts = {s: slides[slides.split == s] for s in ("train", "val")}
    data = {
        s: SlideTiles(p, FT["tiles_per_slide"], s == "train", (y[p.row], mask[p.row]))
        for s, p in parts.items()
    }
    lora = [p for p in encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora, "lr": FT["lr_lora"]}, {"params": head.parameters(), "lr": FT["lr_head"]}],
        weight_decay=0.01,
    )
    steps = FT["epochs"] * (len(data["train"]) // FT["slides_per_step"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[FT["lr_lora"], FT["lr_head"]], total_steps=max(steps, 2), pct_start=0.1
    )
    best, step, start = -1.0, 0, time.time()
    for epoch in range(FT["epochs"]):
        encoder.train(), head.train()
        for _, x, target, keep in loader(data["train"], FT["slides_per_step"], True):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb = encoder(x.flatten(0, 1).to(device)).view(len(x), x.shape[1], -1)
                loss = masked_bce(head(emb.float()), target.to(device), keep.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            step += 1
            if step % 20 == 0 or max_steps:
                print(
                    f"step {step}/{steps} loss {loss.item():.4f} {time.time() - start:.0f}s",
                    flush=True,
                )
            if (max_steps and step >= max_steps) or time.time() - start > 60 * FT["train_minutes"]:
                break
        scores, truth, kept = [], [], []
        encoder.eval(), head.eval()
        with (
            torch.no_grad(),
            torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            for _, x, target, keep in loader(data["val"], 2 * FT["slides_per_step"], False):
                emb = encoder(x.flatten(0, 1).to(device)).view(len(x), x.shape[1], -1)
                scores.append(head(emb.float()).float().cpu())
                truth.append(target), kept.append(keep)
        scores, truth, kept = (torch.cat(a).numpy() for a in (scores, truth, kept))
        auc = macro_auc(truth, kept, scores) if len(np.unique(truth)) > 1 and not max_steps else 0.0
        print(f"epoch {epoch}: val macro AUROC {auc:.4f}, {time.time() - start:.0f}s", flush=True)
        if auc > best:
            best = auc
            state = {k: v for k, v in encoder.state_dict().items() if ".down." in k or ".up." in k}
            torch.save(
                {"lora": state, "head": head.state_dict(), "val": auc, "epoch": epoch},
                run_dir / "lora.pt",
            )
        if max_steps or time.time() - start > 60 * FT["train_minutes"]:
            break


@torch.no_grad()
def embed(encoder, slides, device, run_dir):
    """Embed the evaluation tiles of every slide twice: LoRA off (frozen) and on (tuned)."""
    n, t = int(slides.row.max()) + 1, FT["eval_tiles"]
    out = {
        k: np.lib.format.open_memmap(
            run_dir / f"tiles_{k}.npy", "w+", np.float16, (n, t, encoder.dim)
        )
        for k in ("frozen", "tuned")
    }
    rows, start = slides.row.to_numpy(), time.time()
    encoder.eval()
    for done, (i, x) in enumerate(loader(SlideTiles(slides, t, False), 4, False), 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for key, enabled in (("frozen", False), ("tuned", True)):
                encoder.use_lora(enabled)
                emb = encoder(x.flatten(0, 1).to(device)).view(len(x), t, -1)
                out[key][rows[i.numpy()]] = emb.float().cpu().numpy().astype(np.float16)
        if done % 100 == 0:
            print(
                f"embedded {4 * done}/{len(slides)} slides, {time.time() - start:.0f}s", flush=True
            )
    for array in out.values():
        array.flush()


def score(run_dir, tag):
    """Linear probe on the fold: frozen Virchow2 on the same tiles, the frozen and the tuned encoder."""
    slides, tiles, _, _ = open_cache(FT["coords_encoder"])
    ids, t = list(slides.slide_id), FT["eval_tiles"]
    sets = {
        f"{FT['coords_encoder']}_frozen_{t}tiles": np.asarray(tiles[:, :t])
        .astype(np.float32)
        .mean(1)
    }
    for key in ("frozen", "tuned"):
        sets[f"{tag}_{key}_{t}tiles"] = (
            np.load(run_dir / f"tiles_{key}.npy", mmap_mode="r").astype(np.float32).mean(1)
        )
    for name, emb in sets.items():
        evaluate(f"{name}_fold{FT['fold']}", ids, emb, designs=("fivefold",), only_fold=FT["fold"])


def tune_and_embed(args, tag, run_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slides, y, mask = cohort(args.smoke or None)
    print(f"{tag} on {device}: {slides.split.value_counts().to_dict()}", flush=True)
    encoder = Encoder(FT["model"], FT["rank"], FT["lora_blocks"], not args.random_init).to(device)
    if device.type == "cuda":
        encoder.checkpoint_activations()
    head = Attention(encoder.dim, y.shape[1]).to(device)
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(
        f"encoder {sum(p.numel() for p in encoder.parameters()) / 1e6:.0f}M weights, LoRA {trainable / 1e6:.1f}M",
        flush=True,
    )
    if "train" in args.steps:
        train(encoder, head, slides, y, mask, device, run_dir, max_steps=2 if args.smoke else None)
    if "embed" in args.steps:
        saved = torch.load(run_dir / "lora.pt", map_location=device)
        print(
            encoder.load_state_dict(saved["lora"], strict=False).unexpected_keys,
            saved["val"],
            flush=True,
        )
        embed(encoder, slides, device, run_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0, help="slides per split and organ; 2 steps")
    parser.add_argument("--steps", nargs="+", default=["train", "embed", "score"])
    parser.add_argument("--fold", type=int, default=FT["fold"])
    parser.add_argument("--model", default=FT["model"], choices=list(PRESETS))
    parser.add_argument("--random-init", action="store_true", help="smoke test without weights")
    parser.add_argument("--eval-tiles", type=int, default=FT["eval_tiles"])
    args = parser.parse_args()
    FT.update(fold=args.fold, model=args.model, eval_tiles=args.eval_tiles)
    if args.smoke:
        FT.update(tiles_per_slide=2, slides_per_step=2, eval_tiles=2, workers=2, epochs=1)
    tag = FT["model"].split("/")[-1].lower() + f"_lora{FT['rank']}"
    run_dir = OUT / "finetune" / (tag + ("_smoke" if args.smoke else f"_fold{FT['fold']}"))
    run_dir.mkdir(parents=True, exist_ok=True)
    if {"train", "embed"} & set(args.steps):
        tune_and_embed(args, tag, run_dir)
    if "score" in args.steps and not args.smoke:
        score(run_dir, tag)


if __name__ == "__main__":
    main()
