"""Fine-tune a pathology encoder on CHAMPS tiles, re-embed the cohort, score it (GPU job).

Supervised: tiles -> encoder -> attention pooling -> findings of the slide. The encoder learns
through LoRA, through unfrozen last blocks, or both. It is tuned on one fold's training split and
compared with its frozen self on that fold's test split.
"""

import argparse
import json
import os
import time
import tomllib
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
from torch import nn

from bp26.specialize.cache_tiles import newest_paths, open_cache
from bp26.specialize.probe import CFG, OUT, evaluate, folds, macro_auc
from bp26.specialize.tile_images import PIXELS, decode, open_pixels
from bp26.specialize.tile_level import Attention, masked_bce, run_attention

FT = tomllib.loads(Path("configs/specialize/finetune.toml").read_text())
K = CFG["tiles_per_slide"]
IMAGENET = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
# Per model: pixel normalisation, register tokens to skip, embedding rule; for timm models the
# architecture and arguments of the model card, and the weight file (timm 0.9 cannot fetch
# from the hub itself). Hugging Face names without "timm" load with transformers. The gated models need a token whose account accepted their terms.
PRESETS = {
    "kaiko-ai/midnight": {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "skip": 0,
        "embed": "cls+mean",
    },
    # Midnight after the SPECTRA authors' label-free robustness tuning (MIT, merged weights).
    "medarc/Midnight-12k-SPECTRA": {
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
        "timm": {},
        "arch": (
            "vit_giant_patch14_reg4_dinov2",
            {"img_size": 224, "init_values": 1e-5, "num_classes": 0},
        ),
        "file": ("pytorch_model.bin", ""),
    },
    "hf-hub:paige-ai/Virchow2": {
        **IMAGENET,
        "skip": 4,
        "embed": "cls+mean",
        "timm": {"mlp_layer": "SwiGLUPacked", "act_layer": "SiLU"},
        "arch": (
            "vit_huge_patch14_224",
            {
                "img_size": 224,
                "init_values": 1e-5,
                "num_classes": 0,
                "reg_tokens": 4,
                "mlp_ratio": 5.3375,
                "global_pool": "",
                "dynamic_img_size": True,
            },
        ),
        "file": ("pytorch_model.bin", ""),
    },
    # Small encoders pretrained on hospital slides (Mount Sinai, CC BY-NC-SA 4.0, not gated):
    # ViT-S/16 with 22M and ViT-B/16 with 86M weights. "file": repo file and key prefix to strip.
    "MountSinaiCompPath/SP22M": {
        **IMAGENET,
        "skip": 0,
        "embed": "cls+mean",
        "timm": {},
        "arch": ("vit_small_patch16_224", {"num_classes": 0}),
        "file": ("pytorch_model.bin", "encoder."),
    },
    "MountSinaiCompPath/SP85M": {
        **IMAGENET,
        "skip": 0,
        "embed": "cls+mean",
        "timm": {},
        "arch": ("vit_base_patch16_224", {"num_classes": 0}),
        "file": ("pytorch_model.bin", "encoder."),
    },
    # ViT-Ti/16 with 5.5M weights, pretrained on ImageNet (Apache-2.0): the smallest student.
    "timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k": {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "skip": 0,
        "embed": "cls+mean",
        "timm": {},
        "arch": ("vit_tiny_patch16_224", {"num_classes": 0}),
        "file": ("pytorch_model.bin", ""),
    },
    # ViT-L/16 with 303M weights (Owkin non-commercial licence, not gated).
    "owkin/phikon-v2": {**IMAGENET, "skip": 0, "embed": "cls"},
}
QUERY_VALUE = ("query", "value", "q_proj", "v_proj", "qkv")


class LoRA(nn.Module):
    """A frozen linear layer plus a trainable low-rank update that can be switched off."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base, self.enabled, self.scale = base, True, 1.0
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        out = self.base(x)
        return out + self.scale * self.up(self.down(x)) if self.enabled else out


class Encoder(nn.Module):
    """ViT whose last blocks can learn: every weight of the last `unfreeze` blocks, LoRA on the
    `lora_blocks` blocks before them. Earlier blocks stay frozen, so the backward pass stops at
    the first tuned block. `init` loads weights of an earlier run before LoRA is added."""

    def __init__(
        self, name, rank=0, lora_blocks=0, targets="qv", unfreeze=0, pretrained=True, init=""
    ):
        super().__init__()
        self.preset = PRESETS[name]
        self.checkpointing = False
        self.timm = "timm" in self.preset
        if self.timm:
            import timm

            kwargs = dict(self.preset["timm"])
            if "mlp_layer" in kwargs:
                kwargs |= {"mlp_layer": timm.layers.SwiGLUPacked, "act_layer": nn.SiLU}
            if pretrained and "file" not in self.preset:
                self.vit = timm.create_model(name, pretrained=True, **kwargs)
            else:  # the architecture alone: weights from a file, or none for a smoke test
                arch, args = self.preset["arch"]
                self.vit = timm.create_model(arch, **args, **kwargs)
            if pretrained and "file" in self.preset:
                from huggingface_hub import hf_hub_download

                file, prefix = self.preset["file"]
                repo = name.removeprefix("hf-hub:")
                state = torch.load(hf_hub_download(repo, file), map_location="cpu")
                state = {k.removeprefix(prefix): v for k, v in state.items()}
                # a classification head in the file has no place in the encoder
                self.vit.load_state_dict({k: v for k, v in state.items() if k[:5] != "head."})
            layers, width = self.vit.blocks, self.vit.embed_dim
        else:
            from transformers import AutoModel

            self.vit = AutoModel.from_pretrained(name)
            layers, width = self.vit.encoder.layer, self.vit.config.hidden_size
        if init:
            state = torch.load(init, map_location="cpu")["encoder"]
            print("init:", init, self.load_state_dict(state, strict=False).unexpected_keys)
        self.vit.requires_grad_(unfreeze >= len(layers))
        for block in layers[len(layers) - unfreeze :] if unfreeze else []:
            block.requires_grad_(True)
        if unfreeze:
            (self.vit.norm if self.timm else self.vit.layernorm).requires_grad_(True)
        first = max(len(layers) - unfreeze - lora_blocks, 0)
        found = [
            (parent, child)
            for block in (layers[first : len(layers) - unfreeze] if rank else [])
            for parent in block.modules()
            for child, module in parent.named_children()
            if isinstance(module, nn.Linear) and (targets == "all" or child in QUERY_VALUE)
        ]
        for parent, child in found:
            setattr(parent, child, LoRA(getattr(parent, child), rank))
        self.dim = width * (2 if self.preset["embed"] == "cls+mean" else 1)

    def use_lora(self, enabled: bool, scale: float = 1.0):
        """Switch the low-rank updates on or off; a scale below 1 applies only part of them."""
        for module in self.modules():
            if isinstance(module, LoRA):
                module.enabled, module.scale = enabled, scale

    def tuned_state(self) -> dict:
        """The weights that training changes."""
        tuned = {name for name, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in tuned}

    def merged_state(self) -> dict:
        """Weights of the LoRA layers with the update folded in, under their original names, so
        a later run can start from them (`init`)."""
        return {
            f"{name}.weight": m.base.weight + m.up.weight @ m.down.weight
            for name, m in self.named_modules()
            if isinstance(m, LoRA)
        }

    def checkpoint_activations(self):
        """Trade a second forward pass for memory during training."""
        if self.timm:
            self.checkpointing = True
        else:
            self.vit.gradient_checkpointing_enable()

    def tokens(self, pixels, masked=None):
        """Output tokens: class token, register tokens, patches. `masked` (tiles, patches)
        replaces patches by the mask token (transformers models only)."""
        if not self.timm:
            return self.vit(pixel_values=pixels, bool_masked_pos=masked).last_hidden_state
        # timm's own checkpointing drops the gradient when its input needs none, which is the
        # case below the first tuned block: checkpoint only blocks whose input carries one.
        vit = self.vit
        x = vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(pixels))))  # noqa: SLF001
        for block in vit.blocks:
            if self.checkpointing and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return vit.norm(x)

    def forward(self, pixels):
        tokens = self.tokens(pixels)
        patches = tokens[:, 1 + self.preset["skip"] :]
        if self.preset["embed"] == "cls":
            return tokens[:, 0]
        return torch.cat([tokens[:, 0], patches.mean(1)], dim=-1)


class SlideTiles(torch.utils.data.Dataset):
    """Tiles of a slide at the coordinates of the cached sample (same tiles as the CPU cache), as
    uint8 (tiles, 224, 224, 3). Read from the JPEG cache when the slide is in it, else from the
    slide file."""

    def __init__(self, slides: pd.DataFrame, n_tiles: int, train: bool, targets=None):
        self.slides, self.n_tiles, self.train, self.targets = slides, n_tiles, train, targets
        cached = FT["source"] != "wsi" and (PIXELS / "index.npy").exists()
        self.index, self.blob = open_pixels() if cached else (None, None)

    def __len__(self):
        return len(self.slides)

    def from_slide(self, row, order):
        with h5py.File(row.coords_path) as handle:
            coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
        rng = np.random.default_rng(zlib.crc32(row.slide_id.encode()))
        pick = rng.choice(len(coords), K, replace=len(coords) < K)[order]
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
        return [np.asarray(t) for t in tiles]

    def order(self):
        """Which tiles of the sample to read: the first ones; when training, random ones among
        the first `train_pool`."""
        pool = getattr(self, "pool", K)  # a subclass may hold fewer tiles per slide
        if self.train:
            return np.random.permutation(min(pool, FT["train_pool"] or pool))[: self.n_tiles]
        return np.arange(pool)[: self.n_tiles]

    def read(self, row, order):
        if self.index is not None and self.index[row.row, order, 1].min() > 0:
            tiles = [decode(self.blob, self.index, row.row, t) for t in order]
        else:
            tiles = self.from_slide(row, order)
        return torch.from_numpy(np.stack(tiles))

    def __getitem__(self, i):
        x = self.read(self.slides.iloc[i], self.order())
        if self.targets is None:
            return i, x
        return i, x, self.targets[0][i], self.targets[1][i]


# Stain vectors of haematoxylin, eosin and a residual channel (Ruifrok and Johnston).
STAINS = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])


def stain_jitter(x, strength):
    """Scale and shift each stain concentration of every tile at random. x: (n, 3, h, w) in 0..1."""
    stains = STAINS.to(x.device)
    density = -torch.log(x.clamp(min=1 / 255)).permute(0, 2, 3, 1) @ torch.linalg.inv(stains)
    scale = 1 + strength * (2 * torch.rand(len(x), 1, 1, 3, device=x.device) - 1)
    shift = strength * (2 * torch.rand(len(x), 1, 1, 3, device=x.device) - 1)
    return torch.exp(-((density * scale + shift) @ stains)).permute(0, 3, 1, 2).clamp(0, 1)


def prepare(x, preset, device, train=False):
    """uint8 (slides, tiles, 224, 224, 3) -> normalised float (slides, tiles, 3, 224, 224).
    Training adds flips, quarter turns and mild brightness and contrast jitter per slide, and
    stain jitter per tile if configured."""
    x = x.to(device).permute(0, 1, 4, 2, 3).float() / 255
    if train and FT["stain_jitter"]:
        x = stain_jitter(x.flatten(0, 1), FT["stain_jitter"]).view(x.shape)
    if FT["input_size"] != x.shape[-1]:  # smaller tiles: fewer tokens, faster encoder
        small = nn.functional.interpolate(
            x.flatten(0, 1), size=FT["input_size"], mode="bilinear", antialias=True
        )
        x = small.view(*x.shape[:3], FT["input_size"], FT["input_size"])
    mean, std = (torch.tensor(preset[k], device=device).view(3, 1, 1) for k in ("mean", "std"))
    x = (x - mean) / std
    if not train:
        return x
    out = []
    for tiles in x:
        tiles = torch.rot90(tiles, int(torch.randint(4, ())), (2, 3))
        tiles = tiles.flip(3) if torch.rand(()) < 0.5 else tiles
        out.append(tiles * (1 + 0.1 * float(torch.randn(()))) + 0.1 * float(torch.randn(())))
    return torch.stack(out)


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
    full = FT["design"] == "full"  # one encoder for use: the fold's test cases are trained on too
    for organ in CFG["findings"]:
        frame = folds(organ, "fivefold" if full else FT["design"])[FT["fold"]]
        frame = frame.set_index("slide_id")
        rows = slides.index[slides.slide_id.isin(frame.index) & (slides.organ == organ)]
        ids = slides.slide_id[rows]
        slides.loc[rows, "split"] = frame.split[ids].to_numpy()
        slides.loc[rows, "wsi"] = (FT["data_root"] + "/" + frame.wsi_path[ids]).to_numpy()
        for j, (o, f) in enumerate(labels):
            if o == organ:
                y[rows, j] = frame[f"label_{f}"][ids].fillna(0).to_numpy()
                mask[rows, j] = frame[f"mask_{f}"][ids].to_numpy()
    if full:
        slides.loc[slides.split == "test", "split"] = "train"
    if FT["case_clean"]:  # the organs' folds are independent: a case tested in one organ can be
        # in the other organ's training split. Keep every slide of such a case out of training.
        held = set(slides.case_id[slides.split.isin(["val", "test"])])
        slides.loc[(slides.split == "train") & slides.case_id.isin(held), "split"] = "held"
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


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def encode(encoder, x, device, train=False, chunk=512):
    """Embeddings (slides, tiles, dim) of a uint8 tile batch."""
    pixels = prepare(x, encoder.preset, device, train).flatten(0, 1)
    emb = torch.cat([encoder(part) for part in pixels.split(chunk)])
    return emb.view(x.shape[0], x.shape[1], -1)


def note(run_dir, **facts):
    """Add facts about a run (size, speed, validation scores) to its run.json."""
    path = run_dir / "run.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(known | facts, indent=1))


def train(encoder, head, slides, y, mask, device, run_dir, max_steps=None):
    """Tune the encoder and the attention head on the training split; keep the best validation
    epoch."""
    parts = {s: slides[slides.split == s] for s in ("train", "val")}
    data = {
        s: SlideTiles(p, FT["tiles_per_slide"], s == "train", (y[p.row], mask[p.row]))
        for s, p in parts.items()
    }
    named = [(n, p) for n, p in encoder.named_parameters() if p.requires_grad]
    groups = [
        ([p for n, p in named if ".down." in n or ".up." in n], FT["lr_lora"]),
        ([p for n, p in named if ".down." not in n and ".up." not in n], FT["lr_full"]),
        (list(head.parameters()), FT["lr_head"]),
    ]
    groups = [{"params": p, "lr": lr} for p, lr in groups if p]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = FT["epochs"] * (len(data["train"]) // FT["slides_per_step"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=max(steps, 2), pct_start=0.1
    )
    best, step, start, curve = -1.0, 0, time.time(), []
    for epoch in range(FT["epochs"]):
        encoder.train(), head.train()
        for _, x, target, keep in loader(data["train"], FT["slides_per_step"], True):
            with autocast(device):
                emb = encode(encoder, x, device, train=True)
                loss = masked_bce(head(emb.float()), target.to(device), keep.to(device))
            opt.zero_grad()
            loss.backward()
            if (
                step == 0
                and named
                and not any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in named)
            ):
                raise RuntimeError("the encoder receives no gradient: it would stay untouched")
            opt.step()
            schedule.step()
            step += 1
            if step % 100 == 0 or max_steps:
                print(
                    f"step {step}/{steps} loss {loss.item():.4f} {time.time() - start:.0f}s",
                    flush=True,
                )
            if (max_steps and step >= max_steps) or time.time() - start > 60 * FT["train_minutes"]:
                break
        scores, truth, kept = [], [], []
        encoder.eval(), head.eval()
        with torch.no_grad(), autocast(device):
            for _, x, target, keep in loader(data["val"], 2 * FT["slides_per_step"], False):
                scores.append(head(encode(encoder, x, device).float()).float().cpu())
                truth.append(target), kept.append(keep)
        scores, truth, kept = (torch.cat(a).numpy() for a in (scores, truth, kept))
        auc = macro_auc(truth, kept, scores) if len(np.unique(truth)) > 1 and not max_steps else 0.0
        curve.append(round(auc, 4))
        print(f"epoch {epoch}: val macro AUROC {auc:.4f}, {time.time() - start:.0f}s", flush=True)
        if auc > best:
            best = auc
            torch.save(
                {
                    "encoder": encoder.tuned_state(),
                    "head": head.state_dict(),
                    "val": auc,
                    "epoch": epoch,
                },
                run_dir / "tuned.pt",
            )
        if max_steps or time.time() - start > 60 * FT["train_minutes"] or step >= steps:
            break
    note(run_dir, val_curve=curve, steps=step, train_seconds=round(time.time() - start))


@torch.no_grad()
def embed(encoder, slides, device, path, run_dir):
    """Embed the evaluation tiles of every slide into a float16 array (slides, tiles, dim)."""
    n, t = len(open_cache(FT["coords_encoder"])[0]), FT["eval_tiles"]
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(path, "w+", np.float16, (n, t, encoder.dim))
    rows, start, busy = slides.row.to_numpy(), time.time(), 0.0
    encoder.eval()
    batches = loader(SlideTiles(slides, t, False), FT["embed_slides"], False)
    for done, (i, x) in enumerate(batches, 1):
        tick = time.time()
        with autocast(device):
            emb = encode(encoder, x, device).float().cpu().numpy()  # the copy waits for the GPU
        busy += time.time() - tick
        out[rows[i.numpy()]] = emb.astype(np.float16)
        if done % 50 == 0:
            print(f"embedded {done * FT['embed_slides']}/{len(slides)} slides", flush=True)
    out.flush()
    wall = time.time() - start
    note(
        run_dir,
        embed_tiles_per_second=round(len(slides) * t / wall),
        embed_tiles_per_gpu_second=round(len(slides) * t / busy),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    )


@torch.no_grad()
def bench(encoder, device, run_dir, batch=256, rounds=20):
    """Forward speed of the encoder alone: tiles per second on this device, half precision."""
    encoder.eval()
    x = torch.randn(batch, 3, 224, 224, device=device)
    with autocast(device):
        encoder(x)  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        for _ in range(rounds):
            encoder(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    speed = round(batch * rounds / (time.time() - start))
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"{speed} tiles/s on {name}", flush=True)
    note(run_dir, forward_tiles_per_second=speed, forward_device=name)


def tiles_path(tag, kind) -> Path:
    """Tile embeddings are large and temporary: on scratch when the node has it."""
    scratch = Path(FT["scratch"]) / os.environ.get("USER", "")
    base = scratch / "specialize" if scratch.is_dir() else OUT / "finetune"
    return base / tag / f"tiles_{kind}_{FT['eval_tiles']}.npy"


def score(tag, kind, attention=True):
    """Fixed evaluation of one tile-embedding array on the run's fold: linear probe on the mean
    of the tiles, and attention pooling trained on the tiles. The mean embedding is kept."""
    slides = open_cache(FT["coords_encoder"])[0]
    ids, t, fold = list(slides.slide_id), FT["eval_tiles"], FT["fold"]
    path = tiles_path(tag, kind)
    tiles = np.load(path, mmap_mode="r")
    mean = np.concatenate(
        [tiles[i : i + 500].astype(np.float32).mean(1) for i in range(0, len(tiles), 500)]
    )
    target = OUT / "embeddings" / tag
    target.mkdir(parents=True, exist_ok=True)
    slides.to_csv(target / "slides.csv", index=False)
    np.save(target / f"{kind}_mean{t}.npy", mean)
    name = f"{tag}_{kind}_{t}tiles_fold{fold}"
    design = FT["design"]
    if design == "full":  # no test split is left: the embedding is for use, not for scoring
        return
    evaluate(name, ids, mean, designs=(design,), only_fold=fold, meta=design == "fivefold")
    if attention:
        torch.set_num_threads(FT["workers"])
        args = SimpleNamespace(
            encoder=str(path),
            designs=[design],
            only_fold=fold,
            hidden=256,
            tiles=64,
            batch=32,
            lr=3e-4,
            epochs=25,
            patience=5,
            adversary=0.0,
            labels=None,
            distill=False,
            save=False,
            seed_offset=0,
        )
        run_attention(f"{name}_attention", args)


def build(tag, run_dir, args, tuned=True):
    """The encoder of a run on the available device, with its size noted."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = Encoder(
        FT["model"],
        FT["rank"] if tuned else 0,
        FT["lora_blocks"],
        FT["lora_targets"],
        FT["unfreeze"] if tuned else 0,
        not args.random_init,
        FT["init"],
    ).to(device)
    total = sum(p.numel() for p in encoder.parameters())
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"{tag} on {device}: {total / 1e6:.0f}M weights, {trainable / 1e6:.1f}M trainable")
    note(run_dir, weights=total, trainable=trainable)
    return encoder, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0, help="slides per split and organ; 2 steps")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["train", "embed", "score"],
        help="train, embed, score; frozen and score-frozen do the same for the untouched encoder; "
        "bench times its forward pass",
    )
    parser.add_argument("--fold", type=int, default=FT["fold"])
    parser.add_argument("--model", default=FT["model"], choices=list(PRESETS))
    parser.add_argument("--random-init", action="store_true", help="smoke test without weights")
    parser.add_argument("--eval-tiles", type=int, default=FT["eval_tiles"])
    parser.add_argument("--tag", default="", help="run name; default <model>_lora<rank>")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config")
    args = parser.parse_args()
    FT.update(fold=args.fold, model=args.model, eval_tiles=args.eval_tiles)
    for item in args.set:
        key, value = item.split("=", 1)
        FT[key] = type(FT[key])(value)
    if args.smoke:
        FT.update(tiles_per_slide=2, slides_per_step=2, eval_tiles=2, workers=2, epochs=1)
    torch.manual_seed(FT["seed"])
    np.random.seed(FT["seed"])
    model = FT["model"].split("/")[-1].lower()
    tag = (args.tag or f"{model}_lora{FT['rank']}") + ("_smoke" if args.smoke else "")
    frozen_tag = f"{model}_frozen" + ("_smoke" if args.smoke else "")
    run = f"{tag}_fold{FT['fold']}"
    run_dir = OUT / "finetune" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    # Part of the LoRA update only (lora_scale below 1): between the frozen and the tuned encoder.
    kind = "tuned" if FT["lora_scale"] == 1 else f"tuned_x{FT['lora_scale']}"
    kind += "" if FT["input_size"] == 224 else f"_{FT['input_size']}px"
    if {"train", "embed", "frozen"} & set(args.steps):
        slides, y, mask = cohort(args.smoke or None)
        print(run, slides.split.value_counts().to_dict(), flush=True)
    if "bench" in args.steps:  # forward speed of the untouched encoder
        frozen_dir = OUT / "finetune" / frozen_tag
        frozen_dir.mkdir(exist_ok=True)
        encoder, device = build(frozen_tag, frozen_dir, args, tuned=False)
        bench(encoder, device, frozen_dir, 8 if args.smoke else 256, 2 if args.smoke else 20)
    if "frozen" in args.steps:  # the untouched encoder, once per model: the same for every fold
        frozen_dir = OUT / "finetune" / frozen_tag
        frozen_dir.mkdir(exist_ok=True)
        encoder, device = build(frozen_tag, frozen_dir, args, tuned=False)
        embed(encoder, slides, device, tiles_path(frozen_tag, "frozen"), frozen_dir)
    if {"train", "embed"} & set(args.steps):
        encoder, device = build(run, run_dir, args)
        if "train" in args.steps:
            note(run_dir, config=FT)  # the training settings; later embedding calls keep them
            if FT["checkpoint"]:
                encoder.checkpoint_activations()
            head = Attention(encoder.dim, y.shape[1]).to(device)
            train(encoder, head, slides, y, mask, device, run_dir, 2 if args.smoke else None)
        saved = torch.load(run_dir / "tuned.pt", map_location=device)
        print(encoder.load_state_dict(saved["encoder"], strict=False).unexpected_keys, saved["val"])
        encoder.use_lora(True, FT["lora_scale"])
        embed(encoder, slides, device, tiles_path(run, kind), run_dir)
    if "score-frozen" in args.steps:
        score(frozen_tag, "frozen")
    if "score" in args.steps:
        score(run, kind)


if __name__ == "__main__":
    main()
