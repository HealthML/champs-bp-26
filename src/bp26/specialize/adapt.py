"""Label-free adaptation of an encoder to CHAMPS tiles (GPU job).

The encoder with LoRA sees a colour-jittered, blurred, partly masked tile and must reproduce the
tokens its own frozen weights give for the clean tile. The targets are fixed, so nothing can
collapse and no projection head or moving teacher is needed. Scored like any other encoder; the
merged weights can start a supervised run (finetune --set init=<run>/merged.pt).
"""

import argparse
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from bp26.specialize import finetune as ft
from bp26.specialize.probe import OUT

FT = ft.FT
FT.update(tomllib.loads(Path("configs/specialize/adapt.toml").read_text()))


def views(x, preset, device):
    """Clean view for the frozen weights, hard view for the learner. x: uint8 (slides, tiles, h, w, 3)."""
    x = x.to(device).flatten(0, 1).permute(0, 3, 1, 2).float() / 255
    x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))
    x = x.flip(3) if torch.rand(()) < 0.5 else x
    hard = ft.stain_jitter(x, FT["stain_jitter"])
    contrast = 1 + 0.2 * (2 * torch.rand(len(x), 1, 1, 1, device=device) - 1)
    hard = (
        (hard - 0.5) * contrast + 0.5 + 0.1 * torch.randn(len(x), 1, 1, 1, device=device)
    ).clamp(0, 1)
    blurred = torch.rand(len(x), device=device) < 0.3
    hard[blurred] = gaussian_blur(hard[blurred], 5, 1.0) if blurred.any() else hard[blurred]
    mean, std = (torch.tensor(preset[k], device=device).view(3, 1, 1) for k in ("mean", "std"))
    return (x - mean) / std, (hard - mean) / std


def step_loss(encoder, x, device):
    """One minus the cosine between learner and frozen tokens: class token, then patches."""
    clean, hard = views(x, encoder.preset, device)
    with torch.no_grad():
        encoder.use_lora(False)
        target = encoder.tokens(clean)
    encoder.use_lora(True)
    patches = target.shape[1] - 1 - encoder.preset["skip"]
    ratio = torch.rand(len(hard), 1, device=device) * 0.4 + 0.1
    masked = torch.rand(len(hard), patches, device=device) < ratio
    masked[len(hard) // 2 :] = False  # half the tiles stay unmasked
    out = encoder.tokens(hard, masked)
    cosine = nn.functional.cosine_similarity(out.float(), target.float(), dim=-1)
    return (1 - cosine[:, 0]).mean() + (1 - cosine[:, 1 + encoder.preset["skip"] :]).mean()


def train(encoder, slides, device, run_dir, max_steps=None):
    parts = {s: slides[slides.split == s] for s in ("train", "val")}
    data = {s: ft.SlideTiles(p, FT["tiles_per_slide"], s == "train") for s, p in parts.items()}
    weights = [p for p in encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights, lr=FT["lr_lora"], weight_decay=0.0)
    steps = FT["epochs"] * (len(data["train"]) // FT["slides_per_step"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=FT["lr_lora"], total_steps=max(steps, 2), pct_start=0.06
    )
    step, start, curve = 0, time.time(), []
    for epoch in range(FT["epochs"]):
        encoder.train()
        for _, x in ft.loader(data["train"], FT["slides_per_step"], True):
            with ft.autocast(device):
                loss = step_loss(encoder, x, device)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(weights, 1.0)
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
        encoder.eval()
        losses = []
        with torch.no_grad(), ft.autocast(device):
            for done, (_, x) in enumerate(ft.loader(data["val"], 2 * FT["slides_per_step"], False)):
                losses.append(step_loss(encoder, x, device).item())
                if done >= 30:
                    break
        curve.append(round(float(np.mean(losses)), 4))
        print(
            f"epoch {epoch}: val distance {curve[-1]:.4f}, {time.time() - start:.0f}s", flush=True
        )
        if max_steps or time.time() - start > 60 * FT["train_minutes"] or step >= steps:
            break
    encoder.use_lora(True)
    torch.save({"encoder": encoder.tuned_state(), "val": curve[-1]}, run_dir / "tuned.pt")
    torch.save({"encoder": encoder.merged_state()}, run_dir / "merged.pt")
    ft.note(run_dir, val_curve=curve, steps=step, train_seconds=round(time.time() - start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0, help="slides per split and organ; 2 steps")
    parser.add_argument("--steps", nargs="+", default=["train", "embed", "score"])
    parser.add_argument("--tag", default="", help="run name; default <model>_adapted")
    parser.add_argument("--random-init", action="store_true", help="smoke test without weights")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config")
    args = parser.parse_args()
    for item in args.set:
        key, value = item.split("=", 1)
        FT[key] = type(FT[key])(value)
    if args.smoke:
        FT.update(tiles_per_slide=2, slides_per_step=2, eval_tiles=2, workers=2, epochs=1)
    torch.manual_seed(FT["seed"])
    np.random.seed(FT["seed"])
    model = FT["model"].split("/")[-1].lower()
    run = (args.tag or f"{model}_adapted") + ("_smoke" if args.smoke else "") + f"_fold{FT['fold']}"
    run_dir = OUT / "finetune" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    if {"train", "embed"} & set(args.steps):
        slides, _, _ = ft.cohort(args.smoke or None)
        encoder, device = ft.build(run, run_dir, args)
        if "train" in args.steps:
            ft.note(run_dir, config=FT)
            if device.type == "cuda" and FT["checkpoint"]:
                encoder.checkpoint_activations()
            train(encoder, slides, device, run_dir, 2 if args.smoke else None)
        saved = torch.load(run_dir / "tuned.pt", map_location=device)
        print(encoder.load_state_dict(saved["encoder"], strict=False).unexpected_keys, saved["val"])
        ft.embed(encoder, slides, device, ft.tiles_path(run, "tuned"), run_dir)
    if "score" in args.steps:
        ft.score(run, "tuned")


if __name__ == "__main__":
    main()
