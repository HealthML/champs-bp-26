"""Distil a large encoder into a small one on CHAMPS tiles (GPU job).

Label-free: the student sees a tile and learns to reproduce the embedding a frozen teacher stored
for it (the cached tile sample of bp26.specialize.cache_tiles). Scored like any other encoder.
"""

import argparse
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from bp26.specialize import finetune as ft
from bp26.specialize.cache_tiles import cache_dir, newest_paths, open_cache
from bp26.specialize.probe import OUT

FT = ft.FT
FT.update(tomllib.loads(Path("configs/specialize/distill.toml").read_text()))


def same_tiles(teacher: str) -> np.ndarray:
    """Per cohort row: the teacher cache's row if it sampled the same tiles as the pixel cache
    (identical tile grid), else -1. Compares the coordinate files once and stores the answer."""
    path = cache_dir(teacher) / f"rows_like_{FT['coords_encoder']}.npy"
    if path.exists():
        return np.load(path)
    ours, theirs = open_cache(FT["coords_encoder"])[0], open_cache(teacher)[0]
    a, b = newest_paths(FT["coords_encoder"]), newest_paths(teacher)
    row_of = dict(zip(theirs.slide_id, range(len(theirs)), strict=True))

    def match(slide_id):
        if slide_id not in row_of:
            return -1
        with h5py.File(a[slide_id]) as f, h5py.File(b[slide_id]) as g:
            same = (
                f["coords"].shape == g["coords"].shape and (f["coords"][:] == g["coords"][:]).all()
            )
        return row_of[slide_id] if same else -1

    with ThreadPoolExecutor(16) as pool:
        rows = np.array(list(pool.map(match, ours.slide_id)))
    np.save(path, rows)
    return rows


def teacher_embeddings():
    """Teacher tile embeddings (rows, tiles, dim) and, per cohort row, its row there (-1: none).
    `teacher` is a tile cache, or the .npy tile embeddings of a run (rows as in the cohort)."""
    if FT["teacher"].endswith(".npy"):
        array = np.load(FT["teacher"], mmap_mode="r")
        return array, np.arange(len(array))
    return open_cache(FT["teacher"])[1], same_tiles(FT["teacher"])


class TeacherTiles(ft.SlideTiles):
    """Tiles of a slide with the teacher's embedding of each."""

    def __init__(self, slides, n_tiles, train, teacher, rows):
        super().__init__(slides[rows[slides.row] >= 0], n_tiles, train)
        self.teacher, self.rows, self.pool = teacher, rows, teacher.shape[1]

    def __getitem__(self, i):
        row, order = self.slides.iloc[i], self.order()
        target = np.asarray(self.teacher[self.rows[row.row]])[order].astype(np.float32)
        return i, self.read(row, order), torch.from_numpy(target)


def distance(pred, target):
    """Cosine plus smooth-L1 distance to the standardised teacher embedding."""
    cosine = 1 - nn.functional.cosine_similarity(pred, target, dim=-1).mean()
    return cosine + nn.functional.smooth_l1_loss(pred, target)


def train(student, slides, device, run_dir, max_steps=None):
    """Regress the teacher embedding on the training split; keep the best validation epoch."""
    teacher, rows = teacher_embeddings()
    parts = {s: slides[slides.split == s] for s in ("train", "val")}
    data = {
        s: TeacherTiles(p, FT["tiles_per_slide"], s == "train", teacher, rows)
        for s, p in parts.items()
    }
    print({s: len(d) for s, d in data.items()}, "slides with teacher embeddings", flush=True)
    some = np.sort(rows[data["train"].slides.row.to_numpy()[::8]])
    sample = torch.from_numpy(np.asarray(teacher[some][:, :16]).astype(np.float32)).flatten(0, 1)
    centre, scale = sample.mean(0).to(device), sample.std(0).to(device) + 1e-6
    project = nn.Sequential(
        nn.Linear(student.dim, 2048), nn.GELU(), nn.Linear(2048, teacher.shape[-1])
    ).to(device)
    groups = [
        {"params": list(student.parameters()), "lr": FT["lr_full"]},
        {"params": list(project.parameters()), "lr": FT["lr_head"]},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = FT["epochs"] * (len(data["train"]) // FT["slides_per_step"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=max(steps, 2), pct_start=0.05
    )
    best, step, start, curve = 1e9, 0, time.time(), []
    for epoch in range(FT["epochs"]):
        student.train()
        for _, x, target in ft.loader(data["train"], FT["slides_per_step"], True):
            with ft.autocast(device):
                emb = ft.encode(student, x, device, train=True)
                loss = distance(project(emb).float(), (target.to(device) - centre) / scale)
            opt.zero_grad()
            loss.backward()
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
        stop = max_steps or time.time() - start > 60 * FT["train_minutes"] or step >= steps
        if epoch % FT["val_every"] and not stop:
            continue
        student.eval()
        losses = []
        with torch.no_grad(), ft.autocast(device):
            for _, x, target in ft.loader(data["val"], 2 * FT["slides_per_step"], False):
                pred = project(ft.encode(student, x, device)).float()
                losses.append(distance(pred, (target.to(device) - centre) / scale).item())
        val = float(np.mean(losses))
        curve.append(round(val, 4))
        print(f"epoch {epoch}: val distance {val:.4f}, {time.time() - start:.0f}s", flush=True)
        if val < best:
            best = val
            torch.save(
                {"encoder": student.state_dict(), "project": project.state_dict(), "val": val},
                run_dir / "tuned.pt",
            )
        if stop:
            break
    ft.note(run_dir, val_curve=curve, steps=step, train_seconds=round(time.time() - start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0, help="slides per split and organ; 2 steps")
    parser.add_argument("--steps", nargs="+", default=["train", "embed", "score"])
    parser.add_argument("--tag", default="", help="run name; default <student>_from_<teacher>")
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
    tag = (args.tag or f"{model}_from_{FT['teacher']}") + ("_smoke" if args.smoke else "")
    run = f"{tag}_fold{FT['fold']}"
    run_dir = OUT / "finetune" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    if "match" in args.steps:  # CPU step: which slides the teacher cache can teach
        print(
            FT["teacher"], "slides with the same tiles:", int((teacher_embeddings()[1] >= 0).sum())
        )
    if {"train", "embed"} & set(args.steps):
        slides, _, _ = ft.cohort(args.smoke or None)
        student, device = ft.build(run, run_dir, args)
        if "train" in args.steps:
            ft.note(run_dir, config=FT)
            train(student, slides, device, run_dir, 2 if args.smoke else None)
        saved = torch.load(run_dir / "tuned.pt", map_location=device)
        print(student.load_state_dict(saved["encoder"]), saved["val"])
        ft.embed(student, slides, device, ft.tiles_path(run, "tuned"), run_dir)
    if "score" in args.steps:
        ft.score(run, "tuned")


if __name__ == "__main__":
    main()
