"""Embed every patch of the cohort slides with fine-tuned encoders (PathoMap step 4 pools them).

Each slide is embedded by the encoders of the fold that tests it, so no encoder has seen its
labels. One HDF5 per slide and encoder, like the frozen embeddings on the share: `features`
(patches, dim) float16 and `coords` (patches, 2) at level 0. Existing files are never rewritten,
so an interrupted job continues where it stopped.

    python -m bp26.specialize.embed_all --fold 0 --runs final sp22m_final \
        --names midnight12k_lora sp22m_distilled [--out DIR] [--limit N] [--bench]
"""

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import h5py
import numpy as np
import openslide
import torch

from bp26.specialize import finetune as ft
from bp26.specialize.probe import CFG, OUT, folds
from bp26.specialize.tile_images import slide_table

SHARE = Path("/sc/projects/sci-lippert/champs/embeddings")
CHUNK = 256  # patches per read task and per forward pass


def load_run(run, device):
    """The encoder of a finished run with its tuned weights, ready to embed."""
    run_dir = OUT / "finetune" / run
    cfg = json.loads((run_dir / "run.json").read_text())["config"]
    encoder = ft.Encoder(
        cfg["model"], cfg["rank"], cfg["lora_blocks"], cfg["lora_targets"], cfg["unfreeze"]
    )
    saved = torch.load(run_dir / "tuned.pt", map_location="cpu")
    encoder.load_state_dict(saved["encoder"], strict=False)
    encoder.use_lora(True)
    return encoder.to(device).eval()


def test_slides(fold):
    """Cohort slides that the fold's encoders never trained on: its test split, both organs."""
    slides = slide_table()
    test = set()
    for organ in CFG["findings"]:
        frame = folds(organ, "fivefold")[fold]
        test |= set(frame.slide_id[frame.split == "test"])
    return slides[slides.slide_id.isin(test)].reset_index(drop=True)


class Reader:
    """Patches of one slide, chunk by chunk in grid-row order: NDPI files decode a full-width
    strip per read, which patches of the same row share through the decode cache."""

    def __init__(self, row):
        with h5py.File(row.coords_path) as handle:
            coords = handle["coords"][:]
            self.size = int(handle["coords"].attrs["patch_size_level0"])
        self.coords = coords[np.lexsort((coords[:, 0], coords[:, 1]))]
        self.slide = openslide.OpenSlide(row.wsi)
        self.slide.set_cache(openslide.OpenSlideCache(1 << 28))
        self.level = self.slide.get_best_level_for_downsample(self.size / 224 + 0.01)
        self.side = round(self.size / self.slide.level_downsamples[self.level])
        self.chunks = range(0, len(self.coords), CHUNK)
        self.cold = row.wsi if row.wsi.endswith(".ndpi") else ""

    def read(self, start):
        if self.cold:  # NDPI decoding seeks through the file in small reads, which the network
            # file system answers slowly: one pass from start to end puts it into the page cache
            with open(self.cold, "rb") as handle:
                while handle.read(1 << 26):
                    pass
            self.cold = ""
        tiles = [
            np.asarray(
                self.slide.read_region((int(x), int(y)), self.level, (self.side, self.side))
                .convert("RGB")
                .resize((224, 224))
            )
            for x, y in self.coords[start : start + CHUNK]
        ]
        return np.stack(tiles)


def chunks_of(slides, workers):
    """(slide number, reader, chunk start, pixels) in completion order. Each open slide is read
    by one thread, chunk after chunk: parallel reads of one NDPI file evict each other's strips
    from the decode cache and are four times slower than one thread alone."""
    todo = iter(enumerate(slides.itertuples()))
    pending = {}
    with ThreadPoolExecutor(workers) as pool:
        while True:
            while len(pending) < workers and (item := next(todo, None)) is not None:
                i, row = item
                try:
                    reader = Reader(row)
                except Exception as error:  # noqa: BLE001  an unreadable slide is reported, not fatal
                    yield i, None, 0, f"{type(error).__name__}: {error}"
                    continue
                if len(reader.chunks):
                    pending[pool.submit(reader.read, 0)] = (i, reader, 0)
            if not pending:
                return
            for future in wait(pending, return_when=FIRST_COMPLETED)[0]:
                i, reader, at = pending.pop(future)
                try:
                    pixels = future.result()
                except Exception as error:  # noqa: BLE001
                    yield i, None, at, f"{type(error).__name__}: {error}"
                    continue
                if at + CHUNK < len(reader.coords):
                    pending[pool.submit(reader.read, at + CHUNK)] = (i, reader, at + CHUNK)
                yield i, reader, at, pixels


def write(path, features, reader, facts):
    """One finished slide; the temporary name keeps half-written files out of the folder."""
    part = path.with_suffix(".part")
    with h5py.File(part, "w") as handle:
        handle.create_dataset("features", data=features.astype(np.float16))
        coords = handle.create_dataset("coords", data=reader.coords)
        coords.attrs["patch_size_level0"] = reader.size
        handle.attrs.update(facts)
    os.link(part, path)  # fails if the slide is already there: nothing is ever overwritten
    part.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="run tags, e.g. final sp22m_final")
    parser.add_argument("--names", nargs="+", required=True, help="folder name per run")
    parser.add_argument("--out", default=str(SHARE), help="parent of the folders")
    parser.add_argument("--limit", type=int, default=0, help="only the first N slides")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--bench", action="store_true", help="read only: patches per second")
    parser.add_argument("--suffix", default="", help="only slides of this file type, e.g. .ndpi")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slides = test_slides(args.fold)
    targets = [Path(args.out) / name for name in args.names]
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
    done = [all((t / f"{s}.h5").exists() for t in targets) for s in slides.slide_id]
    slides = slides[~np.array(done) & slides.wsi.str.endswith(args.suffix)].reset_index(drop=True)
    slides = slides.head(args.limit) if args.limit else slides
    ndpi = int(slides.wsi.str.endswith(".ndpi").sum())
    print(
        f"fold {args.fold}: {len(slides)} slides to embed ({ndpi} NDPI), {args.workers} readers",
        flush=True,
    )
    encoders = [] if args.bench else [load_run(f"{r}_fold{args.fold}", device) for r in args.runs]
    parts, left, start, patches, failed = {}, {}, time.time(), 0, 0
    for i, reader, at, pixels in chunks_of(slides, args.workers):
        if reader is None:
            failed += 1
            print(f"slide {i} failed: {pixels}", flush=True)
            continue
        patches += len(pixels)
        if not args.bench:
            x = torch.from_numpy(pixels)[None]
            with torch.no_grad(), ft.autocast(device):
                emb = [ft.encode(e, x, device)[0].float().cpu().numpy() for e in encoders]
            parts.setdefault(i, {})[at] = emb
        left[i] = left.get(i, len(reader.chunks)) - 1
        if left[i] == 0:  # the slide is complete
            reader.slide.close()
            for k, (target, run) in enumerate(zip(targets, args.runs, strict=True)):
                if args.bench:
                    break
                features = np.concatenate([parts[i][a][k] for a in sorted(parts[i])])
                facts = {"run": f"{run}_fold{args.fold}", "fold": args.fold}
                write(target / f"{slides.slide_id[i]}.h5", features, reader, facts)
            parts.pop(i, None)
            if len(left) % 20 == 0:
                rate = patches / (time.time() - start)
                print(f"{len(left)} slides started, {patches} patches, {rate:.0f}/s", flush=True)
    seconds = time.time() - start
    print(
        f"done: {patches} patches of {len(slides) - failed} slides in {seconds:.0f}s, "
        f"{patches / max(seconds, 1):.0f} patches/s, {failed} failed reads",
        flush=True,
    )


if __name__ == "__main__":
    main()
