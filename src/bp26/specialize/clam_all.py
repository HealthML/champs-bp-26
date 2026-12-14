"""Attention pooling over all patches of a slide: last year's CLAM-MB with its training settings,
trained on any of our patch embeddings, so that only the encoder differs from last year's model.

    python -m bp26.specialize.clam_all --source virchow2_lora     # all patches, folder on the share
    python -m bp26.specialize.clam_all --source virchow2          # all patches, frozen (Trident)
    python -m bp26.specialize.clam_all --source tiles:final       # the 128-patch sample of the fold
                                                                  # runs `final`, a fold on its model
    python -m bp26.specialize.clam_all --source mix:final         # the same sample, every slide from
                                                                  # the model of the fold that tests it
    python -m bp26.specialize.clam_all --source tiles:virchow2    # the 128-patch sample, frozen

The model (`ClamMB`) and the loop follow champs-mits-histopathology (`models/mil/clam.py`,
`models/mil/module.py`); the settings are in configs/specialize/clam.toml. A folder on the share
holds every slide embedded by the model of the fold that tests it, so a fold's training slides come
from the four other fold models; `mix:` against `tiles:` measures what that costs on 128 patches.

Step `train` (GPU) keeps the patches of one organ in memory (lung at 2560 dimensions: 121 GB) and
writes the test logits of every fold to outputs/specialize/clam_all/<name>/<organ>_fold<k>.csv; a
finished fold is kept, so a job that ran out of time continues when submitted again. Step `score`
(default environment) joins them into preds/<name>.parquet and a row of results.jsonl.
"""

import argparse
import json
import os
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from bp26.specialize.cache_tiles import open_cache
from bp26.specialize.embed_all import SHARE
from bp26.specialize.probe import CFG, OUT, folds, record
from bp26.specialize.tile_images import slide_table

SET = tomllib.loads(Path("configs/specialize/clam.toml").read_text())
SCRATCH = tomllib.loads(Path("configs/specialize/finetune.toml").read_text())["scratch"]
DESIGN = "fivefold"
FROZEN = "virchow2"


class ClamMB(nn.Module):
    """CLAM, multi-branch: one gated attention over the patches and one linear classifier per
    finding, on a shared projection of the patches."""

    def __init__(self, dim, n_out):
        super().__init__()
        hidden, attention, dropout = SET["hidden"], SET["attention"], SET["dropout"]
        self.projection = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention_a = nn.Sequential(nn.Linear(hidden, attention), nn.Tanh())
        self.attention_b = nn.Sequential(nn.Linear(hidden, attention), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        self.attention_c = nn.Linear(attention, n_out)
        self.classifiers = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_out)])

    def forward(self, bag):
        """`bag` is (patches, dim); returns one logit per finding."""
        h = self.projection(bag)
        scores = self.attention_c(self.dropout(self.attention_a(h) * self.attention_b(h)))
        pooled = torch.softmax(scores.T, dim=1) @ h
        return torch.cat([head(pooled[j]) for j, head in enumerate(self.classifiers)])


def read_bag(path):
    with h5py.File(path) as handle:
        return handle["features"][:].astype(np.float16, copy=False)


def tile_file(tag, k):
    """The 128-patch sample of every cohort slide, embedded by the run of fold k."""
    run = Path(SCRATCH) / os.environ["USER"] / "specialize" / f"{tag}_fold{k}"
    return run / f"tiles_tuned_{CFG['tiles_per_slide']}.npy"


class Source:
    """Patch embeddings of slides of one organ: `bags(k)` maps a slide to its (patches, dim)
    float16 array for fold k. Only `tiles:<run tag>` differs between folds."""

    def __init__(self, source, organ, ids, workers):
        self.kind, _, self.tag = source.rpartition(":")
        self.ids = list(ids)
        if self.kind == "":  # all patches, one HDF5 per slide
            table = slide_table().set_index("slide_id")
            files = [
                table.coords_path[s] if source == FROZEN else SHARE / source / f"{s}.h5"
                for s in self.ids
            ]
            start = time.time()
            with ThreadPoolExecutor(workers) as readers:
                self.fixed = dict(zip(self.ids, readers.map(read_bag, files), strict=True))
            size = sum(b.nbytes for b in self.fixed.values()) / 1e9
            patches = sum(len(b) for b in self.fixed.values())
            print(
                f"{source} {organ}: {len(files)} slides, {patches} patches, {size:.0f} GB "
                f"read in {time.time() - start:.0f}s",
                flush=True,
            )
            return
        self.rows = {s: i for i, s in enumerate(open_cache(FROZEN)[0].slide_id)}
        self.fixed = None
        if self.tag == FROZEN:
            self.fixed = self.take(open_cache(FROZEN)[1], self.ids)
        elif self.kind == "mix":
            self.fixed = {}
            wanted = set(self.ids)
            for k, frame in enumerate(folds(organ, DESIGN)):
                test = [s for s in frame.slide_id[frame.split == "test"] if s in wanted]
                self.fixed |= self.take(np.load(tile_file(self.tag, k), mmap_mode="r"), test)

    def take(self, array, ids):
        rows = np.array([self.rows[s] for s in ids])
        order = np.argsort(rows)  # read the memory map front to back
        block = np.empty((len(rows), *array.shape[1:]), np.float16)
        for i in range(0, len(rows), 256):
            block[order[i : i + 256]] = array[rows[order[i : i + 256]]]
        return dict(zip(ids, block, strict=True))

    def bags(self, k):
        if self.fixed is not None:
            return self.fixed
        return self.take(np.load(tile_file(self.tag, k), mmap_mode="r"), self.ids)


def macro_ap(y, mask, score):
    kept = [mask[:, j] == 1 for j in range(y.shape[1])]
    return float(
        np.mean([average_precision_score(y[r, j], score[r, j]) for j, r in enumerate(kept)])
    )


def train_fold(bags, parts, y, m, device):
    """Train on the training split; the epoch with the highest validation macro average precision
    is the model. Returns its test logits, that validation value and the epochs run."""
    torch.manual_seed(SET["seed"])
    start = time.time()
    half = device.type == "cuda"  # mixed precision, as last year

    def on_device(slide_id):
        bag = torch.from_numpy(bags[slide_id]).to(device, non_blocking=True)
        return bag if half else bag.float()

    @torch.no_grad()
    def logits_of(split, mixed):
        model.eval()
        with torch.autocast(device.type, dtype=torch.float16, enabled=mixed):
            out = [
                model(on_device(s) if mixed else on_device(s).float())
                for s in parts[split].slide_id
            ]
        return torch.stack(out).float().cpu().numpy()

    model = ClamMB(next(iter(bags.values())).shape[1], y["train"].shape[1]).to(device)
    y_t, m_t = (torch.tensor(a["train"], dtype=torch.float32, device=device) for a in (y, m))
    positives = (y_t * m_t).sum(0)
    weight = ((m_t.sum(0) - positives).clamp(min=1) / positives.clamp(min=1)).clamp(
        1, SET["pos_weight_max"]
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=SET["learning_rate"], weight_decay=SET["weight_decay"]
    )
    warm = SET["warmup_epochs"]
    schedule = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warm),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, SET["epochs"] - warm), eta_min=1e-6
            ),
        ],
        milestones=[warm],
    )
    scaler = torch.amp.GradScaler(enabled=half)
    train_ids = list(parts["train"].slide_id)
    best, best_state, bad, epochs_run = -1.0, None, 0, 0
    for epoch in range(SET["epochs"]):
        epochs_run = epoch + 1
        model.train()
        order = torch.randperm(len(train_ids))
        for i in range(0, len(order), SET["batch"]):
            pick = order[i : i + SET["batch"]]
            with torch.autocast(device.type, dtype=torch.float16, enabled=half):
                out = []
                for p in pick.tolist():
                    bag = on_device(train_ids[p])
                    keep = max(1, int(len(bag) * (1 - SET["tile_dropout"])))
                    if keep < len(bag):
                        bag = bag[torch.randperm(len(bag), device=device)[:keep].sort().values]
                    out.append(model(bag))
                cells = nn.functional.binary_cross_entropy_with_logits(
                    torch.stack(out).float(), y_t[pick], pos_weight=weight, reduction="none"
                )
                loss = (cells * m_t[pick]).sum() / m_t[pick].sum().clamp(min=1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), SET["clip"])
            scaler.step(opt)
            scaler.update()
        schedule.step()
        val = macro_ap(y["val"], m["val"], logits_of("val", half))
        print(f"  epoch {epochs_run}: validation {val:.4f}, {time.time() - start:.0f}s", flush=True)
        if val > best:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= SET["patience"]:
                break
    model.load_state_dict(best_state)
    return logits_of("test", False), best, epochs_run  # test in float32, as last year


def train(name, source, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = OUT / "clam_all" / name
    target.mkdir(parents=True, exist_ok=True)
    for organ in args.organs:
        findings = CFG["findings"][organ]
        todo = [k for k in args.folds if not (target / f"{organ}_fold{k}.csv").exists()]
        split = {}
        for k in todo:
            frame = folds(organ, DESIGN)[k]
            split[k] = {s: frame[frame.split == s] for s in ("train", "val", "test")}
            if args.smoke:  # a few slides and two epochs: every code path once
                split[k] = {s: p.head(args.smoke) for s, p in split[k].items()}
                SET.update(epochs=2)
        if not todo:
            continue
        ids = pd.concat([p.slide_id for parts in split.values() for p in parts.values()]).unique()
        data = Source(source, organ, ids, args.workers)
        for k, parts in split.items():
            start = time.time()
            y = {
                s: p[[f"label_{f}" for f in findings]].fillna(0).to_numpy()
                for s, p in parts.items()
            }
            m = {s: p[[f"mask_{f}" for f in findings]].to_numpy() for s, p in parts.items()}
            score, val, epochs = train_fold(data.bags(k), parts, y, m, device)
            test = parts["test"][["slide_id", "case_id"]].reset_index(drop=True)
            long = [
                test.assign(
                    finding=f,
                    y=y["test"][:, j],
                    keep=m["test"][:, j],
                    score=score[:, j],
                    fold=k,
                    organ=organ,
                    design=DESIGN,
                )
                for j, f in enumerate(findings)
            ]
            facts = {
                "val_ap": round(val, 4),
                "epochs": epochs,
                "seconds": round(time.time() - start),
            }
            (target / f"{organ}_fold{k}.json").write_text(json.dumps(facts))
            part = target / f"{organ}_fold{k}.csv.part"
            pd.concat(long).to_csv(part, index=False)
            part.rename(target / f"{organ}_fold{k}.csv")  # written last: marks the fold as done
            print(f"{name} {organ} fold {k}: {facts}", flush=True)
        del data  # free this organ's patches before the next organ is loaded


def score(name, source, args):
    target = OUT / "clam_all" / name
    files = [target / f"{o}_fold{k}.csv" for o in args.organs for k in args.folds]
    facts = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    summary = {
        "name": name,
        "source": source,
        "epochs": [f["epochs"] for f in facts],
        "val_ap": [f["val_ap"] for f in facts],
        "seconds": sum(f["seconds"] for f in facts),
    }
    record(name, pd.concat([pd.read_csv(f) for f in files]), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="see the module text")
    parser.add_argument("--name", default="", help="default: <source>_clam, ':' as '_'")
    parser.add_argument("--steps", nargs="+", default=["train", "score"])
    parser.add_argument("--organs", nargs="+", default=list(CFG["findings"]))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=12, help="reader threads")
    parser.add_argument("--smoke", type=int, default=0, help="slides per split; two epochs")
    args = parser.parse_args()
    kind = "128tiles" if ":" in args.source else "allpatches"
    run = args.name or f"{args.source.replace(':', '_')}_{kind}_clam"
    run += "_smoke" if args.smoke else ""
    for step in args.steps:
        {"train": train, "score": score}[step](run, args.source, args)
