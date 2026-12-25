"""A small fuse network after "Align before Fuse": report words look at the patches of a slide.

`prepare` writes patches, words and the split (CPU). `train` fits one network per seed (GPU).
"""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from bp26.heatmap import CFG as HEAT_CFG
from bp26.zeroshot import CFG as TEXT_CFG

CFG = HEAT_CFG["fuse"]
OUT = Path(CFG["out_dir"])
PAD, MASK = 0, 1  # word numbers; real words start at 2


# ---------------------------------------------------------------- data


def split_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())


def report_words(slides: pd.DataFrame) -> list[list[tuple[str, bool]]]:
    """Per slide the words quoted about the liver by its own lab, and whether each may be guessed
    (not inside a negation)."""
    table = pd.read_parquet(
        CFG["findings"],
        columns=["champs_deid", "organ", "slide_source", "kind", "finding_examples"],
    )
    table = table[table.organ.eq("liver") & table.kind.isin(CFG["kinds"])]
    table = table.drop_duplicates(["champs_deid", "slide_source", "finding_examples"])
    found = {}
    for r in table.itertuples():
        said = [(w, r.kind != "negation") for w in split_words(r.finding_examples)]
        found.setdefault((r.champs_deid, r.slide_source), []).extend(said)
    keys = zip(slides.champs_deid, slides.slide_source, strict=True)
    return [found[k][: CFG["max_words"]] for k in keys]


def strata(slides: pd.DataFrame) -> pd.Series:
    """Lab, site and age group; without the age group where that leaves too few slides."""
    coarse = slides.slide_source + "|" + slides.site
    fine = coarse + "|" + slides.age_group.fillna("missing")
    return fine.where(fine.groupby(fine).transform("size") >= CFG["min_stratum"], coarse)


def split_cases(slides: pd.DataFrame, locked: set, rng) -> pd.Series:
    """train / val / test by case; locked cases are always test."""
    free = rng.permutation(np.sort(slides.case_id[~slides.case_id.isin(locked)].unique()))
    n_val, n_test = (round(CFG[k] * len(free)) for k in ("val", "test"))
    val, test = set(free[:n_val]), set(free[n_val : n_val + n_test]) | locked
    return slides.case_id.map(lambda c: "test" if c in test else "val" if c in val else "train")


def locked_cases(frame: pd.DataFrame, bags) -> set:
    """Cases of every slide that was drawn for one of the checks."""
    from bp26.patch_check import pick_slides

    rounds, fine = HEAT_CFG["patch_check"]["rounds"].values(), HEAT_CFG["fine_check"]
    plan = {
        k: [0, max(fine[k][1], *(r[k][1] for r in rounds))] for k in ("fatty", "clear")
    }  # every place up to the last one used
    rng = np.random.default_rng(HEAT_CFG["patch_check"]["seed"])
    return set(pick_slides(frame[frame.slide_id.isin(bags.index)], rng, plan).case_id)


def word_vectors(words: list[str]) -> np.ndarray:
    """Aligned CONCH-Z embedding of each word on its own."""
    from bp26.heatmap import load_model

    model, _ = load_model()
    with torch.inference_mode():
        return np.concatenate([
            model.encode_text(model.tokenizer(words[i : i + 256])).numpy()
            for i in range(0, len(words), 256)
        ])  # fmt: skip


def prepare(workers: int) -> None:
    from bp26.specialize.probe import folds
    from bp26.zeroshot import bag_paths, load_text_side

    frame = folds("liver", "fivefold")[0]
    bags = bag_paths(frame.slide_id)
    index = pd.read_csv(TEXT_CFG["feature_index"], dtype=str, keep_default_na=False)
    person = index.drop_duplicates("slide_id").set_index("slide_id").champs_deid
    cols = ["slide_id", "case_id", "slide_source", "site", "age_group", "label_steatosis"]
    slides = frame[frame.slide_id.isin(bags.index)][cols].reset_index(drop=True)
    slides["champs_deid"] = slides.slide_id.map(person)
    slides["stratum"] = strata(slides)
    slides["split"] = split_cases(
        slides, locked_cases(frame, bags), np.random.default_rng(CFG["seed"])
    )
    lists = report_words(slides)
    words = sorted({w for line in lists for w, _ in line})
    number = {w: i + 2 for i, w in enumerate(words)}
    ids = np.zeros((len(lists), CFG["max_words"]), np.int64)
    free = ids.astype(bool)
    for row, may, line in zip(ids, free, lists, strict=True):
        row[: len(line)], may[: len(line)] = [number[w] for w, _ in line], [f for _, f in line]
    train = slides.split.eq("train").to_numpy()
    seen = pd.DataFrame(
        [(c, w) for c, t, line in zip(slides.case_id, train, lists, strict=True) if t
         for w, may in line if may]
    ).drop_duplicates()[1].value_counts()  # fmt: skip
    target = [w for w in words if seen.get(w, 0) >= CFG["min_cases"] and w not in CFG["no_target"]]

    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez(OUT / "texts.npz", ids=ids, free=free, words=np.array(words), target=np.array(target),
             vectors=np.concatenate([np.zeros((2, 768), np.float32), word_vectors(words)]))  # fmt: skip
    proj = load_text_side()[0]

    def read(slide_id):
        with h5py.File(bags[slide_id]) as handle:
            x = handle["features"][:].astype(np.float32) @ proj
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16)

    def count(slide_id):
        with h5py.File(bags[slide_id]) as handle:
            return len(handle["coords"])

    with ThreadPoolExecutor(workers) as pool:
        slides["n"] = list(pool.map(count, slides.slide_id))
        slides["first"] = slides.n.cumsum() - slides.n
        store = np.lib.format.open_memmap(
            OUT / "patches.npy", "w+", np.float16, (int(slides.n.sum()), 768)
        )

        def fill(row):
            store[row.first : row.first + row.n] = read(row.slide_id)

        list(pool.map(fill, slides[["slide_id", "first", "n"]].itertuples(index=False)))
    store.flush()
    slides.to_csv(OUT / "slides.csv", index=False)
    print(slides.groupby("split").agg(slides=("slide_id", "size"), cases=("case_id", "nunique"),
                                      fatty=("label_steatosis", "sum")))  # fmt: skip
    print("different words", len(words), "| words to guess", len(target), "| patches", len(store))
    known = slides.groupby("case_id").split.nunique()
    assert known.max() == 1


class Data:
    """Everything on one device; patches of slide i are x[first[i] : first[i] + n[i]]."""

    def __init__(self, device: str = "cpu", folder: Path = OUT):
        self.slides = pd.read_csv(folder / "slides.csv")
        texts = np.load(folder / "texts.npz")
        self.words = ["", "?", *texts["words"].tolist()]
        self.vectors = torch.tensor(texts["vectors"], dtype=torch.float32, device=device)
        self.ids = torch.tensor(texts["ids"], device=device)
        self.free = torch.tensor(texts["free"], device=device)  # may be guessed
        self.x = torch.from_numpy(np.load(folder / "patches.npy")).to(device)
        self.first, self.n = (torch.tensor(self.slides[c].to_numpy(), device=device)
                              for c in ("first", "n"))  # fmt: skip
        place = {w: i for i, w in enumerate(texts["target"].tolist())}
        self.target = torch.tensor([place.get(w, -1) for w in self.words], device=device)
        self.n_targets, self.device = len(place), device
        goal = torch.where(self.free, self.target[self.ids], -1)
        self.names = torch.zeros(len(goal), self.n_targets + 1, device=device)
        self.names = self.names.scatter_(1, goal + 1, 1.0)[:, 1:]  # which target words a report has
        self.sets = [frozenset(r[r > 0].tolist()) for r in texts["ids"]]
        self.groups = self.slides.groupby(["split", "stratum"]).indices

    def bag(self, slides: torch.Tensor, k: int, gen) -> torch.Tensor:
        pick = torch.rand(len(slides), k, generator=gen, device=self.device)
        return self.x[self.first[slides, None] + (pick * self.n[slides, None]).long()].float()

    def others(self, slides: np.ndarray, rng, k: int = 1, any_text: bool = False) -> np.ndarray:
        """`k` slides of other cases per slide, from the same split and stratum; -1 where none
        exists. Their reports hold different words unless `any_text`."""
        found = np.full((len(slides), k), -1)
        split, stratum, case = (self.slides[c].to_numpy() for c in ("split", "stratum", "case_id"))
        for row, i in zip(found, slides, strict=True):
            pool = self.groups[(split[i], stratum[i])]
            good = (
                j for j in rng.permutation(pool)
                if case[j] != case[i] and (any_text or self.sets[j] != self.sets[i])
            )  # fmt: skip
            for place, j in zip(range(k), good, strict=False):
                row[place] = j
        return found


# ---------------------------------------------------------------- network


class Layer(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(width) for _ in range(3))
        self.words = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
        self.q, self.k, self.v, self.out = (nn.Linear(width, width) for _ in range(4))
        self.k.load_state_dict(self.q.state_dict())  # starts aligned: like finds like
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * width, width))  # fmt: skip
        self.drop = nn.Dropout(dropout)

    def forward(self, t, x, empty):
        h = self.ln1(t)
        t = t + self.drop(self.words(h, h, h, key_padding_mask=empty, need_weights=False)[0])

        def heads(z):
            return z.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = heads(self.q(self.ln2(t))), heads(self.k(x)), heads(self.v(x))
        attn = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(
            -1
        )  # (b, heads, words, patches)
        t = t + self.drop(self.out((attn @ v).transpose(1, 2).flatten(2)))
        return t + self.drop(self.ff(self.ln3(t))), attn


class Fuse(nn.Module):
    """Word 0 is [CLS]; `itm` is the match score, `mlm` guesses hidden words in a report, `name`
    names the words from the image alone (yes or no for each)."""

    def __init__(self, vectors: torch.Tensor, n_targets: int, cfg: dict = CFG):
        super().__init__()
        width = cfg["width"]
        self.register_buffer("vectors", vectors)
        self.shared = nn.Linear(vectors.shape[1], width)  # one map for words and patches
        self.ln_words, self.ln_patches = nn.LayerNorm(width), nn.LayerNorm(width)
        self.cls, self.mask = (nn.Parameter(torch.randn(width) * 0.02) for _ in range(2))
        self.place = nn.Parameter(torch.randn(cfg["max_words"] + 1, width) * 0.02)
        self.layers = nn.ModuleList(
            [Layer(width, cfg["heads"], cfg["dropout"]) for _ in range(cfg["layers"])]
        )
        self.ln = nn.LayerNorm(width)
        self.itm, self.mlm = nn.Linear(width, 1), nn.Linear(width, n_targets)
        self.name = nn.Linear(width, n_targets)

    def forward(self, ids, x):
        """ids (b, words), x (b, patches, 768) -> hidden (b, 1 + words, width), attention maps."""
        t = self.ln_words(self.shared(self.vectors[ids]))
        t = torch.where((ids == MASK)[..., None], self.mask, t)
        t = torch.cat([self.cls.expand(len(ids), 1, -1), t], 1) + self.place[: ids.shape[1] + 1]
        empty = torch.cat([torch.zeros_like(ids[:, :1], dtype=torch.bool), ids == PAD], 1)
        x = self.ln_patches(self.shared(x))
        maps = []
        for layer in self.layers:
            t, attn = layer(t, x, empty)
            maps.append(attn)
        return self.ln(t), maps

    def match(self, ids, x):
        return self.itm(self(ids, x)[0][:, 0])[:, 0]

    def named(self, x):
        """Score of every target word from the image alone: the text is one hidden word."""
        text = torch.full((len(x), 1), MASK, device=x.device)
        return self.name(self(text, x)[0][:, 1])


def hide(ids: torch.Tensor, goal: torch.Tensor, gen, share: float = 0.15):
    """Hides about 15 % of the guessable words (`goal` >= 0), at least one, everywhere they occur in
    the text. Returns the new ids and the answers (-1: nothing to guess)."""
    can = goal >= 0
    luck = torch.rand(ids.shape, generator=gen, device=ids.device).masked_fill(~can, 2)
    chosen = (luck < share) | ((luck == luck.min(1, keepdim=True).values) & can)
    same = (ids[:, :, None] == ids[:, None, :]) & chosen[:, None, :]
    return ids.masked_fill(same.any(2), MASK), torch.where(same.any(2) & can, goal, -1)


def losses(net, data, rows, wrong, gen, k: int):
    """Match loss over right pairs, wrong reports and wrong slides; guessing loss for hidden words
    in the report; loss for naming the report words from the image alone."""
    rows_t = torch.as_tensor(rows, device=data.device)
    x, ids = data.bag(rows_t, k, gen), data.ids[rows_t]
    ok = torch.as_tensor(wrong >= 0, device=data.device)
    wrong_t = torch.as_tensor(wrong, device=data.device)[ok]
    scores = torch.cat([
        net.match(ids, x),
        net.match(data.ids[wrong_t], x[ok]),
        net.match(ids[ok], data.bag(wrong_t, k, gen)),
    ])  # fmt: skip
    truth = torch.zeros_like(scores)
    truth[: len(rows)] = 1
    hidden, answer = hide(ids, torch.where(data.free[rows_t], data.target[ids], -1), gen)
    guess = net.mlm(net(hidden, x)[0][:, 1:])
    mlm = F.cross_entropy(guess.flatten(0, 1), answer.flatten(), ignore_index=-1)
    if not (answer >= 0).any():
        mlm = guess.sum() * 0
    names = data.names[rows_t]
    alone = F.binary_cross_entropy_with_logits(net.named(x), names, reduction="sum")
    alone = alone / names.sum().clamp(min=1)
    return F.binary_cross_entropy_with_logits(scores, truth), mlm, alone


def fit(data: Data, seed: int, epochs: int | None = None, log=print) -> Fuse:
    epochs = epochs or CFG["epochs"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(data.device).manual_seed(seed)
    net = Fuse(data.vectors, data.n_targets).to(data.device)
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": CFG["weight_decay"]},
            {"params": rest, "weight_decay": 0},
        ],
        lr=CFG["lr"],
    )
    rows, val = (np.flatnonzero(data.slides.split.eq(s)) for s in ("train", "val"))
    steps = epochs * (len(rows) // CFG["batch"])
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / CFG["warmup"])
        * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))),
    )  # fmt: skip
    best, state, waited = np.inf, None, 0
    val_wrong = data.others(val, np.random.default_rng(0))[:, 0]
    for epoch in range(epochs):
        net.train()
        start, total = time.time(), np.zeros(3)
        order = rng.permutation(rows)
        wrong = data.others(order, rng)[:, 0]
        batches = range(0, len(order) - CFG["batch"] + 1, CFG["batch"])
        for b in batches:
            part = slice(b, b + CFG["batch"])
            parts = losses(net, data, order[part], wrong[part], gen, CFG["patches"])
            opt.zero_grad()
            sum(parts).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            total += [v.item() for v in parts]
        net.eval()
        fixed = torch.Generator(data.device).manual_seed(0)
        with torch.inference_mode():
            parts = [
                [
                    v.item()
                    for v in losses(net, data, val[i : i + 64], val_wrong[i : i + 64], fixed, 1024)
                ]
                for i in range(0, len(val), 64)
            ]
        found = np.average(
            parts, axis=0, weights=[len(val[i : i + 64]) for i in range(0, len(val), 64)]
        )
        log(f"seed {seed} epoch {epoch + 1}: match, guess, name: train "
            f"{(total / len(batches)).round(3)}, val {found.round(3)}, "
            f"{time.time() - start:.1f} s")  # fmt: skip
        if found.sum() < best:
            best, waited = found.sum(), 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited == CFG["patience"]:
                break
    net.load_state_dict(state)
    return net.eval()


def train() -> None:
    data = Data("cuda" if torch.cuda.is_available() else "cpu")
    (OUT / "nets").mkdir(exist_ok=True)
    for seed in CFG["seeds"]:
        path = OUT / "nets" / f"seed_{seed}.pt"
        if not path.exists():
            start = time.time()
            torch.save(fit(data, seed, log=lambda m: print(m, flush=True)).state_dict(), path)
            print(f"seed {seed} done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(int(sys.argv[2]))
    else:
        train()
    print(json.dumps({"finished": sys.argv[1]}))
