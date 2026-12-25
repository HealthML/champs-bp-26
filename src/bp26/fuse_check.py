"""Does the fuse network use the image, does its word heatmap follow the word, and is it better than
today's phrase map?

`maps` chooses the layer on public images and writes one "steatosis" map per checked slide.
`evaluate` runs the tests that need no new reading. `cut` and `blind` are the blind comparison.
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from bp26.area_levels import OUT as LEVELS_OUT
from bp26.fine_check import CFG as FINE
from bp26.fine_check import EXTRA, WORDS, chosen_slides, compare
from bp26.fuse import CFG, MASK, OUT, PAD, Data, Fuse
from bp26.grey_check import slide_signals, write
from bp26.heatmap import CFG as HEAT_CFG

WORD = "steatosis"
SCORES = Path(FINE["out_dir"]) / "scores"


def networks(data: Data, trained: bool = True) -> list[Fuse]:
    nets = []
    for seed in CFG["seeds"]:
        torch.manual_seed(seed)
        net = Fuse(data.vectors, data.n_targets)
        if trained:
            net.load_state_dict(torch.load(OUT / "nets" / f"seed_{seed}.pt", map_location="cpu"))
        nets.append(net.to(data.device).eval())
    return nets


def grad_cam(net: Fuse, ids: torch.Tensor, x: torch.Tensor, score, at: list[int]) -> np.ndarray:
    """One slide: (layers, patches). Attention of the words at `at` times the positive gradient of
    `score`, averaged over heads, as in "Align before Fuse"; each map sums to 1."""
    with torch.enable_grad():
        hidden, attn = net(ids[None], x[None])
        grads = torch.autograd.grad(score(hidden[0]), attn)
    maps = [(a * g.clamp(min=0)).mean(1)[0, at].sum(0) for a, g in zip(attn, grads, strict=True)]
    found = torch.stack(maps).detach()
    return (found / found.sum(-1, keepdim=True).clamp(min=1e-30)).cpu().numpy()


def word_map(nets, data: Data, x, word: int, ids=None, how: str = "guess") -> np.ndarray:
    """(layers, patches), mean over the networks. "guess": which patches make the network name the
    word from the image alone, or guess it where it is hidden in the text `ids`. "match": which
    patches make the text match, seen from the word; the paper's way (empty in the last layer, where
    a word no longer reaches the match score)."""
    text = torch.tensor([word], device=data.device) if ids is None else ids
    at = [1 + i for i, w in enumerate(text.tolist()) if w == word]
    if how == "guess":
        text = text.masked_fill(text == word, MASK)
    column = data.target[word]

    def one(net):
        def guess(hidden):
            if ids is None:
                return net.name(hidden[1])[column]
            return net.mlm(hidden[at]).log_softmax(-1)[:, column].sum()

        return grad_cam(net, text, x, guess if how == "guess" else lambda h: net.itm(h[0])[0], at)

    return np.mean([one(net) for net in nets], 0)


def patch_scores(nets, data: Data, x, words: list[int]) -> np.ndarray:
    """(patches, words): how strongly each patch alone, as if it were the slide, makes the network
    name each word; mean over the networks."""
    columns = data.target[words]
    with torch.inference_mode():
        return np.mean([
            torch.cat([net.named(part[:, None])[:, columns] for part in x.split(4096)]).cpu().numpy()
            for net in nets
        ], 0)  # fmt: skip


def report_with(data: Data, i: int, word: int) -> torch.Tensor:
    """The slide's own report words, or the word alone if the report does not hold it."""
    ids = data.ids[i]
    return ids[ids != PAD] if (ids == word).any() else torch.tensor([word], device=data.device)


def hepass_vectors(workers: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Public images as patches of one slide: embeddings, marked fat shares, phrase map."""
    from PIL import Image

    from bp26.heatmap import load_model

    path = OUT / "hepass.npz"
    if not path.exists():
        torch.set_num_threads(workers)
        data = np.load(Path(HEAT_CFG["hepass"]["images"]).expanduser())
        model, text = load_model(EXTRA)
        found = []
        with torch.inference_mode():
            for i in range(0, len(data["x"]), 16):
                images = [model.eval_transform(Image.fromarray(im)) for im in data["x"][i : i + 16]]
                found.append(model.encode_image(torch.stack(images)).numpy())
        np.savez(path, x=np.concatenate(found), fat=data["y"].mean((1, 2)), text=text.numpy())
    saved = np.load(path)
    phrase = saved["x"] @ (saved["text"][WORDS.index("fat")] - saved["text"][WORDS.index("normal")])
    return saved["x"], saved["fat"], phrase


def maps() -> None:
    from scipy.stats import spearmanr

    data = Data()
    word = data.words.index(WORD)
    x, fat, phrase = hepass_vectors()
    x = torch.nn.functional.normalize(torch.tensor(x).float(), dim=-1)
    nets, plain = networks(data), networks(data, trained=False)

    def follow(m):
        return round(float(spearmanr(m, fat).statistic), 3) if np.ptp(m) else None

    public = {"phrase_map": follow(phrase)} | {
        f"{how}_{name}": [follow(m) for m in word_map(some, data, x, word, how=how)]
        for how in ("guess", "match")
        for name, some in (("trained", nets), ("untrained", plain))
    }
    layer = int(np.argmax(public["guess_trained"]))
    public["layer"] = layer + 1
    public["each_network"] = [follow(word_map([n], data, x, word)[layer]) for n in nets]
    middle = int(np.argmax([v if v is not None else -1 for v in public["match_trained"]]))
    public["layer_match"] = middle + 1
    (OUT / "public.json").write_text(json.dumps(public, indent=1))
    print(json.dumps(public, indent=1))
    row, out = {s: i for i, s in enumerate(data.slides.slide_id)}, {}
    for s in chosen_slides().slide_id:
        i = row[s]
        assert data.slides.split[i] == "test"
        own = data.x[data.first[i] : data.first[i] + data.n[i]].float()
        ids = report_with(data, i, word)
        out[f"{s}|word"] = word_map(nets, data, own, word)[layer]
        out[f"{s}|in_report"] = word_map(nets, data, own, word, ids)[layer]
        out[f"{s}|paper"] = word_map(nets, data, own, word, ids, "match")[middle]
        out[f"{s}|untrained"] = word_map(plain, data, own, word)[layer]
        for w in CFG["other_words"]:
            out[f"{s}|{w}"] = word_map(nets, data, own, data.words.index(w))[layer]
    np.savez(OUT / "maps.npz", **out)
    print("maps for", len({k.split("|")[0] for k in out}), "slides")


def figure(steps: int = 6) -> None:
    """Public images from the lowest to the highest score of the trained network, for two words;
    evenly spaced over all images, not hand-picked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = Data()
    x, fat, _ = hepass_vectors()
    x = torch.nn.functional.normalize(torch.tensor(x).float(), dim=-1)
    names = [WORD, CFG["new_slides"]["other_word"]]
    scores = patch_scores(networks(data), data, x, [data.words.index(w) for w in names])
    images = np.load(Path(HEAT_CFG["hepass"]["images"]).expanduser())["x"]
    fig, axes = plt.subplots(2, steps, figsize=(2.3 * steps, 5.6), layout="constrained")
    for axs, name, score in zip(axes, names, scores.T, strict=True):
        order = np.argsort(score)
        for k, i in enumerate(order[np.linspace(0, len(order) - 1, steps).round().astype(int)]):
            axs[k].imshow(images[i])
            axs[k].set(xticks=[], yticks=[], xlabel=f"marked fat: {100 * fat[i]:.0f} %")
        axs[0].set_ylabel(f'"{name}"', fontsize=13)
        axs[0].set_title("lowest score", loc="left")
        axs[-1].set_title("highest score", loc="right")
    fig.savefig(OUT / "public_examples.png", dpi=110)


# ---------------------------------------------------------------- tests without new readings


def interval(values: np.ndarray, cases: np.ndarray, rng) -> list[float]:
    """Mean and 95 % interval, drawing cases."""
    groups = pd.Series(values).groupby(cases).agg(["sum", "size"]).to_numpy()
    pick = rng.integers(len(groups), size=(HEAT_CFG["n_boot"], len(groups)))
    draws = groups[pick].sum(1)
    low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    return [round(float(v), 3) for v in (values.mean(), low, high)]


def uses_image(nets, data: Data, rng) -> dict:
    """On unseen cases: how often the right report beats a wrong one of the same lab, site and age,
    and how often a hidden word is guessed; each with the right and with a swapped image."""
    from sklearn.metrics import roc_auc_score

    from bp26.zeroshot import stratified_auc

    rows = np.flatnonzero(data.slides.split.eq("test"))
    wrong = data.others(rows, rng, CFG["wrong_reports"])
    swap = data.others(rows, rng, CFG["swaps"], any_text=True)
    keep = (wrong[:, 0] >= 0) & (swap[:, 0] >= 0)
    rows, wrong, swap = rows[keep], wrong[keep], swap[keep]
    word = data.words.index(WORD)

    def image(i):
        return data.x[data.first[i] : data.first[i] + data.n[i]].float()

    win, guess, single = [], [], []
    with torch.inference_mode():
        for i, w, s in zip(rows, wrong, swap, strict=True):
            texts = data.ids[torch.tensor([i, *w[w >= 0]])]
            may = data.ids[i][data.free[i]].tolist()
            can = [t for t in dict.fromkeys(may) if data.target[t] >= 0]
            hidden = (
                torch.stack([data.ids[i].masked_fill(data.ids[i] == t, MASK) for t in can])
                if can
                else None
            )
            result = []
            for j in (i, *s[s >= 0]):
                x = image(j)
                score = torch.stack(
                    [n.match(texts, x.expand(len(texts), -1, -1)) for n in nets]
                ).mean(0)
                result.append(
                    [float(((score[0] > score[1:]) + 0.5 * (score[0] == score[1:])).float().mean())]
                )
                if can:
                    logit = torch.stack([
                        n.mlm(n(hidden, x.expand(len(can), -1, -1))[0][:, 1:]).log_softmax(-1) for n in nets
                    ]).mean(0)  # fmt: skip
                    at = [int((h == MASK).nonzero()[0]) for h in hidden]
                    best = logit[range(len(can)), at].argmax(-1)
                    result[-1].append(float((best == data.target[can]).float().mean()))
                else:
                    result[-1].append(np.nan)
            result = np.array(result)
            win.append([result[0, 0], result[1:, 0].mean()])
            guess.append([result[0, 1], result[1:, 1].mean()])
            x = image(i)[None]
            single.append(np.mean([n.named(x)[0, data.target[word]].item() for n in nets]))
    win, guess, cases = np.array(win), np.array(guess), data.slides.case_id.to_numpy()[rows]
    some = np.isfinite(guess[:, 0])
    label = data.slides.label_steatosis.to_numpy()[rows]
    known, stratum = np.isfinite(label), data.slides.stratum.to_numpy()[rows]
    return {
        "slides": len(rows),
        "cases": len(set(cases)),
        "right_report_beats_wrong": {
            "right_image": interval(win[:, 0], cases, rng),
            "swapped_image": interval(win[:, 1], cases, rng),
            "difference": interval(win[:, 0] - win[:, 1], cases, rng),
        },
        "hidden_word_guessed": {
            "right_image": interval(guess[some, 0], cases[some], rng),
            "swapped_image": interval(guess[some, 1], cases[some], rng),
            "difference": interval((guess[:, 0] - guess[:, 1])[some], cases[some], rng),
        },
        "naming_steatosis_from_the_image_alone": {
            "all": round(float(roc_auc_score(label[known], np.array(single)[known])), 3),
            "same_lab_site_and_age": round(
                stratified_auc(label[known], np.array(single)[known], stratum[known]), 3
            ),
        },
    }


def place(values: np.ndarray) -> np.ndarray:
    """Rank within the slide, 0 to 1; ties share a rank."""
    from scipy.stats import rankdata

    return (rankdata(values) - 0.5) / len(values)


def slide_maps(s, text, proj, saved) -> tuple[pd.DataFrame, np.ndarray, int, np.ndarray]:
    """All maps of one slide per stored patch that holds a scored quarter; also the corners and size
    of its patches and the scored quarters."""
    f, n, a = (WORDS.index(w) for w in ("fat", "normal", "adipose"))
    found, coords, size, spots = slide_signals(s, text, proj)
    heat = np.load(SCORES / f"{s.slide_id}.npz")["heat"]
    with h5py.File(s.bag) as handle:
        x = handle["features"][:].astype(np.float32) @ proj
    coarse = x @ text.T / np.linalg.norm(x, axis=1, keepdims=True)
    fine = pd.Series(heat[:, f] - heat[:, n]).groupby(spots[:, 0]).mean()
    table = pd.DataFrame({"fine_phrase": fine})
    at = table.index.to_numpy()
    table["coarse_phrase"] = (coarse[:, f] - coarse[:, n])[at]
    table["allowed"] = (coarse[:, f] > coarse[:, a])[at]
    for name in ("word", "in_report", "paper", "untrained", *CFG["other_words"]):
        table[name] = saved[f"{s.slide_id}|{name}"][at]
    return table, coords, size, spots


def readings() -> pd.DataFrame:
    """Every area of the 70 slides that was read blind before, with fat yes or no."""
    first = pd.read_csv(Path(FINE["out_dir"]) / "key.csv")
    said = json.loads((Path(FINE["out_dir"]) / "report.json").read_text())["answers"]["liver_fat"]
    first["fat"] = first.number.isin(said)
    second = pd.read_csv(LEVELS_OUT / "key.csv")
    answers = json.loads((LEVELS_OUT / "report.json").read_text())["answers"]
    said = {int(n) for part in answers.values() for n in part.split(",")}
    second["fat"] = second.number.isin(said)
    return pd.concat([first.assign(check="hottest_or_random"), second.assign(check="bands")])


def evaluate() -> None:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    rng = np.random.default_rng(CFG["seed"])
    data = Data()
    report = {"image": uses_image(networks(data), data, rng)}
    print(json.dumps(report, indent=1), flush=True)
    proj, text = load_text_side()[0], load_model(EXTRA)[1].numpy()
    saved, read = np.load(OUT / "maps.npz"), readings()
    names = ["word", "in_report", "paper", "untrained", "coarse_phrase", "fine_phrase"]
    rows, agree = [], []
    for s in chosen_slides().itertuples():
        table, coords, _, _ = slide_maps(s, text, proj, saved)
        ranks = table.drop(columns="allowed").apply(place)
        agree.append({k: spearmanr(table.word, table[k]).statistic
                      for k in [*names[1:], *CFG["other_words"]]})  # fmt: skip
        where = {tuple(c): i for i, c in enumerate(coords.tolist())}
        for r in read[read.slide_id.eq(s.slide_id)].itertuples():
            rows.append({"slide_id": s.slide_id, "arm": r.arm, "fat": r.fat}
                        | ranks.loc[where[(r.x, r.y)]].to_dict())  # fmt: skip
    judged = pd.DataFrame(rows)
    judged.to_csv(OUT / "judged.csv", index=False)

    def auc(frame, k):
        """How often an area with fat has the higher rank in its slide; "other_words": mean of them."""
        if k == "other_words":
            return np.mean([roc_auc_score(frame.fat, frame[w]) for w in CFG["other_words"]])
        return roc_auc_score(frame.fat, frame[k])

    def minus(frame, other):
        """The word map minus another map, with a 95 % interval from drawing slides."""
        groups, draws = list(frame.groupby("slide_id").indices.values()), []
        while len(draws) < HEAT_CFG["n_boot"]:
            i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
            part = frame.iloc[i]
            if part.fat.nunique() == 2:
                draws.append(auc(part, "word") - auc(part, other))
        low, high = np.percentile(draws, [2.5, 97.5])
        return [round(float(v), 3) for v in (auc(frame, "word") - auc(frame, other), low, high)]

    for name, part in (
        ("random_areas", judged[judged.arm.eq("random")]),  # decides; the others are context
        ("bands_of_phrase_map", judged[judged.arm.isin(["hot", "medium", "cold"])]),
        ("all_readings", judged),
    ):
        report[name] = {
            "areas": len(part), "with_fat": int(part.fat.sum()),
            "auc_of_rank_in_slide": {
                k: round(float(auc(part, k)), 3) for k in [*names, "other_words", *CFG["other_words"]]},
            "word_map_minus": {k: minus(part, k) for k in [*names[1:], "other_words"]},
        }  # fmt: skip
    report["median_rank_correlation_of_the_word_map_with"] = (
        pd.DataFrame(agree).median().round(3).to_dict()
    )
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------- blind comparison


def new_slides() -> pd.DataFrame:
    """Random slides with documented steatosis, one per test case that no check has used."""
    from bp26.fuse import locked_cases
    from bp26.specialize.probe import folds
    from bp26.zeroshot import CFG as TEXT_CFG
    from bp26.zeroshot import bag_paths

    frame = folds("liver", "fivefold")[0]
    bags = bag_paths(frame.slide_id)
    split = pd.read_csv(OUT / "slides.csv").set_index("slide_id").split
    frame = frame[frame.slide_id.map(split).eq("test") & frame.label_steatosis.eq(1)]
    frame = frame[~frame.case_id.isin(locked_cases(folds("liver", "fivefold")[0], bags))]
    rng = np.random.default_rng(CFG["seed"])
    frame = frame.sample(frac=1, random_state=rng).drop_duplicates("case_id")
    frame = frame.head(CFG["new_slides"]["slides"])
    return frame.assign(bag=frame.slide_id.map(bags), wsi=TEXT_CFG["share"] + "/" + frame.wsi_path)


def cut(workers: int) -> None:
    """The three hottest patches of every new slide; a patch chosen twice is shown once."""
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    rng = np.random.default_rng(CFG["seed"])
    proj, text = load_text_side()[0], load_model(EXTRA)[1].numpy()
    data = Data()
    nets, row = networks(data), {s: i for i, s in enumerate(data.slides.slide_id)}
    words = [data.words.index(w) for w in (WORD, CFG["new_slides"]["other_word"])]
    f, n, a = (WORDS.index(w) for w in ("fat", "normal", "adipose"))
    rows, dropped = [], 0
    for s in new_slides().itertuples():
        path = SCORES / f"{s.slide_id}.npz"
        if not path.exists() or not len(np.load(path)["spots"]):
            dropped += 1
            continue
        i, heat = row[s.slide_id], np.load(path)["heat"]
        assert data.slides.split[i] == "test"
        _, coords, size, spots = slide_signals(s, text, proj)
        fine = pd.Series(heat[:, f] - heat[:, n]).groupby(spots[:, 0]).mean()
        own = data.x[data.first[i] : data.first[i] + data.n[i]].float()
        assert len(own) == len(coords)
        named = patch_scores(nets, data, own, words)[fine.index]
        table = pd.DataFrame({"word": named[:, 0], "other": named[:, 1], "phrase": fine.to_numpy()},
                             index=fine.index)  # fmt: skip
        coarse = own.numpy() @ text.T
        allowed = (coarse[:, f] > coarse[:, a])[table.index]
        table = table[allowed] if allowed.any() else table
        picks = table.idxmax()
        for p, arms in picks.groupby(picks).groups.items():
            x, y = coords[p]
            rows.append({"slide_id": s.slide_id, "arm": "+".join(arms), "wsi": s.wsi, "size": size,
                         "x": int(x), "y": int(y), "patches": len(table),
                         "quarter": int(rng.choice(spots[spots[:, 0] == p, 1]))})  # fmt: skip
    write(pd.DataFrame(rows), OUT / "blind", rng, workers)
    print("slides dropped:", dropped)


def blind(liver_fat: str) -> dict:
    key = pd.read_csv(OUT / "blind" / "key.csv")
    said = {int(n) for n in liver_fat.split(",") if n}
    key["fat"] = key.number.isin(said)
    key = key.assign(arm=key.arm.str.split("+")).explode("arm")
    table = key.pivot(index="slide_id", columns="arm", values="fat")
    report = {
        "slides": len(table),
        "liver_fat": {k: int(v) for k, v in table.sum().items()},
        "word_vs_other": compare(table, "word", "other"),
        "word_vs_phrase": compare(table, "word", "phrase"),
        "same_patch_word_and_phrase": int(
            key.groupby(["slide_id", "number"]).arm.agg(set).map({"word", "phrase"}.issubset).sum()
        ),
        "answers": sorted(said),
    }
    (OUT / "blind" / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "answers"}, indent=1))
    return report


if __name__ == "__main__":
    {"maps": lambda: maps(), "figure": lambda: figure(), "evaluate": lambda: evaluate(), "cut": lambda: cut(int(sys.argv[2])),
     "blind": lambda: blind(sys.argv[2])}[sys.argv[1]]()  # fmt: skip
