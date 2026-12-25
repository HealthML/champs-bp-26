"""Is the whole "fatty liver" map right? Blind grades of hot, medium and cold areas per slide."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bp26.fine_check import CFG as FINE
from bp26.fine_check import EXTRA, WORDS, chosen_slides, compare, open_slide, read_tile
from bp26.grey_check import slide_signals, write
from bp26.heatmap import CFG as HEAT_CFG
from bp26.patch_check import quarters

CFG = HEAT_CFG["area_levels"]
OUT = Path(CFG["out_dir"])
# human_check shows areas of fine_check again, and others that the fat-tissue rule had removed
SEEN = ["fine_check", "grey_check", "grey_check/rule_or_not"]
PLACE = ["slide_id", "x", "y", "quarter"]


def pick_bands(value: np.ndarray, free: np.ndarray, rng) -> dict[str, int] | None:
    """One random free area from each band of the ranking of `value`; None if a band has none."""
    place = np.empty(len(value))
    place[np.argsort(value, kind="stable")] = (np.arange(len(value)) + 0.5) / len(value)
    picks = {}
    for band, (low, high) in CFG["bands"].items():
        inside = np.flatnonzero((place >= low) & (place <= high) & free)
        if not len(inside):
            return None
        picks[band] = int(rng.choice(inside))
    return picks


def cut(workers: int) -> None:
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    rng = np.random.default_rng(CFG["seed"])
    proj, text = load_text_side()[0], load_model(EXTRA)[1].numpy()
    fat, normal = WORDS.index("fat"), WORDS.index("normal")
    earlier = [
        pd.read_csv(OUT.parent / f / "key.csv").rename(columns={"q": "quarter"}) for f in SEEN
    ]
    seen = set(pd.concat([k[PLACE] for k in earlier]).itertuples(index=False, name=None))
    rows, skipped = [], 0
    for s in chosen_slides().sample(frac=1, random_state=rng).itertuples():
        found, coords, size, spots = slide_signals(s, text, proj)
        heat = np.load(Path(FINE["out_dir"]) / "scores" / f"{s.slide_id}.npz")["heat"]
        allowed = np.flatnonzero(found["adipose_over_fat"] < 0)
        spots, value = spots[allowed], (heat[:, fat] - heat[:, normal])[allowed]
        where = [(s.slide_id, *map(int, coords[p]), int(q)) for p, q in spots]
        picks = None
        if len(allowed) >= CFG["min_areas"]:
            picks = pick_bands(value, np.array([w not in seen for w in where]), rng)
        if picks is None:
            skipped += 1
            continue
        for band, i in picks.items():
            rows.append(dict(zip(PLACE, where[i], strict=True))
                        | {"arm": band, "heat": float(value[i]), "size": size, "wsi": s.wsi})  # fmt: skip
        if len(rows) == CFG["slides"] * len(CFG["bands"]):
            break
    key = pd.DataFrame(rows)
    key["white"] = [white_share(r) for r in key.to_dict("records")]
    write(key, OUT, rng, workers)
    print("slides skipped, too few areas:", skipped)


def white_share(r: dict) -> float:
    slide, level, side = open_slide(r["wsi"], r["size"])
    with slide:
        piece = quarters(read_tile(slide, level, side, r["x"], r["y"]))[r["quarter"]]
    return float((piece.min(-1) > 200).mean())


def evaluate(some: str, much: str) -> dict:
    from scipy.stats import spearmanr

    key = pd.read_csv(OUT / "key.csv")
    grade = {int(n): g for g, s in ((1, some), (2, much)) for n in s.split(",") if n}
    key["grade"] = key.number.map(grade).fillna(0).astype(int)
    table = key.pivot(index="slide_id", columns="arm", values="grade")
    bands = list(CFG["bands"])
    pairs = {}
    for a, b in (("hot", "cold"), ("hot", "medium"), ("medium", "cold")):
        t = pd.DataFrame({a: table[a] > table[b], b: table[b] > table[a]})
        pairs[f"{a}_above_{b}"] = compare(t, a, b)
    inside = key.groupby("slide_id")[["heat", "white", "grade"]].transform(lambda v: v - v.mean())

    def follow(frame):
        return {k: round(float(spearmanr(frame[k], frame.grade).statistic), 3)
                for k in ("heat", "white")}  # fmt: skip

    thirds = pd.qcut(key.heat, 3, labels=["low", "middle", "high"])
    report = {
        "slides": len(table),
        "any_fat": {b: int((table[b] > 0).sum()) for b in bands},
        "much_fat": {b: int((table[b] == 2).sum()) for b in bands},
        "pairs": pairs,
        "rank_correlation_with_grade": {"all": follow(key), "within_slide": follow(inside)},
        "any_fat_by_heat_third_over_all_slides": {
            str(k): f"{int((g > 0).sum())} of {len(g)}"
            for k, g in key.grade.groupby(thirds, observed=True)},
        "answers": {"some": some, "much": much},
    }  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    cut(int(sys.argv[2])) if sys.argv[1] == "cut" else evaluate(*sys.argv[2:4])
