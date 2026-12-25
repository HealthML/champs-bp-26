"""Is the "fatty liver" map colder on slides without documented fat, and hotter with more fat?"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bp26.fine_check import CFG as FINE
from bp26.fine_check import EXTRA, WORDS, chosen_slides
from bp26.heatmap import CFG as HEAT_CFG

CFG = HEAT_CFG["fat_or_not"]
OUT = Path(CFG["out_dir"])


def slide_scores(value: np.ndarray) -> dict[str, float]:
    """One slide from the heat of its allowed areas; `top` is the main score."""
    ranked = np.sort(value)[::-1]
    k = max(1, round(CFG["top_share"] * len(ranked)))
    return {"top": ranked[:k].mean(), "median": np.median(ranked), "hottest": ranked[0]}


def interval(y, s, rng) -> list[float]:
    from sklearn.metrics import roc_auc_score

    yes, no = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = []
    for _ in range(HEAT_CFG["n_boot"]):
        i = np.concatenate([rng.choice(yes, len(yes)), rng.choice(no, len(no))])
        draws.append(roc_auc_score(y[i], s[i]))
    return [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])]


def main() -> None:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from bp26.grey_check import slide_signals
    from bp26.heatmap import load_model
    from bp26.specialize.probe import CFG as EVAL
    from bp26.zeroshot import load_text_side, stratified_auc

    proj, text = load_text_side()[0], load_model(EXTRA)[1].numpy()
    fat, normal = WORDS.index("fat"), WORDS.index("normal")
    rows = []
    for group in ("fatty", "clear"):
        for s in chosen_slides(group).itertuples():
            row = {"slide_id": s.slide_id, "fat": int(group == "fatty"), "site": s.site,
                   "lab": s.slide_source, "age": s.age_group}  # fmt: skip
            path = Path(FINE["out_dir"]) / "scores" / f"{s.slide_id}.npz"
            if path.exists() and len(np.load(path)["spots"]):
                heat = np.load(path)["heat"]
                allowed = slide_signals(s, text, proj)[0]["adipose_over_fat"] < 0
                row["areas"] = int(allowed.sum())
                if row["areas"] >= CFG["min_areas"]:
                    row |= slide_scores((heat[:, fat] - heat[:, normal])[allowed])
            rows.append(row)
    table = pd.DataFrame(rows)
    fold = Path(EVAL["artifacts"]) / "folds/fold_csvs" / f"liver_{EVAL['variant']}_fivefold"
    graded = pd.read_csv(fold / "fold_0.csv", usecols=["slide_id", "severity_class_steatosis"])
    table = table.merge(graded, on="slide_id", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "slides.csv", index=False)

    used = table[table.top.notna()].reset_index(drop=True)
    y, rng = used.fat.to_numpy(), np.random.default_rng(CFG["seed"])
    top = used.top.to_numpy()
    known = used[used.fat.eq(0) | used.severity_class_steatosis.ge(1)]
    grade = known.severity_class_steatosis.where(known.fat.eq(1), 0)
    with_fat = known.fat.eq(1)
    report = {
        "slides": used.groupby("fat").size().to_dict(),
        "dropped": table[table.top.isna()].groupby("fat").size().to_dict(),
        "auc": {k: round(roc_auc_score(y, used[k]), 3) for k in ("top", "median", "hottest")},
        "auc_top_interval": interval(y, top, rng),
        "auc_top_within_same": {
            k: round(stratified_auc(y, top, used[k].fillna("missing")), 3)
            for k in ("site", "lab", "age")
        },
        "by_grade": {
            name: {"slides": len(g), "median_top": round(float(g.top.median()), 3)}
            for name, g in known.groupby(grade.map({0: "none"} | {
                int(k): v for k, v in CFG["severity"].items()}))
        },
        "rank_correlation_with_grade": {
            "all": round(float(spearmanr(known.top, grade).statistic), 3),
            "only_slides_with_fat": [round(float(v), 4) for v in spearmanr(
                known.top[with_fat], grade[with_fat])],
        },
    }  # fmt: skip
    report["holds"] = bool(
        report["auc_top_interval"][0] > 0.5
        and min(report["auc_top_within_same"].values()) >= CFG["within_at_least"]
    )
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
