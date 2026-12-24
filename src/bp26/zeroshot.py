"""Can CONCH-Z find known findings from a text description alone, without training on CHAMPS?

`score` compares every CONCH v1.5 patch embedding with the text prompts and keeps one number per
slide and finding; `evaluate` compares these with the report-derived labels on last year's cohort.
"""

import json
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

CFG = tomllib.loads(Path("configs/zeroshot.toml").read_text())
OUT = Path(CFG["out_dir"])
CLASSES = [(organ, name) for organ, group in CFG["prompts"].items() for name in group]
RULES = ["mean", "top5pct", "top1pct", "top10", "max"]


def aggregate(sims: np.ndarray) -> np.ndarray:
    """(patches, classes) -> (rules, classes): the slide score under each rule in RULES."""
    ranked = -np.sort(-sims, axis=0)
    n = len(ranked)
    sizes = [n, max(1, round(0.05 * n)), max(1, round(0.01 * n)), min(10, n), 1]
    return np.stack([ranked[:k].mean(0) for k in sizes])


def slide_scores(features: np.ndarray, proj: np.ndarray | None, text: np.ndarray) -> np.ndarray:
    """(kinds, rules, classes); kinds are raw similarity and similarity minus the normal prompt."""
    x = features if proj is None else features @ proj
    sims = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ text.T
    normal = [CLASSES.index((organ, "normal")) for organ, _ in CLASSES]
    return np.stack([aggregate(sims), aggregate(sims - sims[:, normal])])


def score_file(path: str, proj: np.ndarray, text: np.ndarray) -> np.ndarray:
    """(projected or not, kinds, rules, classes) for one slide."""
    with h5py.File(path) as handle:
        features = handle["features"][:].astype(np.float32)
    return np.stack([slide_scores(features, p, text) for p in (proj, None)])


def load_text_side():
    """Projection matrix and one embedding per prompt class, from the released weights.

    Only the text tower and the image projection are loaded: the patch embeddings already exist."""
    import torch
    from safetensors import safe_open
    from torch.nn.functional import normalize

    folder = Path(CFG["model"]).expanduser()
    sys.path.insert(0, str(folder))
    from conch_tokenizer import ConchTokenizer
    from text_tower import ConchTextTower

    c = json.loads((folder / "config.json").read_text())
    tower = ConchTextTower(
        c["context_length"], c["vocab_size"], c["text_width"], c["text_heads"], c["text_layers"],
        c["mlp_ratio"], c["embed_dim"], c["pad_id"],
    )  # fmt: skip
    with safe_open(folder / "model.safetensors", "pt") as weights:
        state = {
            k.removeprefix("text."): weights.get_tensor(k)
            for k in weights.keys()  # noqa: SIM118
            if k.startswith("text.")
        }
        proj = weights.get_tensor("visual.proj_contrast").numpy()
    tower.load_state_dict(state)  # strict: fails on any missing or unexpected weight
    tower.eval()
    tokenizer = ConchTokenizer.from_pretrained(str(folder), context_length=c["context_length"])
    text = []
    with torch.inference_mode():
        for organ, name in CLASSES:
            prompts = [
                t.replace("CLASSNAME", s).replace("ORGAN", organ)
                for s in CFG["prompts"][organ][name]
                for t in CFG["templates"]
            ]
            emb = normalize(tower(tokenizer(prompts)[:, :-1]), dim=-1)
            text.append(normalize(emb.mean(0), dim=-1).numpy())
    return proj, np.stack(text)


def bag_paths(slide_ids) -> pd.Series:
    """Newest usable patch-embedding file per slide."""
    index = pd.read_csv(CFG["feature_index"], dtype=str, keep_default_na=False)
    index = index[index.encoder.eq(CFG["encoder"]) & index.refused.eq("")]
    index = index[index.slide_id.isin(set(slide_ids))].sort_values("timestamp")
    paths = index.drop_duplicates("slide_id", keep="last").set_index("slide_id").path
    return paths.map(lambda p: p if p.startswith("/") else f"{CFG['share']}/{p}")


def score(workers: int, limit: int | None = None) -> None:
    from bp26.specialize.probe import cohort_slides

    paths = bag_paths(cohort_slides().slide_id)[:limit]
    proj, text = load_text_side()
    work = partial(score_file, proj=proj, text=text)
    with ProcessPoolExecutor(workers) as pool:
        scores = np.stack(list(pool.map(work, paths, chunksize=16)))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "scores.npz", slide_id=paths.index.to_numpy(str), scores=scores, text=text)
    print(scores.shape, "finite:", bool(np.isfinite(scores).all()))


def stratified_auc(y, s, strata) -> float:
    """AUROC over pairs of slides from the same stratum only (pair-weighted)."""
    from sklearn.metrics import roc_auc_score

    total = weight = 0.0
    for _, i in pd.Series(range(len(y))).groupby(np.asarray(strata)):
        pos = y[i].sum()
        pairs = pos * (len(i) - pos)
        if pairs:
            total += pairs * roc_auc_score(y[i], s[i])
            weight += pairs
    return total / weight


def macro_interval(frame, scores, findings, column) -> tuple[float, float]:
    """95 % interval of the mean AUROC, resampling cases."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(CFG["seed"])
    rows = list(pd.Series(range(len(frame))).groupby(frame.case_id.to_numpy()).apply(np.array))
    draws = []
    for _ in range(CFG["n_boot"]):
        i = np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
        aucs = []
        for f in findings:
            k = i[frame[f"mask_{f}"].to_numpy()[i] == 1]
            aucs.append(roc_auc_score(frame[f"label_{f}"].to_numpy()[k], scores[k, column[f]]))
        draws.append(np.mean(aucs))
    return tuple(np.percentile(draws, [2.5, 97.5]).round(3).tolist())


def evaluate() -> dict:
    from sklearn.metrics import roc_auc_score

    from bp26.specialize.probe import CFG as EVAL
    from bp26.specialize.probe import folds

    data = np.load(OUT / "scores.npz")
    row = {s: i for i, s in enumerate(data["slide_id"])}
    main, report = RULES.index(CFG["primary"]), {}
    for organ, findings in EVAL["findings"].items():
        frame = folds(organ, "fivefold")[0]
        frame = frame[frame.slide_id.isin(row)].reset_index(drop=True)
        scores = data["scores"][[row[s] for s in frame.slide_id]]
        column = {f: CLASSES.index((organ, f)) for f in findings}

        def auc(values, finding, prompt, organ_frame=frame, cols=column):
            keep = organ_frame[f"mask_{finding}"].eq(1).to_numpy()
            y = organ_frame[f"label_{finding}"].to_numpy()[keep]
            return roc_auc_score(y, values[keep, cols[prompt]])

        def macro(values, names=findings, one=auc):
            return round(float(np.mean([one(values, f, f) for f in names])), 3)

        best = scores[:, 0, 1, main]
        within = {}
        for f in findings:
            keep = frame[f"mask_{f}"].eq(1).to_numpy()
            y, s = frame[f"label_{f}"].to_numpy()[keep], best[keep, column[f]]
            strata = frame.age_group.fillna("missing") + "|" + frame.site
            within[f] = round(stratified_auc(y, s, strata[keep]), 3)
        report[organ] = {
            "slides": len(frame),
            "cases": int(frame.case_id.nunique()),
            "macro": macro(best),
            "interval": macro_interval(frame, best, findings, column),
            "per_finding": {f: round(auc(best, f, f), 3) for f in findings},
            "same_age_and_site": within,
            "same_age_and_site_macro": round(float(np.mean(list(within.values()))), 3),
            "rows_finding_columns_prompt": {
                f: {p: round(auc(best, f, p), 3) for p in findings} for f in findings
            },
            "other_rules": {
                f"{kind}_{rule}": macro(scores[:, 0, k, r])
                for k, kind in enumerate(["raw", "minus_normal"])
                for r, rule in enumerate(RULES)
            },
            "without_projection": macro(scores[:, 1, 1, main]),
        }
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        evaluate()
