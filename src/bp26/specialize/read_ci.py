"""Error margins for the metadata readout: how well site, age group and sex are read from a slide
embedding, with a case-level bootstrap interval and the paired difference to a baseline.

    python -m bp26.specialize.read_ci --names virchow2 virchow2_lora_allcases [--draws 1000]

Each name is a folder outputs/specialize/embeddings/<name>_all_patches (slides.csv, mean.npy); the
first name is the baseline. The probe is the one of `probe.meta_probe` (lung, five folds), which
keeps no guess per slide. One line per name and target goes to outputs/specialize/read_ci.jsonl.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from bp26.specialize.probe import META, OUT, fit_linear, folds, standardise

TARGETS = META[:3]  # site, age group, sex


def guesses(row_of, emb, target):
    """Per test slide of the five lung folds: its case, the true class and the guessed class."""
    out = []
    for frame in folds("lung", "fivefold"):
        frame = frame[frame.slide_id.isin(row_of) & frame[target].notna()]
        sizes = frame[target].value_counts()
        frame = frame[frame[target].isin(sizes.index[sizes >= 20])]  # drop tiny classes
        code = frame[target].map({c: i for i, c in enumerate(sorted(frame[target].unique()))})
        parts = {s: frame[frame.split == s] for s in ("train", "val", "test")}
        x = {s: emb[[row_of[i] for i in p.slide_id]] for s, p in parts.items()}
        x["train"], x["val"], x["test"] = standardise(x["train"], x["val"], x["test"])
        w, b = fit_linear(x["train"], code[parts["train"].index].to_numpy(), None, 0.1, True)
        test = parts["test"]
        out.append(
            pd.DataFrame(
                {
                    "slide_id": test.slide_id.to_numpy(),
                    "case_id": test.case_id.to_numpy(),
                    "truth": code[test.index].to_numpy(),
                    "guess": np.asarray((x["test"] @ w + b).argmax(1)),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True, help="the first is the baseline")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    for target in TARGETS:
        table = None
        for name in args.names:
            folder = OUT / "embeddings" / f"{name}_all_patches"
            ids = pd.read_csv(folder / "slides.csv").slide_id
            emb = np.load(folder / "mean.npy").astype(np.float32)
            g = guesses({s: i for i, s in enumerate(ids)}, emb, target)
            g = g.rename(columns={"guess": name})
            table = g if table is None else table.merge(g[["slide_id", name]], on="slide_id")
        truth = table.truth.to_numpy()
        rows_of = [np.flatnonzero(table.case_id.to_numpy() == c) for c in table.case_id.unique()]
        drawn = np.empty((args.draws, len(args.names)))
        for d in range(args.draws):  # the same cases for every model: the differences are paired
            rows = np.concatenate([rows_of[c] for c in rng.integers(0, len(rows_of), len(rows_of))])
            for j, name in enumerate(args.names):
                drawn[d, j] = balanced_accuracy_score(truth[rows], table[name].to_numpy()[rows])
        for j, name in enumerate(args.names):
            low, high = np.percentile(drawn[:, j], [2.5, 97.5])
            line = {
                "name": name,
                "target": target,
                "value": round(float(balanced_accuracy_score(truth, table[name])), 4),
                "interval": [round(float(low), 4), round(float(high), 4)],
                "slides": len(table),
                "cases": len(rows_of),
            }
            if j:
                delta = drawn[:, j] - drawn[:, 0]
                low, high = np.percentile(delta, [2.5, 97.5])
                line["minus_" + args.names[0]] = [
                    round(float(delta.mean()), 4),
                    round(float(low), 4),
                    round(float(high), 4),
                ]
            with (OUT / "read_ci.jsonl").open("a") as handle:
                handle.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
