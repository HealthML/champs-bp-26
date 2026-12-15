"""Average the test scores of several recorded runs; each member is rescored on the shared rows."""

import sys
from functools import reduce

import pandas as pd

from bp26.specialize.probe import OUT, record

KEY = ["organ", "design", "fold", "slide_id", "case_id", "finding", "y", "keep"]

if __name__ == "__main__":
    names = sys.argv[1:]
    runs = [
        pd.read_parquet(OUT / "preds" / f"{n}.parquet")[[*KEY, "score"]].rename(
            columns={"score": n}
        )
        for n in names
    ]
    both = reduce(lambda a, b: a.merge(b, on=KEY), runs)
    tag = "+".join(names)
    for name in names:
        member = both.rename(columns={name: "score"})
        record(f"{name}_on[{tag}]", member[[*KEY, "score"]], {"name": f"{name}_on[{tag}]"})
    both["score"] = both[names].mean(axis=1)
    record(f"ensemble[{tag}]", both[[*KEY, "score"]], {"name": f"ensemble[{tag}]"})
