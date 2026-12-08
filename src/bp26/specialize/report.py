"""Print every recorded run next to the baseline, with paired bootstrap intervals on request."""

import sys

import pandas as pd

from bp26.specialize.probe import OUT, compare

BASE = "virchow2_mean_frozen"

if __name__ == "__main__":
    runs = pd.read_json(OUT / "results.jsonl", lines=True).drop_duplicates("name", keep="last")
    cols = ["lung_fivefold", "liver_fivefold", "lung_loso_nested", "liver_loso_nested"]
    cols += ["read_site", "read_age_group", "read_sex", "dim"]
    print(runs.set_index("name")[[c for c in cols if c in runs]].round(3).to_string())
    for name in sys.argv[1:]:
        base = sys.argv[1] if name.endswith("fold0") else BASE
        if name != base:
            print(
                name,
                "minus",
                base,
                {d: compare(name, base, d) for d in ("fivefold", "loso_nested")},
            )
