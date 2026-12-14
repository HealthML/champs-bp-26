"""Headless comparison of linear probes on the same eligible slides."""

from pathlib import Path
from textwrap import fill

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure


def _page(scores, spread, path):
    rows, cols = scores.shape
    fig = Figure(figsize=(5 + 1.8 * cols, 2.6 + 0.53 * rows), layout="constrained")
    ax = fig.subplots()
    cmap = LinearSegmentedColormap.from_list("gain", ["#B1063A", "#F5F6F7", "#005371"])
    gain = scores.to_numpy() - scores.index.get_level_values("chance").to_numpy()[:, None]
    image = ax.imshow(gain, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -0.5, 1))
    ax.set_xticks(
        range(cols),
        [f"{fill(enc, 18)}\n{source}\n{pool}" for enc, source, pool in scores.columns],
    )
    ax.set_yticks(
        range(rows),
        [
            f"{target.replace('_', ' ')} · {scope}\n{cases:,} cases · chance {chance:.3f}"
            for target, scope, cases, chance in scores.index
        ],
    )
    ax.tick_params(
        top=False, bottom=False, left=False, labeltop=True, labelbottom=False, labelsize=9
    )
    ax.set_title("Balanced accuracy   ·   fold mean ± SD", pad=14, fontweight="bold")
    for i, j in zip(*scores.notna().to_numpy().nonzero(), strict=True):
        ax.text(
            j,
            i,
            f"{scores.iat[i, j]:.3f} ± {spread.iat[i, j]:.3f}",
            ha="center",
            va="center",
            fontsize=9,
            color="#17222B" if -0.33 <= gain[i, j] <= 0.57 else "white",
        )
    fig.colorbar(image, ax=ax, orientation="horizontal", label="Balanced accuracy minus chance")
    fig.savefig(path, dpi=180)


def plot_comparison(summary: pd.DataFrame, out: Path) -> None:
    """Keep global results and restricted cohorts separate. Paginate large grids."""
    for global_scope, data in summary.groupby(summary.scope.eq("global")):
        stem = "comparison" if global_scope else "controls"
        grid = data.pivot(
            index=["target", "scope", "cases", "chance"],
            columns=["encoder", "provenance", "pooling"],
            values=["balanced_accuracy", "fold_sd"],
        )
        scores = grid["balanced_accuracy"]
        page = 0
        for i in range(0, len(scores), 20):
            for j in range(0, len(scores.columns), 10):
                block = scores.iloc[i : i + 20, j : j + 10]
                page += 1
                name = stem if page == 1 else f"{stem}_{page}"
                _page(block, grid["fold_sd"].reindex_like(block), out / f"{name}.png")
