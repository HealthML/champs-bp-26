"""Matplotlib look that matches the HPI Beamer theme: brand colours, DejaVu Sans, true size.

Figures are drawn at the size they have on the slide (33.867 cm x 19.05 cm, 18 pt body text),
so a 16 pt label here is a 16 pt label there. Include them without scaling.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RED = "#B1063A"
ORANGE = "#DD6108"
YELLOW = "#F6A800"
BLUE = "#007A9E"
GRAY = "#5A6065"
MID_GRAY = "#ABAFB2"
LIGHT_GRAY = "#DDDFE0"
CM = 1 / 2.54

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 16,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "text.color": GRAY,
        "axes.labelcolor": GRAY,
        "axes.edgecolor": MID_GRAY,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "savefig.transparent": True,
        "figure.dpi": 200,
    }
)


def figure(width_cm, height_cm, layout="compressed", **grid):
    """A figure of the given size in centimetres; `grid` goes to `plt.subplots`.

    The default layout keeps titles and labels inside the canvas, also for equal-aspect axes.
    Pass `layout=None` to place the axes by hand.
    """
    return plt.subplots(figsize=(width_cm * CM, height_cm * CM), layout=layout, **grid)


def save(fig, folder, name):
    """Write `<folder>/<name>.pdf` at the exact figure size and close the figure."""
    target = Path(folder) / f"{name}.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300)
    plt.close(fig)
    return target


def bare(axis):
    """Remove ticks and frame, for image panels."""
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
