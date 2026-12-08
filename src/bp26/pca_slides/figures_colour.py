"""Two-dimensional figures: every dot is one image patch, described by its average red and blue."""

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Ellipse

from bp26.pca_slides import data, pca
from bp26.pca_slides.style import (
    BLUE,
    GRAY,
    LIGHT_GRAY,
    MID_GRAY,
    ORANGE,
    RED,
    bare,
    figure,
    save,
)

LIMITS = {"red": (75, 258), "blue": (60, 243)}
HALO = [patheffects.withStroke(linewidth=3.5, foreground="white")]


def patch_points(patches, slide):
    """Average red and blue of the first patch of every slide, and those patches' indices."""
    first = np.array([np.flatnonzero(slide == index)[0] for index in np.unique(slide)])
    means = patches[first].reshape(len(first), -1, 3).mean(axis=1)
    return means[:, [0, 2]], first


def fit(points):
    """Mean, eigenvalues and eigenvectors; b1 points to 'paler', b2 to 'more red than blue'."""
    mean, values, basis = pca.fit(points)
    basis[0] *= np.sign(basis[0].sum())
    basis[1] *= np.sign(basis[1, 0])
    return mean, values, basis


def frame(axis):
    """Equal-scale axes over the colour range."""
    axis.set_xlim(*LIMITS["red"])
    axis.set_ylim(*LIMITS["blue"])
    axis.set_aspect("equal")
    axis.set_xticks([100, 150, 200, 250])
    axis.set_yticks([100, 150, 200])
    axis.set_xlabel("average red")
    axis.set_ylabel("average blue")


def dots(axis, points, faint=False, size=16):
    colour, alpha = (MID_GRAY, 0.45) if faint else (BLUE, 0.75)
    axis.scatter(*points.T, s=size, color=colour, alpha=alpha, linewidths=0, zorder=2)


def line(axis, mean, direction, colour=RED, reach=130):
    ends = np.stack([mean - reach * direction, mean + reach * direction])
    axis.plot(*ends.T, color=colour, linewidth=2, zorder=3, solid_capstyle="round")


def project(points, mean, direction):
    return mean + np.outer((points - mean) @ direction, direction)


def shadows(axis, points, mean, direction, size=16):
    """The points' projections onto a line."""
    axis.scatter(
        *project(points, mean, direction).T,
        s=size,
        color=ORANGE,
        alpha=0.85,
        linewidths=0,
        zorder=4,
    )


def cloud(points, folder):
    """Two coordinates per patch, and the same patches described by one coordinate on a line."""
    mean, _, basis = fit(points)
    fig, axes = figure(20.6, 10.6, ncols=2)
    dots(axes[0], points)
    axes[0].set_title("two numbers per patch", pad=10)
    dots(axes[1], points, faint=True)
    line(axes[1], mean, basis[0])
    shadows(axes[1], points, mean, basis[0])
    axes[1].set_title("one number per patch", pad=10)
    for axis in axes:
        frame(axis)
    axes[1].set_ylabel("")
    return save(fig, folder, "cloud")


def covariance(points, folder):
    """Mean, spread along each axis and the covariance ellipse."""
    mean, values, basis = fit(points)
    spread = points.std(axis=0)
    fig, axis = figure(12, 11.3)
    dots(axis, points, size=20)
    angle = np.degrees(np.arctan2(basis[0, 1], basis[0, 0]))
    width, height = 4 * np.sqrt(values)
    axis.add_patch(
        Ellipse(mean, width, height, angle=angle, fill=False, edgecolor=RED, linewidth=2, zorder=3)
    )
    axis.scatter(*mean, marker="+", s=260, color="white", linewidths=5.5, zorder=5)
    axis.scatter(*mean, marker="+", s=220, color=GRAY, linewidths=2.5, zorder=6)
    axis.annotate(
        r"mean $\mu$",
        mean,
        xytext=(mean[0] - 62, mean[1] + 52),
        ha="center",
        fontsize=16,
        zorder=7,
        arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 1.2, "shrinkB": 7},
    )
    arrow = {"arrowstyle": "<->", "color": GRAY, "linewidth": 1.6, "shrinkA": 0, "shrinkB": 0}
    low_x, low_y = LIMITS["red"][0] + 14, LIMITS["blue"][0] + 12
    axis.annotate("", (mean[0] - spread[0], low_y), (mean[0] + spread[0], low_y), arrowprops=arrow)
    axis.annotate("", (low_x, mean[1] - spread[1]), (low_x, mean[1] + spread[1]), arrowprops=arrow)
    axis.text(mean[0], low_y + 5, "spread of red", ha="center", va="bottom", fontsize=14)
    axis.text(low_x + 6, mean[1], "spread\nof blue", ha="left", va="center", fontsize=14)
    frame(axis)
    return save(fig, folder, "covariance")


def directions(points, folder):
    """Project onto three directions; the spread that survives is largest along b1."""
    mean, values, basis = fit(points)
    matrix = np.cov(points.T, bias=True)
    fig, axes = figure(28.5, 9.2, ncols=3)
    candidates = [basis[1], np.array([1.0, 0.0]), basis[0]]
    for number, (axis, direction) in enumerate(zip(axes, candidates, strict=True)):
        kept = direction @ matrix @ direction / values.sum()
        best = number == len(candidates) - 1
        dots(axis, points, faint=True)
        line(axis, mean, direction, colour=RED if best else GRAY)
        shadows(axis, points, mean, direction)
        axis.set_title(
            f"spread kept: {kept:.0%}",
            fontsize=17,
            pad=10,
            color=RED if best else GRAY,
            fontweight="bold" if best else "normal",
        )
        frame(axis)
    for axis in axes[1:]:
        axis.set_ylabel("")
    return save(fig, folder, "directions")


def triangle(folder):
    """Schematic: distance to the mean splits into a kept part and a lost part (Pythagoras)."""
    fig, axis = figure(12.6, 9.2, layout=None)
    tilt = 0.42
    direction = np.array([np.cos(tilt), np.sin(tilt)])
    normal = np.array([-direction[1], direction[0]])
    foot = 6.2 * direction
    point = foot + 3.3 * normal
    axis.plot(*np.stack([-1.2 * direction, 9.3 * direction]).T, color=RED, linewidth=2)
    axis.plot(*np.stack([[0, 0], point]).T, color=GRAY, linewidth=2.5)
    axis.plot(*np.stack([[0, 0], foot]).T, color=ORANGE, linewidth=5, solid_capstyle="butt")
    axis.plot(*np.stack([foot, point]).T, color=BLUE, linewidth=2.5, linestyle=(0, (4, 2)))
    corner = 0.45
    square = [foot - corner * direction, foot - corner * direction + corner * normal]
    square.append(foot + corner * normal)
    axis.plot(*np.stack(square).T, color=GRAY, linewidth=1)
    axis.scatter(0, 0, marker="+", s=260, color=GRAY, linewidths=2.5, zorder=5)
    axis.scatter(*point, s=90, color=BLUE, zorder=5)
    axis.scatter(*foot, s=90, color=ORANGE, zorder=5)
    axis.text(-0.25, -0.75, r"mean $\mu$", ha="center", va="top", fontsize=16)
    axis.text(*(point + [0.1, 0.45]), "patch $x$", ha="center", va="bottom", fontsize=16)
    axis.text(*(foot + [0.45, -0.75]), r"$\tilde{x}$", color=ORANGE, ha="center", fontsize=18)
    axis.text(
        *(3.1 * direction - 0.75 * normal),
        "kept: $z$",
        color=ORANGE,
        ha="center",
        va="top",
        fontsize=17,
        rotation=np.degrees(tilt),
        rotation_mode="anchor",
    )
    axis.text(*(foot + 1.65 * normal + [0.3, 0]), "lost", color=BLUE, ha="left", fontsize=17)
    axis.text(
        *(0.5 * point + 0.55 * normal - 0.3 * direction),
        "distance to the mean",
        ha="center",
        va="bottom",
        fontsize=16,
        rotation=np.degrees(np.arctan2(point[1], point[0])),
        rotation_mode="anchor",
    )
    axis.text(*(9.3 * direction + [0.15, 0.1]), "$b$", color=RED, fontsize=19, va="center")
    axis.set_xlim(-1.6, 9.6)
    axis.set_ylim(-1.5, 6.9)
    axis.set_aspect("equal")
    bare(axis)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return save(fig, folder, "triangle")


def residuals(points, folder):
    """The best line and the part of every patch it loses."""
    mean, _, basis = fit(points)
    feet = project(points, mean, basis[0])
    fig, axis = figure(10, 9.2)
    for point, foot in zip(points, feet, strict=True):
        axis.plot(*np.stack([point, foot]).T, color=BLUE, linewidth=0.9, alpha=0.6, zorder=2)
    dots(axis, points, size=12)
    line(axis, mean, basis[0])
    frame(axis)
    return save(fig, folder, "residuals")


def steps(points, folder):
    """The four steps of PCA on the patch colours, one panel per step."""
    mean, values, basis = fit(points)
    centred = points - mean
    reach, offset = 96, np.array([30.0, 24.0])
    width, height, side = 31.3, 10.5, 7.0
    fig, _ = figure(width, height, layout=None)
    fig.clf()
    lefts = [index * width / 4 + 0.3 for index in range(4)]
    axes = [
        fig.add_axes([left / width, 2.45 / height, side / width, side / height]) for left in lefts
    ]
    titles = ["Centre", "Covariance", "Eigenvectors", "Project"]
    captions = [
        "Subtract the mean\n" + r"$x_n \leftarrow x_n - \mu$",
        "Measure the joint spread\n" + r"$S = \frac{1}{N}\sum_n\, x_n x_n^{\top}$",
        "Find the axes of the cloud\n" + r"$S\,b_m = \lambda_m\, b_m$",
        "Keep the $M$ longest axes\n" + r"$z_n = [\,b_1 \cdots\, b_M]^{\top} x_n$",
    ]
    for left, caption in zip(lefts, captions, strict=True):
        text, formula = caption.split("\n")
        fig.text(left / width, 1.75 / height, text, va="center")
        fig.text(left / width, 0.62 / height, formula, va="center", fontsize=17)
    for number, (axis, title) in enumerate(zip(axes, titles, strict=True), start=1):
        axis.axhline(0, color=LIGHT_GRAY, linewidth=1.2, zorder=1)
        axis.axvline(0, color=LIGHT_GRAY, linewidth=1.2, zorder=1)
        axis.set_xlim(-reach, reach)
        axis.set_ylim(-reach, reach)
        axis.set_aspect("equal")
        bare(axis)
        axis.set_title(
            f"{number}   {title}", fontsize=18, pad=8, loc="left", fontweight="bold", color=RED
        )
    axes[0].scatter(*(centred + offset).T, s=9, color=MID_GRAY, alpha=0.55, linewidths=0, zorder=2)
    arrow = {"arrowstyle": "-|>", "color": GRAY, "linewidth": 2, "shrinkA": 0, "shrinkB": 2}
    axes[0].annotate("", (0, 0), offset, arrowprops=arrow, zorder=5)
    for axis in axes[:3]:
        dots(axis, centred, size=9)
    angle = np.degrees(np.arctan2(basis[0, 1], basis[0, 0]))
    width, height = 4 * np.sqrt(values)
    for axis in axes[1:3]:
        axis.add_patch(
            Ellipse((0, 0), width, height, angle=angle, fill=False, edgecolor=RED, linewidth=1.8)
        )
    for vector, value, name in zip(basis, values, ["$b_1$", "$b_2$"], strict=True):
        tip = 2 * np.sqrt(value) * vector
        axes[2].annotate("", tip, (0, 0), arrowprops={**arrow, "linewidth": 2.4}, zorder=5)
        label = axes[2].text(*(tip + 13 * vector), name, fontsize=16, ha="center", va="center")
        label.set_path_effects(HALO)
    dots(axes[3], centred, faint=True, size=9)
    line(axes[3], np.zeros(2), basis[0], reach=reach * 1.25)
    shadows(axes[3], centred, np.zeros(2), basis[0], size=11)
    return save(fig, folder, "steps")


def spread_along(codes, component, count):
    """Indices of `count` points spaced along one component and close to zero on the other."""
    chosen = []
    for target in np.quantile(codes[:, component], np.linspace(0.02, 0.98, count)):
        nearest = np.argsort(np.abs(codes[:, component] - target))[:8]
        chosen.append(nearest[np.argmin(np.abs(codes[nearest, 1 - component]))])
    return chosen


def new_axes(axis, points):
    """The cloud with its two new axes: z1 along b1, z2 along b2, and the spread each keeps."""
    mean, values, basis = fit(points)
    dots(axis, points, faint=True)
    share = values / values.sum()
    styles = [(basis[0], RED, 80, "$z_1$", (5, 3)), (basis[1], ORANGE, 46, "$z_2$", (5, -14))]
    for row, ((direction, colour, reach, name, shift), kept) in enumerate(
        zip(styles, share, strict=True)
    ):
        arrow = {"arrowstyle": "-|>", "color": colour, "linewidth": 2.6, "shrinkA": 0, "shrinkB": 0}
        axis.annotate("", mean + reach * direction, mean - reach * direction, arrowprops=arrow)
        axis.annotate(
            name,
            mean + reach * direction,
            xytext=shift,
            textcoords="offset points",
            color=colour,
            fontsize=18,
        )
        axis.text(
            0.97,
            0.19 - 0.1 * row,
            f"{name} keeps {kept:.0%}",
            color=colour,
            transform=axis.transAxes,
            ha="right",
        )
    frame(axis)


def meaning(points, first, sample, slide, coords, folder, count=6):
    """The cloud with its new axes, and patches sorted along each: what z1 and z2 mean."""
    mean, _, basis = fit(points)
    codes = pca.codes(points, mean, basis)
    width, height, side, gap = 31.3, 8.9, 3.3, 0.14
    fig, _ = figure(width, height, layout=None)
    fig.clf()
    new_axes(fig.add_axes([2.0 / width, 1.55 / height, 6.9 / width, 6.9 / height]), points)
    left = width - count * side - (count - 1) * gap
    rows = [(RED, "sorted by $z_1$:  dark → pale"), (ORANGE, "sorted by $z_2$:  purple → pink")]
    for component, (colour, caption) in enumerate(rows):
        bottom = height - (component + 1) * (side + 1.05)
        fig.text(left / width, (bottom + side + 0.42) / height, caption, color=colour, va="center")
        for position, index in enumerate(spread_along(codes, component, count)):
            box = [(left + position * (side + gap)) / width, bottom / height]
            axis = fig.add_axes([*box, side / width, side / height])
            patch = first[index]
            axis.imshow(data.sharp_patch(sample.iloc[slide[patch]], coords[patch]))
            bare(axis)
    return save(fig, folder, "meaning")


def turning(points, folder):
    """Spread kept by every direction b: the curve peaks at b1 and bottoms out at b2."""
    mean, values, basis = fit(points)
    matrix = np.cov(points.T, bias=True)
    angles = np.linspace(0, 180, 361)
    unit = np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], axis=1)
    kept = 100 * np.einsum("ij,jk,ik->i", unit, matrix, unit) / values.sum()
    fig, axis = figure(14.2, 10.2)
    axis.plot(angles, kept, color=BLUE, linewidth=2.4)
    marks = [
        (basis[0], "$b_1$", RED, (0, -36)),
        (np.array([1.0, 0.0]), "red axis", GRAY, (12, -20)),
        (basis[1], "$b_2$", GRAY, (0, 24)),
    ]
    for direction, name, colour, offset in marks:
        angle = np.degrees(np.arctan2(direction[1], direction[0])) % 180
        share = 100 * direction @ matrix @ direction / values.sum()
        axis.scatter(angle, share, s=70, color=colour, zorder=4, clip_on=False)
        axis.annotate(
            f"{name}: {share:.0f} %",
            (angle, share),
            xytext=offset,
            textcoords="offset points",
            color=colour,
            ha="center" if offset[0] == 0 else "left",
        )
    axis.set_xlim(0, 180)
    axis.set_ylim(0, 100)
    axis.set_xticks([0, 45, 90, 135, 180])
    axis.set_xlabel("direction $b$: angle to the red axis (degrees)")
    axis.set_ylabel("spread kept (%)")
    return save(fig, folder, "turning")


def exercise(folder, solved=False):
    """The four points of the hand exercise; with `solved`, also mean, axis and projections."""
    points = np.array([[1, 3], [3, 1], [5, 7], [7, 5]], dtype=float)
    mean, _, basis = pca.fit(points)
    direction = basis[0] * np.sign(basis[0].sum())
    fig, axis = figure(11.6, 11.4)
    axis.set_xlim(0, 8.4)
    axis.set_ylim(0, 8.4)
    axis.set_aspect("equal")
    axis.set_xticks(range(0, 9, 2))
    axis.set_yticks(range(0, 9, 2))
    axis.set_xticks(range(9), minor=True)
    axis.set_yticks(range(9), minor=True)
    axis.grid(which="both", color=LIGHT_GRAY, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_xlabel("feature 1")
    axis.set_ylabel("feature 2")
    if solved:
        feet = project(points, mean, direction)
        line(axis, mean, direction, reach=5.6)
        for point, foot in zip(points, feet, strict=True):
            axis.plot(*np.stack([point, foot]).T, color=BLUE, linewidth=1.8, linestyle=(0, (3, 2)))
        axis.scatter(*feet.T, s=110, color=ORANGE, zorder=5)
        axis.scatter(*mean, marker="+", s=300, color=GRAY, linewidths=3, zorder=6)
        axis.text(mean[0] + 0.25, mean[1] - 0.55, r"$\mu$", fontsize=18)
        axis.text(7.9, 6.9, "$b_1$", fontsize=18, color=RED, ha="center")
    axis.scatter(*points.T, s=130, color=BLUE, zorder=7)
    return save(fig, folder, "exercise-solved" if solved else "exercise")


def numbers(points):
    """Values quoted on the slides."""
    mean, values, basis = fit(points)
    matrix = np.cov(points.T, bias=True)
    return {
        "PatchCount": f"{len(points)}",
        "MeanRed": f"{mean[0]:.0f}",
        "MeanBlue": f"{mean[1]:.0f}",
        "VarRed": f"{matrix[0, 0]:.0f}",
        "VarBlue": f"{matrix[1, 1]:.0f}",
        "CovRedBlue": f"{matrix[0, 1]:.0f}",
        "EigOne": f"{values[0]:,.0f}".replace(",", "{,}"),
        "EigTwo": f"{values[1]:.0f}",
        "TotalVar": f"{values.sum():,.0f}".replace(",", "{,}"),
        "KeptOne": f"{100 * values[0] / values.sum():.0f}",
        "LostOne": f"{100 * values[1] / values.sum():.0f}",
        "BOneRed": f"{basis[0, 0]:.2f}",
        "BOneBlue": f"{basis[0, 1]:.2f}",
    }
