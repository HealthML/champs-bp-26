"""High-dimensional figures: PCA on patch pixels and on one slide's foundation-model features."""

from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image
from sklearn.cluster import KMeans

from bp26.pca_slides import data, pca
from bp26.pca_slides.style import BLUE, GRAY, LIGHT_GRAY, ORANGE, RED, bare, figure, save

DIVERGING = LinearSegmentedColormap.from_list("hpi", [BLUE, "white", ORANGE])


def pixel_pca(patches, held_out, config):
    """PCA of the training patches as pixel vectors in [0, 1] (cached): mean, eigenvalues, basis."""
    target = Path(config["cache"]) / "patch-pca.npz"
    if target.exists():
        with np.load(target) as saved:
            return saved["mean"], saved["values"], saved["basis"]
    vectors = patches[~held_out].reshape((~held_out).sum(), -1) / 255
    mean, values, basis = pca.fit(vectors)
    basis = basis[: max(config["components"])]
    np.savez_compressed(target, mean=mean, values=values, basis=basis)
    return mean, values, basis


def as_image(vector, shape):
    return np.clip(vector, 0, 1).reshape(shape)


def component_image(vector, shape):
    """A principal component as an image: mid-grey is zero, the sign is chosen to look bright."""
    vector = vector * np.sign(vector.sum())
    return (0.5 + 0.5 * vector / np.abs(vector).max()).reshape(shape)


def gallery(patches, slide, sample, held_out, pca_result, folder):
    """One training patch per site, and the mean and first principal components as images."""
    mean, _, basis = pca_result
    shape = patches.shape[1:]
    sites = sample.site.to_numpy()[slide]
    examples = [np.flatnonzero(~held_out & (sites == site))[0] for site in np.unique(sites)]
    count = len(examples)
    fig, axes = figure(31.3, 8.7, layout=None, nrows=2, ncols=count)
    for axis, index in zip(axes[0], examples, strict=True):
        axis.imshow(patches[index], interpolation="nearest")
    axes[1, 0].imshow(as_image(mean, shape), interpolation="nearest")
    axes[1, 0].set_title("mean", fontsize=14, pad=5)
    for number, axis in enumerate(axes[1, 1:], start=1):
        axis.imshow(component_image(basis[number - 1], shape), interpolation="nearest")
        axis.set_title(f"$b_{{{number}}}$", fontsize=16, pad=5)
    for axis in axes.flat:
        bare(axis)
    fig.subplots_adjust(left=0.135, right=1, top=1, bottom=0, wspace=0.05, hspace=0.24)
    fig.text(0, 0.77, "patches", fontsize=16, va="center")
    fig.text(0, 0.69, f"{shape[0]} × {shape[1]} pixels", fontsize=13, va="center")
    fig.text(0, 0.25, "principal", fontsize=16, va="center")
    fig.text(0, 0.17, "components", fontsize=16, va="center")
    return save(fig, folder, "gallery")


def spectrum(pca_result, config, folder):
    """Book example 10.2 on our patches: sorted eigenvalues, and the variance they capture."""
    _, values, _ = pca_result
    shown, most = config["eigenvalues_shown"], max(config["components"])
    captured = 100 * np.cumsum(values) / values.sum()
    fig, axes = figure(30.5, 9.8, ncols=2)
    axes[0].plot(np.arange(1, shown + 1), values[:shown], color=BLUE, linewidth=2.2)
    axes[0].set_yscale("log")
    axes[0].set_xlim(0, shown)
    axes[0].set_xlabel("index of the eigenvalue")
    axes[0].set_ylabel("eigenvalue (log scale)")
    axes[0].set_title("one huge eigenvalue, then a long tail", pad=12)
    axes[0].grid(axis="y", color=LIGHT_GRAY, linewidth=0.8)
    needed = int(np.searchsorted(captured, 90) + 1)
    reach = max(most, -(-needed // 200) * 200)
    axes[1].plot(np.arange(1, reach + 1), captured[:reach], color=RED, linewidth=2.2)
    axes[1].set_xlim(0, reach)
    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("number of principal components")
    axes[1].set_ylabel("spread kept (%)")
    axes[1].set_title("spread kept by the first components", pad=12)
    marks = [(1, captured[0], "1 component"), (needed, 90, f"{needed:,} components")]
    for count, share, label in marks:
        axes[1].plot([count, count, 0], [0, share, share], color=GRAY, linewidth=1, linestyle=":")
        axes[1].scatter(count, share, s=50, color=RED, zorder=4, clip_on=False)
        axes[1].annotate(
            f"{label}: {share:.0f} %",
            (count, share),
            xytext=(12, -20),
            textcoords="offset points",
            fontsize=15,
        )
    fig.get_layout_engine().set(wspace=0.08)
    return save(fig, folder, "spectrum")


def reconstruction(patches, slide, held_out, pca_result, config, folder, count=3):
    """Book example 10.4 on our patches: held-out patches rebuilt from 1 ... 1000 components."""
    mean, _, basis = pca_result
    shape = patches.shape[1:]
    rng = np.random.default_rng(config["seed"] + 1)
    slides = rng.choice(np.unique(slide[held_out]), count, replace=False)
    examples = [np.flatnonzero(slide == index)[config["reconstruction_patch"]] for index in slides]
    vectors = patches[examples].reshape(count, -1) / 255
    sizes = config["components"]
    fig, axes = figure(18.4, 12.5, layout=None, nrows=count, ncols=len(sizes) + 1)
    for row in range(count):
        axes[row, 0].imshow(patches[examples[row]], interpolation="nearest")
        for column, size in enumerate(sizes, start=1):
            rebuilt = pca.reconstruct(vectors[row : row + 1], mean, basis[:size])[0]
            axes[row, column].imshow(as_image(rebuilt, shape), interpolation="nearest")
    titles = [f"all {vectors.shape[1]:,}", *[f"{size:,}" for size in sizes]]
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=16, pad=7)
    for axis in axes.flat:
        bare(axis)
    fig.subplots_adjust(left=0, right=1, top=0.86, bottom=0, wspace=0.05, hspace=0.05)
    fig.text(0, 0.965, "numbers kept per patch", va="center", color=RED, fontweight="bold")
    return save(fig, folder, "reconstruction")


def tissue_crop(cells, shape, margin=3):
    """Bounding box of the tissue on the patch grid: (left, top, right, bottom)."""
    low = np.maximum(cells.min(axis=0) - margin, 0)
    high = np.minimum(cells.max(axis=0) + margin + 1, [shape[1], shape[0]])
    return low[0], low[1], high[0], high[1]


def thumbnail_crop(row, config, box, shape):
    """The same box cut from the slide thumbnail."""
    image = Image.open(data.thumbnail(row, config))
    scale_x, scale_y = image.width / shape[1], image.height / shape[0]
    left, top, right, bottom = box
    return image.crop(
        (int(left * scale_x), int(top * scale_y), int(right * scale_x), int(bottom * scale_y))
    )


def feature_colours(features):
    """First three principal components of the features, scaled to red, green and blue."""
    mean, values, basis = pca.fit(features)
    codes = pca.codes(features, mean, basis[:3])
    low, high = np.percentile(codes, [2, 98], axis=0)
    return np.clip((codes - low) / (high - low), 0, 1), values


def typical_patches(codes, seed, groups=4):
    """One representative patch per k-means group of the codes, largest group first."""
    model = KMeans(n_clusters=groups, n_init=10, random_state=seed).fit(codes)
    order = np.argsort(-np.bincount(model.labels_))
    distances = model.transform(codes)
    return [int(np.argmin(distances[:, group])) for group in order]


def tissue_map(row, config, folder):
    """A slide, its patch features as three PCA colours, and one typical patch per colour."""
    features, cells, shape = data.slide_features(row)
    corners, edge = data.patch_grid(row)
    mean, _, basis = pca.fit(features)
    codes = pca.codes(features, mean, basis[:3])
    colours, _ = feature_colours(features)
    left, top, right, bottom = box = tissue_crop(cells, shape)
    grid = np.ones((*shape, 3))
    grid[cells[:, 1], cells[:, 0]] = colours
    examples = typical_patches(codes, config["seed"])
    panel = min(11.8, 9.0 * (right - left) / (bottom - top))
    height = panel * (bottom - top) / (right - left)
    side = (height - 0.75) / len(examples)
    width = 2 * panel + 0.5 + 1.0 + side
    band = 1.3
    fig, _ = figure(width, height + band, layout=None)
    fig.clf()
    low = 0.0
    tall = height / (height + band)
    first = fig.add_axes([0, low, panel / width, tall])
    first.imshow(thumbnail_crop(row, config, box, shape))
    first.set_title("one slide", pad=10)
    second = fig.add_axes([(panel + 0.5) / width, low, panel / width, tall])
    second.imshow(grid[top:bottom, left:right], interpolation="nearest")
    second.set_title("its patches, coloured by PCA", pad=10)
    bare(first)
    bare(second)
    fig.text(
        (2 * panel + 1.5 + side / 2) / width,
        (height + 0.55) / (height + band),
        "examples",
        ha="center",
        va="center",
        fontsize=12,
    )
    for position, index in enumerate(examples):
        bottom_edge = low + (len(examples) - 1 - position) * (side + 0.25) / (height + band)
        axis = fig.add_axes(
            [(2 * panel + 1.5) / width, bottom_edge, side / width, side / (height + band)]
        )
        axis.imshow(data.read_patches(row, corners[index : index + 1], edge, 224)[0])
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(colours[index])
            spine.set_linewidth(4.5)
    return save(fig, folder, "tissue-map")


def pipeline(row, config, folder):
    """From a slide to a patch to its feature vector."""
    features, cells, shape = data.slide_features(row)
    corners, edge = data.patch_grid(row)
    index = config["example_patch"]
    box = tissue_crop(cells, shape)
    overview = thumbnail_crop(row, config, box, shape)
    patch = data.read_patches(row, corners[index : index + 1], edge, 224)[0]
    fig, _ = figure(31.3, 9.4, layout=None)
    fig.clf()
    aspect = overview.width / overview.height
    panel = 0.76
    panel_width = panel * 9.4 / 31.3
    first = fig.add_axes([0.0, 0.2, min(panel_width * aspect, 0.36), panel])
    first.imshow(overview)
    scale = overview.width / (box[2] - box[0])
    centre = (cells[index] - box[:2] + 0.5) * scale
    mark = 0.035 * overview.width
    first.add_patch(
        Rectangle(centre - mark / 2, mark, mark, fill=False, edgecolor=RED, linewidth=2.2)
    )
    second = fig.add_axes([0.445, 0.2, panel_width, panel])
    second.imshow(patch)
    for spine in second.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(RED)
        spine.set_linewidth(2.5)
    second.set_xticks([])
    second.set_yticks([])
    third = fig.add_axes([0.775, 0.2, 0.225, panel])
    vector = features[index]
    limit = np.percentile(np.abs(vector), 99)
    third.imshow(vector.reshape(-1, 64), cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    bare(first)
    bare(third)
    for start, end in [(0.375, 0.43), (0.705, 0.76)]:
        fig.patches.append(
            FancyArrowPatch(
                (start, 0.58),
                (end, 0.58),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=26,
                color=GRAY,
                linewidth=2.4,
            )
        )
    fig.text(0.7325, 0.655, config["encoder"], ha="center", fontsize=14)
    captions = [
        (0.18, f"one slide\n{len(features):,} patches"),
        (0.445 + panel_width / 2, "one patch\n224 × 224 pixels × 3 colours"),
        (0.8875, f"its features\n{len(vector):,} numbers"),
    ]
    for position, caption in captions:
        fig.text(position, 0.085, caption, ha="center", va="center", fontsize=15, linespacing=1.4)
    fig.patches.append(
        Rectangle((0.775, 0.2), 0.225, panel, transform=fig.transFigure, fill=False, ec=LIGHT_GRAY)
    )
    return save(fig, folder, "pipeline")


def numbers(patches, slide, held_out, pca_result, row, config):
    """Values quoted on the slides."""
    _, values, _ = pca_result
    captured = 100 * np.cumsum(values) / values.sum()
    features, _, _ = data.slide_features(row)
    _, feature_values = feature_colours(features)
    shape = patches.shape[1:]
    result = {
        "PixelDim": f"{np.prod(shape):,}".replace(",", "{,}"),
        "PatchPx": f"{shape[0]}",
        "TrainPatches": f"{(~held_out).sum():,}".replace(",", "{,}"),
        "TrainSlides": f"{len(np.unique(slide[~held_out]))}",
        "NeedHalf": f"{np.searchsorted(captured, 50) + 1}",
        "NeedNinety": f"{np.searchsorted(captured, 90) + 1:,}".replace(",", "{,}"),
        "Encoder": config["encoder"],
        "FeatureDim": f"{features.shape[1]:,}".replace(",", "{,}"),
        "TissuePatches": f"{len(features):,}".replace(",", "{,}"),
        "TissueKept": f"{100 * feature_values[:3].sum() / feature_values.sum():.0f}",
        "TissueKeptOne": f"{100 * feature_values[0] / feature_values.sum():.0f}",
        "TissueNeedNinety": f"{np.searchsorted(np.cumsum(feature_values) / feature_values.sum(), 0.9) + 1}",
        "ThousandShare": f"{100 * 1000 / np.prod(shape):.0f}",
    }
    for size in config["components"]:
        name = {1: "One", 10: "Ten", 100: "Hundred", 1000: "Thousand"}[size]
        result[f"Captured{name}"] = f"{captured[size - 1]:.0f}"
    return result
