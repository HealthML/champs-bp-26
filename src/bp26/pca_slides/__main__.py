"""Build every figure of the PCA deck: `pixi run pca-figures`."""

import tomllib
from pathlib import Path

from bp26.pca_slides import data, figures_colour, figures_patches


def write_numbers(values, folder):
    """LaTeX macros (\\pcaName) for the numbers the slides quote, so they never go stale."""
    lines = [f"\\newcommand{{\\pca{name}}}{{{value}}}" for name, value in values.items()]
    (Path(folder) / "numbers.tex").write_text("\n".join(lines) + "\n")


def colour_figures(sample, patches, slide, coords, folder):
    points, first = figures_colour.patch_points(patches, slide)
    figures_colour.cloud(points, folder)
    figures_colour.covariance(points, folder)
    figures_colour.directions(points, folder)
    figures_colour.triangle(folder)
    figures_colour.residuals(points, folder)
    figures_colour.steps(points, folder)
    figures_colour.meaning(points, first, sample, slide, coords, folder)
    figures_colour.cloud_axes(points, folder)
    figures_colour.exercise(folder)
    figures_colour.exercise(folder, solved=True)
    return figures_colour.numbers(points)


def patch_figures(sample, patches, slide, config, folder):
    held_out = data.held_out_cases(sample, config)[slide]
    result = figures_patches.pixel_pca(patches, held_out, config)
    row = sample[sample.slide_id == config["tissue_slide"]].iloc[0]
    figures_patches.gallery(patches, slide, sample, held_out, result, folder)
    figures_patches.spectrum(result, config, folder)
    figures_patches.reconstruction(patches, slide, held_out, result, config, folder)
    figures_patches.tissue_map(row, config, folder)
    figures_patches.pipeline(row, config, folder)
    return figures_patches.numbers(patches, slide, held_out, result, row, config)


def main():
    with open("configs/pca-slides.toml", "rb") as stream:
        config = tomllib.load(stream)
    folder = config["figures"]
    sample = data.sample_slides(config)
    patches, slide, coords = data.image_patches(sample, config)
    values = colour_figures(sample, patches, slide, coords, folder)
    values |= patch_figures(sample, patches, slide, config, folder)
    write_numbers(values, folder)


if __name__ == "__main__":
    main()
