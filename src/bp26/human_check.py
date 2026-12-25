"""One sheet of small numbered patches for a human: checks Claude's answers and the grey areas."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from bp26.fine_check import CFG as FINE
from bp26.fine_check import EXTRA, WORDS, chosen_slides, open_slide, read_tile
from bp26.heatmap import CFG as HEAT_CFG
from bp26.patch_check import QUARTER, quarters

CFG = HEAT_CFG["human_check"]
OUT = Path(CFG["out_dir"])
FINE_OUT, MAPS_OUT = Path(FINE["out_dir"]), Path(HEAT_CFG["slide_maps"]["out_dir"])


def pick(numbers, k: int, rng) -> list[int]:
    return sorted(rng.choice(sorted(numbers), k, replace=False).tolist())


def from_sheet(number: int, columns: int = 5, per_sheet: int = 20) -> Image.Image:
    """A numbered patch of `fine_check`, cut from its sheet without the number label."""
    sheet = Image.open(FINE_OUT / f"sheet_{(number - 1) // per_sheet + 1}.png")
    k, step = (number - 1) % per_sheet, QUARTER + 8
    left, top = k % columns * step, k // columns * step
    return sheet.crop((left, top + 16, left + QUARTER, top + QUARTER))


def grey_patches(k: int, rng) -> list[Image.Image]:
    """Random areas of one slide that the rule took for ordinary fat tissue."""
    from bp26.heatmap import load_model
    from bp26.zeroshot import load_text_side

    key = pd.read_csv(MAPS_OUT / "key.csv").set_index("number")
    slides = chosen_slides().set_index("slide_id")
    row = slides.loc[key.slide_id[CFG["grey_slide"]]]
    proj, _ = load_text_side()
    text = load_model(EXTRA)[1].numpy()
    spots = np.load(FINE_OUT / "scores" / f"{row.name}.npz")["spots"]
    with h5py.File(row.bag) as handle:
        stored = handle["features"][:].astype(np.float32) @ proj
        coords, size = handle["coords"][:], int(handle["coords"].attrs["patch_size_level0"])
    sims = (stored @ text.T)[spots[:, 0]]
    ruled_out = np.flatnonzero(sims[:, WORDS.index("fat")] <= sims[:, WORDS.index("adipose")])
    slide, level, side = open_slide(row.wsi, size)
    with slide:
        return [
            Image.fromarray(
                quarters(read_tile(slide, level, side, *coords[spots[i, 0]]))[spots[i, 1]]
            )
            for i in rng.choice(ruled_out, k, replace=False)
        ]


def main() -> None:
    import json

    rng = np.random.default_rng(CFG["seed"])
    answers = json.loads((FINE_OUT / "report.json").read_text())["answers"]
    fat = set(answers["liver_fat"])
    other = set(range(1, len(pd.read_csv(FINE_OUT / "key.csv")) + 1)) - fat
    pieces = [("said_fat", n, from_sheet(n)) for n in pick(fat, CFG["said_fat"], rng)]
    pieces += [("said_no_fat", n, from_sheet(n)) for n in pick(other, CFG["said_no_fat"], rng)]
    pieces += [("grey", 0, image) for image in grey_patches(CFG["grey"], rng)]
    order = rng.permutation(len(pieces))
    cell, gap, columns = 384, 46, 6
    rows = -(-len(pieces) // columns)
    sheet = Image.new("RGB", (columns * (cell + 12), rows * (cell + gap)), "white")
    pen, font = ImageDraw.Draw(sheet), ImageFont.load_default(34)
    for k, i in enumerate(order):
        left, top = k % columns * (cell + 12), k // columns * (cell + gap)
        pen.text((left + 4, top + 2), str(k + 1), fill="black", font=font)
        sheet.paste(pieces[i][2].resize((cell, cell)), (left, top + gap - 2))
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / "sheet.png")
    pd.DataFrame([(k + 1, *pieces[i][:2]) for k, i in enumerate(order)],
                 columns=["number", "group", "fine_check_number"]).to_csv(
        OUT / "key.csv", index=False)  # fmt: skip
    print(len(pieces), "pieces")


if __name__ == "__main__":
    main()
