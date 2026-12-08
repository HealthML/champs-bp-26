"""Render PDF pages to PNGs, to check slides and reports by eye.

Usage: `pixi run pdf-preview <file.pdf> [--pages 1,3] [--scale 1]`.
Writes `outputs/pdf-preview/<stem>/page-NN.png`.
"""

import argparse
from pathlib import Path

import pypdfium2 as pdfium


def render(pdf, out_dir, pages=None, scale=1.0):
    """Write the chosen 1-based pages (all by default) as PNGs; return their paths."""
    document = pdfium.PdfDocument(pdf)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for number in pages or range(1, len(document) + 1):
        path = out_dir / f"page-{number:02d}.png"
        document[number - 1].render(scale=scale).to_pil().save(path)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", help="Comma-separated 1-based page numbers.")
    parser.add_argument("--scale", type=float, default=1.0, help="1.0 = 72 dpi.")
    parser.add_argument("--out", type=Path, default=Path("outputs/pdf-preview"))
    args = parser.parse_args()
    pages = [int(page) for page in args.pages.split(",")] if args.pages else None
    for path in render(args.pdf, args.out / args.pdf.stem, pages, args.scale):
        print(path)


if __name__ == "__main__":
    main()
