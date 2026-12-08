# HPI Beamer template

The HPI corporate-design Beamer theme (v3.00, 2024-04-17), plus a renderable
catalogue of every slide layout it provides.

## Contents

| File | Purpose |
|---|---|
| `beamerhpi.cls` | Document class — loads `beamer[notheorems]` and the `hpi` theme |
| `beamerthemehpi.sty` | Master theme: page geometry (33.867 × 19.05 cm), packages, delegates to the four themes below |
| `beamerouterthemehpi.sty` | Slide structure: logo, frame title, footer, title/section/empty frame variants |
| `beamerouterthemehpi-sidebar.sty` | Right-hand navigation sidebar |
| `beamerinnerthemehpi.sty` | Lists, table of contents, theorem environments |
| `beamercolorthemehpi.sty` | HPI brand colors |
| `beamerfontthemehpi.sty` | Verdana / DejaVu Sans, PowerPoint-matched font sizes |
| `beamerhpi-graphics/` | Logos, claim, main building, square-network backgrounds |
| `example.tex` | Slide catalogue — page through the PDF, copy the blocks you want |

## Building

In this repo: `pixi run slides [path/to/deck.tex]` (Tectonic, XeTeX engine; default
`example.tex`), then `pixi run pdf-preview path/to/deck.pdf` to check pages as PNGs.

Elsewhere, `pdflatex`, `lualatex` and `xelatex` all work. The font theme picks Verdana when
compiled with LuaLaTeX or XeLaTeX and Verdana is installed on the system;
otherwise it falls back to DejaVu Sans, loaded by file name from the TeX tree.
XeTeX's DejaVu is slightly wider than `pdflatex`'s, so long titles can wrap earlier.

## Starting your own presentation

Put your `.tex` next to these files (or add this directory to `TEXINPUTS`), then:

```latex
\documentclass{beamerhpi}

\title[footer title]{Title slide title}
\subtitle{Subtitle}
\date{\today}
\author[footer author]{Name\\ \bigskip Co-authors}
\institute{Hasso Plattner Institute}

\begin{document}
\begin{frame}[title]\end{frame}
...
\end{document}
```

## Frame options provided by the theme

| Option | Effect |
|---|---|
| `[title]` | Title slide (main building background, claim, large logo). Body stays empty. |
| `[section={variant=colored\|gray\|yellow, title=…, subtitle=…, extra=…}]` | Section divider. `colored` is the default; `yellow` is full-bleed and shows the title only. Pass `subtitle={}, extra={}` to suppress the reprinted subtitle and author block. |
| `[empty]` | No logo, title or footer; 1 cm margins — for a full-bleed figure or quote. |
| `[sidebar]` | Narrows the content area and shows the section/subsection tree on the right. |
| `[t]` / `[c]` | Body aligned to the top (default) or centered vertically. |

## Brand colors

Primary: `hpiyellow`, `hpiorange`, `hpired`, `hpigray`.
Secondary: `hpiblue`, `hpiteal`, `hpigreen`, `hpiviolet`.
Neutrals: `hpilightgray`, `hpimidgray`, `hpidarkgray`.

Body text and frame titles are `hpigray`; list bullets and enumerate labels are
`hpired`.
