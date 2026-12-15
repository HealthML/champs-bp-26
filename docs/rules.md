# Rules

Current conventions only. Edit in place; history lives in Git.

## Environment

- Pixi manages dependencies and tasks ([guide](guides/pixi.md)); Python is pinned to 3.14.
- Add dependencies with `pixi add`, never by hand; list them in [dependencies.md](dependencies.md).
- Compute runs as Slurm batch jobs whenever possible ([guide](guides/slurm.md)); agents propose
  each one briefly and submit after a human OK. `--time` is a measured runtime plus 20 to 50%,
  not a guess ([how](guides/slurm.md#time-limit)). Interactive sessions: sparingly, short,
  released when done.
- Browser screenshots, PDFs and UI checks use `bp26.browser.chromium()` (once: `pixi run playwright install chromium`).
- Slides use the HPI Beamer theme in `slides/hpi-template/`: `pixi run slides <deck.tex>`, check
  pages with `pixi run pdf-preview <deck.pdf>`. Reference material goes in `slides/references/`;
  gitignore what may not be redistributed.
- Deck figures come from code (`pixi run pca-figures` for `slides/pca`), drawn at final size in
  the theme's colours and font; numbers quoted on slides are generated macros, not typed by hand.

## Repository

- Code: `src/bp26/`. Experiment settings: `configs/`. Exploration: `notebooks/`.
- `data/`, `outputs/`, `checkpoints/` and `logs/` are gitignored; never commit data.
- The CHAMPS dataset share is primarily read-only. Write there only large results that do not
  fit a home directory or that the team needs, in a clear folder structure with a README.
  Never delete, move or overwrite anything there without approval.

## Code quality

- Ruff (settings in `pyproject.toml`); `pixi run check` must pass before merging.

## Collaboration

- Work on branches, merge through PRs with the template in `.github/`.
- Only squash-merge into `main`. Title: `Type/message` (`Feat`, `Fix`, `Docs`, `Chore`, `Exp`),
  where the message completes "If merged, this change will …", e.g. `Feat/add Slurm guide`.
  Special commits (e.g. reverts) may drop `Type/`.
- Log every reported run in [experiments.md](experiments.md).
