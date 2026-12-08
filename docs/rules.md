# Rules

Current conventions only. Edit in place; history lives in Git.

## Environment

- Pixi manages dependencies and tasks ([guide](guides/pixi.md)); Python is pinned to 3.14.
- Add dependencies with `pixi add`, never by hand; list them in [dependencies.md](dependencies.md).
- Compute runs as Slurm batch jobs whenever possible ([guide](guides/slurm.md)); agents propose
  each one briefly and submit after a human OK. Interactive sessions: sparingly, short, released
  when done.
- Browser screenshots, PDFs and UI checks use `bp26.browser.chromium()` (once: `pixi run playwright install chromium`).
- Slides use the HPI Beamer theme in `slides/hpi-template/`: `pixi run slides <deck.tex>`, check
  pages with `pixi run pdf-preview <deck.pdf>`. Reference material goes in `slides/references/`;
  gitignore what may not be redistributed.
- Deck figures come from code (`pixi run pca-figures` for `slides/pca`, from public TCGA slides;
  `slides/pca/pca-champs.tex` is the local CHAMPS version), drawn at final size in
  the theme's colours and font; numbers quoted on slides are generated macros, not typed by hand.

## Repository

- Code: `src/bp26/`. Experiment settings: `configs/`. Exploration: `notebooks/`.
- **The repository is public: never commit CHAMPS slide images or anything rendered from them**
  (patches, thumbnails, figures, decks, screenshots), not even on a branch; Git history and pull
  requests keep them. Use public slides (e.g. TCGA) or black boxes; CHAMPS versions stay in the
  gitignored `outputs/`.
- `data/`, `outputs/`, `checkpoints/` and `logs/` are gitignored; never commit data.
- The CHAMPS dataset share is read-only.

## Code quality

- Ruff (settings in `pyproject.toml`); `pixi run check` must pass before merging.

## Collaboration

- Work on branches, merge through PRs with the template in `.github/`.
- Only squash-merge into `main`. Title: `Type/message` (`Feat`, `Fix`, `Docs`, `Chore`, `Exp`),
  where the message completes "If merged, this change will …", e.g. `Feat/add Slurm guide`.
  Special commits (e.g. reverts) may drop `Type/`.
- Log every reported run in [experiments.md](experiments.md).
