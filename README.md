# champs-bp-26

Exploration and modelling of CHAMPS MITS pathology slides (whole-slide images plus case data).
The dataset lives on the read-only share `/sc/projects/sci-lippert/champs`; raw data is never
committed. The only images derived from it in this repository are in `docs/eda-report.pdf` and
the PCA deck (`slides/pca/`).

## Setup

Linux only. Install Pixi ([guide](docs/guides/pixi.md)), then from the repository root:

```bash
pixi install --locked
pixi run playwright install chromium   # headless browser for screenshots and PDFs (once per user)
```

Run CPU work on an interactive node and GPU jobs through Slurm ([guide](docs/guides/slurm.md)).

## Tools

| Command | What it does |
| --- | --- |
| `pixi run svs-viewer` | Slide browser with case data, disease map and data-link diagram on port 8765 |
| `pixi run attention-viewer` | CLAM-MB attention heatmaps, slide graph and cluster associations on port 8766 |
| `pixi run eda-report` | EDA report PDF built from both running viewers (`outputs/eda-report/`) |
| `pixi run inference` | Score Virchow2 bags with the stored lung/liver champion weights |
| `pixi run check` | Lint and format checks |

Both viewers bind to localhost; reach them through port forwarding (e.g. the VS Code Ports panel).

**SVS viewer.** Settings: [svs_viewer.toml](notebooks/svs-viewer/configs/svs_viewer.toml). The
first start scans the share and caches the slide list in `data/processed/svs-viewer/`
(roughly 10–15 min); later starts are instant. Pass `--rescan` after new slides arrive. Case
tables load about 20 s after start.

**Attention viewer.** Settings: [attention-viewer.toml](configs/attention-viewer.toml). The
first start joins the shared feature index with the slide labels into
`data/inference/slides.csv`: one row per H&E lung/liver slide, pointing at its newest usable
20x Virchow2 features (a few seconds). Later starts reuse it and rebuild only when an input file
changes. The graph page also needs a CLAM-MB embedding export, run after that first start:

```bash
pixi run python scripts/inference/pool_clam_embeddings.py --manifest data/inference/slides.csv \
    --out outputs/clam-mb --read-workers 16
```

The export is I/O-bound: about 0.3 s per slide with 16 read workers on 4 CPUs (single run),
so ~1 h for the 11k liver slides, ~3 h with lung. The graph shows liver only, so a liver-only
manifest suffices. Use `--limit` with a separate `--out` for a smoke test.

**Headless browser.** `bp26.browser.chromium()` launches Chromium for screenshots, PDFs and UI
checks on the cluster nodes (see [eda_report.py](src/bp26/eda_report.py) for an example).

## Linear probes

Use a private checkout under `$HOME` on SCI. Keep inputs on the share and all results in
your home. Request a CPU shell from the login node, then run setup and checks there.

```bash
srun -A sci-lippert-bp2026cl1 -p pot-hpi-cpu-interactive --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash
cd ~/champs-linear-probes
export PATH="$PWD/bin:$HOME/.pixi/bin:$PATH"
pixi install --locked
pixi run --frozen python -m unittest discover -s tests -p test_probing.py
umask 077
mkdir -p logs
sbatch scripts/probing.sbatch --check-only --targets site scanner country age_group sex organ
```

Inspect `outputs/probing/<job-id>/{run.json,classes.csv}` before continuing. Check the
export README, patient coverage and class definitions. The documented export covers lung
and liver. `site` is the source folder and `country` uses demographic `site_iso_code`.
Scanner groups use OpenSlide format detection and inventory spacing (Aperio, Hamamatsu
0.22 or 0.44 µm/px). `slide_source` records SITE/CPL. The binary sex comparison includes
only recorded Male/Female. Stain requires explicit labels. BP26 `case_id` already contains
patient IDs. Slide IDs are matched verbatim, excluding missing or duplicated IDs.
For study-level IDs replace `patient_column` with `mapping` (CSV with `study_id` and
`champs_deid`) in a copy of [the config](configs/probing.toml)
and pass `--config configs/probing.local.toml`.

```bash
sbatch scripts/probing.sbatch                       # first run, frozen Virchow2 mean → site
# After reviewing the first run, submit comparisons separately as needed
sbatch scripts/probing.sbatch --targets scanner country age_group sex
sbatch scripts/probing.sbatch --targets site scanner age_group sex organ --poolings mean max \
    --encoders virchow2 virchow2_lora sp22m_from_virchow2_lora vit5m_from_virchow2_lora
sbatch scripts/probing.sbatch --targets site scanner age_group sex organ --poolings mean max \
    --encoders virchow2 hoptimus0 hoptimus1 uni_v2 conch_v15 musk resnet50
sbatch scripts/probing.sbatch --organ lung --targets scanner site age_group sex --within site scanner
```

Each invocation intersects finite vectors by slide before splitting. Per target and cohort,
all models share five patient-grouped folds across organs. Training alone determines
scaling, inverse class weights and the majority class. L2 is fixed. Each restriction gets
one random control matched by patient counts and slides per target class per patient.
Check `run.json` for unmatched groups and folds lacking any class.

`comparison.csv` gives slide-level balanced accuracy (fold mean, SD and pooled score),
majority baseline, chance (1/K), counts and a split hash. Compare models on matching hashes.
`folds.csv` gives individual scores. PNGs show the gain over chance. Record reported runs
in [experiments.md](docs/experiments.md). Decodability alone cannot establish shortcut use.

Add frozen encoders under `[sources]` with the exact index name and `lance = true`
for indexed Lance exports, or use `dir` with `slides.csv` and aligned `mean.npy` /
`max.npy`. Point `attention_dir` at a private directory with `attention.npy` and its own
`slides.csv`. Set `attention_training = "independent"`
only after verifying that training and selection excluded the whole cohort. Supervised
CHAMPS attention is excluded. Treat mixed fold models (`oof`) and in-sample
`_allcases` as descriptive metadata analyses. This tool does not score findings.

## Layout

| Path | Contents |
| --- | --- |
| `src/bp26/` | Package code: `attention/` viewer backend, `inference/` CLAM pipeline, EDA report |
| `notebooks/` | Viewer front ends (`svs-viewer/` also holds its Python backend and tests) |
| `configs/` | Run and viewer settings |
| `scripts/` | Entry points and Slurm batch scripts |
| `tests/` | Tests for `src/bp26/` |
| `data/`, `outputs/`, `logs/` | Local, gitignored |

## Docs

- [Rules](docs/rules.md): conventions for code, data and collaboration
- [Experiments](docs/experiments.md): log of reported runs (check it before starting one)
- [EDA report](docs/eda-report.pdf): slide inventory, causes of death and embedding clusters (#8)
- [Dependencies](docs/dependencies.md): why each package is here
