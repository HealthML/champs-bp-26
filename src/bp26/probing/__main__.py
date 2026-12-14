"""Run metadata probes from the repository root, writing only aggregate results."""

import argparse
import json
import os
import platform
import subprocess
import tomllib
from pathlib import Path

import sklearn
import torch

from bp26.probing import ProbeError
from bp26.probing.data import ATTRIBUTES, metadata, representations
from bp26.probing.evaluate import counts, evaluate
from bp26.probing.plot import plot_comparison


def run(cfg, out, *, check_only=False):
    out = Path(out).expanduser().resolve()
    protected = (Path("/sc/projects").resolve(), Path(cfg["root"]).resolve())
    if any(out.is_relative_to(path) for path in protected):
        raise ProbeError("Output must be outside shared storage and input directories")
    if out.exists():
        raise FileExistsError("Use a new output directory")
    for field in ("encoders", "targets", "poolings", "within"):
        values = cfg.get(field, [])
        if len(values) != len(set(values)):
            raise ProbeError(f"Duplicate {field}")
    if not set(cfg["targets"]).issubset(ATTRIBUTES) or not set(cfg.get("within", [])).issubset(
        {"site", "country", "scanner"}
    ):
        raise ProbeError("Only supported metadata targets and controls are allowed")
    if cfg["folds"] < 2 or cfg["l2"] <= 0 or cfg["iterations"] < 1:
        raise ProbeError("Invalid probe settings")

    raw = metadata(cfg)
    frame, vectors, coverage = representations(cfg, raw)
    summary, folds, classes, skipped = evaluate(cfg, frame, vectors, check_only=check_only)
    if Path("REVISION").is_file():
        revision = Path("REVISION").read_text().strip()
    else:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    record = dict(
        config=cfg,
        revision=revision or None,
        hardware=dict(
            device="cpu", architecture=platform.machine(), threads=torch.get_num_threads()
        ),
        versions=dict(
            python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__
        ),
        split="StratifiedGroupKFold by patient per target and scope",
        check_only=check_only,
        input_slides=len(raw),
        missing_or_duplicate_slide_rows=int((~raw.unique_slide).sum()),
        unmapped_slides=int(raw.patient.isna().sum()),
        finite_slides=coverage,
        common=counts(frame),
        skipped=skipped,
        missing_labels={k: int(frame[k].isna().sum()) for k in cfg["targets"]},
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    classes.to_csv(out / "classes.csv", index=False)
    if not summary.empty:
        summary.to_csv(out / "comparison.csv", index=False)
        folds.to_csv(out / "folds.csv", index=False)
        plot_comparison(summary, out)
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(frame)} common slides, {len(summary)} scores, {len(skipped)} skipped cohorts")
    if summary.empty and not check_only:
        raise ProbeError("No evaluable cohorts. See run.json and classes.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/probing.toml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--targets", nargs="+", choices=ATTRIBUTES)
    parser.add_argument("--encoders", nargs="+")
    parser.add_argument("--poolings", nargs="+", choices=("mean", "max", "attention"))
    parser.add_argument("--within", nargs="+", choices=("site", "country", "scanner"))
    parser.add_argument("--organ")
    parser.add_argument(
        "--check-only", action="store_true", help="Check coverage and CV without fitting"
    )
    args = vars(parser.parse_args())
    try:
        cfg = tomllib.loads(args.pop("config").read_text(encoding="utf-8"))
        out = args.pop("out") or Path(cfg["out"]) / os.getenv("SLURM_JOB_ID", "local")
        if "SLURM_JOB_ID" in os.environ and not out.expanduser().resolve().is_relative_to(
            Path.home().resolve()
        ):
            raise ProbeError("Slurm results must stay in your home directory")
        check_only = args.pop("check_only")
        cfg.update({k: v for k, v in args.items() if v is not None})
        run(cfg, out, check_only=check_only)
    except ProbeError as err:
        parser.error(str(err))
    except FileNotFoundError:
        parser.error("Missing input. Check paths, encoder and pooling in the config")
    except FileExistsError:
        parser.error("Output exists. Choose a new --out")
    except (OSError, ValueError, KeyError, AttributeError) as err:
        # External exceptions can embed paths or patient metadata. Keep batch logs aggregate.
        parser.error(
            f"{type(err).__name__}. Check metadata, mapping, provenance and cohort support"
        )


if __name__ == "__main__":
    main()
