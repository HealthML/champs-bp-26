"""Run the attribute-detection probes: `python -m bp26.attribute_detection STEP`.

Steps: confounds, attributes, size-control, all. Settings: configs/attribute-detection.toml.
"""

import argparse
import json
import time
import tomllib
from pathlib import Path

from bp26.attribute_detection import attributes, confounds
from bp26.attribute_detection.data import add_labels, load_embeddings

STEPS = ["confounds", "attributes", "size-control"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--config", default="configs/attribute-detection.toml")
    args = parser.parse_args()
    with open(args.config, "rb") as stream:
        cfg = tomllib.load(stream)
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    x, meta = load_embeddings(cfg)
    print(f"loaded {x.shape}, {meta.case_id.nunique()} cases", flush=True)
    steps = STEPS if args.step == "all" else [args.step]
    if "confounds" in steps:
        result = confounds.run(x, meta, cfg, out)
        (out / "confounds.json").write_text(json.dumps(result, indent=2))
    if {"attributes", "size-control"} & set(steps):
        meta = add_labels(meta, cfg)
    if "attributes" in steps:
        (out / "attributes.json").write_text(json.dumps(attributes.run(x, meta, cfg), indent=2))
    if "size-control" in steps:
        runs = attributes.size_control(x, meta, cfg)
        (out / "size_control.json").write_text(json.dumps(runs, indent=2))
    print(f"done in {time.time() - start:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
