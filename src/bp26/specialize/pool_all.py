"""Pool the all-patch embeddings into one vector per slide (PathoMap step 4) and score them.

`embed_all` wrote one HDF5 per slide and model. Here every slide becomes the mean and the maximum
over all its patches. A test fold is pooled once all its slides are embedded.

    python -m bp26.specialize.pool_all pool --names virchow2_lora virchow2 [--workers 8]
    python -m bp26.specialize.pool_all score --names virchow2_lora virchow2

`virchow2` is the frozen encoder (Trident files on the share). A slide of the other models was
embedded by the model of the fold that tests it, so one array mixes five models. Folders ending in
`_allcases` hold one model trained on all cases: use them for the metadata, not to score findings.
Output in outputs/specialize/embeddings/<name>_all_patches/: slides.csv,
{mean,max,patches}_fold<k>.npy, and after `score` the joined mean.npy and max.npy in the row order
of slides.csv.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from bp26.specialize.embed_all import SHARE
from bp26.specialize.probe import CFG, OUT, evaluate, folds
from bp26.specialize.tile_images import slide_table

POOLS = ("mean", "max")
FROZEN = "virchow2"


def cohort():
    """The cohort slides with the fold that tests each of them."""
    slides = slide_table()
    slides["test_fold"] = -1
    for organ in CFG["findings"]:
        for k, frame in enumerate(folds(organ, "fivefold")):
            test = set(frame.slide_id[frame.split == "test"])
            slides.loc[slides.slide_id.isin(test) & (slides.organ == organ), "test_fold"] = k
    return slides


def pool_slide(path):
    with h5py.File(path) as handle:
        x = handle["features"][:].astype(np.float32)
    return x.mean(0), x.max(0), len(x)


def pool(name, slides, workers):
    """Mean and maximum per slide, one file per complete test fold; finished folds are kept."""
    target = OUT / "embeddings" / f"{name}_all_patches"
    target.mkdir(parents=True, exist_ok=True)
    slides.drop(columns=["coords_path", "wsi"]).to_csv(target / "slides.csv", index=False)
    for k in sorted(slides.test_fold.unique()):
        if (target / f"patches_fold{k}.npy").exists():
            continue
        part = slides[slides.test_fold == k]
        files = (
            part.coords_path
            if name == FROZEN
            else [SHARE / name / f"{s}.h5" for s in part.slide_id]
        )
        missing = sum(not Path(f).exists() for f in files)
        if missing:
            print(
                f"{name} fold {k}: {missing} of {len(part)} slides are not embedded yet", flush=True
            )
            continue
        start = time.time()
        with ThreadPoolExecutor(workers) as readers:
            mean, top, count = zip(*readers.map(pool_slide, files), strict=True)
        if not np.isfinite(np.stack(mean)).all():
            raise ValueError(f"{name} fold {k}: embeddings with infinite or missing values")
        np.save(target / f"mean_fold{k}.npy", np.stack(mean))
        np.save(target / f"max_fold{k}.npy", np.stack(top))
        np.save(target / f"patches_fold{k}.npy", np.array(count))  # written last: marks the fold
        print(
            f"{name} fold {k}: {len(part)} slides, {sum(count)} patches, {time.time() - start:.0f}s",
            flush=True,
        )


def score(name, slides):
    """Join the folds and run the fixed evaluation on each pooling."""
    target = OUT / "embeddings" / f"{name}_all_patches"
    for kind in POOLS:
        emb = None
        for k in sorted(slides.test_fold.unique()):
            part = np.load(target / f"{kind}_fold{k}.npy")
            emb = np.zeros((len(slides), part.shape[1]), np.float32) if emb is None else emb
            emb[(slides.test_fold == k).to_numpy()] = part
        np.save(target / f"{kind}.npy", emb)
        evaluate(f"{name}_allpatches_{kind}", list(slides.slide_id), emb, designs=("fivefold",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["pool", "score"])
    parser.add_argument("--names", nargs="+", required=True, help="folders under embeddings/")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    table = cohort()
    for model in args.names:
        if args.step == "pool":
            pool(model, table, args.workers)
        else:
            score(model, table)
