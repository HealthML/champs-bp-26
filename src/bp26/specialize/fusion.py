"""Concatenate the mean-pooled embeddings of several encoders; score each and the fusion on the
slides all of them cover, so the numbers are comparable."""

import sys

import numpy as np

from bp26.specialize.cache_tiles import open_cache
from bp26.specialize.probe import evaluate


def mean_of(encoder):
    slides, _, stats, count = open_cache(encoder)
    done = np.asarray(count) > 0
    return dict(zip(slides.slide_id[done], np.asarray(stats[:, 0])[done], strict=True))


if __name__ == "__main__":
    encoders = sys.argv[1:]
    means = {e: mean_of(e) for e in encoders}
    common = sorted(set.intersection(*(set(m) for m in means.values())))
    tag = "+".join(encoders)
    stacked = {e: np.stack([means[e][s] for s in common]) for e in encoders}
    for encoder in encoders:
        evaluate(f"{encoder}_mean_on[{tag}]", common, stacked[encoder], meta=False)
    evaluate(f"fusion[{tag}]", common, np.hstack(list(stacked.values())))
