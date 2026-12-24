import numpy as np

from bp26.zeroshot import CLASSES, RULES, aggregate, slide_scores, stratified_auc


def test_aggregate_uses_the_highest_patches():
    sims = np.arange(100, dtype=float)[:, None]
    got = dict(zip(RULES, aggregate(sims)[:, 0], strict=True))
    assert got == {"mean": 49.5, "top5pct": 97.0, "top1pct": 99.0, "top10": 94.5, "max": 99.0}
    assert aggregate(sims[:3]).shape == (5, 1)


def test_contrast_with_own_normal_prompt_is_zero_for_normal():
    rng = np.random.default_rng(0)
    text = rng.normal(size=(len(CLASSES), 8))
    out = slide_scores(rng.normal(size=(30, 8)), np.eye(8), text)
    assert out.shape == (2, len(RULES), len(CLASSES))
    normal = [i for i, (_, name) in enumerate(CLASSES) if name == "normal"]
    assert np.allclose(out[1][:, normal], 0)
    assert not np.allclose(out[1][:, 0], 0)


def test_stratified_auc_ignores_differences_between_strata():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert stratified_auc(y, group.astype(float), group) == 0.5
    assert stratified_auc(y, y.astype(float), group) == 1.0
