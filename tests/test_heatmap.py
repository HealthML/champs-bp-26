import numpy as np

from bp26.heatmap import WORDS, pixel_auc, tissue_share, to_pixels


def test_word_order_matches_the_contrast():
    assert WORDS[:2] == ["fat", "normal"]


def test_map_keeps_its_orientation_and_scores_the_marked_corner():
    flat = np.zeros((14, 14))
    flat[:3, 10:] = 1  # top right
    heat = to_pixels(flat.ravel())
    fat = np.zeros((256, 256), bool)
    fat[:40, 200:] = True
    assert heat.shape == (256, 256)
    assert pixel_auc(heat, fat) > 0.99
    assert pixel_auc(heat[:, ::-1], fat) < 0.6
    assert np.isnan(pixel_auc(heat, np.zeros_like(fat)))


def test_glass_is_not_tissue():
    glass, tissue = np.full((8, 8, 3), 230), np.full((8, 8, 3), [200, 100, 160])
    assert tissue_share(np.stack([glass, tissue])).tolist() == [0.0, 1.0]
