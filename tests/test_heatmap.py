import numpy as np
import pandas as pd

from bp26 import area_levels, fat_or_not, slide_maps
from bp26.fine_check import compare, pick_areas
from bp26.heatmap import WORDS, pixel_auc, tissue_share, to_pixels
from bp26.heatmap_hepass import stitch
from bp26.heatmap_words import pick_images
from bp26.patch_check import pick_slides, quarters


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


def test_stitched_map_keeps_positions():
    parts = np.zeros((4, 28 * 28))
    parts[1] = 1  # the top right crop
    whole = stitch(parts, 416)
    assert whole.shape == (416, 416)
    assert whole[0, 415] == 1 and whole[0, 0] == 0 and whole[415, 415] == 0
    assert whole[0, 200] == 0.5  # shared by both upper crops


def test_quarters_follow_reading_order():
    tile = np.zeros((512, 512, 3), np.uint8)
    tile[:256, 256:] = 9
    assert [int(q.max()) for q in quarters(tile)] == [0, 9, 0, 0]


def test_picked_slides_are_documented_and_from_different_cases():
    n = 200
    frame = pd.DataFrame({
        "slide_id": range(n), "case_id": np.arange(n) // 2,
        "mask_steatosis": 1.0, "label_steatosis": (np.arange(n) // 2 % 2).astype(float),
    })  # fmt: skip
    frame.loc[:20, "mask_steatosis"] = 0
    first, second = (
        pick_slides(frame, np.random.default_rng(0), plan)
        for plan in ({"fatty": [0, 20], "clear": [0, 10]}, {"fatty": [20, 40], "clear": [0, 0]})
    )
    assert first.label_steatosis.sum() == 20 and len(first) == 30
    assert second.label_steatosis.sum() == len(second) == 20
    both = pd.concat([first, second])
    assert both.case_id.is_unique and both.mask_steatosis.eq(1).all()


def test_word_panel_images_are_fatty_and_fixed():
    share = np.linspace(0, 0.02, 400)
    got = pick_images(share)
    assert len(set(got)) == 100 and share[got].min() >= 0.01
    assert (got == pick_images(share)).all()


def test_area_choice_rules_out_fat_tissue_and_reports_when_it_cannot():
    words = ["fat", "normal", "adipose", "vessel"]
    heat = np.array([[0.9, 0, 0, 0.1], [0.5, 0, 0, 0.2], [0.1, 0, 0, 0.8], [0.0, 0, 0, 0.0]])
    gate = np.array([[0.1, 0, 0.5, 0.1], [0.6, 0, 0.5, 0.1], [0.1, 0, 0.5, 0.2], [0, 0, 0.5, 0]])
    chosen, no_gate = pick_areas(heat, gate, words, np.random.default_rng(0))
    assert chosen["fat"] == 1  # area 0 is hotter but looks like fat tissue
    assert chosen["vessel"] == 2 and no_gate == ["vessel"]  # nothing passed, so all may compete
    assert chosen["random"] in (0, 3)


def test_paired_comparison_counts_only_differences():
    table = pd.DataFrame({"fat": [True] * 9 + [False], "random": [True] + [False] * 9})
    got = compare(table, "fat", "random")
    assert (got["only_fat"], got["only_random"]) == (8, 0) and got["p_sign_test"] < 0.01


def test_slide_map_puts_quarters_where_they_belong():
    coords = np.array([[1000, 2000]])
    at = slide_maps.corners(coords, np.array([[0, 0], [0, 1], [0, 2], [0, 3]]), 1024)
    assert at.tolist() == [[1000, 2000], [1512, 2000], [1000, 2512], [1512, 2512]]
    got = slide_maps.raster(at[1:2], np.array([7.0]), 512, (1000, 2000, 2024, 3024), 128)
    assert got.shape == (8, 8)
    assert (got[:4, 4:] == 7).all() and np.isfinite(got).sum() == 16  # upper right only


def test_close_ups_keep_their_distance_and_skip_ruled_out_areas():
    at = np.array([[0, 0], [100, 0], [900, 0], [1800, 0]])
    value = np.array([5.0, 4.0, 3.0, np.nan])
    assert slide_maps.hottest_apart(value, at, 500, 3) == [0, 2]


def test_slide_score_uses_the_hottest_areas():
    got = fat_or_not.slide_scores(np.arange(100.0))
    assert got == {"top": 97.0, "median": 49.5, "hottest": 99.0}


def test_area_bands_are_ranked_within_the_slide_and_skip_seen_areas():
    value = np.random.default_rng(1).permutation(200).astype(float)
    free = value != 199  # the hottest area was read before
    got = area_levels.pick_bands(value, free, np.random.default_rng(0))
    assert 190 <= value[got["hot"]] < 199
    assert 90 <= value[got["medium"]] < 110 and value[got["cold"]] < 10
    assert area_levels.pick_bands(value, value < 190, np.random.default_rng(0)) is None
