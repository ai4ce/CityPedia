from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from citypedia import score


def test_probabilities_follow_the_head_and_the_constant():
    x = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0], [1.0, 1.0]]))
    weights = np.array([[2.0, 0.0], [0.0, 0.0]])
    p = score.patch_probabilities(x, weights, np.zeros(2), np.array([np.nan, 1.0]), patches=2)
    assert p.shape == (2, 2, 2)
    assert p[0, 0, 0] == pytest.approx(1 / (1 + np.exp(-2))) and p[0, 0, 1] == 0.5
    assert (p[1] == 1).all()


def test_image_score_is_the_mean_of_the_top_patches():
    p = np.array([[0.1, 0.9, 0.5, 0.7, 0.3]])
    assert score.image_scores(p, 2)[0] == pytest.approx(0.8)
    assert (score.top_patches(256), score.top_patches(1024)) == (4, 16)


def test_counts_iou_and_recall():
    decisions = np.array([[[True, False]], [[False, False]], [[True, True]]])  # (C=3, N=1, P=2)
    class_pixels = np.array([[[6, 2], [0, 0], [0, 3]]])  # (N, C, P)
    valid = np.array([[10, 10]])
    counts = score.grounding_counts(decisions, class_pixels, valid)
    assert counts.tolist() == [[6, 4, 2], [0, 0, 0], [3, 17, 0]]
    assert score.iou(counts)[0] == 0.5 and np.isnan(score.iou(counts)[1])
    assert score.recall(counts)[[0, 2]].tolist() == [0.75, 1.0]
    assert score.macro(score.iou(counts)) == pytest.approx((0.5 + 0.15) / 2)


def test_average_precision_by_hand():
    presence = np.array([1, 0, 1, 0, -1])
    ids = ["a", "b", "c", "d", "e"]
    ap = score.average_precision(np.array([0.9, 0.8, 0.7, 0.6, 1.0]), presence, ids)
    assert ap == pytest.approx((1 / 1 + 2 / 3) / 2)  # the unknown image is left out
    tied = score.average_precision(np.zeros(5), presence, ids)
    assert tied == pytest.approx((1 / 1 + 2 / 3) / 2)  # ties are broken by image id
    assert np.isnan(score.average_precision(np.zeros(2), np.array([1, 1]), ["a", "b"]))


def test_an_empty_head_scores_zero_where_the_class_is_judged():
    presence = np.array([[1, 1], [0, 1], [1, 1]])
    ap = score.class_ap(np.ones((2, 3)), presence, ["a", "b", "c"], np.array([True, True]))
    assert ap[0] == 0 and np.isnan(ap[1])


def test_neighbourhood_max_reaches_the_eight_neighbours_only():
    values = np.zeros(16)
    values[5] = 1.0  # row 1, column 1 of a 4 x 4 grid
    near = score.neighbourhood_max(values, 4).reshape(4, 4)
    assert near[:3, :3].all() and not near[3].any() and not near[:, 3].any()
    assert score.neighbourhood_max(values.astype(bool), 4).sum() == 9


def composite_gallery():
    """Image 0: a beside b. Image 1: a and b far apart. Image 2: no label."""
    class_pixels = np.zeros((3, 2, 16), int)
    class_pixels[0, 0, 5], class_pixels[0, 1, 6] = 4, 4
    class_pixels[1, 0, 0], class_pixels[1, 1, 15] = 4, 4
    valid = np.full((3, 16), 10)
    valid[2] = 0
    return {"class_pixels": class_pixels, "valid_pixels": valid, "patches": 16,
            "ids": ["a", "b", "c"]}  # fmt: skip


def test_adjacency_truth_needs_the_two_classes_in_neighbouring_patches():
    g = composite_gallery()
    truth = score.adjacency_presence(g["class_pixels"], g["valid_pixels"], 0, 1, 4)
    assert truth.tolist() == [1, 0, -1]
    assert score.composite_prevalence([(0, 1)], g) == 0.5


def test_composite_map_ranks_adjacent_maps_first():
    g = composite_gallery()
    maps = (g["class_pixels"] > 0).transpose(1, 0, 2).astype(float)  # perfect maps (C, N, P)
    assert score.composite_map(maps, [(0, 1)], g, pooled=False) == 1.0
    swapped = maps[:, [1, 0, 2]]
    assert score.composite_map(swapped, [(0, 1)], g, pooled=False) == 0.5
