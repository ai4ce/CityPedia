from __future__ import annotations

import numpy as np
import pytest

from citypedia.data.datasets import IGNORE
from citypedia.data.targets import (
    class_presence,
    patch_coverage,
    patch_targets,
    pixel_counts,
    pixel_patch_index,
)

GRID = (4, 4)


def test_coverage_is_the_exact_area_share():
    mask = np.zeros((8, 12), bool)
    mask[:2, :3] = True  # exactly patch 0
    mask[2, 3] = True  # one of the six pixels of patch 5
    coverage = patch_coverage(mask, GRID)
    assert coverage[0] == 1 and coverage[5] == pytest.approx(1 / 6)
    assert coverage.sum() == pytest.approx(1 + 1 / 6)


def test_coverage_handles_sizes_that_the_grid_does_not_divide():
    rng = np.random.default_rng(0)
    mask = rng.random((37, 53)) < 0.3
    coverage = patch_coverage(mask, GRID)
    patch_area = (37 / 4) * (53 / 4)
    assert coverage.sum() * patch_area == pytest.approx(mask.sum())
    assert ((coverage >= 0) & (coverage <= 1)).all()


def test_targets_split_the_valid_area_between_classes():
    rng = np.random.default_rng(1)
    label = rng.integers(0, 3, (40, 60)).astype(np.int16)
    label[:10] = IGNORE
    q, v = patch_targets(label, classes=5, grid=GRID)
    assert q.shape == (5, 16) and v.shape == (16,)
    assert np.allclose(q.sum(0), v) and (q[3:] == 0).all()
    assert np.allclose(v[:4], 0) and np.allclose(v[4:], 1)


def test_pixel_counts_agree_with_the_patch_index():
    rng = np.random.default_rng(2)
    label = rng.integers(-1, 3, (30, 50)).astype(np.int16)
    by_class, valid = pixel_counts(label, classes=3, grid=GRID)
    index = pixel_patch_index(30, 50, GRID)
    assert valid.sum() == (label != IGNORE).sum() and (by_class.sum(0) == valid).all()
    assert by_class[2, 7] == ((label == 2) & (index == 7)).sum()


def test_presence_is_unknown_for_an_image_without_labels():
    assert class_presence(np.full((4, 4), IGNORE), 3).tolist() == [-1, -1, -1]
    assert class_presence(np.array([[0, 2], [IGNORE, 2]]), 3).tolist() == [1, 0, 1]
