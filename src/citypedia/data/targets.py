"""From a pixel label map to patch-level targets and pixel counts.

The image is squashed onto the model input (no crop, no padding), so patch (r, c) of a
`grid` covers the same share of the original image for every input size.
"""

from __future__ import annotations

import numpy as np

from citypedia.data.datasets import IGNORE

_PATCH = 14.0


def _integral(prefix: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Integral of a piecewise-constant pixel field from the origin to fractional corners."""
    ys, xs = np.clip(ys, 0, prefix.shape[0] - 1), np.clip(xs, 0, prefix.shape[1] - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, prefix.shape[0] - 1), np.minimum(x0 + 1, prefix.shape[1] - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    return (
        prefix[np.ix_(y0, x0)] * (1 - fy) * (1 - fx)
        + prefix[np.ix_(y1, x0)] * fy * (1 - fx)
        + prefix[np.ix_(y0, x1)] * (1 - fy) * fx
        + prefix[np.ix_(y1, x1)] * fy * fx
    )


def patch_coverage(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Share of each patch area that a binary pixel mask covers, shape (patches,).

    Exact area integrals of the original mask; class ids are never interpolated.
    """
    height, width = mask.shape
    # Scale of the squash onto a model input with _PATCH pixels per patch. The result does
    # not depend on it; it fixes the floating-point rounding of the released targets.
    sy, sx = _PATCH * grid[0] / height, _PATCH * grid[1] / width
    prefix = np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys = _PATCH * np.arange(grid[0] + 1) / sy
    xs = _PATCH * np.arange(grid[1] + 1) / sx
    corner = _integral(prefix, ys, xs)
    covered = corner[1:, 1:] - corner[:-1, 1:] - corner[1:, :-1] + corner[:-1, :-1]
    return np.clip(covered * sy * sx / (_PATCH * _PATCH), 0, 1).reshape(-1)


def patch_targets(
    label: np.ndarray, classes: int, grid: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Fractional targets: q (classes, patches) and v (patches,), with 0 <= q <= v <= 1.

    v is the share of a patch with a valid label, q[c] the share labelled as class c.
    """
    valid = label != IGNORE
    v = patch_coverage(valid, grid)
    q = np.zeros((classes, v.size))
    for c in np.unique(label[valid]).tolist():
        q[c] = np.minimum(patch_coverage(label == c, grid), v)
    return q, v


def pixel_patch_index(height: int, width: int, grid: tuple[int, int]) -> np.ndarray:
    """Patch index of every original pixel: the patch that holds the pixel centre."""
    rows = np.minimum(((np.arange(height) + 0.5) * grid[0] / height).astype(int), grid[0] - 1)
    cols = np.minimum(((np.arange(width) + 0.5) * grid[1] / width).astype(int), grid[1] - 1)
    return rows[:, None] * grid[1] + cols[None, :]


def pixel_counts(
    label: np.ndarray, classes: int, grid: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels per patch for scoring: per class (classes, patches) and valid (patches,)."""
    patches = grid[0] * grid[1]
    index = pixel_patch_index(*label.shape, grid)
    valid = label != IGNORE
    flat = label[valid].astype(np.int64) * patches + index[valid]
    by_class = np.bincount(flat, minlength=classes * patches).reshape(classes, patches)
    return by_class, np.bincount(index[valid], minlength=patches)


def class_presence(label: np.ndarray, classes: int) -> np.ndarray:
    """Image-level judgment per class: 1 present, 0 absent, -1 if the image has no label."""
    valid = label != IGNORE
    if not valid.any():
        return np.full(classes, -1, dtype=np.int8)
    return (np.bincount(label[valid].astype(np.int64), minlength=classes) > 0).astype(np.int8)
