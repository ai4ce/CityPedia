"""From head outputs to patch decisions, image scores and the reported metrics."""

from __future__ import annotations

import numpy as np
from scipy import sparse

THRESHOLD = 0.5


def top_patches(patches: int) -> int:
    """Patches pooled into an image score: 1/64 of the grid (4 of 256, 16 of 1,024)."""
    return round(patches / 64)


def patch_probabilities(
    x: sparse.csr_matrix, weights: np.ndarray, bias: np.ndarray, constant: np.ndarray, patches: int
) -> np.ndarray:
    """Sigmoid maps (C, N, P) of C heads on stacked patch codes x (N * P, M).

    weights is (M, C). A class with a finite `constant` has no head and predicts it.
    """
    s = x @ weights + bias
    p = (0.5 * (1 + np.tanh(0.5 * np.asarray(s)))).T.reshape(len(bias), -1, patches)
    fixed = np.isfinite(constant)
    p[fixed] = constant[fixed, None, None]
    return p


def image_scores(probabilities: np.ndarray, top: int) -> np.ndarray:
    """Mean of the `top` largest patch probabilities, (..., N, P) -> (..., N)."""
    return np.sort(probabilities, axis=-1)[..., -top:].mean(-1)


def grounding_counts(
    decisions: np.ndarray, class_pixels: np.ndarray, valid_pixels: np.ndarray
) -> np.ndarray:
    """TP, FP and FN pixels per class, (C, 3), pooled over images.

    decisions is (C, N, P) bool; a pixel takes the decision of the patch that holds its
    centre. class_pixels is (N, C, P), valid_pixels (N, P).
    """
    pixels = class_pixels.transpose(1, 0, 2).astype(np.int64)
    tp = (decisions * pixels).sum((1, 2))
    fp = (decisions * valid_pixels[None].astype(np.int64)).sum((1, 2)) - tp
    fn = pixels.sum((1, 2)) - tp
    return np.stack([tp, fp, fn], -1)


def iou(counts: np.ndarray) -> np.ndarray:
    """Per-class IoU from (C, 3) counts; NaN for a class without ground-truth pixels."""
    tp, fp, fn = counts.T.astype(np.float64)
    return np.divide(tp, tp + fp + fn, out=np.full(len(tp), np.nan), where=tp + fn > 0)


def recall(counts: np.ndarray) -> np.ndarray:
    """Per-class pixel recall; NaN for a class without ground-truth pixels."""
    tp, _, fn = counts.T.astype(np.float64)
    return np.divide(tp, tp + fn, out=np.full(len(tp), np.nan), where=tp + fn > 0)


def macro(values: np.ndarray) -> float:
    """Mean over the defined entries; NaN if none is defined."""
    defined = values[np.isfinite(values)]
    return float(defined.mean()) if len(defined) else float("nan")


def average_precision(scores: np.ndarray, presence: np.ndarray, image_ids: list[str]) -> float:
    """AP of ranking the gallery by score (ties by image id) for one class.

    presence is 1, 0 or -1 (unknown; such images are left out). NaN unless the gallery has
    both a positive and a negative image.
    """
    ids = np.asarray(image_ids)
    order = np.lexsort((ids, -np.asarray(scores, np.float64)))
    judged = presence[order]
    judged = judged[judged >= 0]
    positives = int(judged.sum())
    if positives == 0 or positives == len(judged):
        return float("nan")
    hits = np.cumsum(judged)
    return float((hits / np.arange(1, len(judged) + 1))[judged == 1].sum() / positives)


def class_ap(
    scores: np.ndarray, presence: np.ndarray, image_ids: list[str], empty: np.ndarray
) -> np.ndarray:
    """AP per class, (C,). A class whose head is empty returns nothing and scores 0."""
    values = np.array(
        [average_precision(scores[c], presence[:, c], image_ids) for c in range(len(scores))]
    )
    values[empty & np.isfinite(values)] = 0.0
    return values


# ── Composite queries "a next to b" ───────────────────────────────────────────


def neighbourhood_max(values: np.ndarray, grid: int) -> np.ndarray:
    """Max of each patch and its 8 neighbours on the grid; values (..., P)."""
    x = values.reshape(*values.shape[:-1], grid, grid)
    fill = False if x.dtype == bool else -np.inf
    padded = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)], constant_values=fill)
    shifted = [padded[..., i : i + grid, j : j + grid] for i in range(3) for j in range(3)]
    return np.max(shifted, axis=0).reshape(values.shape)


def composed_map(map_a: np.ndarray, map_b: np.ndarray, grid: int) -> np.ndarray:
    """Per patch, the smaller of a here and the largest b in the 3 x 3 neighbourhood."""
    return np.minimum(map_a, neighbourhood_max(map_b, grid))


def adjacency_presence(
    class_pixels: np.ndarray, valid_pixels: np.ndarray, a: int, b: int, grid: int
) -> np.ndarray:
    """Image-level truth of "a next to b": 1, 0, or -1 for an image without labels.

    An image is positive if some patch holds a pixel of a and its 3 x 3 neighbourhood holds
    a pixel of b. class_pixels is (N, C, P), valid_pixels (N, P).
    """
    near_b = neighbourhood_max(class_pixels[:, b] > 0, grid)
    positive = np.where(near_b, class_pixels[:, a], 0).sum(-1) > 0
    return np.where(valid_pixels.sum(-1) > 0, positive, -1).astype(np.int8)


def composite_map(
    maps: np.ndarray, pairs: list[tuple[int, int]], gallery: dict, pooled: bool
) -> float:
    """mAP over the composite queries, from per-class patch maps (C, N, P).

    The image score of a query is the top-patch mean of the composed map (`pooled`, for
    probabilities) or its mean (the share of patches, for binary maps).
    """
    grid = int(round(gallery["patches"] ** 0.5))
    values = []
    for a, b in pairs:
        composed = composed_map(maps[a], maps[b], grid)
        scores = (
            image_scores(composed, top_patches(gallery["patches"]))
            if pooled
            else composed.mean(-1)
        )
        truth = adjacency_presence(gallery["class_pixels"], gallery["valid_pixels"], a, b, grid)
        values.append(average_precision(scores, truth, gallery["ids"]))
    return macro(np.array(values))


def composite_prevalence(pairs: list[tuple[int, int]], gallery: dict) -> float:
    """Mean share of positive images over the composite queries: the random baseline."""
    grid = int(round(gallery["patches"] ** 0.5))
    shares = []
    for a, b in pairs:
        truth = adjacency_presence(gallery["class_pixels"], gallery["valid_pixels"], a, b, grid)
        shares.append((truth == 1).sum() / (truth >= 0).sum())
    return float(np.mean(shares))
