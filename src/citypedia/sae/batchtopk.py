"""BatchTopK SAE: k active atoms per input on average over a batch (Bussmann et al., 2024).

Training keeps the k * B largest activations of a batch. Inference keeps the activations
above one threshold, which `calibrate_threshold` sets on training tokens so that the mean
number of active atoms per token is k.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import torch
from torch import Tensor

from citypedia.sae.base import BaseSAE

_BUCKET_SHIFT = 16  # histogram on the sign, the exponent and the top seven mantissa bits


class BatchTopKSAE(BaseSAE):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("threshold", torch.tensor(-1.0))  # negative: not calibrated

    def sparsify(self, pre: Tensor) -> Tensor:
        a = pre.relu()
        if not self.training:
            return a * (a > self._threshold())
        flat = a.flatten()
        top = flat.topk(min(self.k * len(a), flat.numel()))
        return torch.zeros_like(flat).scatter_(0, top.indices, top.values).reshape(a.shape)

    def top_codes(self, pre: Tensor) -> tuple[Tensor, Tensor]:
        """Active atoms under the inference rule, largest first, zero-padded to one width."""
        a = pre.relu()
        a = a * (a > self._threshold())
        top = a.topk(max(int((a > 0).sum(-1).max()), 1), dim=-1)
        return top.indices.masked_fill(top.values == 0, 0), top.values

    def _threshold(self) -> Tensor:
        if self.threshold < 0:
            raise RuntimeError("the inference threshold is not calibrated")
        return self.threshold


def _bits(values: np.ndarray) -> np.ndarray:
    """uint32 bit patterns of positive float32 values; monotonic in the value."""
    return np.asarray(values, np.float32).view(np.uint32)


def _bucket_of_rank(buckets: np.ndarray, rank: int) -> int:
    """Bucket that holds the rank-th largest value (0-based)."""
    above = 0
    for bucket in np.flatnonzero(buckets)[::-1]:
        above += int(buckets[bucket])
        if above > rank:
            return int(bucket)
    raise ValueError("rank exceeds the number of positive activations")


def _nearest(boundary: np.ndarray, above: int, target: int, positives: int) -> tuple[float, int]:
    """(threshold, count above it) nearest to the target count; ties stay together."""
    value = boundary[target - above]  # the (target + 1)-th largest activation
    strictly_above = above + int(np.searchsorted(-boundary, -value, side="left"))
    low = (float(value), strictly_above)
    if strictly_above == target:
        return low
    tied_end = above + int(np.searchsorted(-boundary, -value, side="right"))
    lower = boundary[tied_end - above :]
    high = (float(lower[0]), tied_end) if len(lower) else (0.0, positives)
    return low if target - low[1] <= high[1] - target else high


def calibrate_threshold(chunks: Callable[[], Iterable[Tensor]], target: int) -> tuple[float, int]:
    """The float32 threshold whose count of larger activations is nearest to `target`.

    `chunks()` yields float32 activations relu(pre) in a fixed order and is called twice, so
    the activations never have to fit in memory. Returns the threshold and its count.
    """
    buckets = np.zeros(2**16, np.int64)
    positives = 0
    for a in chunks():
        values = a[a > 0].detach().numpy()
        positives += len(values)
        buckets += np.bincount(_bits(values) >> _BUCKET_SHIFT, minlength=2**16)
    if positives <= target:
        return 0.0, positives
    first = _bucket_of_rank(buckets, target)
    last = _bucket_of_rank(buckets, target - 1)
    below = np.flatnonzero(buckets[:first])
    start = int(below[-1]) if len(below) else first
    above = int(buckets[last + 1 :].sum())
    kept = []
    for a in chunks():
        values = a[a > 0].detach().numpy()
        key = _bits(values) >> _BUCKET_SHIFT
        kept.append(values[(key >= start) & (key <= last)])
    boundary = np.sort(np.concatenate(kept))[::-1]
    return _nearest(boundary, above, target, positives)
