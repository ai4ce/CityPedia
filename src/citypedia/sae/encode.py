"""Patch tokens to sparse codes."""

from __future__ import annotations

import numpy as np
import torch

from citypedia.sae.base import BaseSAE
from citypedia.sae.batchtopk import BatchTopKSAE, calibrate_threshold

CHUNK_IMAGES = 32
CALIBRATION_IMAGES = 1024


def normalize(tokens: np.ndarray, device: str) -> torch.Tensor:
    """Raw tokens -> float32 tensor with unit L2 norm per token."""
    x = torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)).to(device)
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def _pad(chunks: list[np.ndarray]) -> np.ndarray:
    width = max(chunk.shape[-1] for chunk in chunks)
    return np.concatenate(
        [np.pad(chunk, ((0, 0), (0, 0), (0, width - chunk.shape[-1]))) for chunk in chunks]
    )


@torch.no_grad()
def encode_tokens(
    sae: BaseSAE, tokens: np.ndarray, has_cls: bool, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Raw tokens (N, 1 + P, D) -> indices and values (N, 1 + P, width) of the active atoms.

    Row 0 is the CLS token. For a backbone without one (`has_cls` false) row 0 holds a pooled
    output that the SAE was not trained on, and its code is left empty. A slot with value 0
    carries no atom. Codes computed on the CPU are bit-reproducible; a GPU can swap two
    atoms whose pre-activations are almost tied.
    """
    sae = sae.eval().to(device)
    index_type = np.int16 if sae.dictionary_size <= 2**15 else np.int32
    all_indices, all_values = [], []
    for start in range(0, len(tokens), CHUNK_IMAGES):
        x = normalize(tokens[start : start + CHUNK_IMAGES], device)
        pre = sae.pre_activate(x.flatten(0, 1)).reshape(*x.shape[:2], -1)
        indices, values = sae.top_codes(pre)
        if not has_cls:
            indices[:, 0], values[:, 0] = 0, 0
        all_indices.append(indices.cpu().numpy().astype(index_type))
        all_values.append(values.cpu().numpy())
    return _pad(all_indices), _pad(all_values)


@torch.no_grad()
def calibrate(sae: BatchTopKSAE, tokens: np.ndarray, device: str = "cpu") -> int:
    """Set the inference threshold of a BatchTopK or Matryoshka SAE.

    Uses the patch rows of the first CALIBRATION_IMAGES training images and makes the mean
    number of active atoms per patch as near to k as a single threshold allows. Returns the
    number of active atoms on these patches.
    """
    tokens = tokens[:CALIBRATION_IMAGES]
    sae = sae.eval().to(device)

    def chunks():
        for start in range(0, len(tokens), CHUNK_IMAGES):
            x = normalize(tokens[start : start + CHUNK_IMAGES][:, 1:], device)
            yield sae.pre_activate(x.flatten(0, 1)).relu().cpu()

    threshold, count = calibrate_threshold(chunks, sae.k * len(tokens) * (tokens.shape[1] - 1))
    sae.threshold.fill_(threshold)
    return count
