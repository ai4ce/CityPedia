"""Train an SAE on the patch tokens of the training images.

One optimizer step sees all tokens of `images_per_step` whole images. Each pass visits every
image once, in an order drawn from the seed and the pass number, so a run is a function of
the tokens, the config and the seed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
import torch
from omegaconf import DictConfig

from citypedia.sae.base import BaseSAE
from citypedia.sae.encode import normalize

log = logging.getLogger(__name__)
INITIALIZATION_IMAGES = 64


@torch.no_grad()
def geometric_median(points: torch.Tensor, max_iter: int = 100, tol: float = 1e-5) -> torch.Tensor:
    """Weiszfeld iteration for the point that minimises the summed distance to `points`."""
    guess = points.mean(0)
    for _ in range(max_iter):
        previous = guess
        weights = 1.0 / torch.norm(points - guess, dim=1).clamp_min(1e-8)
        weights = weights / weights.sum()
        guess = (weights.unsqueeze(1) * points).sum(0)
        if torch.norm(guess - previous) < tol:
            break
    return guess


def image_batches(images: int, passes: int, images_per_step: int, seed: int) -> Iterator[tuple]:
    """(pass, image indices) of every optimizer step; the last step of a pass may be short."""
    for index in range(passes):
        order = torch.randperm(images, generator=torch.Generator().manual_seed(seed + index))
        for start in range(0, images, images_per_step):
            yield index, order[start : start + images_per_step]


def learning_rate(step: int, base: float, warmup_steps: int) -> float:
    """Linear warm-up over the first steps (step counts from 1), then constant."""
    return base * (step + 1) / warmup_steps if step < warmup_steps else base


def train_sae(
    sae: BaseSAE, tokens: np.ndarray, has_cls: bool, recipe: DictConfig, seed: int, device: str
) -> list[float]:
    """Train in place on raw tokens (N, 1 + P, D); returns the mean loss of every pass.

    Tokens get unit L2 norm. Row 0 is a training target only if it is a CLS token. The
    decoder bias starts at the geometric median of the first images. After each step the
    decoder columns are renormalised.
    """
    first = 0 if has_cls else 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sae = sae.to(device).train()
    start = normalize(tokens[:INITIALIZATION_IMAGES][:, first:], "cpu").flatten(0, 1)
    sae.W_dec.bias.data = geometric_median(start.to(device))
    optimizer = torch.optim.Adam(sae.parameters(), lr=recipe.lr)
    losses, total, steps, current = [], 0.0, 0, 0
    batches = image_batches(len(tokens), recipe.passes, recipe.images_per_step, seed)
    for step, (index, images) in enumerate(batches, 1):
        if index != current:
            losses.append(total / steps)
            log.info("pass %d of %d: loss %.6f", current + 1, recipe.passes, losses[-1])
            total, steps, current = 0.0, 0, index
        x = normalize(tokens[images.numpy()][:, first:], "cpu").flatten(0, 1).to(device)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, recipe.lr, recipe.warmup_steps)
        out = sae(x)
        if not torch.isfinite(out.loss):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        out.loss.backward()
        sae.remove_parallel_gradient()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), recipe.gradient_clip_norm)
        optimizer.step()
        optimizer.zero_grad()
        sae.normalize_decoder()
        sae.update_dead_tracker(out.z)
        total, steps = total + float(out.loss.detach()), steps + 1
    losses.append(total / steps)
    log.info("pass %d of %d: loss %.6f", current + 1, recipe.passes, losses[-1])
    return losses
