"""Baselines that the heads are compared with.

- best atom: no head; per class the single SAE atom that ranks the exemplar patches best.
- argmax: every patch goes to the one class whose sparse head scores highest.
- ground truth at patch resolution: the best mask any patch-level method can reach.
- random: the expected AP of a random ranking, which is the class prevalence.
- DN-CBM-style: an SAE on the output embeddings of the images, probed with image labels.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from scipy import sparse

from citypedia.sae.base import BaseSAE
from citypedia.sae.train import geometric_median

POSITIVE = 0.5
DECILES = tuple(range(10, 100, 10))


class Atom(NamedTuple):
    index: int
    threshold: float


# ── Best atom ─────────────────────────────────────────────────────────────────


def weighted_ap(label: np.ndarray, score: np.ndarray, weight: np.ndarray) -> float:
    """Average precision with sample weights; tied scores form one threshold."""
    order = np.argsort(score, kind="mergesort")[::-1]
    label, score, weight = label[order], score[order], weight[order]
    last = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]  # last index of each tie
    tp = np.cumsum(label * weight)[last]
    fp = np.cumsum((1 - label) * weight)[last]
    precision, recall = tp / (tp + fp), tp / tp[-1]
    # summed from the lowest threshold up, the order scikit-learn uses: near-ties between
    # atoms then resolve as they did for the released results
    return float(-np.sum(np.diff(np.r_[recall[::-1], 0.0]) * precision[::-1]))


def best_threshold(activation: np.ndarray, label: np.ndarray, weight: np.ndarray) -> float:
    """0 or a decile of the nonzero activations: the cut with the best weighted patch IoU."""
    nonzero = activation[activation > 0]
    candidates = (
        {0.0, *(float(np.percentile(nonzero, p)) for p in DECILES)} if len(nonzero) else {0.0}
    )
    best, chosen = -1.0, 0.0
    for t in sorted(candidates):
        predicted = activation > t
        union = float((weight * (predicted | label)).sum())
        value = float((weight * (predicted & label)).sum()) / union if union > 0 else 0.0
        if value > best:
            best, chosen = value, t
    return chosen


def choose_atom(x: sparse.csr_matrix, y: np.ndarray, w: np.ndarray) -> Atom | None:
    """The atom with the highest weighted AP on the exemplar patches (ties: lower index).

    Candidates are the atoms active on a positive patch (target at least 0.5). None if the
    class has no positive patch.
    """
    label = y >= POSITIVE
    if not label.any():
        return None
    x = x.tocsc()
    best, atom = -1.0, None
    for f in np.unique(x[label].nonzero()[1]):
        ap = weighted_ap(label, x[:, f].toarray().ravel(), w)
        if ap > best:
            best, atom = ap, int(f)
    if atom is None:
        return None
    return Atom(atom, best_threshold(x[:, atom].toarray().ravel(), label, w))


def atom_maps(codes: sparse.csr_matrix, atoms: list[Atom | None], patches: int) -> np.ndarray:
    """Activation maps (C, N, P) of the chosen atoms on stacked codes; zero without an atom."""
    columns = codes.tocsc()
    maps = np.zeros((len(atoms), codes.shape[0] // patches, patches))
    for c, atom in enumerate(atoms):
        if atom is not None:
            maps[c] = columns[:, atom.index].toarray().reshape(-1, patches)
    return maps


# ── Argmax over heads ─────────────────────────────────────────────────────────


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def argmax_masks(
    probabilities: np.ndarray, positive_mass: np.ndarray, negative_mass: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """One class per patch, (C, N, P) bool.

    The heads are fit with balanced classes, so the logit of each head is shifted by the
    logit of the class share on the exemplars before the classes are compared. A class
    without a head is not eligible.
    """
    total = positive_mass + negative_mass
    prior = np.divide(positive_mass, total, out=np.zeros_like(positive_mass), where=total > 0)
    score = _logit(probabilities) + _logit(prior)[:, None, None]
    score[~eligible] = -np.inf
    winner = score.argmax(0)
    return np.stack([winner == c for c in range(len(prior))])


# ── Ground truth at patch resolution ──────────────────────────────────────────


def best_patch_mask(class_pixels: np.ndarray, valid_pixels: np.ndarray) -> np.ndarray:
    """The patch mask with the largest pixel IoU for one class, over a whole gallery.

    class_pixels and valid_pixels are (N, P). Patches are taken in the order of their class
    share until the IoU stops growing, which is a cut of the share at IoU* / (1 + IoU*).
    """
    a, m = class_pixels.astype(np.int64), valid_pixels.astype(np.int64)
    total = int(a.sum())
    if total == 0:
        return np.zeros(a.shape, dtype=bool)
    cells = np.flatnonzero(a.ravel() > 0)
    hit, miss = a.ravel()[cells], (m - a).ravel()[cells]
    order = np.argsort(-hit / (hit + miss), kind="stable")
    best = float((np.cumsum(hit[order]) / (total + np.cumsum(miss[order]))).max())
    return a > best / (1 + best) * m


# ── Random ────────────────────────────────────────────────────────────────────


def prevalence(presence: np.ndarray) -> np.ndarray:
    """Share of positive images among the judged ones, per class (C,).

    NaN unless the class has both a positive and a negative image, as for AP.
    """
    judged = (presence >= 0).sum(0)
    positive = (presence == 1).sum(0)
    informative = (positive > 0) & (positive < judged)
    return np.divide(positive, judged, out=np.full(len(judged), np.nan), where=informative)


# ── DN-CBM-style: an SAE on output embeddings ─────────────────────────────────


def train_embedding_sae(
    sae: BaseSAE, embeddings: np.ndarray, recipe, seed: int, device: str
) -> BaseSAE:
    """Train in place on unit-norm image embeddings (N, E), one vector per image."""
    rng = np.random.default_rng(seed)
    data = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
    sae = sae.to(device).train()
    sae.W_dec.bias.data = geometric_median(data).to(torch.float32)
    optimizer = torch.optim.Adam(sae.parameters(), lr=recipe.lr)
    step = 0
    for _ in range(recipe.passes):
        order = torch.as_tensor(rng.permutation(len(data)), device=device)
        for start in range(0, len(data), recipe.images_per_step):
            for group in optimizer.param_groups:
                group["lr"] = recipe.lr * min(1.0, (step + 1) / recipe.warmup_steps)
            out = sae(data[order[start : start + recipe.images_per_step]])
            optimizer.zero_grad(set_to_none=True)
            out.loss.backward()
            sae.remove_parallel_gradient()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), recipe.gradient_clip_norm)
            optimizer.step()
            sae.normalize_decoder()
            sae.update_dead_tracker(out.z.detach())
            step += 1
    return sae.eval()


@torch.no_grad()
def embedding_codes(sae: BaseSAE, embeddings: np.ndarray) -> sparse.csr_matrix:
    """Codes (N, M) of unit-norm image embeddings."""
    z = sae.eval().cpu().encode(torch.as_tensor(embeddings, dtype=torch.float32))
    return sparse.csr_matrix(z.numpy().astype(np.float64))


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def head_scores(x: sparse.csr_matrix, weight: np.ndarray, bias: float) -> np.ndarray:
    """Logistic probability of one image-level head on the rows of x."""
    return 0.5 * (1 + np.tanh(0.5 * (np.asarray(x @ weight).ravel() + bias)))
