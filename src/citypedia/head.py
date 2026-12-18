"""Sparse heads on SAE codes: one L1-regularised logistic path per class, with an optional
graph penalty that couples atoms which co-occur.

The loss is a logistic loss on fractional patch targets with the positive and the negative
mass balanced. `fit_path` solves it along a fixed path of L1 strengths; with a graph and
rho > 0 it adds rho * lambda_max * beta' L beta, which lets atoms that never fired on the
exemplar images enter through their neighbours. `select_point` picks one path point on the
validation split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from citypedia.graph import AtomGraph, laplacian

TIE_SLACK = 1e-12


@dataclass(frozen=True)
class PathFit:
    """The path of one class. A class without positive (or negative) target mass on the
    exemplars has no path and predicts `constant` everywhere."""

    constant: float | None
    weights: np.ndarray  # (points, M) in raw code coordinates
    bias: np.ndarray  # (points,)
    lam: np.ndarray  # (points,)
    converged: np.ndarray  # (points,) bool

    @property
    def support(self) -> np.ndarray:
        return np.count_nonzero(self.weights, axis=1)


# ── Codes and design ──────────────────────────────────────────────────────────


def patch_codes(indices: np.ndarray, values: np.ndarray, features: int) -> sparse.csr_matrix:
    """Codes of one image (1 + P, width) -> CSR (P, features); row 0 (CLS) is dropped."""
    rows = np.repeat(np.arange(indices.shape[0] - 1), indices.shape[1])
    data = np.asarray(values[1:], dtype=np.float32).ravel()
    cols = np.asarray(indices[1:], dtype=np.int64).ravel()
    positive = data > 0
    return sparse.csr_matrix(
        (data[positive], (rows[positive], cols[positive])),
        shape=(indices.shape[0] - 1, features),
    )


def stack_codes(indices: np.ndarray, values: np.ndarray, features: int) -> sparse.csr_matrix:
    """Patch codes of all images as one CSR (N * P, features)."""
    rows = [patch_codes(indices[k], values[k], features) for k in range(len(indices))]
    return sparse.vstack(rows).tocsc().tocsr()


def design(
    codes: list[sparse.csr_matrix], q: np.ndarray, v: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Patches with a valid label of the exemplar images.

    codes[i] is (P, M), q[i] the class share (P,), v[i] the valid share (P,). Returns the
    inputs x, the soft targets y = q / v and weights w that give every image the same total.
    """
    rows, ys, weights = [], [], []
    for x, qi, vi in zip(codes, q, v, strict=True):
        cells = np.flatnonzero(vi > 0)
        if not len(cells):
            continue
        rows.append(x[cells].astype(np.float64))
        ys.append(np.clip(qi[cells] / vi[cells], 0.0, 1.0))
        weights.append(vi[cells] / vi[cells].sum() / len(codes))
    if not rows:
        return sparse.csr_matrix((0, 0)), np.zeros(0), np.zeros(0)
    return sparse.vstack(rows, format="csr"), np.concatenate(ys), np.concatenate(weights)


# ── Loss ──────────────────────────────────────────────────────────────────────


def balanced_terms(y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray] | float:
    """Positive and negative weights, each normalised to 1/2; a constant if one side is empty."""
    pos, neg = w * y, w * (1 - y)
    if pos.sum() <= 0:
        return 0.0
    if neg.sum() <= 0:
        return 1.0
    return 0.5 * pos / pos.sum(), 0.5 * neg / neg.sum()


def data_loss(x, pos, neg, weight, bias):
    """Balanced logistic loss with its gradients for the weights and the bias."""
    s = x @ weight + bias
    loss = pos @ np.logaddexp(0, -s) + neg @ np.logaddexp(0, s)
    p = 0.5 * (1 + np.tanh(0.5 * s))
    residual = neg * p - pos * (1 - p)
    return loss, x.T @ residual, residual.sum()


def column_scale(x: sparse.csr_matrix, w: np.ndarray) -> np.ndarray:
    """Weighted RMS of each column; 0 marks an atom that never fired on these patches."""
    return np.sqrt(np.asarray(x.multiply(x).T @ w).ravel() / w.sum())


# ── Solver ────────────────────────────────────────────────────────────────────


def soft_threshold(v: np.ndarray, t: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def _proximal(loss, beta, bias, lam, eta, reference, tolerance, max_iter):
    """Monotone accelerated proximal gradient with backtracking for loss + lam * |beta|_1.

    The bias is not penalised. A step that raises the objective restarts the momentum.
    Stops when the gradient mapping, relative to `reference`, is at most `tolerance`.
    """
    f, g, gb = loss(beta, bias)
    objective = f + lam * np.abs(beta).sum()
    yb, yc, t = beta, bias, 1.0
    fy, gy, gby = f, g, gb
    mapping = beta - soft_threshold(beta - g, lam)
    residual = max(np.abs(mapping).max(initial=0.0), abs(gb)) / reference
    for _ in range(max_iter if residual > tolerance else 0):
        eta *= 2.0
        while True:
            nb, nc = soft_threshold(yb - eta * gy, eta * lam), yc - eta * gby
            fn, gn, gbn = loss(nb, nc)
            d, dc = nb - yb, nc - yc
            if fn <= fy + gy @ d + gby * dc + (d @ d + dc * dc) / (2 * eta):
                break
            eta *= 0.5
        candidate = fn + lam * np.abs(nb).sum()
        if candidate > objective and t > 1.0:
            yb, yc, t, fy, gy, gby = beta, bias, 1.0, f, g, gb
            continue
        t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
        momentum = (t - 1) / t_next
        yb, yc = nb + momentum * (nb - beta), nc + momentum * (nc - bias)
        beta, bias, f, g, gb, t = nb, nc, fn, gn, gbn, t_next
        objective = candidate
        mapping = (beta - soft_threshold(beta - eta * g, eta * lam)) / eta
        residual = max(np.abs(mapping).max(initial=0.0), abs(gb)) / reference
        if residual <= tolerance:
            break
        fy, gy, gby = loss(yb, yc)
    return beta, bias, eta, bool(residual <= tolerance)


def _penalty(graph: AtomGraph, keep: np.ndarray) -> sparse.csr_matrix:
    """The graph Laplacian on the kept variables; variables outside the graph get no penalty."""
    position = np.searchsorted(keep, graph.nodes)
    coo = laplacian(graph.weights).tocoo()
    return sparse.csr_matrix(
        (coo.data, (position[coo.row], position[coo.col])), shape=(len(keep), len(keep))
    )


def fit_path(
    x: sparse.csr_matrix,
    y: np.ndarray,
    w: np.ndarray,
    graph: AtomGraph | None = None,
    rho: float = 0.0,
    *,
    points: int = 8,
    decades: float = 3,
    tolerance: float = 1e-6,
    max_iter: int = 10000,
) -> PathFit:
    """Heads along lam = lambda_max * 10^(-decades * j / (points - 1)), warm-started.

    Columns are scaled by their weighted RMS on the exemplar patches. With a graph penalty,
    graph nodes that never fired on the exemplars are variables too, scaled by their RMS on
    all training patches.
    """
    dim = x.shape[1]
    terms = balanced_terms(y, w) if len(y) else 0.0
    if isinstance(terms, float):
        return PathFit(terms, np.zeros((0, dim)), np.zeros(0), np.zeros(0), np.zeros(0, bool))
    pos, neg = terms
    scale = column_scale(x, w)
    penalised = graph is not None and rho != 0
    if penalised:
        unexposed = graph.nodes[scale[graph.nodes] == 0]
        scale[unexposed] = graph.scale[unexposed]
    keep = np.flatnonzero(scale > 0)
    xs = (x.tocsc()[:, keep] @ sparse.diags(1 / scale[keep])).tocsr()
    beta, bias = np.zeros(len(keep)), 0.0
    _, grad, _ = data_loss(xs, pos, neg, beta, bias)
    lam_max = float(np.abs(grad).max(initial=0.0))
    if lam_max == 0.0:
        return PathFit(None, np.zeros((1, dim)), np.zeros(1), np.zeros(1), np.ones(1, bool))
    penalty = _penalty(graph, keep) if penalised else None
    lam_graph = rho * lam_max

    def loss(b, c):
        f, g, gb = data_loss(xs, pos, neg, b, c)
        if penalty is not None:
            pb = penalty @ b
            f, g = f + lam_graph * (b @ pb), g + 2 * lam_graph * pb
        return f, g, gb

    lams = lam_max * 10.0 ** (-decades * np.arange(points) / (points - 1))
    weights, biases, converged, eta = np.zeros((points, dim)), [], [], 1.0
    for j, lam in enumerate(lams):
        beta, bias, eta, done = _proximal(loss, beta, bias, lam, eta, lam_max, tolerance, max_iter)
        weights[j, keep] = beta / scale[keep]
        biases.append(float(bias))
        converged.append(done)
    return PathFit(None, weights, np.array(biases), lams, np.array(converged))


# ── Selection ─────────────────────────────────────────────────────────────────


def select_point(fit: PathFit, metric: np.ndarray, tolerance: float) -> int:
    """Path point for one class, from its validation metric per point (NaN: undefined).

    The converged point with the fewest atoms within `tolerance` of the best value; ties go
    to the stronger penalty. Without a defined metric, the strongest point that uses an atom.
    Returns -1 if no point converged; such a head predicts nothing.
    """
    ok = np.flatnonzero(fit.converged)
    if not len(ok):
        return -1
    support, lam = fit.support, fit.lam

    def key(j):
        return support[j], -lam[j], j

    if np.isnan(metric[ok]).any():
        used = [j for j in ok if support[j] > 0]
        return int(max(used, key=lambda j: lam[j]) if used else min(ok, key=key))
    best = metric[ok].max()
    return int(min((j for j in ok if metric[j] >= best - tolerance - TIE_SLACK), key=key))


def choose_rho(values: dict[float, float | None]) -> float | None:
    """The rho with the largest validation value; a tie goes to the smaller rho."""
    valid = {rho: v for rho, v in values.items() if v is not None and np.isfinite(v)}
    if not valid:
        return None
    best = max(valid.values())
    return min(rho for rho, v in valid.items() if v == best)
