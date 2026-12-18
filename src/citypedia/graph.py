"""Co-occurrence graph of SAE atoms, built from training codes without any label."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class AtomGraph:
    nodes: np.ndarray  # atom ids that are graph nodes, ascending
    scale: np.ndarray  # RMS activation of every atom over the training patches, (M,)
    weights: sparse.csr_matrix  # symmetric edge weights between nodes, (nodes, nodes)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        w = self.weights
        np.savez_compressed(
            path, nodes=self.nodes, scale=self.scale, data=w.data, indices=w.indices,
            indptr=w.indptr,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> AtomGraph:
        z = np.load(path)
        n = len(z["nodes"])
        weights = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(n, n))
        return cls(z["nodes"], z["scale"], weights)


def top_kappa(weights: sparse.csr_matrix, kappa: int) -> sparse.csr_matrix:
    """Keep the kappa largest entries of each row (ties by index), then symmetrise by max."""
    rows, cols, vals = [], [], []
    for i in range(weights.shape[0]):
        lo, hi = weights.indptr[i], weights.indptr[i + 1]
        c, v = weights.indices[lo:hi], weights.data[lo:hi]
        if len(v) > kappa:
            keep = np.lexsort((c, -v))[:kappa]
            c, v = c[keep], v[keep]
        rows.append(np.full(len(v), i))
        cols.append(c)
        vals.append(v)
    kept = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=weights.shape
    )
    return kept.maximum(kept.T).tocsr()


def cooccurrence_graph(codes: sparse.csr_matrix, kappa: int, node_floor: int) -> AtomGraph:
    """Positive PMI of two atoms being active on the same patch, kappa neighbours per atom.

    `codes` holds the patch codes of all training images, (patches, M). An atom is a node if
    it is active on at least `node_floor` patches.
    """
    binary = codes.copy()
    binary.data = np.ones_like(binary.data, dtype=np.float32)
    counts = np.asarray(binary.sum(0)).ravel()
    nodes = np.flatnonzero(counts >= node_floor)
    sub = binary[:, nodes].tocsr()
    pairs = (sub.T @ sub).tocoo()
    off = pairs.row != pairs.col
    row, col, joint = pairs.row[off], pairs.col[off], pairs.data[off].astype(np.float64)
    node_counts = counts[nodes].astype(np.float64)
    pmi = (
        np.log(joint)
        + np.log(binary.shape[0])
        - np.log(node_counts[row])
        - np.log(node_counts[col])
    )
    keep = pmi > 0
    n = len(nodes)
    weights = sparse.csr_matrix((pmi[keep], (row[keep], col[keep])), shape=(n, n))
    scale = np.sqrt(np.asarray(codes.multiply(codes).sum(0)).ravel() / codes.shape[0])
    return AtomGraph(nodes, scale, top_kappa(weights, kappa))


def laplacian(weights: sparse.csr_matrix) -> sparse.csr_matrix:
    """Symmetric normalised Laplacian; a node without an edge has a zero row and column."""
    degree = np.asarray(weights.sum(1)).ravel()
    inverse = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    scale = sparse.diags(inverse)
    adjacency = (scale @ weights @ scale).tocsr()
    return (sparse.diags((degree > 0).astype(np.float64)) - adjacency).tocsr()
