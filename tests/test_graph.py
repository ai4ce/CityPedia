from __future__ import annotations

import numpy as np
from scipy import sparse

from citypedia.graph import AtomGraph, cooccurrence_graph, laplacian, top_kappa


def codes() -> sparse.csr_matrix:
    """Atoms 0 and 1 always fire together, atom 2 alone, atom 3 on a single patch."""
    dense = np.zeros((40, 5), np.float32)
    dense[:10, 0] = dense[:10, 1] = 1.5
    dense[10:30, 2] = 0.5
    dense[30, 3] = 2.0
    return sparse.csr_matrix(dense)


def test_atoms_that_fire_together_are_linked():
    graph = cooccurrence_graph(codes(), kappa=10, node_floor=5)
    assert graph.nodes.tolist() == [0, 1, 2]  # atom 3 is below the floor, atom 4 never fires
    weights = graph.weights.toarray()
    assert weights[0, 1] == weights[1, 0]
    assert np.isclose(weights[0, 1], np.log(40 / 10))  # PMI of a perfect pair
    assert weights[2].sum() == 0
    assert np.allclose(
        graph.scale[:3], [np.sqrt(1.5**2 * 10 / 40)] * 2 + [np.sqrt(0.25 * 20 / 40)]
    )


def test_top_kappa_keeps_the_strongest_neighbours_and_stays_symmetric():
    rng = np.random.default_rng(0)
    dense = np.triu(rng.random((12, 12)), 1)
    kept = top_kappa(sparse.csr_matrix(dense + dense.T), kappa=3).toarray()
    assert np.array_equal(kept, kept.T)
    full = dense + dense.T
    for i in range(12):
        assert set(np.argsort(-full[i])[:3]) <= set(np.flatnonzero(kept[i]))


def test_laplacian_is_positive_semidefinite_and_zero_on_isolated_nodes():
    lap = laplacian(cooccurrence_graph(codes(), 10, 5).weights).toarray()
    assert np.linalg.eigvalsh(lap).min() > -1e-12
    assert not lap[2].any() and not lap[:, 2].any()
    assert np.allclose(lap[:2, :2], [[1, -1], [-1, 1]])


def test_a_graph_survives_a_round_trip(tmp_path):
    graph = cooccurrence_graph(codes(), 10, 5)
    graph.save(tmp_path / "graph.npz")
    loaded = AtomGraph.load(tmp_path / "graph.npz")
    assert np.array_equal(loaded.nodes, graph.nodes) and np.array_equal(loaded.scale, graph.scale)
    assert (loaded.weights != graph.weights).nnz == 0
