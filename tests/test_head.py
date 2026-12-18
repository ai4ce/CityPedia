from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from citypedia.graph import AtomGraph
from citypedia.head import (
    PathFit,
    balanced_terms,
    choose_rho,
    design,
    fit_path,
    patch_codes,
    select_point,
    stack_codes,
)

M = 12


def problem(seed: int = 0):
    """Atom 0 marks the class; atom 1 is its neighbour and never fires on the exemplars."""
    rng = np.random.default_rng(seed)
    dense = (rng.random((3, 16, M)) < 0.25) * rng.random((3, 16, M))
    dense[..., 1] = 0
    y = (rng.random((3, 16)) < 0.4).astype(float)
    dense[..., 0] = y * (0.5 + rng.random((3, 16)))
    codes = [sparse.csr_matrix(image.astype(np.float32)) for image in dense]
    v = np.ones((3, 16))
    v[0, :4] = 0  # four patches without a label
    return codes, y * v, v


def graph() -> AtomGraph:
    weights = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(M, M))
    return AtomGraph(np.arange(M), np.full(M, 0.5, np.float32), weights)


def test_design_uses_labelled_patches_and_weights_images_equally():
    codes, q, v = problem()
    x, y, w = design(codes, q, v)
    assert x.shape == (44, M) and set(np.unique(y)) <= {0.0, 1.0}
    assert w.sum() == pytest.approx(1) and w[:12].sum() == pytest.approx(1 / 3)


def test_a_class_without_positive_mass_is_constant():
    codes, q, v = problem()
    assert balanced_terms(np.zeros(5), np.ones(5)) == 0.0
    assert balanced_terms(np.ones(5), np.ones(5)) == 1.0
    fit = fit_path(*design(codes, np.zeros_like(q), v))
    assert fit.constant == 0.0 and len(fit.bias) == 0


def test_the_path_starts_empty_and_finds_the_class_atom():
    codes, q, v = problem()
    fit = fit_path(*design(codes, q, v))
    assert fit.constant is None and fit.converged.all()
    assert fit.support[0] == 0 and (np.diff(fit.lam) < 0).all()
    assert fit.lam[-1] == pytest.approx(fit.lam[0] * 1e-3)
    assert fit.weights[1, 0] > 0 and fit.support[1] == 1
    assert not fit.weights[:, 1].any()  # an atom that never fired stays out without a graph


def test_rho_zero_is_exactly_the_sparse_head():
    codes, q, v = problem()
    plain, with_graph = (
        fit_path(*design(codes, q, v)),
        fit_path(*design(codes, q, v), graph(), 0.0),
    )
    assert np.array_equal(plain.weights, with_graph.weights)
    assert np.array_equal(plain.bias, with_graph.bias)


def test_the_graph_brings_in_an_unseen_neighbour():
    codes, q, v = problem()
    fit = fit_path(*design(codes, q, v), graph(), 1.0)
    assert fit.converged.all()
    assert (fit.weights[-1, 1] > 0) and (fit.weights[-1, 0] > 0)


def path(support, converged=None) -> PathFit:
    n = len(support)
    weights = np.zeros((n, 8))
    for j, k in enumerate(support):
        weights[j, :k] = 1
    lam = 10.0 ** -np.arange(n)
    converged = np.ones(n, bool) if converged is None else np.array(converged)
    return PathFit(None, weights, np.zeros(n), lam, converged)


def test_selection_prefers_fewer_atoms_within_the_tolerance():
    fit = path([0, 1, 3, 6])
    assert select_point(fit, np.array([0.0, 0.50, 0.505, 0.51]), 0.01) == 1
    assert select_point(fit, np.array([0.0, 0.40, 0.505, 0.51]), 0.01) == 2
    assert (
        select_point(path([0, 1, 3, 6], [1, 0, 1, 1]), np.array([0.0, 0.9, 0.5, 0.5]), 0.01) == 2
    )


def test_selection_without_a_metric_or_a_converged_point():
    nan = np.full(4, np.nan)
    assert select_point(path([0, 1, 3, 6]), nan, 0.01) == 1  # strongest point that uses an atom
    assert select_point(path([0, 0, 0, 0]), nan, 0.01) == 0
    assert select_point(path([0, 1, 3, 6], [0, 0, 0, 0]), nan, 0.01) == -1


def test_rho_ties_go_to_the_smaller_value():
    assert choose_rho({0.1: 0.5, 1.0: 0.7, 10.0: 0.7}) == 1.0
    assert choose_rho({0.1: None, 1.0: 0.2}) == 1.0
    assert choose_rho({0.1: None}) is None


def test_codes_drop_the_cls_row_and_empty_slots():
    indices = np.array([[[3, 0]], [[5, 2]], [[7, 0]]], np.int16).reshape(1, 3, 2)
    values = np.array([[9.0, 0.0], [1.0, 2.0], [4.0, 0.0]], np.float32).reshape(1, 3, 2)
    one = patch_codes(indices[0], values[0], M).toarray()
    assert one.shape == (2, M) and one[0, 5] == 1 and one[0, 2] == 2 and one[1, 7] == 4
    assert one.sum() == 7  # the CLS row and the zero-valued slots are gone
    assert np.array_equal(stack_codes(indices, values, M).toarray(), one)
