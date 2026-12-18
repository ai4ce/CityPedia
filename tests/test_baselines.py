from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from citypedia import baselines


def test_weighted_ap_by_hand_and_with_ties():
    label = np.array([1, 0, 1, 0]).astype(bool)
    w = np.ones(4)
    assert baselines.weighted_ap(label, np.array([4.0, 3.0, 2.0, 1.0]), w) == pytest.approx(
        (1 + 2 / 3) / 2
    )
    # all scores tied: one threshold, precision = prevalence
    assert baselines.weighted_ap(label, np.zeros(4), w) == pytest.approx(0.5)
    heavy = np.array([1.0, 3.0, 1.0, 1.0])
    assert baselines.weighted_ap(label, np.array([4.0, 3.0, 2.0, 1.0]), heavy) == pytest.approx(
        0.5 * 1 + 0.5 * 2 / 5
    )


def test_the_best_atom_separates_the_class_and_gets_a_threshold():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0], float)
    x = np.zeros((8, 5))
    x[:, 1] = [0.2, 0.9, 0.8, 0.7, 0, 0, 0, 0]  # fires on the class, and once outside it
    x[:, 3] = [0.9, 0.8, 0.7, 0.1, 0, 0, 0, 0]  # ranks the class first
    atom = baselines.choose_atom(sparse.csr_matrix(x), y, np.full(8, 1 / 8))
    assert atom.index == 3 and 0.1 <= atom.threshold < 0.7
    assert baselines.choose_atom(sparse.csr_matrix(x), np.zeros(8), np.full(8, 1 / 8)) is None
    maps = baselines.atom_maps(sparse.csr_matrix(x), [atom, None], patches=4)
    assert maps.shape == (2, 2, 4) and maps[0, 0].tolist() == [0.9, 0.8, 0.7, 0.1]
    assert not maps[1].any()


def test_argmax_gives_each_patch_to_one_eligible_class():
    p = np.array([[[0.9, 0.2, 0.6]], [[0.8, 0.7, 0.6]], [[0.99, 0.99, 0.99]]])  # (C, N, P)
    mass = np.full(3, 0.5)
    masks = baselines.argmax_masks(p, mass, mass, np.array([True, True, False]))
    assert masks.sum(0).tolist() == [[1, 1, 1]] and not masks[2].any()
    assert masks[0, 0].tolist() == [True, False, True]  # the tie at 0.6 goes to the first class
    rare = baselines.argmax_masks(p, np.array([0.01, 0.5, 0.5]), np.array([0.99, 0.5, 0.5]),
                                  np.array([True, True, False]))  # fmt: skip
    assert not rare[0].any()  # a low class share on the exemplars lowers its score


def test_best_patch_mask_is_the_iou_optimum():
    rng = np.random.default_rng(0)
    valid = np.full((2, 6), 10)
    pixels = rng.integers(0, 11, (2, 6))
    mask = baselines.best_patch_mask(pixels, valid)

    def iou(m):
        return (m * pixels).sum() / (pixels.sum() + (m * (valid - pixels)).sum())

    best = max(
        iou(np.array(list(np.binary_repr(i, 12)), int).reshape(2, 6).astype(bool))
        for i in range(1, 2**12)
    )
    assert iou(mask) == pytest.approx(best)
    assert not baselines.best_patch_mask(np.zeros((2, 6), int), valid).any()


def test_prevalence_is_defined_like_ap():
    presence = np.array([[1, 1, 0, -1], [0, 1, 0, 1], [1, 1, 0, 0], [-1, 1, 0, 0]])
    values = baselines.prevalence(presence)
    assert values[0] == pytest.approx(2 / 3) and values[3] == pytest.approx(1 / 3)
    assert np.isnan(values[1]) and np.isnan(values[2])  # all positive, all negative


def test_embedding_sae_trains_and_codes_have_k_atoms(load_config):
    import torch

    from citypedia.sae import build_sae

    cfg = load_config("train.passes=3", "train.images_per_step=4")
    rng = np.random.default_rng(0)
    embeddings = baselines.unit(rng.normal(size=(24, 8)))
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1)
    node = {"_target_": "citypedia.sae.topk.TopKSAE", "dictionary_size": 16, "k": 3}
    torch.manual_seed(0)
    sae = baselines.train_embedding_sae(build_sae(node, 8), embeddings, cfg.train, 0, "cpu")
    codes = baselines.embedding_codes(sae, embeddings)
    assert codes.shape == (24, 16) and (codes.getnnz(axis=1) <= 3).all()
    torch.manual_seed(0)
    again = baselines.train_embedding_sae(build_sae(node, 8), embeddings, cfg.train, 0, "cpu")
    assert torch.equal(sae.W_enc.weight, again.W_enc.weight)
    scores = baselines.head_scores(codes, np.zeros(16), 0.0)
    assert scores.tolist() == [0.5] * 24
