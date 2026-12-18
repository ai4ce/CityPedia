from __future__ import annotations

import numpy as np
import pytest
import torch
from hydra.errors import InstantiationException

from citypedia.sae import build_sae, load_sae, save_sae
from citypedia.sae.batchtopk import calibrate_threshold
from citypedia.sae.encode import calibrate, encode_tokens, normalize

D, M, K = 16, 64, 4


def make(load_config, family: str):
    torch.manual_seed(0)
    cfg = load_config(f"sae={family}", f"sae.dictionary_size={M}", f"sae.k={K}")
    return build_sae(cfg.sae, input_dim=D), cfg


@pytest.fixture
def tokens():
    return np.random.default_rng(0).normal(size=(5, 9, D)).astype(np.float32)


def test_topk_keeps_k_atoms_and_starts_with_unit_decoder_columns(load_config):
    sae, _ = make(load_config, "topk")
    out = sae(torch.randn(10, D))
    assert ((out.z > 0).sum(-1) <= K).all() and (out.z >= 0).all()
    assert torch.allclose(sae.W_dec.weight.norm(dim=0), torch.ones(M), atol=1e-6)
    assert torch.equal(sae.W_enc.weight, sae.W_dec.weight.T)
    assert out.loss == out.reconstruction_loss  # no dead atom yet: the aux loss is zero


def test_aux_loss_fires_once_atoms_are_dead(load_config):
    sae, _ = make(load_config, "topk")
    sae.steps_inactive[:10] = sae.dead_threshold_steps
    assert sae(torch.randn(10, D)).aux_loss > 0


def test_decoder_gradient_has_no_component_along_the_atoms(load_config):
    sae, _ = make(load_config, "topk")
    sae(torch.randn(10, D)).loss.backward()
    sae.remove_parallel_gradient()
    assert (sae.W_dec.weight.grad * sae.W_dec.weight).sum(0).abs().max() < 1e-5


def test_batchtopk_trains_on_the_batch_and_infers_with_a_threshold(load_config, tokens):
    sae, _ = make(load_config, "batchtopk")
    x = torch.randn(10, D)
    assert int((sae.train()(x).z > 0).sum()) == K * 10
    with pytest.raises(RuntimeError, match="not calibrated"):
        sae.eval()(x)
    assert calibrate(sae, tokens) == K * 5 * 8  # the patch rows; row 0 is left out
    z = sae.encode(normalize(tokens[:, 1:], "cpu").flatten(0, 1))
    assert int((z > 0).sum()) == K * 40


def test_matryoshka_adds_one_loss_per_inner_prefix(load_config):
    sae, cfg = make(load_config, "matryoshka")
    assert sae.widths == [4, 8, 16, 32, 64]
    out = sae.train()(torch.randn(10, D))
    assert out.loss > out.reconstruction_loss
    with pytest.raises(InstantiationException, match="prefix widths"):
        build_sae({**cfg.sae, "group_fractions": [0.5, 0.25, 1.0]}, input_dim=D)


@pytest.mark.parametrize("family", ["topk", "batchtopk", "matryoshka"])
def test_compact_codes_equal_the_dense_activations(load_config, tokens, family):
    sae, _ = make(load_config, family)
    if family != "topk":
        calibrate(sae, tokens)
    indices, values = encode_tokens(sae, tokens, has_cls=True)
    assert indices.dtype == np.int16 and values.dtype == np.float32
    dense = np.zeros((5, 9, M), np.float32)
    np.put_along_axis(dense, indices.astype(np.int64), values, axis=-1)
    z = sae.encode(normalize(tokens, "cpu").flatten(0, 1)).reshape(5, 9, M)
    assert np.array_equal(dense, z.detach().numpy())


def test_row_zero_is_empty_for_a_backbone_without_a_cls_token(load_config, tokens):
    sae, _ = make(load_config, "topk")
    _, values = encode_tokens(sae, tokens, has_cls=False)
    assert (values[:, 0] == 0).all() and (values[:, 1:] > 0).any()


@pytest.mark.parametrize("family", ["topk", "matryoshka"])
def test_a_saved_sae_loads_with_the_same_codes(load_config, tokens, tmp_path, family):
    sae, cfg = make(load_config, family)
    if family != "topk":
        calibrate(sae, tokens)
    save_sae(sae, tmp_path, cfg.sae, dataset="tsp6k", seed=0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml", "sae.safetensors"]
    loaded = load_sae(tmp_path)
    for a, b in zip(
        encode_tokens(sae, tokens, True), encode_tokens(loaded, tokens, True), strict=True
    ):
        assert np.array_equal(a, b)


def test_threshold_keeps_tied_activations_together():
    a = torch.tensor([5.0, 4.0, 3.0, 3.0, 3.0, 2.0, 1.0, 0.0])
    assert calibrate_threshold(lambda: [a], 2) == (3.0, 2)
    assert calibrate_threshold(lambda: [a], 4) == (2.0, 5)  # 5 is nearer to 4 than 2 is
    assert calibrate_threshold(lambda: [a], 9) == (0.0, 7)
