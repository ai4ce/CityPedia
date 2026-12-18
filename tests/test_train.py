from __future__ import annotations

import numpy as np
import torch

from citypedia.sae import build_sae
from citypedia.sae.train import geometric_median, image_batches, learning_rate, train_sae


def test_every_pass_visits_every_image_once_in_a_seeded_order():
    steps = list(image_batches(images=10, passes=3, images_per_step=4, seed=7))
    assert [len(images) for _, images in steps] == [4, 4, 2] * 3
    passes = [torch.cat([images for p, images in steps if p == k]) for k in range(3)]
    assert all(sorted(order.tolist()) == list(range(10)) for order in passes)
    assert passes[0].tolist() != passes[1].tolist()
    again = [images.tolist() for _, images in image_batches(10, 3, 4, 7)]
    assert again == [images.tolist() for _, images in steps]


def test_warm_up_reaches_the_base_rate_at_step_four():
    assert [learning_rate(s, 1.0, 5) for s in (1, 2, 3, 4, 5, 100)] == [0.4, 0.6, 0.8, 1, 1, 1]


def test_geometric_median_resists_an_outlier():
    points = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [100.0, 100.0]])
    assert geometric_median(points).norm() < 0.2 < points.mean(0).norm()


def train(load_config, tokens, seed=0, has_cls=True, family="topk"):
    cfg = load_config(
        f"sae={family}", "sae.dictionary_size=32", "sae.k=4", "train.passes=6",
        "train.lr=0.01", "train.images_per_step=4",
    )  # fmt: skip
    torch.manual_seed(seed)
    sae = build_sae(cfg.sae, input_dim=tokens.shape[-1])
    return sae, train_sae(sae, tokens, has_cls, cfg.train, seed, "cpu")


def test_training_lowers_the_loss_and_keeps_unit_decoder_columns(load_config):
    rng = np.random.default_rng(0)
    atoms = rng.normal(size=(6, 8)).astype(np.float32)
    tokens = (rng.random((40, 5, 6)) < 0.3).astype(np.float32) @ atoms + 0.01
    sae, losses = train(load_config, tokens)
    assert len(losses) == 6 and losses[-1] < 0.8 * losses[0]
    assert torch.allclose(sae.W_dec.weight.norm(dim=0), torch.ones(32), atol=1e-5)
    again, _ = train(load_config, tokens)
    assert torch.equal(sae.W_enc.weight, again.W_enc.weight)
    other, _ = train(load_config, tokens, seed=1)
    assert not torch.equal(sae.W_enc.weight, other.W_enc.weight)


def test_row_zero_is_not_a_target_without_a_cls_token(load_config):
    rng = np.random.default_rng(1)
    tokens = rng.normal(size=(20, 5, 8)).astype(np.float32)
    changed = tokens.copy()
    changed[:, 0] = 99.0  # only the pooled row differs
    a, _ = train(load_config, tokens, has_cls=False, family="matryoshka")
    b, _ = train(load_config, changed, has_cls=False, family="matryoshka")
    assert torch.equal(a.W_dec.weight, b.W_dec.weight)
