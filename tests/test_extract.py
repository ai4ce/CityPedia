from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from citypedia.run.extract import extract_role


class FakeBackbone:
    """Tokens and embeddings that encode the mean colour of each image."""

    def preprocess(self, image):
        return torch.from_numpy(np.asarray(image.convert("RGB"), np.float32)).permute(2, 0, 1)

    def patch_tokens(self, pixels):
        return pixels.mean((1, 2, 3))[:, None, None].expand(-1, 5, 3)

    def prepare_embedding(self, image):
        return float(np.asarray(image).mean())

    def embed_images(self, items):
        return torch.tensor([[item] * 2 for item in items])


def test_tokens_and_embeddings_follow_the_order_of_the_files(tmp_path):
    files = []
    for k in range(40):  # more than one batch
        files.append(tmp_path / f"{k}.png")
        Image.new("RGB", (4, 4), (k, k, k)).save(files[-1])
    tokens, embeddings = tmp_path / "tokens/R.npy", tmp_path / "embeddings/R.npy"
    extract_role(FakeBackbone(), files, tokens, embeddings, (5, 3), workers=0)
    saved = np.load(tokens)
    assert saved.shape == (40, 5, 3) and saved.dtype == np.float32
    assert saved[:, 0, 0].tolist() == list(range(40))
    assert np.load(embeddings)[:, 0].tolist() == list(range(40))
    assert not tokens.with_suffix(".tmp.npy").exists()


def test_only_the_requested_product_is_written(tmp_path):
    file = tmp_path / "0.png"
    Image.new("RGB", (4, 4)).save(file)
    extract_role(FakeBackbone(), [file], None, tmp_path / "e.npy", (5, 3), workers=0)
    assert (tmp_path / "e.npy").exists() and not list(tmp_path.glob("*.tmp.npy"))
