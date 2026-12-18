"""Extract the patch tokens and the output embeddings of every image with a backbone.

    uv run python -m citypedia.run.extract dataset=tsp6k backbone=clip_vitl14

Per role it writes `tokens/<role>.npy`, raw float32 tokens (N, 1 + P, D) in the order of the
split list, and `embeddings/<role>.npy`, the unit-norm output embeddings (N, E) that the
image-level baselines use. Needs a GPU for a whole dataset.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from citypedia.backbones import build_backbone
from citypedia.backbones.base import Backbone
from citypedia.data.datasets import PARTS, DatasetSpec, discover
from citypedia.paths import CONF_DIR, Paths
from citypedia.run.common import read_ids

log = logging.getLogger(__name__)
BATCH = 32


class _Images(Dataset):
    def __init__(self, files: list[Path], backbone: Backbone, tokens: bool, embed: bool) -> None:
        self.files, self.backbone, self.tokens, self.embed = files, backbone, tokens, embed

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, k: int) -> tuple:
        """(model input for the tokens, prepared input for the output embedding)."""
        with Image.open(self.files[k]) as image:
            pixels = self.backbone.preprocess(image) if self.tokens else None
            upright = ImageOps.exif_transpose(image).convert("RGB") if self.embed else None
        return pixels, self.backbone.prepare_embedding(upright) if self.embed else None


def _collate(items: list[tuple]) -> tuple[list, list]:
    return [pixels for pixels, _ in items], [item for _, item in items]


def extract_role(
    backbone: Backbone, files: list[Path], tokens: Path | None, embeddings: Path | None,
    shape: tuple[int, int], workers: int,
) -> None:  # fmt: skip
    """Write the products whose path is given; each file appears only when it is complete."""
    data = _Images(files, backbone, tokens is not None, embeddings is not None)
    loader = DataLoader(data, batch_size=BATCH, num_workers=workers, collate_fn=_collate)
    token_file = vectors = None
    if tokens is not None:
        tokens.parent.mkdir(parents=True, exist_ok=True)
        token_file = np.lib.format.open_memmap(
            tokens.with_suffix(".tmp.npy"), "w+", np.float32, (len(files), *shape)
        )
    if embeddings is not None:
        vectors = []
    start = 0
    for pixels, prepared in loader:
        if token_file is not None:
            batch = backbone.patch_tokens(torch.stack(pixels))
            token_file[start : start + len(pixels)] = batch.float().cpu().numpy()
        if vectors is not None:
            vectors.append(backbone.embed_images(prepared).cpu().numpy())
        start += len(pixels)
    if token_file is not None:
        token_file.flush()
        os.replace(tokens.with_suffix(".tmp.npy"), tokens)
    if vectors is not None:
        embeddings.parent.mkdir(parents=True, exist_ok=True)
        np.save(embeddings, np.concatenate(vectors))


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    spec = DatasetSpec.from_config(cfg.dataset)
    root = Path(cfg.data_root) / spec.name
    paths = Paths.from_config(cfg)
    image = {
        row.image_id: root / row.image for part in PARTS for row in discover(spec, root, part)
    }
    backbone = None
    for role in ("R", "V", "E"):
        todo = [
            None if path.is_file() and not cfg.force else path
            for path in (paths.tokens(role), paths.embeddings(role))
        ]
        if todo == [None, None]:
            continue
        backbone = backbone or build_backbone(cfg.backbone, cfg.device)
        files = [image[i] for i in read_ids(paths.split(role))]
        shape = (1 + paths.grid**2, cfg.backbone.dim)
        extract_role(backbone, files, *todo, shape, cfg.workers)
        log.info("%s %s: %s extracted, %d images", paths.dataset, paths.backbone, role, len(files))


if __name__ == "__main__":
    main()
