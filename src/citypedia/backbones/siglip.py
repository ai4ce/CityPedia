"""SigLIP SO400M/14 through open_clip. It has no CLS token: row 0 is the pooled output."""

from __future__ import annotations

import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from open_clip.tokenizer import HFTokenizer
from PIL import Image

from citypedia.backbones.base import block_output

ARCHITECTURE = "ViT-SO400M-14-SigLIP"
WEIGHTS = "open_clip_model.safetensors"


class SigLIP:
    def __init__(
        self, name: str, repository: str, revision: str, block: int, image_size: int, grid: int,
        dim: int, has_cls: bool, tokenizer: str, tokenizer_revision: str, context_length: int,
        device: str = "cpu",
    ) -> None:  # fmt: skip
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = hf_hub_download(repository, WEIGHTS, revision=revision)
        model, _, preprocess = open_clip.create_model_and_transforms(
            ARCHITECTURE,
            pretrained=checkpoint,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            image_interpolation="bicubic",
            image_resize_mode="squash",
        )
        self.model = model.to(device).requires_grad_(False).eval()
        trunk = self.model.visual.trunk
        if tuple(trunk.patch_embed.grid_size) != (grid, grid):
            raise ValueError(f"{name}: the patch grid is not {grid} x {grid}")
        self._block = trunk.blocks[block]
        self._preprocess = preprocess
        self._tokenizer = HFTokenizer(
            snapshot_download(tokenizer, revision=tokenizer_revision, allow_patterns="*.json"),
            context_length=context_length,
            clean="canonicalize",
        )
        self.device = device

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image.convert("RGB"))

    @torch.inference_mode()
    def patch_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        """The pooled output, then the residual stream of the patches after block `block`."""
        pixels = pixels.to(self.device)
        pooled, patches = block_output(
            self._block, lambda: self.model.encode_image(pixels, normalize=False)
        )
        return torch.cat([pooled[:, None], patches], 1).float()

    def prepare_embedding(self, image: Image.Image) -> torch.Tensor:
        return self.preprocess(image)

    @torch.inference_mode()
    def embed_images(self, items: list[torch.Tensor]) -> torch.Tensor:
        pixels = torch.stack(items).to(self.device)
        return F.normalize(self.model.encode_image(pixels).float(), dim=-1)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        tokens = self._tokenizer(texts).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1)
