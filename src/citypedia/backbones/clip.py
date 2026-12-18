"""OpenAI CLIP ViT-L/14 through open_clip."""

from __future__ import annotations

import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

ARCHITECTURE = "ViT-L-14"
WEIGHTS = "open_clip_model.safetensors"
PATCH = 14


class Clip:
    def __init__(
        self, name: str, repository: str, revision: str, block: int, image_size: int, grid: int,
        dim: int, has_cls: bool, device: str = "cpu",
    ) -> None:  # fmt: skip
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = hf_hub_download(repository, WEIGHTS, revision=revision)
        # The OpenAI weights were trained with QuickGELU; open_clip's default is GELU.
        model, _, preprocess = open_clip.create_model_and_transforms(
            ARCHITECTURE,
            pretrained=checkpoint,
            image_resize_mode="squash",
            force_quick_gelu=True,
            force_image_size=None if image_size == 224 else image_size,
        )
        self.model = model.to(device).requires_grad_(False).eval()
        if tuple(self.model.visual.grid_size) != (grid, grid) or image_size != grid * PATCH:
            raise ValueError(f"{name}: the patch grid is not {grid} x {grid}")
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(ARCHITECTURE)
        self.block, self.device = block, device

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image.convert("RGB"))

    @torch.inference_mode()
    def patch_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        """The residual stream after block `block`, CLS first, without the final norm."""
        out = self.model.visual.forward_intermediates(
            pixels.to(self.device),
            indices=[self.block],
            stop_early=True,
            normalize_intermediates=False,
            intermediates_only=True,
            output_fmt="NLC",
            output_extra_tokens=True,
        )
        return torch.cat([out["image_intermediates_prefix"][0], out["image_intermediates"][0]], 1)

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
