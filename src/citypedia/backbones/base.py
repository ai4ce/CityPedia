"""What the pipeline needs from a frozen vision-language backbone."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch
from PIL import Image


class Backbone(Protocol):
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """One image -> model input (3, H, W); the image is squashed, never cropped."""

    def patch_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> raw tokens (B, 1 + P, D) of the configured block.

        Row 0 is the CLS token, or a pooled output for a backbone without one.
        """

    def prepare_embedding(self, image: Image.Image) -> Any:
        """One RGB image -> the input of `embed_images` for it. The output embedding uses
        the backbone's own input pipeline, which can differ from `preprocess`."""

    def embed_images(self, items: list) -> torch.Tensor:
        """Prepared inputs -> unit-norm output embeddings (B, E), for image-level baselines."""

    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        """Texts -> unit-norm output embeddings (T, E)."""


def block_output(block: torch.nn.Module, run: Callable[[], torch.Tensor]):
    """(result of run(), the output of `block` during that one forward pass)."""
    captured = []
    hook = block.register_forward_hook(
        lambda _module, _inputs, output: captured.append(
            (output[0] if isinstance(output, tuple) else output).detach()
        )
    )
    try:
        result = run()
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("the block did not run exactly once")
    return result, captured[0]
