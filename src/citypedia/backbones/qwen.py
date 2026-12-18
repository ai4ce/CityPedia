"""Qwen3-VL-Embedding-2B through transformers, without a serving stack.

Patch tokens are the hidden states of the 256 image positions after one language block, for
an image squashed to 512 x 512 (a 32 x 32 vision grid merged 2 x 2). Row 0 is the pooled
output embedding of the same forward pass. Output embeddings for the zero-shot baseline use
the model's own dynamic image size.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor, Qwen3VLModel, Qwen3VLProcessor

from citypedia.backbones.base import block_output

MIN_PIXELS, MAX_PIXELS = 4096, 1310720  # image size bounds of the output embeddings
BATCH = 16


def _conversation(instruction: str, image: Image.Image | None = None, text: str = "") -> list:
    content: list[dict] = [] if image is None else [{"type": "image", "image": image}]
    if text:
        content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": content},
    ]


def _as_linear(projection: torch.nn.Conv3d) -> None:
    """Run the patch embedding, a convolution with stride = kernel, as one linear map.

    The result is the same map; the convolution path is very slow for this kernel shape.
    """

    def forward(inputs: torch.Tensor) -> torch.Tensor:
        weight = projection.weight.reshape(projection.out_channels, -1)
        output = F.linear(inputs.reshape(len(inputs), -1), weight, projection.bias)
        return output.reshape(len(inputs), projection.out_channels, 1, 1, 1)

    projection.forward = forward


class Qwen:
    def __init__(
        self, name: str, repository: str, revision: str, block: int, image_size: int, grid: int,
        dim: int, has_cls: bool, instruction: str, device: str = "cpu",
    ) -> None:  # fmt: skip
        snapshot = snapshot_download(repository, revision=revision)
        # the checkpoint wraps the backbone in an embedding model: strip the prefix
        model, info = Qwen3VLModel.from_pretrained(
            snapshot, dtype=torch.bfloat16, attn_implementation="sdpa",
            key_mapping={r"^model\.": ""}, output_loading_info=True,
        )  # fmt: skip
        if any(info.values()):
            raise ValueError(f"{name}: the checkpoint did not load completely")
        self.model = model.to(device).requires_grad_(False).eval()
        _as_linear(self.model.visual.patch_embed.proj)
        self._processor = AutoProcessor.from_pretrained(snapshot)
        self._native = Qwen3VLProcessor.from_pretrained(
            snapshot, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
        )
        self._native.tokenizer.padding_side = "right"
        self._block = self.model.language_model.layers[block]
        self.instruction, self.image_size, self.patches = instruction, image_size, grid * grid
        self.device = device

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """The image squashed to the square input size, as uint8 (3, H, W)."""
        size = (self.image_size, self.image_size)
        resized = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        return torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1)

    def _inputs(self, processor, conversations: list, images: list | None) -> dict:
        prompts = [
            processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
            for c in conversations
        ]
        inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
        return {key: value.to(self.device) for key, value in inputs.items()}

    def _pooled(self, inputs: dict) -> torch.Tensor:
        """The hidden state of the last valid token: the output embedding of the model."""
        hidden = self.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        last = inputs["attention_mask"].sum(1) - 1
        return hidden[torch.arange(len(last), device=hidden.device), last]

    @torch.inference_mode()
    def patch_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        images = [Image.fromarray(p.permute(1, 2, 0).numpy()) for p in pixels.cpu()]
        out = []
        for start in range(0, len(images), BATCH):
            chunk = images[start : start + BATCH]
            inputs = self._inputs(
                self._processor, [_conversation(self.instruction, image) for image in chunk], chunk
            )
            is_image = inputs["input_ids"] == self.model.config.image_token_id
            if not bool((is_image.sum(1) == self.patches).all()):
                raise ValueError(f"an image does not give {self.patches} language positions")
            pooled, states = block_output(self._block, lambda inputs=inputs: self._pooled(inputs))
            patches = torch.stack([row[mask] for row, mask in zip(states, is_image, strict=True)])
            out.append(torch.cat([pooled[:, None], patches], 1).float())
        return torch.cat(out)

    def prepare_embedding(self, image: Image.Image) -> Image.Image:
        return image  # the processor picks the size from the image itself

    @torch.inference_mode()
    def embed_images(self, images: list[Image.Image]) -> torch.Tensor:
        inputs = self._inputs(
            self._native, [_conversation(self.instruction, image) for image in images], images
        )
        return F.normalize(self._pooled(inputs).float(), dim=-1)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        inputs = self._inputs(
            self._native, [_conversation(self.instruction, text=text) for text in texts], None
        )
        return F.normalize(self._pooled(inputs).float(), dim=-1)
