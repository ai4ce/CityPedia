"""PE-Core L14 through Meta's `perception_models` source, which the user clones.

The source is not part of this repository. `CITYPEDIA_PE_SOURCE` names a clone of
https://github.com/facebookresearch/perception_models at the commit given in
`docs/PIPELINE.md`.

Patch tokens are taken at 224 px, below the native 336 px of the model, so that the grid is
16 x 16 as for the other backbones. Output embeddings use the native size.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

ARCHITECTURE = "PE-Core-L14-336"
WEIGHTS = "PE-Core-L14-336.pt"
SOURCE_VARIABLE = "CITYPEDIA_PE_SOURCE"
INSTRUCTIONS = 'see "PE-Core" in docs/PIPELINE.md'


def _source():
    """The modules `pe` and `transforms` of `core.vision_encoder` in the user's clone."""
    root = os.environ.get(SOURCE_VARIABLE)
    if not root:
        raise RuntimeError(
            f"the PE-Core backbone needs the perception_models source: set {SOURCE_VARIABLE} "
            f"to a clone of it ({INSTRUCTIONS})"
        )
    if not (Path(root) / "core" / "vision_encoder" / "pe.py").is_file():
        raise RuntimeError(
            f"{SOURCE_VARIABLE}={root} is not a clone of perception_models ({INSTRUCTIONS})"
        )
    sys.path.insert(0, root)
    try:
        return [importlib.import_module(f"core.vision_encoder.{n}") for n in ("pe", "transforms")]
    except ModuleNotFoundError as error:
        raise RuntimeError(
            f"PE-Core needs the package {error.name}: run `uv sync --extra pe` ({INSTRUCTIONS})"
        ) from error
    finally:
        sys.path.remove(root)


class PECore:
    def __init__(
        self, name: str, repository: str, revision: str, block: int, image_size: int, grid: int,
        dim: int, has_cls: bool, device: str = "cpu",
    ) -> None:  # fmt: skip
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pe, transforms = _source()
        model = pe.CLIP.from_config(ARCHITECTURE, pretrained=False)
        state = torch.load(
            hf_hub_download(repository, WEIGHTS, revision=revision), map_location="cpu",
            weights_only=True,
        )  # fmt: skip
        state = next((state[key] for key in ("state_dict", "weights") if key in state), state)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self.model = model.to(device).requires_grad_(False).eval()
        if self.model.visual.patch_size * grid != image_size:
            raise ValueError(f"{name}: the patch grid is not {grid} x {grid}")
        self._preprocess = transforms.get_image_transform(image_size)
        self._native = transforms.get_image_transform(self.model.image_size)
        self._tokenizer = transforms.get_text_tokenizer(self.model.context_length)
        self.block, self.device = block, device

    def _autocast(self):
        on_gpu = torch.device(self.device).type == "cuda"
        return torch.autocast("cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=on_gpu)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image)

    @torch.inference_mode()
    def patch_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        """The residual stream after block `block`, CLS first, in bfloat16 on a GPU."""
        with self._autocast():
            raw = self.model.visual.forward_features(
                pixels.to(self.device), norm=False, layer_idx=self.block
            )
        return raw.float()

    def prepare_embedding(self, image: Image.Image) -> torch.Tensor:
        return self._native(image)

    @torch.inference_mode()
    def embed_images(self, items: list[torch.Tensor]) -> torch.Tensor:
        pixels = torch.stack(items).to(self.device)
        with self._autocast():
            return F.normalize(self.model.encode_image(pixels).float(), dim=-1)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        with self._autocast():
            tokens = self._tokenizer(texts).to(self.device)
            return F.normalize(self.model.encode_text(tokens).float(), dim=-1)
