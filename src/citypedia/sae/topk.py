"""TopK SAE: each input keeps its k largest pre-activations (Gao et al., 2024)."""

from __future__ import annotations

import torch
from torch import Tensor

from citypedia.sae.base import BaseSAE


class TopKSAE(BaseSAE):
    def top_codes(self, pre: Tensor) -> tuple[Tensor, Tensor]:
        top = pre.topk(self.k, dim=-1)
        return top.indices, top.values.relu()

    def sparsify(self, pre: Tensor) -> Tensor:
        indices, values = self.top_codes(pre)
        return torch.zeros_like(pre).scatter_(-1, indices, values)
