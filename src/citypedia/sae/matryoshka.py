"""Matryoshka SAE: BatchTopK whose nested atom prefixes also reconstruct the input
(Bussmann et al., 2025)."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from citypedia.sae.batchtopk import BatchTopKSAE


class MatryoshkaSAE(BatchTopKSAE):
    def __init__(self, *args, group_fractions: Sequence[float], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        widths = [int(round(self.dictionary_size * fraction)) for fraction in group_fractions]
        if widths[-1] != self.dictionary_size or sorted(set(widths)) != widths:
            raise ValueError(f"prefix widths must increase to the dictionary size: {widths}")
        self.widths = widths

    def extra_loss(self, x: Tensor, z: Tensor) -> Tensor:
        """Reconstruction loss of every inner prefix; the full width is the main loss."""
        loss = x.new_zeros(())
        decoded = self.W_dec.bias.clone()
        start = 0
        for width in self.widths[:-1]:
            decoded = z[:, start:width] @ self.W_dec.weight[:, start:width].T + decoded
            loss = loss + (decoded - x).pow(2).sum(-1).mean()
            start = width
        return loss
