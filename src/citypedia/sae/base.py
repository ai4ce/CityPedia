"""Shared encoder, decoder and losses of the sparse autoencoder families."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SAEOutput(NamedTuple):
    x_hat: Tensor  # (B, D) reconstruction
    z: Tensor  # (B, M) sparse activations
    loss: Tensor  # total training loss
    reconstruction_loss: Tensor
    aux_loss: Tensor


class BaseSAE(nn.Module):
    """z = sparsify(W_enc (x - b_dec) + b_enc), x_hat = W_dec z + b_dec.

    Decoder columns have unit norm. A family defines `sparsify` (the dense rule used in
    training) and `top_codes` (the same activations in compact form).
    """

    def __init__(
        self,
        input_dim: int,
        dictionary_size: int,
        k: int,
        aux_coefficient: float = 1 / 32,
        dead_threshold_steps: int = 5000,
    ) -> None:
        super().__init__()
        if not 0 < k <= dictionary_size:
            raise ValueError(f"k must be in [1, {dictionary_size}], got {k}")
        self.input_dim, self.dictionary_size, self.k = input_dim, dictionary_size, k
        self.aux_coefficient = aux_coefficient
        self.dead_threshold_steps = dead_threshold_steps
        self.W_enc = nn.Linear(input_dim, dictionary_size)
        self.W_dec = nn.Linear(dictionary_size, input_dim)  # its bias is b_dec
        # steps since each atom was last active; training state, not part of a checkpoint
        self.register_buffer(
            "steps_inactive", torch.zeros(dictionary_size, dtype=torch.long), persistent=False
        )
        nn.init.xavier_uniform_(self.W_dec.weight)
        with torch.no_grad():
            self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)
            self.W_enc.weight.data = self.W_dec.weight.data.T.clone()
        nn.init.zeros_(self.W_enc.bias)
        nn.init.zeros_(self.W_dec.bias)

    def pre_activate(self, x: Tensor) -> Tensor:
        return self.W_enc(x - self.W_dec.bias)

    def sparsify(self, pre: Tensor) -> Tensor:
        """Pre-activations (B, M) -> sparse activations (B, M)."""
        raise NotImplementedError

    def top_codes(self, pre: Tensor) -> tuple[Tensor, Tensor]:
        """Pre-activations (..., M) -> indices and values (..., width) of the active atoms."""
        raise NotImplementedError

    def encode(self, x: Tensor) -> Tensor:
        return self.sparsify(self.pre_activate(x))

    def decode(self, z: Tensor) -> Tensor:
        return self.W_dec(z)

    def extra_loss(self, x: Tensor, z: Tensor) -> Tensor:
        """Family-specific loss terms; none by default."""
        return x.new_zeros(())

    def forward(self, x: Tensor) -> SAEOutput:
        pre = self.pre_activate(x)
        z = self.sparsify(pre)
        x_hat = self.decode(z)
        reconstruction = (x_hat - x).pow(2).sum(-1).mean()
        aux = self.aux_loss(x, x_hat, pre)
        loss = reconstruction + self.aux_coefficient * aux + self.extra_loss(x, z)
        return SAEOutput(x_hat, z, loss, reconstruction, aux)

    def aux_loss(self, x: Tensor, x_hat: Tensor, pre: Tensor) -> Tensor:
        """Dead atoms reconstruct the residual (Gao et al., 2024, appendix B.1)."""
        dead = self.steps_inactive >= self.dead_threshold_steps
        n_dead = int(dead.sum())
        if n_dead == 0:
            return x.new_zeros(())
        k_aux = self.input_dim // 2
        scale = min(n_dead / k_aux, 1.0)
        values, indices = pre.masked_fill(~dead[None], -torch.inf).topk(min(k_aux, n_dead), -1)
        z = torch.zeros_like(pre).scatter_(1, indices, values)
        residual = (x - x_hat).detach()
        return scale * (z @ self.W_dec.weight.T - residual).pow(2).sum(-1).mean()

    @torch.no_grad()
    def update_dead_tracker(self, z: Tensor) -> None:
        active = (z.abs() > 0).any(0)
        self.steps_inactive[active] = 0
        self.steps_inactive[~active] += 1

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Project every decoder column back to unit norm; call after an optimizer step."""
        self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)

    @torch.no_grad()
    def remove_parallel_gradient(self) -> None:
        """Drop the gradient component along each decoder column; call before the step."""
        w, g = self.W_dec.weight, self.W_dec.weight.grad
        if g is None:
            return
        scale = (g * w).sum(0, keepdim=True) / w.pow(2).sum(0, keepdim=True).clamp_min(1e-8)
        g.sub_(scale * w)
