"""A compact GPTQ implementation for CPU (Day 102).

GPTQ (Frantar et al., 2022, https://arxiv.org/abs/2210.17323) quantizes a Linear layer's
weight one input column at a time. After rounding column j it spreads that column's rounding
error over the not-yet-quantized columns, weighted by the inverse Hessian of the layer's
reconstruction loss  ||W X - W_hat X||^2,  whose Hessian is  H = 2 X X^T  (X = layer inputs
from calibration data). Columns that are correlated in X can compensate for each other.

This follows the structure of the reference implementation (lazy blocks, Cholesky form of
H^-1, dampening) but drops the GPU-specific parts. It's for learning and for small models;
use GPTQModel or llm-compressor for real ones.
"""

from __future__ import annotations

import torch
from torch import nn


def _quant_dequant(w: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


def _group_scale(w: torch.Tensor, qmax: int) -> torch.Tensor:
    scale = w.abs().amax(dim=1) / qmax
    return torch.where(scale == 0, torch.ones_like(scale), scale)


@torch.no_grad()
def gptq_quantize_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    bits: int = 4,
    group_size: int = 32,
    block_size: int = 128,
    percdamp: float = 0.01,
) -> torch.Tensor:
    """Return the GPTQ fake-quantized (quantize-dequantize) version of ``weight`` [out, in].

    Symmetric quantization with one scale per (row, group of ``group_size`` input columns),
    computed when the group's first column is reached, i.e. from already-updated weights.
    """
    w = weight.detach().clone().float()
    n_in = w.shape[1]
    if n_in % group_size or block_size % group_size:
        raise ValueError("group_size must divide in_features and block_size")
    qmax = 2 ** (bits - 1) - 1
    h = hessian.clone().float()

    dead = torch.diag(h) == 0  # inputs that were always zero: their weights don't matter
    h[dead, dead] = 1
    w[:, dead] = 0
    h += percdamp * torch.mean(torch.diag(h)) * torch.eye(n_in)  # dampening for stability

    # Upper Cholesky factor of H^-1: row i holds the update coefficients for column i.
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)

    q = torch.zeros_like(w)
    scale = None
    for i1 in range(0, n_in, block_size):
        i2 = min(i1 + block_size, n_in)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if i % group_size == 0:
                scale = _group_scale(w1[:, i : i + group_size], qmax)
            col = w1[:, i]
            q_col = _quant_dequant(col, scale, qmax)
            q[:, i1 + i] = q_col
            err = (col - q_col) / hinv1[i, i]
            w1[:, i:] -= err.unsqueeze(1) @ hinv1[i, i:].unsqueeze(0)  # compensate in-block
            err1[:, i] = err
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]  # lazy update of all later blocks at once
    return q.to(weight.dtype)


class HessianCollector:
    """Accumulates H = 2/n * sum(x x^T) over the inputs a Linear layer sees (forward hook)."""

    def __init__(self, module: nn.Linear):
        self.h = torch.zeros(module.in_features, module.in_features)
        self.n = 0
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        x = inputs[0].detach().reshape(-1, module.in_features).float()
        m = x.shape[0]
        self.h *= self.n / (self.n + m)
        self.n += m
        x = (2 / self.n) ** 0.5 * x
        self.h += x.T @ x

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def gptq_quantize_model(
    model: nn.Module,
    calib_batches: list[torch.Tensor],
    bits: int = 4,
    group_size: int = 32,
    skip: tuple[str, ...] = ("lm_head",),
) -> dict:
    """Sequential GPTQ over decoder layers.

    For each decoder layer in order, run the calibration data through the model (whose earlier
    layers are already quantized, so later layers learn to compensate for upstream error),
    collect a Hessian for each of the layer's Linear modules, then quantize them.
    """
    layers = model.model.layers
    stats = {"layers": 0, "params": 0}
    for layer in layers:
        linears = {
            name: m
            for name, m in layer.named_modules()
            if isinstance(m, nn.Linear) and not any(s in name for s in skip)
        }
        collectors = {name: HessianCollector(m) for name, m in linears.items()}
        for batch in calib_batches:
            model(batch)
        for name, m in linears.items():
            collectors[name].remove()
            m.weight.copy_(gptq_quantize_weight(m.weight, collectors[name].h, bits, group_size))
            stats["layers"] += 1
            stats["params"] += m.weight.numel()
    return stats
