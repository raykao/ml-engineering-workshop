"""LoRA and QLoRA from scratch (Day 83).

* ``LoRALinear``: a frozen ``nn.Linear`` plus a trainable low-rank update, y = W x + (alpha/r) B A x.
* ``apply_lora``: swap named linear layers in any module for ``LoRALinear``.
* ``lora_param_count``: r * (d_in + d_out) trainable parameters per adapted matrix.
* ``nf4_levels`` / ``quantize_blockwise`` / ``dequantize_blockwise``: the 4-bit NormalFloat (NF4)
  data type from the QLoRA paper, with block-wise absmax scaling.
* ``qlora_bits_per_param``: storage cost of NF4 with and without double quantization.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import norm
from torch import nn


class LoRALinear(nn.Module):
    """y = base(x) + scaling * (dropout(x) @ A^T @ B^T), with scaling = alpha / r.

    A (r x d_in) starts random and B (d_out x r) starts at zero, so at initialisation the layer
    computes exactly what the frozen base layer computes. Only A and B receive gradients.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("rank r must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same init as PEFT's default
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    def delta_weight(self) -> torch.Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """A plain nn.Linear with W' = W + (alpha/r) B A: zero extra inference cost."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.copy_(self.base.weight + self.delta_weight())
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out


def apply_lora(model: nn.Module, target_names: list[str], r: int = 8, alpha: float = 16,
               dropout: float = 0.0) -> nn.Module:
    """Freeze ``model`` and replace every nn.Linear whose attribute name is in target_names."""
    for p in model.parameters():
        p.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in target_names and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
    return model


def count_trainable(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


def lora_param_count(d_in: int, d_out: int, r: int) -> int:
    """Trainable parameters LoRA adds to one d_out x d_in matrix: A is r x d_in, B is d_out x r."""
    return r * (d_in + d_out)


def lora_params_for_llama(hidden: int, intermediate: int, n_layers: int, n_heads: int, n_kv_heads: int,
                          r: int, targets: list[str]) -> int:
    """LoRA parameter count for a Llama-style decoder (grouped-query attention, SwiGLU MLP)."""
    head_dim = hidden // n_heads
    kv = n_kv_heads * head_dim
    shapes = {"q_proj": (hidden, hidden), "k_proj": (hidden, kv), "v_proj": (hidden, kv),
              "o_proj": (hidden, hidden), "gate_proj": (hidden, intermediate),
              "up_proj": (hidden, intermediate), "down_proj": (intermediate, hidden)}
    return n_layers * sum(lora_param_count(*shapes[t], r) for t in targets)


# ---------------------------------------------------------------------------------------------
# QLoRA's NF4 data type
# ---------------------------------------------------------------------------------------------

def nf4_levels(offset: float = 0.9677083) -> np.ndarray:
    """The 16 NF4 code values: quantiles of N(0, 1) rescaled to [-1, 1], with an exact zero.

    Eight positive and seven negative quantiles (asymmetric so that 0 is representable),
    following Dettmers et al. (2023) and the bitsandbytes implementation.
    """
    pos = norm.ppf(np.linspace(offset, 0.5, 9)[:-1])
    neg = -norm.ppf(np.linspace(offset, 0.5, 8)[:-1])
    v = np.sort(np.concatenate([pos, [0.0], neg]))
    return v / np.abs(v).max()


def int4_levels() -> np.ndarray:
    """A uniform symmetric 4-bit grid on [-1, 1] (for comparison with NF4)."""
    return np.linspace(-1.0, 1.0, 16)


def quantize_blockwise(w: np.ndarray, levels: np.ndarray, block: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Absmax-scale each block of ``block`` values to [-1, 1], then snap to the nearest level.

    Returns (codes as uint8 indices into ``levels``, per-block absmax scales).
    """
    flat = w.reshape(-1)
    pad = (-len(flat)) % block
    blocks = np.pad(flat, (0, pad)).reshape(-1, block)
    scales = np.abs(blocks).max(axis=1)
    scales[scales == 0] = 1.0
    normed = blocks / scales[:, None]
    codes = np.abs(normed[..., None] - levels[None, None, :]).argmin(-1).astype(np.uint8)
    return codes, scales


def dequantize_blockwise(codes: np.ndarray, scales: np.ndarray, levels: np.ndarray, shape) -> np.ndarray:
    vals = levels[codes] * scales[:, None]
    n = int(np.prod(shape))
    return vals.reshape(-1)[:n].reshape(shape)


def qlora_bits_per_param(block: int = 64, double_quant: bool = True, dq_block: int = 256) -> float:
    """Storage bits per weight: 4-bit code + amortised scale constants.

    Without double quantization each block of 64 weights stores one FP32 scale (32/64 = 0.5 bits
    per weight). With it, scales are themselves quantized to 8 bits in blocks of 256, plus one FP32
    second-level scale per 256 scales: 8/64 + 32/(64*256) ~= 0.127 bits per weight.
    """
    if not double_quant:
        return 4 + 32 / block
    return 4 + 8 / block + 32 / (block * dq_block)
