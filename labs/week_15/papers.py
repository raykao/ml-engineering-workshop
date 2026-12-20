"""Recompute headline numbers from the Llama papers (Day 75)."""

from __future__ import annotations

import math


def swiglu_hidden(d_model: int, multiple_of: int = 256, multiplier: float = 1.0) -> int:
    """Llama's feed-forward width: 2/3 x 4d (so SwiGLU's three matrices cost about the same as a
    two-matrix 4d MLP), optionally scaled, rounded UP to a multiple of ``multiple_of``."""
    hidden = int(multiplier * int(2 * 4 * d_model / 3))
    return multiple_of * math.ceil(hidden / multiple_of)


def llama_params(d_model: int, n_layers: int, ffn: int, n_heads: int, n_kv_heads: int,
                 vocab: int, tied: bool = False) -> int:
    """Exact parameter count of a Llama-architecture model (no biases, RMSNorm gains only)."""
    head_dim = d_model // n_heads
    attn = d_model * d_model * 2 + 2 * d_model * n_kv_heads * head_dim   # q, o + k, v
    mlp = 3 * d_model * ffn                                               # gate, up, down
    norms = 2 * d_model
    embed = vocab * d_model * (1 if tied else 2)                          # input + output
    return n_layers * (attn + mlp + norms) + d_model + embed


def training_flops(n_params: float, n_tokens: float) -> float:
    """C ~= 6 N D (Day 69)."""
    return 6 * n_params * n_tokens


def ranking_pairs(k: int) -> int:
    """InstructGPT shows labelers K = 4..9 responses to rank; every ranking yields C(K, 2)
    pairwise comparisons for the reward model."""
    return math.comb(k, 2)
