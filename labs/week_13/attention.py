"""Scaled dot-product attention from scratch (Day 63).

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V

Shapes follow PyTorch's convention: (..., T, d) where ``...`` can be (batch,) or (batch, heads).
"""

from __future__ import annotations

import math

import torch


def causal_mask(t_q: int, t_k: int | None = None, device=None) -> torch.Tensor:
    """Boolean mask, True where attention is *allowed*: query i may see keys j <= i.

    With ``t_k > t_q`` (queries are the last ``t_q`` positions of a longer sequence, as during
    cached decoding) the diagonal is shifted so each query still sees everything up to itself.
    """
    t_k = t_q if t_k is None else t_k
    return torch.ones(t_q, t_k, dtype=torch.bool, device=device).tril(diagonal=t_k - t_q)


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (output, attention weights).

    q: (..., T_q, d_k); k: (..., T_k, d_k); v: (..., T_k, d_v)
    mask: boolean, broadcastable to (..., T_q, T_k), True = may attend.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., T_q, T_k) similarity of each pair
    if causal:
        cm = causal_mask(q.size(-2), k.size(-2), device=q.device)
        mask = cm if mask is None else (mask & cm)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # exp(-inf) = 0 after softmax
    weights = torch.softmax(scores, dim=-1)  # each row sums to 1
    return weights @ v, weights
