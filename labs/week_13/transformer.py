"""Transformer building blocks from scratch (Day 64).

- ``MultiHeadAttention``: h attention heads computed in parallel on d_model/h-dimensional slices.
- ``MLP`` (GELU) and ``SwiGLU`` feed-forward networks.
- ``Block``: attention + MLP sub-layers with residual connections, in pre-LN or post-LN order.
- Positional information: ``sinusoidal_positions`` (Vaswani et al., 2017), learned positions
  (an ``nn.Embedding``, used by GPT-2) and rotary position embedding (RoPE, Su et al., 2021).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from labs.week_13.attention import scaled_dot_product_attention

# ---------------------------------------------------------------------- positional information


def sinusoidal_positions(seq_len: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / base^(2i/d)), PE[pos, 2i+1] = cos(pos / base^(2i/d))."""
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)  # (T, 1)
    inv_freq = base ** (-torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)  # (d/2,)
    angles = pos * inv_freq  # (T, d/2)
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe


def rope_cos_sin(
    seq_len: int, head_dim: int, base: float = 10000.0, offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (T, head_dim) for positions offset..offset+T-1.

    Uses the "rotate half" layout of GPT-NeoX and Hugging Face Llama: dimension i is paired with
    dimension i + head_dim/2, and each pair is rotated by angle pos * base^(-2i/head_dim).
    """
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    pos = torch.arange(offset, offset + seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (T, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)  # (T, head_dim)
    return angles.cos(), angles.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (i, i + d/2) pair of x's last dimension by its position's angle.

    x: (..., T, head_dim); cos/sin: (T, head_dim). Applied to queries and keys, never values.
    """
    return x * cos + _rotate_half(x) * sin


# ---------------------------------------------------------------------- attention


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention with optional RoPE.

    One big linear layer produces Q, K and V for all heads at once; heads are then just a reshape.
    """

    def __init__(self, d_model: int, n_heads: int, rope: bool = False, bias: bool = True) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.head_dim, self.rope = n_heads, d_model // n_heads, rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        # (B, T, d) -> (B, h, T, head_dim): each head attends independently.
        q, k, v = (z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        if self.rope:
            cos, sin = rope_cos_sin(t, self.head_dim)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out, _ = scaled_dot_product_attention(q, k, v, causal=causal)
        out = out.transpose(1, 2).reshape(b, t, d)  # concatenate the heads
        return self.proj(out)


# ---------------------------------------------------------------------- feed-forward


class MLP(nn.Module):
    """Position-wise feed-forward network: Linear(d, 4d) -> GELU -> Linear(4d, d)."""

    def __init__(self, d_model: int, hidden: int | None = None, bias: bool = True) -> None:
        super().__init__()
        hidden = hidden or 4 * d_model
        self.up = nn.Linear(d_model, hidden, bias=bias)
        self.down = nn.Linear(hidden, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class SwiGLU(nn.Module):
    """Gated feed-forward used by Llama, Qwen, Mistral: down(silu(gate(x)) * up(x)).

    Three matrices instead of two, so the hidden size is usually ~(8/3)·d to keep parameters equal.
    """

    def __init__(self, d_model: int, hidden: int | None = None) -> None:
        super().__init__()
        hidden = hidden or int(8 * d_model / 3)
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------------------------------------------------------------------- the block


class Block(nn.Module):
    """One transformer block.

    pre-LN  (GPT-2 onwards): x = x + attn(ln1(x));  x = x + mlp(ln2(x))
    post-LN (original 2017): x = ln1(x + attn(x));  x = ln2(x + mlp(x))
    """

    def __init__(
        self, d_model: int, n_heads: int, pre_norm: bool = True, rope: bool = False,
        swiglu: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, rope=rope)
        self.mlp = SwiGLU(d_model) if swiglu else MLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.mlp(x))


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def attention_entropy(weights: torch.Tensor) -> torch.Tensor:
    """Mean entropy (nats) of attention rows: ln(T) = uniform, 0 = one-hot."""
    w = weights.clamp_min(1e-12)
    return -(w * w.log()).sum(-1).mean()

