# %% [markdown]
# # Day 64 — The transformer block
#
# Reference solution for the Day 64 lab:
#
#     uv run python labs/week_13/day_064_transformer_block.py
#
# 1. Multi-head attention from scratch, checked against torch.nn.MultiheadAttention.
# 2. A full block (pre-LN and post-LN), parameter counts, and the "12·d²" rule of thumb.
# 3. Why positions are needed: self-attention without them is permutation-equivariant.
# 4. Sinusoidal encodings (plot) and RoPE: verify the relative-position property.
# 5. Pre-LN vs post-LN at initialization: residual-stream scale and gradients per layer.
#
# Takes about 10 seconds.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from labs.week_13.transformer import (
    MLP,
    Block,
    MultiHeadAttention,
    SwiGLU,
    apply_rope,
    count_parameters,
    rope_cos_sin,
    sinusoidal_positions,
)

torch.manual_seed(0)
torch.set_num_threads(4)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Multi-head attention, checked against PyTorch

# %%
d_model, n_heads, T = 64, 4, 10
ours = MultiHeadAttention(d_model, n_heads)
ref = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(ours.qkv.weight)
    ref.in_proj_bias.copy_(ours.qkv.bias)
    ref.out_proj.weight.copy_(ours.proj.weight)
    ref.out_proj.bias.copy_(ours.proj.bias)
x = torch.randn(2, T, d_model)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)  # True = blocked (PyTorch)
expected, _ = ref(x, x, x, attn_mask=future, need_weights=False)
print(f"max |ours - nn.MultiheadAttention| = {(ours(x) - expected).abs().max():.2e}")

# %% [markdown]
# ## Step 2 — A block and its parameters

# %%
d = 768  # GPT-2 small width
block = Block(d, n_heads=12)
attn_p, mlp_p = count_parameters(block.attn), count_parameters(block.mlp)
ln_p = count_parameters(block.ln1) + count_parameters(block.ln2)
print(f"d_model={d}: attention {attn_p:,}  MLP {mlp_p:,}  LayerNorms {ln_p:,}  "
      f"total {count_parameters(block):,}")
print(f"12·d² = {12 * d * d:,}  (weights only; biases and LayerNorm add the rest)")
print(f"output shape for input (2, 16, {d}):", tuple(block(torch.randn(2, 16, d)).shape))
print(f"GELU MLP (4d hidden) params {count_parameters(MLP(d, bias=False)):,} vs "
      f"SwiGLU (8d/3 hidden) params {count_parameters(SwiGLU(d)):,}")

# %% [markdown]
# ## Step 3 — Without positions, order is invisible

# %%
attn = MultiHeadAttention(32, 4)
x = torch.randn(1, 6, 32)
perm = torch.tensor([3, 0, 5, 1, 4, 2])
y = attn(x, causal=False)
y_perm = attn(x[:, perm], causal=False)
print("non-causal attention is permutation-equivariant:",
      torch.allclose(y[:, perm], y_perm, atol=1e-6))
rope_attn = MultiHeadAttention(32, 4, rope=True)
rope_attn.load_state_dict(attn.state_dict())
y_r, y_r_perm = rope_attn(x, causal=False), rope_attn(x[:, perm], causal=False)
print("...but not once RoPE is added:", torch.allclose(y_r[:, perm], y_r_perm, atol=1e-6))

# %% [markdown]
# ## Step 4 — Sinusoidal encodings and RoPE

# %%
pe = sinusoidal_positions(128, 64)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(pe.T, aspect="auto", cmap="RdBu")
axes[0].set(xlabel="position", ylabel="dimension", title="Sinusoidal positional encoding")
sims = pe @ pe[64]
axes[1].plot(sims)
axes[1].set(xlabel="position", ylabel="dot product with position 64",
            title="Nearby positions look alike")
fig.tight_layout()
fig.savefig(OUT / "day064_positional_encodings.png", dpi=120)
print(f"PE·PE: pos 64 with itself {float(sims[64]):.1f}, with 65 {float(sims[65]):.1f}, "
      f"with 100 {float(sims[100]):.1f}")

head_dim = 64
q, k = torch.randn(head_dim), torch.randn(head_dim)
cos, sin = rope_cos_sin(512, head_dim)


def rope_score(m: int, n: int) -> float:
    """q at position m, k at position n, both rotated, then dot product."""
    return float(apply_rope(q, cos[m], sin[m]) @ apply_rope(k, cos[n], sin[n]))


print("RoPE scores depend only on the offset m - n:")
for m, n in [(5, 2), (105, 102), (400, 397), (5, 4)]:
    print(f"  q@{m:3d} · k@{n:3d} (offset {m - n}) = {rope_score(m, n):+.4f}")
print(f"  norm preserved: |q| = {q.norm():.4f}, |RoPE(q, 300)| = "
      f"{apply_rope(q, cos[300], sin[300]).norm():.4f}")

# %% [markdown]
# ## Step 5 — Pre-LN vs post-LN at initialization

# %%
for pre in (True, False):
    torch.manual_seed(0)
    stack = nn.ModuleList(Block(128, 4, pre_norm=pre) for _ in range(12))
    head = nn.Sequential(nn.LayerNorm(128) if pre else nn.Identity(), nn.Linear(128, 100))
    h = torch.randn(8, 32, 128)
    stds = []
    for blk in stack:
        h = blk(h)
        stds.append(h.std().item())
    loss = F.cross_entropy(head(h).reshape(-1, 100), torch.randint(100, (8 * 32,)))
    loss.backward()
    grads = [sum(p.grad.norm() ** 2 for p in blk.parameters()) ** 0.5 for blk in stack]
    name = "pre-LN " if pre else "post-LN"
    print(f"{name} residual std per layer: {[round(s, 2) for s in stds[::3]]} ... {stds[-1]:.2f}")
    print(f"{name} grad norm, layer 1 vs 12: {grads[0]:.3f} vs {grads[-1]:.3f}")
