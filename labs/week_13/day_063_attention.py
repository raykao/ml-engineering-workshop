# %% [markdown]
# # Day 63 — Attention from scratch
#
# Reference solution for the Day 63 lab:
#
#     uv run python labs/week_13/day_063_attention.py
#
# 1. A hand-sized example: 4 tokens, one head, causal mask, printed weights.
# 2. Why divide by sqrt(d_k): score variance and softmax saturation.
# 3. Parity with torch.nn.functional.scaled_dot_product_attention.
# 4. A causality test: changing a future token never changes past outputs.
# 5. The quadratic cost of attention in sequence length.
#
# Takes about 10 seconds.

# %%
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from labs.week_13.attention import causal_mask, scaled_dot_product_attention
from labs.week_13.transformer import attention_entropy

torch.manual_seed(0)
torch.set_num_threads(4)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Four tokens, one head

# %%
tokens = ["The", "pod", "was", "evicted"]
T, d_model, d_k = len(tokens), 8, 4
x = torch.randn(T, d_model)  # stand-in embeddings
W_q, W_k, W_v = (torch.randn(d_model, d_k) / math.sqrt(d_model) for _ in range(3))
q, k, v = x @ W_q, x @ W_k, x @ W_v
print("causal mask (1 = may attend):\n", causal_mask(T).int())
out, weights = scaled_dot_product_attention(q, k, v, causal=True)
print("attention weights (rows = queries, columns = keys):")
for tok, row in zip(tokens, weights):
    print(f"  {tok:8}", " ".join(f"{w:.2f}" for w in row.tolist()))
print("row sums:", [round(s, 4) for s in weights.sum(-1).tolist()])
print("output shape:", tuple(out.shape))

fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(weights, cmap="viridis")
ax.set_xticks(range(T), tokens)
ax.set_yticks(range(T), tokens)
ax.set(xlabel="key (attended to)", ylabel="query (attending)", title="Causal attention weights")
fig.tight_layout()
fig.savefig(OUT / "day063_attention_weights.png", dpi=120)

# %% [markdown]
# ## Step 2 — Why scale by sqrt(d_k)?

# %%
print(f"{'d_k':>5} {'std(q.k)':>9} {'std(q.k)/sqrt(d_k)':>19} "
      f"{'max weight unscaled':>20} {'max weight scaled':>18}")
for dk in [16, 64, 256, 1024]:
    qs, ks = torch.randn(64, dk), torch.randn(64, dk)
    raw = qs @ ks.T
    w_raw, w_scaled = torch.softmax(raw, -1), torch.softmax(raw / math.sqrt(dk), -1)
    print(f"{dk:5d} {raw.std():9.1f} {(raw / math.sqrt(dk)).std():19.2f} "
          f"{w_raw.max(-1).values.mean():20.3f} {w_scaled.max(-1).values.mean():18.3f}")
print(f"(uniform over 64 keys would be {1 / 64:.3f}; entropy of scaled d_k=1024 weights: "
      f"{attention_entropy(w_scaled):.2f} nats vs ln(64) = {math.log(64):.2f})")

# %% [markdown]
# ## Step 3 — Parity with PyTorch's fused kernel

# %%
B, H, T, D = 2, 4, 16, 32
q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
ours, _ = scaled_dot_product_attention(q, k, v, causal=True)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"max |ours - torch| causal: {(ours - ref).abs().max():.2e}")
pad = torch.ones(B, 1, T, T, dtype=torch.bool)
pad[1, ..., -3:] = False  # second sequence: last 3 key positions are padding
ours, _ = scaled_dot_product_attention(q, k, v, mask=pad)
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=pad)
print(f"max |ours - torch| padding mask: {(ours - ref).abs().max():.2e}")

# %% [markdown]
# ## Step 4 — Causality: the future cannot leak into the past

# %%
x = torch.randn(1, 1, 10, D)
x2 = x.clone()
x2[..., 7, :] += 5.0  # change token 7 only
y1, _ = scaled_dot_product_attention(x, x, x, causal=True)
y2, _ = scaled_dot_product_attention(x2, x2, x2, causal=True)
changed = (y1 - y2).abs().amax(-1).squeeze() > 1e-6
print("positions whose output changed:", changed.nonzero().flatten().tolist())

# %% [markdown]
# ## Step 5 — Attention is quadratic in sequence length

# %%
H, D = 8, 64
print(f"{'T':>6} {'scores MB (fp32, 1 seq)':>24} {'ours ms':>8} {'torch ms':>9}")
for T in [256, 512, 1024, 2048]:
    q = k = v = torch.randn(1, H, T, D)
    timings = []
    for fn, kwargs in ((scaled_dot_product_attention, {"causal": True}),
                       (F.scaled_dot_product_attention, {"is_causal": True})):
        fn(q, k, v, **kwargs)
        start = time.perf_counter()
        for _ in range(3):
            fn(q, k, v, **kwargs)
        timings.append((time.perf_counter() - start) / 3 * 1000)
    print(f"{T:6d} {H * T * T * 4 / 1e6:24.1f} {timings[0]:8.1f} {timings[1]:9.1f}")
