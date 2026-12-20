# %% [markdown]
# # Day 65 — Paper day: *Attention Is All You Need* + Week 13 review
#
# Reference solution for the Day 65 lab:
#
#     uv run python labs/week_13/day_065_paper_review.py
#
# Check claims from Vaswani et al. (2017, arXiv:1706.03762) with code, then use this week's parts
# to reproduce GPT-2 small's published parameter count.
#
# 1. Parameter counts of Transformer base and big (paper Table 3: 65M and 213M).
# 2. Table 1: per-layer cost of self-attention vs recurrence.
# 3. The learning-rate schedule with warm-up (Section 5.3), plotted.
# 4. Label smoothing (Section 5.4) in one line of PyTorch.
# 5. Week review: GPT-2 small (124M) assembled from Day 64's Block.
#
# Takes about 15 seconds.

# %%
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from labs.week_13.transformer import Block, count_parameters

torch.manual_seed(0)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Transformer base and big

# %%
VOCAB = 37_000  # the paper's shared English-German BPE vocabulary (~37k tokens)
for name, d, ff, h in [("base", 512, 2048, 8), ("big", 1024, 4096, 16)]:
    core = nn.Transformer(d_model=d, nhead=h, num_encoder_layers=6, num_decoder_layers=6,
                          dim_feedforward=ff, batch_first=True)
    emb = VOCAB * d  # one matrix shared by encoder input, decoder input and the output layer
    total = count_parameters(core) + emb
    print(f"Transformer {name:4}: layers {count_parameters(core) / 1e6:6.1f}M + shared "
          f"embedding {emb / 1e6:4.1f}M = {total / 1e6:5.1f}M parameters")

# %% [markdown]
# ## Step 2 — Table 1: self-attention vs recurrence per layer

# %%
d = 512
print(f"{'n (tokens)':>10} {'self-attn n²·d':>15} {'recurrent n·d²':>15}  cheaper")
for n in [50, 512, 4096, 32768]:
    sa, rnn = n * n * d, n * d * d
    cheaper = "tie (n = d)" if sa == rnn else ("self-attention" if sa < rnn else "recurrent")
    print(f"{n:10d} {sa:15.2e} {rnn:15.2e}  {cheaper}")
print("sequential steps: self-attention O(1), recurrent O(n); max path length O(1) vs O(n)")

# %% [markdown]
# ## Step 3 — The warm-up learning-rate schedule

# %%
def noam_lr(step: int, d_model: int = 512, warmup: int = 4000) -> float:
    step = max(step, 1)
    return d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)


steps = list(range(1, 100_001, 100))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(steps, [noam_lr(s) for s in steps])
ax.set(xlabel="training step", ylabel="learning rate", title="Vaswani et al. schedule (base)")
fig.tight_layout()
fig.savefig(OUT / "day065_lr_schedule.png", dpi=120)
print(f"lr at step 1: {noam_lr(1):.2e}  peak at 4000: {noam_lr(4000):.2e}  "
      f"at 100k: {noam_lr(100_000):.2e}")

# %% [markdown]
# ## Step 4 — Label smoothing (epsilon = 0.1)

# %%
logits = torch.tensor([[4.0, 1.0, 0.0, -1.0]])
target = torch.tensor([0])
plain = F.cross_entropy(logits, target)
smooth = F.cross_entropy(logits, target, label_smoothing=0.1)
print(f"cross-entropy {plain:.3f}; with label smoothing 0.1: {smooth:.3f} "
      "(the model is penalised for being *too* confident)")
confident = torch.tensor([[20.0, 0.0, 0.0, 0.0]])
print(f"a near-certain prediction: plain {F.cross_entropy(confident, target):.4f}, "
      f"smoothed {F.cross_entropy(confident, target, label_smoothing=0.1):.3f}")

# %% [markdown]
# ## Step 5 — Week review: GPT-2 small from this week's parts

# %%
V, CTX, D, LAYERS, HEADS = 50_257, 1024, 768, 12, 12
per_block = count_parameters(Block(D, HEADS))  # all 12 blocks are identical
wte, wpe, ln_f = V * D, CTX * D, 2 * D
total = LAYERS * per_block + wte + wpe + ln_f
print(f"GPT-2 small: 12 blocks × {per_block:,} + token emb {wte:,} + position emb {wpe:,} "
      f"+ final LN {ln_f:,} = {total:,}")
print(f"untrained LM loss should start near ln(V) = {math.log(V):.2f} nats")
