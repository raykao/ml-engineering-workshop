# %% [markdown]
# # Day 66 — Implement a GPT in PyTorch (nanoGPT-style)
#
# Reference solution for the Day 66 lab:
#
#     uv run python labs/week_14/day_066_gpt.py
#
# 1. Build the model and walk a batch through it, printing every shape.
# 2. Count parameters by component and check the 12·d² rule; reproduce GPT-2 small (124M).
# 3. Three pre-flight checks before any training run: initial loss ≈ ln(V), causality,
#    and "can it overfit one batch?".
#
# Takes about 20 seconds.

# %%
import math
import time

import torch

from labs.week_14.gpt import GPT, GPTConfig
from labs.week_14.train import load_char_data

torch.manual_seed(1337)
torch.set_num_threads(4)

# %% [markdown]
# ## Step 1 — Shapes, end to end

# %%
data = load_char_data()
cfg = GPTConfig(vocab_size=data.vocab.size)
model = GPT(cfg)
print(cfg)
x = torch.tensor([data.vocab.encode("First Citizen:\nBefore we proceed")])
print(f"idx               {tuple(x.shape)}  (batch, time)")
tok = model.wte(x)
pos = model.wpe(torch.arange(x.size(1)))
print(f"token embedding   {tuple(tok.shape)}  position embedding {tuple(pos.shape)} (broadcast)")
h = tok + pos
for i, block in enumerate(model.blocks):
    h = block(h)
    print(f"after block {i}     {tuple(h.shape)}")
logits = model.lm_head(model.ln_f(h))
print(f"logits            {tuple(logits.shape)}  (batch, time, vocab)")
print("same as model(x):", torch.allclose(logits, model(x)[0], atol=1e-6))

# %% [markdown]
# ## Step 2 — Where the parameters are

# %%
def count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


per_block = count(model.blocks[0])
print(f"token embedding (= lm_head, tied) {count(model.wte):>8,}")
print(f"position embedding                {count(model.wpe):>8,}")
print(f"{cfg.n_layer} blocks x {per_block:,}              {cfg.n_layer * per_block:>8,}  "
      f"(12·d² per block = {12 * cfg.d_model**2:,})")
print(f"final LayerNorm                   {count(model.ln_f):>8,}")
print(f"total                             {model.num_params(non_embedding=False):>8,}")

gpt2 = GPT(GPTConfig(vocab_size=50_257, block_size=1024, n_layer=12, n_head=12, d_model=768))
print(f"GPT-2 small with this code: {gpt2.num_params(non_embedding=False):,} parameters "
      f"({gpt2.num_params():,} non-embedding)")
del gpt2

# %% [markdown]
# ## Step 3 — Pre-flight checks

# %%
gen = torch.Generator().manual_seed(0)
xb = torch.randint(cfg.vocab_size, (16, cfg.block_size), generator=gen)
yb = torch.randint(cfg.vocab_size, (16, cfg.block_size), generator=gen)
_, loss = model(xb, yb)
print(f"check 1: initial loss {loss.item():.3f} vs ln({cfg.vocab_size}) = "
      f"{math.log(cfg.vocab_size):.3f}")

model.eval()
a, _ = model(xb[:1])
xb2 = xb[:1].clone()
xb2[0, 40] = (xb2[0, 40] + 1) % cfg.vocab_size
b, _ = model(xb2)
moved = ((a - b).abs().amax(-1)[0] > 1e-6).nonzero().flatten()
print(f"check 2: changing token 40 changed positions {moved.min().item()}..{moved.max().item()}"
      f" only (causal: {moved.min().item() == 40})")

model.train()
x1, y1 = xb[:4], torch.roll(xb[:4], -1, dims=1)
opt = model.configure_optimizer(lr=3e-3, weight_decay=0.0)
start = time.perf_counter()
for step in range(101):
    _, loss = model(x1, y1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 25 == 0:
        print(f"check 3: overfit one batch, step {step:3d} loss {loss.item():.4f}")
print(f"(overfitting took {time.perf_counter() - start:.1f}s; a model that can't do this has a bug)")
