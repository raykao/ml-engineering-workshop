# %% [markdown]
# # Day 22 — Backpropagation and automatic differentiation: a tiny autograd engine
#
#     uv run python labs/week_05/day_022_tiny_autograd.py
#
# 1. Differentiate an expression by hand-written reverse-mode autodiff; check against PyTorch.
# 2. Peek inside the recorded graph.
# 3. Train a scalar MLP on two-moons data with our own backward pass.
# 4. Copy its weights into PyTorch and check every gradient.
# 5. Pay the price of scalars: timing against a vectorized tensor version.

# %%
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import make_moons

from labs.week_05.micrograd import MLP, Value, accuracy, mean_loss

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Differentiate an expression, then ask PyTorch

# %%
a, b, c = Value(2.0), Value(-3.0), Value(10.0)
d = a * b + c            # -6 + 10 = 4
e = d.tanh()
f = e * e + a            # tanh(4)^2 + 2
f.backward()
print(f"f = {f.data:.6f}")
print(f"ours : df/da={a.grad:.6f}  df/db={b.grad:.6f}  df/dc={c.grad:.6f}")

ta, tb, tc = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (2.0, -3.0, 10.0))
tf = torch.tanh(ta * tb + tc) ** 2 + ta
tf.backward()
print(f"torch: df/da={ta.grad.item():.6f}  df/db={tb.grad.item():.6f}  df/dc={tc.grad.item():.6f}")

# %% [markdown]
# ## Step 2 — Look inside the graph

# %%
order = f.topological_order()
print(f"the graph for f has {len(order)} nodes; topological order (inputs first):")
for node in order:
    print(f"  op={node._op or 'leaf':<8} data={node.data:>10.5f}  grad={node.grad:>10.5f}")

# %% [markdown]
# ## Step 3 — Train a scalar MLP with our own backprop

# %%
x_all, y_all = make_moons(n_samples=100, noise=0.15, random_state=1)
xs, ys = x_all.tolist(), y_all.tolist()
model = MLP([2, 8, 8, 1], activation="tanh", seed=0)
print(f"parameters: {len(model.parameters())}")

history = []
lr = 0.5
start = time.perf_counter()
for step in range(61):
    loss = mean_loss(model, xs, ys)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= lr * p.grad
    history.append(loss.data)
    if step % 15 == 0:
        print(f"step {step:>3}  loss {loss.data:.4f}  accuracy {accuracy(model, xs, ys):.3f}")
scalar_seconds = time.perf_counter() - start
print(f"61 full-batch steps on 100 points took {scalar_seconds:.1f}s with scalar Values")

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(history)
ax.set(xlabel="step", ylabel="loss", title="scalar autograd MLP on two moons")
fig.tight_layout()
fig.savefig(OUT / "day_022_loss.png", dpi=120)

# %% [markdown]
# ## Step 4 — Gradient check against PyTorch (the autograd engine's unit test)

# %%
def torch_copy(model: MLP) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (
            torch.tensor([[w.data for w in n.w] for n in layer.neurons], dtype=torch.float64,
                         requires_grad=True),
            torch.tensor([n.b.data for n in layer.neurons], dtype=torch.float64, requires_grad=True),
        )
        for layer in model.layers
    ]


mean_loss(model, xs, ys).backward()
tparams = torch_copy(model)
x_t = torch.tensor(xs, dtype=torch.float64)
h = x_t
for i, (w, b_) in enumerate(tparams):
    h = h @ w.T + b_
    if i < len(tparams) - 1:
        h = torch.tanh(h)
t_loss = torch.nn.functional.binary_cross_entropy_with_logits(
    h.squeeze(1), torch.tensor(ys, dtype=torch.float64))
t_loss.backward()

mine, theirs = [], []
for layer, (w, b_) in zip(model.layers, tparams, strict=True):
    for j, n in enumerate(layer.neurons):
        mine += [*(p.grad for p in n.w), n.b.grad]
        theirs += [*w.grad[j].tolist(), b_.grad[j].item()]
mine, theirs = np.array(mine), np.array(theirs)
print(f"{len(mine)} gradients compared; max |ours - torch| = {np.abs(mine - theirs).max():.2e}")
assert np.allclose(mine, theirs, atol=1e-10)

# %% [markdown]
# ## Step 5 — Why tensors exist: the same forward + backward in PyTorch

# %%
start = time.perf_counter()
for _ in range(61):
    for w, b_ in tparams:
        w.grad = None
        b_.grad = None
    h = x_t
    for i, (w, b_) in enumerate(tparams):
        h = h @ w.T + b_
        if i < len(tparams) - 1:
            h = torch.tanh(h)
    torch.nn.functional.binary_cross_entropy_with_logits(
        h.squeeze(1), torch.tensor(ys, dtype=torch.float64)).backward()
tensor_seconds = time.perf_counter() - start
print(f"the same 61 steps with tensors: {tensor_seconds * 1000:.0f} ms "
      f"(about {scalar_seconds / tensor_seconds:,.0f}x faster)")
