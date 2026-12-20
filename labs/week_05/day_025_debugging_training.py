# %% [markdown]
# # Day 25 — Debugging training: overfit one batch, loss curves, gradient checks
#
#     uv run python labs/week_05/day_025_debugging_training.py
#
# We inject seven known bugs (and one clean control) into the Day 24 training loop, read the
# loss curves, then use gradient statistics and `torch.autograd.gradcheck` to find them.

# %%
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from labs.week_05.debug_tools import (
    BUGS,
    BuggyCube,
    Cube,
    activation_stats,
    diagnose,
    gradcheck_function,
    gradcheck_model,
    gradient_report,
    overfit_one_batch,
    overfits,
    run_experiment,
)
from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import MLP

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
data = make_tabular_data(engineered=False)

# %% [markdown]
# ## Step 1 — Overfit one batch (the single most useful smoke test)

# %%
torch.manual_seed(0)
xb, yb = torch.as_tensor(data.x_train[:64]), torch.as_tensor(data.y_train[:64])
model = MLP(data.n_features, (64, 32))
losses = overfit_one_batch(model, xb, yb, steps=300, lr=1e-2)
print(f"loss: step 0 = {losses[0]:.3f}, step 100 = {losses[100]:.4f}, step 299 = {losses[-1]:.6f}")
print("healthy model + loop overfits one batch:", overfits(losses))

# %% [markdown]
# ## Step 2 — Seven bugs, seven loss curves

# %%
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
print(f"{'bug':<18}{'first loss':>11}{'last loss':>11}  {'overfits?':<10}{'reading':<10} val AUC")
for ax, bug in zip(axes.ravel(), BUGS, strict=False):
    result = run_experiment(bug, data)
    ls = result["losses"]
    auc = "" if result["val_auc"] is None else f"{result['val_auc']:.3f}"
    print(f"{bug:<18}{ls[0]:>11.3f}{ls[-1]:>11.4g}  {overfits(ls)!s:<10}{diagnose(ls):<10} {auc}")
    ax.plot([5.0 if math.isnan(v) else min(v, 5.0) for v in ls])  # clip so a blow-up stays on the plot
    ax.set_title(bug)
    ax.set_ylim(0, 2)
fig.tight_layout()
fig.savefig(OUT / "day_025_bug_curves.png", dpi=110)

# %% [markdown]
# ## Step 3 — Look at the gradients and activations

# %%
torch.manual_seed(0)
net = MLP(data.n_features, (64, 32))
nn.BCEWithLogitsLoss()(net(xb), yb).backward()
print("gradient norms of a healthy network after one backward pass:")
for name, g in gradient_report(net).items():
    print(f"  {name:<14}{g:.4f}")

print("\nactivation statistics per layer (PyTorch default init; Day 26 digs into this):")
for row in activation_stats(net.net, xb):
    print(f"  {row[0]:<14} mean {row[1]:+.3f}  std {row[2]:.3f}  zeros {row[3]:.0%}")

# %% [markdown]
# ## Step 4 — Gradient checks with finite differences

# %%
small = MLP(data.n_features, (8,), activation=nn.Tanh)
print("gradcheck of a whole small network (float64):",
      gradcheck_model(small, xb[:8], yb[:8]))
x = torch.randn(5)
print("gradcheck of a correct hand-written backward:", gradcheck_function(Cube.apply, x))
print("gradcheck of a buggy hand-written backward:  ", gradcheck_function(BuggyCube.apply, x))

# %% [markdown]
# ## Step 5 — Silent broadcasting: the loss that "works"

# %%
logits = torch.randn(8, 1)             # model output with a stray trailing dimension
labels = torch.randint(0, 2, (8,)).float()
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    wrong = nn.MSELoss()(logits, labels)
print(f"MSELoss on (8,1) vs (8,) silently broadcasts to (8,8): {wrong.item():.3f}")
print("warning raised:", bool(caught), "-", str(caught[0].message).split(".")[0] if caught else "")
try:
    nn.BCEWithLogitsLoss()(logits, labels)
except ValueError as err:
    print("BCEWithLogitsLoss refuses instead:", str(err)[:70])
