# %% [markdown]
# # Day 26 — Optimization deep dive: schedules, weight decay, batch size, initialization, normalization
#
#     uv run python labs/week_06/day_026_optimization.py
#
# Takes about 2 minutes on a laptop CPU.

# %%
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from labs.week_05.compare import set_threads
from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import MLP, fit, seed_everything
from labs.week_06.optim_tools import (
    INITS,
    DeepMLP,
    activation_std_by_depth,
    gradient_std_by_depth,
    lr_range_test,
    schedule_curves,
    suggest_lr,
    weight_shrink_demo,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)
d = make_tabular_data(engineered=True)
data = (d.x_train, d.y_train, d.x_val, d.y_val)

# %% [markdown]
# ## Step 1 — Initialization: signal through 30 layers

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
print(f"{'activation':<8}{'init':<8}{'std after layer 1':>20}{'after layer 10':>16}{'after layer 30':>16}")
for ax, act in zip(axes, (nn.Tanh, nn.ReLU), strict=True):
    for scheme in INITS:
        stds = activation_std_by_depth(scheme, act)
        print(f"{act.__name__:<8}{scheme:<8}{stds[0]:>20.3g}{stds[9]:>16.3g}{stds[-1]:>16.3g}")
        ax.semilogy(range(1, 31), [max(s, 1e-12) for s in stds], label=scheme)
    ax.set(title=f"{act.__name__}: activation std by layer", xlabel="layer", ylabel="std (log scale)")
    ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_026_init.png", dpi=110)

grads = gradient_std_by_depth("tiny", nn.Tanh)
print(f"\ntiny init, tanh: gradient norm layer 1 = {grads[0]:.2e}, layer 30 = {grads[-1]:.2e}  (vanishing)")
grads = gradient_std_by_depth("he", nn.ReLU)
print(f"He init, ReLU:   gradient norm layer 1 = {grads[0]:.2e}, layer 30 = {grads[-1]:.2e}  (stable)")

# %% [markdown]
# ## Step 2 — The learning-rate range test

# %%
lrs, losses = lr_range_test(lambda: MLP(d.n_features, (64, 32)), d.x_train, d.y_train, steps=200)
suggested = suggest_lr(lrs, losses)
print(f"loss is lowest at lr = {lrs[losses.index(min(losses))]:.3g} and falls fastest at lr = {suggested:.3g}")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.semilogx(lrs, losses)
ax.axvline(suggested, color="C3", ls="--", label="suggested")
ax.set(xlabel="learning rate", ylabel="smoothed loss", title="LR range test (SGD + momentum)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_026_lr_range.png", dpi=110)

# %% [markdown]
# ## Step 3 — Schedules

# %%
curves = schedule_curves(total_steps=1000)
fig, ax = plt.subplots(figsize=(6, 3.8))
for name, curve in curves.items():
    ax.plot(curve, label=name)
ax.set(xlabel="step", ylabel="learning rate", title="learning-rate schedules")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_026_schedules.png", dpi=110)


def run(label, norm="none", depth=6, epochs=15, batch_size=256, lr=3e-3, schedule=None, seeds=(0, 1, 2)):
    finals, bests, aucs, secs = [], [], [], 0.0
    for seed in seeds:
        seed_everything(seed)
        model = DeepMLP(d.n_features, width=64, depth=depth, norm=norm)
        sched = None
        if schedule == "cosine":
            def sched(o, steps_per_epoch):
                return torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs * steps_per_epoch)
        elif schedule == "onecycle":
            def sched(o, steps_per_epoch):
                return torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=epochs * steps_per_epoch)
        start = time.perf_counter()
        h = fit(model, data, epochs=epochs, batch_size=batch_size, lr=lr, scheduler_factory=sched, seed=seed)
        secs += time.perf_counter() - start
        finals.append(h.val_loss[-1])
        bests.append(min(h.val_loss))
        aucs.append(h.val_auc[-1])
    n = len(seeds)
    print(f"{label:<26} best val loss {sum(bests) / n:.4f}  final {sum(finals) / n:.4f}  "
          f"final val AUC {sum(aucs) / n:.4f}  ({secs / n:.1f}s per run)")


print("\n6-layer, 64-wide MLP, Adam, 15 epochs, mean of 3 seeds:")
run("constant lr 3e-3")
run("cosine decay", schedule="cosine")
run("one-cycle (max 3e-3)", schedule="onecycle")

# %% [markdown]
# ## Step 4 — Batch size

# %%
print("\nbatch size (same number of epochs; lr scaled linearly from 3e-3 at batch 256):")
for bs in (32, 256, 2048):
    run(f"batch {bs}", batch_size=bs, lr=3e-3 * bs / 256, epochs=10, seeds=(0,))

# %% [markdown]
# ## Step 5 — Normalization

# %%
print("\n20-layer, 64-wide MLP, Adam, 10 epochs (one seed): normalization vs learning rate")
for lr in (1e-3, 1e-2):
    for norm in ("none", "batch", "layer"):
        run(f"lr {lr:g}, norm = {norm}", norm=norm, depth=20, lr=lr, epochs=10, seeds=(0,))

# %% [markdown]
# ## Step 6 — Adam's weight decay vs AdamW's

# %%
print("\n|w| after 50 steps with zero loss gradient, starting from 1.0 (lr 0.01):")
for name in ("adam", "adamw"):
    for wd in (0.1, 1.0):
        print(f"  {name:<6} weight_decay={wd:<4}  |w| = {weight_shrink_demo(name, wd):.4f}")
