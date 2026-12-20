# %% [markdown]
# # Day 27 — Regularization for deep nets: dropout, early stopping, augmentation; checkpointing
#
#     uv run python labs/week_06/day_027_regularization_checkpointing.py
#
# Takes a few minutes on a laptop CPU (it trains seven 60-epoch runs plus the resume demo).

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from labs.week_05.compare import set_threads
from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import evaluate
from labs.week_06.reg_tools import RunConfig, first_stop, small_train_set, train_resumable

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)
d = make_tabular_data(engineered=True)
x_small, y_small = small_train_set(d, n=1000)
data = (x_small, y_small, d.x_val, d.y_val)
print(f"training on only {len(x_small):,} rows (of {len(d.x_train):,}); validating on {len(d.x_val):,}")

# %% [markdown]
# ## Step 1 — The overfitting signature

# %%
base_model, base = train_resumable(RunConfig(), data)
stop = first_stop(base.val_loss, patience=5)
print(f"no regularization: train loss {base.train_loss[0]:.3f} -> {base.train_loss[-1]:.3f}; "
      f"val loss best {min(base.val_loss):.4f} at epoch {int(np.argmin(base.val_loss)) + 1}, "
      f"final {base.val_loss[-1]:.4f}")
print(f"early stopping (patience 5) would have kept the epoch-{stop + 1} weights")

# %% [markdown]
# ## Step 2 — Regularizers, one at a time and together

# %%
variants = {
    "none": RunConfig(),
    "dropout 0.3": RunConfig(dropout=0.3),
    "weight decay 0.1 (AdamW)": RunConfig(weight_decay=0.1),
    "weight decay 5 (AdamW)": RunConfig(weight_decay=5.0),
    "input noise 0.3": RunConfig(noise=0.3),
    "smaller net (16)": RunConfig(hidden=(16,)),
    "dropout + noise + wd": RunConfig(dropout=0.3, noise=0.3, weight_decay=0.1),
}
fig, ax = plt.subplots(figsize=(7, 4))
print(f"\n{'variant':<26}{'train loss':>11}{'best val':>10}{'final val':>11}{'final AUC':>11}")
for name, cfg in variants.items():
    _, r = train_resumable(cfg, data)
    print(f"{name:<26}{r.train_loss[-1]:>11.4f}{min(r.val_loss):>10.4f}{r.val_loss[-1]:>11.4f}{r.val_auc[-1]:>11.4f}")
    ax.plot(r.val_loss, label=name)
ax.set(xlabel="epoch", ylabel="validation loss", ylim=(0.45, 0.9), title="regularizers on 1,000 rows")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "day_027_regularizers.png", dpi=110)

# %% [markdown]
# ## Step 3 — Checkpoint, "crash", resume: bit-exact

# %%
cfg = RunConfig(dropout=0.3, noise=0.1, weight_decay=0.01, epochs=20)
ckpt = OUT / "day_027.ckpt"
ckpt.unlink(missing_ok=True)

straight, straight_result = train_resumable(cfg, data)
_, partial = train_resumable(cfg, data, ckpt_path=ckpt, stop_after=8)   # the job is "killed" after epoch 8
print(f"\nkilled after epoch {partial.completed_epochs}; checkpoint is {ckpt.stat().st_size / 1024:.0f} KiB")
resumed, resumed_result = train_resumable(cfg, data, ckpt_path=ckpt, resume=True)
same_weights = all(torch.equal(a, b) for a, b in zip(
    straight.state_dict().values(), resumed.state_dict().values(), strict=True))
print(f"resumed run reached epoch {resumed_result.completed_epochs}")
print("identical weights to the uninterrupted run:", same_weights)
print("identical loss history:", straight_result.val_loss == resumed_result.val_loss)

# %% [markdown]
# ## Step 4 — What goes wrong if you checkpoint only the weights

# %%
_, partial = train_resumable(cfg, data, ckpt_path=ckpt, stop_after=8)  # rewrite the epoch-8 checkpoint
sloppy, sloppy_result = train_resumable(cfg, data, ckpt_path=ckpt, resume=True, model_only=True)
gap = max(float((a - b).abs().max()) for a, b in zip(
    straight.state_dict().values(), sloppy.state_dict().values(), strict=True))
print("\nresume from weights only (fresh optimizer moments and RNG):")
print(f"  final val loss {sloppy_result.val_loss[-1]:.5f} vs {straight_result.val_loss[-1]:.5f} uninterrupted;"
      f" largest weight difference {gap:.2e}")
print("checkpoint keys:", sorted(torch.load(ckpt, weights_only=True)))
print("test AUC of the final model:", round(evaluate(resumed, d.x_test, d.y_test)[1], 4))
