# %% [markdown]
# # Day 24 — The training loop: Dataset/DataLoader, loss, optimizers; an MLP vs XGBoost on CI runs
#
#     uv run python labs/week_05/day_024_training_loop.py
#
# Takes about 3 minutes on a laptop CPU.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from labs.week_05.compare import classical_baselines, mlp_runs, set_threads, summarize
from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import MLP, fit, make_loader, seed_everything

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)

# %% [markdown]
# ## Step 1 — Dataset and DataLoader

# %%
raw = make_tabular_data(engineered=False)
loader = make_loader(raw.x_train, raw.y_train, batch_size=256, shuffle=True, seed=0)
xb, yb = next(iter(loader))
print(f"train rows: {len(loader.dataset):,}  batches per epoch: {len(loader)}")
print("one batch:", tuple(xb.shape), xb.dtype, "labels", tuple(yb.shape), "failure rate", f"{yb.mean():.2f}")

# %% [markdown]
# ## Step 2 — One training step, written out

# %%
seed_everything(0)
model = MLP(raw.n_features, (32,))
loss_fn = torch.nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(3):
    loss = loss_fn(model(xb), yb)   # forward + loss
    opt.zero_grad()                 # clear old gradients
    loss.backward()                 # backward: fill p.grad
    opt.step()                      # update: p -= lr * adjusted gradient
    print(f"step {step}: loss {loss.item():.4f}")
base = raw.y_train.mean()
print(f"an untrained net starts near log(2) = 0.693; always predicting the base rate scores "
      f"{-(base * torch.log(torch.tensor(base)) + (1 - base) * torch.log(torch.tensor(1 - base))):.3f}")

# %% [markdown]
# ## Step 3 — SGD vs momentum vs Adam

# %%
data = (raw.x_train, raw.y_train, raw.x_val, raw.y_val)
factories = {
    "SGD lr=0.05": lambda m: torch.optim.SGD(m.parameters(), lr=0.05),
    "SGD+momentum lr=0.05": lambda m: torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9),
    "Adam lr=1e-3": lambda m: torch.optim.Adam(m.parameters(), lr=1e-3),
}
fig, ax = plt.subplots(figsize=(6, 4))
for name, factory in factories.items():
    seed_everything(0)
    net = MLP(raw.n_features, (32,))
    hist = fit(net, data, epochs=12, batch_size=256, optimizer_factory=factory, seed=0)
    ax.plot(hist.val_loss, label=name)
    print(f"{name:<22} val loss after 12 epochs {hist.val_loss[-1]:.4f}  (best epoch {hist.best_epoch + 1})")
ax.set(xlabel="epoch", ylabel="validation loss", title="optimizers on the CI-runs MLP")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_024_optimizers.png", dpi=120)

# %% [markdown]
# ## Step 4 — The honest comparison: MLP vs logistic regression vs XGBoost

# %%
results = {}
for label, engineered in (("raw features", False), ("engineered features", True)):
    d = make_tabular_data(engineered=engineered)
    rows = classical_baselines(d) + mlp_runs(d)
    results[label] = summarize(rows)
    print(f"\n=== {label} ({d.n_features} input columns) ===")
    print(results[label].round(4).to_string(index=False))

# %% [markdown]
# ## Step 5 — Plot it

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (label, table) in zip(axes, results.items(), strict=True):
    ax.barh(table["model"], table["test_auc"], xerr=table["test_auc_std"].fillna(0))
    ax.set_xlim(0.62, 0.74)
    ax.set_title(f"test ROC-AUC, {label}")
    ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT / "day_024_comparison.png", dpi=120)
print(f"\nsaved plots to {OUT}")
