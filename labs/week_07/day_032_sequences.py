# %% [markdown]
# # Day 32 — Sequence models: RNNs, LSTMs, and why attention was needed
#
#     uv run python labs/week_07/day_032_sequences.py
#
# Three experiments on synthetic tasks (no downloads, about 1-2 minutes on CPU):
# 1. "Remember the first digit" with a vanilla RNN, a GRU and an LSTM at growing sequence lengths.
# 2. How much gradient reaches an input that is `lag` steps in the past?
# 3. A reverse-the-digits encoder-decoder whose decoder only sees ONE fixed-size vector.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from labs.week_05.compare import set_threads
from labs.week_07.sequences import gradient_vs_lag, train_recaller, train_reverser

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)

# %% [markdown]
# ## Step 1 — Long-range memory: recall the first digit
# Chance is 10%. Every model gets the same budget: 700 Adam steps, batch 32, hidden size 64.
# `lstm1` is an LSTM whose forget-gate bias starts at 1.

# %%
LENGTHS = (10, 20, 40)
CELLS = ("rnn", "gru", "lstm", "lstm1")
print(f"{'cell':<6} " + " ".join(f"T={t:<4}" for t in LENGTHS) + "  params")
recall = {}
for cell in CELLS:
    row = [train_recaller(cell, t) for t in LENGTHS]
    recall[cell] = row
    print(f"{cell:<6} " + " ".join(f"{r.accuracy:<6.2f}" for r in row) + f"  {row[0].params:,}")

# %% [markdown]
# ## Step 2 — Gradient vs time lag (untrained layers)

# %%
lags = {cell: gradient_vs_lag(cell, length=60) for cell in CELLS}
print("\nmean ||d h_T / d x_t|| by lag (steps between input and the final state):")
print(f"{'lag':>4} " + " ".join(f"{c:>10}" for c in lags))
for lag in (0, 1, 5, 10, 20, 40, 59):
    print(f"{lag:>4} " + " ".join(f"{lags[c][lag]:>10.2e}" for c in lags))

fig, ax = plt.subplots(figsize=(6, 3.5))
for cell, vals in lags.items():
    ax.semilogy(vals, label=cell)
ax.set_xlabel("lag (steps back from the final state)")
ax.set_ylabel("gradient norm")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_032_gradient_vs_lag.png", dpi=110)

# %% [markdown]
# ## Step 3 — The fixed-vector bottleneck: reverse a digit string
# The encoder squeezes the whole input into one 128-number state. No attention.

# %%
print(f"\n{'len':>4} {'token acc':>10} {'exact match':>12} {'seconds':>8}")
reverse = []
for length in (4, 8, 16, 24):
    r = train_reverser(length)
    reverse.append(r)
    print(f"{length:>4} {r.token_accuracy:>10.3f} {r.exact_match:>12.3f} {r.seconds:>8.0f}")

for r in reverse:
    if r.length == 16:
        print("\naccuracy by output position for length 16 (position 1 = last input digit):")
        print("  " + " ".join(f"{a:.2f}" for a in r.by_position))

fig, ax = plt.subplots(figsize=(6, 3.5))
for r in reverse:
    ax.plot(range(1, r.length + 1), r.by_position, label=f"len {r.length}")
ax.set_xlabel("output position")
ax.set_ylabel("accuracy")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_032_reverse_by_position.png", dpi=110)
print(f"\nplots written to {OUT}")
