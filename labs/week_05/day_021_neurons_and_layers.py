# %% [markdown]
# # Day 21 — From logistic regression to neural networks
#
# Reference solution for the Day 21 lab:
#
#     uv run python labs/week_05/day_021_neurons_and_layers.py
#
# 1. One sigmoid neuron *is* logistic regression (we check it against scikit-learn).
# 2. Why one neuron is not enough: XOR, and a hand-built two-neuron hidden layer that solves it.
# 3. Activation functions and why saturation matters.
# 4. A hidden layer on non-linear data (scikit-learn's MLP as a black box; Day 22 opens it).
# 5. Counting parameters.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from labs.week_05.layers import (
    ACTIVATIONS,
    count_params_from_sizes,
    init_params,
    mlp_forward,
    sigmoid,
    xor_network,
)
from labs.week_05.tabular import make_tabular_data

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — One neuron is logistic regression

# %%
data = make_tabular_data(engineered=False)
clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(data.x_train, data.y_train)

w, b = clf.coef_.ravel(), clf.intercept_[0]
p_by_hand = sigmoid(data.x_val @ w + b)  # one neuron: weights, bias, sigmoid
p_sklearn = clf.predict_proba(data.x_val)[:, 1]
print(f"features: {data.n_features}; neuron parameters: {w.size + 1}")
print(f"max |hand - sklearn| = {np.abs(p_by_hand - p_sklearn).max():.2e}")
print(f"validation ROC-AUC of the single neuron: {roc_auc_score(data.y_val, p_by_hand):.3f}")

# %% [markdown]
# ## Step 2 — One neuron cannot do XOR; two hidden units can

# %%
xor_x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
xor_y = np.array([0, 1, 1, 0])

# Brute-force search over many random single neurons: none gets all four right.
rng = np.random.default_rng(0)
best = 0
for _ in range(20_000):
    w_, b_ = rng.normal(size=2) * 3, rng.normal() * 3
    best = max(best, int(((xor_x @ w_ + b_ > 0) == xor_y).sum()))
print(f"best of 20,000 random single neurons: {best}/4 correct")

net = xor_network()
logits = mlp_forward(xor_x, net).ravel()
print("hand-built 2-2-1 ReLU network logits:", logits, "->", (logits > 0).astype(int))
hidden = np.maximum(xor_x @ net[0][0] + net[0][1], 0)
print("hidden activations:\n", hidden)

# %% [markdown]
# ## Step 3 — Activation functions and saturation

# %%
z = np.linspace(-6, 6, 400)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
eps = 1e-5
for name in ("sigmoid", "tanh", "relu", "gelu"):
    f = ACTIVATIONS[name]
    axes[0].plot(z, f(z), label=name)
    axes[1].plot(z, (f(z + eps) - f(z - eps)) / (2 * eps), label=name)  # central difference
axes[0].set_title("activation")
axes[1].set_title("derivative (central difference)")
for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "day_021_activations.png", dpi=120)

d_sigmoid = (sigmoid(np.array([eps])) - sigmoid(np.array([-eps]))) / (2 * eps)
print(f"sigmoid'(0) = {d_sigmoid[0]:.3f} (its maximum); sigmoid'(6) = "
      f"{(sigmoid(np.array([6 + eps])) - sigmoid(np.array([6 - eps])))[0] / (2 * eps):.5f}")
print(f"best case gradient after 10 sigmoid layers: 0.25**10 = {0.25**10:.2e}")

# %% [markdown]
# ## Step 4 — A hidden layer on non-linear data

# %%
x_m, y_m = make_moons(n_samples=600, noise=0.2, random_state=0)
x_tr, y_tr, x_te, y_te = x_m[:400], y_m[:400], x_m[400:], y_m[400:]
lin = LogisticRegression().fit(x_tr, y_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 16), activation="relu", max_iter=2000,
                    random_state=0).fit(x_tr, y_tr)
print(f"two moons test accuracy: logistic {lin.score(x_te, y_te):.3f}, MLP(16,16) {mlp.score(x_te, y_te):.3f}")

gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, model, title in ((axes[0], lin, "logistic regression"), (axes[1], mlp, "MLP 2-16-16-1")):
    ax.contourf(gx, gy, model.predict_proba(grid)[:, 1].reshape(gx.shape), levels=20,
                cmap="RdBu", alpha=0.6)
    ax.scatter(x_te[:, 0], x_te[:, 1], c=y_te, cmap="RdBu", edgecolor="k", s=18)
    ax.set_title(f"{title}: test acc {model.score(x_te, y_te):.2f}")
fig.tight_layout()
fig.savefig(OUT / "day_021_moons.png", dpi=120)

# %% [markdown]
# ## Step 5 — Counting parameters

# %%
n = data.n_features
for sizes in ([n, 1], [n, 16, 1], [n, 64, 32, 1], [n, 256, 256, 1]):
    print(f"{' -> '.join(map(str, sizes)):>22}: {count_params_from_sizes(sizes):>7,} parameters")

params = init_params([n, 64, 32, 1], np.random.default_rng(0))
print("random-weight network, first 3 validation logits:", mlp_forward(data.x_val[:3], params).ravel())
print(f"(an untrained network is just a random function: validation ROC-AUC = "
      f"{roc_auc_score(data.y_val, mlp_forward(data.x_val, params).ravel()):.3f})")
