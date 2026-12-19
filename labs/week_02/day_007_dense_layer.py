# %% [markdown]
# # Day 7 — Matrices as transformations: a dense layer by hand
#
# Run as a script:  `uv run python labs/week_02/day_007_dense_layer.py`
# Helpers live in `labs/week_02/dense.py`. Figures go to `labs/week_02/output/`.

# %%
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES, REPOS
from labs.week_02.dense import (
    count_params,
    dense_forward,
    embedding_lookup,
    init_mlp,
    matmul_flops,
    mlp_flops,
    mlp_forward,
    naive_matmul,
    one_hot,
)
from labs.week_02.similarity import fit_standardizer, standardize

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
matplotlib.use("Agg")  # render to files, no display needed

# %% [markdown]
# ## 1. The worked example from the session text

# %%
W = np.array([[1.0, 0.0, 2.0],
              [0.0, 3.0, -1.0]])   # shape (2, 3): 3 inputs -> 2 outputs
x = np.array([1.0, 2.0, 3.0])      # shape (3,)
b = np.array([0.5, -0.5])
print("W @ x      =", W @ x)
print("W @ x + b  =", W @ x + b)
print("naive_matmul agrees:", np.allclose(naive_matmul(W, x.reshape(3, 1)).ravel(), W @ x))

A = np.arange(6.0).reshape(2, 3)
B = np.arange(12.0).reshape(3, 4)
print("(2x3) @ (3x4) ->", (A @ B).shape)
try:
    B @ A
except ValueError as err:
    print("(3x4) @ (2x3) ->", type(err).__name__, "(inner dimensions 4 and 2 differ)")
print("(A @ B).T == B.T @ A.T:", np.allclose((A @ B).T, B.T @ A.T))
print("I @ x == x:", np.allclose(np.eye(3) @ x, x))

# %% [markdown]
# ## 2. A matrix is a function that moves space
#
# Apply four 2x2 matrices to a grid of points and to the two basis vectors. The columns of each
# matrix are exactly where the basis vectors land.

# %%
theta = np.pi / 6
transforms = {
    "identity": np.eye(2),
    "scale x2, y0.5": np.array([[2.0, 0.0], [0.0, 0.5]]),
    "rotate 30°": np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]),
    "shear": np.array([[1.0, 1.0], [0.0, 1.0]]),
    "squash to a line (rank 1)": np.array([[1.0, 2.0], [0.5, 1.0]]),
}
g = np.linspace(-1, 1, 9)
grid = np.array([[u, v] for u in g for v in g])  # (81, 2): one point per row

fig, axes = plt.subplots(1, len(transforms), figsize=(4 * len(transforms), 4.8))
for ax, (name, M) in zip(axes, transforms.items()):
    moved = grid @ M.T  # batch form of M @ point
    ax.scatter(moved[:, 0], moved[:, 1], s=8, c=grid[:, 0], cmap="viridis")
    ax.arrow(0, 0, *M[:, 0], color="red", width=0.03, length_includes_head=True)
    ax.arrow(0, 0, *M[:, 1], color="blue", width=0.03, length_includes_head=True)
    ax.set_title(f"{name}\ndet = {np.linalg.det(M):.2f}")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "day007_transformations.png", dpi=110)
print("saved", OUT / "day007_transformations.png")

# %% [markdown]
# ## 3. Two linear layers without an activation collapse into one

# %%
rng = np.random.default_rng(0)
W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(2, 4))
x = rng.normal(size=3)
print("W2 @ (W1 @ x) == (W2 @ W1) @ x:", np.allclose(W2 @ (W1 @ x), (W2 @ W1) @ x))
print("combined matrix shape:", (W2 @ W1).shape)

# %% [markdown]
# ## 4. A 2-layer network on CI runs (random, untrained weights)
#
# 11 standardized numeric features -> 16 hidden units (ReLU) -> 1 output (sigmoid).

# %%
df = load_ci_runs()
frame = df[NUMERIC_FEATURES].astype(float)
frame["cache_hit"] = frame["cache_hit"].fillna(frame["cache_hit"].mean())
X_raw = frame.to_numpy()
X = standardize(X_raw, *fit_standardizer(X_raw))

sizes = [X.shape[1], 16, 1]
params = init_mlp(sizes, seed=42)
(W1, b1), (W2, b2) = params
print("W1", W1.shape, "b1", b1.shape, "| W2", W2.shape, "b2", b2.shape)
print("parameters:", count_params(params))

batch = X[:4]
H = np.maximum(dense_forward(batch, W1, b1), 0)
out = mlp_forward(batch, params)
print("batch", batch.shape, "-> hidden", H.shape, "-> output", out.shape)
print("first 4 scores (untrained, so meaningless):", out.ravel().round(3))

# %% [markdown]
# ## 5. Batch inference: one row at a time vs one matrix multiply

# %%
t0 = time.perf_counter()
looped = np.array([mlp_forward(row, params) for row in X]).reshape(-1, 1)
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
batched = mlp_forward(X, params)
t_batch = time.perf_counter() - t0
print(f"{len(X):,} rows | loop: {t_loop * 1000:.0f} ms | batched: {t_batch * 1000:.1f} ms | "
      f"speed-up ~{t_loop / t_batch:.0f}x | same answer: {np.allclose(looped, batched)}")

# %% [markdown]
# ## 6. Counting FLOPs and measuring FLOP/s

# %%
flops = mlp_flops(len(X), sizes)
print(f"forward pass over {len(X):,} rows: {flops:,} FLOPs "
      f"(= 2*N*(11*16 + 16*1) = 2*{len(X)}*{11 * 16 + 16})")

n = 64
A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
t0 = time.perf_counter()
naive_matmul(A, B)
t_naive = time.perf_counter() - t0
t0 = time.perf_counter()
for _ in range(100):
    A @ B
t_np = (time.perf_counter() - t0) / 100
print(f"{n}x{n} matmul: naive Python {t_naive * 1000:.0f} ms, NumPy {t_np * 1e6:.0f} µs "
      f"(~{t_naive / t_np:,.0f}x faster)")

for n in (256, 1024, 2048):
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    A @ B  # warm-up
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        A @ B
    dt = (time.perf_counter() - t0) / reps
    print(f"n={n:5d}: {matmul_flops(n, n, n) / 1e9:7.2f} GFLOP in {dt * 1000:7.1f} ms "
          f"-> {matmul_flops(n, n, n) / dt / 1e9:6.1f} GFLOP/s")

# %% [markdown]
# ## 7. Embeddings are rows of a matrix
#
# Give each of the 12 repos a learnable 4-number vector. Looking it up by index is the same as
# multiplying a one-hot vector by the embedding matrix, just much cheaper.

# %%
repo_ids = df["repo"].map({r: i for i, r in enumerate(REPOS)}).to_numpy()
E = rng.normal(size=(len(REPOS), 4))
via_lookup = embedding_lookup(E, repo_ids[:5])
via_matmul = one_hot(repo_ids[:5], len(REPOS)) @ E
print("repo ids:", repo_ids[:5])
print("lookup == one_hot @ E:", np.allclose(via_lookup, via_matmul), "| shape", via_lookup.shape)
