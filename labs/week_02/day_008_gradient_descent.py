# %% [markdown]
# # Day 8 — Gradients and gradient descent from scratch
#
# Run as a script:  `uv run python labs/week_02/day_008_gradient_descent.py`
# Helpers live in `labs/week_02/gradients.py`. Figures go to `labs/week_02/output/`.

# %%
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from labs.week_02.gradients import (
    gradient_descent,
    numerical_derivative,
    numerical_gradient,
    relative_error,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
matplotlib.use("Agg")  # render to files, no display needed

# %% [markdown]
# ## 1. Derivative = slope. Numerical vs analytic
#
# f(x) = x², f'(x) = 2x, so the slope at x = 3 is exactly 6. Watch the numerical estimate's error
# shrink as h shrinks... until floating-point round-off takes over.

# %%
def f(x):
    return x**2


print(f"{'h':>8} {'forward diff':>14} {'central diff':>14}")
for h in (1e-1, 1e-3, 1e-5, 1e-8, 1e-12):
    forward = (f(3 + h) - f(3)) / h
    central = numerical_derivative(f, 3.0, h)
    print(f"{h:8.0e} {forward:14.10f} {central:14.10f}")

# %% [markdown]
# ## 2. Gradient descent in 1D: the learning rate decides everything
#
# Minimize f(x) = (x - 3)² + 1, starting at x = -4. Gradient: f'(x) = 2(x - 3).
# Each step multiplies the distance to the minimum by (1 - 2·lr).

# %%
def f1(x):
    return (x - 3) ** 2 + 1


def grad_f1(x):
    return 2 * (x - 3)


lrs_1d = [0.01, 0.1, 0.5, 0.9, 1.05]
paths_1d = {lr: gradient_descent(grad_f1, np.array([-4.0]), lr=lr, n_steps=30) for lr in lrs_1d}
for lr, path in paths_1d.items():
    xs = path[:, 0]
    print(f"lr={lr:<5} factor (1-2lr)={1 - 2 * lr:+.2f}  x after 30 steps = {xs[-1]:>10.4f}  "
          f"f = {f1(xs[-1]):>10.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
grid = np.linspace(-6, 12, 400)
ax1.plot(grid, f1(grid), color="black", lw=1)
for lr, path in paths_1d.items():
    xs = path[:12, 0]
    ax1.plot(xs, f1(xs), marker="o", ms=4, label=f"lr={lr}")
    ax2.semilogy(np.abs(path[:, 0] - 3) + 1e-16, label=f"lr={lr}")
ax1.set_ylim(0, 90)
ax1.set_xlim(-6, 12)
ax1.set_title("first 12 steps on f(x) = (x-3)² + 1")
ax1.legend()
ax2.set_title("distance to the minimum |x - 3| (log scale)")
ax2.set_xlabel("step")
ax2.legend()
fig.tight_layout()
fig.savefig(OUT / "day008_gd_1d.png", dpi=110)
print("saved", OUT / "day008_gd_1d.png")

# %% [markdown]
# ## 3. Gradient descent in 2D: an elongated bowl
#
# f(x, y) = x² + 10y². The gradient is (2x, 20y). The y direction is 10x steeper, so the largest
# safe learning rate is set by y: lr < 2/20 = 0.1.

# %%
def f2(p):
    return p[0] ** 2 + 10 * p[1] ** 2


def grad_f2(p):
    return np.array([2 * p[0], 20 * p[1]])


start = np.array([-4.0, 1.5])
lrs_2d = [0.01, 0.05, 0.095, 0.102]
paths_2d = {lr: gradient_descent(grad_f2, start, lr=lr, n_steps=200) for lr in lrs_2d}
for lr, path in paths_2d.items():
    values = np.array([f2(p) for p in path])
    hit = np.argmax(values < 1e-6) if (values < 1e-6).any() else None
    print(f"lr={lr:<6} final f = {values[-1]:12.4g}   steps to f<1e-6: {hit}")

fig, axes = plt.subplots(1, len(lrs_2d), figsize=(4.5 * len(lrs_2d), 4.2))
xx, yy = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-3, 3, 200))
zz = xx**2 + 10 * yy**2
for ax, (lr, path) in zip(axes, paths_2d.items()):
    ax.contour(xx, yy, zz, levels=np.logspace(-1, 2.2, 12), cmap="Greys", linewidths=0.8)
    shown = path[:40]
    ax.plot(shown[:, 0], shown[:, 1], "o-", ms=3, color="tab:red")
    ax.plot(0, 0, "k*", ms=12)
    ax.set_title(f"lr = {lr}")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-3, 3)
fig.suptitle("Gradient descent on f(x, y) = x² + 10y² (first 40 steps)")
fig.tight_layout()
fig.savefig(OUT / "day008_gd_2d.png", dpi=110)
print("saved", OUT / "day008_gd_2d.png")

# %% [markdown]
# ## 4. Gradient checking: trust, but verify
#
# g(w) = sin(w0)·w1² + exp(0.5·w0). Analytic partials:
# ∂g/∂w0 = cos(w0)·w1² + 0.5·exp(0.5·w0),  ∂g/∂w1 = 2·sin(w0)·w1

# %%
def g(w):
    return np.sin(w[0]) * w[1] ** 2 + np.exp(0.5 * w[0])


def grad_g(w):
    return np.array([np.cos(w[0]) * w[1] ** 2 + 0.5 * np.exp(0.5 * w[0]),
                     2 * np.sin(w[0]) * w[1]])


w = np.array([0.7, -1.3])
analytic, numeric = grad_g(w), numerical_gradient(g, w)
print("analytic :", analytic.round(8))
print("numerical:", numeric.round(8))
print(f"relative error: {relative_error(analytic, numeric):.1e}  (< 1e-7 means they agree)")


def grad_g_buggy(w):  # forgot the factor 2 in the second partial
    return np.array([np.cos(w[0]) * w[1] ** 2 + 0.5 * np.exp(0.5 * w[0]),
                     np.sin(w[0]) * w[1]])


print(f"buggy relative error: {relative_error(grad_g_buggy(w), numeric):.1e}  (bug caught)")

# %% [markdown]
# ## 5. The chain rule on a tiny computational graph (preview of backprop, Day 22)
#
# z = w·x + b,  p = sigmoid(z),  L = (p - y)²
# dL/dw = dL/dp · dp/dz · dz/dw = 2(p - y) · p(1 - p) · x

# %%
x_in, y_true, w0, b0 = 2.0, 1.0, 0.5, -1.0
z = w0 * x_in + b0
p = 1 / (1 + np.exp(-z))
L = (p - y_true) ** 2
dL_dp = 2 * (p - y_true)
dp_dz = p * (1 - p)
dz_dw = x_in
dL_dw = dL_dp * dp_dz * dz_dw
print(f"forward : z = {z:.4f}, p = {p:.4f}, L = {L:.4f}")
print(f"backward: dL/dp = {dL_dp:.4f}, dp/dz = {dp_dz:.4f}, dz/dw = {dz_dw:.4f}")
print(f"chain rule dL/dw = {dL_dw:.6f}")


def loss_of_w(wv):
    return (1 / (1 + np.exp(-(wv * x_in + b0))) - y_true) ** 2


print(f"numerical  dL/dw = {numerical_derivative(loss_of_w, w0):.6f}")

# %% [markdown]
# ## 6. Saddle points: flat, but not a minimum
#
# h(x, y) = x² - y² curves up along x and down along y. Starting exactly on the x-axis, gradient
# descent slides into the saddle at (0, 0) and stops. A tiny nudge in y lets it escape.

# %%
def grad_saddle(p):
    return np.array([2 * p[0], -2 * p[1]])


for y0 in (0.0, 1e-3):
    path = gradient_descent(grad_saddle, np.array([1.0, y0]), lr=0.1, n_steps=40)
    print(f"start y={y0:<6} -> after 40 steps x={path[-1, 0]:.5f}, y={path[-1, 1]:.4f}")

# %% [markdown]
# ## 7. Full-batch vs mini-batch vs stochastic gradient descent
#
# Fit a single weight w in y ≈ w·x (true w = 2.5) by minimizing mean squared error.
# Gradient of the MSE over a batch B: (2/|B|) Σ (w·x_i - y_i)·x_i

# %%
rng = np.random.default_rng(0)
N = 1_000
xs = rng.normal(size=N)
ys = 2.5 * xs + rng.normal(scale=0.5, size=N)


def run_sgd(batch_size, epochs=5, lr=0.05, seed=0):
    r = np.random.default_rng(seed)
    wv, history = 0.0, []
    for _ in range(epochs):
        order = r.permutation(N)
        for start_i in range(0, N, batch_size):
            idx = order[start_i:start_i + batch_size]
            grad = 2 * np.mean((wv * xs[idx] - ys[idx]) * xs[idx])
            wv -= lr * grad
            history.append(np.mean((wv * xs - ys) ** 2))
    return wv, np.array(history)


fig, ax = plt.subplots(figsize=(8, 4.5))
for bs in (N, 32, 1):
    w_hat, hist = run_sgd(bs)
    updates_per_epoch = int(np.ceil(N / bs))
    print(f"batch={bs:<5} updates={len(hist):<5} final w={w_hat:.3f}  final loss={hist[-1]:.4f}")
    ax.plot(np.arange(1, len(hist) + 1) / updates_per_epoch, hist, label=f"batch size {bs}",
            alpha=0.8)
ax.set_yscale("log")
ax.set_xlabel("epochs (passes over the data)")
ax.set_ylabel("full-data MSE")
ax.set_title("Same number of epochs, very different numbers of updates")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day008_minibatch.png", dpi=110)
print("saved", OUT / "day008_minibatch.png")
