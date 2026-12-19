# %% [markdown]
# # Day 3 — NumPy and the array mental model
#
# Reference solution for Day 3.
#
#     uv run python labs/week_01/day_003_numpy.py

# %%
from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import TARGET


def log_churn_loop(lines_added: list[int], lines_deleted: list[int]) -> list[float]:
    """log(1 + added + deleted), one element at a time in pure Python."""
    out = []
    for a, d in zip(lines_added, lines_deleted):
        out.append(math.log1p(a + d))
    return out


def log_churn_vectorized(lines_added: np.ndarray, lines_deleted: np.ndarray) -> np.ndarray:
    """Same computation, expressed on whole arrays."""
    return np.log1p(lines_added + lines_deleted)


def standardize(X: np.ndarray) -> np.ndarray:
    """Column-wise z-score: (X - column mean) / column std, via broadcasting.

    Constant columns (std == 0) become 0 instead of NaN.
    """
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)          # shape (n_features,)
    std = X.std(axis=0)            # shape (n_features,)
    safe_std = np.where(std == 0, 1.0, std)
    return (X - mean) / safe_std   # (n, f) op (f,) -> broadcasts across rows


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise numerator / denominator, with 0.0 wherever the denominator is 0."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


def is_off_hours(hour_of_day: np.ndarray) -> np.ndarray:
    """Boolean mask: runs started between 22:00 and 05:59."""
    hour_of_day = np.asarray(hour_of_day)
    return (hour_of_day >= 22) | (hour_of_day <= 5)


def rate_by_group(group: np.ndarray, flag: np.ndarray, n_groups: int) -> np.ndarray:
    """Mean of a 0/1 flag per integer group id (0..n_groups-1), with no Python loop."""
    counts = np.bincount(group, minlength=n_groups)
    hits = np.bincount(group, weights=flag, minlength=n_groups)
    return safe_ratio(hits, counts)


def best_time(fn: Callable[[], object], repeats: int = 3) -> float:
    """Best wall-clock time of several runs, in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


# %% [markdown]
# ## 1. An array is a typed block of memory plus a shape

# %%
a = np.arange(12, dtype=np.int64).reshape(3, 4)
print(a)
print(f"shape={a.shape} ndim={a.ndim} dtype={a.dtype} itemsize={a.itemsize}B "
      f"nbytes={a.nbytes}B strides={a.strides}")

# %% [markdown]
# ## 2. Views vs copies

# %%
row_slice = a[1, :]          # basic slicing -> view
fancy = a[[0, 2], :]         # fancy (list) indexing -> copy
t = a.T                      # transpose -> view with swapped strides
print(f"slice shares memory : {np.shares_memory(a, row_slice)}")
print(f"fancy shares memory : {np.shares_memory(a, fancy)}")
print(f"transpose strides   : {t.strides}, C-contiguous? {t.flags['C_CONTIGUOUS']}")
row_slice[0] = 999           # writes through to `a`!
print(f"a[1, 0] after writing to the slice: {a[1, 0]}")

# %% [markdown]
# ## 3. dtypes bite

# %%
small = np.array([100, 120], dtype=np.int8)
print(f"int8 100 + 120 = {(small[:1] + small[1:])[0]} (silent overflow wraps around)")
print(f"float32 1e8 + 1 == 1e8 ? {np.float32(1e8) + np.float32(1) == np.float32(1e8)}")
print(f"[1, 2, nan] has dtype {np.array([1, 2, np.nan]).dtype} once NaN appears")

# %% [markdown]
# ## 4. Loop vs vectorized: measure it

# %%
rng = np.random.default_rng(42)
N = 1_000_000
added = rng.integers(0, 5_000, size=N)
deleted = rng.integers(0, 5_000, size=N)
added_list, deleted_list = added.tolist(), deleted.tolist()

t_loop = best_time(lambda: log_churn_loop(added_list, deleted_list))
t_vec = best_time(lambda: log_churn_vectorized(added, deleted))
same = np.allclose(log_churn_loop(added_list, deleted_list), log_churn_vectorized(added, deleted))
print(f"python loop : {t_loop * 1000:8.1f} ms")
print(f"numpy       : {t_vec * 1000:8.1f} ms")
print(f"speedup     : {t_loop / t_vec:8.0f}x   (same results: {same})")

# A reduction (sum of squares) shows a bigger gap: the loop pays interpreter overhead per element
# while NumPy hands the whole array to optimized compiled code (BLAS).
values = rng.normal(size=N)
values_list = values.tolist()
t_loop_ss = best_time(lambda: sum(v * v for v in values_list))
t_vec_ss = best_time(lambda: values @ values, repeats=7)
print(f"sum of squares: loop {t_loop_ss * 1000:.1f} ms vs numpy {t_vec_ss * 1000:.2f} ms "
      f"-> {t_loop_ss / t_vec_ss:.0f}x")

# %% [markdown]
# ## 5. Broadcasting
#
# Rules: align shapes from the right; each pair of dimensions must be equal or one of them 1.

# %%
X = rng.normal(loc=[10.0, 200.0, 3.0], scale=[2.0, 50.0, 1.0], size=(5, 3))
Z = standardize(X)
print(f"X.shape={X.shape}, X.mean(axis=0).shape={X.mean(axis=0).shape} -> Z.shape={Z.shape}")
print(f"column means after standardize: {np.round(Z.mean(axis=0), 6) + 0.0}")
print(f"column stds  after standardize: {np.round(Z.std(axis=0), 6)}")

hours = np.arange(24)
thresholds = np.array([6, 12, 18])
grid = hours[:, None] < thresholds[None, :]       # (24, 1) vs (1, 3) -> (24, 3)
print(f"outer comparison grid shape: {grid.shape}")

# %% [markdown]
# ## 6. Axis-wise reductions
#
# `axis=0` collapses rows (one result per column); `axis=1` collapses columns (one per row).

# %%
m = np.array([[1, 2, 3], [4, 5, 6]])
print(f"sum(axis=0) = {m.sum(axis=0)}  shape {m.sum(axis=0).shape}")
print(f"sum(axis=1) = {m.sum(axis=1)}  shape {m.sum(axis=1).shape}")
print(f"sum(axis=1, keepdims=True).shape = {m.sum(axis=1, keepdims=True).shape}")
print(f"row-normalized:\n{m / m.sum(axis=1, keepdims=True)}")

# %% [markdown]
# ## 7. Random generators and seeds

# %%
g1, g2 = np.random.default_rng(7), np.random.default_rng(7)
print(f"same seed, same numbers: {np.array_equal(g1.random(3), g2.random(3))}")
child_a, child_b = np.random.default_rng(7).spawn(2)
print(f"spawned streams differ : {not np.array_equal(child_a.random(3), child_b.random(3))}")

# %% [markdown]
# ## 8. Shape-debugging drills
#
# Each drill runs the broken line, prints the error, then the fix. Predict the error first!

# %%
batch = np.ones((4, 3))          # 4 rows (runs), 3 features
row_scale = np.array([1.0, 2.0, 3.0, 4.0])  # one number per row

drills = {
    "D1 scale each row": (lambda: batch * row_scale,
                          lambda: batch * row_scale[:, None]),
    "D2 matmul weights": (lambda: batch @ np.ones((4, 1)),
                          lambda: batch @ np.ones((3, 1))),
    "D3 stack features": (lambda: np.concatenate([batch, np.ones(4)], axis=1),
                          lambda: np.concatenate([batch, np.ones((4, 1))], axis=1)),
    "D4 reshape":        (lambda: batch.reshape(5, -1),
                          lambda: batch.reshape(2, -1)),
}
for name, (broken, fixed) in drills.items():
    try:
        broken()
        print(f"{name:<18}: (no error?)")
    except ValueError as exc:
        print(f"{name:<18}: ValueError: {str(exc).splitlines()[0][:90]}")
    print(f"{'':<18}  fixed -> shape {fixed().shape}")

# D5: the silent one - no error, wrong answer.
col = np.array([1.0, 2.0, 3.0, 4.0])
target = np.array([[1.0], [2.0], [3.0], [4.0]])
print(f"{'D5 silent':<18}: (col - target).shape = {(col - target).shape}  (wanted (4,))")
print(f"{'':<18}  fixed -> shape {(col - target.ravel()).shape}")

# %% [markdown]
# ## 9. Vectorized features on the CI dataset

# %%
df = load_ci_runs()
la = df["lines_added"].to_numpy()
ld = df["lines_deleted"].to_numpy()
fc = df["files_changed"].to_numpy()
tc = df["tests_changed"].to_numpy()
hr = df["hour_of_day"].to_numpy()
y = df[TARGET].to_numpy()

features = np.column_stack([
    log_churn_vectorized(la, ld),
    safe_ratio(tc, fc),
    is_off_hours(hr).astype(np.float64),
])
print(f"feature matrix: shape={features.shape}, dtype={features.dtype}, "
      f"{features.nbytes / 1024:.0f} KiB")
print("first 3 rows [log_churn, test_ratio, off_hours]:")
print(np.round(features[:3], 3))

Zf = standardize(features)
print(f"standardized means ~0: {np.allclose(Zf.mean(axis=0), 0)}, stds ~1: "
      f"{np.allclose(Zf.std(axis=0), 1)}")

off = is_off_hours(hr)
print(f"failure rate off-hours : {y[off].mean():.1%}  ({off.sum():,} runs)")
print(f"failure rate daytime   : {y[~off].mean():.1%}  ({(~off).sum():,} runs)")

by_hour = rate_by_group(hr, y, n_groups=24)
print(f"hourly failure rate: min {by_hour.min():.1%} (hour {by_hour.argmin()}), "
      f"max {by_hour.max():.1%} (hour {by_hour.argmax()})")
