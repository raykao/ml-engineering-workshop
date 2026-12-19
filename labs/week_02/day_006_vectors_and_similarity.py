# %% [markdown]
# # Day 6 — Vectors and similarity: "find similar CI runs"
#
# Run as a script:  `uv run python labs/week_02/day_006_vectors_and_similarity.py`
# or cell by cell in VS Code / Jupyter. Helpers live in `labs/week_02/similarity.py`.

# %%
import time

import numpy as np
import pandas as pd

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES, TARGET
from labs.week_02.similarity import (
    cosine_similarity,
    dot,
    euclidean_distance,
    fit_standardizer,
    l1_norm,
    l2_norm,
    standardize,
    top_k,
)

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

# %% [markdown]
# ## 1. Warm up by hand: the numbers from the session text

# %%
a = np.array([3.0, 4.0])
b = np.array([4.0, 3.0])
c = np.array([6.0, 8.0])  # same direction as a, twice as long

print("L1 norm of a:", l1_norm(a))
print("L2 norm of a:", l2_norm(a))
print("a . b      :", dot(a, b))
print("cos(a, b)  :", round(cosine_similarity(a, b), 4))
print("cos(a, c)  :", round(cosine_similarity(a, c), 4), "(same direction -> 1.0)")
print("dist(a, b) :", round(euclidean_distance(a, b), 4))
print("dist(a, c) :", round(euclidean_distance(a, c), 4), "(far apart, yet cosine says identical)")

# %% [markdown]
# ## 2. Turn CI runs into vectors
#
# Each run becomes a row of 11 numbers (the numeric features). `cache_hit` has missing values;
# fill them with the column mean so every vector is complete (Week 3 covers imputation properly).

# %%
df = load_ci_runs()
features = list(NUMERIC_FEATURES)
frame = df[features].astype(float)
frame["cache_hit"] = frame["cache_hit"].fillna(frame["cache_hit"].mean())
X_raw = frame.to_numpy()
y = df[TARGET].to_numpy()
print("X_raw shape:", X_raw.shape)
print("per-feature std (raw units):")
print(pd.Series(X_raw.std(axis=0), index=features).round(2).sort_values(ascending=False))

# %% [markdown]
# ## 3. Why scale matters
#
# Compute how much each feature contributes to the squared Euclidean distance between random pairs
# of runs. On raw data a handful of large-unit features drown out everything else.

# %%
rng = np.random.default_rng(0)
i, j = rng.integers(0, len(X_raw), size=(2, 5_000))


def distance_share(X: np.ndarray) -> pd.Series:
    sq = (X[i] - X[j]) ** 2
    return pd.Series(sq.sum(axis=0) / sq.sum(), index=features)


mean, std = fit_standardizer(X_raw)
X = standardize(X_raw, mean, std)

share = pd.DataFrame({"raw": distance_share(X_raw), "standardized": distance_share(X)})
print((share * 100).round(1).sort_values("raw", ascending=False).to_string())
print(f"\nstandardized columns: max |mean| = {np.abs(X.mean(axis=0)).max():.1e}, "
      f"std = {X.std(axis=0).round(3).tolist()}")

# %% [markdown]
# ## 4. Search: the 5 most similar past runs
#
# Pick a "query" run (a large change with no tests touched that failed) and find its neighbours
# with both metrics, on standardized vectors.

# %%
candidates = df.index[(df["lines_added"] > 400) & (df["tests_changed"] == 0) & (df[TARGET] == 1)]
q = int(candidates[0])
show = ["lines_added", "lines_deleted", "files_changed", "tests_changed", "author_tenure_days",
        "author_recent_failures", "hour_of_day", "repo_flaky_tests", TARGET]
print(f"query run index {q}:")
print(df.loc[[q], show].to_string())

for metric in ("cosine", "euclidean"):
    idx, scores = top_k(X[q], X, k=5, metric=metric, exclude=q)
    out = df.loc[idx, show].copy()
    out[metric] = scores.round(3)
    print(f"\nTop 5 by {metric}:")
    print(out.to_string())

cos_idx, _ = top_k(X[q], X, k=5, metric="cosine", exclude=q)
euc_idx, _ = top_k(X[q], X, k=5, metric="euclidean", exclude=q)
print("\noverlap between the two top-5 lists:", len(set(cos_idx) & set(euc_idx)), "of 5")

# %% [markdown]
# ## 5. Raw vs standardized: what does the search "see"?

# %%
raw_idx, _ = top_k(X_raw[q], X_raw, k=5, metric="euclidean", exclude=q)
print("Top 5 by euclidean on RAW features:")
print(df.loc[raw_idx, show].to_string())

# %% [markdown]
# ## 6. Is similarity useful? A k-nearest-neighbours preview
#
# For 1,000 random query runs, look at the failure rate of their 5 nearest neighbours.
# If similar runs tend to share outcomes, failed queries should have more failed neighbours.

# %%
queries = rng.choice(len(X), size=1_000, replace=False)
rows = []
for metric, data in (("cosine", X), ("euclidean", X), ("euclidean (raw)", X_raw)):
    name = "euclidean" if metric.startswith("euclidean") else "cosine"
    neigh_rate = np.array(
        [y[top_k(data[qi], data, k=5, metric=name, exclude=qi)[0]].mean() for qi in queries]
    )
    rows.append({
        "metric": metric,
        "neighbour fail rate | query failed": neigh_rate[y[queries] == 1].mean(),
        "neighbour fail rate | query passed": neigh_rate[y[queries] == 0].mean(),
    })
print(f"base failure rate: {y.mean():.3f}")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# %% [markdown]
# ## 7. Vectorization pays off
#
# One query against 20,000 runs: a Python loop vs one matrix-vector product.

# %%
t0 = time.perf_counter()
loop_scores = np.array([cosine_similarity(X[q], row) for row in X])
t_loop = time.perf_counter() - t0
t0 = time.perf_counter()
vec_scores = (X @ X[q]) / (np.linalg.norm(X, axis=1) * np.linalg.norm(X[q]))
t_vec = time.perf_counter() - t0
print(f"loop: {t_loop * 1000:.1f} ms   vectorized: {t_vec * 1000:.2f} ms   "
      f"same answer: {np.allclose(loop_scores, vec_scores)}")
