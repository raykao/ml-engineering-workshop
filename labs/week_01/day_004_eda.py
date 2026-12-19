# %% [markdown]
# # Day 4 — Exploratory data analysis (EDA) of the CI-runs dataset
#
# Reference solution for Day 4. Plots are written to `labs/week_01/output/`.
#
#     uv run python labs/week_01/day_004_eda.py

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed; we save figures to files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import (
    CATEGORICAL_FEATURES,
    LEAKY_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def class_balance(y: pd.Series) -> pd.DataFrame:
    """Count and share of each class."""
    return pd.DataFrame({"runs": y.value_counts(), "share": y.value_counts(normalize=True)})


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Columns with at least one missing value, with counts and percentages."""
    n_missing = df.isna().sum()
    report = pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / len(df)})
    return report[report["n_missing"] > 0].sort_values("n_missing", ascending=False)


def failure_rate_by(df: pd.DataFrame, column: str, target: str = TARGET) -> pd.DataFrame:
    """Runs, failures and failure rate per value of `column`, plus lift vs the overall rate."""
    table = df.groupby(column, observed=True, dropna=False)[target].agg(
        runs="size", failures="sum", failure_rate="mean"
    )
    table["lift"] = table["failure_rate"] / df[target].mean()
    return table.sort_values("failure_rate", ascending=False)


def skew_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Skewness of each column before and after a log1p transform."""
    return pd.DataFrame({
        "skew_raw": df[columns].skew(),
        "skew_log1p": np.log1p(df[columns]).skew(),
    })


def target_correlations(df: pd.DataFrame, columns: list[str], target: str = TARGET) -> pd.Series:
    """Pearson correlation of each numeric column with the target, sorted by absolute size."""
    corr = df[columns].corrwith(df[target])
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def best_threshold_accuracy(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Best accuracy achievable with a single rule `x <= t` (or `x > t`) predicting y == 1.

    Tries the 1st..99th percentiles of x as thresholds, all at once via broadcasting.
    Rows where x is missing are ignored. Returns (threshold, accuracy).
    """
    mask = x.notna().to_numpy()
    xv, yv = x.to_numpy(dtype=float)[mask], y.to_numpy()[mask].astype(bool)
    thresholds = np.unique(np.percentile(xv, np.arange(1, 100)))
    pred_below = xv[:, None] <= thresholds[None, :]            # (n, t)
    acc_below = (pred_below == yv[:, None]).mean(axis=0)       # (t,)
    acc = np.maximum(acc_below, 1 - acc_below)                 # also allow the `x > t` rule
    best = int(acc.argmax())
    return float(thresholds[best]), float(acc[best])


def single_feature_separation(df: pd.DataFrame, columns: list[str],
                              target: str = TARGET) -> pd.DataFrame:
    """For each column: best single-threshold accuracy and how far it beats 'always pass'."""
    baseline = df[target].value_counts(normalize=True).max()
    rows = {c: best_threshold_accuracy(df[c], df[target]) for c in columns}
    out = pd.DataFrame(rows, index=["threshold", "accuracy"]).T
    out["gain_over_baseline"] = out["accuracy"] - baseline
    return out.sort_values("accuracy", ascending=False)


def save(fig: plt.Figure, name: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 3)
sns.set_theme(style="whitegrid")

# %% [markdown]
# ## 1. First look: shape, dtypes, a few rows

# %%
df = load_ci_runs()
print(f"{df.shape[0]:,} rows x {df.shape[1]} columns")
print(df.dtypes.value_counts().to_string())
print(df.head(3).T)

# %% [markdown]
# ## 2. Make dtypes honest: categoricals and datetimes

# %%
before = df.memory_usage(deep=True).sum()
for col in CATEGORICAL_FEATURES:
    df[col] = df[col].astype("category")
after = df.memory_usage(deep=True).sum()
print(f"memory: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB after converting "
      f"{len(CATEGORICAL_FEATURES)} string columns to category")
print(f"runner_os categories: {list(df['runner_os'].cat.categories)}")
print(f"time range: {df['timestamp'].min():%Y-%m-%d} -> {df['timestamp'].max():%Y-%m-%d}")
monthly = df.groupby(df["timestamp"].dt.to_period("M"))[TARGET].agg(["size", "mean"])
print(f"runs per month: {monthly['size'].min()}-{monthly['size'].max()}, "
      f"monthly failure rate: {monthly['mean'].min():.1%}-{monthly['mean'].max():.1%}")

# %% [markdown]
# ## 3. The target: class imbalance

# %%
balance = class_balance(df[TARGET])
print(balance)
fig, ax = plt.subplots(figsize=(4, 3))
sns.countplot(x=TARGET, data=df, ax=ax)
ax.set_title("Class balance: failed (1) vs passed (0)")
print(f"saved {save(fig, 'day_004_class_balance.png').name}")

# %% [markdown]
# ## 4. Summary statistics and skew

# %%
print(df[NUMERIC_FEATURES + LEAKY_COLUMNS].describe().T[["mean", "50%", "std", "min", "max"]])
skewed = skew_report(df, ["lines_added", "lines_deleted", "files_changed", "author_tenure_days"])
print(skewed)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
sns.histplot(df["lines_added"], bins=80, ax=axes[0])
axes[0].set_title("lines_added (raw): long right tail")
sns.histplot(np.log1p(df["lines_added"]), bins=50, ax=axes[1])
axes[1].set_title("log1p(lines_added): roughly bell-shaped")
print(f"saved {save(fig, 'day_004_lines_added_skew.png').name}")

# %% [markdown]
# ## 5. Missing data: is it random?

# %%
print(missing_report(df))
print(failure_rate_by(df.assign(cache_hit=df["cache_hit"].map({1.0: "hit", 0.0: "miss"})
                                .fillna("unknown")), "cache_hit"))

# %% [markdown]
# ## 6. Failure rate by group

# %%
for col in ["runner_os", "branch_type", "language"]:
    print(failure_rate_by(df, col), end="\n\n")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
for ax, col in zip(axes, ["runner_os", "branch_type", "language"]):
    rates = failure_rate_by(df, col)["failure_rate"]
    sns.barplot(x=rates.index.astype(str), y=rates.to_numpy(), ax=ax, order=rates.index.astype(str))
    ax.axhline(df[TARGET].mean(), color="black", linestyle="--", linewidth=1)
    ax.set_title(f"failure rate by {col}")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
print(f"saved {save(fig, 'day_004_failure_rate_by_group.png').name}")

by_hour = failure_rate_by(df, "hour_of_day").sort_index()
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(by_hour.index, by_hour["failure_rate"])
ax.axhline(df[TARGET].mean(), color="black", linestyle="--", linewidth=1)
ax.set(title="failure rate by hour of day", xlabel="hour (UTC)", ylabel="failure rate")
print(f"saved {save(fig, 'day_004_failure_rate_by_hour.png').name}")
night = df["hour_of_day"].isin([22, 23, 0, 1, 2, 3, 4, 5])
print(f"failure rate 22:00-05:59: {df.loc[night, TARGET].mean():.1%} vs "
      f"06:00-21:59: {df.loc[~night, TARGET].mean():.1%}")

# %% [markdown]
# ## 7. Correlation (and its limits)

# %%
numeric_cols = NUMERIC_FEATURES + LEAKY_COLUMNS
corr = target_correlations(df, numeric_cols)
print(corr.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df[numeric_cols + [TARGET]].corr(), cmap="vlag", center=0, ax=ax)
ax.set_title("Pearson correlation matrix")
print(f"saved {save(fig, 'day_004_correlation_heatmap.png').name}")

# %% [markdown]
# ## 8. One column is too good to be true

# %%
separation = single_feature_separation(df, numeric_cols)
print(f"baseline (always 'pass'): {df[TARGET].value_counts(normalize=True).max():.1%}")
print(separation.head(5).round(3))

fig, ax = plt.subplots(figsize=(7, 3.5))
sns.histplot(data=df, x="build_duration_sec", hue=TARGET, bins=60, stat="density",
             common_norm=False, element="step", ax=ax)
ax.set_title("build_duration_sec by outcome: almost no overlap. Suspicious!")
print(f"saved {save(fig, 'day_004_build_duration_by_class.png').name}")
print("QUESTION: would we know build_duration_sec at the moment we want to predict?")
