# %% [markdown]
# # Day 1 — Your first model in ~10 lines (and why it is naive)
#
# Reference solution for Day 1. Run it top to bottom:
#
#     uv run python labs/week_01/day_001_first_model.py
#
# or cell by cell in VS Code / Jupyter (each `# %%` marker is a cell).

# %%
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES, TARGET

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SEED = 42


def majority_baseline_accuracy(y: pd.Series) -> float:
    """Accuracy of a 'model' that always predicts the most common class."""
    return float(y.value_counts(normalize=True).max())


def train_first_model(
    df: pd.DataFrame, features: list[str], seed: int = SEED
) -> tuple[HistGradientBoostingClassifier, dict[str, float]]:
    """Train a gradient-boosted tree model on a random 80/20 split.

    Returns the fitted model and a few plain numbers about how it did on the 20% it never saw.
    """
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = HistGradientBoostingClassifier(random_state=seed).fit(X_train, y_train)
    predictions = model.predict(X_test)
    failures = y_test == 1
    metrics = {
        "test_rows": float(len(y_test)),
        "accuracy": float((predictions == y_test).mean()),
        "baseline_accuracy": majority_baseline_accuracy(y_train),
        "failures_in_test": float(failures.sum()),
        "failures_caught": float((predictions[failures.to_numpy()] == 1).sum()),
    }
    return model, metrics


def save_and_reload(model: object, path: Path) -> object:
    """Serialize a model to disk and load it back (the model is just an artifact)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return joblib.load(path)


# %% [markdown]
# ## 1. Check your setup

# %%
print(f"Python       {sys.version.split()[0]}")
print(f"scikit-learn {sklearn.__version__}")
print(f"interpreter  {sys.executable}")

# %% [markdown]
# ## 2. The ~10-line version
#
# This is the whole thing. Load data, pick feature columns, split, fit, score.

# %%
df = load_ci_runs()
X, y = df[NUMERIC_FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = HistGradientBoostingClassifier(random_state=42).fit(X_train, y_train)
print(f"accuracy on unseen runs: {model.score(X_test, y_test):.3f}")

# %% [markdown]
# ## 3. Is that any good? Compare against doing nothing
#
# About 78% of CI runs pass. A "model" that always answers "pass" is right ~78% of the time.

# %%
model, metrics = train_first_model(df, NUMERIC_FEATURES)
print(f"rows in dataset        : {len(df):,}")
print(f"failure rate           : {df[TARGET].mean():.1%}")
print(f"model accuracy         : {metrics['accuracy']:.1%}")
print(f"always-'pass' accuracy : {metrics['baseline_accuracy']:.1%}")
print(
    f"failures caught        : {metrics['failures_caught']:.0f} "
    f"of {metrics['failures_in_test']:.0f}"
)

# %% [markdown]
# ## 4. Inference: ask the trained model about a new run
#
# Training happened once, above. Inference is calling the model on new inputs.

# %%
new_runs = pd.DataFrame(
    [
        # a small, well-tested change by an experienced author on a weekday afternoon
        {"lines_added": 12, "lines_deleted": 4, "files_changed": 2, "tests_changed": 1,
         "dependency_update": 0, "author_tenure_days": 1500, "author_recent_failures": 0,
         "hour_of_day": 14, "day_of_week": 1, "repo_flaky_tests": 0, "cache_hit": 1.0},
        # a huge change with no tests, by a new author, at 2 a.m. on a Friday, cold cache
        {"lines_added": 2400, "lines_deleted": 900, "files_changed": 40, "tests_changed": 0,
         "dependency_update": 1, "author_tenure_days": 20, "author_recent_failures": 4,
         "hour_of_day": 2, "day_of_week": 4, "repo_flaky_tests": 6, "cache_hit": 0.0},
    ]
)[NUMERIC_FEATURES]
for label, p_fail in zip(["small, safe change", "huge, risky change"],
                         model.predict_proba(new_runs)[:, 1]):
    print(f"{label:<20} P(fail) = {p_fail:.2f}")

# %% [markdown]
# ## 5. A model is architecture + weights
#
# Logistic regression has the simplest possible architecture: a weighted sum of the inputs
# squashed into 0..1. Training only chooses the numbers (weights). Here are all of them.

# %%
small_features = ["lines_added", "files_changed", "tests_changed"]
tiny = LogisticRegression(max_iter=1_000).fit(np.log1p(df[small_features]), df[TARGET])
for name, weight in zip(small_features, tiny.coef_[0]):
    print(f"{'weight for log1p(' + name + ')':<32} = {weight:+.3f}")
print(f"{'bias (intercept)':<32} = {tiny.intercept_[0]:+.3f}")

# %% [markdown]
# ## 6. The model is an artifact you can ship

# %%
path = OUTPUT_DIR / "day_001_first_model.joblib"
reloaded = save_and_reload(model, path)
same = np.array_equal(reloaded.predict_proba(X_test), model.predict_proba(X_test))
print(f"saved {path.name}: {path.stat().st_size / 1024:.0f} KiB, "
      f"{model.n_iter_} trees, identical predictions after reload: {same}")
