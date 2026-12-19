"""Compact, self-contained training pipeline for Week 4.

Week 3 builds this step by step. Week 4 needs a stable, importable version of it so the MLflow,
DVC and CI labs have something to track, version and gate. Three public functions:

* ``build_pipeline(model, **params)`` -> an unfitted scikit-learn ``Pipeline``
* ``time_split(df, test_frac)``       -> (train, test) split on the timestamp, no shuffling
* ``evaluate(y_true, y_proba)``        -> dict of metrics incl. a cost-based threshold
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

ENGINEERED_FEATURES = ["log_churn", "big_change_no_tests", "windows_jvm_or_rust", "off_hours"]
MODELS = ("logreg", "hgb", "rf")
DEFAULT_COST_FP = 1.0  # cost of flagging a run that would have passed (an extra check)
DEFAULT_COST_FN = 5.0  # cost of missing a run that fails (a broken main, a wasted review cycle)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add the hand-built interaction features (pure function: same input -> same output)."""
    X = X.copy()
    churn = np.log1p(X["lines_added"] + X["lines_deleted"])
    X["log_churn"] = churn
    X["big_change_no_tests"] = ((churn > 5.0) & (X["tests_changed"] == 0)).astype(int)
    X["windows_jvm_or_rust"] = (
        (X["runner_os"] == "windows") & X["language"].isin(["rust", "java"])
    ).astype(int)
    X["off_hours"] = ((X["hour_of_day"] >= 22) | (X["hour_of_day"] <= 5)).astype(int)
    return X


def _estimator(model: str, params: dict[str, Any], seed: int):
    if model == "logreg":
        return LogisticRegression(max_iter=2000, **params)
    if model == "hgb":
        return HistGradientBoostingClassifier(random_state=seed, **params)
    if model == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    raise ValueError(f"unknown model {model!r}; choose one of {MODELS}")


def build_pipeline(model: str = "logreg", seed: int = 42, **params: Any) -> Pipeline:
    """Feature engineering + preprocessing + estimator, as one fit/predict object."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ("num", numeric, NUMERIC_FEATURES + ENGINEERED_FEATURES),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", preprocess),
        ("model", _estimator(model, params, seed)),
    ])


def time_split(
    df: pd.DataFrame, test_frac: float = 0.2, time_col: str = "timestamp"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future: the oldest (1 - test_frac) rows train."""
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    ordered = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    cut = round(len(ordered) * (1 - test_frac))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select only the columns that are known *before* a run starts (no leaky columns)."""
    return df[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy(), df[TARGET].copy()


def best_threshold(
    y_true, y_proba, cost_fp: float = DEFAULT_COST_FP, cost_fn: float = DEFAULT_COST_FN
) -> tuple[float, float]:
    """Return (threshold, cost_per_run) that minimises the expected cost on this data."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [
        (cost_fp * np.sum((y_proba >= t) & (y_true == 0))
         + cost_fn * np.sum((y_proba < t) & (y_true == 1))) / len(y_true)
        for t in thresholds
    ]
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])


def evaluate(
    y_true,
    y_proba,
    threshold: float | None = None,
    cost_fp: float = DEFAULT_COST_FP,
    cost_fn: float = DEFAULT_COST_FN,
) -> dict[str, float]:
    """Threshold-free and threshold-dependent metrics for a binary classifier.

    If ``threshold`` is None, the cost-minimising threshold on this data is used.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if threshold is None:
        threshold, _ = best_threshold(y_true, y_proba, cost_fp, cost_fn)
    y_pred = (y_proba >= threshold).astype(int)
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "cost_per_run": (cost_fp * fp + cost_fn * fn) / len(y_true),
        "base_rate": float(y_true.mean()),
    }
