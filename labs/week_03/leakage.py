"""Cheap, automatic checks for data leakage (Day 11).

None of these checks *prove* a dataset is leak-free. They catch the most common, most expensive
mistakes before you celebrate a suspiciously good model:

* ``single_feature_auc`` / ``flag_suspicious_features`` - a feature that predicts the label almost
  perfectly on its own is far more likely to be leakage than genius (target leakage).
* ``count_overlap`` - the same rows (or the same IDs) in train and test (train-test contamination).
* ``is_time_ordered`` - every training row happened before every test row (temporal leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def _out_of_fold_target_mean(x: pd.Series, y: pd.Series, n_splits: int, seed: int) -> np.ndarray:
    """Encode a categorical column as the mean label of its category, computed out-of-fold.

    Each row's value comes from folds that did *not* contain that row, so a unique ID column
    can't score a perfect AUC just by memorising each row's own label.
    """
    x = x.astype("string").fillna("<missing>").to_numpy()
    y = np.asarray(y, dtype=float)
    encoded = np.empty(len(x), dtype=float)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, enc_idx in folds.split(x, y):
        means = pd.Series(y[fit_idx]).groupby(x[fit_idx]).mean()
        encoded[enc_idx] = pd.Series(x[enc_idx]).map(means).fillna(y[fit_idx].mean()).to_numpy()
    return encoded


def single_feature_auc(
    X: pd.DataFrame, y: pd.Series, *, n_splits: int = 5, seed: int = 0
) -> pd.DataFrame:
    """Score how well each column, on its own, ranks positives above negatives.

    Returns one row per column with:

    * ``auc`` - ROC-AUC of the raw column as a score (0.5 = useless, 1.0 or 0.0 = perfect).
    * ``strength`` - ``max(auc, 1 - auc)``, so a perfectly *inverted* feature also scores 1.0.
    * ``kind`` - how the column was scored (numeric, datetime, or categorical via out-of-fold
      target-mean encoding).

    Sorted by ``strength``, strongest first.
    """
    y = pd.Series(np.asarray(y), index=X.index)
    if y.nunique() != 2:
        raise ValueError("single_feature_auc needs a binary target")
    rows = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            kind = "numeric"
            values = s.astype(float)
            values = values.fillna(values.median() if values.notna().any() else 0.0).to_numpy()
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "datetime"
            values = s.astype("int64").to_numpy(dtype=float)
        else:
            kind = "categorical"
            values = _out_of_fold_target_mean(s, y, n_splits, seed)
        auc = 0.5 if np.unique(values).size < 2 else float(roc_auc_score(y, values))
        rows.append({"feature": col, "auc": auc, "strength": max(auc, 1 - auc), "kind": kind})
    out = pd.DataFrame(rows).sort_values("strength", ascending=False, ignore_index=True)
    return out


def flag_suspicious_features(
    X: pd.DataFrame, y: pd.Series, *, threshold: float = 0.8, **kwargs
) -> list[str]:
    """Return the columns whose single-feature AUC strength is at or above ``threshold``.

    0.8 is a deliberately conservative default for noisy, real-world labels: if one column alone
    beats most published models for your problem, investigate it before you train anything.
    """
    scores = single_feature_auc(X, y, **kwargs)
    return scores.loc[scores["strength"] >= threshold, "feature"].tolist()


def count_overlap(a: pd.DataFrame, b: pd.DataFrame, columns: list[str]) -> int:
    """Number of rows in ``b`` whose values in ``columns`` also appear in some row of ``a``.

    Use an ID column (e.g. ``["run_id"]``) to catch the same record in both splits, or all the
    feature columns to catch exact duplicate examples.
    """
    keys_a = pd.MultiIndex.from_frame(a[columns].astype("string").fillna("<NA>"))
    keys_b = pd.MultiIndex.from_frame(b[columns].astype("string").fillna("<NA>"))
    return int(keys_b.isin(keys_a).sum())


def is_time_ordered(earlier: pd.Series, later: pd.Series) -> bool:
    """True if every timestamp in ``earlier`` is strictly before every timestamp in ``later``."""
    return bool(pd.to_datetime(earlier).max() < pd.to_datetime(later).min())
