"""Reusable pieces of the supervised learning workflow (Day 11 onwards).

* ``three_way_split`` - stratified train / validation / test split of a DataFrame.
* ``make_logreg`` - a leakage-safe logistic regression Pipeline (impute + scale + one-hot).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def three_way_split(
    df: pd.DataFrame,
    *,
    val_size: float = 0.2,
    test_size: float = 0.2,
    stratify_col: str | None = TARGET,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into (train, validation, test) DataFrames.

    ``val_size`` and ``test_size`` are fractions of the *whole* dataset, so the defaults give a
    60 / 20 / 20 split. If ``stratify_col`` is given, every split keeps that column's class mix.
    """
    if not 0 < val_size < 1 or not 0 < test_size < 1 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be in (0, 1) and sum to less than 1")
    strat = df[stratify_col] if stratify_col else None
    rest, test = train_test_split(df, test_size=test_size, stratify=strat, random_state=seed)
    strat_rest = rest[stratify_col] if stratify_col else None
    # val_size is relative to the whole dataset; convert it to a fraction of what's left.
    train, val = train_test_split(
        rest, test_size=val_size / (1 - test_size), stratify=strat_rest, random_state=seed
    )
    return train, val, test


def make_logreg(
    numeric: list[str],
    categorical: list[str],
    *,
    alpha: float = 1.0,
    l1_ratio: float = 0.0,
) -> Pipeline:
    """Return impute -> scale -> one-hot -> logistic regression as one Pipeline.

    Because every preprocessing step lives inside the Pipeline, ``fit`` learns medians, means
    and category lists from the training data only, which prevents preprocessing leakage.
    ``alpha`` is the regularization strength (scikit-learn >= 1.10; older code used ``C=1/alpha``).
    """
    transformers = []
    if numeric:
        transformers.append(
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)
        )
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    pre = ColumnTransformer(transformers)
    model = LogisticRegression(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000)
    return Pipeline([("pre", pre), ("model", model)])
