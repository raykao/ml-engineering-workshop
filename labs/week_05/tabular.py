"""Tabular CI-runs data prepared for neural networks (Days 21, 24-30).

Month 1 built scikit-learn preprocessing inside a ``Pipeline``. A neural network needs the same
thing: numbers only, on comparable scales, with missing values filled in. We reuse that Month 1
preprocessing (everything but the final model), fit it on the training months only, and hand back
plain float32 arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.pipeline import Pipeline

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import TARGET
from labs.week_03.build_failure_model import build_pipeline, time_split


@dataclass
class TabularData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    preprocessor: Pipeline

    @property
    def n_features(self) -> int:
        return self.x_train.shape[1]


def _dense(a) -> np.ndarray:
    return (a.toarray() if sparse.issparse(a) else np.asarray(a)).astype(np.float32)


def make_tabular_data(engineered: bool = True, df: pd.DataFrame | None = None) -> TabularData:
    """Time-split the CI runs and return standardized, one-hot encoded float32 arrays.

    ``engineered=True`` adds the Day 15 features (log churn, interactions...). The preprocessor is
    fit on the training months only, so validation and test cannot leak into it.
    """
    df = load_ci_runs() if df is None else df
    train, val, test = time_split(df)
    full = build_pipeline("logreg", engineered=engineered)
    pre = Pipeline(full.steps[:-1])  # everything except the logistic regression
    x_train = _dense(pre.fit_transform(train, train[TARGET]))
    return TabularData(
        x_train=x_train,
        y_train=train[TARGET].to_numpy(dtype=np.float32),
        x_val=_dense(pre.transform(val)),
        y_val=val[TARGET].to_numpy(dtype=np.float32),
        x_test=_dense(pre.transform(test)),
        y_test=test[TARGET].to_numpy(dtype=np.float32),
        feature_names=list(pre[-1].get_feature_names_out()),
        train_df=train,
        val_df=val,
        test_df=test,
        preprocessor=pre,
    )
