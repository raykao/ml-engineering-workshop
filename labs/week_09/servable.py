"""The two models Month 3 ships, and the data they train on.

* ``train_sklearn``: preprocessing + logistic regression / gradient boosting as ONE scikit-learn
  ``Pipeline`` over the serving-friendly features in ``features.py``.
* ``FailureMLP`` / ``train_mlp``: a small PyTorch multi-layer perceptron (MLP) on the same
  preprocessed matrix. It exists so you have a *neural* model to export; it is not better than
  logistic regression on this data (the generator is additive in logit space), and that is fine.
  If you built your own model in Month 2, you can substitute it wherever the labs use
  ``FailureMLP`` (keep the input/output shapes in mind).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, TARGET
from labs.week_04.pipeline import time_split
from labs.week_09.features import NUMERIC_INPUTS, featurize_frame

SEED = 42


@dataclass
class Splits:
    """Raw frames (what a client would send) plus the featurized model-input frames."""

    train_raw: pd.DataFrame
    test_raw: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


def get_splits(drifted: bool = False, test_frac: float = 0.2) -> Splits:
    """Time-ordered split of the CI-runs data (oldest 80% trains, newest 20% tests)."""
    train, test = time_split(load_ci_runs(drifted=drifted), test_frac=test_frac)
    return Splits(
        train_raw=train,
        test_raw=test,
        X_train=featurize_frame(train),
        X_test=featurize_frame(test),
        y_train=train[TARGET].to_numpy(),
        y_test=test[TARGET].to_numpy(),
    )


def build_preprocessor() -> ColumnTransformer:
    """One-hot the categoricals; median-impute and standardize the numerics.

    No ``add_indicator``: the missing-value flag is an explicit feature (``cache_hit_missing``),
    which keeps this transformer exportable to ONNX.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", numeric, NUMERIC_INPUTS),
        ]
    )


def build_sklearn(model: str = "logreg") -> Pipeline:
    if model == "logreg":
        estimator = LogisticRegression(alpha=100.0, max_iter=2000)
    elif model == "hgb":
        estimator = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=4, random_state=SEED
        )
    else:
        raise ValueError(f"unknown model {model!r}; choose 'logreg' or 'hgb'")
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def train_sklearn(splits: Splits | None = None, model: str = "logreg") -> Pipeline:
    splits = splits or get_splits()
    return build_sklearn(model).fit(splits.X_train, splits.y_train)


class FailureMLP(nn.Module):
    """Dense input -> two hidden layers -> one logit. Returns the *logit*, not a probability."""

    def __init__(self, in_features: int, hidden: tuple[int, int] = (64, 32), dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ProbabilityHead(nn.Module):
    """Wrap a logit model so the exported graph returns probabilities, like predict_proba."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


def train_mlp(
    splits: Splits | None = None,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 2e-3,
    hidden: tuple[int, int] = (64, 32),
) -> tuple[FailureMLP, ColumnTransformer]:
    """Fit the preprocessor on train, then train the MLP. Returns (model in eval mode, preprocessor)."""
    splits = splits or get_splits()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    pre = build_preprocessor().fit(splits.X_train)
    X = torch.tensor(pre.transform(splits.X_train), dtype=torch.float32)
    y = torch.tensor(splits.y_train, dtype=torch.float32)
    model = FailureMLP(X.shape[1], hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), batch_size):
            idx = order[i : i + batch_size]
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
    return model.eval(), pre


def mlp_predict_proba(model: nn.Module, pre: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.tensor(pre.transform(X), dtype=torch.float32))
    return torch.sigmoid(logits).numpy()
