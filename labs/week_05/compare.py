"""MLP vs logistic regression vs XGBoost on the CI-runs time split (Day 24)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from labs.week_05.tabular import TabularData
from labs.week_05.train import MLP, fit, predict_proba, seed_everything


def classical_baselines(d: TabularData) -> list[dict]:
    """Logistic regression and XGBoost on the same preprocessed arrays the MLP sees."""
    rows = []
    logreg = LogisticRegression(alpha=1.0, max_iter=2000).fit(d.x_train, d.y_train)
    boost = xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
        random_state=0, eval_metric="logloss", n_jobs=4,
    ).fit(d.x_train, d.y_train)
    for name, model in (("logistic regression", logreg), ("XGBoost", boost)):
        rows.append({
            "model": name,
            "params": d.n_features + 1 if name.startswith("logistic") else None,
            "val_auc": roc_auc_score(d.y_val, model.predict_proba(d.x_val)[:, 1]),
            "test_auc": roc_auc_score(d.y_test, model.predict_proba(d.x_test)[:, 1]),
            "seed": None,
        })
    return rows


def mlp_runs(
    d: TabularData,
    hidden_options: tuple[tuple[int, ...], ...] = ((32,), (64, 32), (256, 256)),
    seeds: tuple[int, ...] = (0, 1, 2),
    max_epochs: int = 30,
    patience: int = 3,
    batch_size: int = 256,
) -> list[dict]:
    """Train each MLP shape for each seed with early stopping on validation loss."""
    rows = []
    data = (d.x_train, d.y_train, d.x_val, d.y_val)
    for hidden in hidden_options:
        for seed in seeds:
            seed_everything(seed)
            net = MLP(d.n_features, hidden)
            hist = fit(net, data, epochs=max_epochs, batch_size=batch_size, lr=1e-3, seed=seed,
                       patience=patience)
            rows.append({
                "model": "MLP " + "-".join(map(str, hidden)),
                "params": sum(p.numel() for p in net.parameters()),
                "val_auc": roc_auc_score(d.y_val, predict_proba(net, d.x_val)),
                "test_auc": roc_auc_score(d.y_test, predict_proba(net, d.x_test)),
                "seed": seed,
                "best_epoch": hist.best_epoch + 1,
            })
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Mean and standard deviation of AUC across seeds, per model."""
    df = pd.DataFrame(rows)
    out = df.groupby("model", sort=False).agg(
        params=("params", "first"), val_auc=("val_auc", "mean"),
        test_auc=("test_auc", "mean"), test_auc_std=("test_auc", "std"),
    )
    return out.reset_index()


def set_threads(n: int = 4) -> None:
    torch.set_num_threads(n)
    np.random.seed(0)
