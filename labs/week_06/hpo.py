"""Hyperparameter search with Optuna, tracked in MLflow as one parent run plus one nested run per trial."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch
from torch import nn

from labs.week_05.tabular import TabularData
from labs.week_05.train import MLP, evaluate, make_loader, seed_everything

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class HpoResult:
    best_params: dict
    best_val_loss: float
    n_complete: int
    n_pruned: int
    best_so_far: list[float]
    parent_run_id: str
    test_auc: float
    val_auc: float
    seconds: float


def suggest_params(trial: optuna.Trial) -> dict:
    """The search space. Log scales for anything that spans orders of magnitude."""
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "width": trial.suggest_int("width", 16, 256, log=True),
        "lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
    }


def build(params: dict, n_features: int) -> nn.Module:
    return MLP(n_features, (params["width"],) * params["n_layers"], dropout=params["dropout"])


def train_one(
    params: dict,
    d: TabularData,
    epochs: int,
    seed: int,
    trial: optuna.Trial | None = None,
    on_epoch: Callable[[int, float], None] | None = None,
) -> tuple[nn.Module, list[float]]:
    """Train and return the model plus per-epoch validation loss. Reports to Optuna for pruning."""
    seed_everything(seed)
    model = build(params, d.n_features)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    val_losses: list[float] = []
    for epoch in range(epochs):
        model.train()
        for xb, yb in make_loader(d.x_train, d.y_train, params["batch_size"], True, seed + epoch):
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_loss, _ = evaluate(model, d.x_val, d.y_val)
        val_losses.append(val_loss)
        if on_epoch is not None:
            on_epoch(epoch, val_loss)
        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned
    return model, val_losses


def run_hpo(
    d: TabularData,
    *,
    n_trials: int = 20,
    epochs: int = 12,
    sampler: str = "tpe",
    seed: int = 0,
    tracking_uri: str,
    experiment: str = "day-29-hpo",
    storage: str | None = None,
) -> HpoResult:
    """Run a study. Every trial is a nested MLflow run under one parent run."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    samplers = {
        "tpe": optuna.samplers.TPESampler(seed=seed, n_startup_trials=5),
        "random": optuna.samplers.RandomSampler(seed=seed),
    }
    study = optuna.create_study(
        direction="minimize",
        sampler=samplers[sampler],
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        study_name=f"ci-mlp-{sampler}-{seed}",
        storage=storage,
    )
    start = time.perf_counter()
    with mlflow.start_run(run_name=f"study-{sampler}") as parent:
        mlflow.set_tags({"optuna.sampler": sampler, "stage": "hpo"})
        mlflow.log_params({"n_trials": n_trials, "epochs": epochs, "sampler": sampler, "seed": seed})

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial)
            with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
                mlflow.log_params(params)
                mlflow.set_tag("optuna.trial_number", trial.number)

                def log_epoch(epoch: int, value: float) -> None:
                    mlflow.log_metric("val_loss", value, step=epoch)

                try:
                    _, losses = train_one(params, d, epochs, seed + trial.number, trial, log_epoch)
                except optuna.TrialPruned:
                    mlflow.set_tag("optuna.state", "PRUNED")
                    raise
                mlflow.set_tag("optuna.state", "COMPLETE")
                mlflow.log_metric("best_val_loss", min(losses))
                return min(losses)

        study.optimize(objective, n_trials=n_trials)

        best = study.best_params
        model, _ = train_one(best, d, epochs, seed)  # retrain the winner once, then touch test
        _, val_auc = evaluate(model, d.x_val, d.y_val)
        _, test_auc = evaluate(model, d.x_test, d.y_test)
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metrics({
            "best_val_loss": study.best_value, "val_auc": val_auc, "test_auc": test_auc,
            "n_complete": len(done), "n_pruned": len(pruned),
        })
        best_so_far = np.minimum.accumulate(
            [t.value if t.value is not None else np.inf for t in study.trials]
        ).tolist()
        return HpoResult(
            best_params=best,
            best_val_loss=study.best_value,
            n_complete=len(done),
            n_pruned=len(pruned),
            best_so_far=best_so_far,
            parent_run_id=parent.info.run_id,
            test_auc=test_auc,
            val_auc=val_auc,
            seconds=time.perf_counter() - start,
        )


def default_tracking_uri(out: Path) -> str:
    return f"sqlite:///{out / 'mlflow.db'}"
