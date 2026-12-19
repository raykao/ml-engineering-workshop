"""MLflow helpers shared by the Week 4 labs (Days 16, 17 and 20).

Everything MLflow writes goes under ``labs/week_04/output/`` unless you point
``MLFLOW_TRACKING_URI`` at a tracking server (for example ``http://127.0.0.1:5000``).
"""

from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from labs.common.data import DATA_DIR, load_ci_runs
from labs.week_04.pipeline import build_pipeline, evaluate, features_and_target, time_split

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_DB = OUTPUT_DIR / "mlflow.db"
DEFAULT_ARTIFACTS = OUTPUT_DIR / "mlartifacts"
EXPERIMENT_NAME = "build-failure"
MODEL_NAME = "build-failure-predictor"
SELECTION_METRIC = "val_pr_auc"

# skops (MLflow 3's default, safe format for scikit-learn) refuses to load any type it hasn't
# been told to trust. We list, per model family, exactly the types we reviewed and trust:
# our own feature function, plus the tree structures used by the tree ensembles.
SKOPS_TRUSTED_TYPES = {
    "logreg": ["labs.week_04.pipeline.add_features", "numpy.dtype"],
    "hgb": ["labs.week_04.pipeline.add_features", "numpy.dtype",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
    "rf": ["labs.week_04.pipeline.add_features", "numpy.dtype", "sklearn.tree._tree.Tree"],
}

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

# Our integer columns never contain missing values, so MLflow's "integer column" hint is noise here.
warnings.filterwarnings("ignore", message=r"Hint: Inferred schema contains integer column")
warnings.filterwarnings("ignore", message=r"The specified dataset source can be interpreted")
# Quieten per-model environment-capture chatter ("Detected uv project", unpinned pip).
for _name in ("mlflow.utils.environment", "mlflow.utils.uv_utils"):
    logging.getLogger(_name).setLevel(logging.ERROR)


def configure_tracking(default_db: Path = DEFAULT_DB) -> str:
    """Use $MLFLOW_TRACKING_URI if set (e.g. a server), else a local SQLite file under output/."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        default_db.parent.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{default_db}"
    mlflow.set_tracking_uri(uri)
    return uri


def get_or_create_experiment(name: str = EXPERIMENT_NAME, artifact_dir: Path | None = None) -> str:
    """Return the experiment id, creating it with an explicit artifact location when local.

    Without a server, MLflow would default the artifact root to ./mlruns in the *current working
    directory*. With an http(s) tracking server, the server decides (its --artifacts-destination).
    """
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        location = None
        if not mlflow.get_tracking_uri().startswith(("http://", "https://", "databricks")):
            artifact_dir = artifact_dir or DEFAULT_ARTIFACTS
            artifact_dir.mkdir(parents=True, exist_ok=True)
            location = artifact_dir.resolve().as_uri()
        exp_id = mlflow.create_experiment(name, artifact_location=location)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_splits(df: pd.DataFrame | None = None) -> Splits:
    """60/20/20 split by time: train on the oldest runs, select on val, report on test."""
    df = load_ci_runs() if df is None else df
    dev, test = time_split(df, test_frac=0.2)
    train, val = time_split(dev, test_frac=0.25)
    return Splits(train, val, test)


def model_requirements() -> list[str]:
    """Pin just what the model needs at inference time (not the whole dev lockfile)."""
    pkgs = ["mlflow", "scikit-learn", "pandas", "numpy", "skops"]
    return [f"{p}=={version(p)}" for p in pkgs]


def eval_figures(y_true, y_proba, threshold: float, title: str) -> dict[str, plt.Figure]:
    """ROC + precision-recall curves, and a confusion matrix at the chosen threshold."""
    fig_curves, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax1)
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, ax=ax2)
    fig_curves.suptitle(title)
    fig_curves.tight_layout()

    fig_cm, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (y_proba >= threshold).astype(int), ax=ax, colorbar=False
    )
    ax.set_title(f"threshold = {threshold:.2f}")
    fig_cm.tight_layout()
    return {"plots/roc_pr_curves.png": fig_curves, "plots/confusion_matrix.png": fig_cm}


def report_markdown(name: str, params: dict[str, Any], metrics: dict[str, float]) -> str:
    rows = "\n".join(f"| {k} | {v:.4f} |" for k, v in metrics.items())
    return (
        f"# Evaluation report: {name}\n\nParameters: `{params}`\n\n"
        f"Validation split (time-based, 20% of runs)\n\n| metric | value |\n| --- | --- |\n{rows}\n"
    )


def train_and_log(
    model: str,
    params: dict[str, Any],
    splits: Splits,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
    log_model: bool = True,
) -> dict[str, Any]:
    """Fit one pipeline, evaluate on validation, and log everything to the active experiment."""
    X_train, y_train = features_and_target(splits.train)
    X_val, y_val = features_and_target(splits.val)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"model_family": model, "stage": "sweep", **(tags or {})})
        mlflow.log_params({"model": model, **params, "n_train": len(X_train)})
        source = str(DATA_DIR / "ci_runs.csv")
        train_ds = mlflow.data.from_pandas(
            splits.train, source=source, name="ci_runs_train", targets="failed"
        )
        val_ds = mlflow.data.from_pandas(splits.val, source=source, name="ci_runs_val",
                                         targets="failed")
        mlflow.log_input(train_ds, context="training")
        mlflow.log_input(val_ds, context="validation")

        pipe = build_pipeline(model, **params).fit(X_train, y_train)
        proba = pipe.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, proba)

        model_id = None
        if log_model:
            info = mlflow.sklearn.log_model(
                pipe,
                name="model",
                signature=infer_signature(X_val, pipe.predict_proba(X_val)),
                input_example=X_val.head(3),
                pyfunc_predict_fn="predict_proba",
                pip_requirements=model_requirements(),
                skops_trusted_types=SKOPS_TRUSTED_TYPES[model],
            )
            model_id = info.model_id
        # With model_id + dataset, the metrics land on the run AND on the LoggedModel.
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()}, model_id=model_id,
                           dataset=val_ds)

        for path, fig in eval_figures(y_val, proba, metrics["threshold"], run_name or model).items():
            mlflow.log_figure(fig, path)
            plt.close(fig)
        mlflow.log_dict({"params": params, "val_metrics": metrics}, "eval/report.json")
        mlflow.log_text(report_markdown(run_name or model, params, metrics), "eval/report.md")

    return {"run_id": run.info.run_id, "model_id": model_id, "metrics": metrics, "pipeline": pipe}


SWEEP: list[tuple[str, dict[str, Any]]] = [
    ("logreg", {"alpha": 1.0}),
    ("logreg", {"alpha": 100.0}),
    ("logreg", {"alpha": 1000.0}),
    ("hgb", {"learning_rate": 0.1, "max_iter": 200}),
    ("hgb", {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15}),
    ("hgb", {"learning_rate": 0.05, "max_iter": 200, "max_depth": 3}),
    ("rf", {"n_estimators": 200, "min_samples_leaf": 20}),
    ("rf", {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5}),
]


def run_sweep(
    splits: Splits, configs: list[tuple[str, dict[str, Any]]] = SWEEP, sweep_tag: str = "day16"
) -> list[dict[str, Any]]:
    results = []
    for model, params in configs:
        name = model + "-" + "-".join(f"{k}={v}" for k, v in params.items())
        res = train_and_log(model, params, splits, run_name=name, tags={"sweep": sweep_tag})
        results.append(res)
        print(f"{name:<55} val_roc_auc={res['metrics']['roc_auc']:.4f} "
              f"val_pr_auc={res['metrics']['pr_auc']:.4f}")
    return results


def best_run(experiment_id: str, metric: str = SELECTION_METRIC, filter_string: str = ""):
    """Highest-``metric`` finished run in the experiment (a pandas row), or None."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=" and ".join(filter(None, ["attributes.status = 'FINISHED'", filter_string])),
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    return None if runs.empty else runs.iloc[0]


def log_fitted_model(
    pipe,
    model: str,
    params: dict[str, Any],
    X_example: pd.DataFrame,
    metrics: dict[str, float],
    run_name: str,
    tags: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Log an already-fitted pipeline plus its metrics in a new run. Returns (run_id, model_id)."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"model_family": model, **(tags or {})})
        mlflow.log_params({"model": model, **params})
        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=infer_signature(X_example, pipe.predict_proba(X_example)),
            input_example=X_example.head(3),
            pyfunc_predict_fn="predict_proba",
            pip_requirements=model_requirements(),
            skops_trusted_types=SKOPS_TRUSTED_TYPES[model],
        )
        mlflow.log_metrics(metrics, model_id=info.model_id)
    return run.info.run_id, info.model_id
