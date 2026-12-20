"""Train the CI-failure network, track it, register it and apply an evaluation gate (Days 38 and 40).

    uv run python -m labs.week_08.train_register                       # laptop: SQLite MLflow, local registry
    uv run python -m labs.week_08.train_register --catalog main --schema ml   # Databricks: Unity Catalog

The same file is the entry point of the Databricks job in ``databricks.yml``. The only things that change
between the two worlds are the MLflow backend and the model name (see ``dbx.py``).

Promotion rules (the *gate*), decided on the **validation** AUC so the test set stays untouched:

1. the candidate must reach ``--min-auc``;
2. it must not be worse than the current ``champion`` by more than ``--max-regression``.

The new version always gets the alias ``candidate``. Only a version that passes the gate gets
``champion`` (the previous champion is kept under ``previous`` for a one-step rollback).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import torch
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import MLP, evaluate, fit, predict_proba, seed_everything
from labs.week_07.eval_tools import bootstrap_ci, expected_calibration_error
from labs.week_08.ci_serving import INPUT_COLUMNS, CIFailureNet
from labs.week_08.data_prep import prepare
from labs.week_08.dbx import OUT, configure_mlflow, qualified_model_name

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGED_MODULES = [
    "labs/__init__.py",
    "labs/common/__init__.py",
    "labs/common/make_ci_dataset.py",
    "labs/week_03/__init__.py",
    "labs/week_03/build_failure_model.py",
    "labs/week_03/evaluation.py",
    "labs/week_05/__init__.py",
    "labs/week_05/train.py",
    "labs/week_08/__init__.py",
    "labs/week_08/ci_serving.py",
]


@dataclass(frozen=True)
class Gate:
    passed: bool
    reason: str


def decide_promotion(candidate_auc: float, champion_auc: float | None, min_auc: float, max_regression: float) -> Gate:
    """The promotion rule as a pure function, so it can be tested without MLflow."""
    if candidate_auc < min_auc:
        return Gate(False, f"candidate val AUC {candidate_auc:.4f} is below the floor {min_auc:.4f}")
    if champion_auc is None:
        return Gate(True, "no champion yet and the candidate clears the floor")
    if candidate_auc < champion_auc - max_regression:
        return Gate(False, f"candidate val AUC {candidate_auc:.4f} is worse than champion {champion_auc:.4f} "
                           f"by more than {max_regression:.4f}")
    return Gate(True, f"candidate val AUC {candidate_auc:.4f} vs champion {champion_auc:.4f}: within tolerance")


def stage_code(dest: Path) -> Path:
    """Copy only the modules the model needs at serving time into ``dest/labs`` and return that directory."""
    if dest.exists():
        shutil.rmtree(dest)
    for rel in STAGED_MODULES:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    return dest / "labs"


def model_requirements() -> list[str]:
    """What the model needs at inference time. ``torch`` loses its local suffix (``+cpu``) so it also
    resolves on a GPU or Databricks image."""
    pins = [f"{p}=={version(p)}" for p in ("mlflow", "scikit-learn", "pandas", "numpy", "joblib", "cloudpickle")]
    return [*pins, f"torch=={version('torch').split('+')[0]}"]


def load_training_frame(source_table: str | None) -> pd.DataFrame:
    """Local CSV by default; a Unity Catalog / Delta table when ``source_table`` is given (Databricks only)."""
    if source_table is None:
        from labs.common.data import load_ci_runs

        return load_ci_runs()
    from pyspark.sql import SparkSession  # only exists where Spark does

    return SparkSession.builder.getOrCreate().table(source_table).toPandas()


def model_card(name: str, params: dict, metrics: dict, gate: Gate) -> str:
    return f"""# {name}

**Task.** Predict, when a GitHub Actions run is queued, whether it will fail.
**Model.** Multilayer perceptron ({params['hidden']}), trained with Adam on time-split CI-run data.

## Metrics (time split: train < 2026-09-01 <= validation < 2026-11-01 <= test)
| metric | value |
|---|---|
| validation ROC-AUC | {metrics['val_auc']:.4f} |
| test ROC-AUC (95% bootstrap CI) | {metrics['test_auc']:.4f} ({metrics['test_auc_lo']:.4f} to {metrics['test_auc_hi']:.4f}) |
| logistic regression test ROC-AUC (same features) | {metrics['baseline_logreg_test_auc']:.4f} |
| test expected calibration error | {metrics['test_ece']:.4f} |

## Promotion gate
{'PASSED' if gate.passed else 'BLOCKED'}: {gate.reason}

## Intended use and limits
Triage and routing of CI runs. The data is synthetic, the network does not beat logistic regression
on these tabular features (see the table), and the model was never evaluated on repositories or runners
absent from the training months. It must not be used for anything that affects people.
"""


def train_and_register(
    *,
    experiment: str = "ci-failure-net",
    model_name: str = "ci_failure_net",
    catalog: str | None = None,
    schema: str | None = None,
    source_table: str | None = None,
    hidden: tuple[int, ...] = (64, 32),
    dropout: float = 0.1,
    epochs: int = 20,
    seed: int = 0,
    min_auc: float = 0.68,
    max_regression: float = 0.005,
    tracking_uri: str | None = None,
) -> dict:
    target = configure_mlflow(experiment, tracking_uri)
    full_name = qualified_model_name(model_name, catalog, schema, target)
    client = MlflowClient()

    silver = prepare(load_training_frame(source_table))  # validated, de-duplicated, time-ordered
    data = make_tabular_data(df=silver)
    seed_everything(seed)
    params = {"hidden": list(hidden), "dropout": dropout, "epochs": epochs, "seed": seed, "optimizer": "adam",
              "lr": 1e-3, "batch_size": 128, "patience": 4, "n_train": len(data.x_train),
              "n_features": data.n_features}
    net = MLP(data.n_features, hidden=hidden, dropout=dropout)

    with mlflow.start_run(run_name="mlp-ci-failure") as run:
        mlflow.log_params(params)
        hist = fit(net, (data.x_train, data.y_train, data.x_val, data.y_val), epochs=epochs,
                   batch_size=params["batch_size"], lr=params["lr"], seed=seed, patience=params["patience"])
        for step, (tl, vl, va) in enumerate(zip(hist.train_loss, hist.val_loss, hist.val_auc, strict=True)):
            mlflow.log_metrics({"train_loss": tl, "val_loss": vl, "val_auc_epoch": va}, step=step)

        p_test = predict_proba(net, data.x_test)
        _, val_auc = evaluate(net, data.x_val, data.y_val)
        _, auc_lo, auc_hi = bootstrap_ci(roc_auc_score, data.y_test, p_test, n_boot=300)
        baseline = LogisticRegression(max_iter=1000).fit(data.x_train, data.y_train)
        metrics = {
            "val_auc": val_auc,
            "test_auc": float(roc_auc_score(data.y_test, p_test)),
            "test_auc_lo": auc_lo,
            "test_auc_hi": auc_hi,
            "test_ece": expected_calibration_error(data.y_test, p_test),
            "baseline_logreg_test_auc": float(roc_auc_score(data.y_test, baseline.predict_proba(data.x_test)[:, 1])),
            "best_epoch": float(hist.best_epoch),
        }
        mlflow.log_metrics(metrics)

        # The gate compares against whatever currently holds the `champion` alias (if anything).
        champion_auc = champion_version = None
        try:
            champion_version = client.get_model_version_by_alias(full_name, "champion")
            champion_auc = float(champion_version.tags["val_auc"])
        except (MlflowException, KeyError):
            pass
        gate = decide_promotion(metrics["val_auc"], champion_auc, min_auc, max_regression)
        mlflow.log_dict({"passed": gate.passed, "reason": gate.reason, "min_auc": min_auc,
                         "max_regression": max_regression, "champion_val_auc": champion_auc}, "gate.json")
        mlflow.log_text(model_card(full_name, params, metrics, gate), "model_card.md")
        mlflow.set_tag("gate", "passed" if gate.passed else "blocked")

        artifact_dir = OUT / "model_artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(data.preprocessor, artifact_dir / "preprocessor.joblib")
        torch.save(net.state_dict(), artifact_dir / "weights.pt")
        (artifact_dir / "config.json").write_text(
            json.dumps({"n_in": data.n_features, "hidden": list(hidden), "dropout": dropout}))
        example = data.test_df[INPUT_COLUMNS].head(5)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=CIFailureNet(),
            artifacts={"preprocessor": str(artifact_dir / "preprocessor.joblib"),
                       "weights": str(artifact_dir / "weights.pt"),
                       "config": str(artifact_dir / "config.json")},
            signature=infer_signature(example, pd.DataFrame({"failure_probability": p_test[:5].astype(float)})),
            input_example=example,
            pip_requirements=model_requirements(),
            code_paths=[str(stage_code(OUT / "staged_code"))],
        )

    registered = mlflow.register_model(info.model_uri, full_name)
    client.set_model_version_tag(full_name, registered.version, "val_auc", f"{metrics['val_auc']:.6f}")
    client.set_model_version_tag(full_name, registered.version, "gate", "passed" if gate.passed else "blocked")
    client.set_registered_model_alias(full_name, "candidate", registered.version)
    if gate.passed:
        if champion_version is not None:
            client.set_registered_model_alias(full_name, "previous", champion_version.version)
        client.set_registered_model_alias(full_name, "champion", registered.version)

    result = {
        "run_id": run.info.run_id,
        "model_name": full_name,
        "version": registered.version,
        "metrics": metrics,
        "gate": asdict(gate),
        "aliases": dict(client.get_registered_model(full_name).aliases),
        "tracking_uri": target.tracking_uri,
        "registry_uri": target.registry_uri,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "last_run.json").write_text(json.dumps(result, indent=2))
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="ci-failure-net",
                   help="on Databricks this must be an absolute workspace path, e.g. /Shared/ci-failure-net")
    p.add_argument("--model-name", default="ci_failure_net")
    p.add_argument("--catalog", help="Unity Catalog catalog (Databricks only)")
    p.add_argument("--schema", help="Unity Catalog schema (Databricks only)")
    p.add_argument("--source-table", help="read training data from this table instead of the local CSV")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-auc", type=float, default=0.68)
    p.add_argument("--max-regression", type=float, default=0.005)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    result = train_and_register(experiment=a.experiment, model_name=a.model_name, catalog=a.catalog,
                                schema=a.schema, source_table=a.source_table, epochs=a.epochs, seed=a.seed,
                                min_auc=a.min_auc, max_regression=a.max_regression)
    m = result["metrics"]
    print(f"model      : {result['model_name']} v{result['version']}  (run {result['run_id'][:8]})")
    print(f"val AUC    : {m['val_auc']:.4f}   test AUC {m['test_auc']:.4f} "
          f"[{m['test_auc_lo']:.4f}, {m['test_auc_hi']:.4f}]   logreg {m['baseline_logreg_test_auc']:.4f}")
    print(f"gate       : {'PASSED' if result['gate']['passed'] else 'BLOCKED'} - {result['gate']['reason']}")
    print(f"aliases    : {result['aliases']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
