"""End-to-end MLflow test: log a model, register it, load it by alias. Uses a throwaway SQLite
store under labs/week_04/output/pytest/, never the Day 16-17 database."""

import mlflow
import pytest
from mlflow import MlflowClient

from labs.common.data import load_ci_runs
from labs.week_04.pipeline import features_and_target
from labs.week_04.tracking import (
    configure_tracking,
    get_or_create_experiment,
    load_splits,
    train_and_log,
)


@pytest.fixture
def tracking(out_dir, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    uri = configure_tracking(default_db=out_dir / "mlflow.db")
    exp_id = get_or_create_experiment("pytest", artifact_dir=out_dir / "artifacts")
    yield uri, exp_id
    mlflow.set_tracking_uri(None)


def test_log_register_and_load_by_alias(tracking, out_dir):
    uri, _ = tracking
    assert uri.startswith("sqlite:///") and str(out_dir) in uri
    splits = load_splits(load_ci_runs().head(4000))

    result = train_and_log("logreg", {"alpha": 100.0}, splits, run_name="t")

    run = mlflow.get_run(result["run_id"])
    assert run.data.params["alpha"] == "100.0"
    assert 0.5 < run.data.metrics["val_roc_auc"] <= 1
    assert run.info.artifact_uri.startswith((out_dir / "artifacts").as_uri())
    logged = mlflow.get_logged_model(result["model_id"])
    assert logged.source_run_id == result["run_id"]
    assert "val_pr_auc" in {m.key for m in logged.metrics}

    mv = mlflow.register_model(f"models:/{result['model_id']}", "pytest-model")
    MlflowClient().set_registered_model_alias("pytest-model", "champion", mv.version)
    model = mlflow.pyfunc.load_model("models:/pytest-model@champion")
    X, _ = features_and_target(splits.test.head(4))
    proba = model.predict(X)
    assert proba.shape == (4, 2)

    with pytest.raises(Exception, match="(?i)missing"):
        model.predict(X.drop(columns="runner_os"))
