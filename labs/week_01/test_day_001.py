import pandas as pd
import pytest

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES
from labs.week_01.day_001_first_model import (
    majority_baseline_accuracy,
    save_and_reload,
    train_first_model,
)


def test_majority_baseline_accuracy_is_share_of_most_common_class():
    assert majority_baseline_accuracy(pd.Series([0, 0, 0, 1])) == 0.75
    assert majority_baseline_accuracy(pd.Series([1, 1, 0])) == pytest.approx(2 / 3)


def test_first_model_beats_baseline_only_slightly_and_catches_few_failures():
    _, metrics = train_first_model(load_ci_runs(), NUMERIC_FEATURES)
    assert metrics["test_rows"] == 4_000
    assert metrics["baseline_accuracy"] < metrics["accuracy"] < metrics["baseline_accuracy"] + 0.05
    assert metrics["failures_caught"] < 0.25 * metrics["failures_in_test"]


def test_saved_model_reloads_with_identical_predictions(tmp_path):
    df = load_ci_runs().head(2_000)
    model, _ = train_first_model(df, NUMERIC_FEATURES)
    reloaded = save_and_reload(model, tmp_path / "model.joblib")
    X = df[NUMERIC_FEATURES]
    assert (reloaded.predict_proba(X) == model.predict_proba(X)).all()
