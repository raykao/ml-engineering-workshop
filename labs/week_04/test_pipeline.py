import numpy as np
import pandas as pd
import pytest

from labs.common.data import load_ci_runs
from labs.week_04.pipeline import (
    ENGINEERED_FEATURES,
    add_features,
    build_pipeline,
    evaluate,
    features_and_target,
    time_split,
)


@pytest.fixture(scope="module")
def runs() -> pd.DataFrame:
    return load_ci_runs()


def test_add_features_is_pure_and_adds_columns(runs):
    X, _ = features_and_target(runs.head(50))
    before = X.copy()
    out = add_features(X)
    pd.testing.assert_frame_equal(X, before)
    assert set(ENGINEERED_FEATURES) <= set(out.columns)
    assert out["off_hours"].isin([0, 1]).all()


def test_add_features_big_change_without_tests():
    X = pd.DataFrame({"lines_added": [1000, 1000, 1], "lines_deleted": [0, 0, 0],
                      "tests_changed": [0, 2, 0], "runner_os": ["ubuntu"] * 3,
                      "language": ["go"] * 3, "hour_of_day": [12] * 3})
    assert add_features(X)["big_change_no_tests"].tolist() == [1, 0, 0]


def test_time_split_puts_the_future_in_test(runs):
    shuffled = runs.sample(frac=1, random_state=0)
    train, test = time_split(shuffled, test_frac=0.25)
    assert len(train) + len(test) == len(runs)
    assert len(test) == len(runs) // 4
    assert train["timestamp"].max() <= test["timestamp"].min()


@pytest.mark.parametrize("frac", [0, 1, -0.1, 1.5])
def test_time_split_rejects_bad_fractions(runs, frac):
    with pytest.raises(ValueError):
        time_split(runs, test_frac=frac)


def test_evaluate_with_explicit_threshold():
    y = np.array([0, 0, 1, 1])
    m = evaluate(y, np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5, cost_fp=1, cost_fn=5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert (m["precision"], m["recall"]) == (0.5, 0.5)
    assert m["cost_per_run"] == pytest.approx((1 * 1 + 5 * 1) / 4)
    assert m["base_rate"] == 0.5


def test_evaluate_picks_cost_minimising_threshold_when_none_given():
    y = np.array([0, 0, 0, 1, 1])
    m = evaluate(y, np.array([0.1, 0.2, 0.3, 0.35, 0.9]))
    assert 0.3 < m["threshold"] <= 0.35
    assert m["cost_per_run"] == 0.0


@pytest.mark.parametrize("model", ["logreg", "hgb", "rf"])
def test_build_pipeline_fits_and_tolerates_missing_and_unseen_values(runs, model):
    train, test = time_split(runs.head(3000))
    X, y = features_and_target(train)
    params = {"n_estimators": 10} if model == "rf" else {}
    pipe = build_pipeline(model, **params).fit(X, y)
    X_new, _ = features_and_target(test.head(5))
    X_new.loc[X_new.index[0], "cache_hit"] = np.nan
    X_new.loc[X_new.index[1], "runner_os"] = "freebsd"
    proba = pipe.predict_proba(X_new)
    assert proba.shape == (5, 2)
    assert np.allclose(proba.sum(axis=1), 1)


def test_build_pipeline_rejects_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("svm")
