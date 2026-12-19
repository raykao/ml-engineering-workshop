from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from labs.common.make_ci_dataset import TARGET, generate
from labs.week_03.build_failure_model import (
    ENGINEERED_FEATURES,
    add_features,
    build_pipeline,
    time_split,
)
from labs.week_03.leakage import is_time_ordered

OUT = Path(__file__).resolve().parent / "output" / "pytest"


@pytest.fixture(scope="module")
def df():
    return generate(rows=4_000, seed=3)


def test_add_features_is_row_wise_and_does_not_need_the_label(df):
    raw = df.drop(columns=[TARGET, "build_duration_sec"])
    before = raw.copy()
    out = add_features(raw)
    pd.testing.assert_frame_equal(raw, before)  # input not mutated
    assert set(ENGINEERED_FEATURES) <= set(out.columns)
    # Row-wise: engineering a single row gives the same answer as engineering the whole frame.
    one = add_features(raw.iloc[[123]])
    pd.testing.assert_frame_equal(one, out.iloc[[123]])


def test_add_features_interactions_by_hand():
    row = pd.DataFrame({
        "lines_added": [400, 400, 10], "lines_deleted": [100, 100, 5],
        "files_changed": [9, 9, 1], "tests_changed": [0, 2, 0],
        "author_tenure_days": [30, 30, 30], "runner_os": ["windows", "ubuntu", "windows"],
        "language": ["rust", "rust", "python"], "hour_of_day": [23, 12, 5],
        "day_of_week": [4, 1, 0],
    })
    out = add_features(row)
    assert out["big_change_no_tests"].tolist() == [1, 0, 0]
    assert out["windows_rust_or_java"].tolist() == [1, 0, 0]
    assert out["off_hours"].tolist() == [1, 0, 1]
    assert out["is_friday"].tolist() == [1, 0, 0]
    assert out["log_churn"].iloc[0] == pytest.approx(np.log1p(500))


def test_time_split_is_ordered_disjoint_and_complete(df):
    train, val, test = time_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert is_time_ordered(train["timestamp"], val["timestamp"])
    assert is_time_ordered(val["timestamp"], test["timestamp"])


def test_time_split_rejects_bad_dates(df):
    with pytest.raises(ValueError):
        time_split(df, val_start="2026-11-01", test_start="2026-09-01")
    with pytest.raises(ValueError):
        time_split(df, val_start="2030-01-01", test_start="2030-02-01")


@pytest.mark.parametrize("spec", [
    {"kind": "logreg", "engineered": False},
    {"kind": "logreg", "engineered": True},
    {"kind": "logreg", "engineered": True, "target_encode": True},
    {"kind": "hgb", "engineered": True},
    {"kind": "majority"},
])
def test_build_pipeline_is_a_single_artifact_on_raw_records(df, spec):
    train, val, _ = time_split(df)
    model = build_pipeline(**spec).fit(train, train[TARGET])
    # Raw records straight from "the queue": no label, no leaky column, an unseen repo.
    incoming = val.drop(columns=[TARGET, "build_duration_sec"]).head(20).copy()
    incoming.loc[incoming.index[0], "repo"] = "svc-brand-new"
    proba = model.predict_proba(incoming)[:, 1]
    assert proba.shape == (20,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_pipeline_round_trips_through_joblib(df):
    train, val, _ = time_split(df)
    model = build_pipeline("logreg").fit(train, train[TARGET])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(loaded.predict_proba(val)[:, 1], model.predict_proba(val)[:, 1])


def test_build_pipeline_rejects_unknown_kind():
    with pytest.raises(ValueError):
        build_pipeline("neural_net")
