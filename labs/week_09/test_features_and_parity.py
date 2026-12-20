"""Unit tests for serving-friendly features and the parity policy (Days 42-43)."""

import numpy as np
import pytest

from labs.common.data import load_ci_runs
from labs.week_04.pipeline import add_features
from labs.week_09.features import (
    MODEL_INPUTS,
    engineer,
    featurize_frame,
    frame_to_onnx_feed,
    records_to_columns,
    to_onnx_feed,
)
from labs.week_09.parity import compare_probabilities


def test_numpy_features_match_month1_pandas_features():
    """Training-serving skew guard: the NumPy engineer() equals Month 1's add_features()."""
    df = load_ci_runs().head(2000)
    ours = engineer({c: df[c].to_numpy() for c in df.columns})
    theirs = add_features(df)
    for col in ("log_churn", "big_change_no_tests", "windows_jvm_or_rust", "off_hours"):
        np.testing.assert_allclose(ours[col], theirs[col].to_numpy(dtype=float))
    np.testing.assert_array_equal(ours["cache_hit_missing"], df["cache_hit"].isna().to_numpy())


def test_records_with_none_become_nan_and_missing_flag():
    base = {
        "repo": "svc-web",
        "language": "go",
        "runner_os": "ubuntu",
        "branch_type": "main",
        "lines_added": 10,
        "lines_deleted": 2,
        "files_changed": 1,
        "tests_changed": 0,
        "dependency_update": 0,
        "author_tenure_days": 100,
        "author_recent_failures": 0,
        "hour_of_day": 23,
        "day_of_week": 4,
        "repo_flaky_tests": 1,
        "cache_hit": None,
    }
    feed = to_onnx_feed(records_to_columns([base]))
    assert list(feed) == MODEL_INPUTS
    assert np.isnan(feed["cache_hit"][0, 0]) and feed["cache_hit_missing"][0, 0] == 1.0
    assert feed["off_hours"][0, 0] == 1.0
    assert feed["lines_added"].dtype == np.float32 and feed["repo"].shape == (1, 1)


def test_frame_and_record_paths_agree():
    df = load_ci_runs().head(50)
    records = df.drop(columns=["run_id", "timestamp", "failed", "build_duration_sec"]).to_dict(
        "records"
    )
    for key in (k for k in records[0] if isinstance(records[0][k], float)):
        for r in records:
            r[key] = None if np.isnan(r[key]) else r[key]
    a = frame_to_onnx_feed(df)
    b = to_onnx_feed(records_to_columns(records))
    for name in MODEL_INPUTS:
        np.testing.assert_array_equal(a[name], b[name])
    assert list(featurize_frame(df).columns) == MODEL_INPUTS


def test_parity_known_answers():
    a = np.array([0.1, 0.4, 0.6, 0.9])
    ok = compare_probabilities(a, a + 1e-7)
    assert ok.passed and ok.frac_over_atol == 0.0

    flipped = compare_probabilities(a, np.array([0.1, 0.6, 0.6, 0.9]))  # one row crosses 0.5
    assert not flipped.passed and flipped.label_agreement == pytest.approx(0.75)

    # A policy that tolerates a few large differences still reports them
    lenient = compare_probabilities(
        a, np.array([0.1, 0.45, 0.6, 0.9]), atol=1e-3, max_frac_over_atol=0.25
    )
    assert lenient.passed and lenient.max_abs == pytest.approx(0.05)


def test_parity_rejects_nan_and_shape_mismatch():
    with pytest.raises(ValueError):
        compare_probabilities([0.1, 0.2], [0.1, float("nan")])
    with pytest.raises(ValueError):
        compare_probabilities([0.1, 0.2], [0.1])
