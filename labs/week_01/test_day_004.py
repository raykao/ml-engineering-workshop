import numpy as np
import pandas as pd
import pytest

from labs.week_01.day_004_eda import (
    best_threshold_accuracy,
    class_balance,
    failure_rate_by,
    missing_report,
    skew_report,
    target_correlations,
)


@pytest.fixture
def runs() -> pd.DataFrame:
    return pd.DataFrame({
        "runner_os": ["ubuntu", "ubuntu", "ubuntu", "windows", "windows"],
        "cache_hit": [1.0, np.nan, 1.0, 0.0, np.nan],
        "duration": [200.0, 210.0, 190.0, 40.0, 50.0],
        "noise": [1.0, 5.0, 3.0, 2.0, 4.0],
        "failed": [0, 0, 1, 1, 1],
    })


def test_class_balance_counts_and_shares(runs):
    balance = class_balance(runs["failed"])
    assert balance.loc[1, "runs"] == 3
    assert balance.loc[0, "share"] == pytest.approx(0.4)


def test_missing_report_lists_only_columns_with_missing_values(runs):
    report = missing_report(runs)
    assert list(report.index) == ["cache_hit"]
    assert report.loc["cache_hit", "pct_missing"] == pytest.approx(40.0)


def test_failure_rate_by_group_and_lift(runs):
    table = failure_rate_by(runs, "runner_os")
    assert list(table.index) == ["windows", "ubuntu"]
    assert table.loc["windows", "failure_rate"] == 1.0
    assert table.loc["ubuntu", "lift"] == pytest.approx((1 / 3) / 0.6)


def test_skew_report_log1p_reduces_right_skew():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": np.floor(rng.lognormal(3, 1.3, size=5_000))})
    report = skew_report(df, ["x"])
    assert report.loc["x", "skew_raw"] > 3
    assert abs(report.loc["x", "skew_log1p"]) < 0.5


def test_target_correlations_sorted_by_absolute_value(runs):
    corr = target_correlations(runs, ["noise", "duration"], target="failed")
    assert corr.index[0] == "duration"
    assert corr["duration"] < 0


def test_best_threshold_accuracy_finds_perfect_separator(runs):
    threshold, accuracy = best_threshold_accuracy(runs["duration"], runs["failed"])
    assert accuracy == 1.0  # every failure is shorter than every pass
    assert 190.0 <= threshold < 200.0


def test_best_threshold_accuracy_ignores_missing_values():
    x = pd.Series([1.0, 2.0, np.nan, 10.0, 11.0])
    y = pd.Series([0, 0, 1, 1, 1])
    _, accuracy = best_threshold_accuracy(x, y)
    assert accuracy == 1.0
