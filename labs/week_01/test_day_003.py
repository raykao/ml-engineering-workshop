import numpy as np
import pandas as pd
import pytest

from labs.week_01.day_003_numpy import (
    is_off_hours,
    log_churn_loop,
    log_churn_vectorized,
    rate_by_group,
    safe_ratio,
    standardize,
)


def test_vectorized_churn_matches_loop():
    added = np.array([0, 1, 10, 4_000])
    deleted = np.array([0, 0, 5, 123])
    expected = log_churn_loop(added.tolist(), deleted.tolist())
    np.testing.assert_allclose(log_churn_vectorized(added, deleted), expected)


def test_standardize_gives_zero_mean_unit_std_and_handles_constant_columns():
    X = np.array([[1.0, 5.0, 100.0], [2.0, 5.0, 300.0], [3.0, 5.0, 500.0]])
    Z = standardize(X)
    assert Z.shape == X.shape
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z[:, [0, 2]].std(axis=0), 1.0)
    np.testing.assert_array_equal(Z[:, 1], 0.0)


def test_safe_ratio_returns_zero_for_zero_denominator():
    np.testing.assert_array_equal(safe_ratio([1, 2, 3], [2, 0, 3]), [0.5, 0.0, 1.0])


@pytest.mark.parametrize(("hour", "expected"), [(21, False), (22, True), (0, True), (5, True),
                                                (6, False), (12, False)])
def test_is_off_hours_boundaries(hour, expected):
    assert bool(is_off_hours(np.array([hour]))[0]) is expected


def test_rate_by_group_matches_pandas_groupby():
    rng = np.random.default_rng(0)
    group = rng.integers(0, 5, size=1_000)
    flag = rng.integers(0, 2, size=1_000)
    expected = pd.Series(flag).groupby(group).mean().reindex(range(6), fill_value=0.0)
    np.testing.assert_allclose(rate_by_group(group, flag, n_groups=6), expected.to_numpy())
