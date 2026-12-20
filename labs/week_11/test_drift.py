import numpy as np
import pandas as pd
import pytest

from labs.week_11.drift import chi2_categorical, drift_table, ks, psi, psi_categorical, verdict


def test_psi_is_zero_for_identical_samples_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20_000)
    assert psi(ref, ref) == pytest.approx(0.0, abs=1e-9)
    small = psi(ref, rng.normal(0.1, 1, size=20_000))
    large = psi(ref, rng.normal(1.0, 1, size=20_000))
    assert small < 0.05 and large > 0.25


def test_psi_matches_a_hand_computed_example():
    ref = np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=float)
    cur = np.array([1, 2, 2, 2, 3, 4, 4, 4], dtype=float)
    # Quartile edges are 1.75, 2.5, 3.25 -> reference bins hold 2 rows each (25% per bin).
    ref_p = np.array([0.25, 0.25, 0.25, 0.25])
    cur_p = np.array([1 / 8, 3 / 8, 1 / 8, 3 / 8])
    expected = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    assert psi(ref, cur, bins=4) == pytest.approx(expected)


def test_psi_is_not_symmetric_in_general_but_is_nonnegative():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=5000), rng.lognormal(size=5000)
    assert psi(a, b) >= 0 and psi(b, a) >= 0


def test_psi_survives_empty_bins_and_unseen_values_via_epsilon():
    ref = np.zeros(1000)
    ref[:500] = 1
    cur = np.full(1000, 2.0)
    assert np.isfinite(psi(ref, cur))


def test_nans_are_ignored_by_psi_and_ks():
    ref = np.array([1.0, 2.0, 3.0, np.nan] * 500)
    cur = np.array([1.0, 2.0, 3.0] * 500)
    assert psi(ref, cur) == pytest.approx(0.0, abs=1e-9)
    assert ks(ref, cur)[0] == pytest.approx(0.0, abs=1e-9)


def test_categorical_statistics():
    ref = pd.Series(["a"] * 800 + ["b"] * 200)
    same = pd.Series(["a"] * 80 + ["b"] * 20)
    shifted = pd.Series(["a"] * 500 + ["b"] * 400 + ["c"] * 100)
    assert psi_categorical(ref, same) == pytest.approx(0.0, abs=1e-9)
    assert psi_categorical(ref, shifted) > 0.25
    assert chi2_categorical(ref, shifted) < 1e-6


def test_ks_pvalue_flags_a_trivial_shift_at_large_n_but_psi_does_not():
    rng = np.random.default_rng(2)
    ref, cur = rng.normal(size=200_000), rng.normal(0.02, 1, size=200_000)
    assert ks(ref, cur)[1] < 0.05
    assert verdict(psi(ref, cur)) == "ok"


def test_verdict_thresholds():
    assert [verdict(v) for v in (0.0, 0.1, 0.2499, 0.25)] == ["ok", "watch", "watch", "ALERT"]


def test_drift_table_ranks_the_shifted_feature_first():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"x": rng.normal(size=5000), "y": rng.normal(size=5000), "c": "a"})
    cur = pd.DataFrame({"x": rng.normal(size=5000), "y": rng.normal(2, 1, size=5000), "c": "a"})
    table = drift_table(ref, cur, ["x", "y"], ["c"])
    assert table.feature.iloc[0] == "y" and table.verdict.iloc[0] == "ALERT"
