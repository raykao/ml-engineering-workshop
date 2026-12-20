"""Tests for the A/B-test helpers."""

import numpy as np
import pytest
from scipy.stats import chi2_contingency

from labs.week_20.abtest import (
    peeking_false_positive_rate,
    sample_size_per_arm,
    srm_p_value,
    two_proportion_test,
)


def test_z_test_agrees_with_chi_square_on_the_2x2_table():
    k_a, n_a, k_b, n_b = 400, 500, 430, 500
    res = two_proportion_test(k_a, n_a, k_b, n_b)
    chi2_stat, p, _, _ = chi2_contingency([[k_a, n_a - k_a], [k_b, n_b - k_b]], correction=False)
    assert res["z"] ** 2 == pytest.approx(chi2_stat)
    assert res["p_value"] == pytest.approx(p)
    assert res["ci95"][0] < res["diff"] < res["ci95"][1]


def test_sample_size_gives_the_promised_power():
    n = sample_size_per_arm(0.80, 0.85)
    rng = np.random.default_rng(1)
    wins = sum(two_proportion_test(rng.binomial(n, 0.80), n, rng.binomial(n, 0.85), n)["p_value"] < 0.05
               for _ in range(2000))
    assert 0.76 < wins / 2000 < 0.84
    assert sample_size_per_arm(0.80, 0.81) > 10 * sample_size_per_arm(0.80, 0.85)   # ~ 1 / delta^2


def test_srm_flags_a_lopsided_split_only():
    assert srm_p_value(5000, 5040) > 0.5
    assert srm_p_value(5000, 5400) < 0.001


def test_peeking_inflates_false_positives():
    once = peeking_false_positive_rate(0.8, 1000, looks=1, trials=1000)
    often = peeking_false_positive_rate(0.8, 1000, looks=10, trials=1000)
    assert once < 0.08 and often > 0.12
