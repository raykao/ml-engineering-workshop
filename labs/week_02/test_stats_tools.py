import numpy as np
import pytest

from labs.week_02.stats_tools import (
    bayes_posterior,
    bernoulli_log_likelihood,
    bootstrap_ci,
    bootstrap_diff_ci,
    normal_approx_ci,
)


def test_bayes_posterior_hand_calculation():
    # 0.8 * 0.05 / (0.8 * 0.05 + 0.1 * 0.95) = 0.04 / 0.135
    assert bayes_posterior(0.05, 0.80, 0.10) == pytest.approx(0.04 / 0.135)
    assert bayes_posterior(0.5, 0.9, 0.9) == pytest.approx(0.5)  # useless test learns nothing


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    values = (rng.random(2_000) < 0.2).astype(int)
    est, lo, hi = bootstrap_ci(values, seed=3)
    assert lo < est < hi
    assert est == pytest.approx(values.mean())
    assert bootstrap_ci(values, seed=3) == (est, lo, hi)


def test_bootstrap_ci_agrees_with_normal_approximation_for_large_n():
    rng = np.random.default_rng(1)
    values = (rng.random(5_000) < 0.3).astype(int)
    _, lo, hi = bootstrap_ci(values, n_boot=3_000, seed=0)
    _, wlo, whi = normal_approx_ci(int(values.sum()), len(values))
    assert lo == pytest.approx(wlo, abs=0.005)
    assert hi == pytest.approx(whi, abs=0.005)


def test_ci_width_shrinks_like_one_over_sqrt_n():
    widths = [normal_approx_ci(int(0.2 * n), n)[2] - normal_approx_ci(int(0.2 * n), n)[1]
              for n in (100, 400)]
    assert widths[0] / widths[1] == pytest.approx(2.0)


def test_bootstrap_diff_ci_detects_a_real_gap():
    rng = np.random.default_rng(2)
    a = (rng.random(3_000) < 0.33).astype(int)
    b = (rng.random(3_000) < 0.20).astype(int)
    diff, lo, hi = bootstrap_diff_ci(a, b, seed=0)
    assert lo > 0 and lo < diff < hi


def test_bernoulli_log_likelihood_peaks_at_sample_proportion():
    ps = np.linspace(0.01, 0.99, 99)
    ll = bernoulli_log_likelihood(ps, successes=30, n=100)
    assert ps[ll.argmax()] == pytest.approx(0.30)
