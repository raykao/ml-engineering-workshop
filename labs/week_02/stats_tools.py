"""Day 9 helpers: bootstrap confidence intervals, a normal-approximation interval, Bayes' rule."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap: (point estimate, lower, upper).

    Resample ``values`` with replacement ``n_boot`` times, recompute the statistic each time,
    and take the middle ``confidence`` share of those recomputed values.
    """
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    n = len(values)
    boot = np.array([statistic(values[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(boot, [alpha, 1 - alpha])
    return float(statistic(values)), float(lower), float(upper)


def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for mean(a) - mean(b), resampling each group independently."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        resampled_a = a[rng.integers(0, len(a), size=len(a))]
        resampled_b = b[rng.integers(0, len(b), size=len(b))]
        diffs[i] = resampled_a.mean() - resampled_b.mean()
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(diffs, [alpha, 1 - alpha])
    return float(a.mean() - b.mean()), float(lower), float(upper)


def normal_approx_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Textbook (Wald) interval for a proportion: p ± z * sqrt(p(1-p)/n)."""
    p = successes / n
    half = z * np.sqrt(p * (1 - p) / n)
    return p, p - half, p + half


def bayes_posterior(prior: float, sensitivity: float, false_positive_rate: float) -> float:
    """P(condition | positive test) from Bayes' rule.

    prior               = P(condition)
    sensitivity         = P(positive | condition)
    false_positive_rate = P(positive | no condition)
    """
    evidence = sensitivity * prior + false_positive_rate * (1 - prior)
    return sensitivity * prior / evidence


def bernoulli_log_likelihood(p: np.ndarray, successes: int, n: int) -> np.ndarray:
    """log P(data | p) for ``successes`` ones in ``n`` independent Bernoulli(p) trials."""
    p = np.asarray(p, dtype=float)
    return successes * np.log(p) + (n - successes) * np.log1p(-p)
