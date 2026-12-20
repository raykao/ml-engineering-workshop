"""A/B-test arithmetic for online evaluation (Day 98): sample sizes, the test, and its traps."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2, norm


def sample_size_per_arm(p_control: float, p_treatment: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed in *each* arm to detect p_control -> p_treatment with a two-sided z-test."""
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    p_bar = (p_control + p_treatment) / 2
    num = za * math.sqrt(2 * p_bar * (1 - p_bar)) + zb * math.sqrt(
        p_control * (1 - p_control) + p_treatment * (1 - p_treatment))
    return math.ceil(num**2 / (p_control - p_treatment) ** 2)


def two_proportion_test(k_a: int, n_a: int, k_b: int, n_b: int) -> dict:
    """Pooled two-proportion z-test of B against A, with an unpooled 95% CI for the difference."""
    pa, pb = k_a / n_a, k_b / n_b
    pooled = (k_a + k_b) / (n_a + n_b)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se0 if se0 > 0 else 0.0
    se = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    return {"diff": pb - pa, "z": z, "p_value": 2 * norm.sf(abs(z)),
            "ci95": (pb - pa - 1.96 * se, pb - pa + 1.96 * se)}


def srm_p_value(n_a: int, n_b: int, share_a: float = 0.5) -> float:
    """Sample-ratio mismatch: chi-square p-value that the split matches the intended share.
    A tiny value (say below 0.001) means the assignment or logging is broken: don't read the result."""
    total = n_a + n_b
    exp_a, exp_b = total * share_a, total * (1 - share_a)
    stat = (n_a - exp_a) ** 2 / exp_a + (n_b - exp_b) ** 2 / exp_b
    return float(chi2.sf(stat, df=1))


def peeking_false_positive_rate(p: float, n_per_arm: int, looks: int, trials: int = 2000,
                                alpha: float = 0.05, seed: int = 0) -> float:
    """Both arms identical. Check the test `looks` times as data arrives and stop at the first
    p < alpha. Returns how often that declares a (false) winner."""
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(n_per_arm / looks, n_per_arm, looks).astype(int)
    hits = 0
    for _ in range(trials):
        a, b = rng.random(n_per_arm) < p, rng.random(n_per_arm) < p
        ca, cb = np.cumsum(a), np.cumsum(b)
        for m in checkpoints:
            if two_proportion_test(int(ca[m - 1]), m, int(cb[m - 1]), m)["p_value"] < alpha:
                hits += 1
                break
    return hits / trials
