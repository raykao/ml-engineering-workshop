"""Evaluation toolkit for Day 51: confidence intervals, paired tests, slices, sample sizes.

Everything works on plain arrays (``y_true``, scores or hard predictions) so it applies to any model
that produces them: the scikit-learn pipelines, the PyTorch MLP, or a served endpoint's logged
predictions.

* ``bootstrap_ci`` / ``paired_bootstrap``: percentile bootstrap for one model and for the *difference*
  between two models scored on the same rows.
* ``mcnemar_exact``: do two classifiers at a fixed threshold make errors in a different pattern?
* ``delong_test``: are two models' ROC AUCs different? (Sun & Xu 2014 fast DeLong algorithm.)
* ``slice_report``: a metric, with an interval, for each value of a column.
* ``required_n_two_proportions``: how many examples do you need to see a given lift?
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def accuracy_at(threshold: float) -> Metric:
    def metric(y: np.ndarray, p: np.ndarray) -> float:
        return float(np.mean((p >= threshold) == (y == 1)))

    return metric


def recall_at(threshold: float) -> Metric:
    def metric(y: np.ndarray, p: np.ndarray) -> float:
        positives = y == 1
        return float(np.mean(p[positives] >= threshold)) if positives.any() else float("nan")

    return metric


def _resample_indices(rng: np.random.Generator, n: int, n_boot: int) -> np.ndarray:
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(
    y: np.ndarray, p: np.ndarray, metric: Metric, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """(point estimate, 2.5th, 97.5th percentile) by resampling rows with replacement."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    values = []
    for idx in _resample_indices(rng, len(y), n_boot):
        if len(np.unique(y[idx])) < 2:  # an AUC needs both classes
            continue
        values.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(metric(y, p)), float(lo), float(hi)


@dataclass(frozen=True)
class PairedResult:
    delta: float
    ci_low: float
    ci_high: float
    p_value: float  # two-sided, from the bootstrap distribution of the difference

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def paired_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    metric: Metric,
    n_boot: int = 1000,
    seed: int = 0,
) -> PairedResult:
    """Distribution of ``metric(b) - metric(a)`` over row resamples shared by both models.

    Resampling the *same* rows for both models keeps the correlation between them, which is why
    this is tighter than comparing two independent intervals.
    """
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    deltas = []
    for idx in _resample_indices(rng, len(y), n_boot):
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(metric(y[idx], p_b[idx]) - metric(y[idx], p_a[idx]))
    d = np.asarray(deltas)
    lo, hi = np.percentile(d, [2.5, 97.5])
    # Share of the bootstrap distribution on the other side of zero, doubled for two sides.
    tail = min(np.mean(d <= 0), np.mean(d >= 0))
    return PairedResult(
        float(metric(y, p_b) - metric(y, p_a)), float(lo), float(hi), float(min(1.0, 2 * tail))
    )


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on the discordant pairs of two classifiers' hard predictions.

    ``b`` = rows A got right and B got wrong; ``c`` = rows B got right and A got wrong. Under the
    null (same error rate) each discordant row is a fair coin flip, so the test is a binomial.
    """
    y, pred_a, pred_b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    a_right, b_right = pred_a == y, pred_b == y
    b = int(np.sum(a_right & ~b_right))
    c = int(np.sum(~a_right & b_right))
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(min(b, c), n, 0.5).pvalue)
    return {"a_only_right": b, "b_only_right": c, "discordant": n, "p_value": p}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    out = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        out[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    result = np.empty(n)
    result[order] = out
    return result


def _fast_delong(preds_sorted: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """AUCs and their covariance for k score vectors; positives come first (the first m columns)."""
    n = preds_sorted.shape[1]
    neg = n - m
    pos_scores, neg_scores = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.array([_midrank(r) for r in pos_scores])
    ty = np.array([_midrank(r) for r in neg_scores])
    tz = np.array([_midrank(r) for r in preds_sorted])
    aucs = tz[:, :m].sum(axis=1) / m / neg - (m + 1.0) / 2.0 / neg
    v01 = (tz[:, :m] - tx) / neg
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / neg
    return aucs, cov


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    """Two-sided test of AUC(b) - AUC(a) = 0 for scores on the same rows (DeLong et al., 1988)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")  # positives first
    m = int(y.sum())
    preds = np.vstack([np.asarray(p_a), np.asarray(p_b)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    delta = float(aucs[1] - aucs[0])
    z = delta / np.sqrt(var) if var > 0 else 0.0
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta": delta,
        "se": float(np.sqrt(max(var, 0.0))),
        "p_value": float(2 * stats.norm.sf(abs(z))),
    }


def slice_report(
    df: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    by: str,
    metric: Metric = auc,
    min_n: int = 100,
    n_boot: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per value of ``df[by]``: size, positive rate, metric and a bootstrap interval.

    Slices with fewer than ``min_n`` rows (or a single class) are reported with NaN metrics: a
    number from 30 rows is noise, and showing it invites over-reading.
    """
    y, p = np.asarray(y), np.asarray(p)
    overall = metric(y, p)
    rows = []
    for value, idx in df.groupby(by, observed=True).indices.items():
        ys, ps = y[idx], p[idx]
        row = {by: value, "n": len(idx), "positive_rate": float(ys.mean())}
        if len(idx) >= min_n and 0 < ys.sum() < len(ys):
            point, lo, hi = bootstrap_ci(ys, ps, metric, n_boot=n_boot, seed=seed)
            row.update(metric=point, ci_low=lo, ci_high=hi, vs_overall=point - overall)
        else:
            row.update(metric=np.nan, ci_low=np.nan, ci_high=np.nan, vs_overall=np.nan)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("metric", na_position="last").reset_index(drop=True)


def required_n_two_proportions(
    p1: float, p2: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Examples *per arm* to detect p1 vs p2 with a two-sided z-test of independent proportions."""
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p1 - p2) ** 2))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean |observed rate - mean predicted probability| over equal-width bins, weighted by size."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)
