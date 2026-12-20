"""Drift statistics for Day 53, implemented from scratch on numpy and scipy.

* ``psi``: Population Stability Index for a numeric feature (bins from the *reference* quantiles).
* ``psi_categorical``: the same formula over category frequencies.
* ``ks``: two-sample Kolmogorov-Smirnov statistic and p-value (scipy).
* ``chi2_categorical``: chi-square test of independence between "which dataset" and "category".
* ``drift_table``: one row per feature with every statistic and a verdict.

PSI has no p-value. It is a *size of shift* score, and the common thresholds (0.1 and 0.25) are
industry rules of thumb from credit scoring, not statistical facts. KS and chi-square return
p-values, which with a large sample flag even trivial shifts. You usually want both kinds of signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPSILON = 1e-4
PSI_WATCH, PSI_ALERT = 0.10, 0.25


def _psi_from_fractions(ref_frac: np.ndarray, cur_frac: np.ndarray) -> float:
    ref_frac = np.clip(ref_frac, EPSILON, None)
    cur_frac = np.clip(cur_frac, EPSILON, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def psi_bin_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Interior bin edges at reference quantiles; duplicates collapse for discrete features."""
    quantiles = np.linspace(0, 1, bins + 1)[1:-1]
    return np.unique(np.quantile(reference, quantiles))


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%); NaNs are dropped."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    edges = psi_bin_edges(reference, bins)
    ref_counts = np.bincount(
        np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1
    )
    cur_counts = np.bincount(
        np.searchsorted(edges, current, side="right"), minlength=len(edges) + 1
    )
    return _psi_from_fractions(ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum())


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference.dropna().unique()) | set(current.dropna().unique()))
    ref = reference.value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy()
    cur = current.value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy()
    return _psi_from_fractions(ref, cur)


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    # The asymptotic p-value avoids scipy's exact-method fallback warnings on tied, discrete columns
    # (counts, hours); with ties it is slightly conservative.
    result = stats.ks_2samp(
        reference[~np.isnan(reference)], current[~np.isnan(current)], method="asymp"
    )
    return float(result.statistic), float(result.pvalue)


def chi2_categorical(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference.dropna().unique()) | set(current.dropna().unique()))
    table = np.vstack(
        [
            reference.value_counts().reindex(cats, fill_value=0).to_numpy(),
            current.value_counts().reindex(cats, fill_value=0).to_numpy(),
        ]
    )
    return float(stats.chi2_contingency(table).pvalue)


def verdict(psi_value: float) -> str:
    if psi_value >= PSI_ALERT:
        return "ALERT"
    if psi_value >= PSI_WATCH:
        return "watch"
    return "ok"


def drift_table(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Per-feature PSI, test p-value, and missing-rate change. Sorted by PSI, descending."""
    rows = []
    for col in numeric:
        stat, p = ks(reference[col], current[col])
        rows.append(
            {
                "feature": col,
                "kind": "numeric",
                "psi": psi(reference[col], current[col]),
                "test": "KS",
                "statistic": stat,
                "p_value": p,
                "missing_ref": float(reference[col].isna().mean()),
                "missing_cur": float(current[col].isna().mean()),
            }
        )
    for col in categorical:
        rows.append(
            {
                "feature": col,
                "kind": "categorical",
                "psi": psi_categorical(reference[col], current[col]),
                "test": "chi2",
                "statistic": np.nan,
                "p_value": chi2_categorical(reference[col], current[col]),
                "missing_ref": float(reference[col].isna().mean()),
                "missing_cur": float(current[col].isna().mean()),
            }
        )
    out = pd.DataFrame(rows)
    out["verdict"] = out["psi"].map(verdict)
    out["significant"] = out["p_value"] < alpha
    return out.sort_values("psi", ascending=False).reset_index(drop=True)
