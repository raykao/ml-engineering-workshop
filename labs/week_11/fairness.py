"""Group fairness metrics with uncertainty (Day 55).

Everything takes ``y`` (0/1 outcomes), ``p`` (scores), a ``group`` array of labels and a decision
``threshold``. Definitions, for groups g and g' and a binary decision d = [p >= threshold]:

* **Demographic parity difference**: P(d=1 | g) - P(d=1 | g'). Equal selection rates.
* **Equalized odds difference**: the larger of the TPR gap and the FPR gap between groups, where
  TPR = P(d=1 | y=1, g) and FPR = P(d=1 | y=0, g).
* **Disparate impact ratio**: lowest selection rate / highest selection rate. The US "four-fifths
  rule" from employment law flags ratios below 0.8; it is a screening heuristic, not a definition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from labs.week_11.evalkit import expected_calibration_error


def group_rates(y: np.ndarray, p: np.ndarray, group: np.ndarray, threshold: float) -> pd.DataFrame:
    return rates_from_decisions(y, np.asarray(p) >= threshold, group)


def rates_from_decisions(y: np.ndarray, d: np.ndarray, group: np.ndarray) -> pd.DataFrame:
    """Per-group base rate, selection rate, TPR, FPR and precision for 0/1 decisions ``d``."""
    y, d, group = np.asarray(y), np.asarray(d, dtype=bool), np.asarray(group)
    rows = []
    for g in sorted(set(group)):
        m = group == g
        pos, neg = m & (y == 1), m & (y == 0)
        rows.append(
            {
                "group": g,
                "n": int(m.sum()),
                "base_rate": float(y[m].mean()),
                "selection_rate": float(d[m].mean()),
                "tpr": float(d[pos].mean()) if pos.any() else np.nan,
                "fpr": float(d[neg].mean()) if neg.any() else np.nan,
                "precision": float(y[m & d].mean()) if (m & d).any() else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("group")


def gaps(rates: pd.DataFrame, reference: str, other: str) -> dict[str, float]:
    """Gaps of ``other`` relative to ``reference`` (positive = ``other`` is selected/caught more)."""
    r, o = rates.loc[reference], rates.loc[other]
    sel = [r["selection_rate"], o["selection_rate"]]
    return {
        "demographic_parity_diff": float(o["selection_rate"] - r["selection_rate"]),
        "tpr_gap": float(o["tpr"] - r["tpr"]),
        "fpr_gap": float(o["fpr"] - r["fpr"]),
        "equalized_odds_diff": float(max(abs(o["tpr"] - r["tpr"]), abs(o["fpr"] - r["fpr"]))),
        "disparate_impact_ratio": float(min(sel) / max(sel)),
    }


def bootstrap_gaps(
    y: np.ndarray,
    p: np.ndarray,
    group: np.ndarray,
    threshold: float,
    reference: str,
    other: str,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """(point, low, high) 95% bootstrap interval for every gap; small groups give wide intervals."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    point = gaps(group_rates(y, p, group, threshold), reference, other)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        rates = group_rates(y[idx], p[idx], group[idx], threshold)
        if not {reference, other} <= set(rates.index):
            continue
        for k, v in gaps(rates, reference, other).items():
            draws[k].append(v)
    return {
        k: (point[k], *(float(x) for x in np.nanpercentile(draws[k], [2.5, 97.5]))) for k in point
    }


def calibration_by_group(y: np.ndarray, p: np.ndarray, group: np.ndarray) -> pd.DataFrame:
    """Mean score vs actual rate per group: a model can rank well and still be mis-calibrated for one."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    rows = []
    for g in sorted(set(group)):
        m = group == g
        rows.append(
            {
                "group": g,
                "mean_score": float(p[m].mean()),
                "actual_rate": float(y[m].mean()),
                "ece": expected_calibration_error(y[m], p[m]),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def threshold_for_tpr(y: np.ndarray, p: np.ndarray, target_tpr: float) -> float:
    """Largest threshold whose true-positive rate is at least ``target_tpr``."""
    scores = np.sort(np.asarray(p)[np.asarray(y) == 1])
    k = int(np.floor((1 - target_tpr) * len(scores)))
    return float(scores[min(k, len(scores) - 1)])


def equal_opportunity_thresholds(
    y: np.ndarray, p: np.ndarray, group: np.ndarray, target_tpr: float
) -> dict[str, float]:
    """Per-group thresholds that give every group the same TPR (the "equal opportunity" criterion)."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    return {
        g: threshold_for_tpr(y[group == g], p[group == g], target_tpr) for g in sorted(set(group))
    }


def apply_thresholds(p: np.ndarray, group: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    return np.asarray(p) >= np.array([thresholds[g] for g in group])
