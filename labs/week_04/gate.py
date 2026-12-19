"""Metric comparison for promotion decisions and CI eval gates (Days 17 and 19).

A *rule* says which direction is better for a metric and how much worse the candidate may be
than the reference before we call it a regression (the tolerance). This is a non-inferiority
check: "not meaningfully worse", which is what you want for routine retrains.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_RULES: dict[str, dict] = {
    "roc_auc": {"direction": "higher", "tolerance": 0.005},
    "pr_auc": {"direction": "higher", "tolerance": 0.005},
    "brier": {"direction": "lower", "tolerance": 0.003},
    "cost_per_run": {"direction": "lower", "tolerance": 0.01},
}


@dataclass
class GateRow:
    metric: str
    reference: float
    candidate: float
    delta: float
    tolerance: float
    direction: str
    passed: bool


def compare(
    candidate: dict[str, float],
    reference: dict[str, float],
    rules: dict[str, dict] | None = None,
) -> list[GateRow]:
    """One row per rule. A metric missing from the candidate is a failure, not a pass."""
    rows = []
    for metric, rule in (rules or DEFAULT_RULES).items():
        direction, tol = rule["direction"], float(rule["tolerance"])
        if direction not in ("higher", "lower"):
            raise ValueError(f"direction for {metric} must be 'higher' or 'lower'")
        ref = float(reference[metric])
        cand = float(candidate.get(metric, float("nan")))
        delta = cand - ref
        # NaN compares False, so a missing/NaN candidate metric fails.
        passed = delta >= -tol if direction == "higher" else delta <= tol
        rows.append(GateRow(metric, ref, cand, delta, tol, direction, bool(passed)))
    return rows


def all_passed(rows: list[GateRow]) -> bool:
    return all(r.passed for r in rows)


def render_markdown(rows: list[GateRow], title: str = "Eval gate", reference_name: str = "baseline") -> str:
    verdict = "✅ PASS" if all_passed(rows) else "❌ FAIL"
    lines = [
        f"### {title}: {verdict}",
        "",
        f"| metric | {reference_name} | candidate | delta | allowed | result |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        allowed = f"≥ -{r.tolerance:g}" if r.direction == "higher" else f"≤ +{r.tolerance:g}"
        lines.append(
            f"| {r.metric} | {r.reference:.4f} | {r.candidate:.4f} | {r.delta:+.4f} | {allowed} "
            f"| {'✅' if r.passed else '❌'} |"
        )
    return "\n".join(lines) + "\n"


def bootstrap_delta(y_true, p_reference, p_candidate, metric_fn, n_boot: int = 300, seed: int = 0):
    """Paired bootstrap of metric(candidate) - metric(reference) on the same rows.

    Returns (observed_delta, ci_low, ci_high) for a 95% percentile interval. If the interval
    straddles 0, the difference is within resampling noise.
    """
    y = np.asarray(y_true)
    a, b = np.asarray(p_reference), np.asarray(p_candidate)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(metric_fn(y[idx], b[idx]) - metric_fn(y[idx], a[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(metric_fn(y, b) - metric_fn(y, a)), float(lo), float(hi)
