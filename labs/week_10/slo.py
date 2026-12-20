"""Service-level objective (SLO) arithmetic: error budgets and burn-rate alert thresholds."""

from __future__ import annotations


def error_budget_fraction(slo: float) -> float:
    """Allowed fraction of bad events: a 99.9% SLO leaves 0.1% (about 0.001)."""
    if not 0 < slo < 1:
        raise ValueError("slo must be strictly between 0 and 1")
    return 1.0 - slo


def error_budget_minutes(slo: float, window_days: float = 30) -> float:
    """Minutes of full outage a time-based SLO tolerates over the window."""
    return error_budget_fraction(slo) * window_days * 24 * 60


def burn_rate(observed_error_ratio: float, slo: float) -> float:
    """How many times faster than 'exactly on budget' the budget is being spent.

    1.0 spends the whole budget exactly at the end of the window.
    """
    return observed_error_ratio / error_budget_fraction(slo)


def hours_to_exhaustion(rate: float, window_days: float = 30) -> float:
    """Hours until a full-window budget is gone if the burn rate stays constant."""
    return float("inf") if rate <= 0 else window_days * 24 / rate


def budget_consumed(rate: float, alert_window_hours: float, window_days: float = 30) -> float:
    """Fraction of the whole-window budget spent while burning at ``rate`` for the alert window."""
    return rate * alert_window_hours / (window_days * 24)


# Multi-window, multi-burn-rate alert policy from the Google SRE Workbook (chapter 5):
# (long window, short window, burn-rate threshold, severity). Both windows must exceed it.
SRE_WORKBOOK_POLICY = [
    ("1h", "5m", 14.4, "page"),
    ("6h", "30m", 6.0, "page"),
    ("1d", "2h", 3.0, "ticket"),
    ("3d", "6h", 1.0, "ticket"),
]
