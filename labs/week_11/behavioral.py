"""Behavioural tests for a tabular classifier (Day 52), in the style of CheckList.

Ribeiro et al., "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList" (ACL 2020)
proposed three kinds of test that do not need labels:

* **Minimum functionality tests (MFT)**: simple, obvious cases the model must get right.
* **Invariance tests (INV)**: changes that should *not* change the output.
* **Directional expectation tests (DIR)**: changes that should move the output in a known direction.

CheckList was written for text. The ideas carry over directly to tabular models; only the
perturbations change. Every test takes ``predict(df) -> probabilities`` on *raw* CI-run rows, so
it exercises the whole pipeline (featurisation included), not just the estimator.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

Predict = Callable[[pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class BehaviourResult:
    name: str
    kind: str  # "MFT" | "INV" | "DIR"
    n: int
    violations: int
    allowed_violation_rate: float
    detail: str = ""

    @property
    def violation_rate(self) -> float:
        return self.violations / self.n if self.n else 0.0

    @property
    def passed(self) -> bool:
        return self.violation_rate <= self.allowed_violation_rate


def invariance(
    name: str,
    predict: Predict,
    rows: pd.DataFrame,
    perturb: Callable[[pd.DataFrame], pd.DataFrame],
    tolerance: float,
    allowed_violation_rate: float = 0.0,
) -> BehaviourResult:
    """Output may move by at most ``tolerance`` (absolute probability) under ``perturb``."""
    before, after = predict(rows), predict(perturb(rows.copy()))
    bad = int(np.sum(np.abs(after - before) > tolerance))
    worst = float(np.max(np.abs(after - before)))
    return BehaviourResult(
        name, "INV", len(rows), bad, allowed_violation_rate, f"largest change {worst:.4f}"
    )


def directional(
    name: str,
    predict: Predict,
    rows: pd.DataFrame,
    perturb: Callable[[pd.DataFrame], pd.DataFrame],
    direction: int,
    slack: float = 0.0,
    allowed_violation_rate: float = 0.05,
) -> BehaviourResult:
    """``direction=+1``: the probability should not fall by more than ``slack``; ``-1``: not rise."""
    before, after = predict(rows), predict(perturb(rows.copy()))
    moved = (after - before) * direction
    bad = int(np.sum(moved < -slack))
    return BehaviourResult(
        name,
        "DIR",
        len(rows),
        bad,
        allowed_violation_rate,
        f"mean change {float(np.mean(after - before)):+.4f}",
    )


def minimum_functionality(
    name: str,
    predict: Predict,
    cases: pd.DataFrame,
    low: float | None = None,
    high: float | None = None,
) -> BehaviourResult:
    """Each case must score <= ``low`` and/or >= ``high``. Every case must pass (no budget)."""
    p = predict(cases)
    bad = np.zeros(len(p), dtype=bool)
    if low is not None:
        bad |= p > low
    if high is not None:
        bad |= p < high
    return BehaviourResult(
        name, "MFT", len(p), int(bad.sum()), 0.0, "scores " + ", ".join(f"{v:.3f}" for v in p)
    )


def default_suite(predict: Predict, rows: pd.DataFrame, base_rate: float) -> list[BehaviourResult]:
    """The CI-failure model's behavioural suite. ``rows`` are raw CI runs to perturb."""
    safe_row = {
        "repo": "svc-web", "language": "python", "runner_os": "ubuntu", "branch_type": "main",
        "lines_added": 3, "lines_deleted": 1, "files_changed": 1, "tests_changed": 1,
        "dependency_update": 0, "author_tenure_days": 2000, "author_recent_failures": 0,
        "hour_of_day": 14, "day_of_week": 1, "repo_flaky_tests": 0, "cache_hit": 1.0,
    }  # fmt: skip
    risky_row = {
        **safe_row, "runner_os": "windows", "language": "rust", "branch_type": "feature",
        "lines_added": 3000, "lines_deleted": 800, "files_changed": 40, "tests_changed": 0,
        "author_tenure_days": 10, "author_recent_failures": 4, "hour_of_day": 23,
        "day_of_week": 4, "repo_flaky_tests": 6, "cache_hit": 0.0,
    }  # fmt: skip
    safe, risky = pd.DataFrame([safe_row]), pd.DataFrame([risky_row])

    def with_(**changes):
        def perturb(df: pd.DataFrame) -> pd.DataFrame:
            for col, value in changes.items():
                df[col] = value(df[col]) if callable(value) else value
            return df

        return perturb

    return [
        minimum_functionality(
            "tiny safe change scores below the base rate", predict, safe, low=base_rate
        ),
        minimum_functionality(
            "huge untested Windows/Rust change at 23:00 scores above twice the base rate",
            predict,
            risky,
            high=2 * base_rate,
        ),
        invariance(
            "column order does not matter",
            predict,
            rows,
            lambda d: d[list(d.columns[::-1])],
            tolerance=1e-9,
        ),
        invariance(
            "integer vs float encoding of the same count",
            predict,
            rows,
            with_(lines_added=lambda s: s.astype(float), files_changed=lambda s: s.astype(float)),
            tolerance=1e-9,
        ),
        invariance(
            "adding one line moves the score by under 0.01 (99% of rows)",
            predict,
            rows,
            with_(lines_added=lambda s: s + 1),
            tolerance=0.01,
            allowed_violation_rate=0.01,
        ),
        invariance(
            "the leaky post-hoc column is ignored",
            predict,
            rows,
            with_(build_duration_sec=lambda s: s * 0 + 1.0),
            tolerance=1e-9,
        ),
        directional(
            "10x more lines added does not lower risk",
            predict,
            rows,
            with_(lines_added=lambda s: s * 10 + 10),
            direction=+1,
            slack=0.005,
        ),
        directional(
            "touching tests does not raise risk",
            predict,
            rows,
            with_(tests_changed=lambda s: s + 3),
            direction=-1,
            slack=0.005,
        ),
        directional(
            "a cache hit does not raise risk vs a miss",
            predict,
            rows.assign(cache_hit=0.0),
            with_(cache_hit=1.0),
            direction=-1,
            slack=0.005,
        ),
        directional(
            "dependency updates do not lower risk",
            predict,
            rows.assign(dependency_update=0),
            with_(dependency_update=1),
            direction=+1,
            slack=0.005,
        ),
    ]
