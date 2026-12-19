"""Generate the course's running dataset: synthetic GitHub Actions CI runs.

Each row is one CI workflow run. The target column ``failed`` (0/1) says whether
the run failed. The data is synthetic but built to behave like real telemetry:

* class imbalance (roughly 1 in 5 runs fail)
* skewed numeric features (lines changed follow a log-normal distribution)
* categorical features (language, runner OS, branch type, repo)
* missing values (``cache_hit`` is sometimes unknown)
* a *leaky* feature (``build_duration_sec`` is only known after the run finishes)
* a time column so you can do time-based splits and simulate drift
* label noise, so no model can reach 100% accuracy

Usage (from the repository root)::

    uv run python -m labs.common.make_ci_dataset --rows 20000 --out labs/data/ci_runs.csv
    uv run python -m labs.common.make_ci_dataset --drift --out labs/data/ci_runs_drifted.csv

Or from Python::

    from labs.common.make_ci_dataset import generate
    df = generate(rows=5_000, seed=42)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPOS = [f"svc-{name}" for name in (
    "auth", "billing", "catalog", "checkout", "gateway", "inventory",
    "notifications", "search", "shipping", "users", "web", "infra",
)]
LANGUAGES = ["python", "go", "typescript", "java", "rust"]
RUNNER_OS = ["ubuntu", "windows", "macos"]
BRANCH_TYPES = ["main", "feature", "release", "dependabot"]

CATEGORICAL_FEATURES = ["repo", "language", "runner_os", "branch_type"]
NUMERIC_FEATURES = [
    "lines_added", "lines_deleted", "files_changed", "tests_changed", "dependency_update",
    "author_tenure_days", "author_recent_failures", "hour_of_day", "day_of_week",
    "repo_flaky_tests", "cache_hit",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
LEAKY_COLUMNS = ["build_duration_sec"]
ID_COLUMNS = ["run_id", "timestamp"]
TARGET = "failed"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(rows: int = 20_000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    """Return a DataFrame of synthetic CI runs. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2026-01-01") if not drift else pd.Timestamp("2027-01-01")
    seconds = np.sort(rng.integers(0, 365 * 24 * 3600, size=rows))
    timestamp = start + pd.to_timedelta(seconds, unit="s")

    repo_idx = rng.integers(0, len(REPOS), size=rows)
    repo = np.array(REPOS)[repo_idx]
    # Each repo has a fixed primary language and a fixed level of test flakiness.
    repo_rng = np.random.default_rng(7)
    repo_language = repo_rng.choice(LANGUAGES, size=len(REPOS))
    repo_flakiness = repo_rng.gamma(shape=1.5, scale=2.0, size=len(REPOS)).round().astype(int)
    language = repo_language[repo_idx]
    repo_flaky_tests = repo_flakiness[repo_idx]

    os_p = [0.75, 0.15, 0.10] if not drift else [0.55, 0.15, 0.30]
    runner_os = rng.choice(RUNNER_OS, size=rows, p=os_p)
    branch_p = [0.20, 0.60, 0.05, 0.15] if not drift else [0.15, 0.45, 0.05, 0.35]
    branch_type = rng.choice(BRANCH_TYPES, size=rows, p=branch_p)

    size_scale = 1.0 if not drift else 1.6
    lines_added = np.floor(rng.lognormal(mean=3.2, sigma=1.3, size=rows) * size_scale).astype(int)
    lines_deleted = np.floor(rng.lognormal(mean=2.5, sigma=1.4, size=rows) * size_scale).astype(int)
    files_changed = 1 + rng.poisson(lam=np.clip(np.log1p(lines_added + lines_deleted), 0.5, None))
    tests_changed = rng.binomial(n=files_changed, p=0.25)

    dependency_update = (branch_type == "dependabot") | (rng.random(rows) < 0.05)
    lines_added = np.where(branch_type == "dependabot", rng.integers(1, 40, rows), lines_added)

    author_tenure_days = np.clip(rng.exponential(scale=500, size=rows), 1, 4000).astype(int)
    author_recent_failures = rng.poisson(lam=np.where(author_tenure_days < 90, 2.0, 0.8))

    hour_of_day = timestamp.hour.to_numpy()
    day_of_week = timestamp.day_of_week.to_numpy()

    cache_hit = (rng.random(rows) < 0.8).astype(float)
    cache_hit[rng.random(rows) < 0.07] = np.nan

    # The "true" failure process. Models must discover this from the data.
    churn = np.log1p(lines_added + lines_deleted)
    logit = (
        -3.0
        + 0.38 * churn
        + 0.10 * np.minimum(files_changed, 30)
        - 0.30 * np.minimum(tests_changed, 5)
        + 0.85 * dependency_update
        - 0.45 * np.log1p(author_tenure_days) / np.log(4000) * 3
        + 0.25 * np.minimum(author_recent_failures, 6)
        + 0.12 * repo_flaky_tests
        + np.select([runner_os == "windows", runner_os == "macos"], [0.45, 0.30], 0.0)
        + np.select([branch_type == "main", branch_type == "release"], [-0.40, -0.20], 0.0)
        + 0.35 * ((hour_of_day >= 22) | (hour_of_day <= 5))
        + 0.25 * (day_of_week == 4)  # Friday deploys...
        - 0.30 * np.nan_to_num(cache_hit, nan=0.5)
        + np.select([language == "rust", language == "java"], [0.20, 0.15], 0.0)
        # Non-linear interaction: big changes that touch no tests are much riskier.
        + 1.1 * ((churn > 5.0) & (tests_changed == 0))
        # Interaction: Windows runners struggle with Rust/Java toolchains.
        + 0.6 * ((runner_os == "windows") & np.isin(language, ["rust", "java"]))
    )
    if drift:
        logit += 0.35  # a new, unexplained source of failures appears
    failed = (rng.random(rows) < _sigmoid(logit)).astype(int)
    # Label noise: some runs are mis-recorded (cancelled runs marked failed, etc.).
    flip = rng.random(rows) < 0.03
    failed = np.where(flip, 1 - failed, failed)

    # Leaky feature: failed runs stop early, so duration strongly reveals the label.
    base_duration = 120 + 8 * files_changed + rng.normal(0, 30, rows)
    build_duration_sec = np.where(
        failed == 1,
        base_duration * rng.uniform(0.2, 0.6, rows),
        base_duration * rng.uniform(0.9, 1.3, rows),
    ).clip(15).round(1)

    return pd.DataFrame({
        "run_id": np.arange(rows) + (10_000_000 if not drift else 20_000_000),
        "timestamp": timestamp,
        "repo": repo,
        "language": language,
        "runner_os": runner_os,
        "branch_type": branch_type,
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "files_changed": files_changed,
        "tests_changed": tests_changed,
        "dependency_update": dependency_update.astype(int),
        "author_tenure_days": author_tenure_days,
        "author_recent_failures": author_recent_failures,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "repo_flaky_tests": repo_flaky_tests,
        "cache_hit": cache_hit,
        "build_duration_sec": build_duration_sec,
        "failed": failed,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CI run data.")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", action="store_true", help="simulate next year's shifted data")
    parser.add_argument("--out", type=Path, default=Path("labs/data/ci_runs.csv"))
    args = parser.parse_args()

    df = generate(rows=args.rows, seed=args.seed, drift=args.drift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df):,} rows to {args.out} (failure rate {df[TARGET].mean():.1%})")


if __name__ == "__main__":
    main()
