import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from labs.common.data import load_ci_runs
from labs.week_04.ci import check_gate
from labs.week_04.ci.validate_data import validate
from labs.week_04.gate import all_passed, bootstrap_delta, compare, render_markdown

BASELINE = {"roc_auc": 0.71, "pr_auc": 0.45, "brier": 0.15, "cost_per_run": 0.63}


# --- data validation -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runs():
    return load_ci_runs()


def test_real_data_passes_validation(runs):
    assert validate(runs) == []


@pytest.mark.parametrize(
    ("corrupt", "expected"),
    [
        (lambda d: d.drop(columns="tests_changed"), "missing columns"),
        (lambda d: d.assign(hour_of_day=d["hour_of_day"].where(d.index > 0, 24)), "hour_of_day"),
        (lambda d: d.assign(runner_os=d["runner_os"].where(d.index > 0, "Ubuntu")), "runner_os"),
        (lambda d: d.assign(lines_added=d["lines_added"].where(d.index > 400)), "lines_added"),
        (lambda d: d.assign(failed=0), "failure rate"),
        (lambda d: d.head(10), "rows"),
    ],
    ids=["missing-column", "out-of-range", "new-category", "missingness", "label-rate", "too-few"],
)
def test_corrupted_data_fails_validation(runs, corrupt, expected):
    problems = validate(corrupt(runs.copy()))
    assert any(expected in p for p in problems), problems


# --- eval gate -------------------------------------------------------------------------------

def test_gate_passes_within_tolerance():
    candidate = {"roc_auc": 0.706, "pr_auc": 0.46, "brier": 0.152, "cost_per_run": 0.635}
    assert all_passed(compare(candidate, BASELINE))


def test_gate_fails_beyond_tolerance_in_the_right_direction():
    candidate = {**BASELINE, "roc_auc": 0.70, "brier": 0.16}
    failed = {r.metric for r in compare(candidate, BASELINE) if not r.passed}
    assert failed == {"roc_auc", "brier"}


@pytest.mark.parametrize("value", [None, float("nan")])
def test_gate_treats_missing_or_nan_metric_as_failure(value):
    candidate = {k: v for k, v in BASELINE.items() if k != "pr_auc"}
    if value is not None:
        candidate["pr_auc"] = value
    assert not all_passed(compare(candidate, BASELINE))


def test_render_markdown_shows_verdict_and_rows():
    md = render_markdown(compare({**BASELINE, "pr_auc": 0.40}, BASELINE))
    assert "FAIL" in md
    assert md.count("\n| ") == 2 + len(BASELINE)  # header, separator, one row per metric


def test_bootstrap_delta_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    assert bootstrap_delta(y, p, p, roc_auc_score, n_boot=50) == (0.0, 0.0, 0.0)


def test_bootstrap_interval_excludes_zero_for_a_clearly_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    noise = rng.random(1000)
    delta, lo, hi = bootstrap_delta(y, noise, 0.5 * y + noise, roc_auc_score, n_boot=100)
    assert 0 < lo <= delta <= hi


@pytest.mark.parametrize(("pr_auc", "exit_code"), [(0.449, 0), (0.43, 1)])
def test_check_gate_exit_code_and_step_summary(out_dir, monkeypatch, pr_auc, exit_code):
    (out_dir / "candidate.json").write_text(json.dumps({**BASELINE, "pr_auc": pr_auc}))
    (out_dir / "baseline.json").write_text(json.dumps(BASELINE))
    summary = out_dir / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = check_gate.main([
        "--candidate", str(out_dir / "candidate.json"),
        "--baseline", str(out_dir / "baseline.json"),
        "--report", str(out_dir / "gate.md"),
    ])
    assert code == exit_code
    assert (out_dir / "gate.md").read_text() in summary.read_text()
