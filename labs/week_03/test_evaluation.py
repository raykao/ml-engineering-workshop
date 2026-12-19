from pathlib import Path

import numpy as np
import pytest

from labs.week_03.evaluation import (
    CostModel,
    bootstrap_ci,
    choose_threshold,
    compute_metrics,
    confusion_counts,
    cost_curve,
    evaluate,
    expected_cost,
    to_markdown,
)


@pytest.fixture(scope="module")
def calibrated():
    """Labels drawn from known probabilities, so the probabilities are calibrated by design."""
    rng = np.random.default_rng(0)
    p = rng.beta(2, 6, size=20_000)
    y = (rng.random(p.size) < p).astype(int)
    return y, p


def test_confusion_counts_and_metrics_on_a_hand_checked_example():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.6, 0.7, 0.4, 0.9, 0.2])
    assert confusion_counts(y, p, 0.5) == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    m = compute_metrics(y, p, 0.5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["flag_rate"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(8 / 9)


def test_expected_cost_by_hand():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.9, 0.1, 0.9, 0.1])  # one of each outcome at t=0.5
    costs = CostModel(fp=5, fn=40, tp=25, tn=0)
    assert expected_cost(y, p, 0.5, costs) == pytest.approx((5 + 0 + 25 + 40) / 4)


def test_bayes_threshold_formula():
    assert CostModel(fp=1, fn=1).bayes_threshold() == pytest.approx(0.5)
    assert CostModel(fp=5, fn=40, tp=25).bayes_threshold() == pytest.approx(0.25)


def test_choose_threshold_recovers_bayes_threshold_for_calibrated_scores(calibrated):
    y, p = calibrated
    costs = CostModel(fp=5, fn=40, tp=25)
    t, cost = choose_threshold(y, p, costs)
    assert t == pytest.approx(costs.bayes_threshold(), abs=0.04)
    assert cost <= expected_cost(y, p, 0.5, costs)


def test_cost_curve_columns_and_monotone_flag_rate(calibrated):
    y, p = calibrated
    curve = cost_curve(y, p, CostModel(fp=1, fn=4))
    assert {"threshold", "cost_per_run", "precision", "recall", "flag_rate"} <= set(curve.columns)
    assert curve["flag_rate"].is_monotonic_decreasing


def test_bootstrap_ci_brackets_point_estimate(calibrated):
    y, p = calibrated
    point, lo, hi = bootstrap_ci(y[:2000], p[:2000], lambda a, b: float(np.mean(a == (b > .5))),
                                 n_boot=200)
    assert lo <= point <= hi
    assert hi - lo < 0.1


def test_evaluate_and_markdown_report(calibrated):
    y, p = calibrated
    out = Path(__file__).resolve().parent / "output" / "pytest"
    costs = CostModel(fp=5, fn=40, tp=25)
    report = evaluate(y[:3000], p[:3000], threshold=0.25, costs=costs, name="toy",
                      out_dir=out, n_boot=100)
    assert report["metrics"]["threshold"] == 0.25
    assert set(report["ci"]) == {"roc_auc", "average_precision", "cost_per_run"}
    assert report["plots"] == [str(out / "toy_eval.png")]
    assert (out / "toy_eval.png").exists()
    md = to_markdown([report], title="Toy")
    assert md.startswith("## Toy")
    assert "| toy |" in md and "Cost model" in md
