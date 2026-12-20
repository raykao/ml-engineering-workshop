import numpy as np
import pytest
import shap

from labs.week_09.servable import build_sklearn, get_splits
from labs.week_11.fairness import (
    apply_thresholds,
    bootstrap_gaps,
    calibration_by_group,
    equal_opportunity_thresholds,
    gaps,
    group_rates,
    threshold_for_tpr,
)


@pytest.fixture
def toy():
    # group a: 6 rows, 3 positives; group b: 4 rows, 2 positives
    y = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1, 0.9, 0.4, 0.6, 0.1])
    g = np.array(["a"] * 6 + ["b"] * 4)
    return y, p, g


def test_group_rates_hand_computed(toy):
    rates = group_rates(*toy, threshold=0.5)
    a, b = rates.loc["a"], rates.loc["b"]
    assert (a["n"], a["selection_rate"], a["tpr"], a["fpr"]) == (
        6,
        0.5,
        pytest.approx(2 / 3),
        pytest.approx(1 / 3),
    )
    assert (b["selection_rate"], b["tpr"], b["fpr"]) == (0.5, 0.5, 0.5)
    assert b["precision"] == 0.5


def test_gaps_and_four_fifths_ratio(toy):
    g = gaps(group_rates(*toy, threshold=0.7), "a", "b")
    # at 0.7: a selects {0.9, 0.8, 0.7} of 6 = 0.5; b selects {0.9} of 4 = 0.25
    assert g["demographic_parity_diff"] == pytest.approx(-0.25)
    assert g["disparate_impact_ratio"] == pytest.approx(0.5)
    assert g["equalized_odds_diff"] == pytest.approx(max(abs(g["tpr_gap"]), abs(g["fpr_gap"])))


def test_bootstrap_interval_contains_point_and_widens_for_small_samples():
    rng = np.random.default_rng(0)

    def make(n):
        group = rng.choice(["a", "b"], n)
        p = rng.random(n)
        y = (rng.random(n) < p).astype(int)
        return y, p, group

    wide = bootstrap_gaps(*make(300), 0.5, "a", "b", n_boot=200)["demographic_parity_diff"]
    narrow = bootstrap_gaps(*make(6000), 0.5, "a", "b", n_boot=200)["demographic_parity_diff"]
    for point, lo, hi in (wide, narrow):
        assert lo <= point <= hi
    assert (wide[2] - wide[1]) > 2 * (narrow[2] - narrow[1])


def test_equal_opportunity_thresholds_equalise_tpr():
    rng = np.random.default_rng(1)
    n = 8000
    group = rng.choice(["a", "b"], n)
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(0.3 + 0.3 * (y - 0.3) + rng.normal(0, 0.1, n) + 0.1 * (group == "b"), 0, 1)
    single = group_rates(y, p, group, 0.45)
    assert abs(single.loc["a", "tpr"] - single.loc["b", "tpr"]) > 0.05
    thresholds = equal_opportunity_thresholds(y, p, group, target_tpr=0.8)
    d = apply_thresholds(p, group, thresholds)
    tprs = [d[(group == g) & (y == 1)].mean() for g in ("a", "b")]
    assert tprs == [pytest.approx(0.8, abs=0.01)] * 2


def test_threshold_for_tpr_keeps_the_target_fraction_of_positives():
    y = np.array([1] * 10 + [0] * 10)
    p = np.arange(20) / 20
    t = threshold_for_tpr(y, p[::-1], 0.8)
    assert (p[::-1][y == 1] >= t).mean() >= 0.8


def test_calibration_by_group_reports_a_miscalibrated_group():
    rng = np.random.default_rng(2)
    p = rng.random(4000)
    group = np.where(rng.random(4000) < 0.5, "a", "b")
    y = (rng.random(4000) < np.where(group == "a", p, p * 0.5)).astype(int)
    report = calibration_by_group(y, p, group)
    assert report.loc["a", "ece"] < 0.05 < report.loc["b", "ece"]


def test_shap_values_add_up_to_the_model_margin_for_both_model_families():
    splits = get_splits()
    X = splits.X_test.head(300)
    for family in ("logreg", "hgb"):
        pipe = build_sklearn(family).fit(splits.X_train, splits.y_train)
        pre, model = pipe[:-1], pipe[-1]
        background = pre.transform(splits.X_train.sample(100, random_state=0))
        explainer = (
            shap.LinearExplainer(model, background)
            if family == "logreg"
            else shap.TreeExplainer(model)
        )
        Xt = pre.transform(X)
        values = explainer.shap_values(Xt)
        base = float(np.ravel(explainer.expected_value)[0])
        np.testing.assert_allclose(values.sum(1) + base, model.decision_function(Xt), atol=1e-6)
