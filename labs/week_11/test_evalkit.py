import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from labs.week_11.evalkit import (
    accuracy_at,
    auc,
    bootstrap_ci,
    delong_test,
    expected_calibration_error,
    mcnemar_exact,
    paired_bootstrap,
    required_n_two_proportions,
    slice_report,
)


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(0)
    n = 3000
    y = (rng.random(n) < 0.25).astype(int)
    strong = y * 1.2 + rng.normal(size=n)  # AUC around 0.80
    weak = y * 0.6 + rng.normal(size=n)  # AUC around 0.67
    return y, strong, weak


def test_delong_matches_sklearn_auc_and_the_bootstrap_standard_error(scores):
    y, strong, weak = scores
    out = delong_test(y, weak, strong)
    assert out["auc_a"] == pytest.approx(roc_auc_score(y, weak))
    assert out["auc_b"] == pytest.approx(roc_auc_score(y, strong))
    rng = np.random.default_rng(1)
    deltas = []
    for _ in range(400):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(roc_auc_score(y[idx], strong[idx]) - roc_auc_score(y[idx], weak[idx]))
    assert out["se"] == pytest.approx(np.std(deltas), rel=0.2)
    assert out["p_value"] < 1e-6


def test_delong_of_a_model_against_itself_is_not_significant(scores):
    y, strong, _ = scores
    assert delong_test(y, strong, strong)["p_value"] == 1.0


def test_mcnemar_exact_known_counts():
    # 10 rows only A gets right, 2 only B gets right: p = 2 * P(X <= 2 | n=12, 0.5) = 0.0386
    y = np.zeros(12 + 5, dtype=int)
    pred_a = np.concatenate([np.zeros(10), np.ones(2), np.zeros(5)]).astype(int)
    pred_b = np.concatenate([np.ones(10), np.zeros(2), np.zeros(5)]).astype(int)
    out = mcnemar_exact(y, pred_a, pred_b)
    assert (out["a_only_right"], out["b_only_right"]) == (10, 2)
    assert out["p_value"] == pytest.approx(0.03857, abs=1e-4)


def test_paired_bootstrap_detects_a_real_gap_and_not_a_null_one(scores):
    y, strong, weak = scores
    real = paired_bootstrap(y, weak, strong, auc, n_boot=300)
    assert real.significant and real.ci_low > 0
    same = paired_bootstrap(y, strong, strong, auc, n_boot=100)
    assert same.delta == 0 and same.ci_low == 0 and same.ci_high == 0


def test_bootstrap_interval_brackets_the_estimate_and_shrinks_with_n(scores):
    y, strong, _ = scores
    point, lo, hi = bootstrap_ci(y, strong, auc, n_boot=300)
    assert lo < point < hi
    _, lo_s, hi_s = bootstrap_ci(y[:300], strong[:300], auc, n_boot=300)
    assert (hi_s - lo_s) > 2 * (hi - lo)


def test_slice_report_masks_tiny_slices_and_flags_the_degraded_one():
    rng = np.random.default_rng(3)
    n = 4000
    group = rng.choice(["a", "b", "tiny"], size=n, p=[0.5, 0.49, 0.01])
    y = (rng.random(n) < 0.3).astype(int)
    signal = np.where(group == "b", 0.0, 1.5)  # model is blind on group b
    p = y * signal + rng.normal(size=n)
    rep = slice_report(pd.DataFrame({"g": group}), y, p, by="g", n_boot=100)
    by_group = rep.set_index("g")
    assert np.isnan(by_group.loc["tiny", "metric"])
    assert by_group.loc["b", "metric"] < 0.6 < by_group.loc["a", "metric"]
    assert by_group.loc["b", "ci_high"] < by_group.loc["a", "ci_low"]


def test_required_n_matches_the_textbook_value():
    assert required_n_two_proportions(0.50, 0.55) == pytest.approx(1565, abs=2)
    assert required_n_two_proportions(0.50, 0.60) < required_n_two_proportions(0.50, 0.55)


def test_calibration_error_is_zero_for_a_perfectly_calibrated_toy():
    p = np.repeat([0.1, 0.9], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(900), np.zeros(100)]])
    assert expected_calibration_error(y, p) == pytest.approx(0.0, abs=1e-9)
    assert accuracy_at(0.5)(y, p) == pytest.approx(0.9)
