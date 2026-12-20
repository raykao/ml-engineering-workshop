"""Tests for Day 93's agreement statistics and judge-bias metrics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from labs.week_19 import judging as j


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cohen_kappa_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    a = rng.choice(["bug", "feature", "docs", "question"], size=60)
    b = np.where(rng.random(60) < 0.7, a, rng.choice(["bug", "feature", "docs", "question"], size=60))
    assert j.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_kappa_is_low_when_agreement_comes_from_imbalance():
    # Both raters say "ok" almost always: 90% raw agreement, but no better than chance.
    a = ["ok"] * 18 + ["bad", "ok"]
    b = ["ok"] * 18 + ["ok", "bad"]
    assert j.percent_agreement(a, b) == 0.9
    assert j.cohen_kappa(a, b) < 0


def test_kappa_edge_cases_and_scale():
    assert j.cohen_kappa(["x"] * 5, ["x"] * 5) == 1.0
    assert j.kappa_label(-0.1) == "poor"
    assert j.kappa_label(0.5) == "moderate"
    assert j.kappa_label(0.9) == "almost perfect"


def test_position_consistency():
    # pair 1: X wins in both orders; pair 2: slot A wins both times (position bias)
    res = j.position_consistency([0.9, 0.8], [0.1, 0.7])
    assert res["consistent"] == 0.5
    assert res["picks_slot_a"] == 0.75


def test_judge_prompt_puts_both_responses_in_order():
    msgs = j.judge_prompt("Title: crash", "label: bug", "label: docs")
    user = msgs[1]["content"]
    assert user.index("[Response A]\nlabel: bug") < user.index("[Response B]\nlabel: docs")
