import numpy as np
import pytest

from labs.common.data import load_ci_runs
from labs.week_09.features import featurize_frame
from labs.week_09.servable import get_splits, train_sklearn
from labs.week_11.behavioral import default_suite
from labs.week_11.ml_test_score import (
    CHECKS,
    NONE,
    final_score,
    interpret,
    missing_evidence,
    section_scores,
)
from labs.week_11.validation import validate


@pytest.fixture(scope="module")
def runs():
    return load_ci_runs()


@pytest.mark.parametrize(
    ("corrupt", "expected"),
    [
        (lambda d: d.drop(columns=["tests_changed"]), "missing column: tests_changed"),
        (lambda d: d.assign(hour_of_day=d.hour_of_day + 1), "hour_of_day: in_range"),
        (lambda d: d.assign(runner_os="freebsd"), "runner_os: isin"),
        (lambda d: d.assign(lines_added=d.lines_added.astype(float)), "lines_added: dtype"),
        (lambda d: d.assign(failed=1), "failure rate outside"),
        (lambda d: d.assign(run_id=1), "run_id: field_uniqueness"),
        (lambda d: d.head(100), "fewer than 1000 rows"),
    ],
)
def test_pandera_schema_catches_each_corruption(runs, corrupt, expected):
    problems = validate(corrupt(runs.copy()))
    assert any(expected in p for p in problems), problems


def test_clean_data_passes_and_all_problems_are_reported_at_once(runs):
    assert validate(runs) == []
    broken = runs.drop(columns=["tests_changed"]).assign(runner_os="freebsd")
    assert len(validate(broken)) >= 2


def test_small_cache_hit_gaps_are_tolerated_by_design(runs):
    patchy = runs.assign(cache_hit=runs.cache_hit.mask(np.arange(len(runs)) % 50 == 0))
    assert validate(patchy) == []


@pytest.fixture(scope="module")
def logreg_and_rows():
    splits = get_splits()
    model = train_sklearn(splits, "logreg")
    rows = splits.test_raw.head(300).reset_index(drop=True)
    return model, rows, float(splits.y_train.mean())


def _failures(results):
    return {r.name for r in results if not r.passed}


def test_behavioural_suite_passes_on_the_real_model(logreg_and_rows):
    model, rows, base = logreg_and_rows
    predict = lambda d: model.predict_proba(featurize_frame(d))[:, 1]
    assert _failures(default_suite(predict, rows, base)) == set()


def test_behavioural_suite_catches_an_inverted_feature(logreg_and_rows):
    model, rows, base = logreg_and_rows

    def buggy(d):
        return model.predict_proba(featurize_frame(d.assign(cache_hit=1.0 - d["cache_hit"])))[:, 1]

    assert any("cache hit" in name for name in _failures(default_suite(buggy, rows, base)))


def test_behavioural_suite_catches_a_constant_model(logreg_and_rows):
    _, rows, base = logreg_and_rows
    failed = _failures(default_suite(lambda d: np.full(len(d), base), rows, base))
    assert any("scores below the base rate" in n or "twice" in n for n in failed)


def test_score_is_the_minimum_section_not_the_sum():
    scores = section_scores()
    assert final_score() == min(scores.values())
    assert final_score() < sum(scores.values()) / 4


def test_score_arithmetic_and_interpretation_bands():
    assert len(CHECKS) == 28
    assert {len([c for c in CHECKS if c.section == s]) for s in section_scores()} == {7}
    only_data = tuple(c for c in CHECKS if c.section != "Data")
    assert section_scores(only_data)["Data"] == 0 and final_score(only_data) == 0
    assert interpret(0) != interpret(0.5) != interpret(2) != interpret(2.5)
    assert interpret(6).startswith("exceptional")


def test_every_claimed_piece_of_evidence_exists_and_gaps_have_no_evidence():
    assert missing_evidence() == []
    assert all(not c.evidence for c in CHECKS if c.points == NONE)
