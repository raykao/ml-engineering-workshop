from collections import Counter

from labs.week_21.llm_evals import LABELS
from labs.week_24 import issues_data as d


def test_generation_is_deterministic_balanced_and_unique():
    a, b = d.generate_issues(30, seed=7), d.generate_issues(30, seed=7)
    assert a == b
    assert Counter(r["label"] for r in a) == {label: 30 for label in LABELS}
    assert len({(r["title"], r["body"]) for r in a}) == len(a)
    assert d.generate_issues(30, seed=8) != a


def test_no_unfilled_slots_or_contradictory_values():
    for r in d.generate_issues(100, seed=0):
        text = r["title"] + r["body"]
        assert "{" not in text and "}" not in text
        assert "Expected 100, got local time" not in text  # the bug found by reading rows


def test_test_sets_are_balanced_and_disjoint():
    sets = d.load_test_sets()
    for rows in sets.values():
        assert Counter(r["label"] for r in rows) == {label: 10 for label in LABELS}
    a = {r["title"] for r in sets["test_a"]}
    assert not a & {r["title"] for r in sets["test_b"]}


def test_overlap_and_decontamination():
    test = [{"title": "Crash on save", "body": "The app crashes when I save a large file today"}]
    near_copy = {"title": "Crash on save", "body": "The app crashes when I save a large file"}
    unrelated = {"title": "Add dark mode", "body": "Please add a dark theme to the settings page"}
    assert d.max_overlap(near_copy, test) > 0.5
    assert d.max_overlap(unrelated, test) == 0.0
    keep, dropped = d.decontaminate([near_copy, unrelated], test)
    assert keep == [unrelated] and dropped == [near_copy]
    assert d.max_overlap({"title": "a", "body": "b"}, test) == 0.0  # too short for 4-grams


def test_keyword_baseline_rules():
    assert d.keyword_baseline("App crashes on start", "") == "bug"
    assert d.keyword_baseline("Typo in the README", "") == "docs"
    assert d.keyword_baseline("How do I configure retries?", "") == "question"
    assert d.keyword_baseline("Support YAML config", "") == "feature"
    assert d.keyword_baseline("Strange", "nothing matches here") == "bug"  # no hits -> bug
