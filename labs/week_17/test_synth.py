"""Tests for the Day 82 synthetic-data filters."""

import pandas as pd

from labs.week_17.issues import generate
from labs.week_17.synth import LabelJudge, filter_candidates, parse_issue, templated_variants


def _reference() -> pd.DataFrame:
    return generate(seed=1)["train"]


def test_parse_issue_requires_title_and_body():
    assert parse_issue("Title: Crash on save\nBody: It crashes.") == ("Crash on save", "It crashes.")
    assert parse_issue("Crash on save. It crashes.") is None


def test_filter_records_each_reject_reason():
    ref = _reference()
    judge = LabelJudge.fit(ref)
    copy = ref.iloc[0]
    raw = [
        "no title or body here",
        "Title: Hi\nBody: broken.",
        "Title: Token leaked in logs\nBody: The runner printed ghp_" + "a" * 36
        + " in the build output when the job failed today.",
        f"Title: {copy['title']}\nBody: {copy['body']}",
    ]
    labels = ["bug", "bug", "bug", copy["label"]]
    out = filter_candidates(pd.DataFrame({"raw": raw, "label": labels}), ref, judge)
    assert list(out["reject_reason"]) == ["format", "length", "pii_or_secret", "near_duplicate"]


def test_templated_variants_keep_labels_and_are_seeded():
    ref = _reference()
    a, b = templated_variants(ref, n=20, seed=3), templated_variants(ref, n=20, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["label"]) <= set(ref["label"])
