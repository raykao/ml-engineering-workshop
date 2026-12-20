"""Tests for the Week 17 data tooling: generator, formatting, dedup, contamination."""

import pytest

from labs.week_17.dataprep import (
    IGNORE_INDEX,
    MinHasher,
    contamination_report,
    exact_dedup,
    issue_text,
    jaccard,
    near_duplicate_pairs,
    normalize,
    shingles,
    to_messages,
    to_prompt_completion,
)
from labs.week_17.issues import LABELS, generate, load_issues


def test_generator_is_deterministic_and_has_traps():
    a, b = generate(seed=3), generate(seed=3)
    assert a["train"][["title", "body", "label"]].equals(b["train"][["title", "body", "label"]])
    s = load_issues()
    train, test = s["train"], s["test"]
    assert set(train["label"]) == set(LABELS)
    noise = (train["label"] != train["_clean_label"]).mean()
    assert 0.03 < noise < 0.10                      # label noise is present but small
    assert train["dup_of"].notna().sum() > 50       # planted duplicates
    assert test["contaminated"].sum() == 16         # planted train->test leaks
    assert "_clean_label" not in test.columns       # the answer key only exists for train
    assert test["heldout_template"].any()


def test_normalize_and_exact_dedup():
    assert normalize("  Hello,   WORLD!! ") == "hello world"
    import pandas as pd

    df = pd.DataFrame({"text": ["Crash on start!", "crash on   start", "Docs typo"]})
    kept, dropped = exact_dedup(df)
    assert kept["text"].tolist() == ["Crash on start!", "Docs typo"]
    assert len(dropped) == 1


def test_minhash_estimates_jaccard():
    a = shingles("the quick brown fox jumps over the lazy dog near the river bank today", k=3)
    b = shingles("the quick brown fox jumps over the lazy cat near the river bank today", k=3)
    true = jaccard(a, b)
    h = MinHasher(num_perm=256, seed=1)
    est = h.estimate(h.signature(a), h.signature(b))
    assert abs(est - true) < 0.1


def test_near_duplicate_pairs_finds_planted_pair():
    texts = [
        "Title: CLI fails when running deploy\n\nSteps to reproduce: install v1.2.3 and run deploy, it hangs.",
        "Title: Typo in Getting started page\n\nIn the Getting started page, recieve should be receive.",
        "Title: CLI fails when running deploy\n\nSteps to reproduce: install v1.2.4 and run deploy, it hangs.",
    ]
    pairs = near_duplicate_pairs(texts, threshold=0.5, k=3)
    assert [(i, j) for i, j, _ in pairs] == [(0, 2)]


def test_contamination_report_flags_copied_item():
    train = ["the dashboard crashes when uploading a file larger than one hundred megabytes on windows"]
    evals = [train[0], "how do I rotate credentials without downtime in the helm chart please advise"]
    rep = contamination_report(train, evals, n=8, threshold=0.5)
    assert rep["flagged"].tolist() == [True, False]
    assert rep["overlap"].iloc[0] == 1.0


def test_message_formats():
    row = {"title": "T", "body": "B", "label": "bug", "priority": "p1"}
    msgs = to_messages(row)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[-1]["content"] == "bug" and issue_text(row) == "Title: T\n\nB"
    pc = to_prompt_completion(row, fmt="json")
    assert pc["completion"][0]["content"] == '{"label": "bug", "priority": "p1"}'


def test_assistant_only_mask_with_real_chat_template():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    except OSError:
        pytest.skip("tokenizer not available offline")
    from labs.week_17.dataprep import tokenize_with_assistant_mask

    row = {"title": "App crashes", "body": "Stack trace attached.", "label": "bug", "priority": "p1"}
    out = tokenize_with_assistant_mask(tok, to_messages(row))
    trained = [t for t, lab in zip(out["input_ids"], out["labels"], strict=True) if lab != IGNORE_INDEX]
    # Only the answer and the end-of-turn marker (plus the newline after it) are trained on.
    assert tok.decode(trained).startswith("bug<|im_end|>")
    assert len(trained) <= 3
