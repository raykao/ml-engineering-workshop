"""Tests for the triage inference helpers (they load SmolLM2-135M-Instruct, ~10 s on CPU)."""

import numpy as np
import pytest

from labs.week_17.triage import LABELS, load_model, parse_label, predict_rank

ROWS = [
    {"title": "Crash when saving settings", "body": "The CLI exits with a traceback on save."},
    {"title": "Add dark mode", "body": "It would be great if the dashboard had a dark theme."},
    {"title": "How do I configure the cache?", "body": "Is there a recommended way?"},
]


@pytest.fixture(scope="module")
def base():
    try:
        return load_model()
    except OSError:
        pytest.skip("SmolLM2-135M-Instruct not available offline")


def test_parse_label_takes_first_valid_word():
    assert parse_label("Bug.") == "bug"
    assert parse_label("This is a feature, not a bug") == "feature"
    assert parse_label("unsure") == "invalid"


def test_predict_rank_ignores_tokenizer_padding_side(base):
    tok, model = base
    labels_left, p_left = predict_rank(tok, model, ROWS)
    tok.padding_side = "right"          # e.g. a tokenizer reloaded from MLflow
    try:
        labels_right, p_right = predict_rank(tok, model, ROWS)
    finally:
        tok.padding_side = "left"
    assert labels_left == labels_right
    np.testing.assert_allclose(p_left, p_right, atol=1e-4)
    assert p_left.shape == (len(ROWS), len(LABELS))
