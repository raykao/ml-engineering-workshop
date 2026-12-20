"""Tests for Week 19's statistics helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from labs.week_19 import evalstats as es


def test_wilson_interval_matches_known_values_and_stays_in_bounds():
    lo, hi = es.wilson_ci(81, 263)   # worked by hand from the Wilson formula
    assert lo == pytest.approx(0.2553, abs=1e-3) and hi == pytest.approx(0.3662, abs=1e-3)
    lo, hi = es.wilson_ci(0, 20)     # the naive p ± 1.96·se interval would be [0, 0]
    assert lo == 0.0 and 0.15 < hi < 0.18


def test_binomial_se_and_items_needed():
    assert es.binomial_se(0.5, 100) == pytest.approx(0.05)
    # 2 · 0.24 · (1.96 + 0.84)^2 / 0.03^2 ≈ 4,186
    assert 4100 < es.items_needed(0.6, 0.03) < 4250
    assert es.items_needed(0.6, 0.01) > 8 * es.items_needed(0.6, 0.03)


def test_paired_bootstrap_detects_consistent_gap_and_not_noise():
    rng = np.random.default_rng(0)
    b = rng.random(400) < 0.6
    a = b | (rng.random(400) < 0.25)           # a = b plus extra wins
    res = es.paired_bootstrap_diff(a, b)
    assert res["diff"] > 0 and res["ci95"][0] > 0 and res["p_a_better"] > 0.99
    same = es.paired_bootstrap_diff(b, b)
    assert same["diff"] == 0 and same["ci95"] == (0.0, 0.0)


def test_rank_flip_rate_shrinks_with_benchmark_size():
    rng = np.random.default_rng(1)
    a, b = rng.random(300) < 0.62, rng.random(300) < 0.58
    small, large = es.rank_flip_rate(a, b, 20), es.rank_flip_rate(a, b, 250)
    assert small > large


def test_mc_predictions_length_normalisation_changes_the_winner():
    logliks = np.array([-6.0, -9.0])          # short choice wins on raw log-likelihood ...
    choices = [" cat", " a domesticated feline"]
    assert es.mc_predictions(logliks, choices) == (0, 1)   # ... long choice wins per character


def test_min_k_prob_averages_the_least_likely_tokens():
    lp = np.log([0.9, 0.8, 0.01, 0.7, 0.02, 0.9, 0.9, 0.9, 0.9, 0.9])
    assert es.min_k_prob(lp, k=0.2) == pytest.approx((math.log(0.01) + math.log(0.02)) / 2)


class _UniformLM:
    """A fake causal LM that gives every token probability 1/vocab."""

    def __init__(self, vocab=10):
        self.vocab = vocab

    def __call__(self, input_ids, attention_mask=None):
        import torch

        class Out:
            logits = torch.zeros(*input_ids.shape, self.vocab)
        return Out()


class _CharTok:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [1 + (ord(c) % 9) for c in text]
        if return_tensors == "pt":
            import torch
            return {"input_ids": torch.tensor([ids])}
        return {"input_ids": ids}


def test_continuation_logprobs_sums_only_the_continuation_tokens():
    out = es.continuation_logprobs(_CharTok(), _UniformLM(), "Q:", [" ab", " abcd"])
    assert out == pytest.approx([3 * math.log(0.1), 5 * math.log(0.1)])
