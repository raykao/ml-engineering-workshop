"""Statistics and scoring helpers for Week 19's evaluation sessions.

- How multiple-choice benchmarks score a model: per-choice log-likelihoods, ``acc`` and the
  length-normalised ``acc_norm`` (Day 91; lm-evaluation-harness does the same on Day 92).
- How sure a benchmark number is: binomial standard error, Wilson interval, paired bootstrap of a
  difference between two models, and the sample size needed to detect a gap.
- A contamination signal: Min-K% Prob (Shi et al., 2023).
"""

from __future__ import annotations

import math

import numpy as np
import torch

Z95 = 1.959963984540054


# --- Multiple-choice scoring --------------------------------------------------------------------

@torch.no_grad()
def continuation_logprobs(tok, model, context: str, continuations: list[str]) -> np.ndarray:
    """Sum of log-probabilities of each continuation's tokens, given the context.

    Tokenizes ``context + continuation`` as one string and treats the tokens after the context's
    tokens as the continuation, which is how lm-evaluation-harness avoids tokenization seams.
    """
    ctx_ids = tok(context, add_special_tokens=False)["input_ids"]
    seqs, spans = [], []
    for cont in continuations:
        whole = tok(context + cont, add_special_tokens=False)["input_ids"]
        seqs.append(whole)
        spans.append((len(ctx_ids), len(whole)))
    width = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
    out = np.zeros(len(seqs))
    for i, (start, end) in enumerate(spans):
        targets = ids[i, start:end]
        # the logits at position t predict token t + 1
        out[i] = logp[i, start - 1 : end - 1].gather(1, targets[:, None]).sum().item()
    return out


def mc_predictions(logliks: np.ndarray, choices: list[str]) -> tuple[int, int]:
    """(argmax of raw log-likelihood, argmax of log-likelihood per character): acc and acc_norm."""
    lengths = np.array([len(c) for c in choices], dtype=float)
    return int(np.argmax(logliks)), int(np.argmax(logliks / lengths))


# --- How sure is the number? ---------------------------------------------------------------------

def binomial_se(p: float, n: int) -> float:
    """Standard error of an accuracy p measured on n independent items."""
    return math.sqrt(p * (1 - p) / n)


def wilson_ci(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion: well behaved near 0 and 1, unlike p ± z·se."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap_diff(correct_a, correct_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the accuracy difference (a − b) by resampling the *same* items for both models."""
    a, b = np.asarray(correct_a, dtype=float), np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    return {"diff": float(a.mean() - b.mean()),
            "ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
            "p_a_better": float((diffs > 0).mean())}


def rank_flip_rate(correct_a, correct_b, subset: int, n_draws: int = 2000, seed: int = 0) -> float:
    """How often a random benchmark of `subset` items ranks the overall loser strictly first."""
    a, b = np.asarray(correct_a, dtype=float), np.asarray(correct_b, dtype=float)
    winner_is_a = a.mean() >= b.mean()
    rng = np.random.default_rng(seed)
    flips = 0
    for _ in range(n_draws):
        idx = rng.choice(len(a), size=subset, replace=False)
        da = a[idx].mean() - b[idx].mean()
        flips += (da < 0) if winner_is_a else (da > 0)
    return flips / n_draws


def items_needed(p: float, delta: float, z_alpha: float = Z95, z_power: float = 0.8416) -> int:
    """Rough items needed to detect an accuracy gap `delta` near accuracy `p` (two independent
    samples, 5% two-sided significance, 80% power). Paired designs need fewer."""
    return math.ceil(2 * p * (1 - p) * (z_alpha + z_power) ** 2 / delta**2)


# --- Contamination: Min-K% Prob ------------------------------------------------------------------

@torch.no_grad()
def token_logprobs(tok, model, text: str) -> np.ndarray:
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    logp = torch.log_softmax(model(input_ids=ids).logits.float(), dim=-1)
    return logp[0, :-1].gather(1, ids[0, 1:, None]).squeeze(1).numpy()


def min_k_prob(logprobs: np.ndarray, k: float = 0.2) -> float:
    """Mean log-probability of the k% least likely tokens. Text the model saw in training has few
    very surprising tokens, so its Min-K% score is higher (less negative)."""
    lp = np.sort(np.asarray(logprobs))
    n = max(1, int(len(lp) * k))
    return float(lp[:n].mean())
