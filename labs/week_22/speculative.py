"""Greedy speculative decoding from scratch (Day 108).

A small *draft* model proposes ``k`` tokens cheaply; the large *target* model checks all of
them in one forward pass. Accept the longest prefix where the draft agrees with what the target
would have picked, then take one token from the target (a correction or a bonus token). With
greedy decoding the output is *identical* to running the target alone: speculation changes
the cost, never the result. (Leviathan et al., 2023, https://arxiv.org/abs/2211.17192;
Chen et al., 2023, https://arxiv.org/abs/2302.01318 generalise this to sampling.)

Both models must share a tokenizer (here SmolLM2-135M drafts for SmolLM2-360M).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import DynamicCache


@dataclass
class SpecStats:
    new_tokens: int = 0
    target_calls: int = 0
    draft_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    seconds: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_target_call(self) -> float:
        return self.new_tokens / self.target_calls if self.target_calls else 0.0


def _feed(model, cache: DynamicCache, seq: list[int]) -> torch.Tensor:
    """Run ``model`` on the tokens of ``seq`` that ``cache`` hasn't seen; return their logits."""
    start = cache.get_seq_length()
    ids = torch.tensor([seq[start:]])
    return model(input_ids=ids, cache=cache, use_cache=True).logits[0]


def _rollback(cache: DynamicCache, keep: int) -> None:
    """Drop cached positions beyond the first ``keep`` (rejected draft tokens)."""
    extra = cache.get_seq_length() - keep
    if extra > 0:
        cache.crop(-extra)  # transformers 5.x: a negative value = number of tokens to remove


@torch.no_grad()
def greedy_generate(
    model, prompt_ids: list[int], max_new_tokens: int, eos_token_id: int | None = None
) -> tuple[list[int], SpecStats]:
    """Plain greedy decoding with a KV cache: one forward pass per new token."""
    t0 = time.perf_counter()
    seq, cache, stats = list(prompt_ids), DynamicCache(), SpecStats()
    while stats.new_tokens < max_new_tokens:
        tok = int(_feed(model, cache, seq)[-1].argmax())
        stats.target_calls += 1
        seq.append(tok)
        stats.new_tokens += 1
        if tok == eos_token_id:
            break
    stats.seconds = time.perf_counter() - t0
    return seq[len(prompt_ids) :], stats


@torch.no_grad()
def speculative_generate(
    target,
    draft,
    prompt_ids: list[int],
    max_new_tokens: int,
    k: int = 4,
    eos_token_id: int | None = None,
) -> tuple[list[int], SpecStats]:
    t0 = time.perf_counter()
    seq = list(prompt_ids)
    t_cache, d_cache, stats = DynamicCache(), DynamicCache(), SpecStats()
    n_prompt = len(prompt_ids)
    while len(seq) - n_prompt < max_new_tokens:
        # 1. draft k tokens autoregressively (cheap model, k small forward passes)
        drafted: list[int] = []
        for _ in range(k):
            tok = int(_feed(draft, d_cache, seq + drafted)[-1].argmax())
            stats.draft_calls += 1
            drafted.append(tok)
            if tok == eos_token_id:
                break

        # 2. verify all of them with ONE target pass over [unseen context..., d1..dk]
        logits = _feed(target, t_cache, seq + drafted)
        stats.target_calls += 1
        preds = logits[-(len(drafted) + 1) :].argmax(dim=-1).tolist()  # target's choice at each

        # 3. accept the agreeing prefix, then add the target's own next token
        n_acc = 0
        while n_acc < len(drafted) and drafted[n_acc] == preds[n_acc]:
            n_acc += 1
        stats.proposed += len(drafted)
        stats.accepted += n_acc
        new = drafted[:n_acc] + [preds[n_acc]]
        seq += new

        # 4. roll both KV caches back to the tokens that are now part of the output
        _rollback(t_cache, len(seq) - 1)
        _rollback(d_cache, len(seq) - 1)

        if eos_token_id is not None and eos_token_id in new:
            seq = seq[: len(seq) - len(new) + new.index(eos_token_id) + 1]
            break
    out = seq[n_prompt : n_prompt + max_new_tokens]
    stats.new_tokens = len(out)
    stats.seconds = time.perf_counter() - t0
    return out, stats
