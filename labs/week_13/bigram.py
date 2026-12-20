"""Bigram language models, by counting and as a PyTorch module (Day 62).

A bigram model predicts the next token from the current token only:
P(x_t | x_<t) ~= P(x_t | x_{t-1}). It is the simplest possible language model and the baseline every
later model in Month 4 has to beat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class CharVocab:
    """Character-level tokenizer: one token per distinct character in the training text."""

    chars: str

    @classmethod
    def from_text(cls, text: str) -> CharVocab:
        return cls("".join(sorted(set(text))))

    @property
    def size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        index = {c: i for i, c in enumerate(self.chars)}
        return [index[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def bigram_counts(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """counts[a, b] = how often token b follows token a."""
    pairs = ids[:-1] * vocab_size + ids[1:]
    return torch.bincount(pairs, minlength=vocab_size * vocab_size).reshape(vocab_size, vocab_size)


def counts_to_probs(counts: torch.Tensor, smoothing: float = 1.0) -> torch.Tensor:
    """Row-normalise counts into P(next | current), with add-``smoothing`` (Laplace) smoothing.

    Without smoothing, any pair never seen in training gets probability 0 and an infinite loss.
    """
    c = counts.double() + smoothing
    return c / c.sum(dim=1, keepdim=True)


def mean_nll(probs: torch.Tensor, ids: torch.Tensor) -> float:
    """Average negative log-likelihood (nats per token) of a sequence under a bigram table."""
    return float(-torch.log(probs[ids[:-1], ids[1:]]).mean())


def perplexity(mean_nll_nats: float) -> float:
    """Perplexity = exp(mean NLL): the effective number of equally likely choices per token."""
    return math.exp(mean_nll_nats)


def bits_per_byte(mean_nll_nats: float, n_tokens: int, n_bytes: int) -> float:
    """Convert per-token NLL to bits per byte, which is comparable across tokenizers."""
    return mean_nll_nats * n_tokens / n_bytes / math.log(2)


class BigramLM(nn.Module):
    """A bigram model as a neural network: a single (vocab x vocab) table of logits.

    Row ``a`` of the embedding table holds the logits of the next-token distribution after ``a``.
    Trained with cross-entropy, it converges to the same probabilities as counting.
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.logits_table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.logits_table.weight)  # start from the uniform distribution

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.logits_table(idx)  # (batch, time, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random contiguous windows: inputs x and the same windows shifted by one as targets y."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


@torch.no_grad()
def sample_bigram(
    probs: torch.Tensor, start: int, length: int, generator: torch.Generator
) -> list[int]:
    out = [start]
    for _ in range(length):
        out.append(int(torch.multinomial(probs[out[-1]].float(), 1, generator=generator)))
    return out
