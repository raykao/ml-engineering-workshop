"""Retrieval metrics and CPU-only groundedness checks for RAG (Day 79).

Retrieval: hit rate@k, recall@k, reciprocal rank and nDCG@k over ranked lists of chunk ids.
Generation: two automatic faithfulness checks that need no API and run in seconds,
  * lexical support -- what fraction of an answer sentence's content words appear in the context;
  * NLI support -- does a natural language inference (NLI) cross-encoder judge that some
    retrieved chunk *entails* the sentence?
Neither is a substitute for human review or a strong LLM judge (Month 5, Day 93); both are
cheap, deterministic regression signals.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

from labs.week_16.retrieval import STOPWORDS

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"

# ------------------------------------------------------------------------------ retrieval metrics


def hit_rate_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """1 if any relevant item is in the top k, else 0 ("success@k")."""
    return float(any(i in relevant for i in ranked[:k]))


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Fraction of all relevant items that appear in the top k."""
    if not relevant:
        raise ValueError("recall is undefined with no relevant items")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    return sum(i in relevant for i in ranked[:k]) / k


def reciprocal_rank(ranked: Sequence[int], relevant: set[int], k: int | None = None) -> float:
    """1 / rank of the first relevant item (0 if none in the top k). Averaged = MRR."""
    for rank, i in enumerate(ranked[:k] if k else ranked, start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    """Discounted cumulative gain with the exponential gain used by most IR libraries."""
    return sum((2**g - 1) / math.log2(r + 1) for r, g in enumerate(gains, start=1))


def ndcg_at_k(ranked: Sequence[int], grades: dict[int, int], k: int) -> float:
    """Normalised DCG: the ranking's DCG divided by the best possible DCG for these grades."""
    actual = dcg([grades.get(i, 0) for i in ranked[:k]])
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05
                 ) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean (Day 9)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


# ------------------------------------------------------------------------- generation checks


def sentences(text: str) -> list[str]:
    """Split an answer into sentences, dropping citations like [1] and very short fragments."""
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.split()) >= 3]


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def lexical_support(sentence: str, context: str) -> float:
    """Fraction of the sentence's content words that also occur in the context."""
    words = content_words(sentence)
    return len(words & content_words(context)) / len(words) if words else 1.0


def lexical_faithfulness(answer: str, contexts: list[str], threshold: float = 0.7) -> float:
    """Share of answer sentences whose content words are mostly (>= threshold) in the context."""
    sents = sentences(answer)
    if not sents:
        return 1.0
    ctx = " ".join(contexts)
    return sum(lexical_support(s, ctx) >= threshold for s in sents) / len(sents)


def premise_windows(text: str, size: int = 3) -> list[str]:
    """Overlapping windows of ``size`` sentences (stride 1). Small NLI models are trained on
    short premises; a whole 150-word chunk dilutes the evidence for a one-sentence claim."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else []
    return [" ".join(sents[i:i + size]) for i in range(len(sents) - size + 1)]


class NLIJudge:
    """Sentence-level entailment with a small NLI cross-encoder (labels: contradiction,
    entailment, neutral). A sentence is supported if any premise entails it; premises are
    windows of ``window`` sentences from the context chunks (None: whole chunks)."""

    def __init__(self, name: str = NLI_MODEL) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name, device="cpu")
        labels = {v.lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        self.entail = labels["entailment"]

    def entailment(self, premises: list[str], hypothesis: str) -> list[float]:
        logits = np.asarray(self.model.predict([(p, hypothesis) for p in premises],
                                               show_progress_bar=False))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return probs[:, self.entail].tolist()

    def premises(self, contexts: list[str], window: int | None = 3) -> list[str]:
        if window is None:
            return list(contexts)
        return [w for c in contexts for w in premise_windows(c, window)]

    def sentence_scores(self, answer: str, contexts: list[str], window: int | None = 3
                        ) -> list[tuple[str, float]]:
        premises = self.premises(contexts, window)
        return [(s, max(self.entailment(premises, s))) for s in sentences(answer)]

    def faithfulness(self, answer: str, contexts: list[str], threshold: float = 0.5,
                     window: int | None = 3) -> float:
        scores = self.sentence_scores(answer, contexts, window)
        return sum(p >= threshold for _, p in scores) / len(scores) if scores else 1.0


REFUSALS = ("don't know", "do not know", "not in the context", "does not contain", "doesn't contain",
            "no information", "not mentioned", "cannot answer", "can't answer", "not provided")


def is_refusal(answer: str) -> bool:
    a = answer.lower().replace("\u2019", "'")
    return any(r in a for r in REFUSALS)


def mentions_any(answer: str, keywords: Sequence[str]) -> bool:
    a = answer.lower()
    return any(k.lower() in a for k in keywords)
