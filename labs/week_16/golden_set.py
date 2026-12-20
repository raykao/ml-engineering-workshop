"""A hand-built golden set for retrieval and RAG evaluation over Month 1 (Days 79-80).

Each answerable question names the file that answers it and one or more key phrases. A chunk is
**relevant (grade 2)** if it comes from that file and contains a key phrase, **partially
relevant (grade 1)** if it comes from that file without one, and irrelevant (0) otherwise.
Labels defined this way don't depend on how the corpus is chunked, so the same golden set can
compare chunking strategies.

Questions are paraphrased, not copied from headings, so that keyword matching alone can't
answer them all. ``answer_keywords`` are words a correct answer should contain (any one).
Two questions are deliberately unanswerable from Month 1: a good RAG system should say so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from labs.week_16.retrieval import Chunk


@dataclass(frozen=True)
class GoldenItem:
    qid: str
    question: str
    source: str | None                   # file stem, e.g. "day-016-experiment-tracking-with-mlflow"
    phrases: tuple[str, ...] = ()        # lower-case; any one marks a chunk as fully relevant
    answer_keywords: tuple[str, ...] = field(default=())


GOLDEN: list[GoldenItem] = [
    GoldenItem("q01", "Why compare embeddings by the angle between them rather than the raw dot product?",
               "day-006-vectors-and-similarity", ("cosine similarity",), ("direction", "length", "magnitude")),
    GoldenItem("q02", "When does slicing a NumPy array share memory with the original?",
               "day-003-numpy-and-arrays", ("view",), ("view", "copy")),
    GoldenItem("q03", "How can selecting features before cross-validation give an over-optimistic score?",
               "day-011-supervised-learning-workflow", ("leakage",), ("leak",)),
    GoldenItem("q04", "Why is a 99% accurate classifier not necessarily any good?",
               "day-012-metrics-your-first-evals", ("accuracy",), ("imbalance", "majority", "baseline", "rare")),
    GoldenItem("q05", "How does boosting differ from training many trees independently and averaging them?",
               "day-014-trees-and-ensembles", ("boosting",), ("mistake", "error", "sequential", "residual")),
    GoldenItem("q06", "What should you ship to production so preprocessing and the model stay together?",
               "day-015-pipelines-and-feature-engineering", ("pipeline",), ("pipeline",)),
    GoldenItem("q07", "Should I log parameters and metrics by hand or let the library capture them automatically?",
               "day-016-experiment-tracking-with-mlflow", ("autolog",), ("autolog",)),
    GoldenItem("q08", "How do I point a deployment at whichever registered model version is currently the champion?",
               "day-017-mlflow-models-and-registry", ("alias",), ("alias",)),
    GoldenItem("q09", "How does DVC store data files so identical content is only kept once?",
               "day-018-data-versioning-with-dvc", ("content-address", "hash"), ("hash", "content")),
    GoldenItem("q10", "How can a CI pipeline block a pull request when model quality drops?",
               "day-019-github-actions-for-ml", ("eval gate",), ("gate", "threshold")),
    GoldenItem("q11", "What happens if the step size in gradient descent is too large or too small?",
               "day-008-calculus-and-gradient-descent", ("learning rate",), ("diverge", "slow", "overshoot")),
    GoldenItem("q12", "How can I get a confidence interval for a metric by resampling my test set?",
               "day-009-probability-and-statistics", ("bootstrap",), ("bootstrap", "resampl")),
    GoldenItem("q13", "Why can a positive result from an accurate test still mean the condition is unlikely?",
               "day-009-probability-and-statistics", ("base rate", "base-rate"), ("base rate", "base-rate", "prior", "rare")),
    GoldenItem("q14", "Why do we hold back a test set that is only used once at the very end?",
               "day-011-supervised-learning-workflow", ("test set", "validation"), ("test", "unbiased", "once")),
    GoldenItem("q15", "How do you tune hyperparameters with cross-validation without biasing the final estimate?",
               "day-013-generalization-and-overfitting", ("nested",), ("nested",)),
    GoldenItem("q16", "Which tool does the course use to manage Python versions, virtual environments and lockfiles?",
               "day-002-your-ml-workstation", ("uv",), ("uv",)),
    GoldenItem("q17", "What is the difference between training a model and serving it?",
               "day-001-the-ml-landscape", ("inference",), ("inference", "predict")),
    GoldenItem("q18", "When should I review material again so that I don't forget it?",
               "day-005-learning-system-and-review", ("spaced repetition",), ("spaced", "interval")),
    GoldenItem("q19", "What documentation should accompany a released model?",
               "day-020-month-1-capstone", ("model card",), ("model card", "intended use", "limitations")),
    GoldenItem("q20", "Roughly how many floating-point operations does multiplying two matrices take?",
               "day-007-matrices-and-transformations", ("flops",), ("2", "flop")),
    GoldenItem("q21", "Why should features be put on the same scale before k-nearest neighbours?",
               "day-006-vectors-and-similarity", ("standardiz",), ("scale", "dominat", "units")),
    GoldenItem("q22", "How do I check whether predicted probabilities can be trusted as probabilities?",
               "day-012-metrics-your-first-evals", ("calibrat",), ("calibrat", "reliability")),
    GoldenItem("q23", "Why might a random train/test split be wrong for data collected over time?",
               "day-015-pipelines-and-feature-engineering", ("time-based",), ("future", "time")),
    GoldenItem("q24", "Why can a tree model's feature importances be misleading?",
               "day-014-trees-and-ensembles", ("importance",), ("correlat", "cardinality", "permutation", "bias")),
    GoldenItem("q25", "How does speculative decoding speed up text generation?", None),
    GoldenItem("q26", "How many GPUs do I need to serve a 70B model with tensor parallelism?", None),
]

ANSWERABLE = [g for g in GOLDEN if g.source is not None]


def _stem(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".md")


def grade(item: GoldenItem, chunk: Chunk) -> int:
    """Graded relevance of one chunk for one question: 2, 1 or 0."""
    if item.source is None or _stem(chunk.source) != item.source:
        return 0
    text = chunk.text.lower()
    # match phrases at the start of a word, so "uv" doesn't match "value" but "calibrat" matches
    # "calibration"
    return 2 if any(re.search(r"\b" + re.escape(p), text) for p in item.phrases) else 1


def relevance(item: GoldenItem, chunks: list[Chunk]) -> dict[int, int]:
    """Chunk index -> grade, for every chunk with grade > 0."""
    return {i: g for i, c in enumerate(chunks) if (g := grade(item, c)) > 0}
