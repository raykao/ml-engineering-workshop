"""Day 6 helpers: vector norms, distances, cosine similarity and a tiny nearest-neighbour search.

Everything here is plain NumPy so you can see the math. Later in the course the same ideas
reappear as k-nearest neighbours, embedding search and the dot products inside attention.
"""

from __future__ import annotations

import numpy as np


def l1_norm(v: np.ndarray) -> float:
    """Manhattan length of a vector: the sum of absolute components."""
    return float(np.sum(np.abs(v)))


def l2_norm(v: np.ndarray) -> float:
    """Euclidean length of a vector: sqrt of the sum of squared components."""
    return float(np.sqrt(np.sum(np.square(v))))


def dot(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product: multiply matching components and add them up."""
    return float(np.sum(np.asarray(a) * np.asarray(b)))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Straight-line distance between two points."""
    return l2_norm(np.asarray(a) - np.asarray(b))


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Cosine of the angle between two vectors, in [-1, 1]. Ignores vector length."""
    return dot(a, b) / (l2_norm(a) * l2_norm(b) + eps)


def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-column mean and standard deviation (std of 0 is replaced with 1)."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Z-score each column: (x - mean) / std, using statistics computed elsewhere."""
    return (X - mean) / std


def cosine_similarities(query: np.ndarray, X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Cosine similarity between one query vector and every row of X (vectorized)."""
    row_norms = np.linalg.norm(X, axis=1)
    return (X @ query) / (row_norms * np.linalg.norm(query) + eps)


def euclidean_distances(query: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Euclidean distance between one query vector and every row of X (vectorized)."""
    return np.linalg.norm(X - query, axis=1)


def top_k(
    query: np.ndarray,
    X: np.ndarray,
    k: int = 5,
    metric: str = "cosine",
    exclude: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Indices and scores of the k rows of X most similar to ``query``.

    ``metric`` is "cosine" (higher is more similar) or "euclidean" (lower is more similar).
    ``exclude`` drops one row index from the results (use it to skip the query itself).
    """
    if metric == "cosine":
        scores = cosine_similarities(query, X)
        order = np.argsort(-scores, kind="stable")
    elif metric == "euclidean":
        scores = euclidean_distances(query, X)
        order = np.argsort(scores, kind="stable")
    else:
        raise ValueError(f"unknown metric {metric!r}; use 'cosine' or 'euclidean'")
    if exclude is not None:
        order = order[order != exclude]
    idx = order[:k]
    return idx, scores[idx]
