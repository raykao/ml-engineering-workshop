"""Day 7 helpers: a dense (fully connected) layer, a 2-layer forward pass and FLOP counting.

Weights follow the PyTorch ``nn.Linear`` convention: ``W`` has shape (out_features, in_features),
so a single example is ``y = W @ x + b`` and a batch (one example per row) is ``Y = X @ W.T + b``.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np


def naive_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Textbook triple-loop matrix multiply. Slow on purpose: it shows what ``@`` computes."""
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError(f"shape mismatch: ({m}x{n}) @ ({n2}x{p}); inner dimensions must match")
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            total = 0.0
            for k in range(n):
                total += A[i, k] * B[k, j]
            C[i, j] = total
    return C


def matmul_flops(m: int, n: int, p: int) -> int:
    """Floating-point operations for an (m x n) @ (n x p) product: one multiply + one add each."""
    return 2 * m * n * p


def init_dense(n_in: int, n_out: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random weights scaled by 1/sqrt(n_in) so outputs keep a sensible size; zero biases."""
    W = rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_out, n_in))
    b = np.zeros(n_out)
    return W, b


def dense_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Apply a dense layer to one example (shape (n_in,)) or a batch (shape (batch, n_in))."""
    if X.shape[-1] != W.shape[1]:
        raise ValueError(f"input has {X.shape[-1]} features but W expects {W.shape[1]}")
    return X @ W.T + b


def relu(Z: np.ndarray) -> np.ndarray:
    """Rectified linear unit: max(0, z) element-wise."""
    return np.maximum(Z, 0.0)


def sigmoid(Z: np.ndarray) -> np.ndarray:
    """Squash any real number into (0, 1). Numerically stable for large |z|."""
    return np.exp(-np.logaddexp(0.0, -Z))


def init_mlp(sizes: list[int], seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Parameters for a stack of dense layers, e.g. sizes=[11, 16, 1]."""
    rng = np.random.default_rng(seed)
    return [init_dense(n_in, n_out, rng) for n_in, n_out in pairwise(sizes)]


def mlp_forward(X: np.ndarray, params: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Dense -> ReLU -> ... -> Dense -> sigmoid. Returns one probability-like score per row."""
    H = X
    for W, b in params[:-1]:
        H = relu(dense_forward(H, W, b))
    W, b = params[-1]
    return sigmoid(dense_forward(H, W, b))


def mlp_flops(batch: int, sizes: list[int]) -> int:
    """Matmul FLOPs for one forward pass of a dense stack (ignores bias adds and activations)."""
    return sum(matmul_flops(batch, n_in, n_out) for n_in, n_out in pairwise(sizes))


def count_params(params: list[tuple[np.ndarray, np.ndarray]]) -> int:
    """Total number of learnable numbers (weights + biases)."""
    return sum(W.size + b.size for W, b in params)


def one_hot(ids: np.ndarray, n: int) -> np.ndarray:
    """Turn integer ids into one-hot rows of length n."""
    out = np.zeros((len(ids), n))
    out[np.arange(len(ids)), ids] = 1.0
    return out


def embedding_lookup(E: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """An embedding layer is just row indexing into a matrix E of shape (vocab, dim)."""
    return E[ids]
