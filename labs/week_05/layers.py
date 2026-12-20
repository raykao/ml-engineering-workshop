"""A neural network is a function: dense layers and activation functions in plain NumPy (Day 21).

Everything here is the *forward pass* only. Day 22 adds the backward pass.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.special import erf

Params = list[tuple[np.ndarray, np.ndarray]]


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Split on the sign so exp() never overflows for large |z|.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def gelu(z: np.ndarray) -> np.ndarray:
    """Gaussian Error Linear Unit: z * Phi(z), where Phi is the standard normal CDF."""
    return 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))


ACTIVATIONS = {"sigmoid": sigmoid, "tanh": tanh, "relu": relu, "gelu": gelu, "identity": lambda z: z}


def dense(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One dense layer's affine part: (batch, n_in) @ (n_in, n_out) + (n_out,)."""
    return x @ w + b


def init_params(sizes: list[int], rng: np.random.Generator) -> Params:
    """Random (He-scaled) weights for layer sizes like [n_features, 16, 8, 1]."""
    return [
        (rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)), np.zeros(n_out))
        for n_in, n_out in itertools.pairwise(sizes)
    ]


def mlp_forward(x: np.ndarray, params: Params, activation: str = "relu") -> np.ndarray:
    """Forward pass of a multilayer perceptron. Returns the last layer's raw output (logits)."""
    act = ACTIVATIONS[activation]
    h = x
    for w, b in params[:-1]:
        h = act(dense(h, w, b))
    w, b = params[-1]
    return dense(h, w, b)


def count_params(params: Params) -> int:
    return sum(w.size + b.size for w, b in params)


def count_params_from_sizes(sizes: list[int]) -> int:
    return sum(n_in * n_out + n_out for n_in, n_out in itertools.pairwise(sizes))


def xor_network() -> Params:
    """Hand-set weights that solve XOR with two ReLU hidden units.

    h1 = relu(x1 - x2), h2 = relu(x2 - x1), logit = 10 * (h1 + h2) - 5.
    XOR(x1, x2) is 1 exactly when the inputs differ, i.e. when h1 + h2 = 1 (|x1 - x2| for 0/1 inputs).
    """
    w1 = np.array([[1.0, -1.0], [-1.0, 1.0]])
    b1 = np.zeros(2)
    w2 = np.array([[10.0], [10.0]])
    b2 = np.array([-5.0])
    return [(w1, b1), (w2, b2)]
