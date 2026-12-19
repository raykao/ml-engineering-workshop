"""Day 8 helpers: numerical derivatives, gradient checking and plain gradient descent."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def numerical_derivative(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """Central-difference estimate of f'(x): (f(x+h) - f(x-h)) / 2h."""
    return (f(x + h) - f(x - h)) / (2 * h)


def numerical_gradient(
    f: Callable[[np.ndarray], float], x: np.ndarray, h: float = 1e-5
) -> np.ndarray:
    """Central-difference estimate of the gradient of a scalar function of a vector."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step.flat[i] = h
        grad.flat[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad


def relative_error(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """max |a-b| / (|a|+|b|): the standard way to compare an analytic and a numerical gradient."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / (np.abs(a) + np.abs(b) + eps)))


def gradient_descent(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lr: float,
    n_steps: int,
    max_abs: float = 1e6,
) -> np.ndarray:
    """Run x <- x - lr * grad(x) and return the trajectory, shape (steps_taken + 1, dim).

    Stops early (and keeps the partial trajectory) if the iterate blows up past ``max_abs``,
    which is what divergence looks like.
    """
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    path = [x.copy()]
    for _ in range(n_steps):
        x = x - lr * np.atleast_1d(grad_fn(x))
        path.append(x.copy())
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > max_abs:
            break
    return np.array(path)
