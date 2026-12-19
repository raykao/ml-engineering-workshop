"""Day 10: linear and logistic regression from scratch in NumPy.

The API deliberately mirrors scikit-learn (``fit`` / ``predict`` / ``predict_proba``, ``coef_``,
``intercept_``) so you can swap these classes for the real ones and compare.
"""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-z), computed without overflow for large |z|."""
    return np.exp(-np.logaddexp(0.0, -z))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def binary_cross_entropy(y_true: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    """Log loss: -mean(y log p + (1 - y) log(1 - p)). ``p`` is clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bce_from_logits(y_true: np.ndarray, z: np.ndarray) -> float:
    """Same log loss, computed from logits z (before the sigmoid). Numerically stable."""
    y = np.asarray(y_true, dtype=float)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def normal_equation(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form least squares. Solves (AᵀA) θ = Aᵀy for A = [1 | X] via a stable solver."""
    A = np.column_stack([np.ones(len(X)), X])
    theta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return theta[1:], float(theta[0])


class LinearRegressionGD:
    """Least-squares linear regression trained with full-batch gradient descent on MSE."""

    def __init__(self, lr: float = 0.1, n_epochs: int = 1_000, tol: float | None = 1e-10):
        self.lr = lr
        self.n_epochs = n_epochs
        self.tol = tol

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegressionGD:
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        self.loss_history_: list[float] = []
        for _ in range(self.n_epochs):
            residual = X @ self.coef_ + self.intercept_ - y
            loss = float(np.mean(residual**2))
            self.loss_history_.append(loss)
            if not np.isfinite(loss):
                break
            if (
                self.tol is not None
                and len(self.loss_history_) > 1
                and abs(self.loss_history_[-2] - loss) < self.tol * max(1.0, loss)
            ):
                break
            self.coef_ -= self.lr * (2.0 / n) * (X.T @ residual)
            self.intercept_ -= self.lr * 2.0 * float(residual.mean())
        self.n_iter_ = len(self.loss_history_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class LogisticRegressionGD:
    """Binary logistic regression trained with full-batch gradient descent on log loss.

    ``l2`` adds 0.5 * l2 * ||w||² to the loss (the intercept is not penalized).
    """

    def __init__(
        self, lr: float = 0.5, n_epochs: int = 2_000, l2: float = 0.0, tol: float | None = 1e-10
    ):
        self.lr = lr
        self.n_epochs = n_epochs
        self.l2 = l2
        self.tol = tol

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionGD:
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        self.loss_history_: list[float] = []
        for _ in range(self.n_epochs):
            z = X @ self.coef_ + self.intercept_
            loss = bce_from_logits(y, z) + 0.5 * self.l2 * float(self.coef_ @ self.coef_)
            self.loss_history_.append(loss)
            if (
                self.tol is not None
                and len(self.loss_history_) > 1
                and abs(self.loss_history_[-2] - loss) < self.tol
            ):
                break
            error = sigmoid(z) - y  # dLoss/dz for each row
            self.coef_ -= self.lr * ((X.T @ error) / n + self.l2 * self.coef_)
            self.intercept_ -= self.lr * float(error.mean())
        self.n_iter_ = len(self.loss_history_)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Logits z = Xw + b."""
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Shape (n, 2): column 0 is P(y=0), column 1 is P(y=1), like scikit-learn."""
        p1 = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
