import numpy as np
import pytest

from labs.week_02.gradients import (
    gradient_descent,
    numerical_derivative,
    numerical_gradient,
    relative_error,
)


def test_numerical_derivative_of_square():
    assert numerical_derivative(lambda x: x**2, 3.0) == pytest.approx(6.0, rel=1e-8)


def test_numerical_gradient_matches_analytic():
    def f(w):
        return np.sin(w[0]) * w[1] ** 2 + np.exp(0.5 * w[0])

    w = np.array([0.7, -1.3])
    analytic = np.array([np.cos(w[0]) * w[1] ** 2 + 0.5 * np.exp(0.5 * w[0]),
                         2 * np.sin(w[0]) * w[1]])
    assert relative_error(analytic, numerical_gradient(f, w)) < 1e-7


def test_relative_error_flags_a_wrong_gradient():
    assert relative_error(np.array([1.0, 2.0]), np.array([1.0, 1.0])) > 0.1


def test_gradient_descent_converges_on_quadratic():
    path = gradient_descent(lambda x: 2 * (x - 3), np.array([-4.0]), lr=0.1, n_steps=200)
    assert path.shape == (201, 1)
    assert path[-1, 0] == pytest.approx(3.0, abs=1e-8)


def test_gradient_descent_step_is_exact():
    path = gradient_descent(lambda x: 2 * (x - 3), np.array([-4.0]), lr=0.1, n_steps=1)
    # x1 = -4 - 0.1 * 2 * (-7) = -2.6
    assert path[1, 0] == pytest.approx(-2.6)


def test_gradient_descent_diverges_and_stops_early_when_lr_too_large():
    path = gradient_descent(lambda x: 2 * (x - 3), np.array([-4.0]), lr=1.5, n_steps=1_000)
    assert len(path) < 1_001
    assert abs(path[-1, 0]) > 1e6


def test_gradient_descent_2d_learning_rate_limit():
    def grad(p):
        return np.array([2 * p[0], 20 * p[1]])

    start = np.array([-4.0, 1.5])
    good = gradient_descent(grad, start, lr=0.09, n_steps=300)
    bad = gradient_descent(grad, start, lr=0.11, n_steps=300)
    assert np.allclose(good[-1], 0.0, atol=1e-8)
    assert np.abs(bad[-1]).max() > 1e3
