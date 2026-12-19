import numpy as np
import pytest

from labs.week_02.dense import (
    count_params,
    dense_forward,
    embedding_lookup,
    init_mlp,
    matmul_flops,
    mlp_flops,
    mlp_forward,
    naive_matmul,
    one_hot,
    relu,
    sigmoid,
)


def test_naive_matmul_matches_numpy_and_checks_shapes():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 5)), rng.normal(size=(5, 2))
    np.testing.assert_allclose(naive_matmul(A, B), A @ B)
    with pytest.raises(ValueError):
        naive_matmul(A, A)


def test_dense_forward_single_example_and_batch_agree():
    W = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, -1.0]])
    b = np.array([0.5, -0.5])
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(dense_forward(x, W, b), [7.5, 2.5])
    X = np.stack([x, 2 * x])
    out = dense_forward(X, W, b)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out[1], W @ (2 * x) + b)
    with pytest.raises(ValueError):
        dense_forward(np.ones((4, 2)), W, b)


def test_activations():
    np.testing.assert_allclose(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])
    s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0])
    assert np.isfinite(s).all()


def test_mlp_shapes_params_and_flops():
    sizes = [11, 16, 1]
    params = init_mlp(sizes, seed=0)
    out = mlp_forward(np.zeros((7, 11)), params)
    assert out.shape == (7, 1)
    assert ((out > 0) & (out < 1)).all()
    assert count_params(params) == 11 * 16 + 16 + 16 * 1 + 1
    assert matmul_flops(2, 3, 4) == 48
    assert mlp_flops(10, sizes) == 2 * 10 * (11 * 16 + 16 * 1)


def test_embedding_lookup_equals_one_hot_matmul():
    E = np.arange(12.0).reshape(4, 3)
    ids = np.array([2, 0, 2])
    np.testing.assert_allclose(embedding_lookup(E, ids), one_hot(ids, 4) @ E)
