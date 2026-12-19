import numpy as np
import pytest

from labs.week_02.similarity import (
    cosine_similarities,
    cosine_similarity,
    dot,
    euclidean_distance,
    euclidean_distances,
    fit_standardizer,
    l1_norm,
    l2_norm,
    standardize,
    top_k,
)


def test_norms_and_dot_match_hand_calculation():
    a, b = np.array([3.0, 4.0]), np.array([4.0, 3.0])
    assert l1_norm(np.array([3.0, -4.0])) == 7.0
    assert l2_norm(a) == 5.0
    assert dot(a, b) == 24.0
    assert euclidean_distance(a, b) == pytest.approx(np.sqrt(2))


def test_cosine_ignores_length_but_not_direction():
    a = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(a, 10 * a) == pytest.approx(1.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 5.0])) == pytest.approx(0.0)


def test_vectorized_versions_match_scalar_versions():
    rng = np.random.default_rng(1)
    X, q = rng.normal(size=(50, 4)), rng.normal(size=4)
    expected_cos = [cosine_similarity(q, row) for row in X]
    expected_dist = [euclidean_distance(q, row) for row in X]
    np.testing.assert_allclose(cosine_similarities(q, X), expected_cos)
    np.testing.assert_allclose(euclidean_distances(q, X), expected_dist)


def test_standardize_gives_zero_mean_unit_std_and_handles_constant_column():
    X = np.array([[1.0, 100.0, 5.0], [2.0, 300.0, 5.0], [3.0, 500.0, 5.0]])
    mean, std = fit_standardizer(X)
    Z = standardize(X, mean, std)
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), [1.0, 1.0, 0.0])
    assert np.isfinite(Z).all()


def test_top_k_orders_and_excludes_query():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [0.0, 2.0]])
    idx, dist = top_k(X[0], X, k=2, metric="euclidean", exclude=0)
    assert idx.tolist() == [1, 3]
    np.testing.assert_allclose(dist, [1.0, 2.0])

    X = np.array([[1.0, 0.0], [5.0, 0.1], [0.0, 1.0], [1.0, 1.0]])
    idx, sim = top_k(X[0], X, k=3, metric="cosine", exclude=0)
    assert idx.tolist() == [1, 3, 2]
    assert sim[0] > sim[1] > sim[2]


def test_top_k_rejects_unknown_metric():
    with pytest.raises(ValueError):
        top_k(np.zeros(2), np.zeros((3, 2)), metric="manhattan")
