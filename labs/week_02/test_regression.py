import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score

from labs.week_02.regression import (
    LinearRegressionGD,
    LogisticRegressionGD,
    bce_from_logits,
    binary_cross_entropy,
    mse,
    normal_equation,
    sigmoid,
)


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = X @ np.array([2.0, -3.0, 0.5]) + 4.0 + rng.normal(scale=0.5, size=500)
    return X, y


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3_000, 2))
    y = (rng.random(3_000) < sigmoid(X @ np.array([1.5, -2.0]) - 0.5)).astype(int)
    return X, y


def test_losses_match_hand_calculation():
    assert mse([3, 5], [2, 7]) == pytest.approx(2.5)
    assert binary_cross_entropy([1, 0], [0.5, 0.5]) == pytest.approx(np.log(2))
    z = np.array([-3.0, 0.2, 4.0])
    y = np.array([0, 1, 1])
    assert bce_from_logits(y, z) == pytest.approx(binary_cross_entropy(y, sigmoid(z)))


def test_sigmoid_is_stable_and_symmetric():
    z = np.array([-800.0, -2.0, 0.0, 2.0, 800.0])
    s = sigmoid(z)
    assert np.isfinite(s).all()
    np.testing.assert_allclose(s + sigmoid(-z), 1.0)


def test_linear_gd_matches_normal_equation_and_sklearn(regression_data):
    X, y = regression_data
    gd = LinearRegressionGD(lr=0.1, n_epochs=5_000).fit(X, y)
    w, b = normal_equation(X, y)
    sk = LinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.coef_, w, atol=1e-4)
    assert gd.intercept_ == pytest.approx(b, abs=1e-4)
    np.testing.assert_allclose(gd.coef_, sk.coef_, atol=1e-4)
    assert gd.intercept_ == pytest.approx(sk.intercept_, abs=1e-4)
    assert gd.predict(X).shape == (len(X),)


def test_linear_gd_loss_decreases(regression_data):
    X, y = regression_data
    losses = np.array(LinearRegressionGD(lr=0.05, n_epochs=100, tol=None).fit(X, y).loss_history_)
    assert len(losses) == 100
    assert np.all(np.diff(losses) <= 1e-12)


def test_logistic_gd_matches_sklearn(classification_data):
    X, y = classification_data
    ours = LogisticRegressionGD(lr=0.5, n_epochs=5_000).fit(X, y)
    theirs = LogisticRegression(alpha=0.0).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_.ravel(), atol=5e-3)
    assert ours.intercept_ == pytest.approx(theirs.intercept_[0], abs=5e-3)
    auc_ours = roc_auc_score(y, ours.predict_proba(X)[:, 1])
    auc_theirs = roc_auc_score(y, theirs.predict_proba(X)[:, 1])
    assert auc_ours == pytest.approx(auc_theirs, abs=1e-3)


def test_logistic_predict_proba_and_predict(classification_data):
    X, y = classification_data
    model = LogisticRegressionGD(n_epochs=500).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(X), (proba[:, 1] >= 0.5).astype(int))


def test_l2_penalty_shrinks_weights(classification_data):
    X, y = classification_data
    plain = LogisticRegressionGD(n_epochs=2_000).fit(X, y)
    shrunk = LogisticRegressionGD(n_epochs=2_000, l2=1.0).fit(X, y)
    assert np.linalg.norm(shrunk.coef_) < np.linalg.norm(plain.coef_)
