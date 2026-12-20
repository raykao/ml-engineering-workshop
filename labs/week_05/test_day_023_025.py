"""Tests for Days 23-25: torch basics, the training loop and the debugging tools."""

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from labs.week_05.debug_tools import (
    BuggyCube,
    Cube,
    diagnose,
    gradcheck_function,
    gradcheck_model,
    overfits,
    run_experiment,
)
from labs.week_05.tabular import make_tabular_data
from labs.week_05.torch_basics import count_parameters, fit_logistic_lbfgs
from labs.week_05.train import MLP, TabularDataset, fit, make_loader, predict_proba


@pytest.fixture(scope="module")
def data():
    return make_tabular_data(engineered=False)


def test_logistic_net_matches_sklearn_on_separable_ish_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3)).astype(np.float32)
    y = (x @ np.array([2.0, -1.0, 0.5]) + rng.logistic(size=500) > 0).astype(np.float32)
    net = fit_logistic_lbfgs(x, y)
    sk = LogisticRegression(alpha=1e-6).fit(x, y)
    assert np.allclose(net.linear.weight.detach().numpy().ravel(), sk.coef_.ravel(), atol=0.02)


def test_mlp_parameter_count_and_output_shape():
    model = MLP(10, (8, 4))
    assert count_parameters(model) == 10 * 8 + 8 + 8 * 4 + 4 + 4 + 1
    assert model(torch.zeros(5, 10)).shape == (5,)


def test_dataset_and_loader_shapes_and_reproducible_shuffle():
    x, y = np.arange(20, dtype=np.float32).reshape(10, 2), np.arange(10) % 2
    ds = TabularDataset(x, y)
    assert len(ds) == 10 and ds[3][0].tolist() == [6.0, 7.0]
    first = [b[1].tolist() for b in make_loader(x, y, 4, shuffle=True, seed=1)]
    again = [b[1].tolist() for b in make_loader(x, y, 4, shuffle=True, seed=1)]
    assert first == again and [len(b) for b in first] == [4, 4, 2]
    with pytest.raises(ValueError):
        TabularDataset(x, y[:5])


def test_fit_is_reproducible_and_reduces_loss(data):
    args = (data.x_train[:2000], data.y_train[:2000], data.x_val[:500], data.y_val[:500])
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        model = MLP(data.n_features, (16,))
        hist = fit(model, args, epochs=4, batch_size=128, seed=0)
        runs.append((hist.val_loss, predict_proba(model, args[2])))
    assert runs[0][0] == runs[1][0] and np.array_equal(runs[0][1], runs[1][1])
    assert runs[0][0][-1] < runs[0][0][0]


def test_early_stopping_restores_best_weights(data):
    args = (data.x_train[:300], data.y_train[:300], data.x_val, data.y_val)
    model = MLP(data.n_features, (256, 256))
    hist = fit(model, args, epochs=60, batch_size=64, lr=3e-3, patience=3, seed=0)
    assert len(hist.val_loss) < 60 and hist.best_epoch < len(hist.val_loss) - 1


@pytest.mark.parametrize("bug,expect_overfit", [
    ("none", True), ("no_zero_grad", False), ("lr_too_high", False), ("lr_too_low", False),
    ("detached_hidden", False), ("double_sigmoid", False),
])
def test_overfit_one_batch_catches_bugs(data, bug, expect_overfit):
    assert overfits(run_experiment(bug, data)["losses"]) is expect_overfit


def test_misaligned_labels_pass_the_overfit_test_but_fail_validation(data):
    result = run_experiment("misaligned_labels", data)
    assert abs(result["val_auc"] - 0.5) < 0.04
    assert diagnose([1.0] * 10) == "flat" and diagnose([1.0, float("nan")]) == "nan"


def test_gradcheck_accepts_correct_and_rejects_wrong_backward(data):
    x = torch.randn(4)
    assert gradcheck_function(Cube.apply, x) is True
    assert gradcheck_function(BuggyCube.apply, x) is False
    model = MLP(data.n_features, (6,), activation=nn.Tanh)
    assert gradcheck_model(model, torch.as_tensor(data.x_train[:6]), torch.as_tensor(data.y_train[:6]))
