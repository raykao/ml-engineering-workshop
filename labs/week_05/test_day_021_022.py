"""Tests for Day 21 (layers) and Day 22 (micrograd)."""

import math

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from labs.week_05.layers import (
    count_params,
    count_params_from_sizes,
    gelu,
    init_params,
    mlp_forward,
    sigmoid,
    xor_network,
)
from labs.week_05.micrograd import MLP, Value, bce_with_logits, mean_loss


def test_one_sigmoid_neuron_is_logistic_regression():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4))
    y = (x @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(size=200) > 0).astype(int)
    clf = LogisticRegression(alpha=0.01).fit(x, y)
    by_hand = sigmoid(x @ clf.coef_.ravel() + clf.intercept_[0])
    assert np.allclose(by_hand, clf.predict_proba(x)[:, 1])


def test_stacked_linear_layers_collapse_without_activation():
    rng = np.random.default_rng(1)
    params = init_params([5, 7, 3], rng)
    x = rng.normal(size=(10, 5))
    (w1, b1), (w2, b2) = params
    collapsed = x @ (w1 @ w2) + (b1 @ w2 + b2)
    assert np.allclose(mlp_forward(x, params, activation="identity"), collapsed)


def test_hand_set_relu_network_solves_xor():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    logits = mlp_forward(x, xor_network()).ravel()
    assert (logits > 0).astype(int).tolist() == [0, 1, 1, 0]


def test_param_counts_agree():
    sizes = [35, 64, 32, 1]
    assert count_params(init_params(sizes, np.random.default_rng(0))) == count_params_from_sizes(sizes)
    assert count_params_from_sizes(sizes) == 35 * 64 + 64 + 64 * 32 + 32 + 32 + 1


def test_sigmoid_is_stable_and_gelu_matches_torch():
    z = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])
    assert np.allclose(sigmoid(z), [0.0, 0.1192029, 0.5, 0.8807971, 1.0], atol=1e-6)
    t = torch.linspace(-3, 3, 13, dtype=torch.float64)
    assert np.allclose(gelu(t.numpy()), torch.nn.functional.gelu(t).numpy())


# -- Day 22 ---------------------------------------------------------------------------------


def test_gradients_of_an_expression_match_torch():
    def f(a, b, c):
        return ((a * b + c**2) / (1.0 + b.exp())).tanh() - a.relu() * 0.5

    vals = (0.7, -1.3, 0.4)
    a, b, c = (Value(v) for v in vals)
    out = f(a, b, c)
    out.backward()

    ta, tb, tc = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in vals)
    t_out = torch.tanh((ta * tb + tc**2) / (1.0 + torch.exp(tb))) - torch.relu(ta) * 0.5
    t_out.backward()
    assert out.data == pytest.approx(t_out.item())
    for mine, theirs in ((a, ta), (b, tb), (c, tc)):
        assert mine.grad == pytest.approx(theirs.grad.item(), abs=1e-12)


def test_a_reused_node_accumulates_gradient():
    x = Value(3.0)
    y = x * x + x  # dy/dx = 2x + 1 = 7
    y.backward()
    assert x.grad == pytest.approx(7.0)


def test_mlp_gradients_match_torch():
    xs = [[0.5, -1.0, 2.0], [1.5, 0.3, -0.7], [-0.2, 0.8, 0.1]]
    ys = [1, 0, 1]
    model = MLP([3, 4, 1], activation="tanh", seed=3)
    loss = mean_loss(model, xs, ys)
    loss.backward()

    params = model.parameters()
    layers = model.layers
    w1 = torch.tensor([[n.w[i].data for i in range(3)] for n in layers[0].neurons], dtype=torch.float64)
    b1 = torch.tensor([n.b.data for n in layers[0].neurons], dtype=torch.float64)
    w2 = torch.tensor([[n.w[i].data for i in range(4)] for n in layers[1].neurons], dtype=torch.float64)
    b2 = torch.tensor([n.b.data for n in layers[1].neurons], dtype=torch.float64)
    tensors = [t.requires_grad_() for t in (w1, b1, w2, b2)]
    x = torch.tensor(xs, dtype=torch.float64)
    logits = torch.tanh(x @ w1.T + b1) @ w2.T + b2
    t_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.squeeze(1), torch.tensor(ys, dtype=torch.float64))
    t_loss.backward()

    assert loss.data == pytest.approx(t_loss.item())
    mine = [p.grad for p in params]
    flat = []
    for neurons, (tw, tb) in zip(layers, ((tensors[0], tensors[1]), (tensors[2], tensors[3])), strict=True):
        for j, n in enumerate(neurons.neurons):
            flat += [*tw.grad[j].tolist(), tb.grad[j].item()]
            assert len(n.w) == tw.shape[1]
    assert np.allclose(mine, flat, atol=1e-12)


def test_bce_with_logits_equals_textbook_formula():
    z, y = 0.8, 1
    p = 1 / (1 + math.exp(-z))
    assert bce_with_logits(Value(z), y).data == pytest.approx(-math.log(p))
    assert bce_with_logits(Value(z), 0).data == pytest.approx(-math.log(1 - p))
