"""Debugging neural-network training (Day 25): overfit one batch, gradient checks, seeded bugs.

``run_experiment(bug)`` trains the Day 24 MLP with one deliberately injected bug so you can learn
what each failure looks like in the loss curve, then find it with the tools below.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.autograd import gradcheck
from torch.func import functional_call

from labs.week_05.tabular import TabularData
from labs.week_05.train import MLP, predict_proba, seed_everything

BUGS = ("none", "no_zero_grad", "lr_too_high", "lr_too_low", "detached_hidden",
        "double_sigmoid", "misaligned_labels")


def overfit_one_batch(
    model: nn.Module, xb: torch.Tensor, yb: torch.Tensor, steps: int = 300, lr: float = 1e-2
) -> list[float]:
    """Train on a single fixed batch. A healthy model + loop drives the loss to ~0."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(steps):
        loss = loss_fn(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def gradient_report(model: nn.Module) -> dict[str, float]:
    """Per-parameter gradient norms after a backward pass: 0, NaN or huge values are red flags."""
    return {n: p.grad.norm().item() if p.grad is not None else float("nan")
            for n, p in model.named_parameters()}


def activation_stats(model: nn.Sequential, x: torch.Tensor) -> list[tuple[str, float, float, float]]:
    """(layer, mean, std, fraction exactly zero) of every layer's output for a batch."""
    rows, h = [], x
    with torch.no_grad():
        for i, layer in enumerate(model):
            h = layer(h)
            rows.append((f"{i}:{layer.__class__.__name__}", h.mean().item(), h.std().item(),
                         (h == 0).float().mean().item()))
    return rows


def gradcheck_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> bool:
    """Compare autograd with finite differences for every parameter, in float64.

    Uses ``torch.func.functional_call`` so the parameters themselves are the function inputs
    that ``torch.autograd.gradcheck`` perturbs. Returns True when all gradients agree.
    """
    model = model.double()
    names = [n for n, _ in model.named_parameters()]
    params = tuple(p.detach().clone().requires_grad_(True) for _, p in model.named_parameters())
    x, y = x.double(), y.double()
    loss_fn = nn.BCEWithLogitsLoss()

    def loss_of(*ps: torch.Tensor) -> torch.Tensor:
        return loss_fn(functional_call(model, dict(zip(names, ps, strict=True)), (x,)), y)

    return gradcheck(loss_of, params, eps=1e-6, atol=1e-6, rtol=1e-4)


class Cube(torch.autograd.Function):
    """y = x**3 with a hand-written backward: the situation where gradcheck earns its keep."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x**3

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * 3 * x**2


class BuggyCube(Cube):
    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * 3 * x  # forgot to square x


def gradcheck_function(fn: Callable, x: torch.Tensor) -> bool:
    try:
        return gradcheck(fn, (x.double().requires_grad_(True),), eps=1e-6, atol=1e-5)
    except RuntimeError:
        return False


class _DetachedHidden(nn.Module):
    """Bug: .detach() after the hidden layer stops gradient to the first layer."""

    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(n_in, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)).detach()).squeeze(-1)


class _DoubleSigmoid(nn.Module):
    """Bug: the model already applies sigmoid, but the loss (BCEWithLogits) applies it again."""

    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.net = MLP(n_in, (64, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


def run_experiment(bug: str, d: TabularData, seed: int = 0) -> dict:
    """Train with ``bug`` injected. Returns losses and, for full-data bugs, validation AUC."""
    if bug not in BUGS:
        raise ValueError(f"unknown bug {bug!r}; choose from {BUGS}")
    seed_everything(seed)
    xb = torch.as_tensor(d.x_train[:64])
    yb = torch.as_tensor(d.y_train[:64])
    n = d.n_features

    if bug == "misaligned_labels":
        # A full training run whose labels were shuffled relative to features (a classic join bug).
        rng = np.random.default_rng(seed)
        y_bad = rng.permutation(d.y_train)
        model = MLP(n, (64, 32))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        x_t, y_t = torch.as_tensor(d.x_train), torch.as_tensor(y_bad)
        losses = []
        for epoch in range(15):
            perm = torch.randperm(len(x_t))
            for i in range(0, len(perm), 256):
                idx = perm[i : i + 256]
                loss = loss_fn(model(x_t[idx]), y_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            losses.append(loss.item())
        return {"bug": bug, "losses": losses,
                "val_auc": float(roc_auc_score(d.y_val, predict_proba(model, d.x_val)))}

    model: nn.Module
    lr = 0.05
    if bug == "detached_hidden":
        model = _DetachedHidden(n)
    elif bug == "double_sigmoid":
        model = _DoubleSigmoid(n)
    else:
        model = MLP(n, (64, 32))
    if bug == "lr_too_high":
        lr = 50.0
    elif bug == "lr_too_low":
        lr = 1e-7

    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(300):
        loss = loss_fn(model(xb), yb)
        if bug != "no_zero_grad":
            opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {"bug": bug, "losses": losses, "val_auc": None}


def overfits(losses: list[float], threshold: float = 0.05) -> bool:
    """The overfit-one-batch verdict: did the loss on one tiny batch get (nearly) to zero?"""
    return bool(np.all(np.isfinite(losses)) and np.mean(losses[-10:]) < threshold)


def diagnose(losses: list[float]) -> str:
    """A crude automatic reading of a one-batch loss curve: nan, diverging, flat or learning.

    'flat' includes being stuck near chance level (binary cross-entropy of ~0.69).
    """
    if any(math.isnan(v) or math.isinf(v) for v in losses):
        return "nan"
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    if max(losses) > 5 or last > 2 * first:
        return "diverging"
    if last > 0.97 * first or last > 0.65:
        return "flat"
    return "learning"
