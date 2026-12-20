"""Optimization experiments for Day 26: initialization, learning-rate schedules, normalization."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

INITS = ("tiny", "large", "xavier", "he")


def init_linear(layer: nn.Linear, scheme: str) -> None:
    """Apply an initialization scheme to one linear layer (biases are zeroed)."""
    fan_in = layer.in_features
    if scheme == "tiny":
        nn.init.normal_(layer.weight, std=0.01)
    elif scheme == "large":
        nn.init.normal_(layer.weight, std=1.0)
    elif scheme == "xavier":
        nn.init.xavier_normal_(layer.weight)
    elif scheme == "he":
        nn.init.normal_(layer.weight, std=math.sqrt(2.0 / fan_in))
    else:
        raise ValueError(f"unknown init {scheme!r}; choose from {INITS}")
    nn.init.zeros_(layer.bias)


@torch.no_grad()
def activation_std_by_depth(
    scheme: str, activation: type[nn.Module], depth: int = 30, width: int = 256, seed: int = 0
) -> list[float]:
    """Standard deviation of the activations after each layer of a deep stack, unit-variance input."""
    torch.manual_seed(seed)
    x = torch.randn(1024, width)
    stds = []
    act = activation()
    for _ in range(depth):
        layer = nn.Linear(width, width)
        init_linear(layer, scheme)
        x = act(layer(x))
        stds.append(float(x.std()))
    return stds


@torch.no_grad()
def gradient_std_by_depth(
    scheme: str, activation: type[nn.Module], depth: int = 30, width: int = 256, seed: int = 0
) -> list[float]:
    """Per-layer gradient norm (first layer first) of a deep stack after one backward pass."""
    torch.manual_seed(seed)
    layers = [nn.Linear(width, width) for _ in range(depth)]
    for layer in layers:
        init_linear(layer, scheme)
    net = nn.Sequential(*[m for layer in layers for m in (layer, activation())])
    with torch.enable_grad():
        out = net(torch.randn(256, width))
        out.pow(2).mean().backward()
    return [float(layer.weight.grad.norm()) for layer in layers]


def lr_range_test(
    make_model: Callable[[], nn.Module],
    x: np.ndarray,
    y: np.ndarray,
    lr_min: float = 1e-6,
    lr_max: float = 10.0,
    steps: int = 100,
    batch_size: int = 128,
    seed: int = 0,
) -> tuple[list[float], list[float]]:
    """Leslie Smith's LR range test: raise the LR exponentially each step and record the loss."""
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=lr_min, momentum=0.9)
    gamma = (lr_max / lr_min) ** (1 / (steps - 1))
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.as_tensor(x), torch.as_tensor(y)
    gen = torch.Generator().manual_seed(seed)
    lrs, losses, smooth = [], [], None
    for step in range(steps):
        lr = lr_min * gamma**step
        for group in opt.param_groups:
            group["lr"] = lr
        idx = torch.randint(0, len(xt), (batch_size,), generator=gen)
        loss = loss_fn(model(xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        value = loss.item()
        smooth = value if smooth is None else 0.9 * smooth + 0.1 * value
        lrs.append(lr)
        losses.append(smooth)
        if not math.isfinite(value) or smooth > 4 * min(losses):
            break
    return lrs, losses


def suggest_lr(lrs: list[float], losses: list[float]) -> float:
    """The LR where the smoothed loss falls fastest per decade of LR (steepest descent)."""
    slope = np.gradient(np.asarray(losses), np.log10(np.asarray(lrs)))
    return lrs[int(np.argmin(slope))]


def schedule_curves(total_steps: int, peak_lr: float = 0.1) -> dict[str, list[float]]:
    """The learning rate at every step for the standard schedules (no training involved)."""
    warmup = max(1, total_steps // 20)

    def trace(make: Callable[[torch.optim.Optimizer], object], start_lr: float = peak_lr) -> list[float]:
        param = nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([param], lr=start_lr)
        sched = make(opt)
        out = []
        for _ in range(total_steps):
            out.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        return out

    lr_sched = torch.optim.lr_scheduler
    return {
        "constant": [peak_lr] * total_steps,
        "step decay": trace(lambda o: lr_sched.StepLR(o, step_size=total_steps // 3, gamma=0.1)),
        "cosine": trace(lambda o: lr_sched.CosineAnnealingLR(o, T_max=total_steps)),
        "warmup + cosine": trace(
            lambda o: lr_sched.SequentialLR(
                o,
                [
                    lr_sched.LinearLR(o, start_factor=0.01, total_iters=warmup),
                    lr_sched.CosineAnnealingLR(o, T_max=total_steps - warmup),
                ],
                milestones=[warmup],
            )
        ),
        "one-cycle": trace(
            lambda o: lr_sched.OneCycleLR(o, max_lr=peak_lr, total_steps=total_steps), peak_lr
        ),
    }


class DeepMLP(nn.Module):
    """Plain MLP with optional normalization between linear layer and activation."""

    def __init__(self, n_in: int, width: int = 64, depth: int = 6, norm: str = "none") -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for _ in range(depth):
            layers.append(nn.Linear(d, width))
            if norm == "batch":
                layers.append(nn.BatchNorm1d(width))
            elif norm == "layer":
                layers.append(nn.LayerNorm(width))
            elif norm != "none":
                raise ValueError(f"unknown norm {norm!r}")
            layers.append(nn.ReLU())
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def weight_shrink_demo(
    optimizer_name: str, weight_decay: float, lr: float = 0.01, steps: int = 50
) -> float:
    """Final |w| when the loss gradient is zero, so only weight decay acts (starts at w = 1).

    Adam with L2 puts ``wd * w`` into the gradient, then divides by the running RMS of that same
    gradient, so the decay rate barely depends on ``wd``. AdamW decays the weight directly.
    """
    w = nn.Parameter(torch.ones(1))
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer_name]
    opt = cls([w], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        w.grad = torch.zeros_like(w)
        opt.step()
    return float(w.detach().abs())
