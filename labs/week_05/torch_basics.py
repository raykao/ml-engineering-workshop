"""PyTorch building blocks shared by the Day 23-25 labs."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def pick_device() -> torch.device:
    """The best available accelerator, else the CPU. This host has no GPU, so it returns cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LogisticNet(nn.Module):
    """Logistic regression as a one-neuron network. Outputs a *logit*, not a probability."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def fit_logistic_lbfgs(
    x: np.ndarray, y: np.ndarray, max_iter: int = 200, seed: int = 0
) -> LogisticNet:
    """Full-batch L-BFGS on binary cross-entropy: the optimizer scikit-learn also favours."""
    torch.manual_seed(seed)
    xt, yt = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    model = LogisticNet(xt.shape[1])
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe")
    loss_fn = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return model


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
