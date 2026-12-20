"""Regularization experiments and resumable training for Day 27."""

from __future__ import annotations

import os
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from labs.week_05.tabular import TabularData
from labs.week_05.train import evaluate, make_loader, seed_everything


class NoisyInput(nn.Module):
    """Data augmentation for tabular data: add Gaussian noise to the (standardized) inputs.

    Active in train mode only, like dropout.
    """

    def __init__(self, std: float) -> None:
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.std * torch.randn_like(x) if self.training and self.std > 0 else x


def build_model(n_in: int, hidden: tuple[int, ...], dropout: float, noise: float) -> nn.Module:
    layers: list[nn.Module] = [NoisyInput(noise)]
    width = n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = h
    layers.append(nn.Linear(width, 1))
    return _Squeeze(nn.Sequential(*layers))


class _Squeeze(nn.Module):
    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def small_train_set(d: TabularData, n: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A small random subset of the training months, so that a big network can overfit."""
    idx = np.random.default_rng(seed).choice(len(d.x_train), size=n, replace=False)
    return d.x_train[idx], d.y_train[idx]


@dataclass
class RunConfig:
    hidden: tuple[int, ...] = (256, 256)
    dropout: float = 0.0
    noise: float = 0.0
    weight_decay: float = 0.0
    lr: float = 1e-3
    batch_size: int = 128
    epochs: int = 60
    seed: int = 0


@dataclass
class RunResult:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_auc: list[float] = field(default_factory=list)
    completed_epochs: int = 0


def save_checkpoint(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: object | None,
    result: RunResult,
) -> None:
    """Write everything needed to continue *exactly*, atomically (write temp file, then rename)."""
    payload = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "result": asdict(result),
        "torch_rng": torch.get_rng_state(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path, model: nn.Module, opt: torch.optim.Optimizer, sched: object | None
) -> RunResult:
    payload = torch.load(path, weights_only=True)
    model.load_state_dict(payload["model"])
    opt.load_state_dict(payload["optimizer"])
    if sched is not None and payload["scheduler"] is not None:
        sched.load_state_dict(payload["scheduler"])
    torch.set_rng_state(payload["torch_rng"])
    return RunResult(**payload["result"])


def train_resumable(
    cfg: RunConfig,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ckpt_path: Path | None = None,
    stop_after: int | None = None,
    resume: bool = False,
    model_only: bool = False,
) -> tuple[nn.Module, RunResult]:
    """Train for ``cfg.epochs``; optionally checkpoint each epoch, stop early, or resume.

    Epoch ``e`` shuffles with a loader seeded by ``seed + e`` (so the data order never depends on
    history), and the global torch RNG (dropout, noise) is saved in the checkpoint. Together this
    makes a resumed run bit-identical to an uninterrupted one on the same machine. With
    ``model_only=True`` the resume restores just the weights (the common mistake): the optimizer
    moments, scheduler position and RNG state restart from scratch and the run diverges.
    """
    x_tr, y_tr, x_va, y_va = data
    seed_everything(cfg.seed)
    model = build_model(x_tr.shape[1], cfg.hidden, cfg.dropout, cfg.noise)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    result = RunResult()
    if resume and ckpt_path is not None and ckpt_path.exists():
        if model_only:
            payload = torch.load(ckpt_path, weights_only=True)
            model.load_state_dict(payload["model"])
            result = RunResult(**payload["result"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(result.completed_epochs):
                    sched.step()  # the best a weights-only resume can do for the schedule
        else:
            result = load_checkpoint(ckpt_path, model, opt, sched)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(result.completed_epochs, cfg.epochs):
        model.train()
        loader = make_loader(x_tr, y_tr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch)
        running, seen = 0.0, 0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        sched.step()
        val_loss, val_auc = evaluate(model, x_va, y_va)
        result.train_loss.append(running / seen)
        result.val_loss.append(val_loss)
        result.val_auc.append(val_auc)
        result.completed_epochs = epoch + 1
        if ckpt_path is not None:
            save_checkpoint(ckpt_path, model, opt, sched, result)
        if stop_after is not None and result.completed_epochs >= stop_after:
            break
    return model, result


def first_stop(val_loss: list[float], patience: int) -> int:
    """The epoch (0-based) where early stopping with ``patience`` would have kept the weights."""
    best, best_epoch, stale = float("inf"), 0, 0
    for epoch, value in enumerate(val_loss):
        if value < best - 1e-5:
            best, best_epoch, stale = value, epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best_epoch
