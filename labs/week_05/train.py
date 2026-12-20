"""A reusable PyTorch training loop for tabular binary classification (Days 24-30)."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularDataset(Dataset):
    """Wraps float32 feature and label arrays. ``__getitem__`` returns one (x, y) example."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        if len(x) != len(y):
            raise ValueError(f"x has {len(x)} rows but y has {len(y)}")
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[i], self.y[i]


def make_loader(
    x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0
) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)  # own generator: shuffling order is reproducible
    return DataLoader(TabularDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=gen)


class MLP(nn.Module):
    """Fully connected network that outputs one logit per example."""

    def __init__(
        self,
        n_in: int,
        hidden: tuple[int, ...] = (64, 32),
        activation: type[nn.Module] = nn.ReLU,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden:
            layers += [nn.Linear(width, h), activation()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_auc: list[float] = field(default_factory=list)
    seconds: float = 0.0
    best_epoch: int = -1


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    xt = torch.as_tensor(x, dtype=torch.float32)
    logits = torch.cat([model(xt[i : i + batch_size]) for i in range(0, len(xt), batch_size)])
    return torch.sigmoid(logits).numpy()


@torch.no_grad()
def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (binary cross-entropy, ROC-AUC) on arrays."""
    p = np.clip(predict_proba(model, x), 1e-7, 1 - 1e-7)
    bce = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    return bce, float(roc_auc_score(y, p))


def fit(
    model: nn.Module,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer] | None = None,
    scheduler_factory: Callable[[torch.optim.Optimizer, int], object] | None = None,
    seed: int = 0,
    patience: int | None = None,
    verbose: bool = False,
) -> History:
    """Train ``model`` with mini-batches. ``data`` is (x_train, y_train, x_val, y_val).

    Each epoch: shuffle, loop over mini-batches doing forward -> loss -> zero_grad -> backward
    -> step, then evaluate on the validation arrays. With ``patience`` set, stop when validation
    loss has not improved for that many epochs and restore the best weights (early stopping).
    """
    x_tr, y_tr, x_va, y_va = data
    seed_everything(seed)
    loader = make_loader(x_tr, y_tr, batch_size, shuffle=True, seed=seed)
    opt = optimizer_factory(model) if optimizer_factory else torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = scheduler_factory(opt, len(loader)) if scheduler_factory else None
    loss_fn = nn.BCEWithLogitsLoss()
    hist = History()
    best_loss, best_state, stale = float("inf"), None, 0
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if scheduler is not None:
                scheduler.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        val_loss, val_auc = evaluate(model, x_va, y_va)
        hist.train_loss.append(running / seen)
        hist.val_loss.append(val_loss)
        hist.val_auc.append(val_auc)
        if verbose:
            print(f"epoch {epoch + 1:>3}  train {running / seen:.4f}  val {val_loss:.4f}  "
                  f"auc {val_auc:.4f}")
        if val_loss < best_loss - 1e-5:
            best_loss, stale, hist.best_epoch = val_loss, 0, epoch
            best_state = copy.deepcopy(model.state_dict()) if patience else None
        else:
            stale += 1
            if patience and stale >= patience:
                break
    if patience and best_state is not None:
        model.load_state_dict(best_state)
    hist.seconds = time.perf_counter() - start
    return hist
