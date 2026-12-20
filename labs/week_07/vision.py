"""FashionMNIST helpers, a small CNN and a parameter-matched MLP (Days 31 and 35)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]  # fmt: skip
DATA_DIR = Path.home() / ".cache" / "ml-engineering-workshop" / "torchvision"
MEAN, STD = 0.2860, 0.3530  # FashionMNIST training-set pixel statistics


@dataclass
class ImageData:
    x_train: torch.Tensor  # (N, 1, 28, 28) float32, standardised
    y_train: torch.Tensor  # (N,) int64
    x_test: torch.Tensor
    y_test: torch.Tensor


def load_fashion(n_train: int = 12_000, n_test: int = 2_000, seed: int = 0) -> ImageData:
    """Download once (cached under ``~/.cache``) and return a random subset, standardised."""
    from torchvision import datasets

    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)
    rng = np.random.default_rng(seed)
    tr = rng.choice(len(train), size=n_train, replace=False)
    te = rng.choice(len(test), size=n_test, replace=False)

    def prep(ds, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = ds.data[idx].float().div(255.0).unsqueeze(1)
        return (x - MEAN) / STD, ds.targets[idx].long()

    x_tr, y_tr = prep(train, tr)
    x_te, y_te = prep(test, te)
    return ImageData(x_tr, y_tr, x_te, y_te)


class SmallCNN(nn.Module):
    """Two conv blocks and a small classifier: about 106 thousand parameters."""

    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 28 -> 14
        return F.max_pool2d(F.relu(self.conv2(x)), 2)  # 14 -> 7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return self.fc2(F.relu(self.fc1(h)))


class FlatMLP(nn.Module):
    """Flatten the image and use fully connected layers: about 109 thousand parameters."""

    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, n_classes),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def conv_output_size(n: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Spatial output size of a convolution or pooling layer: floor((n + 2p - d(k-1) - 1) / s) + 1."""
    return (n + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def receptive_field(layers: list[tuple[int, int]]) -> int:
    """Receptive field (in input pixels) of one output unit, for ``(kernel, stride)`` layers in order."""
    rf, jump = 1, 1
    for kernel, stride in layers:
        rf += (kernel - 1) * jump
        jump *= stride
    return rf


def random_shift(x: torch.Tensor, max_shift: int, generator: torch.Generator) -> torch.Tensor:
    """Shift each image by a random (dx, dy) in [-max_shift, max_shift], filling with background."""
    out = torch.full_like(x, float((0 - MEAN) / STD))
    n = x.shape[0]
    dx = torch.randint(-max_shift, max_shift + 1, (n,), generator=generator)
    dy = torch.randint(-max_shift, max_shift + 1, (n,), generator=generator)
    for i in range(n):
        out[i] = shift_images(x[i : i + 1], int(dx[i]), int(dy[i]))[0]
    return out


def shift_images(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Translate images by (dx, dy) pixels, filling the uncovered border with background."""
    bg = float((0 - MEAN) / STD)
    out = torch.full_like(x, bg)
    h, w = x.shape[-2:]
    src_y = slice(max(0, -dy), min(h, h - dy))
    dst_y = slice(max(0, dy), min(h, h + dy))
    src_x = slice(max(0, -dx), min(w, w - dx))
    dst_x = slice(max(0, dx), min(w, w + dx))
    out[..., dst_y, dst_x] = x[..., src_y, src_x]
    return out


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    test_acc: list[float] = field(default_factory=list)
    seconds: float = 0.0


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i : i + batch_size]) for i in range(0, len(x), batch_size)])


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float((predict_logits(model, x).argmax(1) == y).float().mean())


def train_classifier(
    model: nn.Module,
    data: ImageData,
    epochs: int = 4,
    lr: float = 2e-3,
    batch_size: int = 128,
    seed: int = 0,
    max_shift: int = 0,
) -> History:
    """Train with AdamW and a one-cycle schedule. ``max_shift > 0`` augments with random translations."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(data.x_train) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    hist = History()
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(data.x_train), generator=gen)
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = data.x_train[idx], data.y_train[idx]
            if max_shift:
                xb = random_shift(xb, max_shift, gen)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        hist.train_loss.append(total / len(perm))
        hist.test_acc.append(accuracy(model, data.x_test, data.y_test))
    hist.seconds = time.perf_counter() - start
    return hist
