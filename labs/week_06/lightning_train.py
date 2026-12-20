"""A config-driven, seeded, tracked PyTorch Lightning training run for the CI-runs MLP (Day 30).

    uv run python -m labs.week_06.lightning_train --config labs/week_06/configs/base.yaml \
        --set lr=0.003 --set hidden=[128,64]

Everything that changes the result lives in ``TrainConfig``; it is validated, saved with the run
and logged to MLflow, so any run can be reproduced from its config alone.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import lightning as L
import mlflow
import numpy as np
import torch
import yaml
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from labs.week_05.tabular import TabularData, make_tabular_data
from labs.week_05.train import MLP, TabularDataset

OUT = Path(__file__).resolve().parent / "output"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    hidden: tuple[int, ...] = (64, 32)
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 4
    engineered_features: bool = True
    experiment: str = "day-30-lightning"

    def __post_init__(self) -> None:
        if not 0 <= self.dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.lr <= 0 or self.batch_size < 1 or self.max_epochs < 1:
            raise ValueError("lr, batch_size and max_epochs must be positive")
        if not self.hidden or any(h < 1 for h in self.hidden):
            raise ValueError("hidden must be a non-empty list of positive widths")

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: list[str] | None = None) -> TrainConfig:
        """Defaults, then the YAML file, then ``key=value`` overrides. Unknown keys are errors."""
        raw: dict = {}
        if path is not None:
            raw = yaml.safe_load(Path(path).read_text()) or {}
        for item in overrides or []:
            key, _, value = item.partition("=")
            raw[key.strip()] = yaml.safe_load(value)  # YAML parsing gives ints, floats, bools, lists
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}; valid keys: {sorted(known)}")
        if "hidden" in raw:
            raw["hidden"] = tuple(raw["hidden"])
        return cls(**raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump({**asdict(self), "hidden": list(self.hidden)}, sort_keys=False)


class CIDataModule(L.LightningDataModule):
    """Owns data preparation and the three dataloaders, so the model code never touches files."""

    def __init__(self, cfg: TrainConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.data: TabularData | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.data is None:
            self.data = make_tabular_data(engineered=self.cfg.engineered_features)

    @property
    def n_features(self) -> int:
        assert self.data is not None
        return self.data.n_features

    def _loader(self, x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        gen = torch.Generator().manual_seed(self.cfg.seed)
        bs = self.cfg.batch_size if shuffle else 4096
        return DataLoader(TabularDataset(x, y), batch_size=bs, shuffle=shuffle, generator=gen)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.data.x_train, self.data.y_train, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.data.x_val, self.data.y_val, False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.data.x_test, self.data.y_test, False)


class LitClassifier(L.LightningModule):
    """The model plus its training logic: what Lightning removes is the loop, not the thinking."""

    def __init__(self, n_features: int, cfg: TrainConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = MLP(n_features, cfg.hidden, dropout=cfg.dropout)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self._val_probs: list[torch.Tensor] = []
        self._val_labels: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        self.log("val_loss", self.loss_fn(logits, y), on_epoch=True, batch_size=len(x))
        self._val_probs.append(torch.sigmoid(logits).detach())
        self._val_labels.append(y)

    def on_validation_epoch_end(self) -> None:
        p = torch.cat(self._val_probs).cpu().numpy()
        y = torch.cat(self._val_labels).cpu().numpy()
        self._val_probs.clear()
        self._val_labels.clear()
        if len(np.unique(y)) > 1:  # the sanity-check pass can see a single class
            self.log("val_auc", float(roc_auc_score(y, p)))

    def test_step(self, batch, batch_idx):
        x, y = batch
        p = torch.sigmoid(self(x))
        self._val_probs.append(p)
        self._val_labels.append(y)

    def on_test_epoch_end(self) -> None:
        p = torch.cat(self._val_probs).cpu().numpy()
        y = torch.cat(self._val_labels).cpu().numpy()
        self.log("test_auc", float(roc_auc_score(y, p)))

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.max_epochs)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


def run(cfg: TrainConfig, tracking_uri: str | None = None, out_dir: Path | None = None) -> dict:
    """Train, test once with the best checkpoint, and log everything to MLflow."""
    out_dir = out_dir or OUT / "lightning"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = tracking_uri or f"sqlite:///{OUT / 'mlflow.db'}"
    L.seed_everything(cfg.seed, workers=True)

    dm = CIDataModule(cfg)
    dm.setup()
    model = LitClassifier(dm.n_features, cfg)
    logger = MLFlowLogger(experiment_name=cfg.experiment, tracking_uri=tracking_uri, run_name=f"seed-{cfg.seed}")
    ckpt = ModelCheckpoint(dirpath=out_dir / f"ckpt-{logger.run_id[:8]}", monitor="val_loss", mode="min",
                           save_top_k=1, filename="best")
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=cfg.max_epochs,
        callbacks=[EarlyStopping("val_loss", patience=cfg.patience), ckpt, LearningRateMonitor("epoch")],
        logger=logger,
        deterministic=True,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=10,
        default_root_dir=out_dir,
    )
    logger.log_hyperparams(asdict(cfg))
    trainer.fit(model, datamodule=dm)
    test = trainer.test(model, datamodule=dm, ckpt_path=ckpt.best_model_path, verbose=False)[0]

    config_path = out_dir / f"config-{logger.run_id[:8]}.yaml"
    config_path.write_text(cfg.to_yaml())
    with mlflow.start_run(run_id=logger.run_id):  # attach the resolved config and best weights to the run
        mlflow.log_artifact(str(config_path), artifact_path="config")
        mlflow.log_artifact(ckpt.best_model_path, artifact_path="checkpoint")
    return {
        "run_id": logger.run_id,
        "best_val_loss": float(ckpt.best_model_score),
        "test_auc": test["test_auc"],
        "epochs_run": trainer.current_epoch,
        "best_checkpoint": ckpt.best_model_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML file; defaults are used if omitted")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    cfg = TrainConfig.load(args.config, args.set)
    print("resolved config:\n" + cfg.to_yaml())
    print(json.dumps(run(cfg, args.tracking_uri), indent=2))


if __name__ == "__main__":
    main()
