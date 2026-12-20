"""Tests for Days 26-30: optimization, checkpointing, memory math, HPO and the Lightning trainer."""

import mlflow
import pytest
import torch
from mlflow import MlflowClient
from torch import nn

from labs.week_05.tabular import make_tabular_data
from labs.week_06.hpo import run_hpo
from labs.week_06.lightning_train import TrainConfig, run
from labs.week_06.optim_tools import (
    DeepMLP,
    activation_std_by_depth,
    schedule_curves,
    suggest_lr,
    weight_shrink_demo,
)
from labs.week_06.reg_tools import RunConfig, small_train_set, train_resumable
from labs.week_06.vram import (
    bytes_per_param,
    measure_state_bytes_per_param,
    sharded_per_gpu,
    training_memory,
)


@pytest.fixture(scope="module")
def data():
    return make_tabular_data(engineered=True)


def test_he_init_keeps_relu_signal_alive_and_tiny_init_kills_it():
    he = activation_std_by_depth("he", nn.ReLU, depth=30)
    tiny = activation_std_by_depth("tiny", nn.ReLU, depth=30)
    assert 0.3 < he[-1] < 3.0
    assert tiny[-1] < 1e-20


def test_schedule_shapes():
    curves = schedule_curves(200, peak_lr=0.1)
    assert curves["cosine"][-1] < 0.01 * 0.1
    assert curves["one-cycle"][0] < 0.1 * 0.2
    assert max(curves["one-cycle"]) == pytest.approx(0.1, rel=0.05)
    assert curves["warmup + cosine"][0] < 0.1 * 0.2
    assert all(c == pytest.approx(0.1) for c in curves["constant"])


def test_suggest_lr_picks_the_steepest_descent_not_the_minimum():
    lrs = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    losses = [1.0, 0.95, 0.6, 0.2, 5.0]
    assert suggest_lr(lrs, losses) == 1e-2


def test_adam_l2_decay_ignores_wd_but_adamw_does_not():
    assert weight_shrink_demo("adam", 0.1) == pytest.approx(weight_shrink_demo("adam", 1.0), abs=1e-3)
    assert weight_shrink_demo("adamw", 1.0) < weight_shrink_demo("adamw", 0.1) - 0.1


@pytest.mark.parametrize("norm", ["none", "batch", "layer"])
def test_deep_mlp_norm_options_run(norm):
    out = DeepMLP(8, width=16, depth=3, norm=norm)(torch.randn(4, 8))
    assert out.shape == (4,)


def test_resumed_run_is_bit_exact_but_weights_only_resume_diverges(data, tmp_path):
    x, y = small_train_set(data, n=300)
    split = (x, y, data.x_val[:500], data.y_val[:500])
    cfg = RunConfig(hidden=(16,), dropout=0.3, noise=0.1, epochs=6, weight_decay=0.01)
    full_model, full = train_resumable(cfg, split)

    ckpt = tmp_path / "ckpt.pt"
    train_resumable(cfg, split, ckpt, stop_after=3)
    stopped = tmp_path / "stopped.pt"
    stopped.write_bytes(ckpt.read_bytes())
    resumed_model, resumed = train_resumable(cfg, split, ckpt, resume=True)
    assert resumed.completed_epochs == 6
    assert resumed.val_loss == full.val_loss
    for a, b in zip(full_model.parameters(), resumed_model.parameters(), strict=True):
        assert torch.equal(a, b)

    _, weak = train_resumable(cfg, split, stopped, resume=True, model_only=True)
    assert weak.val_loss != full.val_loss


def test_memory_rules_of_thumb():
    assert bytes_per_param("fp32", "adam") == 16
    assert bytes_per_param("mixed", "adam") == 16
    assert bytes_per_param("bf16", "adam") == 8
    mem = training_memory(7e9, "mixed", "adam")
    assert mem.model_states == pytest.approx(112)
    assert sharded_per_gpu(mem, 8, stage=3) == pytest.approx(14)
    assert sharded_per_gpu(mem, 8, stage=1) > sharded_per_gpu(mem, 8, stage=3)


def test_measured_adam_state_matches_the_calculator():
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 1))
    measured = measure_state_bytes_per_param(model, torch.optim.Adam, 64)
    assert measured["total"] == pytest.approx(16)


def test_hpo_creates_one_parent_and_nested_trial_runs(data, tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    small = type(data)(**{**data.__dict__, "x_train": data.x_train[:1500], "y_train": data.y_train[:1500]})
    result = run_hpo(small, n_trials=3, epochs=2, tracking_uri=uri, experiment="t")
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("t")
    runs = client.search_runs([exp.experiment_id])
    nested = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == result.parent_run_id]
    assert len(nested) == 3
    assert result.n_complete + result.n_pruned == 3
    mlflow.set_tracking_uri(None)


def test_config_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ValueError, match="unknown config keys"):
        TrainConfig.load(None, ["learning_rate=0.1"])
    with pytest.raises(ValueError, match="dropout"):
        TrainConfig.load(None, ["dropout=1.5"])
    assert TrainConfig.load(None, ["hidden=[8, 4]", "lr=0.01"]).hidden == (8, 4)


def test_lightning_runs_are_reproducible_per_seed(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    smoke = TrainConfig.load("labs/week_06/configs/smoke.yaml")
    a = run(smoke, uri, tmp_path / "a")
    b = run(smoke, uri, tmp_path / "b")
    c = run(TrainConfig.load("labs/week_06/configs/smoke.yaml", ["seed=1"]), uri, tmp_path / "c")
    assert a["best_val_loss"] == b["best_val_loss"]
    assert a["best_val_loss"] != c["best_val_loss"]
