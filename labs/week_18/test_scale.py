import pytest

from labs.week_17.lora import lora_params_for_llama
from labs.week_18.scale import (
    QWEN3_8B,
    SMOLLM2_135M,
    ModelShape,
    activation_bytes,
    cost_usd,
    model_state_bytes,
    training_flops,
    training_hours,
    training_memory_gb,
)

TOY = ModelShape("toy", 1e9, 10, 1000, 1000, 0.0)


def test_full_finetune_is_16_bytes_per_param_and_zero_shards_it():
    s = model_state_bytes(TOY, "full")
    assert sum(s.values()) == pytest.approx(16e9)
    z1 = model_state_bytes(TOY, "full", zero_stage=1, n_gpus=4)
    assert (z1["weights"], z1["grads"], z1["optimizer"]) == (2e9, 2e9, 3e9)
    z3 = model_state_bytes(TOY, "full", zero_stage=3, n_gpus=4)
    assert sum(z3.values()) == pytest.approx(4e9)   # 16 bytes / 4 GPUs


def test_lora_and_qlora_states():
    lora = model_state_bytes(QWEN3_8B, "lora")
    qlora = model_state_bytes(QWEN3_8B, "qlora")
    assert lora["weights"] / 1e9 == pytest.approx(16.5, abs=0.2)
    assert qlora["weights"] / 1e9 == pytest.approx(6.2, abs=0.2)   # bf16 embeddings + head
    assert lora["optimizer"] == qlora["optimizer"] == pytest.approx(QWEN3_8B.lora_params * 12)


def test_lora_param_counts_match_day83_formula():
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert QWEN3_8B.lora_params == pytest.approx(
        lora_params_for_llama(4096, 12288, 36, 32, 8, r=16, targets=targets), rel=0.01)
    assert SMOLLM2_135M.lora_params == pytest.approx(
        lora_params_for_llama(576, 1536, 30, 9, 3, r=8, targets=targets), rel=0.01)


def test_activation_checkpointing_shrinks_activations():
    full = activation_bytes(TOY, seq_len=100, micro_batch=2, checkpointing=False)
    ckpt = activation_bytes(TOY, seq_len=100, micro_batch=2, checkpointing=True)
    assert full["activations"] == 10 * 34 * 100 * 2 * 1000
    assert ckpt["activations"] < full["activations"] / 3
    assert full["logits"] == 100 * 2 * 1000 * 8


def test_flops_hours_and_cost():
    assert training_flops(TOY, 1e6, "full", checkpointing=False) == 6e15
    assert training_flops(TOY, 1e6, "lora", checkpointing=True) == 6e15
    hours = training_hours(989e12 * 0.5 * 3600, "H100", mfu=0.5)
    assert hours == pytest.approx(1.0)
    assert cost_usd(2.0, 3.0, n_gpus=2, overhead_factor=1.0) == 12.0
    assert training_memory_gb(TOY)["total"] > 16
