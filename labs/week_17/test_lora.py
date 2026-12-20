"""Tests for the from-scratch LoRA layer and NF4 quantization (Day 83)."""

import numpy as np
import pytest
import torch
from torch import nn

from labs.week_17.lora import (
    LoRALinear,
    apply_lora,
    count_trainable,
    dequantize_blockwise,
    int4_levels,
    lora_param_count,
    lora_params_for_llama,
    nf4_levels,
    qlora_bits_per_param,
    quantize_blockwise,
)


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        return self.out(torch.relu(self.v_proj(torch.relu(self.q_proj(x)))))


def test_lora_starts_as_identity_update_and_counts_params():
    torch.manual_seed(0)
    base = nn.Linear(32, 64)
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 32)
    assert torch.allclose(layer(x), base(x))              # B = 0 at init
    assert lora_param_count(32, 64, 4) == 4 * (32 + 64)
    trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    assert trainable == lora_param_count(32, 64, 4)


def test_merge_matches_adapter_forward():
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(32, 64), r=4, alpha=8)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(5, 32)
    assert torch.allclose(layer(x), layer.merged()(x), atol=1e-5)


def test_parity_with_peft():
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    ref = TinyBlock()
    mine = TinyBlock()
    mine.load_state_dict(ref.state_dict())
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0)
    peft_model = peft.get_peft_model(ref, cfg)
    apply_lora(mine, ["q_proj", "v_proj"], r=4, alpha=8)
    # Give PEFT's B a non-zero value and copy PEFT's A and B into our layers.
    for name in ("q_proj", "v_proj"):
        p_layer = getattr(peft_model.base_model.model, name)
        nn.init.normal_(p_layer.lora_B["default"].weight)
        m_layer = getattr(mine, name)
        m_layer.lora_A.data.copy_(p_layer.lora_A["default"].weight)
        m_layer.lora_B.data.copy_(p_layer.lora_B["default"].weight)
    x = torch.randn(7, 16)
    assert torch.allclose(peft_model(x), mine(x), atol=1e-6)
    assert count_trainable(mine)[0] == peft_model.get_nb_trainable_parameters()[0]


def test_lora_count_for_smollm2_matches_peft_report():
    # SmolLM2-135M: hidden 576, MLP 1536, 30 layers, 9 query heads, 3 key/value heads.
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert lora_params_for_llama(576, 1536, 30, 9, 3, r=8, targets=targets) == 2_442_240


def test_nf4_levels_match_bitsandbytes_table():
    table = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
             -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
             0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
             0.7229568362236023, 1.0]
    assert np.allclose(nf4_levels(), table, atol=1e-6)


def test_nf4_beats_uniform_int4_on_normal_weights():
    w = np.random.default_rng(0).normal(0, 0.02, size=(128, 128))
    errs = {}
    for name, levels in (("nf4", nf4_levels()), ("int4", int4_levels())):
        codes, scales = quantize_blockwise(w, levels, block=64)
        assert codes.max() < 16
        errs[name] = np.sqrt(np.mean((w - dequantize_blockwise(codes, scales, levels, w.shape)) ** 2))
    assert errs["nf4"] < errs["int4"]


def test_double_quantization_saving():
    assert qlora_bits_per_param(double_quant=False) == 4.5
    assert abs(qlora_bits_per_param(double_quant=True) - 4.127) < 1e-3
