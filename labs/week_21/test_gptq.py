import pytest
import torch

from labs.week_21.gptq import HessianCollector, gptq_quantize_model, gptq_quantize_weight
from labs.week_21.rtn import fake_quantize_weight


def _correlated_inputs(n: int, d: int) -> torch.Tensor:
    torch.manual_seed(0)
    mix = torch.randn(d, d) / d**0.5 + torch.eye(d)
    return torch.randn(n, d) @ mix * torch.linspace(0.2, 3.0, d)  # correlated, uneven scales


def test_gptq_beats_rtn_on_output_error():
    x = _correlated_inputs(2048, 128)
    w = torch.randn(64, 128)
    lin = torch.nn.Linear(128, 64, bias=False)
    collector = HessianCollector(lin)
    lin(x)
    collector.remove()
    assert torch.allclose(collector.h, 2 * x.T @ x / x.shape[0], rtol=1e-4, atol=1e-3)

    q_gptq = gptq_quantize_weight(w, collector.h, bits=4, group_size=32, block_size=64)
    q_rtn = fake_quantize_weight(w, bits=4, group_size=32)
    out_err = lambda q: ((x @ (w - q).T) ** 2).mean().item()
    assert out_err(q_gptq) < 0.8 * out_err(q_rtn)
    # GPTQ trades a *larger* weight error for a smaller output error.
    assert (w - q_gptq).norm() > (w - q_rtn).norm()


def test_gptq_output_is_on_a_symmetric_int4_grid_per_group():
    x = _correlated_inputs(512, 64)
    w = torch.randn(16, 64)
    q = gptq_quantize_weight(w, 2 * x.T @ x / 512, bits=4, group_size=32, block_size=32)
    for group in q.reshape(16, 2, 32).reshape(-1, 32):
        scale = group.abs().max() / 7
        codes = group / scale
        assert torch.allclose(codes, codes.round(), atol=1e-4)
        assert codes.abs().max() <= 7 + 1e-4


def test_gptq_rejects_bad_group_size():
    with pytest.raises(ValueError):
        gptq_quantize_weight(torch.randn(4, 96), torch.eye(96), group_size=64)


def test_gptq_quantize_model_runs_on_tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    head = model.lm_head.weight.clone()
    stats = gptq_quantize_model(model, [torch.randint(0, 97, (2, 16))], bits=4, group_size=32)
    assert stats["layers"] == 2 * 7
    assert torch.equal(model.lm_head.weight, head)
