import math

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from labs.week_21.llm_evals import choice_logprobs, perplexity
from labs.week_21.rtn import fake_quantize_weight, quantize_linear_layers


@pytest.fixture(scope="module")
def tiny_llama():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("symmetric", [True, False])
def test_rtn_uses_at_most_2_pow_bits_levels_per_group(symmetric):
    w = torch.randn(8, 64)
    w_hat = fake_quantize_weight(w, bits=4, group_size=16, symmetric=symmetric)
    for group in w_hat.reshape(8, 4, 16).reshape(-1, 16):
        assert len(torch.unique(group)) <= 16


def test_more_bits_and_smaller_groups_reduce_error():
    torch.manual_seed(1)
    w = torch.randn(32, 256) * torch.logspace(-2, 0, 32).unsqueeze(
        1
    )  # rows with very different scales
    err = lambda **kw: (w - fake_quantize_weight(w, **kw)).norm().item()
    assert err(bits=8) < err(bits=4)
    assert err(bits=4, group_size=32) < err(bits=4, group_size=128) < err(bits=4)


def test_group_size_must_divide_in_features():
    with pytest.raises(ValueError):
        fake_quantize_weight(torch.randn(4, 576), bits=4, group_size=128)


def test_quantize_linear_layers_skips_head_and_reports_bpw(tiny_llama):
    model = tiny_llama
    before_head = model.lm_head.weight.clone()
    stats = quantize_linear_layers(model, bits=4, group_size=32)
    n_linear = sum(isinstance(m, nn.Linear) for m in model.modules()) - 1  # minus lm_head
    assert stats["layers"] == n_linear
    assert stats["bits_per_weight"] == pytest.approx(4 + 16 / 32)
    assert torch.equal(model.lm_head.weight, before_head)
    q = model.model.layers[0].mlp.down_proj.weight
    assert len(torch.unique(q[0, :32])) <= 15  # symmetric INT4: codes -7..7


def test_perplexity_matches_cross_entropy(tiny_llama):
    torch.manual_seed(2)
    ids = torch.randint(0, 97, (64,))
    ppl = perplexity(tiny_llama, ids, ctx=32, batch_size=1)
    with torch.no_grad():
        windows = ids.view(2, 32)
        logits = tiny_llama(windows).logits[:, :-1]
        ce = nn.functional.cross_entropy(logits.reshape(-1, 97), windows[:, 1:].reshape(-1))
    assert ppl == pytest.approx(math.exp(ce.item()), rel=1e-4)


def test_choice_logprobs_padding_does_not_change_scores(tiny_llama):
    prompt, choices = [5, 6, 7], [[8], [9, 10, 11]]
    batched = choice_logprobs(tiny_llama, prompt, choices)
    alone = [choice_logprobs(tiny_llama, prompt, [c])[0] for c in choices]
    assert batched == pytest.approx(alone, abs=1e-4)
