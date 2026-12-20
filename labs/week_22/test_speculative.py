import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from labs.week_22.speculative import greedy_generate, speculative_generate


def _tiny(seed: int, layers: int) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def models():
    return _tiny(0, 3), _tiny(1, 1)  # target, draft


PROMPT = [3, 14, 15, 9, 26, 5]


def test_greedy_matches_hf_generate(models):
    target, _ = models
    ours, stats = greedy_generate(target, PROMPT, 20)
    hf = target.generate(torch.tensor([PROMPT]), max_new_tokens=20, do_sample=False)
    assert ours == hf[0, len(PROMPT) :].tolist()
    assert stats.target_calls == 20


@pytest.mark.parametrize("k", [1, 3, 5])
def test_speculative_output_equals_target_greedy(models, k):
    target, draft = models
    ref, _ = greedy_generate(target, PROMPT, 25)
    out, stats = speculative_generate(target, draft, PROMPT, 25, k=k)
    assert out == ref
    assert stats.new_tokens == 25
    assert stats.target_calls <= 25


def test_perfect_draft_accepts_everything(models):
    target, _ = models
    out, stats = speculative_generate(target, target, PROMPT, 20, k=4)
    assert out == greedy_generate(target, PROMPT, 20)[0]
    assert stats.acceptance_rate == 1.0
    assert stats.target_calls == 4  # 5 tokens per verification pass


def test_stops_at_eos(models):
    target, draft = models
    ref, _ = greedy_generate(target, PROMPT, 25)
    eos = ref[7]
    first = ref.index(eos)
    out, _ = speculative_generate(target, draft, PROMPT, 25, k=4, eos_token_id=eos)
    assert out == ref[: first + 1]
