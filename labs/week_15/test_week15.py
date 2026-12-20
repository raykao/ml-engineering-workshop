import math

import pytest
import torch
import torch.nn.functional as F

from labs.week_14.gpt import GPT, GPTConfig
from labs.week_15.kv_cache import (
    KVCache,
    decode_intensity,
    forward_with_cache,
    generate_cached,
    kv_cache_bytes,
)
from labs.week_15.llm import moe_param_counts
from labs.week_15.moe import MoE, load_balancing_loss
from labs.week_15.papers import llama_params, ranking_pairs, swiglu_hidden, training_flops
from labs.week_15.training_pipeline import (
    IGNORE,
    causal_lm_loss,
    dpo_loss,
    reward_model_loss,
    sequence_logprob,
    sft_example,
)

TINY = GPTConfig(vocab_size=23, block_size=32, n_layer=2, n_head=4, d_model=32)


@pytest.fixture
def tiny_gpt():
    torch.manual_seed(0)
    return GPT(TINY).eval()


# ---------------------------------------------------------------------- KV cache


def test_cached_greedy_generation_matches_uncached(tiny_gpt):
    prompt = torch.randint(TINY.vocab_size, (3, 5))
    slow = tiny_gpt.generate(prompt, 20, temperature=0)
    assert torch.equal(generate_cached(tiny_gpt, prompt, 20, temperature=0), slow)


def test_cached_sampling_matches_uncached_with_same_seed(tiny_gpt):
    prompt = torch.randint(TINY.vocab_size, (2, 4))
    a = tiny_gpt.generate(prompt, 15, temperature=0.9, top_k=8,
                          generator=torch.Generator().manual_seed(7))
    b = generate_cached(tiny_gpt, prompt, 15, temperature=0.9, top_k=8,
                        generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


@pytest.mark.parametrize("chunks", [[20], [12, 8], [1] * 20, [5, 1, 1, 13]])
def test_chunked_prefill_and_decode_reproduce_full_forward(tiny_gpt, chunks):
    x = torch.randint(TINY.vocab_size, (2, sum(chunks)))
    with torch.no_grad():
        full, _ = tiny_gpt(x)
    cache, parts, start = KVCache.for_model(tiny_gpt, 2, sum(chunks)), [], 0
    for n in chunks:
        parts.append(forward_with_cache(tiny_gpt, x[:, start:start + n], cache))
        start += n
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)
    assert cache.length == sum(chunks)


def test_cache_refuses_to_overflow(tiny_gpt):
    cache = KVCache.for_model(tiny_gpt, 1, 4)
    forward_with_cache(tiny_gpt, torch.zeros(1, 4, dtype=torch.long), cache)
    with pytest.raises(ValueError, match="cache full"):
        forward_with_cache(tiny_gpt, torch.zeros(1, 1, dtype=torch.long), cache)


def test_kv_memory_formula_matches_allocation(tiny_gpt):
    cache = KVCache.for_model(tiny_gpt, batch=3, max_len=32)
    assert cache.nbytes() == kv_cache_bytes(2, 4, 8, 32, batch=3, bytes_per_elem=4)


def test_kv_memory_for_llama3_8b():
    assert kv_cache_bytes(32, 8, 128, 1) == 128 * 1024          # 128 KiB per token in bf16
    assert kv_cache_bytes(32, 32, 128, 1000) == 4 * kv_cache_bytes(32, 8, 128, 1000)  # MHA vs GQA


def test_decode_intensity_grows_with_batch_and_is_capped_by_kv():
    assert decode_intensity(1e9, 1) == pytest.approx(1.0)       # bf16, batch 1: 1 FLOP/byte
    assert decode_intensity(1e9, 64) == pytest.approx(64.0)
    capped = [decode_intensity(1e9, b, kv_bytes_per_seq=1e8, attn_flops_per_seq=1e8)
              for b in (1, 64, 4096)]
    assert capped[0] < capped[1] < capped[2] < (2e9 + 1e8) / 1e8


# ---------------------------------------------------------------------- mixture of experts


def test_moe_routes_each_token_to_k_experts_with_normalised_weights():
    torch.manual_seed(0)
    moe = MoE(d_model=16, d_hidden=32, num_experts=6, k=2)
    x = torch.randn(4, 5, 16)
    idx, w, _ = moe.route(x.reshape(-1, 16))
    assert idx.shape == (20, 2) and (idx[:, 0] != idx[:, 1]).all()
    torch.testing.assert_close(w.sum(-1), torch.ones(20))
    assert moe(x).shape == x.shape
    assert int(moe.last_counts.sum()) == 20 * 2


def test_moe_with_one_expert_is_that_expert():
    torch.manual_seed(0)
    moe = MoE(d_model=8, d_hidden=16, num_experts=1, k=1)
    x = torch.randn(10, 8)
    torch.testing.assert_close(moe(x), moe.experts[0](x))


def test_moe_router_gets_gradient():
    torch.manual_seed(0)
    moe = MoE(d_model=8, d_hidden=16, num_experts=4, k=2)
    moe(torch.randn(32, 8)).pow(2).mean().backward()
    assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum() > 0


def test_load_balancing_loss_bounds():
    e, n = 4, 400
    uniform_probs = torch.full((n, e), 1 / e)
    spread = torch.arange(n).remainder(e)[:, None]
    assert load_balancing_loss(uniform_probs, spread, e).item() == pytest.approx(1.0)
    collapsed = torch.zeros(n, e)
    collapsed[:, 0] = 1.0
    assert load_balancing_loss(collapsed, torch.zeros(n, 1, dtype=torch.long), e).item() == pytest.approx(e)


def test_moe_param_counts():
    torch.manual_seed(0)
    moe = MoE(d_model=8, d_hidden=16, num_experts=8, k=2)
    total, active = moe.total_and_active_params()
    per_expert = 8 * 16 + 16 + 16 * 8 + 8
    assert total == 8 * 8 + 8 * per_expert            # router (d x E, no bias) + experts
    assert active == total - 6 * per_expert


def test_moe_param_counts_on_a_transformers_moe_model():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(vocab_size=100, hidden_size=32, intermediate_size=64,
                         moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, num_experts=8, num_experts_per_tok=2)
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg)
    c = moe_param_counts(model, 8, 2)
    assert c["expert"] == 2 * 8 * 3 * 32 * 16          # layers x experts x (gate, up, down)
    assert c["active"] == c["total"] - c["expert"] * 6 // 8
    assert c["active_excl_embedding"] == c["active"] - 100 * 32


# ---------------------------------------------------------------------- training pipeline losses


def test_sft_example_masks_the_prompt():
    ids, labels = sft_example([5, 6, 7], [8, 9])
    assert ids.tolist() == [5, 6, 7, 8, 9]
    assert labels.tolist() == [IGNORE, IGNORE, IGNORE, 8, 9]


def test_causal_lm_loss_scores_only_unmasked_next_tokens():
    torch.manual_seed(0)
    logits = torch.randn(1, 5, 11)
    _, labels = sft_example([1, 2, 3], [4, 5])
    expected = F.cross_entropy(logits[0, 2:4], torch.tensor([4, 5]))
    torch.testing.assert_close(causal_lm_loss(logits, labels[None]), expected)


def test_sequence_logprob_is_sum_of_token_logprobs():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 7)
    labels = torch.tensor([[IGNORE, 3, 1, 6], [IGNORE, IGNORE, 2, 0]])
    lp = logits.log_softmax(-1)
    expected = torch.stack([lp[0, 0, 3] + lp[0, 1, 1] + lp[0, 2, 6], lp[1, 1, 2] + lp[1, 2, 0]])
    torch.testing.assert_close(sequence_logprob(logits, labels), expected)


def test_preference_losses():
    assert reward_model_loss(torch.tensor([1.0]), torch.tensor([1.0])).item() == pytest.approx(math.log(2))
    assert reward_model_loss(torch.tensor([5.0]), torch.tensor([0.0])) < 0.01
    lp = torch.tensor([-12.0, -30.0])
    loss, margin = dpo_loss(lp, lp - 1, lp, lp - 1)
    assert loss.item() == pytest.approx(math.log(2)) and torch.equal(margin, torch.zeros(2))


def test_dpo_gradient_raises_chosen_and_lowers_rejected():
    chosen, rejected = torch.tensor([-10.0], requires_grad=True), torch.tensor([-10.0], requires_grad=True)
    loss, _ = dpo_loss(chosen, rejected, torch.tensor([-10.0]), torch.tensor([-10.0]), beta=0.5)
    loss.backward()
    assert chosen.grad.item() < 0 < rejected.grad.item()      # descent raises chosen, lowers rejected


# ---------------------------------------------------------------------- paper numbers


@pytest.mark.parametrize("d, ffn", [(4096, 11008), (5120, 13824), (6656, 17920), (8192, 22016)])
def test_llama1_ffn_widths(d, ffn):
    assert swiglu_hidden(d) == ffn


@pytest.mark.parametrize("tied, kv", [(False, 4), (True, 2), (False, 1)])
def test_llama_param_formula_matches_transformers(tied, kv):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(hidden_size=64, intermediate_size=172, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=kv, vocab_size=101,
                      tie_word_embeddings=tied)
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
    assert sum(p.numel() for p in model.parameters()) == llama_params(64, 3, 172, 4, kv, 101, tied)


def test_llama3_405b_compute_matches_paper():
    n = llama_params(16384, 126, 53248, 128, 8, 128256)
    assert 405e9 < n < 406e9
    assert training_flops(n, 15.6e12) == pytest.approx(3.8e25, rel=0.01)
    assert ranking_pairs(9) == 36


# ---------------------------------------------------------------------- Hugging Face (needs the model)


@pytest.fixture(scope="module")
def smol():
    from labs.week_15.llm import load

    try:
        return load()
    except Exception as e:  # noqa: BLE001 -- offline and not cached
        pytest.skip(f"SmolLM2 not available: {type(e).__name__}")


def test_hand_written_greedy_loop_matches_generate(smol):
    from labs.week_15.llm import chat_inputs, greedy_by_hand

    tok, model = smol
    enc = chat_inputs(tok, [{"role": "user", "content": "Name a colour."}])
    with torch.no_grad():
        ref = model.generate(**enc, max_new_tokens=8, do_sample=False)
    assert torch.equal(greedy_by_hand(model, enc["input_ids"], 8, tok.eos_token_id), ref)


def test_chat_template_prefix_and_default_system_prompt(smol):
    tok, _ = smol
    msgs = [{"role": "user", "content": "Hi"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert text.startswith("<|im_start|>system\n") and text.endswith("<|im_start|>assistant\n")
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False)
    f = tok.apply_chat_template(msgs + [{"role": "assistant", "content": "Hello!"}], return_dict=False)
    assert f[: len(p)] == p


def test_dynamic_cache_size_matches_formula(smol):
    tok, model = smol
    c = model.config
    ids = tok("one two three four five six seven", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).cache
    actual = sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)
    hd = c.hidden_size // c.num_attention_heads
    assert actual == kv_cache_bytes(c.num_hidden_layers, c.num_key_value_heads, hd, ids.shape[1], 1, 4)


def test_sft_loss_matches_transformers_labels_loss(smol):
    tok, model = smol
    ids, labels = sft_example(tok("Question: 2+2?")["input_ids"], tok(" Answer: 4")["input_ids"])
    with torch.no_grad():
        out = model(input_ids=ids[None], labels=labels[None])
    torch.testing.assert_close(causal_lm_loss(out.logits, labels[None]), out.loss, atol=1e-5, rtol=1e-5)
