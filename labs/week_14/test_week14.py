import math

import pytest
import torch

from labs.week_14.gpt import GPT, GPTConfig, load_checkpoint, save_checkpoint
from labs.week_14.sampling import (
    distinct_n,
    entropy,
    sample_next_token,
    top_k_filter,
    top_p_filter,
)
from labs.week_14.scaling import (
    REFERENCE_RUNS,
    chinchilla_optimal,
    parametric_optimum,
    training_flops,
)
from labs.week_14.train import TrainConfig, lr_at

TINY = GPTConfig(vocab_size=17, block_size=16, n_layer=2, n_head=2, d_model=32)


# ---------------------------------------------------------------------- the model


def test_initial_loss_is_close_to_uniform():
    torch.manual_seed(0)
    model = GPT(TINY)
    idx = torch.randint(TINY.vocab_size, (8, TINY.block_size))
    targets = torch.randint(TINY.vocab_size, (8, TINY.block_size))
    # (targets=idx would score *below* ln V: with tied weights, the current token's own logit is
    # boosted because its embedding is still in the residual stream.)
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.1


def test_weight_tying_shares_one_tensor():
    model = GPT(TINY)
    assert model.lm_head.weight.data_ptr() == model.wte.weight.data_ptr()


def test_model_is_causal():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    idx = torch.randint(TINY.vocab_size, (1, 10))
    changed = idx.clone()
    changed[0, 6] = (changed[0, 6] + 1) % TINY.vocab_size
    a, _ = model(idx)
    b, _ = model(changed)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
    assert not torch.allclose(a[:, 6:], b[:, 6:], atol=1e-6)


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    model = GPT(TINY)
    x = torch.randint(TINY.vocab_size, (2, TINY.block_size))
    y = torch.roll(x, -1, dims=1)
    opt = model.configure_optimizer(lr=1e-2, weight_decay=0.0)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_rejects_context_longer_than_block_size():
    with pytest.raises(ValueError):
        GPT(TINY)(torch.zeros(1, TINY.block_size + 1, dtype=torch.long))


def test_generate_appends_tokens_and_greedy_is_deterministic():
    torch.manual_seed(0)
    model = GPT(TINY)
    prompt = torch.zeros(1, 3, dtype=torch.long)
    a = model.generate(prompt, 20, temperature=0)  # longer than block_size: context is cropped
    b = model.generate(prompt, 20, temperature=0)
    assert a.shape == (1, 23)
    assert torch.equal(a, b)


def test_checkpoint_round_trip(out_dir):
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    folder = save_checkpoint(model, out_dir / "ckpt", extra={"vocab.json": {"chars": "abc"}})
    loaded = load_checkpoint(folder)
    idx = torch.randint(TINY.vocab_size, (2, 8))
    assert torch.equal(model(idx)[0], loaded(idx)[0])
    assert loaded.lm_head.weight.data_ptr() == loaded.wte.weight.data_ptr()
    assert (folder / "vocab.json").exists()


def test_model_card_has_hub_metadata_and_real_numbers(out_dir):
    from huggingface_hub import ModelCard

    from labs.week_14.hub import build_model_card

    model = GPT(TINY)
    meta = {"train_config": vars(TrainConfig()), "final_train_loss": 1.5,
            "final_val_loss": 1.7, "train_seconds": 12.0, "tokens_seen": 1000}
    folder = save_checkpoint(model, out_dir / "ckpt", extra={"training.json": meta})
    build_model_card(folder, "someone/tiny-gpt", license="mit")
    card = ModelCard.load(folder / "README.md")
    assert card.data.license == "mit"
    assert card.data.pipeline_tag == "text-generation"
    assert f"{model.num_params(non_embedding=False):,}-parameter" in card.text
    assert f"| Validation | 1.700 | {math.exp(1.7):.2f} |" in card.text


def test_lr_schedule_warms_up_then_decays_to_min():
    cfg = TrainConfig(max_steps=1000, lr=1e-3, min_lr=1e-4, warmup_steps=100)
    assert lr_at(0, cfg) == pytest.approx(1e-5)
    assert lr_at(99, cfg) == pytest.approx(1e-3)
    assert lr_at(550, cfg) == pytest.approx(5.5e-4)
    assert lr_at(1000, cfg) == pytest.approx(1e-4)


# ---------------------------------------------------------------------- decoding


LOGITS = torch.log(torch.tensor([[0.5, 0.2, 0.15, 0.1, 0.05]]))


def test_greedy_picks_argmax():
    assert sample_next_token(LOGITS, temperature=0).item() == 0


def test_top_k_keeps_exactly_k():
    kept = torch.isfinite(top_k_filter(LOGITS, 2))
    assert kept.tolist() == [[True, True, False, False, False]]


@pytest.mark.parametrize(("p", "expected_kept"), [(0.5, 1), (0.6, 2), (0.69, 2), (0.71, 3), (1.0, 5)])
def test_top_p_keeps_smallest_set_reaching_p(p, expected_kept):
    kept = torch.isfinite(top_p_filter(LOGITS, p)).sum().item()
    assert kept == expected_kept


def test_top_p_works_on_unsorted_logits():
    perm = torch.tensor([3, 0, 4, 2, 1])
    kept = torch.isfinite(top_p_filter(LOGITS[:, perm], 0.65))[0]
    assert kept.tolist() == [False, True, False, False, True]  # tokens 0 and 1 survive


def test_temperature_changes_entropy_in_the_right_direction():
    h = [entropy(LOGITS / t).item() for t in (0.5, 1.0, 2.0)]
    assert h[0] < h[1] < h[2] < math.log(5)


def test_sampling_frequencies_match_probabilities():
    gen = torch.Generator().manual_seed(0)
    draws = sample_next_token(LOGITS.expand(20_000, -1), generator=gen).flatten()
    freq = torch.bincount(draws, minlength=5).float() / len(draws)
    assert torch.allclose(freq, LOGITS.exp()[0], atol=0.01)


def test_top_k_sampling_never_draws_filtered_tokens():
    gen = torch.Generator().manual_seed(0)
    draws = sample_next_token(LOGITS.expand(5_000, -1), top_k=2, generator=gen)
    assert set(draws.flatten().tolist()) <= {0, 1}


def test_distinct_n():
    assert distinct_n([1, 2, 1, 2, 1, 2], 2) == pytest.approx(2 / 5)
    assert distinct_n([1, 2, 3, 4], 2) == 1.0


# ---------------------------------------------------------------------- scaling


def test_six_nd_matches_reported_compute():
    for run in REFERENCE_RUNS:
        if run.reported_flops:
            assert run.flops == pytest.approx(run.reported_flops, rel=0.02)


def test_chinchilla_rule_spends_the_budget_at_twenty_tokens_per_param():
    n, d = chinchilla_optimal(5.76e23)
    assert d / n == pytest.approx(20)
    assert training_flops(n, d) == pytest.approx(5.76e23)
    assert n == pytest.approx(69.3e9, rel=0.01)


def test_parametric_optimum_spends_the_budget():
    n, d = parametric_optimum(1e22)
    assert training_flops(n, d) == pytest.approx(1e22)
