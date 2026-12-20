import math

import torch
import torch.nn.functional as F

from labs.week_13.bigram import (
    BigramLM,
    CharVocab,
    bigram_counts,
    bits_per_byte,
    counts_to_probs,
    get_batch,
    mean_nll,
    perplexity,
)


def test_char_vocab_round_trip():
    vocab = CharVocab.from_text("hello world")
    assert vocab.size == 8
    assert vocab.decode(vocab.encode("hold")) == "hold"


def test_bigram_counts_known_answer():
    counts = bigram_counts(torch.tensor([0, 1, 0, 1, 1]), vocab_size=2)
    assert counts.tolist() == [[0, 2], [1, 1]]


def test_probs_rows_sum_to_one_and_smoothing_removes_zeros():
    counts = torch.tensor([[0, 4], [1, 1]])
    probs = counts_to_probs(counts, smoothing=1.0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2, dtype=torch.float64))
    assert probs.min() > 0
    assert torch.isclose(probs[0, 1], torch.tensor(5 / 6, dtype=torch.float64))


def test_uniform_model_has_perplexity_equal_to_vocab_size():
    v = 7
    probs = torch.full((v, v), 1 / v, dtype=torch.float64)
    ids = torch.randint(v, (100,))
    assert math.isclose(perplexity(mean_nll(probs, ids)), v, rel_tol=1e-9)


def test_cross_entropy_matches_count_nll_for_same_probabilities():
    ids = torch.tensor([0, 1, 2, 1, 0, 2, 2, 1])
    probs = counts_to_probs(bigram_counts(ids, 3), smoothing=0.5)
    model = BigramLM(3)
    with torch.no_grad():
        model.logits_table.weight.copy_(torch.log(probs).float())
    _, loss = model(ids[:-1].unsqueeze(0), ids[1:].unsqueeze(0))
    assert math.isclose(loss.item(), mean_nll(probs, ids), rel_tol=1e-5)


def test_neural_bigram_learns_a_deterministic_sequence():
    torch.manual_seed(0)
    data = torch.tensor([0, 1, 2, 3] * 50)
    model = BigramLM(4)
    opt = torch.optim.Adam(model.parameters(), lr=0.5)
    gen = torch.Generator().manual_seed(0)
    for _ in range(100):
        x, y = get_batch(data, 8, 16, gen)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    assert F.softmax(model.logits_table.weight, -1)[1].argmax().item() == 2


def test_get_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    x, y = get_batch(data, 4, 10, torch.Generator().manual_seed(1))
    assert x.shape == y.shape == (4, 10)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_bits_per_byte_conversion():
    # 1 nat/token, 2 tokens over 4 bytes -> 0.5 nats/byte -> 0.5/ln2 bits/byte
    assert math.isclose(bits_per_byte(1.0, 2, 4), 0.5 / math.log(2))
