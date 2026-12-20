"""Fast tests for Days 31-35 (no downloads, no network)."""

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from labs.week_07.embeddings import (
    CatEncoder,
    EntityMLP,
    ann_benchmark,
    make_commit_messages,
    make_queries,
    one_hot_equivalence,
    precision_at_k,
)
from labs.week_07.eval_tools import (
    bootstrap_ci,
    expected_calibration_error,
    perturb_images,
    slice_metrics,
    top_confusions,
)
from labs.week_07.sequences import (
    PAD_GO,
    Recaller,
    Seq2Seq,
    gradient_vs_lag,
    recall_batch,
    train_recaller,
)
from labs.week_07.transfer import set_mode, trainable_parameters
from labs.week_07.vision import (
    FlatMLP,
    SmallCNN,
    conv_output_size,
    receptive_field,
    shift_images,
)


# ---- Day 31
def test_conv_arithmetic_and_receptive_field():
    assert conv_output_size(28, 3, 1, 1) == 28
    assert conv_output_size(28, 2, 2) == 14
    assert receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]) == 10


def test_cnn_and_mlp_are_parameter_matched_and_shaped():
    cnn, mlp = SmallCNN(), FlatMLP()
    x = torch.randn(4, 1, 28, 28)
    assert cnn(x).shape == mlp(x).shape == (4, 10)
    n_cnn, n_mlp = (sum(p.numel() for p in m.parameters()) for m in (cnn, mlp))
    assert abs(n_cnn - n_mlp) / n_mlp < 0.05


def test_shift_images_moves_pixels_and_fills_background():
    x = torch.zeros(1, 1, 28, 28)
    x[..., 5, 5] = 9.0
    shifted = shift_images(x, 2, 3)
    assert shifted[0, 0, 8, 7] == 9.0
    assert (shifted == 9.0).sum() == 1


# ---- Day 32
def test_recall_label_is_the_first_token():
    x, y = recall_batch(8, 12, torch.Generator().manual_seed(0))
    assert torch.equal(x[:, 0], y)


def test_gate_bias_keeps_gradient_alive_far_back():
    vanilla = gradient_vs_lag("rnn", length=50)
    lstm = gradient_vs_lag("lstm1", length=50)
    assert vanilla[40] < 1e-6 < lstm[40]


def test_short_memory_task_is_learnable():
    r = train_recaller("gru", 5, steps=300, seed=0)
    assert r.accuracy > 0.8


def test_seq2seq_decodes_the_input_length():
    model = Seq2Seq()
    src = torch.randint(0, 10, (3, 7))
    assert model.greedy(src).shape == (3, 7)
    assert model(src, torch.full((3, 7), PAD_GO)).shape == (3, 7, 10)
    assert Recaller("lstm1")(src).shape == (3, 10)


# ---- Day 33
def test_embedding_is_a_one_hot_matmul():
    assert one_hot_equivalence() < 1e-6


def test_cat_encoder_reserves_zero_for_unknown():
    train = pd.DataFrame({"repo": ["a", "b", "a"], "language": ["go", "go", "py"]})
    enc = CatEncoder.fit(train, ["repo", "language"])
    codes = enc.transform(pd.DataFrame({"repo": ["a", "zzz"], "language": ["py", "go"]}))
    assert codes.tolist() == [[1, 2], [0, 1]]
    assert enc.cardinalities == [3, 3]
    model = EntityMLP(4, enc.cardinalities)
    x = torch.cat([torch.randn(2, 4), torch.tensor(codes, dtype=torch.float32)], dim=1)
    assert model(x).shape == (2,)


def test_commit_corpus_is_deterministic_and_queries_cover_every_pair():
    assert make_commit_messages(50).equals(make_commit_messages(50))
    q = make_queries()
    assert len(q) == q.category.nunique() * q.thing.nunique()


def test_precision_at_k_counts_matching_category_and_thing():
    docs = pd.DataFrame({"category": ["a", "a", "b"], "thing": ["x", "x", "x"]})
    queries = pd.DataFrame({"category": ["a"], "thing": ["x"]})
    assert precision_at_k(np.array([[0, 1, 2]]), docs, queries, k=3) == pytest.approx(2 / 3)


def test_hnsw_matches_exact_search_on_a_small_index():
    pytest.importorskip("faiss")
    flat, *hnsw = ann_benchmark(n=3000, n_queries=50, ef_searches=(64,), clusters=100)
    assert flat.recall_at_10 == 1.0
    assert hnsw[0].recall_at_10 > 0.9


# ---- Day 34
def test_freezing_modes_order_trainable_parameters():
    cfg = BertConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64, vocab_size=100)
    counts = {}
    for mode in ("head", "top2", "full"):
        model = BertForSequenceClassification(cfg)
        set_mode(model, mode)
        counts[mode] = trainable_parameters(model)[0]
    assert counts["head"] < counts["top2"] < counts["full"]
    assert counts["full"] == trainable_parameters(model)[1]


# ---- Day 35
def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = y * 0.3 + rng.random(400) * 0.7
    from sklearn.metrics import roc_auc_score

    point, lo, hi = bootstrap_ci(roc_auc_score, y, p, n_boot=200)
    assert lo < point < hi


def test_calibration_error_is_small_for_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 0.2 + 0.8, 0, 1)) > 0.3


def test_slice_metrics_finds_the_weak_slice():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"g": np.where(np.arange(n) % 2 == 0, "good", "bad")})
    y = rng.integers(0, 2, n)
    p = np.where(df.g == "good", y * 0.8 + rng.random(n) * 0.2, rng.random(n))
    table = slice_metrics(df, y, p, ["g"])
    assert table.iloc[0].slice == "g=bad"
    assert bool(table.iloc[0].significantly_worse)


def test_top_confusions_ignores_the_diagonal():
    t = top_confusions(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 0, 0]), ["a", "b"], k=1)
    assert t.iloc[0].to_dict() == {"true": "b", "predicted": "a", "count": 2}


def test_image_perturbations_change_pixels():
    x = torch.zeros(2, 1, 28, 28)
    assert perturb_images(x, "noise", 0.5).std() > 0.3
    assert torch.equal(perturb_images(x, "brightness", 1.0), torch.ones_like(x))
    assert (perturb_images(x - 1, "occlude", 8) == -1).all()
