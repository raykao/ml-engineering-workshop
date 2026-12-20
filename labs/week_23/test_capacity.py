import math

import pytest

from labs.week_23 import capacity as cap


def test_kv_bytes_per_token_matches_hand_calculation():
    # Llama-3.1-8B: 2 (K,V) * 32 layers * 8 KV heads * 128 dims * 2 bytes = 128 KiB per token
    assert cap.LLAMA31_8B.kv_bytes_per_token() == 128 * 1024
    assert cap.LLAMA31_8B.kv_bytes_per_token(bytes_per_elem=1) == 64 * 1024  # FP8 KV cache


def test_kv_cache_tokens_and_concurrency():
    h100 = cap.GPUS["H100-SXM"]
    weights = cap.weight_bytes(cap.LLAMA31_8B.params, 16)
    tokens = cap.kv_cache_tokens(h100.memory_gib * cap.GIB, weights, 128 * 1024, utilisation=0.9)
    # (0.9 * 80 GiB - 16.06 GB) / 128 KiB
    assert tokens == int((0.9 * 80 * cap.GIB - 16.06e9) // (128 * 1024))
    assert cap.max_concurrent_sequences(tokens, 8192) == tokens // 8192
    assert cap.kv_cache_tokens(16 * cap.GIB, 141e9, 1024) == 0  # weights do not even fit


def test_decode_is_memory_bound_at_batch_one_and_compute_bound_when_large():
    acc = cap.GPUS["H100-SXM"]
    m = cap.LLAMA31_8B
    w = cap.weight_bytes(m.params, 16)
    one = cap.decode_tokens_per_second(acc, w, 1, 0, m.kv_bytes_per_token(), m.params)
    assert one == pytest.approx(acc.bandwidth_gbs * 1e9 / w)  # bandwidth / bytes per token
    crit = cap.critical_batch(acc, w, m.params)
    big = cap.decode_tokens_per_second(acc, w, int(crit * 4), 0, 0, m.params)
    assert big == pytest.approx(acc.dense_tflops_16 * 1e12 / (2 * m.params))  # compute roof


def test_kv_reads_reduce_throughput_at_long_context():
    acc, m = cap.GPUS["A100-80GB-PCIe"], cap.LLAMA31_8B
    w = cap.weight_bytes(m.params, 16)
    short = cap.decode_tokens_per_second(acc, w, 32, 512, m.kv_bytes_per_token(), m.params)
    long = cap.decode_tokens_per_second(acc, w, 32, 8192, m.kv_bytes_per_token(), m.params)
    assert long < short / 2


def test_cost_per_million_tokens():
    # $3.60/h at 1,000 tok/s -> 3.6 M tokens per hour -> $1 per million tokens
    assert cap.cost_per_million_tokens(3.6, 1000) == pytest.approx(1.0)
    assert cap.cost_per_million_tokens(3.6, 0) == math.inf
    assert cap.tokens_per_second_per_dollar(2.0, 1000) == 500


def test_replicas_needed():
    assert cap.replicas_needed(10, 2.5, headroom=1.0) == 4
    assert cap.replicas_needed(10, 2.5, headroom=0.7) == 6
    assert cap.replicas_needed(0.01, 2.5) == 1
    with pytest.raises(ValueError):
        cap.replicas_needed(10, 0)


def test_cold_start_budget():
    # 16 GB over a 10 Gbit/s link = 12.8 s; loading at 2 GB/s = 8 s
    cs = cap.cold_start_seconds(16e9, pull_gbps=10, load_gbps=2, container_start_s=4)
    assert cs["pull_s"] == pytest.approx(12.8)
    assert cs["total_s"] == pytest.approx(4 + 12.8 + 8)
    assert cap.cold_start_seconds(16e9, 10, 2, cached=True)["pull_s"] == 0
