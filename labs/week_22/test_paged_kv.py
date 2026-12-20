import random

import pytest

from labs.week_22.paged_kv import (
    OutOfBlocks,
    PagedKVCache,
    Request,
    kv_bytes_per_token,
    simulate,
)


def test_blocks_are_allocated_lazily_and_freed():
    kv = PagedKVCache(num_blocks=8, block_size=4)
    kv.add_sequence("a", 5)  # 2 blocks: 4 + 1 tokens
    assert len(kv.tables["a"]) == 2 and kv.alloc.num_free == 6
    for _ in range(3):  # fills block 2 up to 4 tokens
        kv.append_token("a")
    assert len(kv.tables["a"]) == 2
    kv.append_token("a")  # token 9 needs a third block
    assert len(kv.tables["a"]) == 3 and kv.lengths["a"] == 9
    assert kv.slot("a", 8) == (kv.tables["a"][2], 0)
    kv.free("a")
    assert kv.alloc.num_free == 8


def test_out_of_blocks():
    kv = PagedKVCache(num_blocks=2, block_size=4)
    kv.add_sequence("a", 8)
    with pytest.raises(OutOfBlocks):
        kv.append_token("a")
    with pytest.raises(OutOfBlocks):
        kv.add_sequence("b", 1)


def test_fork_shares_blocks_and_copies_on_write():
    kv = PagedKVCache(num_blocks=8, block_size=4)
    kv.add_sequence("p", 6)  # blocks [x (full), y (2 of 4 used)]
    kv.fork("p", "c")
    assert kv.tables["c"] == kv.tables["p"] and kv.alloc.num_free == 6
    shared_last = kv.tables["p"][-1]
    kv.append_token("c")  # writes into the shared, partly filled block -> copy it first
    assert kv.tables["c"][0] == kv.tables["p"][0]  # full prefix block still shared
    assert kv.tables["c"][-1] != shared_last
    assert kv.copies == [(shared_last, kv.tables["c"][-1])]
    kv.free("p")
    kv.free("c")
    assert kv.alloc.num_free == 8


def test_utilization_counts_internal_fragmentation():
    kv = PagedKVCache(num_blocks=10, block_size=16)
    kv.add_sequence("a", 17)  # 2 blocks, 17 of 32 slots used
    assert kv.utilization() == pytest.approx(17 / 32)


def _workload(n=200, seed=0):
    rng = random.Random(seed)
    return [Request(f"r{i}", rng.randint(20, 400), rng.randint(10, 300)) for i in range(n)]


def test_paged_runs_bigger_batches_and_finishes_sooner_than_contiguous():
    reqs = _workload()
    contiguous = simulate(reqs, kv_tokens=16384, policy="contiguous", max_model_len=2048)
    paged = simulate(reqs, kv_tokens=16384, policy="paged", block_size=16)
    assert contiguous.peak_batch == 16384 // 2048
    assert paged.mean_batch > 3 * contiguous.mean_batch
    assert paged.steps < contiguous.steps / 3
    assert paged.mean_utilization > 0.9
    assert contiguous.mean_utilization < 0.2
    assert paged.finished == contiguous.finished == len(reqs)


def test_preemption_when_memory_is_tight_still_finishes_everything():
    reqs = [Request(f"r{i}", 100, 200) for i in range(20)]
    res = simulate(reqs, kv_tokens=1600, policy="paged", block_size=16)
    assert res.preemptions > 0
    assert res.finished == 20


def test_kv_bytes_per_token_smollm2_135m():
    # 30 layers, 3 KV heads of dim 64, BF16
    assert kv_bytes_per_token(30, 3, 64, 2) == 23_040
