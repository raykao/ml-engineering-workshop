"""A toy paged KV cache and continuous-batching scheduler (Day 107).

vLLM's PagedAttention (Kwon et al., 2023, https://arxiv.org/abs/2309.06180) stores each
sequence's key/value cache in fixed-size *blocks* (pages) that need not be contiguous. A per-
sequence *block table* maps logical block i -> physical block id, exactly like a page table
maps virtual pages to physical frames. This module models only the bookkeeping (no tensors),
which is all you need to see why paging lets a server run many more sequences at once.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    """A free list of physical KV blocks with reference counts (for sharing)."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free: deque[int] = deque(range(num_blocks))
        self.ref = [0] * num_blocks

    def allocate(self) -> int:
        if not self.free:
            raise OutOfBlocks("no free KV blocks")
        b = self.free.popleft()
        self.ref[b] = 1
        return b

    def incref(self, b: int) -> None:
        self.ref[b] += 1

    def decref(self, b: int) -> None:
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.free.append(b)

    @property
    def num_free(self) -> int:
        return len(self.free)


class PagedKVCache:
    """Block tables for many sequences over one shared pool of blocks."""

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.alloc = BlockAllocator(num_blocks)
        self.tables: dict[str, list[int]] = {}
        self.lengths: dict[str, int] = {}
        self.copies: list[tuple[int, int]] = []  # (src, dst) block copies done for copy-on-write

    def blocks_needed(self, n_tokens: int) -> int:
        return math.ceil(n_tokens / self.block_size)

    def can_allocate(self, n_tokens: int) -> bool:
        return self.alloc.num_free >= self.blocks_needed(n_tokens)

    def add_sequence(self, seq_id: str, n_tokens: int) -> None:
        """Allocate blocks for a new sequence's prompt (the prefill)."""
        if seq_id in self.tables:
            raise ValueError(f"{seq_id} already exists")
        if not self.can_allocate(n_tokens):
            raise OutOfBlocks(f"{seq_id} needs {self.blocks_needed(n_tokens)} blocks")
        self.tables[seq_id] = [self.alloc.allocate() for _ in range(self.blocks_needed(n_tokens))]
        self.lengths[seq_id] = n_tokens

    def append_token(self, seq_id: str) -> None:
        """Reserve a slot for one generated token, allocating or copying a block if needed."""
        table, n = self.tables[seq_id], self.lengths[seq_id]
        if n % self.block_size == 0:  # last block full (or no block yet): grab a new one
            table.append(self.alloc.allocate())
        elif self.alloc.ref[table[-1]] > 1:  # last block shared with a fork: copy-on-write
            new = self.alloc.allocate()
            self.copies.append((table[-1], new))
            self.alloc.decref(table[-1])
            table[-1] = new
        self.lengths[seq_id] = n + 1

    def fork(self, parent: str, child: str) -> None:
        """Share all of ``parent``'s blocks with a new sequence (parallel sampling, prefix reuse)."""
        self.tables[child] = list(self.tables[parent])
        self.lengths[child] = self.lengths[parent]
        for b in self.tables[child]:
            self.alloc.incref(b)

    def free(self, seq_id: str) -> None:
        for b in self.tables.pop(seq_id):
            self.alloc.decref(b)
        del self.lengths[seq_id]

    def slot(self, seq_id: str, pos: int) -> tuple[int, int]:
        """Physical (block, offset) where token ``pos`` of ``seq_id`` lives."""
        if not 0 <= pos < self.lengths[seq_id]:
            raise IndexError(pos)
        return self.tables[seq_id][pos // self.block_size], pos % self.block_size

    def utilization(self) -> float:
        """Fraction of allocated slots holding a real token (1 - internal fragmentation).

        Shared blocks are counted once, by the longest sequence that uses them.
        """
        used_blocks = self.alloc.num_blocks - self.alloc.num_free
        if not used_blocks:
            return 1.0
        filled: dict[int, int] = {}
        for seq, table in self.tables.items():
            n = self.lengths[seq]
            for i, b in enumerate(table):
                filled[b] = max(filled.get(b, 0), min(self.block_size, n - i * self.block_size))
        return sum(filled.values()) / (used_blocks * self.block_size)


@dataclass
class Request:
    rid: str
    prompt_len: int
    output_len: int
    generated: int = 0
    preemptions: int = 0


@dataclass
class SimResult:
    steps: int
    finished: int
    mean_batch: float
    peak_batch: int
    preemptions: int
    mean_utilization: float
    batch_sizes: list[int] = field(default_factory=list, repr=False)


def simulate(
    requests: list[Request],
    kv_tokens: int,
    block_size: int = 16,
    policy: str = "paged",
    max_model_len: int = 2048,
    max_batch: int = 256,
) -> SimResult:
    """Continuous batching with a fixed KV-cache budget of ``kv_tokens`` token slots.

    One loop iteration = one decode step in which every running request emits one token.
    New requests join whenever memory allows (continuous batching); finished ones leave.

    - ``policy="contiguous"``: each request reserves ``max_model_len`` slots up front, as
      pre-PagedAttention servers did, because the final length is unknown.
    - ``policy="paged"``: each request holds only the blocks it has filled so far. If a decode
      step runs out of blocks, the newest running request is preempted: its blocks are freed and
      it goes back to the front of the queue to be recomputed later (vLLM's default).
    """
    waiting = deque(Request(r.rid, r.prompt_len, r.output_len) for r in requests)
    running: list[Request] = []
    steps = preemptions = 0
    batch_sizes, utils = [], []
    if policy == "contiguous":
        slots_free = kv_tokens
    elif policy == "paged":
        cache = PagedKVCache(kv_tokens // block_size, block_size)
    else:
        raise ValueError(policy)

    while waiting or running:
        # 1. admit as many waiting requests as memory allows (first come, first served)
        while waiting and len(running) < max_batch:
            r = waiting[0]
            if policy == "contiguous":
                if slots_free < max_model_len:
                    break
                slots_free -= max_model_len
            else:
                if not cache.can_allocate(r.prompt_len + r.generated + 1):
                    break
                cache.add_sequence(r.rid, r.prompt_len + r.generated)  # recompute if preempted
            running.append(waiting.popleft())
        if not running:
            raise RuntimeError("a single request does not fit in the KV cache")

        # 2. one decode step for every running request
        if policy == "paged":
            i = 0
            while i < len(running):
                try:
                    cache.append_token(running[i].rid)
                    i += 1
                except OutOfBlocks:
                    victim = running.pop()  # newest request
                    cache.free(victim.rid)
                    victim.preemptions += 1
                    preemptions += 1
                    waiting.appendleft(victim)
            utils.append(cache.utilization())
        else:
            used = sum(r.prompt_len + r.generated + 1 for r in running)
            utils.append(used / (len(running) * max_model_len))
        batch_sizes.append(len(running))
        steps += 1

        # 3. retire finished requests
        still = []
        for r in running:
            r.generated += 1
            if r.generated >= r.output_len:
                if policy == "paged":
                    cache.free(r.rid)
                else:
                    slots_free += max_model_len
            else:
                still.append(r)
        running = still

    return SimResult(
        steps=steps,
        finished=len(requests),
        mean_batch=sum(batch_sizes) / len(batch_sizes),
        peak_batch=max(batch_sizes),
        preemptions=preemptions,
        mean_utilization=sum(utils) / len(utils),
        batch_sizes=batch_sizes,
    )


def kv_bytes_per_token(
    n_layers: int, n_kv_heads: int, head_dim: int, bytes_per_value: float = 2
) -> float:
    """Keys + values for one token across all layers."""
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_value
