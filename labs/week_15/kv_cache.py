"""A key-value (KV) cache for the Week 14 GPT, plus inference memory and roofline maths (Day 73).

Without a cache, generating token t re-runs the model over all t previous tokens, recomputing
keys and values that have not changed. With a cache, a *prefill* pass processes the prompt once
and stores every layer's K and V; each *decode* step then feeds one new token, appends its K and
V, and attends over the stored ones.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from labs.week_13.attention import causal_mask
from labs.week_14.gpt import GPT
from labs.week_14.sampling import sample_next_token


class KVCache:
    """Preallocated (n_layer, B, n_head, max_len, head_dim) buffers for keys and values."""

    def __init__(self, n_layer: int, batch: int, n_head: int, max_len: int, head_dim: int,
                 dtype: torch.dtype = torch.float32, device=None) -> None:
        shape = (n_layer, batch, n_head, max_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len, self.length = max_len, 0

    @classmethod
    def for_model(cls, model: GPT, batch: int, max_len: int) -> KVCache:
        c, p = model.cfg, next(model.parameters())
        return cls(c.n_layer, batch, c.n_head, max_len, c.d_model // c.n_head, p.dtype, p.device)

    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


@torch.no_grad()
def forward_with_cache(model: GPT, idx: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Run ``idx`` (B, t_new) as the next positions after what the cache already holds.

    Prefill: call with the whole prompt on an empty cache. Decode: call with one token.
    Returns logits (B, t_new, vocab). Same computation as ``GPT.forward``, block by block.
    """
    t_new, start = idx.shape[1], cache.length
    end = start + t_new
    if end > min(cache.max_len, model.cfg.block_size):
        raise ValueError(f"cache full: {end} > {min(cache.max_len, model.cfg.block_size)}")
    pos = torch.arange(start, end, device=idx.device)
    x = model.drop(model.wte(idx) + model.wpe(pos))
    mask = None if t_new == 1 else causal_mask(t_new, end, device=idx.device)
    for layer, block in enumerate(model.blocks):
        q, k, v = block.attn.split_heads(block.ln1(x))
        cache.k[layer, :, :, start:end] = k
        cache.v[layer, :, :, start:end] = v
        y = F.scaled_dot_product_attention(q, cache.k[layer, :, :, :end],
                                           cache.v[layer, :, :, :end], attn_mask=mask)
        x = x + block.attn.merge_heads(y)
        x = x + block.mlp(block.ln2(x))
    cache.length = end
    return model.lm_head(model.ln_f(x))


@torch.no_grad()
def generate_cached(model: GPT, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                    top_k: int | None = None, top_p: float | None = None,
                    generator: torch.Generator | None = None) -> torch.Tensor:
    """``GPT.generate`` with a KV cache. Learned absolute positions cannot slide, so prompt +
    new tokens must fit in ``block_size`` (the uncached version crops instead)."""
    model.eval()
    cache = KVCache.for_model(model, idx.shape[0], idx.shape[1] + max_new_tokens)
    logits = forward_with_cache(model, idx, cache)                      # prefill
    for i in range(max_new_tokens):
        nxt = sample_next_token(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
        if i < max_new_tokens - 1:
            logits = forward_with_cache(model, nxt, cache)              # decode
    return idx


@torch.no_grad()
def per_step_times(model: GPT, prompt: torch.Tensor, new_tokens: int, cached: bool) -> list[float]:
    """Wall-clock seconds for each generated token (greedy), cached or not."""
    model.eval()
    times, idx = [], prompt
    cache = KVCache.for_model(model, prompt.shape[0], prompt.shape[1] + new_tokens) if cached else None
    for i in range(new_tokens):
        t0 = time.perf_counter()
        if cached:
            logits = forward_with_cache(model, prompt if i == 0 else idx[:, -1:], cache)
        else:
            logits, _ = model(idx)
        idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        times.append(time.perf_counter() - t0)
    return times


# ---------------------------------------------------------------------- memory and roofline maths


def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, batch: int = 1,
                   bytes_per_elem: float = 2) -> float:
    """2 (K and V) x layers x kv_heads x head_dim x tokens x batch x bytes per element."""
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_elem


def decode_intensity(n_params: float, batch: int, bytes_per_param: float = 2,
                     kv_bytes_per_seq: float = 0.0, attn_flops_per_seq: float = 0.0) -> float:
    """FLOPs per byte moved for one decode step.

    Each weight is read once per step and used for 2 FLOPs (multiply + add) per sequence in the
    batch, so the weight part grows with batch size. Each sequence also reads its own KV cache and
    does attention arithmetic on it (about 4 x layers x d_model x context FLOPs); that part does
    NOT get cheaper with batching, which is why long contexts cap the intensity.
    """
    flops = batch * (2 * n_params + attn_flops_per_seq)
    return flops / (n_params * bytes_per_param + batch * kv_bytes_per_seq)


def gib(x: float) -> float:
    return x / 2**30
