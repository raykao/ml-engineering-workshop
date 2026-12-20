# %% [markdown]
# # Day 73 — Inference mechanics: prefill vs decode, the KV cache, memory maths
#
# Add a KV cache to the Week 14 GPT and prove it changes nothing but speed; measure per-token
# cost with and without it; measure time to first token (TTFT) and time per output token (TPOT)
# on SmolLM2; check the KV-memory formula against the tensors transformers actually allocates;
# and work out why decoding is limited by memory bandwidth rather than arithmetic.
#
#     uv run python labs/week_15/day_073_kv_cache.py
#
# About 2-4 minutes on CPU. Timings come from whatever machine you run on; quote your own.

# %%
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from labs.week_14.gpt import GPT, GPTConfig
from labs.week_14.train import CHECKPOINT_DIR, train_or_load
from labs.week_15.kv_cache import (
    KVCache,
    decode_intensity,
    generate_cached,
    gib,
    kv_cache_bytes,
    per_step_times,
)
from labs.week_15.llm import MODEL_ID

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
torch.manual_seed(0)
torch.set_num_threads(4)


def median_time(fn, repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


# %% [markdown]
# ## Step 1 — Same tokens, with and without the cache (Week 14's tiny GPT)

# %%
model, vocab = train_or_load(CHECKPOINT_DIR, verbose=False)
model.eval()
prompt = torch.tensor([vocab.encode("ROMEO:\n")])
n_new = model.cfg.block_size - prompt.shape[1]
slow = model.generate(prompt, n_new, temperature=0)
fast = generate_cached(model, prompt, n_new, temperature=0)
print(f"tiny GPT, greedy, {n_new} new tokens: identical output = {torch.equal(slow, fast)}")
print(repr(vocab.decode(fast[0].tolist())))
t_slow = median_time(lambda: model.generate(prompt, n_new, temperature=0))
t_fast = median_time(lambda: generate_cached(model, prompt, n_new, temperature=0))
print(f"median time: uncached {t_slow * 1e3:.0f} ms, cached {t_fast * 1e3:.0f} ms "
      f"({t_slow / t_fast:.1f}x) -- tiny model, short context, small gain")

# %% [markdown]
# ## Step 2 — Where the cache pays off: long generations
#
# A randomly initialised GPT with a 1,024-token context (weights don't matter for timing).
# Without a cache, step t processes all t tokens; with one, every step processes one token.

# %%
big = GPT(GPTConfig(vocab_size=256, block_size=1024, n_layer=6, n_head=6, d_model=384)).eval()
prompt = torch.randint(0, 256, (1, 16))
new = 496
t_unc = per_step_times(big, prompt, new, cached=False)
t_cac = per_step_times(big, prompt, new, cached=True)
print(f"\nrandom GPT ({big.num_params(non_embedding=False) / 1e6:.1f}M params), 16-token prompt, "
      f"{new} new tokens")
print(f"uncached: total {sum(t_unc):.1f} s; step 10 {t_unc[10] * 1e3:.1f} ms, "
      f"last step {statistics.median(t_unc[-10:]) * 1e3:.1f} ms")
print(f"cached:   total {sum(t_cac):.1f} s; prefill {t_cac[0] * 1e3:.1f} ms, "
      f"step 10 {t_cac[10] * 1e3:.1f} ms, last step {statistics.median(t_cac[-10:]) * 1e3:.1f} ms")
print(f"speed-up over the whole generation: {sum(t_unc) / sum(t_cac):.1f}x")


def rolling_median(xs: list[float], w: int = 25) -> list[float]:
    return [statistics.median(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


fig, ax = plt.subplots(figsize=(7, 4))
x_axis = range(16, 16 + new)
for times, label, colour in ((t_unc, "no cache", "tab:blue"), (t_cac, "KV cache", "tab:orange")):
    ax.plot(x_axis, [t * 1e3 for t in times], color=colour, lw=0.5, alpha=0.4)
    ax.plot(x_axis, [t * 1e3 for t in rolling_median(times)], color=colour, lw=2,
            label=f"{label} (rolling median of 25)")
ax.set_xlabel("tokens already in context")
ax.set_ylabel("ms for this token")
ax.set_title("Per-token generation time, 6-layer GPT on CPU")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day073_per_step.png", dpi=120)
print(f"plot -> {OUT / 'day073_per_step.png'}")

cache = KVCache.for_model(big, batch=1, max_len=1024)
print(f"KV cache for this model at 1,024 tokens: {cache.nbytes() / 2**20:.2f} MiB allocated, "
      f"formula {kv_cache_bytes(6, 6, 64, 1024, 1, 4) / 2**20:.2f} MiB (fp32)")

# %% [markdown]
# ## Step 3 — The formula vs what transformers allocates (SmolLM2-135M)

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID)
smol = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
c = smol.config
text = (Path(__file__).resolve().parents[2] / "SYLLABUS.md").read_text()
ids = tok(text, return_tensors="pt")["input_ids"][:, :1024]
with torch.no_grad():
    out = smol(input_ids=ids[:, :500], use_cache=True)
cache = out.cache
actual = sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)
head_dim = c.hidden_size // c.num_attention_heads
formula = kv_cache_bytes(c.num_hidden_layers, c.num_key_value_heads, head_dim, 500, 1, 4)
print(f"\nSmolLM2 cache type {type(cache).__name__}, layer 0 keys shape "
      f"{tuple(cache.layers[0].keys.shape)}, seq length {cache.get_seq_length()}")
print(f"500 tokens, fp32: DynamicCache holds {actual:,} bytes; formula "
      f"2 x {c.num_hidden_layers} x {c.num_key_value_heads} x {head_dim} x 500 x 1 x 4 = {formula:,.0f}")

# %% [markdown]
# ## Step 4 — Prefill vs decode on a real model: TTFT and TPOT

# %%
print(f"\n{'prompt':>7s} {'TTFT (prefill)':>15s} {'TPOT (decode)':>14s} {'prefill tok/s':>14s}")
for n in (64, 256, 1024):
    p = ids[:, :n]

    def prefill(p=p):
        with torch.no_grad():
            return smol(input_ids=p, use_cache=True)

    ttft = median_time(prefill, 3)
    out = prefill()
    kv, nxt = out.cache, out.logits[:, -1:].argmax(-1)
    steps = []
    with torch.no_grad():
        for _ in range(10):
            t0 = time.perf_counter()
            o = smol(input_ids=nxt, cache=kv, use_cache=True)
            steps.append(time.perf_counter() - t0)
            kv, nxt = o.cache, o.logits[:, -1:].argmax(-1)
    tpot = statistics.median(steps)
    print(f"{n:7d} {ttft * 1e3:12.0f} ms {tpot * 1e3:11.1f} ms {n / ttft:14.0f}")

enc = tok("The three most important ideas in machine learning are", return_tensors="pt")
res = {}
for use_cache in (True, False):
    t0 = time.perf_counter()
    with torch.no_grad():
        g = smol.generate(**enc, max_new_tokens=48, min_new_tokens=48, do_sample=False,
                          use_cache=use_cache)
    res[use_cache] = (time.perf_counter() - t0, g)
print(f"\ngenerate 48 tokens: use_cache=True {res[True][0]:.1f} s, use_cache=False "
      f"{res[False][0]:.1f} s; identical tokens = {torch.equal(res[True][1], res[False][1])}")

# %% [markdown]
# ## Step 5 — Decode throughput vs batch size
#
# One decode step reads every weight once whatever the batch size, so on a bandwidth-bound
# machine a bigger batch is almost free -- until arithmetic becomes the limit.

# %%
print(f"\n{'batch':>5s} {'ms per decode step':>19s} {'tokens/s':>9s}")
base = None
for b in (1, 4, 16, 64):
    p = ids[:, :128].repeat(b, 1)
    with torch.no_grad():
        out = smol(input_ids=p, use_cache=True)
    nxt = out.logits[:, -1:].argmax(-1)
    kv = out.cache

    def step(kv=kv, nxt=nxt):
        with torch.no_grad():
            smol(input_ids=nxt, cache=kv, use_cache=True)
            kv.crop(-1)  # drop the token just appended (transformers 5 wants a negative count)

    t = median_time(step, 5)
    base = base or t
    print(f"{b:5d} {t * 1e3:16.1f} ms {b / t:9.0f}   ({t / base:.1f}x the batch-1 step time)")

# %% [markdown]
# ## Step 6 — KV memory for real models (bf16, 2 bytes per element)
#
# Architectures: SmolLM2 from its config; Qwen3-0.6B from its config.json; Llama 3 from Table 3
# of "The Llama 3 Herd of Models" (arXiv 2407.21783). head_dim = 128 for Qwen3 and Llama 3.

# %%
models = {
    "SmolLM2-135M (30L, 3 KV heads, hd 64)": (30, 3, 64),
    "Qwen3-0.6B (28L, 8 KV heads, hd 128)": (28, 8, 128),
    "Llama 3 8B (32L, 8 KV heads)": (32, 8, 128),
    "Llama 3 70B (80L, 8 KV heads)": (80, 8, 128),
    "Llama 3 405B (126L, 8 KV heads)": (126, 8, 128),
}
print(f"\n{'model':40s} {'per token':>10s} {'8K x1':>8s} {'128K x1':>8s} {'8K x32':>8s}")
for name, (L, kvh, hd) in models.items():
    per_tok = kv_cache_bytes(L, kvh, hd, 1)
    print(f"{name:40s} {per_tok / 1024:7.0f} KiB {gib(kv_cache_bytes(L, kvh, hd, 8192)):6.2f} G "
          f"{gib(kv_cache_bytes(L, kvh, hd, 131072)):6.1f} G {gib(kv_cache_bytes(L, kvh, hd, 8192, 32)):6.1f} G")

print("\nLlama 3 8B attention variants at 128K tokens, batch 1:")
for label, kvh in (("MHA (32 KV heads)", 32), ("GQA (8 KV heads, as shipped)", 8), ("MQA (1 KV head)", 1)):
    print(f"  {label:30s} {gib(kv_cache_bytes(32, kvh, 128, 131072)):5.1f} GiB")

# %% [markdown]
# ## Step 7 — Arithmetic intensity: why decode is memory-bound
#
# H100 SXM: about 989 TFLOP/s dense BF16 and 3.35 TB/s HBM3, so it needs about 295 FLOPs per
# byte read to keep its arithmetic units busy (the "ridge point" of the roofline).

# %%
peak_flops, bandwidth = 989e12, 3.35e12
ridge = peak_flops / bandwidth
n_params = 8.03e9
print(f"\nridge point: {ridge:.0f} FLOP/byte")
print(f"{'batch':>5s} {'intensity (no KV)':>18s} {'intensity (+8K KV each)':>24s}  bound")
for b in (1, 8, 64, 256, 512):
    kv_seq = kv_cache_bytes(32, 8, 128, 8192)
    attn = 4 * 32 * 4096 * 8192  # QK^T and AV over 8K cached tokens, all 32 layers
    i0 = decode_intensity(n_params, b)
    i1 = decode_intensity(n_params, b, kv_bytes_per_seq=kv_seq, attn_flops_per_seq=attn)
    print(f"{b:5d} {i0:18.0f} {i1:24.1f}  {'memory' if i1 < ridge else 'compute'}")
t_floor = n_params * 2 / bandwidth
print(f"\nLlama 3 8B, batch 1: reading 16 GB of bf16 weights at 3.35 TB/s takes {t_floor * 1e3:.1f} ms "
      f"-> at most {1 / t_floor:.0f} tokens/s, while the GPU's arithmetic would allow "
      f"{peak_flops / (2 * n_params):,.0f}.")
