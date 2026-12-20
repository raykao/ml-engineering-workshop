# Day 73 — Inference mechanics: prefill vs decode, KV (key-value) cache, memory math, why decode is memory-bandwidth bound

> **Month 4 · Week 15 · Session 73 of 120** · ~2 hours
> **Prerequisites:** Day 28 (GPU memory and bf16), Day 63 (attention and the causal-mask alignment), Day 66 (your GPT), Day 71 (transformers 5 generation), Day 72 (GQA and MoE configs)
> **You will leave with:** a KV cache you've added to your own GPT and proved changes nothing but speed; measurements of prefill and decode on a real model; a formula for KV-cache memory that you've checked against transformers' actual tensors and applied to real models; and the roofline argument for why generating tokens is limited by memory bandwidth, not arithmetic. This is the foundation of Month 6's serving work.

## Learning objectives

- **Explain** the two phases of LLM inference, prefill and decode, and what limits each.
- **Implement** a KV cache for your Week 14 GPT and **verify** that it produces identical tokens.
- **Measure** time to first token (TTFT) and time per output token (TPOT) on SmolLM2, and the effect of batch size on decode throughput.
- **Calculate** KV-cache memory for any model, context length and batch size, and the savings from grouped-query attention (GQA), multi-query attention (MQA) and multi-head latent attention (MLA).
- **Use** arithmetic intensity and the roofline model to show why decode is memory-bandwidth bound, and what that implies for serving.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on attention, generation and GPU memory |
| 0:10–0:45 | Learn | Prefill and decode; the KV cache; memory maths; arithmetic intensity and the roofline; latency metrics |
| 0:45–1:45 | Build | A KV cache for your GPT; per-step timings; the formula vs transformers; TTFT and TPOT; batching; real-model memory; the roofline in numbers |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In your Week 14 `GPT.generate`, what does the model compute at each step, and how much of that is new?
2. In causal attention, can the key and value for token 5 change when token 9 is added?
3. How many bytes does one parameter take in bf16? In fp32?
4. On Day 63, why did the causal mask need to be "bottom-right aligned" when there are fewer queries than keys?

<details>
<summary>Answers</summary>

1. It runs the full model over the whole context (up to `block_size` tokens) and keeps only the last position's logits. All but one position's work repeats the previous step.
2. No. With a causal mask, token 5's hidden states at every layer depend only on tokens 0–5, so its keys and values never change once computed. That's what makes caching them valid.
3. Two bytes in bf16 (and fp16); four in fp32.
4. When the queries are the *last* few positions of a longer sequence (for example one new token attending to all cached keys), query i is at absolute position (n_keys − n_queries + i). The mask must let it see every key up to that position, not just up to i.

</details>

## Learn (35 min)

### 1. Two phases: prefill and decode

Generation with a decoder-only model happens in two phases with very different characteristics:

- **Prefill.** The whole prompt goes through the model in one forward pass. Every prompt token is processed in parallel, as in training: big matrix multiplications over many rows. The output is the first generated token's logits, plus each layer's keys and values for every prompt token. Prefill time is the main part of **time to first token (TTFT)**.
- **Decode.** Each further token is generated one at a time: feed the newest token, get the next token's logits, repeat. Each step processes a *single* row per sequence. The time per step is the **time per output token (TPOT)**, also called inter-token latency.

A user experiences TTFT as "how long before it starts answering" and TPOT as "how fast the text streams". A chat answer of 500 tokens after a 2,000-token prompt is one prefill and 499 decode steps. Decode usually dominates total time, which is why so much of serving engineering targets it.

### 2. The KV cache

Without a cache, decode step t recomputes the whole sequence of t tokens: the cost grows with t, and the total for n tokens grows as n². But as the warm-up showed, keys and values for earlier tokens never change. So keep them:

- **Prefill** computes K and V for every prompt token at every layer and stores them.
- **Each decode step** computes Q, K and V for the new token only, appends K and V to the cache, and attends with the one query over all cached keys and values.

Now each decode step does a constant amount of work in the linear layers (one token's worth), plus attention over the cache, which grows linearly with context. The cost of the cache is **memory**:

```text
KV bytes = 2 (K and V) × layers × KV heads × head_dim × sequence length × batch × bytes per element
```

For SmolLM2-135M (30 layers, 3 KV heads, head_dim 64) in bf16, that's 2 × 30 × 3 × 64 × 2 = 23,040 bytes, or 22.5 KiB per token. For Llama 3 8B (32 layers, 8 KV heads, head_dim 128) it's 128 KiB per token. A 128K-token context needs 16 GiB for one sequence: as much as the 8B model's weights in bf16.

### 3. Shrinking the cache: MQA, GQA, MLA, sliding windows

Because KV memory scales with the number of KV heads, architectures cut that number:

| Variant | KV heads | KV size relative to MHA | Used by |
| --- | --- | --- | --- |
| **Multi-head attention (MHA)** | = query heads | 1 | GPT-2, Llama 1, Llama 2 7B/13B |
| **Grouped-query attention (GQA)** | a few groups, each shared by several query heads | groups / heads (Llama 3 8B: 8/32 = ¼) | Llama 2 70B, Llama 3, Qwen, Mistral, SmolLM2 |
| **Multi-query attention (MQA)** | 1 | 1 / heads | PaLM, Falcon, some Gemma variants |
| **Multi-head latent attention (MLA)** | caches one compressed latent vector per token per layer, expanded into K and V when used | DeepSeek-V3: 576 numbers per token per layer | DeepSeek-V2/V3/V4, Kimi K2, and GLM-5.3 and Mistral-Large-4 (their Day 72 configs have `kv_lora_rank` 512) |

Quality falls slightly as KV heads are removed; GQA is the usual compromise. In MLA, a DeepSeek-V3-style model caches a 512-dimensional latent plus a 64-dimensional rotary key per token per layer. Over 61 layers in bf16, that's 61 × 576 × 2 ≈ 69 KiB per token for a 671B-parameter model, less than Llama 3 8B's 128 KiB.

A **sliding window** (Gemma's local layers, gpt-oss's alternating layers: Day 72) caches only the last W tokens for those layers, so their memory stops growing beyond W.

### 4. Arithmetic intensity and the roofline

Why does decode feel slow even on a fast GPU? Count operations against bytes moved.

**Arithmetic intensity** is FLOPs (floating-point operations) performed per byte read from memory. Every processor has a **ridge point**: peak FLOP/s divided by memory bandwidth. An H100 SXM does about 989 × 10¹² dense bf16 FLOP/s and reads its HBM3 memory at 3.35 × 10¹² bytes/s, so its ridge point is about 295 FLOPs per byte. Work with intensity below the ridge point is **memory-bandwidth bound**: the arithmetic units wait for data. Work above it is **compute bound**. The **roofline model** plots attainable performance as min(peak FLOP/s, intensity × bandwidth).

Now count for one decode step at batch size 1. Every weight must be read once (2 bytes in bf16) and is used for one multiply-add (2 FLOPs) for the single new token. The intensity is about **1 FLOP per byte**, nearly 300 times below the ridge point. The GPU's arithmetic is more than 99% idle. The time per token is set by how fast the weights can be read:

```text
TPOT floor ≈ bytes of weights / memory bandwidth = 16 GB / 3.35 TB/s ≈ 4.8 ms  (Llama 3 8B, bf16)
```

That's at most about 209 tokens per second for one user, whatever the GPU's FLOP rating.

**Prefill is different.** A 1,000-token prompt uses each weight 1,000 times per read, an intensity of about 1,000. That's above the ridge point, so prefill is compute bound. TTFT grows with prompt length × model FLOPs; TPOT grows with model *bytes*.

**Batching is the lever for decode.** If B users' decode steps run together, each weight read serves B tokens: the intensity becomes about B, and throughput rises almost B-fold for nearly the same step time, until B approaches the ridge point. That's why serving engines work hard to batch (continuous batching: Day 107). But the KV cache is *per sequence*: each sequence's own cache must be read every step, and that doesn't amortise. With long contexts, KV reads swamp the weights and cap the intensity, as you'll compute in Build Step 7. That's why KV-cache size (GQA, MLA, quantised caches, PagedAttention's memory management) matters so much for serving cost.

### 5. Latency and throughput metrics

| Metric | Definition | Dominated by |
| --- | --- | --- |
| **TTFT** | Request arrival to first token | Queueing + prefill (compute bound) |
| **TPOT** / inter-token latency | Average time between output tokens | Decode step time (bandwidth bound) |
| **End-to-end latency** | TTFT + TPOT × (output tokens − 1) | Usually decode, for long outputs |
| **Throughput** | Tokens per second across all users | Batch size × 1 / TPOT |

Bigger batches raise throughput but also each user's TPOT, and long prefills can stall other users' decode steps. Month 6 (Days 107–109) measures these on a real serving engine.

## Build (60 min)

The cache is in [`labs/week_15/kv_cache.py`](../../../labs/week_15/kv_cache.py) and the script is [`labs/week_15/day_073_kv_cache.py`](../../../labs/week_15/day_073_kv_cache.py).

```bash
uv run python labs/week_15/day_073_kv_cache.py
```

It takes 3–5 minutes on CPU, mostly in the deliberately slow uncached run. Timings in this session come from a shared, heavily loaded machine: expect yours to differ, and trust ratios more than absolute numbers.

### Step 1 — A KV cache for your GPT (15 min)

The cache preallocates one buffer for keys and one for values, of shape (layers, batch, heads, max_len, head_dim). `forward_with_cache` repeats your Week 14 forward pass block by block, writing the new tokens' K and V into the buffers and attending over everything stored so far:

```python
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
```

Three details matter:

- **Positions continue from the cache length.** The new token at absolute position `start` gets `wpe(start)`, not `wpe(0)`. Getting this wrong is the classic KV-cache bug: no error, just degraded text.
- **The mask uses Day 63's bottom-right alignment.** For prefill, `causal_mask(t_new, end)` lets query i see keys up to `start + i`. A single decode token can see everything, so it needs no mask.
- **Your GPT's learned positions can't slide.** The uncached `generate` crops the context to the last `block_size` tokens and carries on. With a cache, every stored K and V was computed with fixed absolute positions, so `generate_cached` stops at `block_size`. Models with RoPE have the same issue in a different form, which is why long generations need either a large enough context or cache-eviction schemes.

Run Step 1 on your trained Week 14 model:

```text
tiny GPT, greedy, 57 new tokens: identical output = True
'ROMEO:\nThe shall be so so the sound of the should be the\nshould '
median time: uncached 261 ms, cached 252 ms (1.0x) -- tiny model, short context, small gain
```

**What just happened?**

- **The cache is exact.** Greedy decoding produced token-for-token identical output with and without it. A KV cache is an optimisation, not an approximation, and this equality is the test to write whenever you touch inference code. `test_week15.py` also checks that seeded sampling matches, and that the cache refuses to overflow.
- **No speed-up here.** With a 64-token context and a model of under a million parameters, recomputing the context costs almost nothing compared with Python's per-step overhead. The cache pays off when contexts are long, so Step 2 makes them long.

### Step 2 — Where the cache pays off (10 min)

A randomly initialised GPT with a 1,024-token context, 6 layers and d_model 384 generates 496 tokens after a 16-token prompt, timing every step:

```text
random GPT (11.1M params), 16-token prompt, 496 new tokens
uncached: total 68.7 s; step 10 16.3 ms, last step 250.3 ms
cached:   total 5.2 s; prefill 15.5 ms, step 10 8.9 ms, last step 12.0 ms
speed-up over the whole generation: 13.2x
KV cache for this model at 1,024 tokens: 18.00 MiB allocated, formula 18.00 MiB (fp32)
```

Open `labs/week_15/output/day073_per_step.png`. Pale lines are individual steps; bold lines are rolling medians over 25 steps. The blue (uncached) median climbs steadily from about 20 ms to 250 ms; the orange (cached) median stays flat near 10 ms.

**What just happened?**

- **Uncached step time grows linearly with context**: 16 ms at step 10, 250 ms by the end, because step t reprocesses all t tokens. **Cached step time stays flat** at about 9–12 ms, because each step processes one token. Its attention over the cache does grow, but at this size it's invisible next to the fixed per-step costs.
- **13× faster overall, not 250×.** The uncached run does roughly 250 times more token-work by the end, but processing 500 tokens in one pass is far more efficient per token than processing one. That's prefill's advantage, and it's why TTFT grows more slowly than the prompt length would suggest. On a GPU, with even more parallel hardware, the gap between "many tokens per pass" and "one token per pass" is wider still.
- **The cache's memory matched the formula exactly**: 2 × 6 layers × 6 heads × 64 × 1,024 tokens × 4 bytes = 18 MiB in fp32.

### Step 3 — The formula vs transformers (5 min)

Run SmolLM2-135M-Instruct over 500 tokens of `SYLLABUS.md` in fp32, and add up the bytes in the cache transformers returns:

```text
SmolLM2 cache type DynamicCache, layer 0 keys shape (1, 3, 500, 64), seq length 500
500 tokens, fp32: DynamicCache holds 23,040,000 bytes; formula 2 x 30 x 3 x 64 x 500 x 1 x 4 = 23,040,000
```

**What just happened?**

- **transformers 5 returns the cache as `out.cache`**, a `DynamicCache` holding one entry per layer with `.keys` and `.values` tensors. The forward argument to pass it back is `cache=`. The older `past_key_values` name still works with a deprecation warning: the kind of API change Day 71 warned about.
- **The keys have 3 heads, not 9.** SmolLM2 uses GQA: 9 query heads share 3 KV heads, so the cache is a third of the MHA size. The byte count matches the formula exactly.
- **`DynamicCache` grows as it goes** (it concatenates new keys onto old), whereas your `KVCache` preallocates. Serving engines go further: Day 107's PagedAttention allocates the cache in fixed-size blocks, like virtual memory pages, so many sequences of unpredictable length can share GPU memory without fragmentation.

### Step 4 — Prefill vs decode on a real model: TTFT and TPOT (10 min)

For prompts of 64, 256 and 1,024 tokens: time the prefill (median of three), then time ten decode steps using the cache it returned (median):

```text
 prompt  TTFT (prefill)  TPOT (decode)  prefill tok/s
     64          449 ms        99.2 ms            143
    256         1371 ms       123.3 ms            187
   1024         7311 ms       177.1 ms            140

generate 48 tokens: use_cache=True 6.2 s, use_cache=False 14.0 s; identical tokens = True
```

**What just happened?**

- **TTFT grows roughly in proportion to prompt length**: 16 times the tokens took 16 times as long. On this CPU, prefill runs at a steady 140–190 tokens per second, the signature of compute-bound work. A long prompt directly delays the first token, which is why prompt length and RAG context size (Day 77) are latency decisions.
- **TPOT is far less sensitive to the prompt length.** It rose from 99 to 177 ms as the cache grew from 64 to 1,024 tokens, because each step reads more cached K and V. Decode cost is mostly reading the model, plus a growing term for reading the cache.
- **One decode step processes 1 token in about 100–180 ms, while prefill processes 1,024 tokens in 7.3 s (about 7 ms each).** Per token, decode is 15–25 times less efficient on this machine. That's arithmetic intensity at work.
- **`generate` with `use_cache=False` was over twice as slow** for only 48 new tokens with identical output. The default is on, and you'd only turn it off to debug.

### Step 5 — Decode throughput vs batch size (5 min)

Run the same 128-token prompt as a batch of 1, 4, 16 and 64 sequences, and time one decode step for the whole batch:

```text
batch  ms per decode step  tokens/s
    1            137.5 ms         7   (1.0x the batch-1 step time)
    4            128.8 ms        31   (0.9x the batch-1 step time)
   16            333.3 ms        48   (2.4x the batch-1 step time)
   64            329.6 ms       194   (2.4x the batch-1 step time)
```

**What just happened?**

- **Four sequences cost the same as one.** The weights are read once per step whatever the batch size, so the extra tokens were nearly free.
- **64 sequences took 2.4 times as long as one but produced 64 tokens**: throughput rose 28-fold, from 7 to 194 tokens per second. That's the batching lever from Learn §4, and the economic basis of every LLM-serving system.
- **The numbers are noisy** (16 and 64 took the same time): a small fp32 model on a busy CPU, where Python overhead is a large part of each step. The shape of the result is what transfers to GPUs (Month 6).

### Step 6 — KV memory for real models (5 min)

Apply the formula, in bf16, to SmolLM2 and to the published architectures of Qwen3-0.6B (from its `config.json`) and the Llama 3 models (from Table 3 of the Llama 3 paper):

```text
model                                     per token    8K x1  128K x1   8K x32
SmolLM2-135M (30L, 3 KV heads, hd 64)         22 KiB   0.18 G    2.8 G    5.6 G
Qwen3-0.6B (28L, 8 KV heads, hd 128)         112 KiB   0.88 G   14.0 G   28.0 G
Llama 3 8B (32L, 8 KV heads)                 128 KiB   1.00 G   16.0 G   32.0 G
Llama 3 70B (80L, 8 KV heads)                320 KiB   2.50 G   40.0 G   80.0 G
Llama 3 405B (126L, 8 KV heads)              504 KiB   3.94 G   63.0 G  126.0 G

Llama 3 8B attention variants at 128K tokens, batch 1:
  MHA (32 KV heads)               64.0 GiB
  GQA (8 KV heads, as shipped)    16.0 GiB
  MQA (1 KV head)                  2.0 GiB
```

(G is GiB, 2³⁰ bytes.)

**What just happened?**

- **The cache can outweigh the model.** Qwen3-0.6B's weights are about 1.2 GB in bf16, but 32 users at 8K tokens need 28 GiB of cache. For serving, the KV cache, not the weights, usually decides how many users fit on a GPU.
- **Layers × KV heads × head_dim is what counts**, not parameter count. The 0.6B Qwen3 needs nearly as much cache per token as the 8B Llama, because it has 28 layers with the same 8 KV heads of 128 dimensions.
- **GQA is a 4× saving for Llama 3 8B, and MQA would be 32×.** At 128K context, MHA would need 64 GiB for a single sequence, four times the 8B model's 16 GB of weights.
- **Long context is expensive.** Advertised 128K or 1M contexts (Day 72) are real, but at 128K each Llama 3 70B user needs 40 GiB of cache. That's why providers price long context separately and why retrieval (Day 77) is often cheaper than stuffing documents into the prompt (Day 78).

### Step 7 — The roofline in numbers (10 min)

`decode_intensity` counts FLOPs and bytes for a decode step: 2 FLOPs per parameter per sequence, the weights read once, and optionally each sequence's KV cache read plus its attention arithmetic (about 4 × layers × d_model × context FLOPs):

```python
def decode_intensity(n_params, batch, bytes_per_param=2, kv_bytes_per_seq=0.0, attn_flops_per_seq=0.0):
    flops = batch * (2 * n_params + attn_flops_per_seq)
    return flops / (n_params * bytes_per_param + batch * kv_bytes_per_seq)
```

For Llama 3 8B on an H100:

```text
ridge point: 295 FLOP/byte
batch  intensity (no KV)  intensity (+8K KV each)  bound
    1                  1                      1.2  memory
    8                  8                      6.6  memory
   64                 64                     15.4  memory
  256                256                     17.9  memory
  512                512                     18.4  memory

Llama 3 8B, batch 1: reading 16 GB of bf16 weights at 3.35 TB/s takes 4.8 ms -> at most 209 tokens/s, while the GPU's arithmetic would allow 61,582.
```

**What just happened?**

- **At batch 1, intensity is 1 FLOP per byte** against a ridge point of 295. Bandwidth allows at most 209 tokens per second; the arithmetic units could do 61,582. Decode at batch 1 uses about 0.3% of the GPU's compute.
- **Ignoring the KV cache, batching would reach the ridge point** at a batch of about 300. That's the idealised argument for batching.
- **With an 8K-token context per sequence, intensity saturates at about 19.** Each sequence reads its own 1 GiB of cache every step, and that doesn't amortise across the batch. Past about 16 sequences, cache reads outweigh weight reads. Decode with long contexts stays memory bound at *any* batch size.
- **The practical consequences** shape Month 6:
  - Shrink the bytes: quantise weights (Day 101) and the cache; use GQA or MLA.
  - Batch as many sequences as memory allows: continuous batching and PagedAttention (Day 107).
  - Get more than one token from each read of the weights: speculative decoding (Day 108).
  - Measure TTFT and TPOT separately (Day 109).

## Reflect (15 min)

### Check your understanding

1. Define prefill and decode. Which is compute bound and which is memory-bandwidth bound, and why?
2. Why is caching keys and values exact rather than an approximation?
3. Your cached GPT produced garbage after you "optimised" it, but no error. Name the most likely bug.
4. Compute the bf16 KV cache for a model with 40 layers, 8 KV heads and head_dim 128, at 32K tokens for 10 users.
5. Llama 3 70B has 64 query heads and 8 KV heads. How big would its KV cache be with MHA, relative to the shipped model?
6. Why does arithmetic intensity at batch 1 come to about 1 FLOP per byte in bf16?
7. In Build Step 7, why did intensity stop rising at about 19 when each sequence had 8K tokens of context?
8. A product manager wants lower TTFT for long documents. Another wants faster streaming. Which phase does each request target, and name one technique for each.

<details>
<summary>Answers</summary>

1. Prefill processes the whole prompt in one pass, using each weight once per prompt token per read, so it has high arithmetic intensity and is compute bound. Decode generates one token per step per sequence, using each weight read for only one token's worth of arithmetic, so it's bound by memory bandwidth.
2. Under causal masking, a token's keys and values at every layer depend only on that token and the ones before it. Adding later tokens can't change them, so caching them gives identical results (Step 1 checked this).
3. Positions: the new token was given position 0 (or the prompt's length plus the wrong offset) instead of its absolute position. A wrong mask alignment is the second suspect.
4. 2 × 40 × 8 × 128 × 32,768 × 10 × 2 bytes = 53,687,091,200 bytes = 50 GiB. (5 GiB per user.)
5. 8 times larger: 64 KV heads instead of 8. At 128K tokens that's 320 GiB instead of 40 GiB per sequence.
6. Each parameter is read once (2 bytes in bf16) and used for one multiply-add (2 FLOPs) for the one token being generated: 2 FLOPs / 2 bytes = 1.
7. The weights are shared by the batch, but each sequence's 1 GiB cache is read every step for that sequence alone. As the batch grows, cache bytes grow in proportion to the batch, just like FLOPs, so the ratio stops improving. It approaches (2 × params + attention FLOPs) / KV bytes per sequence, about 19.
8. TTFT is prefill: shorten or cache the prompt (prefix caching), retrieve fewer chunks, use more compute or chunked prefill. Streaming speed is TPOT, decode: quantise weights and cache, speculative decoding, smaller models, GQA/MLA, or lighter batching for latency-sensitive traffic.

</details>

### Journal prompt

You probably know the difference between bandwidth-bound and CPU-bound workloads from operating databases, storage or networks. Write half a page mapping that experience to LLM serving: what's the equivalent of a cache hit, of connection pooling (batching), and of a "hot partition" (one very long context)? Where does the analogy break?

### Study with NotebookLM

Add this session file and [`labs/week_15/kv_cache.py`](../../../labs/week_15/kv_cache.py) to your **Week 15** notebook, along with Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102), and the GQA paper by Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).

Prompts:

- "Using my notes, give me five KV-cache memory problems with different models, context lengths and batch sizes. Check my answers step by step."
- "Explain the roofline model with an analogy from storage systems, then tell me where the analogy is misleading."
- "According to the GQA paper, how much quality is lost going from MHA to GQA to MQA, and how was GQA obtained from existing checkpoints?"

## Stretch goals (optional)

1. **Sliding-window cache.** Modify `KVCache` to keep only the last W positions (a ring buffer) and mask accordingly. Check that with W ≥ the sequence length the output is unchanged, then measure memory with W = 128.
2. **Quantised cache.** Store K and V as int8 with one scale per head and token, dequantising when used. How much memory does it save, and how much do the logits change on your Week 14 model?
3. **Prefix caching.** Build a cache for a fixed system prompt once, then copy it for several different user prompts. Measure the TTFT saving on SmolLM2 with a 300-token system prompt.

## Further reading

- Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) (2022).
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) (2023).
- Shazeer, [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (2019), introducing MQA.
- DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434) (2024), introducing multi-head latent attention.
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (2023), the vLLM paper (Day 107).
- Williams, Waterman and Patterson, [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785) (2009).
- Hugging Face, [Caching](https://huggingface.co/docs/transformers/main/en/cache_explanation) in the transformers documentation.

## New terms

prefill, decode, time to first token (TTFT), time per output token (TPOT), inter-token latency, KV (key-value) cache, KV-cache memory formula, multi-query attention (MQA), multi-head latent attention (MLA), sliding-window attention cache, arithmetic intensity, ridge point, roofline model, memory-bandwidth bound, compute bound, continuous batching (preview), PagedAttention (preview), prefix caching
