# Day 63 — Attention from scratch: queries, keys, values, scaled dot-product, causal masking

> **Month 4 · Week 13 · Session 63 of 120** · ~2 hours
> **Prerequisites:** Day 62 (next-token prediction, softmax and cross-entropy), Day 23 (PyTorch tensors and broadcasting), Day 32 (RNNs and why attention was needed)
> **You will leave with:** a 15-line scaled dot-product attention function with causal and padding masks that matches PyTorch's fused kernel to 1e-6, plus tests proving that future tokens can't leak into past positions.

## Learning objectives

- **Explain** attention as a soft, differentiable dictionary lookup, and say what the query, key and value each represent.
- **Implement** scaled dot-product attention with a causal mask and a padding mask in PyTorch, and verify it against `torch.nn.functional.scaled_dot_product_attention`.
- **Derive** why the scores are divided by √d_k, and demonstrate the softmax saturation it prevents.
- **Test** causality: changing token *t* must not change any output before *t*.
- **Estimate** the memory and time cost of attention as a function of sequence length, and say what FlashAttention changes and what it doesn't.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 62 |
| 0:10–0:50 | Learn | Why attention; Q, K, V; the formula; scaling; masks; self vs cross-attention; cost |
| 0:50–1:45 | Build | Four tokens by hand, the scaling experiment, parity with PyTorch, causality test, timing |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. A model's validation loss is 1.10 nats/token. What's its perplexity?
2. What value should a freshly initialised model's loss start at, for a vocabulary of 65?
3. Your bigram model can only look one character back. Name one pattern in English text it can't possibly capture.
4. `softmax([2, 1, 0])` is roughly `[0.67, 0.24, 0.09]`. What is `softmax([20, 10, 0])`, roughly?

<details>
<summary>Answers</summary>

1. exp(1.10) ≈ 3.0.
2. ln 65 ≈ 4.17 nats.
3. Anything longer than two characters: matching a closing quote to its opening quote, spelling a long word consistently, keeping a speaker's name across a line break, subject–verb agreement across a clause.
4. About `[0.99995, 0.00005, 0.000000002]`: essentially one-hot. Multiplying the inputs by 10 makes softmax much "sharper". Remember this for the √d_k discussion.

</details>

## Learn (40 min)

### 1. The problem attention solves

Day 62's bigram sees one token of context. To predict well, a model must be able to use *any* earlier token: the opening quote 40 characters back, the variable name defined 300 tokens ago, the question at the start of the prompt. Before 2017 the dominant approach was the **recurrent neural network (RNN)** you met on Day 32, which reads tokens one at a time and squeezes everything so far into a fixed-size hidden state. That has two problems. Information from far back must survive many squeezes (it often doesn't), and step *t* can't start until step *t − 1* is done, so training can't be parallelised across the sequence.

**Attention** replaces the squeeze with direct access. At every position, the model computes a weighted average over the representations of *all* the positions it's allowed to see, with weights it computes on the fly from the content. Every position is one step away from every other, and all positions are computed at once as matrix multiplications, which is exactly what GPUs are good at.

### 2. Queries, keys and values

The standard mental model is a **soft dictionary lookup**. A Python `dict` does a hard lookup: compare your key against stored keys, return the one value whose key matches exactly. Attention does a soft one: compare your **query** against *every* stored **key**, turn the similarity scores into weights that sum to 1, and return the weighted average of all the **values**.

Each token's vector `x_i` is projected three ways by three learned matrices:

- **Query** `q_i = x_i W_Q`: "what am I looking for?"
- **Key** `k_j = x_j W_K`: "what do I contain, for matching purposes?"
- **Value** `v_j = x_j W_V`: "what do I hand over if you attend to me?"

Why three projections instead of using `x` directly? Because what a token *is looking for* and what it *advertises* can differ. In "The pod was evicted", the verb "evicted" may need to find its subject; the subject "pod" needs a key that says "I'm a noun that can be evicted", and a value that carries what the verb should learn about it. Separating them lets the model learn those roles. In practice you shouldn't expect heads to learn such clean grammatical roles, but some do learn recognisable patterns (attending to the previous token, to the matching bracket, to the start of the sequence).

> **Infra analogy.** It resembles a service mesh routing a request by label selectors, except every backend matches *partially*: each one gets a share of the request proportional to how well its labels match, and the reply is the blend of all their responses. **Where it breaks:** a mesh routes to one backend; attention always blends all visible positions, and the "labels" (keys) and the selector (query) are learned, not configured.

### 3. The formula

Stack the queries, keys and values for a sequence of T tokens into matrices Q (T × d_k), K (T × d_k) and V (T × d_v). Then:

```
Attention(Q, K, V) = softmax( Q Kᵀ / √d_k + M ) V
```

In words:

1. `Q Kᵀ` is a T × T matrix of **scores**: entry (i, j) is the dot product of query i with key j, a measure of how well they match.
2. Divide by √d_k (next section).
3. Add the mask M: 0 where attention is allowed, −∞ where it's forbidden.
4. Softmax each *row* so the weights for query i are non-negative and sum to 1. These are the **attention weights**.
5. Multiply by V: output i is the weighted average of the value vectors, using row i's weights.

That's **scaled dot-product attention**, from Vaswani et al. (2017). It has no learned parameters of its own: all the learning is in the projections that produce Q, K and V (and the output projection you'll add tomorrow). In code:

```python
def scaled_dot_product_attention(q, k, v, mask=None, causal=False):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)    # (..., T_q, T_k)
    if causal:
        cm = causal_mask(q.size(-2), k.size(-2), device=q.device)
        mask = cm if mask is None else (mask & cm)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # exp(-inf) = 0
    weights = torch.softmax(scores, dim=-1)                # rows sum to 1
    return weights @ v, weights
```

The `...` in the shapes means the same code works for a single sequence `(T, d)`, a batch `(B, T, d)`, or a batch of heads `(B, H, T, d)`: `@` and `transpose(-2, -1)` act on the last two dimensions and broadcast over the rest.

### 4. Why divide by √d_k?

Suppose the entries of q and k are independent with mean 0 and variance 1. Their dot product is a sum of d_k terms, each with variance 1, so **the dot product has variance d_k** and standard deviation √d_k. With d_k = 64, raw scores typically range over ±8 or more, and the warm-up showed what softmax does to inputs that far apart: it becomes almost one-hot.

A near-one-hot softmax has two costs. The model attends to one position and ignores the rest, regardless of what it learned. Worse, the softmax's gradient is nearly zero when it saturates, so the projections that produced the scores stop learning. Dividing by √d_k brings the scores back to variance 1 whatever the head size, keeping the softmax in its responsive range at initialisation. The lab measures it: with d_k = 1024, unscaled attention puts 97% of the weight on a single key on average; scaled, it's about 11%.

(Some recent models use a different scale or normalise the queries and keys first, "QK-norm", for training stability at scale. The principle is the same: keep the scores in a range where softmax has useful gradients.)

### 5. Masks

A mask says which (query, key) pairs are allowed. Setting forbidden scores to −∞ before the softmax makes their weights exactly 0, and the remaining weights still sum to 1.

**Causal mask.** A language model trained on next-token prediction must not see the token it's predicting. With teacher forcing (Day 62) every position in the window is trained at once, so position 3 must not attend to positions 4, 5, … or it could simply copy the answer. The **causal mask** (also "look-ahead mask") is lower-triangular: query i may attend to keys j ≤ i. Decoder-only models like GPT, Llama and SmolLM2 use it everywhere.

```
          The  pod  was  evicted
The        1    0    0    0
pod        1    1    0    0
was        1    1    1    0
evicted    1    1    1    1
```

**Padding mask.** When you batch sequences of different lengths, the short ones are padded with filler tokens. A **padding mask** stops every query from attending to those positions. Hugging Face tokenizers return it as `attention_mask` (1 = real token, 0 = padding).

**One subtlety you'll need on Day 73.** During generation with a KV cache, you process *one new query* against *all* the keys so far: T_q = 1 and T_k = 50, say. The new query must see all 50 keys. A mask built with plain `tril` on a 1 × 50 matrix would let it see only key 0. Our `causal_mask(t_q, t_k)` aligns the triangle to the bottom-right (`tril(diagonal=t_k - t_q)`) so the last query always sees every key. PyTorch's fused `F.scaled_dot_product_attention(..., is_causal=True)` aligns it to the *top-left* when T_q ≠ T_k (its documentation says so), so for cached decoding you pass an explicit mask instead. The test `test_explicit_mask_with_more_keys_than_queries_matches_torch` checks this case.

### 6. Self-attention and cross-attention

When Q, K and V all come from the same sequence, it's **self-attention**: the sequence looks at itself. That's all a decoder-only model uses. When the queries come from one sequence and the keys and values from another, it's **cross-attention**. The original transformer used it so the translation being generated (queries) could look at the encoded source sentence (keys and values). Whisper's decoder cross-attends to the encoded audio. You'll meet this family on Day 72.

### 7. The cost: quadratic in sequence length

The score matrix is T × T, per head, per sequence. Doubling the context quadruples it. For 8 heads in fp32 (4 bytes), one sequence at T = 2,048 needs 8 × 2,048² × 4 B ≈ 134 MB just for the scores, and at T = 32,768 it would be 34 GB. The compute grows the same way: about 4 · T² · d floating-point operations per layer for `QKᵀ` and `weights·V`.

Two things to know:

- **FlashAttention** (Dao et al., 2022) computes exactly the same result without ever storing the full T × T matrix: it processes keys in tiles and keeps a running softmax, so memory is linear in T. It's faster mainly because it avoids round-trips to GPU memory. The *compute* is still quadratic. PyTorch's `F.scaled_dot_product_attention` picks a fused kernel like this automatically when one is available.
- The quadratic cost is why long context is expensive, and why so many variants exist (sliding-window attention, sparse attention, linear attention, state-space models). You'll see some on Day 72.

> **In production.** When an inference server advertises "128k context", attention cost is one reason long prompts are slow and expensive. The other is the KV cache, which grows linearly with context and often dominates GPU memory. Day 73 does that arithmetic.

## Build (55 min)

The module is [`labs/week_13/attention.py`](../../../labs/week_13/attention.py), the script is [`labs/week_13/day_063_attention.py`](../../../labs/week_13/day_063_attention.py), and the tests are in [`labs/week_13/test_attention_and_blocks.py`](../../../labs/week_13/test_attention_and_blocks.py).

```bash
uv run python labs/week_13/day_063_attention.py
```

It takes about 10–15 seconds. Write `attention.py` yourself first from the formula in Learn §3, then compare.

### Step 1 — Four tokens by hand (10 min)

Make up 8-dimensional embeddings for "The pod was evicted", project them to 4-dimensional q, k and v with random matrices, and run causal attention:

```text
causal mask (1 = may attend):
 tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
attention weights (rows = queries, columns = keys):
  The      1.00 0.00 0.00 0.00
  pod      0.25 0.75 0.00 0.00
  was      0.31 0.26 0.42 0.00
  evicted  0.08 0.29 0.09 0.54
row sums: [1.0, 1.0, 1.0, 1.0]
output shape: (4, 4)
```

**What just happened?** Every row sums to 1, and everything above the diagonal is exactly 0. The first token can only attend to itself, so its weight is 1.00 and its output is just its own value vector. "evicted" spreads its attention over all four tokens. The weights are meaningless here because the projections are random; training is what makes them useful. The heatmap is saved as `labs/week_13/output/day063_attention_weights.png`.

### Step 2 — The scaling experiment (10 min)

Draw 64 random queries and 64 random keys with unit-variance entries, for several head sizes. Measure the score spread and the average largest attention weight, with and without scaling:

```text
  d_k  std(q.k)  std(q.k)/sqrt(d_k)  max weight unscaled  max weight scaled
   16       4.0                1.01                0.606              0.123
   64       8.0                1.00                0.779              0.102
  256      16.6                1.04                0.901              0.119
 1024      32.2                1.01                0.967              0.106
(uniform over 64 keys would be 0.016; entropy of scaled d_k=1024 weights: 3.69 nats vs ln(64) = 4.16)
```

**What just happened?** The score standard deviation is √d_k (4, 8, 16, 32), exactly as derived. Without scaling, the softmax gets more and more peaked as heads get bigger: at d_k = 1024 the top key gets 97% of the weight on average. With scaling, the behaviour is the same for every head size: the top key gets about 10–12%, and the entropy stays close to the uniform maximum. That size-independence is the point: you can change the head size without retuning the initialisation.

### Step 3 — Parity with PyTorch (10 min)

```python
q, k, v = (torch.randn(2, 4, 16, 32) for _ in range(3))     # (batch, heads, T, d)
ours, _ = scaled_dot_product_attention(q, k, v, causal=True)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

```text
max |ours - torch| causal: 4.77e-07
max |ours - torch| padding mask: 4.77e-07
```

**What just happened?** Our 15 lines and PyTorch's fused kernel agree to within float32 rounding (about 5 × 10⁻⁷), for both a causal mask and a padding mask that hides the last 3 keys of the second sequence. PyTorch's boolean `attn_mask` uses the same convention as ours: `True` means "may attend". From now on, use the fused function in real models and keep yours as the readable reference.

### Step 4 — Causality test (10 min)

The most important property of a causal language model is that it can't cheat. Test it directly: run attention over 10 tokens, change only token 7, and see which outputs change.

```text
positions whose output changed: [7, 8, 9]
```

**What just happened?** Positions 0–6 are untouched: they can't see token 7. Positions 7, 8 and 9 can. `test_future_tokens_do_not_affect_past_outputs` asserts this. Write the same test for any model you build; a leaky mask gives a model that trains to a suspiciously low loss and then generates garbage, because at generation time the "future" isn't there to copy.

### Step 5 — Watch it go quadratic (10 min)

Time our function and PyTorch's on one sequence with 8 heads of size 64:

```text
     T  scores MB (fp32, 1 seq)  ours ms  torch ms
   256                      2.1      4.0       0.9
   512                      8.4     16.3       3.9
  1024                     33.6     85.4      12.1
  2048                    134.2    319.7      47.1
```

**What just happened?** Your timings will differ (these come from a shared 4-thread CPU and vary by ±50% between runs), but the shape won't. Each doubling of T roughly quadruples the score memory and the time of our version. PyTorch's kernel is several times faster at every length because it fuses the steps and avoids materialising intermediate tensors, but it still grows faster than linearly. Long context costs real compute.

### Step 6 — Run the tests (5 min)

```bash
uv run pytest labs/week_13/test_attention_and_blocks.py -q -k "mask or torch or future"
```

These cover the mask shape (including the cached-decoding case with more keys than queries), parity with `F.scaled_dot_product_attention` with and without a causal mask, and the causality property. The rest of the file tests tomorrow's code.

## Reflect (15 min)

### Check your understanding

1. In your own words, what do the query, key and value of a token represent? Why use three separate projections?
2. q and k have 128 independent unit-variance entries each. What's the standard deviation of q·k, and what happens to the softmax if you don't scale?
3. Why does a language model trained with teacher forcing need a causal mask, but a model that classifies whole sentences (like BERT, Day 72) doesn't?
4. You batch three prompts of lengths 5, 12 and 9. What mask(s) do you need, and what would go wrong without the padding mask?
5. Attention over 8,192 tokens versus 1,024: by what factor does the score matrix grow? Does FlashAttention change that factor for compute, for memory, or both?
6. During cached decoding, one new query attends to 100 cached keys. Why is `torch.ones(1, 100).tril()` the wrong mask?

<details>
<summary>Answers</summary>

1. The query is what the token is looking for, the key is what it offers for matching, and the value is the information it passes on when attended to. Separate projections let the model learn different representations for "searching", "being found" and "content".
2. √128 ≈ 11.3. Unscaled, the softmax saturates toward one-hot: attention locks onto one position and gradients through the softmax become tiny, slowing learning.
3. With teacher forcing every position is trained at once on the true text, so without a mask position t could attend to token t + 1, the very token it's asked to predict. BERT is trained to fill in masked tokens using context on both sides, and classification uses the whole sentence, so bidirectional attention is the point.
4. A causal mask (if it's a decoder) combined with a padding mask hiding the pad positions in the shorter prompts. Without the padding mask, real tokens attend to filler, which changes their outputs depending on what else is in the batch: the same prompt gives different answers at different batch sizes.
5. (8,192 / 1,024)² = 64×. FlashAttention keeps compute quadratic (still 64×) but makes memory linear by never storing the full matrix.
6. `tril()` on a 1 × 100 matrix keeps only column 0, so the new query could see only the first key. The mask must be aligned to the bottom-right (`tril(diagonal=99)`), giving all ones: the newest query may see everything up to itself.

</details>

### Journal prompt

Explain attention to a colleague who knows Kubernetes but not ML, without using the words "query", "key" or "value". Then, in two sentences, explain what the causal mask prevents and how you would test for it in a code review.

### Study with NotebookLM

Add to your **Week 13** notebook: this session file; Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/); Lilian Weng, [Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/).

Prompts:

- "Walk me through scaled dot-product attention for three tokens with 2-dimensional queries and keys that you choose. Show every number, then ask me to compute the next one."
- "Where in my Day 63 notes do I use bottom-right versus top-left causal mask alignment, and why does it matter for a KV cache?"
- "Compare attention and RNNs on three axes: path length between distant tokens, parallelism during training, and cost per token at generation time."

## Stretch goals (optional)

1. **Attention with a learned temperature.** Replace `1/√d_k` with a learnable scalar initialised to it. Does it drift during training on Day 67's model? (Come back after Day 67.)
2. **Online softmax.** Implement attention that processes keys in blocks of 64, keeping a running max and sum (the core trick in FlashAttention), and verify it matches `scaled_dot_product_attention` to 1e-5 without ever building the T × T matrix.
3. **Cross-attention.** Use your function with queries from one random sequence of length 5 and keys/values from another of length 9. What mask, if any, makes sense?

## Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017), Section 3.2. You'll read the whole paper on Day 65.
- Bahdanau, Cho and Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014), the paper that introduced attention for RNNs.
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).
- PyTorch, [`torch.nn.functional.scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), including the reference implementation and the mask-alignment note.
- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (2022).

## New terms

recurrent neural network (RNN), query, key, value, attention scores, attention weights, scaled dot-product attention, softmax saturation, causal mask (look-ahead mask), padding mask, self-attention, cross-attention, quadratic attention cost, FlashAttention, QK-norm
