# Day 64 — The transformer block: multi-head attention, MLP, residuals, LayerNorm, positional encodings (RoPE)

> **Month 4 · Week 13 · Session 64 of 120** · ~2 hours
> **Prerequisites:** Day 63 (scaled dot-product attention and masks), Day 23 (`nn.Module`, `nn.Linear`), Day 26 (normalisation and initialisation)
> **You will leave with:** a complete transformer block (multi-head attention, MLP or SwiGLU, residuals, pre-LN or post-LN) whose attention matches `nn.MultiheadAttention`, and a rotary position embedding (RoPE) implementation that you have tested for its relative-position property.

## Learning objectives

- **Implement** multi-head attention as one projection plus a reshape, and verify it against `torch.nn.MultiheadAttention`.
- **Assemble** a transformer block from attention, a feed-forward network, residual connections and LayerNorm, and explain the difference between pre-LN and post-LN.
- **Count** a block's parameters by hand and explain the "12·d²" rule of thumb.
- **Demonstrate** that self-attention without positional information can't see word order.
- **Compare** sinusoidal, learned and rotary positional encodings, and **test** that RoPE attention scores depend only on relative position.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 63 |
| 0:10–0:55 | Learn | Multi-head attention; the MLP; residuals; LayerNorm and RMSNorm; pre-LN vs post-LN; positions |
| 0:55–1:45 | Build | MHA parity, parameter counts, permutation test, sinusoidal and RoPE, pre-LN vs post-LN |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Write the scaled dot-product attention formula from memory.
2. What's the shape of the score matrix for a batch of 4 sequences, 8 heads, 512 tokens?
3. Does scaled dot-product attention have any learnable parameters?
4. If you shuffle the order of the words in a sentence and run attention *without* a causal mask, what happens to the outputs?

<details>
<summary>Answers</summary>

1. `softmax(Q Kᵀ / √d_k + M) V`.
2. (4, 8, 512, 512).
3. No. The learnable parameters are in the projections that create Q, K and V (and the output projection).
4. The same outputs come out, shuffled in the same way. Attention is a weighted average over a *set*; without position information it can't tell orders apart. You'll prove this in Step 3.

</details>

## Learn (45 min)

A transformer is a stack of identical **blocks**. Each block reads a sequence of vectors of size `d_model` and writes a sequence of the same shape. Inside, there are two **sub-layers**: attention, which moves information *between* positions, and a feed-forward network, which processes each position *on its own*. Residual connections and normalisation glue them together. Today you build every piece.

### 1. Multi-head attention

One attention operation computes one set of weights per query: one way of deciding what's relevant. Language needs several at once. While reading "evicted", the model may want to find the subject (what was evicted?), the previous token (for local syntax) and the reason given earlier (why?). **Multi-head attention (MHA)** runs `h` attention operations in parallel, each on its own smaller slice:

1. Project the input `x` (shape B × T × d) to Q, K and V, each B × T × d.
2. Split each into `h` **heads** of size `d/h`: reshape to B × T × h × (d/h), then transpose to B × h × T × (d/h).
3. Run scaled dot-product attention on all heads at once (the `...` dimensions from Day 63 handle it).
4. Concatenate the heads back to B × T × d and apply an **output projection** `W_O`, which lets the heads' results mix.

In code, step 1 is one big linear layer and step 2 is just a reshape:

```python
q, k, v = self.qkv(x).split(d, dim=-1)                       # one Linear(d, 3d)
q, k, v = (z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
out, _ = scaled_dot_product_attention(q, k, v, causal=True)  # (B, h, T, head_dim)
out = out.transpose(1, 2).reshape(b, t, d)                   # concatenate the heads
return self.proj(out)
```

Splitting d into h heads costs nothing extra: the projection matrices are the same size whether you use 1 head or 12. GPT-2 small uses d = 768 with 12 heads of 64; SmolLM2-135M uses d = 576 with 9 heads of 64.

Modern models often share keys and values across several query heads to shrink the KV cache: **grouped-query attention (GQA)**, or one shared K/V head for all queries, **multi-query attention (MQA)**. SmolLM2-135M has 9 query heads but only 3 key/value heads. Day 73 explains why that matters for inference.

### 2. The feed-forward network (MLP)

After attention has gathered information from other positions, each position is processed independently by a small two-layer network, the **feed-forward network (FFN)**, usually just called the **MLP** (multilayer perceptron):

```
MLP(x) = W_down · GELU(W_up · x)       with W_up: d → 4d, W_down: 4d → d
```

The 4× expansion is a convention from the original paper. **GELU** (Gaussian error linear unit) is a smooth version of ReLU used by GPT-2 and BERT. Roughly two-thirds of a block's parameters are here, and interpretability research suggests that MLPs store much of a model's factual associations, while attention moves information around.

Most current open models (Llama, Qwen, Mistral, Gemma, SmolLM2) use a **gated** variant, **SwiGLU** (Shazeer, 2020):

```
SwiGLU(x) = W_down · ( SiLU(W_gate · x) ⊙ (W_up · x) )
```

One branch computes a "gate" between roughly 0 and 1 (SiLU, also called Swish, is `x · sigmoid(x)`), the other computes content, and they're multiplied element-wise (⊙). With three matrices instead of two, the hidden size is reduced to about (8/3)·d to keep the parameter count the same. SmolLM2-135M's config says `intermediate_size: 1536` for `hidden_size: 576`: exactly 8/3 × 576. Shazeer's paper found gated variants give better quality at equal parameters; the paper famously offers no explanation of why.

### 3. Residual connections

Each sub-layer's output is *added* to its input instead of replacing it:

```
x = x + Attention(x)
x = x + MLP(x)
```

Residual connections (popularised by ResNets for images) give gradients a direct path from the loss to every layer, which is what makes training dozens of layers possible. They also suggest a useful picture: the **residual stream**. Think of `x` as a shared channel running from the embeddings to the output. Each sub-layer *reads* from the stream and *writes* an update back into it. Attention writes information copied from other positions; the MLP writes the result of per-position computation. The final layer reads the stream to predict the next token.

> **Infra analogy.** The residual stream behaves like a request passing through a chain of middleware, where each middleware can *add* headers but never removes the original request. Anything a later stage needs from the original input is still there. **Where it breaks:** the updates are added vectors, not separate headers, so they overlap in the same dimensions, and later layers have to learn to untangle them.

### 4. LayerNorm and RMSNorm

Deep stacks are unstable if activations drift in scale. **Layer normalisation (LayerNorm)** fixes each position's vector to mean 0 and variance 1 across its d features, then applies a learned scale γ and shift β:

```
LayerNorm(x) = γ ⊙ (x − mean(x)) / sqrt(var(x) + ε) + β
```

Unlike batch normalisation (Day 26), it normalises each token on its own, so it behaves identically in training and inference and doesn't care about batch size or sequence length. That's why transformers use it.

Llama-style models use **RMSNorm** (root-mean-square normalisation, Zhang and Sennrich, 2019): it skips subtracting the mean and has no β, just `x / sqrt(mean(x²) + ε) · γ`. It's cheaper and works as well in practice. SmolLM2's config has `rms_norm_eps: 1e-05`, the ε in that formula.

### 5. Pre-LN vs post-LN

*Where* the normalisation sits matters more than you'd expect.

```
post-LN (original 2017 transformer, BERT):   x = LN(x + Sublayer(x))
pre-LN  (GPT-2 onwards, almost all LLMs):    x = x + Sublayer(LN(x)), plus one final LN before the output
```

In post-LN, the residual stream passes through a LayerNorm after every sub-layer, so there's no clean identity path from the output back to the input. Xiong et al. (2020) showed that at initialisation post-LN has large gradients for the parameters near the output, which is why the original transformer needed a careful learning-rate **warm-up** to train at all. Pre-LN keeps the residual path untouched (normalisation only on the branch), so gradients flow straight through, and it trains stably with less tuning. The trade-off is that pre-LN's residual stream grows in magnitude with depth (every block adds to it, nothing renormalises it), which is why pre-LN models need that final LayerNorm before the output head.

Be honest about what you can see on a laptop. In the lab, at 12 layers with d = 128, you'll see the growing residual stream clearly, but the gradient differences between the two arrangements are modest. The instabilities appear at larger depth, larger learning rates and without warm-up, which is exactly when they're expensive to discover.

### 6. Positions: attention can't see order

Attention is a weighted sum over a set. Shuffle the input positions and (without a causal mask) the outputs are shuffled the same way, with identical values: the operation is **permutation-equivariant**. "dog bites man" and "man bites dog" would look the same. (The causal mask breaks the symmetry a little, since each position sees a different-sized prefix, but models still learn much better with explicit positions.) There are three main ways to add position information.

**Sinusoidal encodings** (Vaswani et al., 2017). Add a fixed vector to each token embedding:

```
PE[pos, 2i]   = sin(pos / 10000^(2i/d))
PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
```

Each pair of dimensions is a sine wave at a different frequency, from fast (changes every token) to very slow (changes over thousands). It's like a binary counter's bits, but smooth. Nearby positions get similar vectors, and the encoding of position `pos + k` is a fixed linear function (a rotation) of the encoding of `pos`, which the authors hoped would make relative offsets easy to learn.

**Learned positional embeddings** (GPT-2, BERT). Just an `nn.Embedding(max_len, d)` added to the token embeddings, trained like everything else. Simple and effective, but the model knows nothing about positions beyond `max_len` (1,024 for GPT-2), so it can't run on longer inputs. You'll use these in your GPT on Day 66 because they're the simplest correct choice.

**Rotary position embedding (RoPE)** (Su et al., 2021). Used by Llama, Qwen, Mistral, Gemma, SmolLM2 and most current open models. Instead of adding anything to the embeddings, RoPE *rotates* each query and key, inside attention, by an angle proportional to its position. Treat the head's dimensions as d/2 pairs. Pair `i` at position `m` is rotated by angle `m·θ_i`, with `θ_i = base^(−2i/d)` (base 10,000 originally; SmolLM2 uses 100,000 and Llama 3 uses 500,000).

The key property follows from geometry. Rotating q by angle `mθ` and k by `nθ` and taking their dot product gives the same result as rotating q by `(m − n)θ` alone, because rotations preserve angles between vectors:

```
⟨R(mθ) q, R(nθ) k⟩ = ⟨R((m − n)θ) q, k⟩
```

In words: **the attention score between a query at position m and a key at position n depends only on the relative offset m − n**, not on where in the sequence they are. That's exactly the property you want for language (a verb relates to its subject 3 tokens back, wherever the sentence is), and it's why RoPE models can be extended to longer contexts with tricks that rescale the angles (position interpolation, NTK-aware scaling, YaRN). RoPE is applied to queries and keys only, never values, and it preserves vector lengths.

Implementation detail you'll hit when reading other code: there are two ways to pair dimensions. The RoPE paper pairs adjacent dimensions (0,1), (2,3), …; GPT-NeoX and Hugging Face's Llama implementation pair dimension i with i + d/2 ("rotate half"). They're equivalent up to a fixed permutation of the weights, but you can't mix them. The lab uses the rotate-half layout so it matches Hugging Face:

```python
def rope_cos_sin(seq_len, head_dim, base=10000.0, offset=0):
    inv_freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)   # θ_i
    pos = torch.arange(offset, offset + seq_len).float()
    angles = torch.outer(pos, inv_freq)                                     # m · θ_i
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()

def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin
```

The `offset` argument lets you compute angles for positions 100–109 without building a table from 0. You'll need it for the KV cache on Day 73.

Other approaches exist: **ALiBi** (attention with linear biases, used by BLOOM and MPT) adds a distance penalty directly to the scores, and some recent models mix layers with and without positional encoding. RoPE dominates today.

### 7. Putting it together, and counting parameters

A pre-LN block:

```python
class Block(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))
```

A GPT is: token embedding (+ positions) → N blocks → final LayerNorm → a linear **language-model head** projecting d to the vocabulary size → logits. You'll build exactly this on Day 66.

Counting parameters per block (ignoring biases): attention has four d × d matrices (Q, K, V, O) = 4d²; the MLP has d × 4d and 4d × d = 8d². Total **≈ 12·d² per block**. For GPT-2 small (d = 768, 12 layers): 12 × 768² × 12 ≈ 85M in the blocks, plus 50,257 × 768 ≈ 38.6M in the token embedding, ≈ 124M in total. That rule of thumb is how you sanity-check any model's size, and it feeds the compute estimates on Day 69.

## Build (50 min)

The module is [`labs/week_13/transformer.py`](../../../labs/week_13/transformer.py), the script is [`labs/week_13/day_064_transformer_block.py`](../../../labs/week_13/day_064_transformer_block.py), and the tests are in [`labs/week_13/test_attention_and_blocks.py`](../../../labs/week_13/test_attention_and_blocks.py).

```bash
uv run python labs/week_13/day_064_transformer_block.py
```

It takes a few seconds.

### Step 1 — Multi-head attention against PyTorch (10 min)

Build `MultiHeadAttention(d_model=64, n_heads=4)`, copy its weights into `nn.MultiheadAttention(64, 4, batch_first=True)` (its `in_proj_weight` is the same stacked Q/K/V matrix as our `qkv.weight`), and compare on the same input with a causal mask:

```python
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # True = BLOCKED here
expected, _ = ref(x, x, x, attn_mask=future, need_weights=False)
```

```text
max |ours - nn.MultiheadAttention| = 8.94e-08
```

**What just happened?** Identical to float rounding, which confirms the split-reshape-attend-concatenate-project recipe. Watch the mask convention: `nn.MultiheadAttention`'s boolean mask means `True` = *blocked*, the *opposite* of `F.scaled_dot_product_attention` (`True` = allowed). Mask-polarity bugs are among the most common transformer bugs, so always check which convention an API uses.

### Step 2 — A block and its parameter count (10 min)

```text
d_model=768: attention 2,362,368  MLP 4,722,432  LayerNorms 3,072  total 7,087,872
12·d² = 7,077,888  (weights only; biases and LayerNorm add the rest)
output shape for input (2, 16, 768): (2, 16, 768)
GELU MLP (4d hidden) params 4,718,592 vs SwiGLU (8d/3 hidden) params 4,718,592
```

**What just happened?** Work through attention by hand: `qkv` is 768 × 2,304 + 2,304 bias = 1,771,776, and `proj` is 768 × 768 + 768 = 590,592, totalling 2,362,368. The 12·d² rule is within 0.2%. The block preserves the input shape, so blocks stack. The SwiGLU with hidden size 2,048 (8/3 × 768) has exactly the same parameter count as the GELU MLP with 3,072: 3 × 768 × 2,048 = 2 × 768 × 3,072.

### Step 3 — Order is invisible without positions (5 min)

Permute 6 input positions and run non-causal attention:

```text
non-causal attention is permutation-equivariant: True
...but not once RoPE is added: False
```

**What just happened?** Without positions, shuffling the inputs just shuffles the outputs: the model has no idea of order. Load the same weights into an attention layer with RoPE and the equivalence breaks, because each token's query and key are now rotated according to where it sits.

### Step 4 — Sinusoidal encodings (5 min)

Open `labs/week_13/output/day064_positional_encodings.png`. The left panel shows the encoding: fast stripes in the low dimensions, slow ones in the high dimensions. The right panel shows the dot product of every position's encoding with position 64's.

```text
PE·PE: pos 64 with itself 32.0, with 65 30.9, with 100 16.2
```

**What just happened?** With d = 64, each encoding has 32 sin/cos pairs and sin² + cos² = 1, so its dot product with itself is exactly 32. Neighbours are similar (30.9) and distant positions less so (16.2): the encoding gives the model a smooth notion of "nearby".

### Step 5 — RoPE's relative-position property (10 min)

Take one random query and one random key (head size 64), rotate them for different position pairs with the same offset, and take dot products:

```text
RoPE scores depend only on the offset m - n:
  q@  5 · k@  2 (offset 3) = -1.6579
  q@105 · k@102 (offset 3) = -1.6579
  q@400 · k@397 (offset 3) = -1.6579
  q@  5 · k@  4 (offset 1) = +2.6970
  norm preserved: |q| = 7.5493, |RoPE(q, 300)| = 7.5493
```

**What just happened?** The same query and key at positions (5, 2), (105, 102) and (400, 397) give *identical* scores, because only the offset of 3 matters. Change the offset to 1 and the score changes. Rotation also leaves the vector's length unchanged. Three tests lock this in: `test_rope_scores_depend_only_on_relative_position`, `test_rope_preserves_norm_and_is_identity_at_position_zero` and `test_rope_offset_matches_slice_of_longer_table`.

### Step 6 — Pre-LN vs post-LN at initialisation (5 min)

Stack 12 blocks of width 128 each way, push a random batch through, record the residual stream's standard deviation after each layer, backpropagate a cross-entropy loss, and measure each block's gradient norm:

```text
pre-LN  residual std per layer: [1.03, 1.11, 1.2, 1.29] ... 1.35
pre-LN  grad norm, layer 1 vs 12: 0.376 vs 0.289
post-LN residual std per layer: [1.0, 1.0, 1.0, 1.0] ... 1.00
post-LN grad norm, layer 1 vs 12: 0.401 vs 0.397
```

**What just happened?** (The bracket shows layers 1, 4, 7 and 10.) In pre-LN, the residual stream grows steadily as each block adds its output: 1.03 to 1.35 over 12 layers. That's why pre-LN needs a final LayerNorm. Post-LN re-normalises after every sub-layer, so the stream stays at exactly 1. At this small size and depth, with PyTorch's default initialisation, the gradient norms are all within the same range: you can't see post-LN's instability here. The instability Xiong et al. describe shows up at greater depth and higher learning rates, which is why the practical rule is simple: use pre-LN (as GPT-2, Llama and nearly every LLM since do), and keep a learning-rate warm-up anyway.

### Step 7 — Run the tests (5 min)

```bash
uv run pytest labs/week_13/test_attention_and_blocks.py -q
```

```text
...............                                                          [100%]
15 passed
```

The block test is parametrised over pre-LN/post-LN, with and without RoPE, and GELU vs SwiGLU, and checks shape and that gradients reach every parameter.

## Reflect (15 min)

### Check your understanding

1. d_model = 1,024 with 16 heads. What's the head size, and how many parameters do the Q, K, V and O projections have in total (ignore biases)? Does using 1 head instead change that?
2. Which sub-layer moves information between positions, and which processes each position on its own?
3. Write pre-LN and post-LN as equations. Which one does nearly every modern LLM use, and why?
4. Why does SwiGLU use a hidden size of about 8d/3 instead of 4d?
5. A model with learned positional embeddings for 2,048 positions gets a 3,000-token prompt. What happens? What would happen with RoPE?
6. In one sentence, what property of RoPE did you test, and why is it desirable for language?
7. Estimate the parameters of a 24-layer, d = 1,024 transformer with a 50k vocabulary.

<details>
<summary>Answers</summary>

1. 64. 4 × 1,024² ≈ 4.19M. No: splitting into heads is a reshape and doesn't change the matrix sizes.
2. Attention moves information between positions; the MLP processes each position independently.
3. Post-LN: `x = LN(x + F(x))`. Pre-LN: `x = x + F(LN(x))`, with a final LN before the output. Pre-LN, because the untouched residual path makes deep models train stably without delicate warm-up and learning-rate tuning.
4. SwiGLU has three weight matrices (gate, up, down) instead of two. A hidden size of 8d/3 makes 3 × d × 8d/3 = 8d², the same as the 4d MLP's 2 × d × 4d.
5. Positions beyond 2,047 have no embedding row: the code errors (index out of range) or you must truncate. RoPE computes angles for any position, so it runs, though quality degrades beyond the trained length unless the context is extended (rescaled angles plus some fine-tuning).
6. The attention score between a rotated query and key depends only on their relative offset; language relationships (a word and its modifier) depend on distance, not absolute position.
7. Blocks: 12 × 1,024² × 24 ≈ 302M. Embeddings: 50,000 × 1,024 ≈ 51M. About 353M (GPT-2 medium is 355M).

</details>

### Journal prompt

Draw (on paper or in Mermaid) the data flow through one pre-LN block, labelling every tensor shape for B = 2, T = 16, d = 768, h = 12. Then write a paragraph: if you were reviewing a pull request that changed a model from pre-LN to post-LN, what would you ask the author to show you before approving it?

### Study with NotebookLM

Add to your **Week 13** notebook: this session file; Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864); Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745); Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).

Prompts:

- "Using the RoFormer paper, explain in two-dimensional terms why rotating q by mθ and k by nθ gives a dot product that depends only on m − n. Then check my explanation."
- "According to Xiong et al., what goes wrong with post-LN at initialisation, and how does warm-up help?"
- "Quiz me on parameter counting: give me five transformer configurations and ask me to estimate the total parameters, then check my answers."

## Stretch goals (optional)

1. **RMSNorm.** Implement `RMSNorm(d)` and swap it into `Block`. Check that output shapes and gradients still work, and compare parameter counts with LayerNorm.
2. **Match Hugging Face's RoPE.** Load `LlamaRotaryEmbedding` from `transformers` for a small config (head size 64, base 100,000) and check that its cos/sin tables match `rope_cos_sin(..., base=100000)`.
3. **GQA.** Modify `MultiHeadAttention` to take `n_kv_heads < n_heads` and repeat each K/V head across a group of query heads. Count the parameters saved for SmolLM2-135M's attention (576 wide, 9 query heads, 3 KV heads).

## Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017), Sections 3.1–3.5.
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021).
- EleutherAI, [Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/).
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020).
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020).
- Anthropic, [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021), for the residual-stream view.

## New terms

transformer block, sub-layer, multi-head attention (MHA), attention head, output projection, grouped-query attention (GQA), multi-query attention (MQA), feed-forward network (FFN), MLP, GELU, SwiGLU, SiLU (Swish), residual stream, layer normalisation (LayerNorm), RMSNorm, pre-LN, post-LN, learning-rate warm-up, permutation equivariance, positional encoding, sinusoidal positional encoding, learned positional embedding, rotary position embedding (RoPE), rotate-half layout, ALiBi, language-model head
