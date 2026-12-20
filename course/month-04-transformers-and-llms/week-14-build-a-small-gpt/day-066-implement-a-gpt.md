# Day 66 — Implement a GPT in PyTorch (nanoGPT-style)

> **Month 4 · Week 14 · Session 66 of 120** · ~2 hours
> **Prerequisites:** Day 64 (the transformer block), Day 62 (next-token prediction, `get_batch`, cross-entropy), Day 26 (initialisation and AdamW), Day 41 (model files, pickle and safetensors)
> **You will leave with:** a complete, 200-line GPT in PyTorch (`labs/week_14/gpt.py`) that matches GPT-2 small's parameter count exactly when configured like it, passes three pre-flight checks, and saves to a Hugging Face-style `config.json` + `model.safetensors` folder.

## Learning objectives

- **Assemble** a decoder-only transformer from embeddings, a stack of pre-LN blocks, a final LayerNorm and a language-model head.
- **Explain** weight tying and GPT-2's scaled initialisation, and what each one buys.
- **Count** a GPT's parameters by component and reproduce GPT-2 small's 124,439,808 from its configuration.
- **Run** three pre-flight checks that catch most model bugs before you spend compute: initial loss ≈ ln(V), causality, and "overfit one batch".
- **Save and load** a model as `config.json` plus safetensors, and explain why that beats pickling a PyTorch module.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Week 13 |
| 0:10–0:50 | Learn | The GPT architecture; tying; initialisation; parameter counting; the optimiser; pre-flight checks; checkpoints |
| 0:50–1:45 | Build | Write `gpt.py`, trace shapes, count parameters, run the pre-flight checks, save and reload |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In Day 62's bigram model, what was the input to the prediction of the next character, and what was the validation loss on tiny Shakespeare?
2. What does a causal mask do, and what would go wrong during training without it?
3. Write the two lines of a pre-LN block's `forward`.
4. How many parameters does a transformer block have, approximately, as a function of the width d?
5. Why does a model with learned position embeddings have a maximum context length?

<details>
<summary>Answers</summary>

1. Only the current character: the bigram looks up a row of a 65 × 65 table. Its validation loss was about 2.48 nats per character (perplexity about 12).
2. It stops position t from attending to positions after t. Without it, the model could read the very token it's asked to predict (it's the next input), so training loss would collapse to near zero and the model would be useless at generation time, when the future doesn't exist yet.
3. `x = x + self.attn(self.ln1(x))` then `x = x + self.mlp(self.ln2(x))`.
4. About 12·d²: 4d² for the Q, K, V and output projections, and 8d² for the MLP's two d × 4d matrices (plus small bias and LayerNorm terms).
5. The position embedding is a table with one row per position, `block_size` rows in total. There's no row for position `block_size`, so longer inputs can't be embedded.

</details>

## Learn (40 min)

### 1. From bigram to GPT

Day 62's bigram model predicted the next character from the current one alone. A **GPT** (generative pre-trained transformer) predicts it from *every previous character in the context window*. It does this by running the whole sequence through a stack of transformer blocks, each of which lets every position gather information from the positions before it (attention) and then process it (MLP).

The training objective is unchanged: cross-entropy on the next token. What changes is how much each forward pass teaches the model. Give the model a window of T = 64 characters and it makes 64 predictions at once: the second character from the first, the third from the first two, and so on up to the 65th from all 64. The causal mask is what makes this legal. Position t can't see position t + 1, so predicting t + 1 from position t isn't cheating. Feeding the true previous tokens as inputs while training (rather than the model's own guesses) is called **teacher forcing**, and with a causal mask it turns one sequence into T training examples processed in parallel. That parallelism is the main reason transformers replaced recurrent networks (Day 32): an RNN has to step through the sequence one position at a time, while a transformer trains on all positions in one batch of matrix multiplications.

GPT is a **decoder-only** transformer: it keeps the original transformer's decoder (masked self-attention plus MLP) and drops the encoder and cross-attention. Day 72 compares it with encoder-only (BERT) and encoder-decoder (T5) designs. GPT-1 (2018), GPT-2 (2019), GPT-3 (2020) and nearly every open-weight chat model since (Llama, Qwen, Mistral, Gemma, SmolLM) are decoder-only.

### 2. The architecture

Here is the whole model, as data flow with shapes, for a batch of B sequences of T tokens, width d and vocabulary V:

```text
idx (B, T) integers
  -> wte(idx) + wpe(0..T-1)       token embedding + learned position embedding   (B, T, d)
  -> dropout
  -> Block x n_layer              x = x + attn(ln1(x));  x = x + mlp(ln2(x))       (B, T, d)
  -> ln_f                         final LayerNorm (pre-LN needs one; Day 64)       (B, T, d)
  -> lm_head                      Linear(d, V), no bias                            (B, T, V) logits
  -> cross_entropy(logits, targets) if targets are given
```

That's GPT-2's architecture, and it's what Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) implements in about 300 lines. Our `labs/week_14/gpt.py` follows nanoGPT's structure, written for this course with the pieces you built on Days 63 and 64. Read nanoGPT's `model.py` side by side with yours after the session; it's the clearest reference implementation there is. Karpathy's newer [nanochat](https://github.com/karpathy/nanochat) extends the same idea to a full chat-model pipeline (tokenizer, pretraining, fine-tuning, a web UI) and uses more modern components: RoPE, no biases, a different optimiser for the matrices. It's worth reading once Month 5 has covered fine-tuning.

Four details matter.

**Fused QKV.** Instead of three `nn.Linear(d, d)` layers for queries, keys and values, one `nn.Linear(d, 3d)` computes all three in a single matrix multiplication, and `.split(d, dim=-1)` separates them. Same parameters, one kernel launch instead of three.

**`F.scaled_dot_product_attention`.** On Day 63 you checked that your attention function matches PyTorch's fused kernel. Now use the kernel. With `is_causal=True` it applies the mask itself, and on supported GPUs it dispatches to FlashAttention-style implementations (Dao et al., 2022) that never materialise the full T × T score matrix. Memory for attention then grows linearly with T instead of quadratically. On CPU you get a fused, memory-efficient implementation too, though the speed-up is smaller.

**Dropout.** Our config defaults to `dropout=0.0`. On a 1M-character dataset that we'll see only about three times, overfitting is mild, and dropout slows learning. nanoGPT uses 0.2 for its Shakespeare example; modern LLM pretraining runs usually use 0, because they rarely see the same data twice.

**`block_size`.** The maximum context length, and the number of rows in the position table. The forward pass raises an error if you pass more tokens. Generation crops the context to the last `block_size` tokens, so the model "forgets" anything older.

### 3. Weight tying

The token embedding `wte` is a V × d matrix that maps a token id to a vector. The output head `lm_head` is a d × V linear layer that maps a vector to a score for every token. **Weight tying** (Press and Wolf, 2017; also used in the original transformer) makes them the *same* matrix:

```python
self.lm_head.weight = self.wte.weight
```

The logit for token j is then the dot product of the final hidden vector with token j's embedding. The intuition: tokens that are interchangeable in context ("king", "queen") should be both embedded and predicted similarly, and tying enforces that with one set of numbers. The practical win is parameters. GPT-2 small's embedding is 50,257 × 768 = 38.6M parameters, 31% of the model. Without tying that would be 77M of a 163M model.

Two consequences to know about:

- `model.parameters()` yields the shared tensor once, so `sum(p.numel() ...)` counts it once. That's what you want.
- safetensors refuses to save two names that point at the same storage. Our `save_checkpoint` drops `lm_head.weight` from the state dict and `load_checkpoint` re-ties it on construction. Hugging Face Transformers does the same, using the `tie_word_embeddings` setting in the model's config.

Large modern models often *don't* tie (Llama 2 and 3 have separate output matrices) because at 4,096+ width and 128k vocabularies the embedding is a small fraction of the parameters and untying gives a little extra quality. Small models like SmolLM2 and Gemma tie, because there the saving is large.

### 4. Initialisation

Day 26 showed that initialisation decides whether a deep network trains at all. GPT-2's recipe, which we copy:

- Every `nn.Linear` and `nn.Embedding` weight is drawn from Normal(0, 0.02). Biases start at 0. LayerNorm gains start at 1.
- The two projections that write *into* the residual stream, `attn.proj` and `mlp.down`, use std 0.02 / √(2·n_layer).

Why the second rule? The residual stream is a running sum: each block adds the attention output and the MLP output. With n_layer blocks, that's 2·n_layer additions. If each addition is an independent random vector with variance σ², the sum's variance grows like 2·n_layer·σ², so the standard deviation grows like √(2·n_layer). Shrinking each contribution by 1/√(2·n_layer) keeps the stream's scale roughly constant at initialisation, however deep the model. The GPT-2 paper describes this in one sentence (Section 2.3, "scale the weights of residual layers at initialization by a factor of 1/√N where N is the number of residual layers").

> **Infra analogy.** It's like setting per-replica rate limits so that the total load on a shared backend stays the same however many replicas you deploy: each of the 2·n_layer writers gets a share of the budget. **Where it breaks:** this is only about the *starting point*. Once training begins, each block learns how much to contribute, and nothing enforces the budget.

### 5. Counting parameters

Every block has the same shape, so count one and multiply. With width d (and biases):

| Component | Weights | Biases / gains | Our model (d = 128) |
| --- | --- | --- | --- |
| `attn.qkv` | d × 3d | 3d | 49,536 |
| `attn.proj` | d × d | d | 16,512 |
| `mlp.up` | d × 4d | 4d | 66,048 |
| `mlp.down` | 4d × d | d | 65,664 |
| `ln1`, `ln2` | — | 4d | 512 |
| **Block** | **12d²** | **13d** | **198,272** |

Then add the token embedding (V × d, shared with the head), the position embedding (`block_size` × d) and the final LayerNorm (2d). For our model (V = 65, `block_size` = 64, 4 layers, d = 128) that's 8,320 + 8,192 + 4 × 198,272 + 256 = **809,856** parameters. The 12·d² rule (196,608 per block) is within 1% for the blocks.

Kaplan et al. (2020) state scaling laws in terms of **non-embedding parameters**: everything except the embedding tables. The reason is that an embedding lookup costs almost no compute (it's an index, not a matrix multiplication), so for tiny models the embedding would distort the relationship between parameters and compute. Our model has 793,344 non-embedding parameters (the 4 blocks plus `ln_f`). We'll use these counts on Day 69 for compute budgets.

GPT-2 small is the same architecture with V = 50,257, `block_size` = 1,024, 12 layers, d = 768 and 12 heads. Our code gives 124,439,808 parameters, which is exactly what Hugging Face's `GPT2LMHeadModel` reports for the `gpt2` checkpoint (you counted it on Day 65). An exact match is a strong signal that your architecture is right.

### 6. The optimiser: AdamW with selective weight decay

We train with **AdamW** (Loshchilov and Hutter, 2019): Adam with *decoupled* weight decay. Plain Adam with L2 regularisation adds the penalty's gradient to the loss gradient, and Adam's per-parameter scaling then weakens it unevenly. AdamW shrinks the weights directly at each step (`w ← w − lr·λ·w`), separately from the gradient update.

Two GPT-specific conventions, both in `configure_optimizer`:

- **Decay only matrices.** Weight decay pulls parameters toward zero. That's sensible regularisation for weight matrices and embeddings (2-D tensors). For biases and LayerNorm gains (1-D tensors), it's not: pulling a LayerNorm gain toward 0 switches that channel off. So parameters with `p.dim() < 2` go in a group with `weight_decay=0`.
- **β₂ = 0.95** instead of Adam's default 0.999. β₂ sets how long Adam's memory of squared gradients is: about 1/(1 − β₂) steps, so 20 steps instead of 1,000. Transformer gradients occasionally spike, and a shorter memory adapts faster after one. GPT-3, Llama and nanoGPT all use (0.9, 0.95).

Tomorrow's training loop adds the remaining standard pieces: a learning-rate warm-up, cosine decay and gradient clipping.

### 7. Pre-flight checks

A training run that silently trains a broken model wastes compute and, worse, produces numbers you might believe. Three cheap checks catch most bugs. Run them every time you change the model code.

**Check 1: the initial loss should be about ln(V).** A freshly initialised model with small weights should be nearly uniform over the V tokens, so its cross-entropy should be about −log(1/V) = ln V. For V = 65 that's 4.174. If you see 10 or 0.5, something's wrong: initial weights too large, a missing softmax, labels misaligned.

There's a subtlety with tied embeddings. If you test with *real* text, where the targets are the inputs shifted by one, the check passes. But if you test with targets equal to the inputs (a common shortcut), an untrained tied GPT scores noticeably *below* ln V. The current token's embedding flows straight through the residual stream to the output, and because the head is the same matrix, the logit of the current token gets a boost of about ‖embedding‖². That's not a bug, but it can look like one. Our check uses random targets.

**Check 2: causality.** Change the token at position 40 and confirm that the logits change at positions 40 onwards and *nowhere before*. A leak shows up as changes at positions below 40. This catches a missing mask, a mask with the wrong polarity (Day 64's `nn.MultiheadAttention` trap) and a mask of the wrong shape.

**Check 3: overfit one batch.** Take one small batch and train on it alone. A correct model with enough capacity should drive the loss toward zero in a few hundred steps, because it can memorise four sequences. If the loss stalls, the bug is in the gradient path: a detached tensor, a parameter not passed to the optimiser, a learning rate of zero, an `eval()` you forgot to undo. You met it on Day 25. It's Karpathy's "overfit a single batch" advice from *A Recipe for Training Neural Networks*, and it's the single most useful debugging habit in deep learning.

> **In production.** Large-model training teams run the same checks, scaled up: a tiny version of the exact production config is trained for a few hundred steps in CI (continuous integration) on every model-code change, and its loss curve is compared with a stored reference. A change that moves the curve outside tolerance blocks the merge. It's the same idea as your integration test suite, with a loss curve as the assertion.

### 8. Checkpoints: config + safetensors

You met this on Day 41; here's the short version. PyTorch's traditional checkpoint is `torch.save(model.state_dict(), "model.pt")`, a **pickle**. Unpickling can run arbitrary code, so loading a `.pt` file from a stranger is like running their script. (Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which restricts what can be unpickled, but the format itself is still executable.) **safetensors** is a simple format from Hugging Face: a JSON header listing tensor names, dtypes, shapes and byte offsets, followed by the raw bytes. Loading it can't execute anything, and it can be memory-mapped so large models load lazily.

Hugging Face's convention is a folder:

```text
config.json         architecture hyperparameters (enough to rebuild the empty model)
model.safetensors   the weights
(tokenizer files, generation_config.json, README.md model card, ...)
```

Our `save_checkpoint` writes exactly that, plus whatever extra JSON you pass (the character vocabulary, training metadata). On Day 70 you'll add a model card and upload the folder to the Hugging Face Hub. Day 71 loads real models from folders with the same layout.

> **Infra analogy.** The folder is a container image for a model: `config.json` is the manifest, the safetensors file is the layer blob, and the model card is the README on the registry page. **Where it breaks:** a container image includes its runtime. A checkpoint folder doesn't: you still need code that knows what a "GPT" is (our `gpt.py`, or `transformers`) to turn the numbers into a working model.

## Build (55 min)

The model is [`labs/week_14/gpt.py`](../../../labs/week_14/gpt.py), the script is [`labs/week_14/day_066_gpt.py`](../../../labs/week_14/day_066_gpt.py), and the tests are in [`labs/week_14/test_week14.py`](../../../labs/week_14/test_week14.py). The data helpers (`load_char_data`, `get_batch`) come from [`labs/week_14/train.py`](../../../labs/week_14/train.py) and Week 13's [`bigram.py`](../../../labs/week_13/bigram.py).

```bash
uv run python labs/week_14/day_066_gpt.py
```

It takes 15–40 seconds, depending on the CPU and what else it's running. Before running it, write your own `gpt.py`, starting from your Day 64 `Block`. The steps below tell you what to write, then show what the reference prints.

### Step 1 — Write the model (25 min)

Write four classes, in this order, each small enough to check by eye:

1. **`GPTConfig`**, a dataclass: `vocab_size=65, block_size=64, n_layer=4, n_head=4, d_model=128, dropout=0.0, bias=True`.
2. **`CausalSelfAttention`**: a fused `qkv = nn.Linear(d, 3d)` and an output `proj = nn.Linear(d, d)`. In `forward`, split into heads, call `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, merge the heads and project. Put the split and merge in their own methods (`split_heads`, `merge_heads`); Day 73 reuses them to add a KV cache.
3. **`MLP`** and **`Block`**: the GELU MLP with hidden size 4d, and the pre-LN block from Day 64.
4. **`GPT`**: `wte`, `wpe`, dropout, an `nn.ModuleList` of blocks, `ln_f` and a bias-free `lm_head` tied to `wte`. Initialise as in Learn §4. In `forward(idx, targets=None)`, return `(logits, loss)`, where the loss is cross-entropy over all B·T positions:

```python
loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
```

Add `generate(idx, max_new_tokens, temperature=1.0, ...)`: loop, crop the context to the last `block_size` tokens, take the logits at the last position, sample, append. The reference version accepts `top_k`, `top_p` and a `torch.Generator` and delegates to `sampling.py`, which you'll write on Day 68. For today, sampling from `softmax(logits / temperature)` with `torch.multinomial` is enough.

Finally, add `configure_optimizer(lr, weight_decay)` with the two parameter groups from Learn §6, and `num_params(non_embedding=True)`.

### Step 2 — Trace the shapes (5 min)

The script embeds "First Citizen:\nBefore we proceed" (32 characters) and pushes it through the model by hand, one stage at a time:

```text
GPTConfig(vocab_size=65, block_size=64, n_layer=4, n_head=4, d_model=128, dropout=0.0, bias=True)
idx               (1, 32)  (batch, time)
token embedding   (1, 32, 128)  position embedding (32, 128) (broadcast)
after block 0     (1, 32, 128)
after block 1     (1, 32, 128)
after block 2     (1, 32, 128)
after block 3     (1, 32, 128)
logits            (1, 32, 65)  (batch, time, vocab)
same as model(x): True
```

**What just happened?** The position embedding has no batch dimension; broadcasting adds the same position vectors to every sequence in the batch. Blocks preserve shape, which is what lets you stack any number of them. The logits have one 65-way distribution *per position*: 32 next-character predictions from one forward pass. The manual walk matches `model(x)` because dropout is 0.

### Step 3 — Count the parameters (5 min)

```text
token embedding (= lm_head, tied)    8,320
position embedding                   8,192
4 blocks x 198,272               793,088  (12·d² per block = 196,608)
final LayerNorm                        256
total                              809,856
GPT-2 small with this code: 124,439,808 parameters (85,056,000 non-embedding)
```

**What just happened?** The numbers match the table in Learn §5. The GPT-2 line builds a 124M-parameter model from the *same code* with a different config, and lands exactly on the published count. In our tiny model the embeddings are 2% of the parameters; in GPT-2 small they're 32% (38.6M token + 0.8M position). The tiny model is "all blocks", while GPT-2 small spends a third of its parameters on its 50k-token vocabulary. That's why Kaplan et al. leave embeddings out when they relate parameters to compute.

### Step 4 — Run the pre-flight checks (15 min)

```text
check 1: initial loss 4.197 vs ln(65) = 4.174
check 2: changing token 40 changed positions 40..63 only (causal: True)
check 3: overfit one batch, step   0 loss 4.1791
check 3: overfit one batch, step  25 loss 0.4509
check 3: overfit one batch, step  50 loss 0.0133
check 3: overfit one batch, step  75 loss 0.0035
check 3: overfit one batch, step 100 loss 0.0019
(overfitting took 13.7s; a model that can't do this has a bug)
```

**What just happened?**

- **Check 1:** 4.197 is within 0.6% of ln 65. The model starts out knowing nothing, as it should. Small differences come from the random initial logits not being exactly zero.
- **Check 2:** the first changed position is 40, and every position from 40 to 63 changed: no leak backwards, and the change propagates forwards as it should.
- **Check 3:** four sequences of 64 random tokens, memorised in 100 steps, from 4.18 to 0.002. The gradient reaches every parameter, the optimiser updates them, and the model has the capacity to fit. Your timing will differ; the losses should be close.

Now break the model on purpose, to see each check catch something. Make one change at a time and rerun the script:

- Remove `is_causal=True`. Check 2 should report changes from position 0. Check 3 should get *easier*: with the inputs and targets shifted versions of the same sequence, the model can read the answer from the next position.
- Change the init std from 0.02 to 1.0. Check 1 should report a loss far above 4.17, because large random logits make confident wrong predictions.
- In `configure_optimizer`, pass only the decay group to AdamW. Check 3 still converges (biases and LayerNorm gains are a small part of the model), which shows the limit of these checks: they catch *broken* code, not every *suboptimal* choice. Put it back.

### Step 5 — Save and reload (5 min)

In a Python shell (`uv run python`):

```python
import torch
from labs.week_14.gpt import GPT, GPTConfig, save_checkpoint, load_checkpoint

model = GPT(GPTConfig()).eval()
folder = save_checkpoint(model, "labs/week_14/output/scratch_ckpt")
print(sorted(p.name for p in folder.iterdir()))
reloaded = load_checkpoint(folder)
x = torch.randint(65, (2, 16))
print(torch.equal(model(x)[0], reloaded(x)[0]))
print(reloaded.lm_head.weight.data_ptr() == reloaded.wte.weight.data_ptr())
```

You should see `['config.json', 'model.safetensors']`, `True` and `True`: identical logits, and the reloaded head is tied to the reloaded embedding (not a copy). Open `config.json` in an editor. It's the dataclass as JSON, which is all `load_checkpoint` needs to rebuild the empty model before filling in the weights.

### Step 6 — Run the model tests (5 min)

```bash
uv run pytest labs/week_14/test_week14.py -q -k "loss or tying or causal or overfit or block_size or generate or checkpoint"
```

The selection covers the model tests: initial loss, weight tying, causality, overfitting one batch, rejecting contexts longer than `block_size`, deterministic greedy generation, and the checkpoint round trip. They're the pre-flight checks as assertions, so they run on every change. The whole file (24 tests, including Days 68–70) takes about 10–20 seconds.

## Reflect (15 min)

### Check your understanding

1. Why does a single forward pass over T tokens give T training examples? What makes that legal?
2. What are the two benefits of weight tying, and why do large models like Llama 3 often skip it?
3. Why are the residual projections initialised with std 0.02/√(2·n_layer), and what is 2·n_layer counting?
4. Compute the parameters of a GPT with V = 50,257, `block_size` = 1,024, 24 layers and d = 1,024 (GPT-2 medium). Use 12d² + 13d per block.
5. Your initial loss is 9.8 with V = 65. Name two likely causes.
6. The causality check shows changes at positions 38–63 after you edit position 40. What is wrong?
7. Why don't we apply weight decay to LayerNorm gains?
8. Why is `model.safetensors` safer to download than `model.pt`?

<details>
<summary>Answers</summary>

1. The causal mask lets position t see only positions ≤ t, so predicting token t + 1 from position t uses only legitimate context. Every position is a separate next-token prediction with its own target, and all of them come from one batched computation (teacher forcing).
2. It saves V × d parameters, and it makes the input and output representations of a token consistent. At Llama 3's scale (128k vocabulary, width 4,096+), the embedding is a small share of the parameters and separate input/output matrices give slightly better quality, so the saving isn't worth the constraint.
3. Each block adds two outputs (attention and MLP) to the residual stream, so there are 2·n_layer additions. Their variances add, so the stream's standard deviation would grow like √(2·n_layer); scaling each contribution by 1/√(2·n_layer) keeps it roughly constant at initialisation.
4. Blocks: 24 × (12 × 1,024² + 13 × 1,024) = 24 × 12,596,224 = 302,309,376. Token embedding: 50,257 × 1,024 = 51,463,168. Positions: 1,024 × 1,024 = 1,048,576. Final LayerNorm: 2,048. Total 354,823,168, about 355M, which is GPT-2 medium's published size.
5. Initial weights far too large (std 1 instead of 0.02), so random logits are large and confidently wrong; or the loss is computed on the wrong thing, such as unnormalised probabilities, a sum instead of a mean, or misaligned targets.
6. Information is leaking backwards: positions 38 and 39 depend on token 40. The mask is missing, has the wrong polarity or is offset (for example, `diagonal=-1` instead of `diagonal=1` in a hand-built `triu`).
7. A LayerNorm gain scales a channel. Decaying it toward 0 shrinks that channel's signal for no regularisation benefit, so 1-D parameters (gains and biases) get no weight decay.
8. `.pt` is a pickle, and unpickling can execute arbitrary code. safetensors is a JSON header plus raw tensor bytes, so loading it parses data and never runs code.

</details>

### Journal prompt

You now have a model file that a colleague could review. Write the pull-request description you'd attach to `gpt.py`: what the model is, which choices you made (learned positions, tying, GELU, pre-LN, initialisation) and why, what the tests prove, and what they *don't* prove. Keep it under 300 words.

### Study with NotebookLM

Create a **Week 14** notebook. Add this session file; Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2); Press and Wolf, [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859); and Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).

Prompts:

- "Using the GPT-2 paper, list every architectural change GPT-2 made relative to GPT-1, and explain why each one helps."
- "Give me five broken GPT implementations, described in one sentence each, and ask me which pre-flight check would catch each bug."
- "From the recipe post, summarise the steps Karpathy recommends before training a model for real, and map each one to something I did today."

## Stretch goals (optional)

1. **Load GPT-2's real weights.** Use `transformers` to load `gpt2`, copy its weights into your `GPT` (GPT-2 stores its linear layers as `Conv1D` with transposed weights, so transpose `c_attn`, `c_proj`, `c_fc` and the MLP's `c_proj`), and check that both models produce the same logits on the same input to within 1e-4. nanoGPT's `from_pretrained` shows the mapping.
2. **Swap in Week 13 components.** Replace learned positions with Day 64's RoPE and LayerNorm with RMSNorm, and turn off biases. Rerun the parameter count and the pre-flight checks. This is most of the way to a Llama-style architecture.
3. **`torch.compile`.** Wrap the model with `torch.compile(model)` and time 50 forward/backward steps against the eager model. On CPU the speed-up may be small or negative, because compilation takes time; note what you see.

## Further reading

- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT), especially `model.py`, and [nanochat](https://github.com/karpathy/nanochat).
- Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) (video, about 2 hours).
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019).
- Press and Wolf, [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) (2017).
- Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (AdamW, 2019).
- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (2022).
- PyTorch, [`torch.nn.functional.scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
- Hugging Face, [safetensors documentation](https://huggingface.co/docs/safetensors/index).

## New terms

GPT (generative pre-trained transformer), decoder-only transformer, teacher forcing, context window, `block_size`, fused QKV projection, FlashAttention, weight tying, `tie_word_embeddings`, scaled residual initialisation, non-embedding parameters, AdamW, decoupled weight decay, β₂, pre-flight checks, overfit-one-batch test, pickle, safetensors, checkpoint folder
