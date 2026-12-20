# Day 72 — Architecture families: decoder-only, encoder-only, encoder-decoder, mixture of experts (MoE); open-weight model landscape

> **Month 4 · Week 15 · Session 72 of 120** · ~2 hours
> **Prerequisites:** Day 63 (attention and causal masking), Day 64 (the transformer block), Day 66 (your GPT), Day 71 (loading models with transformers)
> **You will leave with:** the ability to tell the three transformer families apart by their attention masks and training objectives, and to pick one for a task; a working mixture-of-experts layer and a clear picture of "total" versus "active" parameters; and a dated, verifiable snapshot of the open-weight model landscape, plus the tools to refresh it yourself.

## Learning objectives

- **Distinguish** encoder-only, encoder-decoder and decoder-only transformers by attention pattern, training objective and typical use.
- **Demonstrate** the difference between bidirectional and causal attention experimentally.
- **Explain** why decoder-only models came to dominate general-purpose language modelling.
- **Implement** a top-k mixture-of-experts layer with a load-balancing loss, and **compute** total and active parameters for real MoE models.
- **Survey** the open-weight landscape as of December 2026 from primary sources, and **name** the architectural trends visible in current model configs.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on attention masks and the MLP block |
| 0:10–0:50 | Learn | Three families; why decoder-only won; mixture of experts; other 2025–26 architecture trends; the landscape and how to track it |
| 0:50–1:45 | Build | BERT, T5 and SmolLM2 side by side; bidirectional vs causal, measured; a toy MoE; total vs active parameters for gpt-oss and Qwen3; a live landscape query |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In your Day 63 attention, what does the causal mask prevent, and why does a language model need it during training?
2. In your Day 66 GPT, which sub-layer holds most of the parameters: attention or the MLP?
3. On Day 71, SmolLM2's config had 9 attention heads but 3 key-value heads. What's that called?
4. What does "the 3B in Qwen3-30B-A3B" probably mean?

<details>
<summary>Answers</summary>

1. It stops position i from attending to positions after i. In training, the model predicts every position's next token in parallel. Without the mask, each position could simply look at the answer.
2. The MLP: 2 × d × 4d = 8d² weights per block, against 4d² for attention's Q, K, V and output projections. Two-thirds of the block.
3. Grouped-query attention (GQA): several query heads share each key and value head.
4. About 3 billion *active* parameters per token, out of 30 billion in total. Today explains how.

</details>

## Learn (40 min)

### 1. Three families, one block

All three families use the transformer block from Day 64. What differs is **who may attend to whom** and **what the model is trained to predict**.

| | Encoder-only | Encoder-decoder | Decoder-only |
| --- | --- | --- | --- |
| Attention | Bidirectional: every token sees every token | Encoder bidirectional; decoder causal, plus **cross-attention** to the encoder's output | Causal: each token sees itself and earlier tokens |
| Training objective | **Masked language modelling** (MLM): hide ~15% of tokens, predict them | Sequence-to-sequence: map an input to an output (T5 used **span corruption**: predict masked spans) | Next-token prediction (Weeks 13–14) |
| Generates text? | No (it fills blanks or produces vectors) | Yes, conditioned on an encoded input | Yes |
| Classic examples | BERT (2018), RoBERTa, ModernBERT (2024) | T5 (2019), BART, Whisper (speech-to-text) | GPT series, Llama, Qwen, Gemma, SmolLM2, your Day 66 GPT |
| Typical use today | Embeddings for search (Day 76), classification, reranking (Day 77), named-entity recognition | Translation, speech recognition, some summarisation | Almost everything else: chat, code, reasoning, agents |

**Encoder-only** models produce one contextual vector per input token. Because every token sees the whole input, the representation of "bank" in "river bank" is informed by "river", wherever it appears in the sentence. That makes them excellent at understanding a fixed piece of text, and they're small and fast: BERT-base is 110M parameters. They can't generate text left to right, because they were never trained to.

**Encoder-decoder** models encode the input once with bidirectional attention. The decoder then generates the output causally, and in every layer it also attends to the encoder's output (**cross-attention**: queries from the decoder, keys and values from the encoder). The design is natural when input and output are different things, such as English and German, or audio and text. OpenAI's Whisper speech recogniser is the best-known encoder-decoder still in wide use.

**Decoder-only** models are what you built. The prompt and the answer are one sequence, and the model just continues it.

### 2. Why decoder-only won

Encoder-decoders were the default for translation and summarisation until about 2020. Then decoder-only models took over general-purpose language modelling, for practical reasons:

- **Every token is a training signal.** Next-token prediction learns from every position of every document. MLM learns from the 15% of tokens that were masked.
- **One interface for every task.** Translation, summarisation, question answering and code all become "continue this text". GPT-3 (2020) showed that a large enough decoder does many tasks from a prompt alone, with no task-specific head.
- **It scales simply.** One stack, one objective, no decisions about how to split parameters between an encoder and a decoder. The scaling-law work you saw on Day 69 was done on decoders.
- **Inference is simple to optimise.** One KV cache (Day 73), one kind of attention. The serving ecosystem (vLLM, llama.cpp, Month 6) is built around it.

Encoders didn't disappear; they moved to where they're best. Nearly every **embedding model** behind a retrieval system (Day 76) and most **rerankers** (Day 77) are encoder-only, because bidirectional attention gives better representations of a fixed text at a given size.

### 3. Mixture of experts

In a dense transformer, every token passes through every weight. A **mixture-of-experts (MoE)** layer replaces the MLP with E separate MLPs, the **experts**, and a small **router** (a linear layer) that scores the experts for each token. Only the top k experts run, and their outputs are mixed using the router's softmax scores, renormalised over the chosen k:

```text
probs   = softmax(x · W_router)             # one score per expert
top-k   = the k largest probs, renormalised
output  = Σ over chosen experts e:  weight_e · Expert_e(x)
```

This splits the model's size in two:

- **Total parameters** decide what you must *store*: memory, disk, download size.
- **Active parameters** (attention, embeddings, the router, plus k of the E experts) decide the *compute per token*: about 2 × active FLOPs per token in the forward pass.

An MoE model can therefore know as much as a big dense model while computing like a small one. Mixtral 8x7B (2023, 8 experts, top-2) has about 47B parameters in total and 13B active. Today's large open models are almost all MoE.

Three practical complications:

- **Load balancing.** Left alone, the router tends to collapse onto a few experts, which then get all the training while the rest are wasted. The Switch Transformer paper's auxiliary loss, E · Σₑ fₑ · Pₑ, multiplies each expert's share of the tokens (fₑ) by its average router probability (Pₑ). It equals 1 when routing is perfectly uniform and grows to E when everything goes to one expert. A small multiple of it is added to the training loss. Some recent models balance with an adjustable bias on the router scores instead.
- **Fine-grained and shared experts.** DeepSeekMoE (2024) popularised many small experts (hundreds, with 6–8 chosen) plus one or two **shared experts** that every token uses. Many 2025–26 configs follow this pattern: in the configs checked for this session, DeepSeek-V4-Pro has 384 routed experts plus 1 shared, and Qwen4-35B-A3B has 256 with 8 active.
- **Serving.** All experts must be in memory even though each token uses a few. And with a large batch, different tokens pick different experts, so nearly every expert's weights get read every step. MoE saves compute per token, but saves less memory bandwidth at high batch sizes than the active count suggests. Big MoE models are often served with **expert parallelism**: different experts on different GPUs.

### 4. Other trends visible in 2025–26 configs

Opening the `config.json` of current open-weight models (Build Step 8 shows how) turns up a handful of recurring ideas. You don't need to implement them, but you should recognise them:

- **Smaller key-value caches.** Grouped-query attention (GQA; Day 73) is standard. Several models instead compress keys and values into a low-rank latent: **multi-head latent attention** (MLA), introduced by DeepSeek-V2, appears in configs as `kv_lora_rank: 512`, for example in GLM-5.3, Mistral-Large-4 and Kimi-K3.1.
- **Local plus global attention.** Most layers attend only to a **sliding window** of recent tokens (Gemma 4: 1,024 tokens; gpt-oss: 128), interleaved with occasional full-attention layers. This saves memory and compute at long context.
- **Hybrid linear attention.** Some layers replace softmax attention with a recurrent "linear attention" whose state doesn't grow with context length. Qwen3.5 and Qwen4 configs list `layer_types` of both `full_attention` and `linear_attention`, and Moonshot's Kimi-K3.1 uses a `kimi_linear` architecture.
- **Long contexts and big vocabularies.** `max_position_embeddings` of 262,144 (Qwen3.5, Gemma 4) up to 1,048,576 (Qwen4, DeepSeek-V4, Mistral-Large-4, GLM-5.3, Kimi), and vocabularies of 150k–262k tokens, against 32k for Llama 2.
- **Multimodal by default.** Many new releases are tagged `image-text-to-text` rather than `text-generation`: one model reads images and text.

### 5. The open-weight landscape, as of 19 December 2026

This table is a snapshot, built from the Hugging Face Hub API (repo creation dates, licences, safetensors parameter counts) and from config files, on the date above. Model names that end in `-A<n>B` give active parameters.

| Organisation | Recent flagship open-weight releases (Hub date) | Architecture | Licence |
| --- | --- | --- | --- |
| Alibaba Qwen | Qwen4-35B-A3B (Dec 2026); Qwen3.8-27B and Qwen3.8-2.4T-A95B (Aug 2026); Qwen3.5 family (Feb 2026) | MoE and dense, hybrid linear attention | Apache-2.0; the 2.4T flagship custom |
| DeepSeek | DeepSeek-V4-Pro (Apr 2026, about 1.6T total); V4.1-Flash updates (Sep–Dec 2026) | MoE, 384 routed experts + 1 shared | MIT |
| Google | Gemma 4 family: 31B, 12B, E4B (Mar–May 2026); domain variants such as MedGemma 2 | Dense, sliding plus global attention | Apache-2.0 (Gemma 3 and earlier: Gemma terms) |
| OpenAI | gpt-oss-120b and gpt-oss-20b (Aug 2025) | MoE (128 and 32 experts, top-4) | Apache-2.0 |
| Meta | Llama 4 Scout and Maverick (Apr 2025, `meta-llama`); newer releases under the `meta-models` organisation, e.g. Muse-Glimmer-1.5-30B (Dec 2026) | MoE (Llama 4) | Llama 4 community licence; Apache-2.0 (Muse) |
| Mistral AI | Mistral-Large-4-1T-A52B (Sep 2026); Mistral-Small-4-119B (Jan 2026) | MoE with latent attention | custom (Large 4); Apache-2.0 (Small 4, Large 3) |
| Moonshot AI | Kimi-K3 (Jun 2026), Kimi-K3.1-Pro (Nov 2026, about 2.8T total) | MoE, linear-attention hybrid | custom |
| Zhipu AI (Z.ai) | GLM-5.3 (Aug 2026, about 753B total) | MoE with latent attention | custom (`glm-5.3`) |
| AllenAI | Olmo 3.1 (Dec 2025); Olmo research preview 72B-A4B (Dec 2026) | Dense and MoE; data and code published | Apache-2.0 (preview: custom, gated) |
| Hugging Face | SmolLM2 (2024), SmolLM3-3B (2025) | Small dense | Apache-2.0 |
| Microsoft, IBM | Phi-4 family; Granite 4.2 (Aug 2026) | Small dense | MIT; Apache-2.0 |

How to read it, and how not to:

- **It will be out of date within weeks.** The point of Build Step 8 is that you can regenerate it. Organisations also restructure: Meta's newest models don't appear under `meta-llama` at all.
- **"Open weights" spans three orders of magnitude.** From 135M parameters (runs on your laptop) to 2–3 trillion (needs a multi-GPU server just to hold in memory). Most practical work happens with models under about 35B total parameters.
- **Names don't tell you quality.** Day 91 covers why leaderboards mislead. For your task, you'll pick candidates from a table like this and then evaluate them on your own data (Month 5).
- **Primary sources only.** Model cards, configs, papers and the Hub API, not third-party "top 10 models" lists, which are often wrong about sizes, licences and dates.

## Build (55 min)

The MoE layer is [`labs/week_15/moe.py`](../../../labs/week_15/moe.py), the parameter-counting helper is in [`labs/week_15/llm.py`](../../../labs/week_15/llm.py), and the script is [`labs/week_15/day_072_architectures.py`](../../../labs/week_15/day_072_architectures.py).

```bash
uv run python labs/week_15/day_072_architectures.py
```

It downloads BERT-base (about 440 MB) and T5-small (about 240 MB) on first run, plus `config.json` files for two MoE models. After that it takes about a minute.

### Step 1 — Encoder-only: BERT fills a blank (5 min)

```text
BERT  'The capital of France is [MASK].': paris (0.42), lille (0.07), lyon (0.06)
BERT  'The [MASK] was barking at the mailman all morning.': dog (0.77), cat (0.05), man (0.02)
```

**What just happened?** In the second sentence the decisive clue ("barking") comes *after* the blank. BERT uses it because it attends in both directions. A left-to-right model filling in "The ___" would have nothing to go on. You'll also see a **load report** listing `UNEXPECTED` keys (`cls.seq_relationship.*`, `bert.pooler.*`). Those weights belong to BERT's next-sentence-prediction pre-training head, which `AutoModelForMaskedLM` doesn't use, so ignoring them is correct (Day 71, Learn §2).

### Step 2 — Encoder-decoder: T5 translates (5 min)

```text
T5    'translate English to German: The house is wonderful.' -> 'Das Haus ist wunderbar.'
T5    'translate English to French: Where is the train station?' -> 'Où est la gare?'
T5 encoder layers=6, decoder layers=6; the decoder cross-attends to the encoder output
```

**What just happened?** T5 casts every task as text-to-text, with the task named in a prefix. The encoder reads the whole English sentence once, and the decoder generates the translation token by token while cross-attending to it. At 60M parameters, it translates these sentences better than many decoder-only models twice its size would, because it was trained on exactly this kind of task.

### Step 3 — Decoder-only: SmolLM2 continues (2 min)

```text
SmolLM2 'The capital of France is' -> ' Paris. Paris is the largest city in France and the capital'
```

No chat template this time. The raw continuation shows what the model fundamentally does: predict what comes next.

### Step 4 — Bidirectional vs causal, measured (10 min)

Change only the *last* word of a sentence, then compare each model's final-layer hidden states at the *first* few positions:

```python
a, b = "the movie was surprisingly good", "the movie was surprisingly bad"
bert_delta = hidden_change(bert_base, btok, a, b, n_prefix=4)    # [CLS] the movie was
smol_delta = hidden_change(smol, stok, a, b, n_prefix=3)          # the movie was
```

```text
change last word: 'the movie was surprisingly good' -> 'the movie was surprisingly bad'
BERT    hidden-state change at the first positions: [1.601, 3.598, 2.808, 4.002]
SmolLM2 hidden-state change at the first positions: [0.0, 0.0, 0.0]
```

**What just happened?**

- In BERT, the representations of "the", "movie" and "was" all change when the final word changes, because every position attends to every other.
- In SmolLM2 the change is exactly zero, not just small. Position 2 cannot see position 5, so nothing about it can change.
- This is the property that makes the KV cache possible (Day 73). Earlier positions' keys and values never change when you append tokens, so you can compute them once and reuse them. An encoder would have to recompute everything.

### Step 5 — Configs side by side (5 min)

```text
model                                  type     layers d_model heads  kv   vocab        params
google-bert/bert-base-uncased          bert         12     768    12  12   30522   109,514,298
google-t5/t5-small                     t5            6     512     8   8   32128    60,506,624
HuggingFaceTB/SmolLM2-135M-Instruct    llama        30     576     9   3   49152   134,515,008
```

BERT and T5 (2018–19) use full multi-head attention (kv = heads) and small vocabularies. SmolLM2 (2024) uses GQA and is much deeper than it is wide.

### Step 6 — A toy mixture of experts (10 min)

[`moe.py`](../../../labs/week_15/moe.py) implements the layer from Learn §3 in about 50 lines. The routing:

```python
probs = self.router(x).softmax(dim=-1)                      # (N, E)
weights, idx = probs.topk(self.k, dim=-1)                   # (N, k)
weights = weights / weights.sum(dim=-1, keepdim=True)
```

Each expert then processes only the tokens routed to it, and the results are added with their weights. The script trains it (8 experts, top-2) to imitate a random target network, once without the balancing loss and once with weight 0.1, then counts how many token slots each expert receives:

```text
toy MoE: 33,792 parameters in total, 8,640 active per token (8 experts, top-2)
aux weight 0.0: expert slot counts over 4096 tokens = [1347, 356, 745, 1207, 1075, 1369, 1246, 847]; balance loss 1.010 (1.0 = uniform)
aux weight 0.1: expert slot counts over 4096 tokens = [1085, 1096, 990, 987, 1025, 1107, 907, 995]; balance loss 1.000 (1.0 = uniform)
```

**What just happened?**

- Only a quarter of the experts' parameters run for any token: 8,640 of 33,792.
- Without the auxiliary loss, the load was already uneven after 300 steps: expert 1 got 356 slots while expert 5 got 1,369, almost four times as many. In a long training run this compounds: under-used experts learn less, so the router uses them even less.
- With the loss, every expert gets 907–1,107 slots (uniform would be 1,024).
- The balance-loss number barely moves (1.010 to 1.000) even though the counts changed a lot. It multiplies counts by *probabilities*, and the router's probabilities were still fairly flat. Don't use it as your balance metric; look at the counts.

### Step 7 — Total vs active parameters of real MoE models (8 min)

The script downloads only `config.json` and builds each model on PyTorch's **meta device**, which records shapes but allocates no memory, so a 30B-parameter model "loads" in 0.2 seconds. Then it counts parameters:

```text
openai/gpt-oss-20b: 24 layers, 32 experts, top-4; total 20.91B, in experts 19.12B, active 4.19B (3.61B excl. input embedding)  [0.2s]
Qwen/Qwen3-30B-A3B: 48 layers, 128 experts, top-8; total 30.53B, in experts 28.99B, active 3.35B (3.04B excl. input embedding)  [0.2s]
```

**What just happened?**

- Over 90% of both models' parameters are in experts. Active parameters are about one-sixth (gpt-oss) and one-ninth (Qwen) of the total.
- Our numbers match the vendors': OpenAI quotes 3.6B active for gpt-oss-20b, which is our count excluding the input embedding, and Qwen's name says 3B (its model card says 3.3B).
- Vendors don't all count the same way. Whether embeddings are "active" is a convention: a lookup costs no FLOPs, but the output projection does.
- For capacity planning, the memory you need follows the **total** (about 42 GB for gpt-oss-20b in bf16, less with the 4-bit weights OpenAI ships). The compute per token follows the **active** count.

### Step 8 — The landscape, live (10 min)

The last step queries the Hub for each organisation's newest text-generation and image-text-to-text repos:

```text
newest text-generation / image-text-to-text repos per org (queried 2026-12-19):
  Qwen           Qwen4-35B-A3B-FP8 (2026-12-03); Qwen4-35B-A3B (2026-12-03); Qwen-Drive-1.0-4B (2026-08-27)
  deepseek-ai    DeepSeek-V4.1-Flash-1214 (2026-12-12); DeepSeek-V4.1-Flash-1017 (2026-10-17); DeepSeek-V4.1-Flash (2026-09-10)
  google         medgemma-2-26B-A4B-it (2026-12-01); cellgemma-e4b (2026-09-27); diffusiongemma-26B-A4B-it (2026-06-09)
  meta-llama     Llama-Guard-4-12B (2025-04-23); Llama-4-Maverick-17B-128E (2025-04-02); Llama-4-Scout-17B-16E (2025-04-02)
  mistralai      NemoChonk-Nano-95B-A7B-Preview (2026-12-16); NemoChonk-Flash-422B-A24B-Preview (2026-12-16); Mistral-Large-4-1T-A52B (2026-09-30)
  openai         circuit-sparsity (2025-12-11); gpt-oss-safeguard-20b (2025-09-18); gpt-oss-safeguard-120b (2025-09-18)
  allenai        Olmo-Research-Preview-72B-A4B-Base (2026-12-15); molmoweb2_2B_stage2 (2026-12-12); molmoweb2_2B_stage1 (2026-12-12)
  HuggingFaceTB  nanowhale-100m-base (2026-04-24); nanowhale-100m (2026-04-24); SmolLM3-3B-GSM8K-SFT (2026-04-03)
  microsoft      Sico-GUI-9B (2026-12-04); Sico-GUI-4B (2026-12-04); Sico-GUI-2B (2026-12-04)
  zai-org        GLM-5.3-Flash-BF16 (2026-08-25); GLM-5.3-BF16 (2026-08-25); GLM-5.3-Flash (2026-08-25)
  moonshotai     Kimi-K3.1-Pro (2026-11-02); Kimi-K3 (2026-06-13); Kimi-K2.7-Code (2026-06-11)
  ibm-granite    granite-switch-4.2-preview (2026-12-14); granite-docling-v2-500m-mlx (2026-11-26); granite-docling-v2-2b-mlx (2026-11-26)
```

**What just happened?**

- "Newest repo" isn't the same as "newest flagship". The list mixes quantised copies (`-FP8`, `-mlx`), research artefacts, domain models and intermediate checkpoints.
- The `meta-llama` row stops in April 2025 because Meta's later open releases are published under a different organisation.
- Turning a query like this into a table like the one in Learn §5 takes judgement: open the cards, read the configs, and check the licences.
- To see a model's architecture without downloading it, fetch just its config (`hf_hub_download(repo, "config.json")`). That's how the trends in Learn §4 were checked.

## Reflect (15 min)

### Check your understanding

1. Name the attention pattern and training objective of each of the three families.
2. Why is BERT a better starting point for a sentence-embedding model than a decoder of the same size, and why can't BERT write a story?
3. In the Step 4 experiment, why was the decoder's change *exactly* zero rather than merely small?
4. Give three reasons decoder-only models came to dominate general-purpose LLMs.
5. A model has 64 experts, top-4 routing, 24 layers, and each expert has 50M parameters; everything outside the experts totals 2B. What are its total and active parameter counts?
6. What goes wrong if an MoE router isn't load-balanced, and how does the Switch Transformer's auxiliary loss help?
7. Your team must serve Qwen3-30B-A3B. Does it need the GPU memory of a 3B model or of a 30B one? Does it compute like a 3B model at batch size 1? At batch size 256?
8. What does `kv_lora_rank: 512` in a config tell you about the model?

<details>
<summary>Answers</summary>

1. Encoder-only: bidirectional attention, masked language modelling. Encoder-decoder: bidirectional encoder, causal decoder with cross-attention, trained sequence-to-sequence (for example span corruption or translation). Decoder-only: causal attention, next-token prediction.
2. Every BERT token representation is built from the whole input, so a pooled vector summarises the entire sentence. A decoder's early positions never see later words. BERT can't write a story because it was trained to fill masked positions given both sides, not to predict the next token from the left context alone.
3. Under a causal mask, positions 0–2 never attend to position 4, and nothing else connects them. Their computation is literally identical, so the difference is exactly zero.
4. Every token is a training signal; one "continue the text" interface covers every task; a single stack with a single objective scales simply; and inference (one KV cache) is simple to optimise and serve. Any three.
5. Total: 2B + 24 × 64 × 50M = 2B + 76.8B = 78.8B. Active: 2B + 24 × 4 × 50M = 2B + 4.8B = 6.8B.
6. The router collapses onto a few experts. They get most of the training, while the others stay undertrained and their parameters are wasted, and per-expert load becomes uneven across devices. The loss E · Σ fₑ · Pₑ is smallest when tokens and probability are spread evenly, so adding a small multiple of it to the training loss pushes the router towards balance.
7. Memory: all 30B parameters must be resident, about 61 GB in bf16. Compute per token: about 3B active, so at batch 1 it computes like a 3B model (and reads only the chosen experts' weights). At batch 256, different tokens choose different experts, so almost all experts' weights are read each step. Bandwidth then looks more like a 30B model, although the FLOPs per token are still about 3B.
8. It uses multi-head latent attention (MLA): keys and values are compressed into a 512-dimensional latent per token. That makes its KV cache much smaller than standard attention's.

</details>

### Journal prompt

Choose a task from your work, for example routing incoming support tickets, searching runbooks, or summarising incident timelines. Which architecture family would you reach for first, and roughly what size? Would MoE help or hurt, given the hardware you'd actually run it on? Write half a page, and come back to it after Day 78.

### Study with NotebookLM

Add to your **Week 15** notebook: this session file; Devlin et al., [BERT](https://arxiv.org/abs/1810.04805); Raffel et al., [T5](https://arxiv.org/abs/1910.10683); Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961); and Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066).

Prompts:

- "Compare BERT's and T5's pre-training objectives. What does each paper say about why their choice works?"
- "Explain the Switch Transformer's load-balancing loss term by term, and what the capacity factor is for."
- "Quiz me: give me ten model descriptions (attention pattern, objective, parameter counts) and ask me to classify each and estimate its active parameters."

## Stretch goals (optional)

1. **Top-1 vs top-2.** Train the toy MoE with k=1 and k=4. How do the loss and the expert counts change? Switch Transformers argued that top-1 is enough. Does it hold here?
2. **Count a third model.** Build `openai/gpt-oss-120b` on the meta device and compute its total and active parameters. OpenAI quotes 117B total and 5.1B active. Do you match?
3. **Config archaeology.** Download the `config.json` of three models from the Learn §5 table and identify, for each, its attention type (MHA, GQA, MLA, hybrid), its context length and its vocabulary size.

## Further reading

- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) (2018).
- Raffel et al., [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) (2019), the T5 paper.
- Warner et al., [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT)](https://arxiv.org/abs/2412.13663) (2024).
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) (2017).
- Fedus, Zoph and Shazeer, [Switch Transformers](https://arxiv.org/abs/2101.03961) (2021).
- Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024).
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024).
- DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434) (2024), which introduced multi-head latent attention.
- Yang et al., [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) (2024), one of the linear-attention designs used in hybrid models.
- OpenAI, [gpt-oss model card](https://huggingface.co/openai/gpt-oss-20b).

## New terms

encoder-only, encoder-decoder, decoder-only, bidirectional attention, masked language modelling (MLM), span corruption, cross-attention, mixture of experts (MoE), expert, router (gating network), top-k routing, total vs active parameters, load-balancing (auxiliary) loss, router collapse, fine-grained experts, shared expert, expert parallelism, meta device, multi-head latent attention (MLA), sliding-window attention, hybrid (linear) attention, image-text-to-text (multimodal) model
