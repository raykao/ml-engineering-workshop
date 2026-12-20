# Month 4 — Transformers and language models from the inside

> Days 61–80 · ~40 hours · laptop CPU is enough · no paid services required

## Why this month matters

Months 1–3 treated models as artifacts to train, package, ship and watch. From Month 4 on, the
models are large language models (LLMs), and nearly every infrastructure decision about them
(context limits, GPU memory, batch sizes, latency targets, cost per token) follows from a handful
of mechanics: how text becomes tokens, how attention works, how a model is trained and how it
generates one token at a time. This month you learn those mechanics by **building them**: a
tokenizer, attention, a transformer block and a small generative pre-trained transformer (GPT)
that you train on your laptop. Then you meet the real ecosystem (Hugging Face Transformers,
open-weight models, licences, the key–value (KV) cache) and finish with the most common way to
put an LLM to work on your own documents: retrieval-augmented generation (RAG), with evals.

Everything runs on a laptop CPU. The models are deliberately small (an 810,000-parameter GPT,
135M- and 360M-parameter instruction-tuned models), so you can see every number, but the maths
you learn (6·N·D training FLOPs, KV-cache memory, why decode is memory-bandwidth bound) is the
same maths that sizes a 70B-parameter deployment in Month 6.

## Outcomes

By Day 80 you can:

1. Train a byte-level byte-pair encoding (BPE) tokenizer, compare it with production tokenizers,
   and explain why the same text costs different numbers of tokens in different models.
2. Explain language modelling as next-token prediction, and compute cross-entropy and perplexity.
3. Write causal scaled dot-product attention, multi-head attention and a pre-LayerNorm transformer
   block with rotary position embeddings (RoPE) from scratch, and verify them against PyTorch.
4. Implement, train and sample from a nanoGPT-style GPT on CPU, and read its loss curve.
5. Estimate training compute with C ≈ 6·N·D, apply Chinchilla-style scaling to a budget, and
   reason about data quality.
6. Load and run open-weight models with Hugging Face Transformers 5, use chat templates, and read
   model cards and licences.
7. Compare decoder-only, encoder-only, encoder-decoder and mixture-of-experts (MoE) models, and
   describe the open-weight landscape as of December 2026.
8. Implement a KV cache, measure its speed-up, and calculate KV-cache memory for a real model,
   including the effect of grouped-query attention (GQA).
9. Describe the pretraining → supervised fine-tuning (SFT) → preference tuning (RLHF, DPO)
   pipeline and what each stage changes.
10. Build semantic search and a RAG pipeline with BM25, dense, hybrid and reranked retrieval;
    choose between prompting, RAG, fine-tuning and pretraining; and evaluate retrieval and
    faithfulness with metrics you can compute and defend.

## Sessions

| Week | Day | Session |
| --- | --- | --- |
| **13 — Text as data** | 61 | [Tokenization: BPE (byte-pair encoding), WordPiece, SentencePiece; build a BPE tokenizer](week-13-text-as-data/day-061-tokenization-and-bpe.md) |
| | 62 | [Language modeling as next-token prediction; a bigram model; cross-entropy and perplexity](week-13-text-as-data/day-062-bigram-language-model.md) |
| | 63 | [Attention from scratch: queries, keys, values, scaled dot-product, causal masking](week-13-text-as-data/day-063-attention-from-scratch.md) |
| | 64 | [The transformer block: multi-head attention, MLP, residuals, LayerNorm, positional encodings (RoPE)](week-13-text-as-data/day-064-the-transformer-block.md) |
| | 65 | [Paper day: *Attention Is All You Need* with NotebookLM + week review](week-13-text-as-data/day-065-paper-day-attention.md) |
| **14 — Build and train a small GPT** | 66 | [Implement a GPT in PyTorch (nanoGPT-style)](week-14-build-a-small-gpt/day-066-implement-a-gpt.md) |
| | 67 | [Train it on a small corpus; read the loss curve; sample from it](week-14-build-a-small-gpt/day-067-train-and-sample.md) |
| | 68 | [Decoding strategies: greedy, temperature, top-k, top-p](week-14-build-a-small-gpt/day-068-decoding-strategies.md) |
| | 69 | [Scaling laws and compute budgets (FLOPs ≈ 6·N·D), data quality and mixture](week-14-build-a-small-gpt/day-069-scaling-laws-and-compute.md) |
| | 70 | [Week project: your own tiny GPT, tracked in MLflow, published to Hugging Face Hub](week-14-build-a-small-gpt/day-070-week-project-tiny-gpt.md) |
| **15 — The modern LLM ecosystem** | 71 | [Hugging Face Transformers: `AutoModel`, pipelines, model cards, licenses](week-15-modern-llm-ecosystem/day-071-hugging-face-transformers.md) |
| | 72 | [Architecture families: decoder-only, encoder-only, encoder-decoder, mixture of experts (MoE); open-weight model landscape](week-15-modern-llm-ecosystem/day-072-architecture-families.md) |
| | 73 | [Inference mechanics: prefill vs decode, KV (key-value) cache, memory math, why decode is memory-bandwidth bound](week-15-modern-llm-ecosystem/day-073-inference-mechanics-kv-cache.md) |
| | 74 | [The LLM training pipeline: pretraining → SFT (supervised fine-tuning) → RLHF (reinforcement learning from human feedback) / DPO](week-15-modern-llm-ecosystem/day-074-the-llm-training-pipeline.md) |
| | 75 | [Paper day: InstructGPT and the Llama papers + week review](week-15-modern-llm-ecosystem/day-075-paper-day-instructgpt-and-llama.md) |
| **16 — Embeddings, retrieval, and when not to train** | 76 | [Embedding models and vector databases; semantic search](week-16-embeddings-and-retrieval/day-076-embeddings-and-vector-search.md) |
| | 77 | [Retrieval-augmented generation (RAG): chunking, retrieval, reranking](week-16-embeddings-and-retrieval/day-077-retrieval-augmented-generation.md) |
| | 78 | [Prompting vs RAG vs fine-tuning vs pretraining: a decision framework](week-16-embeddings-and-retrieval/day-078-prompting-rag-or-fine-tuning.md) |
| | 79 | [Evaluating retrieval and generation: recall@k, MRR (mean reciprocal rank), faithfulness](week-16-embeddings-and-retrieval/day-079-evaluating-retrieval-and-generation.md) |
| | 80 | [Month 4 capstone: tiny GPT + RAG demo with evals](week-16-embeddings-and-retrieval/day-080-month-4-capstone.md) |

### The weeks in brief

- **Week 13 — Text as data.** From raw bytes to a transformer block. You train a byte-level BPE
  tokenizer and compare it with `tiktoken` and a Hugging Face tokenizer, fit a bigram model and
  measure perplexity, write attention with a causal mask and check it against PyTorch's
  `scaled_dot_product_attention`, and assemble a pre-LayerNorm block with RoPE (testing its
  relative-position property). Friday is a paper day on *Attention Is All You Need*.
- **Week 14 — Build and train a small GPT.** Your own nanoGPT-style model, trained on tiny
  Shakespeare on CPU in a few minutes. You read the loss curve, implement greedy, temperature,
  top-k and top-p sampling, work through Kaplan and Chinchilla scaling laws with real compute
  budgets, and package the model with a model card, tracked in MLflow and ready for the Hugging
  Face Hub.
- **Week 15 — The modern LLM ecosystem.** Transformers 5 with SmolLM2 on CPU, chat templates and
  licences; the architecture families and today's open-weight models; prefill versus decode, a
  KV cache you implement and measure, and the memory maths that drives serving; and the
  pretraining → SFT → RLHF/DPO pipeline, with InstructGPT and the Llama papers on Friday.
- **Week 16 — Embeddings, retrieval, and when not to train.** Sentence embeddings and faiss
  indexes, a RAG pipeline over the Month 1 notes (chunking, BM25, dense, hybrid, cross-encoder
  reranking, a refusal gate), a decision framework for prompting versus RAG versus fine-tuning
  versus pretraining, and retrieval and faithfulness evals on a hand-built golden set. The
  capstone serves it all, plus your tiny GPT, behind one FastAPI service with an evaluation gate.

## Prerequisites, accounts and costs

- **Knowledge:** Months 1–3. In particular, gradients and cross-entropy (Days 8–9 and 12), PyTorch
  training loops (Month 2), MLflow tracking (Days 16–17), eval gates in CI (Day 19) and a FastAPI
  inference service (Day 47).
- **Hardware:** a laptop CPU with 8 GB of RAM or more. No GPU is needed. Training runs take minutes,
  and some labs take 3–5 minutes on a busy machine.
- **Downloads:** tiny Shakespeare (about 1 MB) and about 1.5 GB of Hugging Face models, cached after
  the first run: SmolLM2-135M-Instruct (257 MB) and SmolLM2-360M-Instruct (691 MB), the
  all-MiniLM-L6-v2 embedder and ms-marco-MiniLM-L6-v2 reranker (about 90 MB each), and an NLI
  (natural language inference) cross-encoder (about 280 MB) for faithfulness checks.
- **Accounts:** a free [Hugging Face](https://huggingface.co/join) account, only if you want to
  publish your tiny GPT on Day 70 (the reference run prepares the upload but doesn't push it).
  No paid services are used this month.
- **Costs:** none.

## Reference labs

Each session's Build section links to a reference solution in [labs/week_13](../../labs/week_13/),
[labs/week_14](../../labs/week_14/), [labs/week_15](../../labs/week_15/) and
[labs/week_16](../../labs/week_16/). Do the lab yourself in your own `ml-lab` repository first,
then compare.

```bash
uv sync                                               # once
uv run python labs/week_13/day_061_tokenization.py    # run any lab as a script
uv run pytest labs/week_13 labs/week_14 labs/week_15 labs/week_16 -q   # this month's tests
```

Labs write their outputs (plots, checkpoints, logs, MLflow databases) to each week's `output/`
folder, which Git ignores. Week 14 trains the tiny GPT checkpoint that Weeks 15 and 16 reuse; if
it's missing, those labs train it first. To browse a week's MLflow runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///labs/week_16/output/mlflow.db --port 18400
```

The capstone service runs with `uv run uvicorn labs.week_16.app:app --port 18480`.

## Milestone and portfolio artifact

The **Month 4 capstone (Day 80)** is a FastAPI service that answers questions over the Month 1
notes with sources, refuses questions the notes don't cover, exposes semantic search and serves
the GPT you trained yourself. An evaluation gate checks retrieval quality, refusals, answer
faithfulness, latency and the GPT's validation loss, and the release candidate is recorded in
MLflow. Along the way you also have a from-scratch BPE tokenizer, a tested attention and
transformer implementation, a packaged tiny GPT with a model card (Day 70) and a KV-cache
benchmark (Day 73), all worth showing.

## Suggested NotebookLM setup for this month

Create one NotebookLM notebook per week, as in Month 1 (Day 5). For each week, add:

- the five session files for that week,
- the papers from the two paper days (Days 65 and 75) and any other "Further reading" you
  actually read,
- your own journal entries for the week.

This month is dense with mechanics, so use the notebook to quiz yourself on derivations: "walk me
through the shapes in multi-head attention", "derive the KV-cache size for this config", "why is
C ≈ 6·N·D?". Check its answers against the session text and your lab output.
