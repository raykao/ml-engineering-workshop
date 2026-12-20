# Day 65 — Paper day: *Attention Is All You Need* with NotebookLM + week review

> **Month 4 · Week 13 · Session 65 of 120** · ~2 hours
> **Prerequisites:** Days 61–64 (tokenization, language modeling, attention, the transformer block)
> **You will leave with:** a structured reading of Vaswani et al. (2017) with five of its claims checked in code, a NotebookLM study plan you can reuse for any paper, a list of what has changed since 2017, and a Week 13 self-assessment.

## Learning objectives

- **Apply** a three-pass reading method to a research paper, using NotebookLM as a study partner without letting it read for you.
- **Map** each section of *Attention Is All You Need* to the code you wrote on Days 63–64.
- **Verify** claims from the paper in code: model sizes, the per-layer cost comparison (Table 1), the learning-rate schedule and label smoothing.
- **Contrast** the 2017 encoder-decoder transformer with the decoder-only models you'll build and use for the rest of the course.
- **Assess** your Week 13 knowledge against a checklist and plan what to revisit.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 61–64 |
| 0:10–0:40 | Learn | How to read a paper; the paper's map; what changed since 2017 |
| 0:40–1:40 | Build | Read with NotebookLM; check five claims in code; reproduce GPT-2 small's size |
| 1:40–2:00 | Reflect | Check your understanding, Week 13 self-assessment, journal |

## Warm-up (10 min)

1. Your tokenizer gives 1,000 tokens for a passage that another gives as 500. Which model can see more of a long document, and what other cost does the 1,000-token tokenizer impose?
2. Loss 2.48 nats per character. Perplexity? Bits per character?
3. Why is the attention score divided by √d_k?
4. Pre-LN or post-LN: which did the 2017 paper use?
5. What property of RoPE did you verify on Day 64?

<details>
<summary>Answers</summary>

1. The one with 500 tokens fits twice as much text in the same context window. The 1,000-token tokenizer also doubles the number of sequential decode steps (and so the time) to generate the same text, and doubles attention and KV-cache sizes for the same document.
2. exp(2.48) ≈ 11.9. 2.48 / ln 2 ≈ 3.58 bits per character.
3. q·k has variance d_k for unit-variance entries. Dividing by √d_k restores unit variance, so softmax doesn't saturate and gradients keep flowing, whatever the head size.
4. Post-LN: `LayerNorm(x + Sublayer(x))`.
5. The rotated query–key dot product depends only on the relative offset m − n.

</details>

## Learn (30 min)

### 1. Why read this paper

*Attention Is All You Need* (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin; Google; NeurIPS 2017; [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)) introduced the **transformer**: a sequence model built entirely from attention and feed-forward layers, with no recurrence and no convolutions. It was written as a machine-translation paper. Nearly every LLM, embedding model and speech model you'll use in this course descends from it.

You've already built most of it, so you can read it as an engineer checking a design document against an implementation, not as a student meeting new ideas. That's the best way to learn to read papers.

### 2. A three-pass reading method

S. Keshav's [*How to Read a Paper*](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf) suggests three passes, each with a different goal:

1. **First pass (10 minutes): what is this?** Read the title, abstract, introduction, section headings and conclusion; glance at figures and tables. Answer the "five Cs": *Category* (what kind of paper?), *Context* (what does it build on?), *Correctness* (do the assumptions look valid?), *Contributions* (what's new?), *Clarity* (is it well written?).
2. **Second pass (about an hour): what does it say?** Read everything except proofs and fine details. Study every figure and table: what are the axes, what's the baseline, are error bars shown? Note the references you'd need to read next.
3. **Third pass (hours): could I re-implement it?** Rebuild the work in your head (or in code), challenging every assumption. You've effectively done this for Sections 3.1–3.5 already this week.

> **Infra analogy.** It's how you'd read an unfamiliar incident postmortem: skim the summary and timeline first, then read the root-cause analysis and graphs, and only then dig into the exact config diff. **Where it breaks:** a postmortem is trying to tell you what happened. A paper is also trying to *persuade* you that its method is better, so the second pass should actively look for what's missing (baselines, ablations, variance across runs).

### 3. The paper's map, and where your code is

| Section | Content | Your code |
| --- | --- | --- |
| 1–2 Introduction, Background | RNNs are sequential; attention already used *with* RNNs; self-attention defined | Day 63 Learn §1 |
| 3.1 Encoder and decoder stacks | 6 + 6 layers, residual + LayerNorm (post-LN), d_model = 512 | `Block(pre_norm=False)` |
| 3.2.1 Scaled dot-product attention | The formula and the √d_k footnote | `attention.py` |
| 3.2.2 Multi-head attention | h = 8 heads of 64 | `MultiHeadAttention` |
| 3.2.3 Applications of attention | Encoder self-attention, masked decoder self-attention, encoder-decoder (cross-) attention | `causal=True`; cross-attention in Day 63 stretch goal 3 |
| 3.3 Position-wise feed-forward | d_ff = 2,048, ReLU | `MLP` (we use GELU) |
| 3.4 Embeddings and softmax | Weight tying between the two embedding matrices and the output layer; embeddings scaled by √d_model | Day 66 |
| 3.5 Positional encoding | Sinusoids; learned embeddings performed about the same | `sinusoidal_positions` |
| 4 Why self-attention | Table 1: per-layer cost, sequential operations, path length | Build Step 2 |
| 5 Training | WMT 2014 data, 8 P100 GPUs, Adam with warm-up schedule, dropout 0.1, label smoothing 0.1 | Build Steps 3–4 |
| 6 Results | BLEU on English–German and English–French; Table 3 ablations; parsing | First and second pass |

Key numbers to know: Transformer **base** (d_model 512, d_ff 2,048, 8 heads, 6 layers each side) trained for 100,000 steps in about 12 hours on 8 NVIDIA P100 GPUs; Transformer **big** (1,024, 4,096, 16 heads) trained for 300,000 steps in 3.5 days. The big model reached 28.4 **BLEU** (bilingual evaluation understudy, an n-gram overlap score against reference translations) on WMT 2014 English–German and 41.8 on English–French, beating previous single models and ensembles at a fraction of the training cost.

### 4. What changed between 2017 and today's LLMs

The 2017 design is recognisable in every modern LLM, but almost every detail has been revised. This table is worth memorising, because it explains most of what you'll see in model configs on Day 71:

| 2017 transformer | Typical open LLM today (Llama, Qwen, Mistral, SmolLM2) |
| --- | --- |
| Encoder-decoder, for translation | **Decoder-only**, trained on next-token prediction |
| Post-LN | Pre-LN (plus a final norm) |
| LayerNorm | RMSNorm |
| ReLU FFN, d_ff = 4d | SwiGLU FFN, hidden ≈ 8d/3 (often rounded up, or larger) |
| Sinusoidal absolute positions | RoPE, relative |
| Multi-head attention | Grouped-query attention (fewer K/V heads) |
| Dropout 0.1 | Usually no dropout during pretraining (one pass over huge data overfits little) |
| Adam, inverse-square-root schedule with warm-up | AdamW with warm-up then cosine or linear decay (or warmup-stable-decay) |
| ~37k shared BPE vocabulary | 32k–260k byte-level BPE vocabulary |
| 65M parameters, ~12 hours on 8 GPUs | 0.1B to over 1T parameters, up to millions of GPU-hours |

What hasn't changed: scaled dot-product attention, multiple heads, residual connections, normalisation, position-wise FFNs and learned token embeddings. The **core** is the same; the details have been tuned for stability and efficiency at scale.

### 5. A NotebookLM study plan for papers

NotebookLM (renamed **Gemini Notebook** in July 2026, at notebook.google.com; the course keeps the old name) is useful for papers because it answers *from your sources* with citations you can click. It's also an easy way to skip the reading. Use it in a fixed order so it supports the three passes instead of replacing them:

1. **Before the first pass:** add only the arXiv PDF. Ask nothing. Do your own 10-minute first pass and write the five Cs in your journal.
2. **After the first pass:** "Summarise the paper's contributions in five bullets, each with a citation." Compare with yours. Where they differ, find out who's right by clicking the citation.
3. **During the second pass:** ask about specific places you got stuck: "In Section 3.2.1, why does the footnote assume q and k have mean 0 and variance 1?", "What do the columns of Table 1 mean?" Don't ask it to explain whole sections.
4. **After the second pass:** add your Day 63 and Day 64 session files and code as sources. "Where does my implementation differ from the paper? Cite both." This is the most valuable question: a good answer should surface at least post-LN vs pre-LN and ReLU vs GELU. If it misses them, ask again more specifically, and note that the tool can miss things.
5. **Retrieval practice:** "Quiz me with ten questions on this paper, mixing numbers, design decisions and limitations. Wait for my answer before giving yours."
6. **Optional:** generate an Audio Overview and listen to it on a walk the next day as spaced review. Treat it as a summary that can be wrong, and check anything surprising against the PDF.

> **In production.** You'll read papers to evaluate claims vendors and model cards make ("our model uses GQA and a 128k context window"). The skill is the same: find the table that supports the claim, check the baseline, and look for what isn't reported.

## Build (60 min)

### Step 1 — Read the paper with NotebookLM (30 min)

Create a NotebookLM notebook called **"Paper: Attention Is All You Need"**. Follow the study plan in Learn §5, steps 1–4. Write the five Cs and three questions you still have in your journal. Keep this notebook: Day 75 adds InstructGPT and the Llama papers.

### Step 2 — Check the paper's claims in code (20 min)

The script is [`labs/week_13/day_065_paper_review.py`](../../../labs/week_13/day_065_paper_review.py).

```bash
uv run python labs/week_13/day_065_paper_review.py
```

```text
Transformer base: layers   44.1M + shared embedding 18.9M =  63.1M parameters
Transformer big : layers  176.4M + shared embedding 37.9M = 214.2M parameters
n (tokens)  self-attn n²·d  recurrent n·d²  cheaper
        50        1.28e+06        1.31e+07  self-attention
       512        1.34e+08        1.34e+08  tie (n = d)
      4096        8.59e+09        1.07e+09  recurrent
     32768        5.50e+11        8.59e+09  recurrent
sequential steps: self-attention O(1), recurrent O(n); max path length O(1) vs O(n)
lr at step 1: 1.75e-07  peak at 4000: 6.99e-04  at 100k: 1.40e-04
cross-entropy 0.072; with label smoothing 0.1: 0.372 (the model is penalised for being *too* confident)
a near-certain prediction: plain 0.0000, smoothed 1.500
GPT-2 small: 12 blocks × 7,087,872 + token emb 38,597,376 + position emb 786,432 + final LN 1,536 = 124,439,808
untrained LM loss should start near ln(V) = 10.82 nats
```

Work through each claim:

**Model size (Table 3).** Using PyTorch's `nn.Transformer` for the layers and one shared 37,000 × d embedding (Section 3.4 ties the encoder embedding, decoder embedding and output projection), you get 63.1M for base and 214.2M for big. The paper reports 65M and 213M. Within 3% is as close as you can get: the paper doesn't give its exact vocabulary size or say what it included in the count. Being able to reproduce a parameter count to a few percent from the hyperparameters is a skill you'll use constantly.

**Table 1 (per-layer cost).** Self-attention costs O(n²·d) per layer; a recurrent layer costs O(n·d²). With d = 512, self-attention is cheaper when n < d, exactly tied at n = d, and more expensive for long sequences. The paper's argument rested on typical translation sentences being much shorter than d, and on the other two columns: self-attention needs O(1) sequential operations (it parallelises across the sequence) and connects any two positions in one step, while an RNN needs O(n) of each. At n = 32,768 attention is 64× more expensive per layer than recurrence, which is why long context is still an active research area (Day 63 §7).

**Learning-rate schedule (Section 5.3).**

```python
def noam_lr(step, d_model=512, warmup=4000):
    return d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)
```

It rises linearly for 4,000 steps to a peak of 7.0e-4, then decays with the inverse square root of the step. Open `labs/week_13/output/day065_lr_schedule.png`. The warm-up is the post-LN stabiliser you read about on Day 64.

**Label smoothing (Section 5.4).** With ε = 0.1, the target puts 0.9 on the right class and spreads 0.1 over all classes. PyTorch builds it in: `F.cross_entropy(logits, target, label_smoothing=0.1)`. A near-certain correct prediction costs 0.0000 normally but 1.500 with smoothing: the model is discouraged from becoming over-confident. The paper notes it hurts perplexity ("the model learns to be more unsure") but improves accuracy and BLEU. Remember that when someone compares perplexities across training setups.

### Step 3 — Week review: reproduce GPT-2 small (10 min)

The last two lines build GPT-2 small from Day 64's `Block` (d = 768, 12 heads, 12 layers, 50,257-token vocabulary, 1,024 positions, tied output layer) and get **124,439,808** parameters. That's exactly the count Hugging Face reports for `openai-community/gpt2`. Nothing here is borrowed: every one of those parameters comes from code you wrote this week. On Day 66 you'll wrap these blocks into a trainable GPT, and an untrained one should start at ln(50,257) ≈ 10.82 nats of loss.

Run the whole Week 13 test suite and the linter:

```bash
uv run pytest labs/week_13 -q
uv run ruff check labs/week_13
```

```text
35 passed
All checks passed!
```

## Reflect (20 min)

### Check your understanding

1. The paper's three "desiderata" in Section 4 compare layer types on three criteria. Name them, and give self-attention's and recurrence's complexity for each.
2. Why did the authors divide by √d_k? Quote the footnote's reasoning in your own words.
3. What is weight tying in Section 3.4, and what does it save for a 50,257-token vocabulary at d = 768?
4. Name four differences between the 2017 transformer and SmolLM2-135M.
5. Label smoothing improved BLEU but hurt perplexity. What does that tell you about using perplexity to compare models?
6. Your count for Transformer base is 63.1M against the paper's 65M. Name two reasons it might differ, and say why that's acceptable.

<details>
<summary>Answers</summary>

1. Total computational complexity per layer (O(n²·d) vs O(n·d²)), the minimum number of sequential operations (O(1) vs O(n)) and the maximum path length between any two positions (O(1) vs O(n)).
2. For unit-variance, zero-mean components, q·k has variance d_k, so large d_k pushes the softmax into regions with extremely small gradients. Scaling by 1/√d_k counteracts it.
3. The same matrix is used for the input token embedding and the output projection to logits (in the paper, also for the second embedding). For GPT-2 small, that saves 50,257 × 768 ≈ 38.6M parameters, nearly a third of the model.
4. Any four of: decoder-only (no encoder or cross-attention); pre-LN; RMSNorm instead of LayerNorm; SwiGLU instead of ReLU; RoPE instead of sinusoidal positions; grouped-query attention (9 query heads, 3 KV heads); no dropout; byte-level BPE with a 49,152-token vocabulary; trained on next-token prediction rather than translation.
5. Perplexity rewards confident probability estimates, but a task metric (BLEU, accuracy) rewards getting the top answer right. A training choice can trade one for the other, so perplexity comparisons are only meaningful when the setups are otherwise the same.
6. The exact vocabulary size (they say "about 37,000"), whether biases or the positional table are counted, and any differences between `nn.Transformer` and their code (e.g. a final LayerNorm). The point of the check is order-of-magnitude agreement, and 3% is plenty to confirm you understand the architecture.

</details>

### Week 13 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 14. Week 14 turns these parts into a GPT you train yourself.

**Tokenization (Day 61)**

- [ ] Explain why models use subword tokens instead of characters or words. (Day 61)
- [ ] Train a byte-level BPE tokenizer and encode/decode text with it, by hand on a small example. (Day 61)
- [ ] Explain the differences between BPE, WordPiece and SentencePiece's Unigram model. (Day 61)
- [ ] Count tokens with tiktoken and a Hugging Face tokenizer, and explain why the counts differ. (Day 61)
- [ ] Explain why a model must be served with exactly the tokenizer it was trained with. (Day 61)

**Language modeling (Day 62)**

- [ ] Write the chain-rule factorisation of a sequence's probability and explain why it reduces to next-token prediction. (Day 62)
- [ ] Build a bigram model by counting and as a PyTorch module. (Day 62)
- [ ] Convert between cross-entropy (nats), bits and perplexity. (Day 62)
- [ ] State the loss an untrained model should start at, and what it means if yours doesn't. (Day 62)
- [ ] Explain why perplexities from different tokenizers can't be compared, and compute bits per byte instead. (Day 62)

**Attention (Day 63)**

- [ ] Write scaled dot-product attention from memory and explain query, key and value. (Day 63)
- [ ] Explain why scores are divided by √d_k, with the variance argument. (Day 63)
- [ ] Build causal and padding masks, and test that future tokens can't affect past outputs. (Day 63)
- [ ] Explain the causal-mask alignment problem when queries are fewer than keys. (Day 63)
- [ ] Estimate attention memory for a given sequence length and say what FlashAttention changes. (Day 63)

**The transformer block (Day 64)**

- [ ] Implement multi-head attention as one projection and a reshape. (Day 64)
- [ ] Draw a pre-LN block and explain why modern LLMs use pre-LN instead of post-LN. (Day 64)
- [ ] Estimate a transformer's parameters with 12·d² per block plus embeddings. (Day 64)
- [ ] Explain SwiGLU and why its hidden size is about 8d/3. (Day 64)
- [ ] Compare sinusoidal, learned and rotary positional encodings, and explain RoPE's relative-position property. (Day 64)

**Reading papers (Day 65)**

- [ ] Read a paper in three passes and use NotebookLM without letting it read for you. (Day 65)
- [ ] List five differences between the 2017 transformer and a modern decoder-only LLM. (Day 65)

### Journal prompt

Write the five Cs for *Attention Is All You Need*. Then answer: if you'd been a reviewer in 2017, what one extra experiment would you have asked for? (One option: the paper reports a single training run per configuration, with no variance across seeds.)

### Study with NotebookLM

Use the **"Paper: Attention Is All You Need"** notebook from Step 1. Add this week's five session files and The Annotated Transformer (below).

- "Using my Week 13 notes and the paper, generate a 15-question quiz covering tokenization, perplexity, attention and the transformer block. Mix calculation and explanation questions."
- "Which of the self-assessment items in my Day 65 notes am I most likely to get wrong, based on the misconceptions people commonly have about transformers? Test me on those."
- "Explain the encoder-decoder cross-attention in Section 3.2.3 and compare it with what a decoder-only model does instead."

## Stretch goals (optional)

1. **The Annotated Transformer.** Work through Harvard NLP's line-by-line implementation (link below) and list three implementation details the paper leaves out.
2. **Table 3 row (E).** The paper says learned positional embeddings performed nearly identically to sinusoids. After Day 67, swap the positional encoding in your GPT and test that claim on tiny Shakespeare.
3. **Reproduce Table 1's other rows.** Add a convolutional layer (O(k·n·d²)) and restricted self-attention (O(r·n·d)) to the comparison and plot all four against n.

## Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017).
- S. Keshav, [How to Read a Paper](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf) (ACM SIGCOMM Computer Communication Review, 2007).
- Harvard NLP, [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/).
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019), the move to decoder-only, pre-LN models.
- Google, [Gemini Notebook (formerly NotebookLM)](https://notebook.google.com/).

## New terms

transformer, encoder-decoder transformer, three-pass reading method, BLEU (bilingual evaluation understudy), weight tying, label smoothing, inverse-square-root learning-rate schedule, ablation, decoder-only model
