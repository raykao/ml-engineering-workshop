# Day 75 — Paper day: InstructGPT and the Llama papers + week review

> **Month 4 · Week 15 · Session 75 of 120** · ~2 hours
> **Prerequisites:** Day 65 (how to read a paper; your NotebookLM paper notebook), Day 69 (scaling laws, C ≈ 6·N·D), Day 73 (KV-cache memory), Day 74 (SFT, reward models, RLHF, DPO)
> **You will leave with:** a working knowledge of the four papers that define the open LLM recipe: InstructGPT for post-training, and Llama 1, 2 and 3 for open-weight pretraining at scale. You'll also have their headline numbers reproduced in code from the architectures they describe, and a self-assessment for Week 15.

## Learning objectives

- **Summarise** each paper's contribution, data, method and limitations in the five Cs format from Day 65.
- **Reproduce** published parameter counts and training compute from the architecture tables, and **explain** any gaps.
- **Trace** how the open recipe evolved from Llama 1 to Llama 3: data scale, tokens per parameter, grouped-query attention (GQA), context length and post-training.
- **Connect** InstructGPT's three stages to the losses you implemented on Day 74.
- **Assess** your Week 15 skills and pick what to revisit.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 71–74 |
| 0:10–0:40 | Learn | The four papers: what each contributed and what to look for |
| 0:40–1:40 | Build | Read with NotebookLM; reproduce the papers' numbers in code |
| 1:40–2:00 | Reflect | Check your understanding, Week 15 self-assessment, journal |

## Warm-up (10 min)

1. What does C ≈ 6·N·D estimate, and what does Chinchilla say the ratio D/N should be?
2. What does grouped-query attention change, and what does it save?
3. Name InstructGPT's three training stages in order.
4. Under the Llama community licences, can you use the weights commercially?

<details>
<summary>Answers</summary>

1. Training compute in FLOPs (floating-point operations) for N parameters and D tokens: about 2 FLOPs per parameter per token forward and 4 backward. Chinchilla (Hoffmann et al., 2022) found compute-optimal training uses about 20 tokens per parameter.
2. Several query heads share each key/value head. The KV cache shrinks by the ratio of query heads to KV heads (3× for SmolLM2's 9 query heads to 3 KV heads; 4× for Llama 3 8B's 32 to 8), and so does the memory bandwidth spent reading it during decode (Day 73).
3. Supervised fine-tuning on demonstrations; reward-model training on rankings; reinforcement learning (PPO, proximal policy optimization) against the reward model.
4. Generally yes, under conditions. The Llama 2 and Llama 3 community licences allow commercial use but require a separate licence from Meta for products with over 700 million monthly active users, and carry an acceptable-use policy and attribution requirements (Day 71). They aren't OSI (Open Source Initiative)-approved open-source licences.

</details>

## Learn (30 min)

### 1. Why these four papers

Together they describe almost everything about how today's open-weight chat models are built. InstructGPT showed that **post-training**, not scale alone, makes a model useful. The Llama papers made the pretraining recipe public, and each generation moved it towards what open models do now: more data per parameter, GQA, longer context, and simpler preference tuning. When a model card says "Llama architecture" (as SmolLM2's config did on Day 71), these papers are the specification.

Use Day 65's three-pass method, but read selectively. These are long papers; Llama 3 alone is 92 pages. The table below tells you where to spend your second pass.

### 2. InstructGPT — Ouyang et al., 2022 (arXiv 2203.02155)

*Training language models to follow instructions with human feedback.*

- **Problem.** GPT-3 was trained to continue internet text, not to do what users ask. Its outputs were often unhelpful, untruthful or toxic: the model was **misaligned** with users' intent.
- **Method.** The three stages from Day 74, run on prompts that customers had submitted to the OpenAI API (plus some written by labellers):
  1. SFT on about 13,000 training prompts with labeller-written demonstrations.
  2. A reward model trained on rankings of K = 4 to 9 sampled outputs for each of about 33,000 prompts. Each ranking yields C(K, 2) comparisons, trained with the Bradley–Terry loss (the paper's equation 1). All comparisons from one prompt go in the same batch, to avoid overfitting.
  3. PPO on about 31,000 prompts against the reward model, with a KL (Kullback–Leibler) penalty against the SFT model. The **PPO-ptx** variant also mixes in pretraining gradients to reduce the alignment tax.
- **Headline results.**
  - Labellers preferred outputs from the 1.3B-parameter InstructGPT to those of the 175B GPT-3, despite it having over 100 times fewer parameters.
  - The 175B InstructGPT was preferred to GPT-3 85 ± 3% of the time, and to few-shot-prompted GPT-3 71 ± 4% of the time.
  - Truthfulness improved and toxicity fell slightly when the model was asked to be respectful, but bias didn't measurably improve.
- **Limitations the authors state.** Alignment is to a specific group: about 40 contractors, the researchers, and API customers' use cases. That isn't "human values". Inter-labeller agreement was 72.6 ± 1.5%. The model still follows harmful instructions when asked.

What to look for: the human-evaluation figures, the labeller instructions in the appendix, and the "alignment tax" discussion. Notice that the reward model is a 6B model, not 175B; the paper found larger reward models less stable to train.

### 3. LLaMA (1) — Touvron et al., February 2023 (arXiv 2302.13971)

*LLaMA: Open and Efficient Foundation Language Models.*

- **Claim.** You can train state-of-the-art models using only publicly available data, and smaller models trained on *more* tokens are better for deployment, because inference cost depends on model size, not training compute.
- **Architecture.** A GPT-style decoder-only transformer plus three changes you know from Day 64: pre-normalisation with RMSNorm, SwiGLU feed-forward layers, and rotary embeddings (RoPE). Table 2 gives the sizes (6.7B, 13.0B, 32.5B, 65.2B), with 1.0T tokens for the two smaller models and 1.4T for the larger two, and a 2,048-token context.
- **Results.** LLaMA-13B outperformed GPT-3 (175B) on most benchmarks, at a tenth of the size.
- **The Chinchilla connection.** Chinchilla optimises training compute. LLaMA deliberately trained past that point (the 7B saw about 148 tokens per parameter, as you'll compute) because a smaller model that's been trained longer is cheaper to serve for its whole life.

The weights were released under a research-only licence; they leaked within a week, which accelerated the open-model ecosystem.

### 4. Llama 2 — Touvron et al., July 2023 (arXiv 2307.09288)

*Llama 2: Open Foundation and Fine-Tuned Chat Models.*

- **Pretraining.** 2T tokens (40% more than Llama 1), context doubled to 4,096 tokens, and **grouped-query attention** for the 34B and 70B models to cut KV-cache memory at inference.
- **Post-training is most of the paper.** Llama 2-Chat was built with:
  - SFT on 27,540 high-quality annotations. The section is titled "Quality Is All You Need".
  - Over 1 million binary human comparisons ("Meta reward modeling data"), used to train two separate reward models, one for helpfulness and one for safety.
  - Iterative RLHF: rejection sampling (pick the best of several samples by reward and fine-tune on it), followed by PPO.
  - Ghost Attention (GAtt) to make system instructions persist across turns.
- **Safety.** A long section on safety tuning, red-teaming and evaluation. The weights came under the Llama 2 Community License, which allows commercial use.

What to look for: the reward-model figures, how the RLHF versions improved, and the honest discussion of the trade-off between helpfulness and safety.

### 5. The Llama 3 Herd of Models — Llama Team, Meta, July 2024 (arXiv 2407.21783)

- **Scale.** The flagship is a 405B dense transformer (126 layers, model dimension 16,384, 128 attention heads, 8 KV heads), trained on 15.6T tokens with 3.8 × 10²⁵ FLOPs, on up to 16,000 H100 GPUs. Every size uses GQA with 8 KV heads and a 128K-token vocabulary.
- **Three levers.** The authors frame the work as data, scale and *managing complexity*. They chose a standard dense model over a mixture of experts (MoE) for training stability, and DPO (direct preference optimization) over PPO for post-training.
- **Data.** Heavy filtering and deduplication, model-based quality classifiers, and a mixture of roughly 50% general knowledge, 25% maths and reasoning, 17% code and 8% multilingual tokens. Annealing on high-quality data comes at the end (Day 74's mid-training).
- **Scaling laws for the 405B.** The authors fitted their own scaling laws to choose the flagship's size. The extrapolated compute-optimal point for their budget was 402B parameters on 16.55T tokens. The 8B and 70B models were deliberately trained far beyond compute-optimal.
- **Context.** Pretraining at 8K tokens, then a continued-pretraining stage that extends context to 128K.
- **Post-training.** Rounds of SFT and DPO with rejection-sampled data, plus specialised data for code, maths, tool use and long context.
- **Infrastructure.** A long section covers training at 16K-GPU scale, including how often hardware failed and the parallelism scheme. It's worth skimming if you run clusters: this is Month 6's world.

### 6. The arc in one table

| | GPT-3 (2020) | InstructGPT (2022) | Llama 1 (Feb 2023) | Llama 2 (Jul 2023) | Llama 3 (Jul 2024) |
| --- | --- | --- | --- | --- | --- |
| Largest size | 175B | 175B | 65B | 70B | 405B |
| Training tokens | 300B | (GPT-3 base) | 1.0–1.4T | 2T | 15.6T (405B), ~15T (8B, 70B) |
| Context | 2K | 2K | 2K | 4K | 8K → 128K |
| Attention | MHA | MHA | MHA | GQA (34B, 70B) | GQA (all) |
| Post-training | none | SFT + RM + PPO | none (base only) | SFT + RM + rejection sampling + PPO | SFT + rejection sampling + DPO |
| Weights | closed | closed | research licence | community licence | community licence |

(MHA is multi-head attention; RM is reward model.)

## Build (60 min)

### Step 1 — Read with NotebookLM (30 min)

Reopen the paper notebook from Day 65 and rename it **"Papers: transformers and LLMs"**. NotebookLM is now Gemini Notebook, at notebook.google.com. Add the four PDFs from arXiv. Follow Day 65's study plan, with these papers in mind:

1. Do your own first pass on InstructGPT (abstract, figures 1–2, conclusion) and on the Llama 3 paper (abstract, Sections 1–3.2). Write the five Cs for each in your journal.
2. Ask: "For each of the four papers, list the training stages and the amount of data used in each. Cite the tables." Check two of the citations yourself.
3. Ask: "How did post-training change between InstructGPT, Llama 2 and Llama 3, and what reasons do the authors give for each change?" Compare the answer with Learn §6.
4. Add your Day 74 session file as a source, then ask: "Where does my Day 74 description of RLHF and DPO differ from what these papers actually did?"

### Step 2 — Reproduce the papers' numbers (25 min)

Parameter counts follow exactly from an architecture table. [`labs/week_15/papers.py`](../../../labs/week_15/papers.py) computes them for any Llama-architecture model:

```python
def llama_params(d_model, n_layers, ffn, n_heads, n_kv_heads, vocab, tied=False):
    head_dim = d_model // n_heads
    attn = d_model * d_model * 2 + 2 * d_model * n_kv_heads * head_dim   # q, o + k, v
    mlp = 3 * d_model * ffn                                               # gate, up, down
    norms = 2 * d_model
    embed = vocab * d_model * (1 if tied else 2)                          # input + output
    return n_layers * (attn + mlp + norms) + d_model + embed
```

Llama 1's paper doesn't print the feed-forward width. It follows from the SwiGLU rule you met on Day 64, 2/3 × 4d rounded up to a multiple of 256, in `swiglu_hidden`. Run:

```bash
uv run python labs/week_15/day_075_paper_review.py
```

```text
Llama 1      d    FFN     ours  paper  tokens tok/param       6ND
7B        4096  11008    6.74B   6.7B   1.0T       148  4.04e+22
13B       5120  13824   13.02B  13.0B   1.0T        77  7.81e+22
33B       6656  17920   32.53B  32.5B   1.4T        43  2.73e+23
65B       8192  22016   65.29B  65.2B   1.4T        21  5.48e+23

Llama 2 70B: 68.98B params with 8 KV heads (78.37B if it kept 64); 2.0T tokens -> 29 tokens/param, 6ND = 8.28e+23 FLOPs
KV cache per 4,096-token sequence (bf16): GQA 1.25 GiB vs MHA 10.00 GiB
Llama 3 8B   :   8.03B params
Llama 3 70B  :  70.55B params
Llama 3 405B : 405.85B params
405B on 15.6T tokens: 6ND = 3.80e+25 FLOPs (paper: 3.8e25); 38 tokens/param
8B on ~15T tokens: 1,868 tokens/param, ~93x Chinchilla's 20
cross-check: transformers builds the 8B config with 8,030,261,248 params; our formula says 8,030,261,248

InstructGPT data: ~13k SFT prompts, 33k reward-model prompts, 31k PPO prompts
ranking K=4 responses yields C(4,2) = 6 reward-model training pairs
ranking K=6 responses yields C(6,2) = 15 reward-model training pairs
ranking K=9 responses yields C(9,2) = 36 reward-model training pairs
the paper trains on all C(K,2) pairs from one prompt as a single batch element to avoid overfitting
```

**What just happened?**

- **The papers' parameter counts come out of their tables** to within 0.1B. The "7B" model is 6.74B: the names are rounded. The formula matches transformers' own `LlamaForCausalLM`, built on the meta device so no memory is allocated, to the last parameter: 8,030,261,248.
- **6·N·D reproduces Llama 3's stated compute.** 405.85B × 15.6T × 6 = 3.80 × 10²⁵, which matches the paper's 3.8 × 10²⁵. Day 69's rule of thumb holds at the largest scale anyone has published.
- **Tokens per parameter rose with every generation.** Llama 1 65B trained at about Chinchilla's 20 per parameter, and Llama 2 70B at 29. The Llama 3 8B was trained on about 1,900 tokens per parameter, roughly 93 times Chinchilla. That's the "over-training for inference" strategy: spend extra training compute once so that every query afterwards runs on a smaller model.
- **GQA saved both parameters and 8× in KV memory.** Llama 2 70B with 8 KV heads has 9.4B fewer parameters than with 64. More importantly, each 4,096-token sequence needs 1.25 GiB of cache instead of 10 GiB, which on Day 73's arithmetic means eight times as many concurrent users per GPU.
- **InstructGPT's rankings multiply the data.** One ranking of nine responses gives 36 comparisons. They're correlated, which is why the paper puts all of a prompt's comparisons in one batch element rather than shuffling them as independent examples.

### Step 3 — Week review: one model, end to end (5 min)

Pick SmolLM2-135M-Instruct (Day 71) and write one paragraph in your journal tracing it through the week:

- its architecture family and why (Day 72)
- its KV cache per token and its decode bottleneck (Day 73)
- the training stages its model card describes, compared with InstructGPT and Llama 3 (Day 74)
- one thing from today's papers that it inherited

## Reflect (20 min)

### Check your understanding

1. What was InstructGPT's most surprising result, and what does it imply about scale vs post-training?
2. Why did LLaMA train a 7B model on 1T tokens when Chinchilla would suggest far fewer?
3. Llama 2 trained two reward models. Why separate helpfulness and safety?
4. Give two reasons the Llama 3 authors gave for their design choices (architecture or post-training).
5. Our Llama 1 7B count is 6.74B. Which components make up most of it, and how much is embeddings?
6. Why is "aligned with human preferences" an overstatement of what InstructGPT achieved, by the authors' own account?

<details>
<summary>Answers</summary>

1. Labellers preferred the 1.3B InstructGPT to the 175B GPT-3. Post-training on modest amounts of human data can matter more to users than a 100× increase in parameters (though the larger InstructGPT was better still).
2. To optimise for inference, not training compute. A smaller model trained on more data reaches a given quality with a model that's cheaper to serve for every query afterwards. The paper notes the 7B was still improving after 1T tokens.
3. The objectives conflict: the most helpful response to a harmful request is the harmful answer. A single reward model has to trade them off implicitly. Two models let the authors make the trade-off explicit, for example by using the safety reward when a prompt is likely unsafe.
4. Any two: a dense transformer rather than MoE, for training stability; DPO rather than PPO, being simpler and more stable at scale (Day 74); their own scaling-law fits to choose the 405B's size; data quality via classifiers and annealing; GQA throughout, for inference efficiency.
5. Per layer: attention 4 × 4096² ≈ 67M and SwiGLU MLP 3 × 4096 × 11008 ≈ 135M, so about 202M × 32 layers ≈ 6.48B. Embeddings: 2 × 32,000 × 4,096 ≈ 0.26B (input and untied output). The MLPs are about two-thirds of the model.
6. The preferences are those of about 40 contractors, the researchers who wrote the guidelines, and the API customers whose prompts were used. Labellers agreed with each other only about 73% of the time. The authors say explicitly that this isn't alignment to human values in general.

</details>

### Week 15 self-assessment

Tick each item you can do *without notes*. Revisit the session in brackets for anything you can't. Week 16 builds on Days 71 and 73 especially.

**The Hugging Face ecosystem (Day 71)**

- [ ] Load a model and tokenizer with transformers 5 (`dtype=`, `device_map`), and generate from it three ways: by hand, with `generate`, and with `pipeline`. (Day 71)
- [ ] Apply a chat template and explain what it adds around your messages. (Day 71)
- [ ] Read a model card and licence and decide whether a model can be used for a given product. (Day 71)

**Architectures (Day 72)**

- [ ] Explain decoder-only, encoder-only and encoder-decoder models, and which tasks suit each. (Day 72)
- [ ] Explain MoE routing, total vs active parameters, and why load balancing is needed. (Day 72)
- [ ] Read a model's `config.json` and identify its family, attention variant and context length. (Day 72)

**Inference (Day 73)**

- [ ] Explain prefill and decode, and implement a KV cache. (Day 73)
- [ ] Compute KV-cache memory for a model, context length and batch size, with and without GQA. (Day 73)
- [ ] Explain with arithmetic intensity why decode is memory-bandwidth-bound and why batching helps. (Day 73)
- [ ] Define TTFT and TPOT and say what drives each. (Day 73)

**Training pipeline (Day 74)**

- [ ] Describe pretraining, SFT and preference tuning, and what each contributes. (Day 74)
- [ ] Build an SFT example with prompt masking. (Day 74)
- [ ] Write the reward-model and DPO losses and explain the KL penalty. (Day 74)
- [ ] Recognise reward hacking and the alignment tax in a training run. (Day 74)

**Papers (Day 75)**

- [ ] Summarise InstructGPT and the three Llama papers in a few sentences each. (Day 75)
- [ ] Compute a model's parameters and training FLOPs from its architecture table. (Day 75)

### Journal prompt

Write the five Cs for InstructGPT and for the Llama 3 paper. Then: the Llama 3 authors repeatedly chose the simpler option (dense over MoE, DPO over PPO) for stability. Describe a decision in your own infrastructure work where you chose a simpler, less "optimal" design for operability. Was it the right call?

### Study with NotebookLM

Use the **"Papers: transformers and LLMs"** notebook. Also add this week's five session files to your **Week 15** notebook.

- "Quiz me with 15 questions across Week 15: transformers 5 APIs, architecture families, KV-cache memory maths, the training pipeline and the four papers. Include at least four calculations. Wait for my answer each time."
- "Using the Llama 3 paper, explain why the authors didn't use a mixture of experts. Then use my Day 72 notes to argue the other side."
- "Make me a one-page timeline from GPT-3 to Llama 3 covering data size, context length, attention variant and post-training method, with citations."

## Stretch goals (optional)

1. **Llama 2 family.** Llama 2's 7B and 13B models use multi-head attention (no GQA), with the same dimensions as Llama 1. Compute their parameters and their KV-cache size at 4K context, and compare with the 70B.
2. **A newer config.** Download the `config.json` for a 2026 open model from Day 72's landscape table and compute its parameter count with `llama_params` (or extend it for MoE using `moe_param_counts` in `labs/week_15/llm.py`). Where does the formula need changing?
3. **The Llama 3 scaling-law figure.** Read Section 3.2.1 of the Llama 3 paper. Plot their compute-optimal token count against compute, and check where 3.8 × 10²⁵ falls.

## Further reading

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022).
- Touvron et al., [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) (2023).
- Touvron et al., [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) (2023).
- Llama Team, AI @ Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024).
- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020), GPT-3, for the baseline.
- Stiennon et al., [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325) (2020), the RLHF method InstructGPT built on.

## New terms

misalignment, PPO-ptx, inter-labeller agreement, over-training for inference, rejection sampling (best-of-n fine-tuning), Ghost Attention (GAtt), helpfulness and safety reward models, annealing, continued pretraining for long context, five Cs (from Day 65)
