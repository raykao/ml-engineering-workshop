# Day 78 — Prompting vs RAG vs fine-tuning vs pretraining: a decision framework

> **Month 4 · Week 16 · Session 78 of 120** · ~2 hours
> **Prerequisites:** Day 69 (scaling laws and C ≈ 6·N·D), Day 73 (prefill, decode and KV-cache memory), Day 74 (the pretraining → SFT → preference-tuning pipeline), Day 77 (RAG)
> **You will leave with:** a decision framework for choosing between prompting, RAG, fine-tuning and pretraining (or a combination), based on whether the gap is *knowledge* or *behaviour*; real numbers for one case, answering questions about this course with SmolLM2-360M (context size, prefill cost, training compute and update speed); and a small, arguable decision helper in code that you can extend.

## Learning objectives

- **Distinguish** a knowledge gap from a behaviour gap, and **map** each to the approaches that close it.
- **Quantify** what long-context prompting costs per query compared with RAG, using measured prefill times and KV-cache sizes.
- **Estimate** the compute for fine-tuning and pretraining with C ≈ 6·N·D, and **compare** it with available hardware.
- **Compare** how quickly each approach can absorb a changed document.
- **Apply** a decision flowchart to realistic scenarios, and **justify** where you'd disagree with it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on the training pipeline, compute and prefill |
| 0:10–0:50 | Learn | Four approaches; knowledge vs behaviour; the evidence on fine-tuning for facts; costs; the flowchart |
| 0:50–1:45 | Build | Measure the case: corpus size, prefill cost, training compute, freshness; run the decision helper; add your own scenario |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. From Day 74: what does supervised fine-tuning (SFT) change about a pretrained model, and what does it mostly *not* add?
2. From Day 69: approximately how many floating-point operations does it take to train a 360M-parameter model on 7.2 billion tokens?
3. From Day 73: why does the KV cache grow with prompt length, and what does that mean for serving many long prompts at once?
4. From Day 77: name one thing RAG gave you that a closed-book model couldn't, and one thing it didn't fix.

<details>
<summary>Answers</summary>

1. SFT teaches the model a *behaviour*: to follow instructions, use a chat format, answer in a style. Most of its knowledge comes from pretraining; SFT on a few thousand examples adds little reliable new factual knowledge (today's evidence section).
2. C ≈ 6 × 3.6 × 10⁸ × 7.2 × 10⁹ ≈ 1.6 × 10¹⁹ FLOPs. That's the Chinchilla-optimal budget (about 20 tokens per parameter) for SmolLM2-360M, and you'll see it again in Step 3.
3. Every layer stores a key and a value vector per token (per KV head), so memory is proportional to the number of tokens. Long prompts use more memory per request, which limits how many requests fit on one accelerator at once.
4. Gave: the course's own content and a pointer to the source passages (and, with the gate, refusals for out-of-scope questions). Didn't fix: the generator's mistakes, such as the wrong alias syntax for q08.

</details>

## Learn (40 min)

### 1. Four ways to adapt a model

When a base model doesn't do what you need, you have four broad options, in rising order of cost:

| Approach | What changes | Typical effort | Examples |
| --- | --- | --- | --- |
| **Prompting** | Only the input | Hours | Instructions, few-shot examples, output format, long-context prompting (paste the documents in) |
| **RAG** | The input, assembled per query from an index | Days to weeks | Day 77: retrieve course passages, then answer |
| **Fine-tuning** | Some or all weights, on your examples | Weeks | SFT, LoRA (low-rank adaptation, Days 83–84), preference tuning with DPO (direct preference optimisation, Day 74) |
| **Pretraining** | All weights, from scratch or by continuing on a large corpus | Months, large budgets | A model for a new language or modality; **continued pretraining** of an open model on domain text |

They combine. A support assistant often uses all three of the first options: a careful prompt, RAG for product knowledge, and a fine-tune so it reliably answers in the company's format. The question isn't "which one?" but "what's the cheapest set that closes the gap?"

### 2. Knowledge gaps and behaviour gaps

Ask first: *why* is the base model failing?

- A **knowledge gap**: the model doesn't know the facts. Your runbooks, last week's incidents, this course's notes, prices that change daily. The fix is to *give it the facts at query time*: in the prompt if they fit, by retrieval if they don't.
- A **behaviour gap**: the model knows enough, but doesn't act the way you need. Wrong format, wrong tone, poor at a narrow task (classifying your log categories), too verbose, too slow or expensive at your volume. The fix is to *show it what you want*: instructions and examples in the prompt first; fine-tuning once you have enough good examples.

The shorthand is **RAG for knowledge, fine-tuning for behaviour**. It's a simplification, but a reliable starting point.

### 3. Why not fine-tune the facts in?

It's tempting to fine-tune a model on your documents so it "knows" them. The evidence says that's a poor way to add knowledge:

- Ovadia et al. (2023) compared fine-tuning with RAG for injecting knowledge, on facts the model had seen and on facts it hadn't. RAG beat unsupervised fine-tuning consistently, and models struggled to learn new facts from fine-tuning unless each fact appeared in many paraphrased variations.
- Gekhman et al. (2024) found that models learn genuinely new facts during fine-tuning much more slowly than facts consistent with what they already know, and that as they do learn them, they hallucinate more on other questions.

There are also engineering reasons:

- **Updates.** When a document changes, RAG re-embeds a few chunks; a fine-tuned model must be retrained, re-evaluated and redeployed, and may still produce the old fact. Step 4 shows the gap.
- **Provenance.** RAG can cite sources. A fine-tuned model can't say where a fact came from.
- **Access control.** RAG can filter retrieved documents by the user's permissions. Facts in weights are available to every user.
- **Deletion.** Removing a document from an index is easy. Removing what a model learned from it isn't: "machine unlearning" is an open research problem, which matters for privacy requests.

Fine-tuning *does* help RAG systems in a different way: teaching a small generator to use retrieved passages, cite them and refuse when they're irrelevant is a behaviour. Day 77's 360M model failed at exactly that.

### 4. The costs, side by side

| | Prompting (long context) | RAG | Fine-tuning (LoRA) | Pretraining |
| --- | --- | --- | --- | --- |
| Up-front cost | Very low | Index build, retrieval evals | Dataset (≥ hundreds of good examples), training runs, evals | Corpus of billions to trillions of tokens; very large compute |
| Per-query cost | High if the context is long (prefill, KV memory) | A retrieval call plus a short prompt | Low: short prompts; can enable a smaller model | Like any model of its size |
| Freshness | Instant: edit the prompt | Minutes: re-index changed documents | Days: retrain and redeploy | Months |
| Provenance | Yes, if you ask for quotes | Yes: cited passages | No | No |
| Skills | Prompt and eval design | Search engineering | ML training and evaluation | A dedicated team |
| Main risk | Cost, latency, "lost in the middle" | Retrieval misses; prompt injection | Overfitting; forgetting general skills; stale facts | Cost; it may still lose to an open model |

Two engineering details change the prompting column:

- **Prompt caching.** If many requests share a long prefix (the same 50-page manual), servers can keep its KV cache and skip its prefill (Day 73's mechanism, reused across requests). vLLM's prefix caching and several hosted APIs do this. It makes long-context prompting much cheaper for a *fixed* document set.
- **Context windows of 128K tokens or more** are common in current open-weight and hosted models. Long context is a real alternative to RAG when the knowledge is a few hundred pages, fixed and shared. It isn't when the knowledge is millions of tokens, changes daily, or must be filtered per user.

And one detail changes the fine-tuning column: **distillation**. If a large model already does the task well with a long prompt, you can use it to generate training data and fine-tune a much smaller model to do the same task with a short prompt. That trades an up-front cost for a large per-query saving at high volume.

### 5. The flowchart

```mermaid
flowchart TD
    A[Start: write a strong prompt and an eval set] --> B{Does the prompt pass the evals?}
    B -- yes --> Z[Ship prompting; monitor]
    B -- no --> C{Is the gap knowledge or behaviour?}
    C -- knowledge --> D{Does it fit comfortably in context, rarely change, and need no per-user filtering or citations?}
    D -- yes --> E[Long-context prompting, with prompt caching]
    D -- no --> F[RAG]
    C -- behaviour --> G{Do few-shot examples in the prompt close it?}
    G -- yes --> Z
    G -- no --> H{Hundreds or more good examples, or a cost/latency target?}
    H -- yes --> I[Fine-tune: LoRA first]
    H -- no --> J[Collect examples; few-shot meanwhile]
    C -- no base model covers the language or domain --> K{Budget for a pretraining run?}
    K -- no --> L[Continued pretraining or fine-tune the closest open model]
    K -- yes --> M[Pretrain]
    E --> B
    F --> B
    I --> B
```

Three rules sit around the flowchart:

1. **Build the eval set first.** Every arrow back to "Does it pass the evals?" assumes you can measure. Without a golden set (Day 79) you can't tell whether RAG or a fine-tune helped. This is the step teams skip most often.
2. **Climb one rung at a time.** Each step up costs more and is harder to change. Move up only for a measured reason.
3. **Combine for different gaps.** Knowledge *and* behaviour gaps mean RAG *and* fine-tuning; that's common, not a failure.

Pretraining from scratch is rarely right outside model-building organisations: Day 69's numbers showed why, and Step 3 shows them for SmolLM2.

## Build (55 min)

The script is [`labs/week_16/day_078_decision.py`](../../../labs/week_16/day_078_decision.py), and the decision helper is [`labs/week_16/decision.py`](../../../labs/week_16/decision.py):

```bash
uv run python labs/week_16/day_078_decision.py
```

It takes about 1–3 minutes on CPU, most of it the 8,000-token prefill. The case throughout: *answer questions about this course's notes with SmolLM2-360M-Instruct.*

### Step 1 — How big is the knowledge? (5 min)

Count the corpus in the *generator's* tokens, and compare it with the context window from the model's config:

```python
m1_tokens = sum(len(tok(t, verbose=False)["input_ids"]) for t in month1.values())
ctx = cfg.max_position_embeddings
```

```text
context window of SmolLM2-360M-Instruct: 8,192 tokens
Month 1 notes: 21 files, 182,497 tokens = 22.3 context windows
whole course so far: 36 files, 300,776 tokens = 36.7 windows
```

**What just happened?**

- **Month 1 alone is 22 context windows.** Long-context prompting is out for this model: the knowledge doesn't fit. (The "whole course" count is whatever Markdown was in the repository during the reference run, here Month 1 and most of Month 4. It only grows.)
- **A 128K-token model would fit Month 1**, but not the full 120-day course, and every question would pay to prefill 182,000 tokens. Step 2 puts a price on that.
- **Count in the right tokenizer.** Words, MiniLM word pieces and SmolLM2 tokens all differ. Budgets are always in the generator's tokens.

### Step 2 — Per-query cost: a RAG prompt vs a full context window (15 min)

The script runs one forward pass (prefill) over the first n tokens of Month 1 for several n, and computes the KV-cache size from the config (Day 73's formula, with SmolLM2-360M's 32 layers, 5 KV heads and head dimension 64, in fp32):

```python
kv_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 4   # fp32 bytes
...
model(ids[:, :n], use_cache=True)
```

```text
KV cache per token: 2 x 32 layers x 5 KV heads x 64 x 4 bytes = 80 KiB (fp32)
 prompt tokens  prefill s  tokens/s  KV cache MiB
           256       1.34       191            20
         1,024       5.53       185            80
         4,096      34.42       119           320
         8,000      83.00        96           625

per query, a ~800-token RAG prompt vs an 8,000-token stuffed prompt: 10x the tokens, ~15x the prefill time of 1,024 tokens -- and 8,000 tokens still hold only 4% of Month 1
```

**What just happened?**

- **Prefill slows down per token as prompts grow.** Throughput falls from about 190 tokens/s at 256–1,024 tokens to 96 tokens/s at 8,000. The MLP and projection work is linear in length, but attention is quadratic: every token attends to every earlier one. So 10 times the tokens costs about 15 times the time here.
- **Time to first token (TTFT) follows.** A user waits for prefill before seeing anything. Day 77's RAG prompts (about 800 tokens) prefilled in a few seconds on this CPU; a full window takes well over a minute. A GPU is orders of magnitude faster, but the *ratio* is the point.
- **KV memory is linear.** 625 MiB for one 8,000-token request in fp32 (half that in bf16). On a server, that memory is what limits how many requests run concurrently (Day 73), so long prompts cut throughput as well as latency.
- **And it still doesn't fit.** A full window holds 4% of Month 1. Even if you paid the cost, you'd still need to choose *which* 4%: retrieval again.
- Timings on this shared machine are noisy (an earlier run measured 1.81 s and 109 s for the shortest and longest prompts); the pattern is stable.

### Step 3 — What would fine-tuning or pretraining cost? (10 min)

Apply C ≈ 6·N·D (Day 69) with N = 362M parameters, and compare with what this CPU can do (a measured matmul rate, which is an *upper bound* for training throughput) and with a data-centre GPU:

```python
c = 6 * n_params * d
cpu_s = c / flops_per_s
h100_days = c / (400e12 * 86400)
```

```text
this CPU (4 threads), fp32 2048x2048 matmul: 157 GFLOP/s (an upper bound for training throughput)
                                                 tokens D  FLOPs 6ND     CPU time  H100 days*
fine-tune on Month 1, 3 epochs                   5.47e+05   1.19e+15        2.1 h    3.44e-05
pretrain, Chinchilla-optimal (20 tok/param)      7.24e+09   1.57e+19      3 years       0.455
pretrain like SmolLM2-360M (4T tokens)           4.00e+12   8.68e+21  1,755 years         251
* assuming ~400 TFLOP/s sustained per H100 in BF16; real utilisation varies widely
```

**What just happened?**

- **Fine-tuning on the course is cheap in compute.** Three passes over Month 1 is about 1.2 × 10¹⁵ FLOPs: about 2 hours on this CPU at the ideal rate (several times that in practice), or about 3 seconds on an H100. Compute isn't what makes fine-tuning expensive. The dataset, the evaluation and the operations are.
- **But a full fine-tune of the facts wouldn't work well**, as Learn §3 explained. You'd need question–answer pairs and paraphrases for every fact, and you'd repeat it on every change.
- **Pretraining is in another league.** A Chinchilla-optimal 362M model needs about 1.6 × 10¹⁹ FLOPs: about 11 H100-hours, but 3 years on this CPU. SmolLM2-360M was actually trained on 4 trillion tokens, about 550 times its Chinchilla budget, because over-training a small model makes it cheaper to *run* (Day 69). That's 251 H100-days, before any failed runs, ablations or data processing.
- **LoRA reduces memory, not the 6·N·D forward and backward passes.** It trains far fewer parameters, so optimiser state shrinks, but every token still flows through the whole network. Month 5 covers the details.

### Step 4 — Freshness: a document changes (5 min)

The script re-chunks and re-embeds one Month 1 file, as RAG would after an edit:

```text
RAG: re-chunk and re-embed README.md (6 chunks): 0.2 s, then swap the index
fine-tuning: rebuild the training set, retrain, re-evaluate and redeploy the model -- and still no guarantee the model recalls the new fact rather than the old one
```

**What just happened?**

- **RAG updates in under a second** for a small file; a whole corpus is minutes (Day 76: about 44 s for Month 1 on this CPU). Updating a document, and deleting one, is an indexing operation.
- **A fine-tuned model updates in a release cycle.** Even then, the old fact is still in the weights, and the model may produce either.
- **This is often the deciding factor** for internal knowledge that changes weekly. It's also why "the model must forget this document on request" points firmly at RAG.

### Step 5 — Run the decision helper (10 min)

`decide()` in `decision.py` encodes the flowchart as a few rules over a `Scenario` dataclass: knowledge needed, how often it changes, corpus size against the context window, citations, behaviour gap, number of labelled examples, a cost or latency target, and whether any base model covers the domain:

```python
if s.knowledge_needed:
    fits = s.corpus_tokens <= s.context_tokens // 2
    if fits and not s.knowledge_changes_often and not s.needs_citations:
        ...  # long-context prompting
    else:
        approaches.append("RAG")
if s.behaviour_gap or s.latency_or_cost_critical:
    if s.labelled_examples >= 100:
        approaches.append("fine-tuning")
```

```text
summarise incident tickets in a fixed format
  -> prompting
     because fine-tuning would help but needs ~100s of good examples first: collect them (few-shot prompting meanwhile)

internal runbook Q&A, docs change weekly
  -> prompting + RAG
     because knowledge doesn't fit in the context window, changes often (re-index, don't retrain), needs citations

answer questions about one 3-page policy
  -> prompting
     because the knowledge fits comfortably in the context window: put it in the prompt (long-context prompting)

classify 50M log lines a day into 12 categories
  -> prompting + fine-tuning
     because a behaviour/format gap or a cost target, with enough examples to fine-tune (e.g. LoRA, Month 5)

support bot over product docs that must answer in the brand's JSON schema
  -> prompting + RAG + fine-tuning
     because knowledge doesn't fit in the context window, needs citations
     because a behaviour/format gap or a cost target, with enough examples to fine-tune (e.g. LoRA, Month 5)

LLM for a low-resource language no open model covers
  -> prompting + fine-tuning
     because no suitable base model, but the budget is far too small to pretrain: continue pretraining or fine-tune the closest open model instead
```

**What just happened?**

- **Prompting is always in the answer.** Every adapted system still needs a good prompt and an eval set.
- **Incident summaries: not yet.** A format gap with only 20 examples; few-shot prompting with those examples is the right start, while you collect more.
- **Runbooks: RAG**, for three independent reasons: size, change rate and citations.
- **The 3-page policy: just paste it in.** 2,000 tokens in a 128K-token window, fixed, no citations needed. RAG would add moving parts for no gain.
- **50 million log lines a day: fine-tune.** Here the driver is *cost*: a large model with a long few-shot prompt is expensive at that volume, and 20,000 labelled examples are enough to fine-tune a small model (or even a classical classifier, Month 1 style; the helper doesn't consider that, and you should).
- **The support bot needs both**: RAG for product knowledge, fine-tuning for the strict JSON schema. (Constrained decoding, which forces output to match a JSON schema, might close the format gap without fine-tuning; Day 88 weighs the two. Another place to argue with the helper.)
- **The low-resource language** doesn't justify pretraining on 500 GPU-hours. Continued pretraining of the closest open multilingual model, then fine-tuning, is the realistic route.

### Step 6 — Argue with the helper (10 min)

The rules are deliberately simple. Add two scenarios from your own work to `SCENARIOS` in `decision.py` and re-run Step 5 (or call `decide()` in a Python shell). For each, write down whether you agree, and if not, which input is missing from `Scenario`. Candidates the helper ignores: data privacy or residency (can documents leave your network?), the team's skills, a non-LLM baseline, regulatory explainability, and the cost of being wrong.

> **Not executed in the reference run:** your own scenarios. The six above are the reference output.

## Reflect (15 min)

### Check your understanding

1. Classify each gap as knowledge or behaviour: (a) the model doesn't know your internal service names; (b) it answers in paragraphs but you need a YAML block; (c) it doesn't know about a CVE published yesterday; (d) it's accurate but too slow and expensive for 10 million requests a day.
2. Give three reasons, other than accuracy, to prefer RAG over fine-tuning for a frequently changing internal wiki.
3. Using Step 2, why is "just use a model with a huge context window" not free, even when the documents fit?
4. What is prompt caching, and when does it make long-context prompting competitive with RAG?
5. Fine-tuning SmolLM2-360M on Month 1 needs only about 10¹⁵ FLOPs. Why is fine-tuning still usually the most expensive *option to run* of the three non-pretraining approaches?
6. A team wants to fine-tune a model on their 2,000 support tickets "so it knows our product". What would you suggest instead, and what might fine-tuning on those tickets legitimately be good for?
7. When might pretraining (or continued pretraining) be the right choice?
8. Why does the flowchart start with an eval set rather than with a model?

<details>
<summary>Answers</summary>

1. (a) Knowledge. (b) Behaviour: try instructions and few-shot examples, or structured output, before fine-tuning. (c) Knowledge, and fresh: retrieval. (d) Behaviour or cost: fine-tune or distil a smaller model, once there are enough examples.
2. Updates are an indexing operation, not a retrain; answers can cite sources; retrieval can be filtered by user permissions; documents can be deleted on request. Also easier debugging: you can see what was retrieved.
3. Prefill cost grows faster than linearly with prompt length (here 15 times the time for 10 times the tokens, because attention is quadratic), every request pays it again, and the KV cache grows linearly, reducing how many requests a server can run at once. Models also use information in very long contexts unevenly.
4. Keeping the KV cache for a shared prompt prefix (for example the same manual) so later requests skip its prefill. It makes long-context prompting competitive when many requests share the same fixed document set; it doesn't help when each request needs different documents or the documents change often.
5. Because compute isn't the main cost. You need hundreds to thousands of high-quality examples, an evaluation set, training infrastructure, and a release process for every update, and you own a model you must re-tune when the base model changes.
6. Put the product knowledge in a RAG index (docs, and perhaps resolved tickets as retrievable examples). Fine-tuning on tickets is legitimately good for *behaviour*: the support team's tone, the reply structure, when to escalate, or classifying ticket categories.
7. When no available base model covers your language, modality or domain well enough (genomics, a low-resource language, a new modality), and you have the data and budget. Continued pretraining of an open model on a large domain corpus is the much cheaper common case.
8. Because every decision afterwards is "did this help?", which needs a measurement. Without a golden set you can't compare prompt changes, retrievers or a fine-tune, and teams end up choosing by anecdote.

</details>

### Journal prompt

Pick one LLM use case your team has discussed. Walk it through the flowchart and write down: the gap (knowledge, behaviour or both), the approach you'd start with, the eval set you'd build first (what 30 questions would it contain?), and the measurement that would make you move one rung up.

### Study with NotebookLM

Add this session file, [`labs/week_16/decision.py`](../../../labs/week_16/decision.py) and the Ovadia et al. paper (Further reading) to your **Week 16** notebook.

Prompts:

- "Using my notes, give me five realistic enterprise LLM use cases and ask me to pick an approach for each. Then critique my reasoning."
- "Explain why fine-tuning is a poor way to add new facts to a model, citing the evidence in my sources."
- "What inputs would a better version of the decide() function need? Argue for the three most important."

## Stretch goals (optional)

1. **Extend `Scenario`.** Add `data_must_stay_on_prem`, `per_user_permissions` and `non_llm_baseline_ok` fields and rules for them in `decide()`, with tests in `test_week16.py`.
2. **Prompt caching by hand.** Using Day 73's KV-cache code (or transformers' `past_key_values`), prefill a 2,000-token Month 1 prefix once and reuse its cache for three different questions. Measure TTFT with and without reuse.
3. **The bf16 KV cache.** Re-run Step 2's arithmetic for SmolLM2-360M in bf16 and for a real 8B model with grouped-query attention (look up its config), at 32K tokens and a batch of 16.
4. **Cost model.** Using a hosted API price list, compare the monthly cost of long-context prompting (with and without prompt caching) and RAG for 100,000 questions over a 300,000-token manual.

## Further reading

- Ovadia et al., [Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs](https://arxiv.org/abs/2312.05934) (2023).
- Gekhman et al., [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904) (2024).
- Chu et al., [SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training](https://arxiv.org/abs/2501.17161) (2025): what different post-training methods teach.
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020).
- The vLLM documentation on [automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html).
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022), for Step 3's 20 tokens per parameter.

## New terms

knowledge gap, behaviour gap, long-context prompting, few-shot prompting, continued pretraining, knowledge injection, machine unlearning, prompt caching (prefix caching), time to first token (TTFT), distillation, decision framework
