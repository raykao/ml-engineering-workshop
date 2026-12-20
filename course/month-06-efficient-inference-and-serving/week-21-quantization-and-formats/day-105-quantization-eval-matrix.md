# Day 105 — Week project: quantization eval matrix for your fine-tuned model

> **Month 6 · Week 21 · Session 105 of 120** · ~2 hours · **Friday: week project**
> **Prerequisites:** Days 101–104 (number formats and affine quantization, post-training quantization (PTQ), GGUF internals, llama.cpp conversion, quantization, importance matrices and `llama-bench`)
> **You will leave with:** a nine-row evaluation matrix (size × perplexity × task accuracy × speed) for your model's GGUF variants, a pre-registered decision rule that picks the file you'd ship, a one-page quantization report, and a Week 21 self-assessment

## Learning objectives

- **Build** a quantization evaluation matrix that measures every variant on size, perplexity, two task evals and speed, all under identical settings.
- **Write** a decision rule *before* looking at the results, and apply it mechanically.
- **Quantify** how much of each difference is signal: confidence intervals for 40-item evals, prediction flips against the F16 baseline, and run-to-run speed noise.
- **Explain** why the bits-per-weight of a small model's "4-bit" file can be over 6, and why perplexity and task accuracy can disagree.
- **Write** a one-page quantization report that a reviewer could use to approve (or reject) a release.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 101–104 |
| 0:10–0:35 | Learn | Short consolidation: what the matrix measures and how to read it |
| 0:35–1:45 | Build | Week project: run the matrix, apply the rule, write the report |
| 1:45–2:00 | Reflect | Check your understanding, Week 21 self-assessment, journal, NotebookLM |

## Warm-up (10 min)

Answer from memory, then check.

1. In affine quantization, what are the scale and zero-point, and when can you drop the zero-point?
2. Why does group-wise quantization (one scale per 32 or 128 weights) beat per-tensor quantization on Large Language Model (LLM) weights?
3. In Day 102's experiment, GPTQ barely helped at 4 bits but nearly halved perplexity at 3 bits. Why does error compensation matter more as bits fall?
4. What's in a GGUF file besides tensors?
5. Why is batch-size-1 decode speed roughly proportional to 1 / (bytes of weights)?

<details>
<summary>Answers</summary>

1. The scale $s$ maps the integer grid to real values, and the zero-point $z$ is the integer that represents real 0: $x \approx s\,(q - z)$. Symmetric quantization fixes $z = 0$. That's fine when values are roughly centred on zero, as most weight distributions are, and it makes the integer matmul cheaper.
2. LLM weights have outlier rows, columns and channels. One scale per tensor must stretch to cover the largest outlier, so almost every other weight lands on just a few levels. Small groups give each 32 or 128 weights their own range.
3. At 4 bits, round-to-nearest (RTN) error per weight is already small, so there's little left to compensate. At 3 bits the error is roughly twice as large and accumulates through the layers. GPTQ's second-order updates push each weight's rounding error onto the not-yet-quantized weights, which keeps the layer *output* close to the original.
4. A header (magic, version, counts), a metadata key–value store (architecture, hyperparameters, tokenizer vocabulary and merges, chat template, quantization file type), a tensor-info table (name, shape, type, offset), and alignment padding.
5. Each generated token must read every weight once from memory, and at batch size 1 the arithmetic per byte is tiny. The processor waits on memory bandwidth, so time per token ≈ model bytes ÷ bandwidth.

</details>

## Learn (25 min)

This week you learned *how* to make a model smaller. Today's question is the one a release reviewer asks: **which file do we ship, and what's the evidence?** The answer is an **evaluation matrix**: one row per variant, one column per property you care about in production, measured the same way for every row.

### 1. The columns, and what each one is for

| Column | Measures | Why it's there | Blind spot |
| --- | --- | --- | --- |
| MiB on disk | File size | Download time, image or volume size, and roughly the memory needed for weights | Ignores KV cache and runtime overhead |
| Bits per weight (bpw) | File bits ÷ parameters | Compares variants independently of model size | Includes metadata and tokenizer; here also includes "fallback" tensors |
| Perplexity (PPL) | General language-modelling quality on WikiText-2 | Sensitive, cheap, and catches broken files | Measures *general* text, not your task |
| Multiple-choice (MC) accuracy | Factual recall by log-likelihood ranking | A second, task-shaped signal | 40 items; one question is 2.5 points |
| Triage accuracy | **Your** task: one-token label prediction through the OpenAI-compatible API | The metric your users feel | 40 items; small model, small eval |
| Flips vs F16 | Number of triage predictions that changed from F16's | Behavioural drift, even when accuracy is unchanged | Doesn't say which way |
| pp / tg tokens/s | `llama-bench` prompt processing and text generation speed | Cost and latency | Noisy on shared machines; CPU numbers don't predict GPU numbers |

Two ideas from earlier in the course do the heavy lifting here.

**Evals-first (Day 56 and Month 5).** You fix the eval sets and the scoring *before* producing the candidates, and every candidate goes through the same harness. The harness is the contract; the model is the thing under test.

**Pre-registration (Days 51 and 97).** You write the decision rule down before you see the numbers. Otherwise, with nine variants and five metrics, you can always find a story that justifies the file you already liked. The rule for this lab is:

> Ship the **smallest** variant whose perplexity is within **5%** of F16, and whose MC and triage accuracy are each no more than **one item (2.5 points)** below F16.

It's a deliberately simple rule. Production rules usually add a latency or cost constraint, and a minimum on the task metric that comes from the product requirement rather than from F16.

### 2. How much of each difference is real?

Small evals make small differences meaningless. The 95% Wilson confidence interval for 18 correct out of 40 (accuracy 0.450) is **0.31 to 0.60**. Any two variants in today's matrix whose triage accuracy differs by one or two items are statistically indistinguishable.

Two techniques get more out of a small eval:

- **Paired comparisons.** Every variant answers the *same* 40 questions, so compare item by item, not just the totals. The **flips** column counts items where a variant's prediction differs from F16's. A variant with the same accuracy as F16 but 6 flips has changed behaviour: it gained some items and lost others. A variant with 0 flips is behaviourally identical on this eval. (For a significance test on paired binary outcomes, use McNemar's test on the discordant pairs.)
- **Continuous metrics.** Perplexity and Kullback–Leibler (KL) divergence average over thousands of tokens, so they're far more sensitive than 40 yes/no answers. That's why the decision rule uses perplexity as the main quality gate, and task accuracy as a guard against task-specific damage.

A related trap: perplexity's own "±" in `llama-perplexity`'s output is the uncertainty of the *absolute* value over the text sample. Two quantizations of the same model are scored on the same tokens, so their *difference* is much more precise than the overlapping error bars suggest. That's the same paired-comparison logic again.

### 3. Speed numbers lie unless you work to stop them

Decode on a CPU is memory-bandwidth-bound (Day 104). If you share the machine with other processes, the bandwidth available to your benchmark varies minute by minute. You'll see the effect in the reference run: two files that are **byte-for-byte the same size and the same format** differ by almost 30% in measured `tg` speed.

Treat speed numbers with care:

- Benchmark on the **target hardware**. CPU numbers tell you nothing reliable about a GPU, and a laptop tells you little about a server.
- Use more repetitions (`-r`), and interleave variants rather than running each one to completion.
- Pin threads and keep the machine quiet. On a server, also control CPU frequency scaling.
- Measure what users feel. `llama-bench` measures the engine alone. Week 22 measures time to first token (TTFT) and time per output token (TPOT) through a server under concurrency, which is a different and more relevant number.

In today's matrix, speed is reported but **not** in the decision rule. Quality and size are stable across machines; speed must be re-measured where you deploy.

### 4. Why a "4-bit" file is 6.27 bits per weight here

SmolLM2-135M has a hidden size of 576. k-quants pack weights in super-blocks of 256 along each row (Day 103), and 576 isn't a multiple of 256. In Day 104's log, `llama-quantize` reported 180 of 272 tensors falling back to a non-k-quant type. On top of that, the 49,152 × 576 token-embedding matrix (also the output head, because embeddings are tied) is 21% of all parameters and is kept at higher precision.

You can see the result with Day 103's `gguf` reader. Counting parameters by tensor type in the Q4_K_M file:

| type | share of parameters | what it is |
| --- | ---: | --- |
| Q5_0 | 58% | fallback for tensors whose rows are 576 long |
| Q8_0 | 22% | the tied token embedding and output head (21%), plus a few small tensors |
| Q4_K | 10.5% | tensors that *could* use the intended type |
| Q6_K | 9% | tensors the `_M` mix deliberately keeps at higher precision |

Only about a tenth of the "4-bit" file is actually 4-bit. In the Q2_K+imat file the fallback is Q4_0 (59%), which is why it's barely smaller.

For a 7B or 8B model, the hidden size is a multiple of 256 and the embedding is a few per cent of parameters. The `llama-quantize` README lists Q4_K_M at 4.89 bpw and Q2_K at 3.16 bpw for Llama 3.1 8B. **Don't extrapolate small-model compression ratios to big models**, and don't extrapolate big-model quality results to small ones either: small models have less redundancy and tend to suffer more from aggressive quantization.

### 5. From matrix to gate

In Week 24 the same idea becomes a CI gate. The release pipeline builds each candidate GGUF, runs the eval harness, writes the matrix as a build artifact, and fails the job if the chosen variant breaks the rule. The rule lives in version control, next to the eval data, and changing it is a reviewed pull request. If that sounds like policy-as-code for models, that's exactly what it is.

## Build (70 min) — Week project: the quantization eval matrix

The reference solution is [`labs/week_21/day_105_quant_eval_matrix.py`](../../../labs/week_21/day_105_quant_eval_matrix.py). It uses the helpers in [`labs/week_21/llamacpp.py`](../../../labs/week_21/llamacpp.py) and the eval code in [`labs/week_21/llm_evals.py`](../../../labs/week_21/llm_evals.py), both covered by tests. It needs the F16 GGUF and the importance matrix from Day 104, so run Day 104 first.

```bash
uv run python labs/week_21/day_105_quant_eval_matrix.py
# faster smoke test: 4 variants, 4 perplexity chunks
QUICK=1 uv run python labs/week_21/day_105_quant_eval_matrix.py
# your Month 5 model (run Day 104 with the same MODEL_DIR first):
MODEL_DIR=~/ml-lab/models/triage-merged GGUF_NAME=triage-merged \
  uv run python labs/week_21/day_105_quant_eval_matrix.py
```

The full run took about 5 minutes on the reference machine (a shared 16-core x86 laptop, 4 threads). **Your numbers will differ**, especially for speed. The quality columns should match closely on any x86 CPU running the same llama.cpp build.

If you use your Month 5 fine-tune, its triage accuracy should be far higher than the base model's 0.450 below. Check that its label set matches `LABELS` in `llm_evals.py` (`bug`, `feature`, `question`, `docs`) and that each label is a single token in its tokenizer; `label_token_ids` raises an error if not.

### Step 1 — Build the variants (5 min)

The script asks `llama-quantize` for nine variants of the F16 file: Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M and Q2_K, three of them with the Day 104 importance matrix. The `lc.quantize` helper skips files that already exist, so re-runs are cheap.

```python
VARIANTS = [
    ("F16", None, False),
    ("Q8_0", "Q8_0", False),
    ("Q6_K", "Q6_K", False),
    ("Q5_K_M", "Q5_K_M", False),
    ("Q4_K_M", "Q4_K_M", False),
    ("Q4_K_M+imat", "Q4_K_M", True),
    ("Q3_K_M", "Q3_K_M", False),
    ("Q3_K_M+imat", "Q3_K_M", True),
    ("Q2_K+imat", "Q2_K", True),
]
```

Before you go on, predict: which variant will the rule choose? Write it in your journal. (Q2_K is only offered with an importance matrix because without one it's usually unusable.)

### Step 2 — Evaluate every variant the same way (5–10 min of runtime; read the code meanwhile)

For each file, the loop runs four measurements with identical settings:

```python
ppl, ppl_err = lc.perplexity(path, wiki, ctx=512, chunks=chunks, threads=THREADS)
mc = lc.mc_accuracy(path, mc_file, n_tasks=len(mc_rows), threads=THREADS)
with lc.llama_server(path, ctx=2048, parallel=1, threads=THREADS) as base:
    preds = triage_predict_http(base, triage_rows, label_ids)
speed = lc.bench(path, n_prompt=128, n_gen=64, threads=THREADS, reps=3)
```

- **Perplexity**: `llama-perplexity` on WikiText-2's test split, 512-token windows, 8 chunks (4,096 tokens, of which the second half of each window is scored).
- **MC accuracy**: the 40 questions in `labs/week_21/data/tiny_knowledge_mc.jsonl`, converted to llama.cpp's HellaSwag file format and scored with `llama-perplexity --hellaswag`. The model never generates; it ranks four continuations by log-likelihood.
- **Triage accuracy**: the 40 issues in `labs/week_21/data/issue_triage_eval.jsonl` (10 per label), sent to `llama-server`'s `/v1/chat/completions` endpoint with `max_tokens: 1`, `temperature: 0` and a `logit_bias` of +100 on the four label tokens. Adding the same constant to four logits preserves their order and lifts them above every other token, so the one greedy token is the argmax over the four labels. This is the same decision rule as Day 102's in-process `triage_predict`, now through the serving API you'll deploy.
- **Speed**: `llama-bench -p 128 -n 64 -r 3`.

Why go through a server for triage? Because that's how the model will be called in production. If the chat template in the GGUF metadata were wrong, a direct-tokenizer eval would still pass and the served model would fail. Test the artifact the way it will be used.

> **Why not a grammar?** You might expect `--grammar 'root ::= "bug" | "feature" | ...'` to do the same thing. It doesn't: greedy decoding under a grammar picks the most likely *first token* allowed by the grammar, which could be the prefix `"f"` of `"feature"`, and then follows that path. The logit-bias trick compares complete labels, because each label is a single token. The docstring of `triage_predict_http` explains this.

### Step 3 — Read the matrix (15 min)

The reference run printed:

| variant | MiB | bpw | PPL | dPPL | MC acc | triage acc | flips vs F16 | pp t/s | tg t/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F16 | 258.3 | 16.11 | 19.68 ± 1.29 | +0.0% | 0.825 | 0.450 | 0 | 289.2 | 76.9 |
| Q8_0 | 138.1 | 8.61 | 19.78 ± 1.30 | +0.5% | 0.825 | 0.450 | 0 | 508.1 | 115.9 |
| Q6_K | 132.0 | 8.23 | 19.81 ± 1.31 | +0.7% | 0.850 | 0.425 | 1 | 455.0 | 110.4 |
| Q5_K_M | 106.9 | 6.67 | 20.50 ± 1.37 | +4.2% | 0.850 | 0.450 | 3 | 219.7 | 85.6 |
| Q4_K_M | 100.6 | 6.27 | 20.68 ± 1.34 | +5.1% | 0.850 | 0.475 | 4 | 246.8 | 95.8 |
| Q4_K_M+imat | 100.6 | 6.27 | 20.33 ± 1.32 | +3.3% | 0.825 | 0.400 | 5 | 357.9 | 123.9 |
| Q3_K_M | 89.2 | 5.56 | 22.78 ± 1.53 | +15.8% | 0.850 | 0.300 | 7 | 528.4 | 140.0 |
| Q3_K_M+imat | 89.2 | 5.56 | 21.40 ± 1.41 | +8.7% | 0.800 | 0.400 | 4 | 414.3 | 126.8 |
| Q2_K+imat | 84.1 | 5.25 | 23.71 ± 1.54 | +20.5% | 0.825 | 0.400 | 4 | 447.9 | 116.0 |

```text
ship: Q5_K_M (106.9 MiB, PPL 20.5, MC 0.850, triage 0.450)
```

Walk through it column by column.

**Perplexity is the cleanest signal.** It rises monotonically as bits fall within each family, and the importance matrix helps every time: Q4_K_M goes from +5.1% to +3.3%, and Q3_K_M from +15.8% to +8.7%. The imatrix matters more at lower bits, exactly like GPTQ's error compensation on Day 102. Q8_0 and Q6_K are within 1% of F16.

(The F16 perplexity here is 19.68, but Day 104 reported 23.28 for the same file. Day 104 scored 16 chunks and today scores 8; the first 8 chunks of WikiText-2 happen to be easier for this model. Perplexity is only comparable under identical settings, which is the whole point of the matrix.)

**MC accuracy says nothing here.** Every variant scores 32–34 out of 40. The 40 questions are easy facts ("The capital of France is …") that this model either knows or doesn't, and quantization noise doesn't move the margin enough to flip the ranking. A flat column is still a useful result: it tells you this eval isn't sensitive enough to separate these variants, and a production eval would need harder items.

**Triage accuracy is noisy, and flips reveal what accuracy hides.** Q4_K_M scores *higher* than F16 (0.475 vs 0.450) while changing 4 of F16's 40 predictions. Quantization didn't make the model better at triage; it moved some predictions around, and one more happened to land on the correct label. Q3_K_M without an imatrix lost 6 items (0.300) and flipped 7: that's damage. The base SmolLM2-135M-Instruct is only slightly better than chance (0.25) on this task anyway; your fine-tuned model should give you a much clearer signal.

**Speed is mostly noise on this machine.** Q4_K_M and Q4_K_M+imat are identical in size and format, yet measured 95.8 and 123.9 tokens/s. F16 measured 76.9 tokens/s here and 50.5 on Day 104. The general trend (smaller files decode faster; F16 is slowest) is real, but the reference machine was shared with other heavy jobs, so no single number in the last two columns should be trusted to better than about ±30%. That's why speed isn't in the rule.

**Bits per weight.** Q4_K_M is 6.27 bpw and Q2_K is 5.25: barely different, because most of the file is fallback tensors and the embedding (Learn, section 4). On Llama 3.1 8B, the same two types are 4.89 and 3.16 bpw.

### Step 4 — Apply the rule, then argue with it (10 min)

The rule chose **Q5_K_M**: the smallest file with perplexity within 5% (+4.2%) and neither accuracy more than one item below F16.

Trace why each smaller variant failed:

| variant | PPL ≤ +5%? | MC ≥ 0.800? | triage ≥ 0.425? | verdict |
| --- | --- | --- | --- | --- |
| Q4_K_M | **no** (+5.1%) | yes | yes | rejected by 0.1 points of perplexity |
| Q4_K_M+imat | yes (+3.3%) | yes | **no** (0.400) | rejected by one triage item |
| Q3_K_M | no | yes | no | rejected |
| Q3_K_M+imat | no | yes | no | rejected |
| Q2_K+imat | no | yes | no | rejected |

Now argue with it. Q4_K_M+imat has *better* perplexity than Q5_K_M and is 6 MiB smaller. It was rejected because it got 16 triage items right, one short of the 17 the rule requires, a difference far inside the confidence interval. Q4_K_M was rejected by 0.1 percentage points of perplexity.

Both are threshold effects, and they're the price of a mechanical rule. The alternative, deciding case by case after seeing the numbers, is worse: it's how teams talk themselves into shipping regressions. The right responses are:

1. **Ship what the rule says** (Q5_K_M). It's 41% of the F16 size.
2. **Improve the eval**, not the rule. More triage items would show whether Q4_K_M+imat's loss is real. A 400-item eval has a 95% interval of about ±5 points instead of ±15.
3. **Change the rule in a reviewed commit** if you decide it's wrong, and re-apply it to *all* variants. Don't special-case one.

At 135M parameters, the size difference between Q5_K_M and Q4_K_M is 6 MiB and irrelevant. At 8B parameters it's about 0.75 GiB per replica (5.33 vs 4.58 GiB), which matters for cold starts and GPU memory (Week 23). The habit you're building is what matters.

### Step 5 — Re-run with your model (optional, 15 min)

If you have your merged Month 5 model, run Day 104 and Day 105 against it:

```bash
MODEL_DIR=~/ml-lab/models/triage-merged uv run python labs/week_21/day_104_llama_cpp.py
MODEL_DIR=~/ml-lab/models/triage-merged GGUF_NAME=triage-merged \
  uv run python labs/week_21/day_105_quant_eval_matrix.py
```

For the importance matrix, a fine-tuned model is best calibrated on text that looks like its traffic: issue titles and bodies wrapped in the chat template, not WikiText. Day 104's stretch goal shows how to swap the calibration file. Do the imatrix variants improve triage accuracy more than perplexity?

### Step 6 — Run the tests (2 min)

```bash
uv run pytest -q labs/week_21
```

The tests cover the pieces the matrix depends on: the log parsers for `llama-quantize`, `llama-perplexity` and `llama-bench`; the HellaSwag file writer; the tokenizer-independent evaluation code; and the GGUF readers from Day 103.

### Step 7 — Write the quantization report (remaining time)

Save this in `ml-lab/reports/week-21-quantization.md`. Keep it to one page. It's the document a reviewer reads before approving the release.

```markdown
# Quantization report — <model name>, <date>

## 1. Decision
Ship <variant> (<MiB> MiB, <bpw> bpw). Rule: <paste the pre-registered rule>.

## 2. Setup
- Source model: <repo or path, commit or hash>
- llama.cpp: b13526 (release binaries + converter from the same tag)
- Importance matrix: <calibration text, size, hash>
- Evals: WikiText-2 test, 8 × 512-token chunks; tiny_knowledge_mc (40); issue_triage_eval (40)
- Hardware for speed numbers: <CPU, threads, other load>

## 3. Matrix
<paste the table>

## 4. Why not the smaller variants
<one line each>

## 5. Uncertainty
- Triage: 95% CI for 0.450 at n=40 is 0.31–0.60. Differences of 1–2 items are noise.
- Speed: measured on a shared machine; identical-size files differed by ~30%.

## 6. Risks and follow-ups
- Eval set too small to separate Q4 variants; extend to ≥ 400 items.
- Re-measure speed on the target serving hardware (Week 22).
- Pin the imatrix calibration text and llama.cpp tag in the release pipeline (Week 24).
```

## Reflect (15 min)

### Check your understanding

1. Why does the lab write the decision rule before running the variants? What goes wrong if you choose after seeing the table?
2. Q4_K_M scores higher triage accuracy than F16. Give two reasons not to conclude that quantization improved the model.
3. Q4_K_M and Q4_K_M+imat have identical file sizes, yet measured 95.8 and 123.9 tokens/s. What does this tell you about the speed columns, and how would you measure speed properly?
4. Why do the imatrix variants improve perplexity more at Q3_K_M (+15.8% → +8.7%) than at Q4_K_M (+5.1% → +3.3%)?
5. A colleague says, "Q4_K_M is about 4.5 bits per weight, so your 6.27 must be a bug." What do you tell them?
6. The triage eval sends requests through `llama-server` rather than calling the model in-process. Name one failure this catches that an in-process eval would miss.
7. Your Month 5 model has 92% triage accuracy at F16 and 90% at Q4_K_M on a 400-item eval, with 25 flips. Would you ship Q4_K_M? What else would you check?

<details>
<summary>Answers</summary>

1. With nine variants and five metrics, there's almost always some combination of metrics that favours whichever variant you already wanted. A rule written in advance turns the decision into a measurement rather than an argument, and it can be automated as a CI gate.
2. The difference is one item out of 40, far inside the 95% confidence interval (0.31–0.60). And the flips column shows Q4_K_M changed 4 predictions: it moved answers around, and on balance one more landed on a correct label by chance. Perplexity, which is far more sensitive, got worse.
3. Speed measurements on this machine have about ±30% noise, so small differences in the speed columns are meaningless. Measure on the target hardware with nothing else running, use more repetitions, interleave variants, pin threads, and, for serving decisions, measure TTFT and TPOT through the server under load (Week 22).
4. Lower bit widths have larger rounding errors, so there's more to gain from deciding *where* to spend precision. The importance matrix weights each weight's rounding error by how strongly its input channel is activated, so the quantizer protects the weights that matter most. At 4 bits the error is already small, so the gain is smaller. This is the same pattern as GPTQ on Day 102.
5. For an 8B Llama it's 4.89 bpw. SmolLM2-135M's hidden size (576) isn't a multiple of the 256-weight k-quant super-block, so 180 of 272 tensors fell back (to Q5_0, 58% of parameters), and the tied 49,152 × 576 embedding is 21% of the parameters and is stored as Q8_0. Only about 10% of the weights are actually Q4_K. The bpw column also includes metadata and the tokenizer.
6. Any of: a wrong or missing chat template in the GGUF metadata; a tokenizer mismatch between the converter and the original model; server-side defaults (context size, sampling, stop tokens) that differ from your assumptions; the OpenAI-compatible endpoint's handling of `logit_bias`.
7. Probably yes on the numbers: a 2-point drop with a ±3-point interval at n=400, and Q4_K_M is much smaller. But 25 flips is over 6% of items changing, so look at *which* items flipped. If they cluster on one label (say, all `bug` → `question`) the model has a new systematic bias that the average hides. Check per-label recall and the confusion matrix, then decide whether your rule's per-label constraints (if any) hold.

</details>

### Week 21 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 22. Week 22 serves the file you chose today.

**Number formats and quantization math (Day 101)**

- [ ] Sketch the bit layout of FP32, FP16, BF16, FP8 E4M3 and E5M2, and say what each trades: range or precision. (Day 101)
- [ ] Explain why BF16 replaced FP16 for training and why FP8 has two variants. (Day 101)
- [ ] Compute a scale and zero-point for asymmetric INT8 by hand, and quantize and dequantize a value. (Day 101)
- [ ] Explain per-tensor, per-channel and per-group quantization and why outliers favour smaller groups. (Day 101)
- [ ] Compute the bits per weight of a group-quantized format including its scales. (Day 101)

**Post-training quantization (Day 102)**

- [ ] Explain the difference between weight-only and weight-and-activation quantization, and which one helps decode speed. (Day 102)
- [ ] Describe what GPTQ, AWQ, LLM.int8 and NF4 each do, and which need calibration data. (Day 102)
- [ ] Explain SmoothQuant's trick of migrating activation outliers into weights. (Day 102)
- [ ] Run group-wise RTN quantization on a model and measure the perplexity change. (Day 102)

**GGUF (Day 103)**

- [ ] Name the four parts of a GGUF file and read its metadata with the `gguf` package. (Day 103)
- [ ] Explain Q8_0 blocks and k-quant super-blocks, and what the `_S`, `_M` and `_L` suffixes mean. (Day 103)
- [ ] Explain what an importance matrix records and how the quantizer uses it. (Day 103)

**llama.cpp (Day 104)**

- [ ] Build llama.cpp with CMake for CPU and for at least one GPU backend, and explain `GGML_NATIVE`. (Day 104)
- [ ] Convert a Hugging Face model to GGUF with the converter from the same tag as your binaries. (Day 104)
- [ ] Quantize with and without an importance matrix and read the `llama-quantize` log. (Day 104)
- [ ] Explain why `pp` is compute-bound and `tg` is memory-bandwidth-bound, and estimate a decode ceiling from bandwidth. (Day 104)
- [ ] Use `llama-perplexity` for perplexity, KL divergence and multiple-choice scoring. (Day 104)

**Evaluation matrix (Day 105)**

- [ ] Build an evaluation matrix with quality, task and speed columns under identical settings. (Day 105)
- [ ] Write a decision rule before measuring, and apply it. (Day 105)
- [ ] Compute a confidence interval for a small eval and use flips to compare variants item by item. (Day 105)
- [ ] Explain why speed numbers must be measured on target hardware. (Day 105)

### Journal prompt

In `ml-lab/journal/day-105.md`: write a one-paragraph retrospective on Week 21. Did the rule pick the variant you predicted in Step 1? Which result surprised you most: GPTQ's 3-bit rescue, the 6.27 bpw "4-bit" file, the imatrix variant that won on perplexity and lost on triage, or the 30% speed noise between identical files? Add three retrieval questions that cover the whole week.

### Study with NotebookLM

Add to your **Week 21** notebook: this session file, your quantization report, and the llama.cpp [`llama-perplexity` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md).

Prompts:

1. "Generate a 15-question quiz covering all of Week 21, weighted towards quantization math, k-quants and reading an evaluation matrix." Take it, then review your mistakes against the cited passages.
2. "Review my quantization report as a sceptical release reviewer. Which claims aren't supported by the numbers, and what extra evidence would you ask for?"
3. "Create an Audio Overview on how this week's quantized GGUF will be served and benchmarked in Week 22."

## Stretch goals (optional)

1. **McNemar's test.** For Q4_K_M+imat vs F16, count the discordant pairs on the triage eval (items one got right and the other got wrong) from `labs/week_21/output/day105_matrix.json`. Use `scipy.stats.binomtest` on them. Is the difference significant?
2. **KL divergence column.** Add `--kl-divergence` against an F16 base logits file (Day 104 stretch goal) and a "same top token %" column. Does it rank the variants the same way as perplexity?
3. **Bigger eval.** Generate 200 more triage items (or take them from your Month 5 datasets), re-run, and see whether the decision changes.
4. **Per-label confusion.** Extend the script to print a confusion matrix for each variant's triage predictions. Do the flips cluster on one label?
5. **A size or latency constraint.** Add "file ≤ 100 MiB" to the rule. Which variant wins now, and is any variant eligible?

## Further reading

- llama.cpp, [`llama-perplexity` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md): the KL divergence and multiple-choice modes, and published comparisons of quant types.
- llama.cpp, [`llama-quantize` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md): the full list of quant types with their bits per weight.
- Dettmers and Zettlemoyer, [The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720) (2022): accuracy vs total model bits across model sizes.
- Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024): confidence intervals and paired comparisons for LLM evals.

## New terms

evaluation matrix, decision rule (pre-registered), bits per weight (bpw), prediction flips, paired comparison, McNemar's test, Wilson confidence interval, fallback tensor type, measurement noise (benchmarking), quantization report
