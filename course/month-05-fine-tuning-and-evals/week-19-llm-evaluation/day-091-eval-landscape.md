# Day 91 — The eval landscape: benchmarks, contamination, why leaderboards mislead

> **Month 5 · Week 19 · Session 91 of 120** · ~2 hours
> **Prerequisites:** Day 84 (the triage eval numbers); Day 81 (n-gram contamination checks); Month 2 (log-probabilities, confidence intervals, the bootstrap)
> **You will leave with:** a hand-written multiple-choice scorer that works the way lm-evaluation-harness does, error bars and rank-flip rates for a real benchmark, a measured prompt-format sensitivity, a Min-K% contamination probe, and a map of today's benchmarks with what each one does and doesn't tell you

## Learning objectives

- **Describe** what the main public benchmarks measure (MMLU, MMLU-Pro, GSM8K, HumanEval, IFEval, ARC, HellaSwag, GPQA, SWE-bench) and how each is scored.
- **Implement** log-likelihood multiple-choice scoring with `acc` and length-normalised `acc_norm`.
- **Quantify** the uncertainty in a benchmark score with a Wilson interval, a paired bootstrap, and the chance that a small benchmark ranks two models the wrong way round.
- **Measure** how much a score moves when only the prompt format changes.
- **Explain** benchmark contamination and probe for it with Min-K% Prob, including why that probe is only a hint.
- **Argue** why public leaderboards mislead, using the retirement of the Open LLM Leaderboard and the critiques of LMArena as examples.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Week 18 |
| 0:10–0:45 | Learn | The benchmark map; how scoring works; uncertainty; contamination; leaderboards |
| 0:45–1:45 | Build | Score ARC-Easy by hand → error bars and rank flips → prompt sensitivity → Min-K% |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 90, why did the logistic-regression probe score 0.953 on Day 88 but only 0.866 when trained on the full 723-issue training set?
2. What does a paired bootstrap resample, and why is "paired" important when comparing two models?
3. On Day 81, how did you check whether eval issues leaked into the training set?

<details>
<summary>Answers</summary>

1. Label noise. About 4.8% of the training labels were flipped at random, and the probe, with 576 features and 99% training accuracy, memorised those wrong labels. Trained on the same issues with clean labels, it scored 1.000 on eval.
2. It resamples *items*, and keeps each item's result for both models together. Because the models are scored on the same items, much of the item-to-item noise (easy versus hard questions) cancels in the difference, so the interval on "A minus B" is much narrower than two separate intervals would suggest.
3. With n-gram overlap: an eval issue sharing a large fraction of its 8-word shingles (or a near-duplicate MinHash signature) with any training issue was flagged and dropped from eval, and the dropped issues were counted.

</details>

## Learn (35 min)

### 1. Three questions an eval can answer

This week and next are about evaluation, so start with what an evaluation is *for*. Almost every LLM eval answers one of three questions:

1. **Capability:** what can this model do in general? This is what public benchmarks measure, and what model cards report.
2. **Fitness for a task:** is this model good enough at *my* task, on *my* data, at *my* quality bar? You built one of these for issue triage on Day 84, and Week 20 turns it into a release gate.
3. **Regression:** is the new version at least as good as the old one, in every way I care about? Day 97 is about this.

Public benchmarks answer the first question reasonably well and the other two poorly. The rest of this session explains why, so that you use benchmarks for what they're good at: choosing a short list of candidate models before you test them on your own task.

### 2. The benchmark map

Benchmarks come in families. You'll see these names on every model card, so learn what's behind each one.

| Benchmark | What it tests | Format and scoring | Notes |
| --- | --- | --- | --- |
| [MMLU](https://arxiv.org/abs/2009.03300) (Massive Multitask Language Understanding, 2020) | Knowledge across 57 subjects, from law to physics | 4-option multiple choice; accuracy | Saturated by frontier models; known label errors |
| [MMLU-Pro](https://arxiv.org/abs/2406.01574) (2024) | Harder, more reasoning-heavy MMLU | 10 options, so chance is 10% not 25% | Built to restore headroom and reduce prompt sensitivity |
| [ARC](https://arxiv.org/abs/1803.05457) (AI2 Reasoning Challenge) | Grade-school science; Easy and Challenge sets | Multiple choice; `acc` and `acc_norm` | Today's lab uses ARC-Easy |
| [HellaSwag](https://arxiv.org/abs/1905.07830) | Commonsense sentence completion | Pick the most plausible ending; `acc_norm` | Saturated; useful for small models |
| [GSM8K](https://arxiv.org/abs/2110.14168) | Grade-school maths word problems | Free generation; exact match on the final number | 1,319 test problems; heavily trained on |
| [HumanEval](https://arxiv.org/abs/2107.03374) | Writing Python functions | Generation, then run unit tests; pass@k | 164 problems; saturated and widely leaked |
| [IFEval](https://arxiv.org/abs/2311.07911) (Instruction-Following Eval) | Following verifiable instructions ("answer in under 100 words", "use no commas") | Generation; rules checked by code | No judge needed; around 500 prompts |
| [GPQA](https://arxiv.org/abs/2311.12022) (Graduate-level, Google-Proof Q&A) | Expert science questions that resist web search | Multiple choice | 448 questions; the "Diamond" subset is the hardest |
| [SWE-bench](https://arxiv.org/abs/2310.06770) | Fixing real GitHub issues in real repositories | Agentic; the repository's tests must pass | Measures a model *plus* its agent scaffold; see [swebench.com](https://www.swebench.com/) |
| [Humanity's Last Exam](https://arxiv.org/abs/2501.14249) (2025) | Frontier-level questions written by experts | Mixed; exact match and multiple choice | Built because the older benchmarks saturated |

Three patterns run through the table:

- **Saturation.** A benchmark is useful while models are spread across its range. Once the top models score 90%+, differences between them are mostly noise and label errors, and the community builds a harder successor (MMLU → MMLU-Pro → GPQA → Humanity's Last Exam).
- **Scoring style decides what you measure.** Multiple choice by log-likelihood measures what the model *knows* and needs no output parsing, but it isn't how anyone uses a chat model. Generation with exact match measures knowledge *and* format-following together. Execution-based scoring (HumanEval, SWE-bench) is the most faithful but the most expensive and needs a sandbox. Recall Day 84: `predict_rank` and `predict_generate` gave different numbers for the same adapter for exactly this reason.
- **Each benchmark is a narrow slice.** None of these tells you whether a model can triage *your* issues. That needs your own eval set, which is Day 93's topic.

There are also **holistic suites**, such as Stanford's [HELM](https://arxiv.org/abs/2211.09110) (Holistic Evaluation of Language Models), which report many metrics side by side (accuracy, calibration, robustness, bias, efficiency), and **contamination-resistant** benchmarks, such as [LiveCodeBench](https://arxiv.org/abs/2403.07974), which keep adding problems published after a model's training cut-off.

### 3. How multiple-choice scoring actually works

Today's lab and tomorrow's harness score multiple choice the same way. There's no generation. For each choice, compute the log-probability of the choice text given the question:

$$\log P(\text{choice} \mid \text{context}) = \sum_{t \in \text{choice tokens}} \log P(t \mid \text{context}, t_{<})$$

and predict the choice with the highest value. That's **`acc`**. Its weakness: longer answers have more tokens, each adding a negative log-probability, so long answers are penalised for their length rather than their content. **`acc_norm`** divides by the choice's length in characters (the harness uses characters, not tokens, so the score doesn't depend on the tokenizer) and picks the highest log-probability per character.

Neither is "right". Model cards often report whichever looks better, and on small models the two can differ by several points, as you'll see. When you compare numbers, check that they use the same metric.

### 4. A score is an estimate: error bars and rank flips

An accuracy measured on $n$ items is a sample estimate with a standard error of about $\sqrt{p(1-p)/n}$. On a 150-item benchmark at 50% accuracy that's about 4 points, so a 95% interval is about ±8 points wide. Report the **Wilson interval**, which behaves well near 0% and 100%, rather than $p \pm 1.96\,\text{se}$.

When you compare two models on the *same* items, use a **paired** analysis: a paired bootstrap (Month 2), or McNemar's test, which only looks at the items where the models disagree. Anthropic's ["Adding Error Bars to Evals"](https://arxiv.org/abs/2411.00640) (Miller, 2024) is a good, practical treatment. Its main recommendations are to report standard errors, cluster them when questions come in related groups, and use paired differences.

Two consequences matter for leaderboards:

- **Rank flips.** If two models are close, a small benchmark ranks them the wrong way round surprisingly often. You'll measure how often today.
- **Items needed.** Detecting a gap of $\delta$ between two models needs roughly $n \approx (z_{\alpha/2} + z_\beta)^2 \cdot 2p(1-p) / \delta^2$ items per model for independent samples (fewer with a paired design). That's hundreds of items for a 10-point gap, thousands for 3 points, and tens of thousands for 1 point. Most leaderboard gaps are 1–2 points.

### 5. Prompt sensitivity

The same model on the same questions can score quite differently depending on the exact prompt format: "Question: … Answer:", "Q: … A:", lettered options, a system prompt or not, few-shot examples or not. Sclar et al. ([2023](https://arxiv.org/abs/2310.11324)) found spreads of tens of accuracy points from formatting changes that don't change meaning. This is one reason two papers report different MMLU numbers for the same model. It's also why lm-evaluation-harness fixes the prompt per task and versions it, and why you should always say which harness and task version produced a number.

### 6. Contamination

A benchmark is **contaminated** for a model when its test items (or close paraphrases) were in that model's training data. Then the score measures memory, not skill. For web-scale pretraining it's very hard to avoid: benchmark questions are copied onto forums, GitHub, study sites and papers.

How people detect it:

- **Training-data search.** If you have the training corpus, search it for test items with n-gram overlap, as you did on Day 81. This is the only direct method, and model makers who publish it (for example in technical reports) are doing the field a favour.
- **Fresh re-creations.** Write new problems in the same style and compare scores. [GSM1k](https://arxiv.org/abs/2405.00332) (Zhang et al., 2024) wrote 1,250 new grade-school problems matched to GSM8K. Several model families scored noticeably lower on the new set, which is what memorisation predicts.
- **Membership-inference probes on the model.** Without the training data, you can still ask whether the model finds a text *suspiciously* easy to predict. **Min-K% Prob** ([Shi et al., 2023](https://arxiv.org/abs/2310.16789)) averages the log-probabilities of the k% least-likely tokens in the text. Unseen text tends to contain a few very surprising tokens; memorised text has fewer, so its Min-K% score is higher (less negative). It is a *hint*, not proof: common phrasing also scores high, and you need a reference of known-unseen text to set a threshold.
- **Canary strings.** Some benchmarks (for example BIG-bench) embed a unique "canary" GUID in their files and ask that training pipelines filter documents that contain it. If a model can reproduce the canary, its training data included the benchmark.

> **In production:** your own eval set can be contaminated too: an eval issue that also sits in the fine-tuning data, or eval examples pasted into a prompt-engineering chat that later became synthetic training data. Keep eval data in a separate, access-controlled location, fingerprint it (Day 85), and re-run the Day 81 overlap check whenever the training data changes.

### 7. Why leaderboards mislead

A leaderboard is a benchmark plus a ranking plus incentives. Each part has problems:

- **Overfitting by selection.** When hundreds of teams submit many variants, the top of the board is partly the luckiest variants on that test set. With error bars of a point or two, many neighbouring ranks are statistically tied.
- **Contamination and benchmark-specific tuning.** Once a benchmark is a target, training data drifts towards it. This is Goodhart's law: a measure that becomes a target stops being a good measure.
- **The Open LLM Leaderboard was retired.** Hugging Face's [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard/discussions/1135), which ranked thousands of open models on a fixed suite (version 2 used IFEval, BBH, MATH level 5, GPQA, MuSR and MMLU-Pro), was retired in March 2025 after evaluating more than 13,000 models. Its maintainers explained that model capabilities had moved on (reasoning models, assistants) faster than its benchmarks, that it was becoming obsolete, and that it could encourage people to "hill climb irrelevant directions". They pointed to the hundreds of community-run, more specialised leaderboards on the Hub instead.
- **Human-preference arenas have their own biases.** [LMArena](https://arxiv.org/abs/2403.04132) (formerly Chatbot Arena) ranks models with a Bradley–Terry model (Day 86) fitted to crowd votes on side-by-side answers. It measures something real, what people prefer in open chat, but that's not the same as correctness on your task, and voters reward style and length (Day 93 covers these biases). ["The Leaderboard Illusion"](https://arxiv.org/abs/2504.20879) (Singh et al., 2025) documented further problems, including large providers testing many private variants and publishing only the best.

The takeaway isn't "ignore benchmarks". Use them to shortlist, read them with error bars, check which harness, prompt and metric produced each number, and make the final decision on your own task data.

## Build (60 min)

Open `labs/week_19/day_091_eval_landscape.py`. It uses two helper modules you'll reuse all week: `labs/week_19/evalstats.py` (scoring and statistics) and later `judging.py`.

```bash
uv run python labs/week_19/day_091_eval_landscape.py
```

On the first run it downloads ARC-Easy (about 1 MB) and SmolLM2-360M-Instruct (about 720 MB). After that it took about 5 minutes on our shared reference host.

### Step 1 — Read the two scoring helpers (10 min)

Open `evalstats.py` and read `continuation_logprobs` and `mc_predictions`.

- `continuation_logprobs(tok, model, context, continuations)` tokenizes `context + continuation` for every choice, runs one batched forward pass, and sums the log-probabilities of only the continuation's tokens. It finds the boundary by tokenizing the context alone. That's the same trick the harness uses. It's needed because a tokenizer can merge the last character of the context with the first of the continuation.
- `mc_predictions(logliks, choices)` returns two indices: the argmax of the raw sum (`acc`) and the argmax of the sum divided by the choice's character length (`acc_norm`).

The tests in `test_evalstats.py` pin both down without downloading a model. One uses a fake character-level tokenizer and a language model that gives every token probability 1/10, so a 3-character continuation must score exactly $3 \log 0.1$, whatever the context. Another gives a short choice the better raw score and a long one the better per-character score, so `acc` and `acc_norm` must pick different winners. Run them:

```bash
uv run pytest -q labs/week_19/test_evalstats.py
```

### Step 2 — Score ARC-Easy for two models (15 min)

The script takes the first 150 ARC-Easy test questions, prompts them as `Question: …\nAnswer:`, and scores each choice as the continuation `" <choice text>"`. This is exactly the harness's `arc_easy` task, and tomorrow you'll check that the two agree digit for digit. Our reference run printed:

```text
ARC-Easy test: first 150 questions, 4-5 choices each
SmolLM2-135M: acc=0.500  acc_norm=0.453  95% CI for acc_norm [0.376, 0.533]  (50s)
SmolLM2-360M: acc=0.493  acc_norm=0.507  95% CI for acc_norm [0.427, 0.586]  (121s)
chance level: 0.251
```

Notice three things:

- Both models are well above chance (25.1%, since a few questions have five options).
- `acc` and `acc_norm` disagree on which model is better. On `acc`, the 135M model leads by 0.7 points. On `acc_norm`, the 360M model leads by 5.3 points. Choosing the metric after seeing the results is how a model card makes a small model look good.
- The two 95% intervals overlap almost entirely. On 150 questions, these numbers can't separate the models.

### Step 3 — How sure are we? (10 min)

The script then compares the models on the same items:

```text
360M - 135M acc_norm: +0.053, paired 95% CI [-0.027, +0.133], P(360M better) = 0.892
both right 55, only 360M right 21, only 135M right 13
benchmark of  25 random questions ranks 135M strictly first: 18.8% of the time
benchmark of  50 random questions ranks 135M strictly first: 12.5% of the time
benchmark of 100 random questions ranks 135M strictly first: 1.8% of the time
items needed to detect a 10% gap near 60% accuracy: ~377
items needed to detect a 3% gap near 60% accuracy: ~4,187
items needed to detect a 1% gap near 60% accuracy: ~37,675
```

Read it line by line:

- The paired interval for the difference still includes zero. The bootstrap gives the 360M model an 89% chance of being better on this population of questions, which is suggestive but not conclusive.
- Only 34 of 150 questions actually separate the models (21 against 13). Everything else is shared. This is why paired tests are more powerful: they ignore the 116 items both models got right or both got wrong.
- If you built a 25-question benchmark from these items, it would rank the *smaller* model strictly first almost one time in five. At 100 questions that drops below 2%, but these models differ by 5 points. For a 1-point gap you'd need tens of thousands of items, and that's more items than most benchmarks have.

> **In production:** when a vendor reports a 1–2 point gain on a benchmark of a few hundred items, treat it as a tie unless they show a paired confidence interval. Apply the same standard to your own release notes.

### Step 4 — Prompt-format sensitivity (10 min)

Same model (135M), same 150 questions, four prompt formats:

```text
Question/Answer (harness default)    acc=0.500  acc_norm=0.453
Q/A                                  acc=0.473  acc_norm=0.467
bare question                        acc=0.480  acc_norm=0.473
lettered options (MMLU-style)        acc=0.240  acc_norm=0.240
```

The first three formats score each answer *text*, and move by a few points, which is within the noise you measured in Step 3. The lettered format lists the options as "A. …, B. …" and scores only the letter. That's how MMLU is usually run, and here it drops the 135M model to chance. The model *knows* something about these questions (formats 1–3 show it) but can't yet map its knowledge onto an arbitrary letter. Larger models learn that skill, which is one reason small models look worse on MMLU-style benchmarks than on cloze-style ones.

So a single number like "ARC-Easy 47%" is meaningless without the format. The harness versions its task configs for exactly this reason.

### Step 5 — Min-K% on text the model has almost certainly seen (10 min)

The last section takes three passages that appear thousands of times on the web: the Apache 2.0 licence header, the MIT licence disclaimer, and the opening of the US Declaration of Independence. It pairs each with a paraphrase of similar length and meaning, then computes Min-20% Prob for both:

```text
Apache-2.0 header            Min-20% log-prob: original  -5.73   paraphrase  -7.25
MIT licence                  Min-20% log-prob: original  -5.72   paraphrase  -6.86
Declaration of Independence  Min-20% log-prob: original  -4.52   paraphrase  -5.83
```

In all three cases the original's least-likely tokens are about 1.1–1.5 nats more likely than the paraphrase's. The model finds the exact wording less surprising, which is what memorisation looks like from outside.

Be careful what you conclude. The paraphrases were written to be unusual, and unusual wording scores low for any model. A real contamination study needs many items, a reference set of text known *not* to be in training (for example text written after the training cut-off), and a threshold calibrated on both. Treat Min-K% as a cheap way to flag items for a closer look.

### Step 6 — Write down your benchmark policy (5 min)

In your journal, write three rules you'll follow when someone quotes a benchmark to you. For example: "Which harness, task version, prompt format and metric?", "What's the paired CI against the baseline?", "Was the test set published before the model's training cut-off?"

## Reflect (15 min)

### Check your understanding

1. Why can `acc` and `acc_norm` rank the same two models differently?
2. Two models score 71.2% and 72.0% on a 500-item benchmark. What would you need to see before believing the second is better?
3. Why did the lettered format drop SmolLM2-135M to chance on questions it answers well in cloze format?
4. Name two ways to detect benchmark contamination when you *don't* have the model's training data, and one limitation of each.
5. Give two reasons the Open LLM Leaderboard's maintainers retired it, and one problem specific to human-preference arenas.

<details>
<summary>Answers</summary>

1. `acc` sums log-probabilities, so it penalises long answers; `acc_norm` divides by character length. If one model's errors cluster on questions with long correct answers, the two metrics disagree about it.
2. A paired comparison on the same items: the number of items where they disagree, and a paired bootstrap or McNemar interval on the difference that excludes zero. At 72%, a single 500-item score has a standard error of about 2 points, so a 0.8-point gap is well inside the noise. Ideally, also see that it holds under a second prompt format.
3. Lettered scoring tests whether the model can link "C" to the third option it just read. That's a separate skill from knowing the answer, and small models often lack it, so they fall to chance.
4. Fresh re-creations (like GSM1k): they're expensive, and a new set can be slightly harder for reasons that have nothing to do with memorisation. Min-K% Prob or other membership-inference probes: they give false positives on common or formulaic text, and need a calibrated threshold from known-unseen text.
5. Model capabilities (reasoning, assistants) had moved past its benchmarks, so it was becoming obsolete, and it could encourage people to optimise for an irrelevant ranking. Arenas reward what voters prefer (style, length, confident tone) rather than correctness, and providers can test many private variants and publish only the best.

</details>

### Journal prompt

Find the model card of an open model you might use at work. List every benchmark number it reports, and for each one, write down whether the card tells you the harness, prompt format, metric and number of shots. How many of the numbers could you reproduce?

### Study with NotebookLM

Create a **Week 19** notebook. Add: this session file; [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640); [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789) (Min-K% Prob); [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879); the [Open LLM Leaderboard retirement announcement](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard/discussions/1135).

Prompts:

- "For each benchmark in this session, explain what a high score does and doesn't tell me about using the model for GitHub issue triage."
- "Explain clustered standard errors for evals with an example where questions share a passage."
- "Quiz me on reading a model card's benchmark table critically."

## Stretch goals (optional)

1. **Error bars for the whole test set.** Set `N_QUESTIONS` to 2,376 (the full ARC-Easy test set) and rerun on a GPU or overnight. Does the paired interval now exclude zero? How close was `items_needed`'s prediction?
2. **McNemar's test.** Using the "only 360M right" and "only 135M right" counts, compute McNemar's exact test p-value by hand (a binomial test on 21 vs 13). Compare it with the bootstrap.
3. **A fairer Min-K% test.** Collect 20 short passages published *after* SmolLM2's release and 20 classic web texts. Plot the two Min-K% distributions and pick a threshold. What's the false-positive rate?

## Further reading

- Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024).
- Shi et al., [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789) (2023): Min-K% Prob.
- Zhang et al., [A Careful Examination of Large Language Model Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332) (2024): GSM1k.
- Sclar et al., [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324) (2023).
- Singh et al., [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (2025).
- Liang et al., [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) (2022): HELM.

## New terms

benchmark saturation, multiple-choice log-likelihood scoring, `acc` / `acc_norm` (length-normalised accuracy), Wilson interval, McNemar's test, rank flip, prompt-format sensitivity, benchmark contamination, membership inference, Min-K% Prob, canary string, Goodhart's law, LMArena (formerly Chatbot Arena), Open LLM Leaderboard, HELM (Holistic Evaluation of Language Models)
