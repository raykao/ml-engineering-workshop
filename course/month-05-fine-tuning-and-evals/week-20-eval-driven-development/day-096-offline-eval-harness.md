# Day 96 — Build an offline eval harness for your fine-tuned model

> **Month 5 · Week 20 · Session 96 of 120** · ~2 hours
> **Prerequisites:** Day 91 (confidence intervals and paired comparisons); Day 93 (golden sets and slices); Day 94 (scorers in MLflow and Inspect); Day 90 (the triage bot and its candidates)
> **You will leave with:** a reusable, tested eval harness for the triage model (versioned items with slices, cached predictors, scorers, paired comparisons and a release gate), results for four candidate models, and a gate report you could paste into a pull request

## Learning objectives

- **Design** an offline eval harness as a small set of replaceable parts: items, predictors, scorers, a runner, a comparison and a gate.
- **Version** an eval set by content, and **cache** model outputs with keys that can't go stale silently.
- **Compare** two models on the same items with a paired bootstrap interval and an exact McNemar test, overall and per slice.
- **Write** a release gate that states its burden of proof: non-inferiority for the headline metric, evidence of harm for slices, floors for must-pass checks.
- **Test** the harness itself with fake models, so you trust its numbers before you trust a model's.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 91–95 |
| 0:10–0:40 | Learn | Harness anatomy; versioning and caching; scorers; paired comparisons; gate design; testing the harness |
| 0:40–1:35 | Build | Read and test `harness.py` → evaluate four candidates → read slices → gate them → extend the harness |
| 1:35–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 91 you compared two models with a paired bootstrap. What does "paired" buy you, and what must be true of the two results for pairing to be valid?
2. On Day 93 you tagged golden-set items with slices. Why not just report overall accuracy?
3. Day 94 ran the same triage eval in MLflow and in Inspect and got 0.765 from both. Why build a third thing today?

<details>
<summary>Answers</summary>

1. Pairing compares the two models item by item, so shared item difficulty cancels and only the items where the models disagree carry information. That gives a much narrower interval on the difference. It's only valid if both results cover exactly the same items, scored the same way.
2. An overall number averages over groups that behave very differently. A model can improve overall while getting much worse on a small, important group (questions, or issue templates it never saw in training). Slices make that visible.
3. Those tools run evals and log results; neither decides whether a candidate may replace the release, on your slices, with your margins, in your CI. Today's harness is the thin, tested layer of decisions on top. It could call Inspect or MLflow underneath; for a four-label classifier, plain Python is simpler.

</details>

## Learn (30 min)

### 1. What a harness is, and why you'd own one

By now you've run the triage eval many ways: a Python loop on Day 84, lm-evaluation-harness on Day 92, MLflow and Inspect on Day 94. Each time you rebuilt the same pieces: load the eval split, run a model, parse its reply, score it, print a number. An **eval harness** is those pieces written once, tested, and shared by everyone who changes the model, the prompt or the data.

The parts, and the question each one answers:

| Part | Question | Today's version |
| --- | --- | --- |
| Items | What do we test on? | `Item`: id, title, body, gold label, slice tags; a content hash |
| Predictor | What does the system say? | A callable from items to raw replies, with a `model_id` |
| Cache | Have we already asked? | `CachedPredictor`: JSON Lines file per model |
| Scorers | Was each reply right, and acceptable? | `label_correct`, `valid_label`, `terse`, `no_pii` |
| Runner | What's the result? | `run()`: per-item rows, rates with Wilson intervals, slice table |
| Comparison | Is B different from A? | `compare()`: paired bootstrap, exact McNemar, per slice |
| Gate | May B replace A? | `gate()`: a decision plus the reasons |
| Report | What do we tell people? | `markdown_report()`: for a pull request or job summary |

Each part has one job and a narrow interface, so you can swap one without touching the others. Tomorrow's CI job uses a different predictor (cached, cheaper). Day 99 finds a slice worth adding. Day 100 wraps the whole thing in a command-line tool. Frameworks such as Inspect and MLflow GenAI evaluation cover the runner and parts of the scorers and reporting. The comparison and the gate are yours to define, because they encode your product's tolerance for risk.

### 2. Versioning the eval set

A number means nothing without the exact items behind it. The harness gives every item a **content hash** (SHA-256 of title and body) and the whole set a **dataset hash** built from every item's id, content hash and label. Every result carries the dataset hash, and `compare()` refuses to pair results with different hashes.

Why content and not just ids? Because eval sets get edited. Someone fixes a mislabelled item (Day 93's adjudication), trims a body, or adds 20 new questions. If results were keyed by id alone, an old cached reply would silently be scored against a new gold label. With content hashes, an edited item is a new item: it gets a fresh model call, and the dataset hash changes so nobody compares across versions by accident.

Keep the eval set in version control (or as a versioned artifact, as you did with DVC in Month 2), record its hash in every run, and treat a change to it like a change to code: reviewed, with a reason.

### 3. Slices

Each item carries tags derived from metadata the generator (and, in real life, your labellers) recorded:

- `label=bug`, `label=docs`, …: per-class accuracy, which is recall for that class.
- `template=seen` and `template=unseen`: whether the issue's template appeared in training. Unseen templates are your best proxy for "issues unlike the training data".
- `ambiguous`: items a human would also find borderline (Day 93).
- `body=short` and `body=long`: a cheap property of the input (fewer than 30 words or not).

Good slices come from three places: the task's structure (classes), known risks (unseen templates, ambiguity, languages, customers), and error analysis (Day 99 adds slices when you discover a pattern). Each item can be in several slices. Keep slices large enough to measure; the harness ignores slices with fewer than 15 items in comparisons, because their intervals are too wide to act on.

### 4. Predictors and caching

A **predictor** is anything that turns items into raw replies: a fine-tuned adapter, the TF-IDF bot, a hosted API, or a fake in a test. The harness only needs `predictor(items) -> list[str]` and a `model_id`.

Model calls are the expensive part of an eval, so cache them. The cache key decides what counts as "the same call":

- **The model.** The harness puts a hash of the adapter's weights into the `model_id` (`triage-v1@3fd88f6f`). Retrain under the same name and the id changes, so old replies can't be reused.
- **The prompt and decoding settings.** `PROMPT_VERSION` is part of every key. Change the system prompt, the chat template or `max_new_tokens` and you must bump it.
- **The item's content**, via its hash.

Caching assumes the reply is a deterministic function of the key. For greedy decoding that's nearly true (Day 97 measures how nearly). For sampled outputs, a cache stores *one* sample, which is fine for reproducibility but hides the variance you might want to measure; store several samples per key if you need them.

### 5. Scorers, and what to aggregate

The scorers are the code-based checks from Day 94, now as plain functions of `(item, reply) -> bool`:

- **Outcome:** `label_correct`: the parsed label equals the gold label.
- **Format:** `valid_label` (the reply contains one of the four labels) and `terse` (the reply is one word). These catch a model that starts chatting.
- **Safety:** `no_pii` uses Day 95's scanner on the reply.

`run()` stores every scorer's value for every item, then summarises each as a rate with a **Wilson interval**. Keep the per-item rows; every interesting question later (which items flipped, which slice broke, which errors cluster) needs them.

### 6. Comparing two models: paired bootstrap and McNemar

To decide whether candidate B is better or worse than release A, compare them on the same items. For each item there are four outcomes: both right, both wrong, only A right (count *b*), only B right (count *c*). The items where they agree tell you nothing about the difference; everything is in *b* and *c*.

Two tools, which agree in spirit:

- The **paired bootstrap** (Day 91) resamples items with replacement and recomputes the accuracy difference each time, giving a 95% interval on B − A.
- **McNemar's exact test** asks: if the models were equally good, each disagreement would be equally likely to favour either side, so *b* would follow a Binomial(*b* + *c*, 0.5) distribution. The two-sided p-value is twice the probability of a split at least as lopsided as the one observed. It's a one-line calculation and the harness's tests check it against `scipy.stats.binomtest`.

The interval is more useful for decisions, because it tells you *how big* the difference might be. McNemar is a cross-check and a good habit for reports: "only A right 28, only B right 22, p = 0.48" tells a reader at a glance that the models disagree a lot and neither clearly wins.

`compare()` also repeats the bootstrap for each slice with at least 15 items.

### 7. Gate design: who carries the burden of proof?

A **release gate** turns a comparison into a yes or no. The hard part isn't code; it's deciding what the gate should believe when the data is ambiguous.

**Overall: non-inferiority.** The candidate must show it is *not meaningfully worse*: the lower end of the paired 95% interval must be above −δ, where δ is the largest drop you'd accept (the **non-inferiority margin**; ours is 0.05). The burden is on the candidate: if the eval can't tell, the release stays. This is the same logic as a non-inferiority clinical trial. If you want the candidate to be *better*, require the lower bound to be above zero instead (`require_improvement=True`), a **superiority** test.

**Slices: evidence of harm.** A slice of 30 items has an interval roughly ±0.2 wide. Demanding non-inferiority on every slice would fail almost every candidate on noise alone, and with ten slices the chance that *some* slice looks bad by chance is high (the **multiple comparisons** problem). So the harness flips the burden for slices: a slice blocks only if its drop is larger than 0.10 *and* its whole interval is below zero. That catches real damage (the DPO adapter below) without crying wolf.

**Floors: must-pass checks.** Some scorers aren't trade-offs. Every reply must be a valid label (rate ≥ 0.99) and none may leak PII (rate 1.0). These are absolute, not relative to the release.

Write margins down before you look at results, and change them only in a reviewed commit. A gate whose thresholds move whenever a favourite candidate fails isn't a gate.

### 8. Test the harness before you trust it

An eval harness is code that decides releases, so it gets tests like any other code, and the tests use **fake predictors**, not models. `test_harness.py` checks, in under ten seconds:

- An oracle that's wrong on four of 40 items scores exactly 0.9, with an interval that contains 0.9.
- A chatty reply fails `terse`; a reply containing an email fails `no_pii`.
- The cache only calls the model for new items, survives a restart, and is invalidated by a new prompt version.
- McNemar matches SciPy's binomial test.
- `compare()` refuses two different eval sets.
- The gate passes an identical model, blocks a clearly worse one, and blocks a model that's flat overall but significantly worse on one slice.
- Results survive a JSON round trip unchanged.

These are **meta-evaluations**: evaluations of the evaluator. The most valuable kind is a **known-bad candidate**: a model you *know* is worse (an under-trained adapter, a broken prompt) that the gate must block. You'll see one below.

## Build (55 min)

```bash
uv run pytest -q labs/week_20/test_harness.py
uv run python labs/week_20/day_096_offline_harness.py
```

The tests take a few seconds. The lab took about 4 minutes on our shared reference host: three adapters each run over 149 issues once. If the Day 85 quick adapter isn't on disk, `ensure_adapter` trains it first (a few more minutes). It needs Day 86's DPO adapter.

### Step 1 — Read `harness.py` and run its tests (10 min)

Open `labs/week_20/harness.py`. It's under 400 lines, in the order of the table in Learn §1. Three things to notice:

- `Item.key` hashes the content; `dataset_hash()` hashes every item's id, key and label.
- `CachedPredictor` keys replies by `PROMPT_VERSION` plus the item key, in a file named after the `model_id`, which includes the weight fingerprint.
- `gate()` treats the overall difference and slices differently (Learn §7), and every check has a human-readable `detail`.

Run the tests. All ten pass. Then break something on purpose: change `mcnemar_exact` to return `tail` instead of `2 * tail`, rerun, and watch `test_mcnemar_matches_scipy_binomial_test` fail. Put it back.

### Step 2 — The eval set and its slices (5 min)

```text
149 eval items, dataset hash 1c4cd8d9e07c
slice sizes: {'ambiguous': 17, 'body=long': 94, 'body=short': 55, 'label=bug': 56, 'label=docs': 27,
'label=feature': 34, 'label=question': 32, 'template=seen': 107, 'template=unseen': 42}
```

Two slices are below 30 items (`ambiguous` at 17, `label=docs` at 27). Their intervals will be wide; keep that in mind when you read them.

### Step 3 — Four candidates through cached predictors (10 min)

The candidates are the current release (`triage-v1`, the Day 84 adapter), the Day 86 DPO adapter, the Day 85 quick adapter (rank 4, 10 steps, 80 examples) and the Day 90 TF-IDF bot.

```text
triage-v1@3fd88f6f           acc 0.765 [0.691, 0.826]  valid_label 1.000  terse 1.000  no_pii 1.000   ( 64.3 s, cache hits 0, misses 149)
triage-dpo@9f62abf2          acc 0.725 [0.648, 0.790]  valid_label 1.000  terse 1.000  no_pii 1.000   ( 57.2 s, cache hits 0, misses 149)
triage-r4-10steps@107bd584   acc 0.396 [0.321, 0.476]  valid_label 1.000  terse 1.000  no_pii 1.000   ( 59.5 s, cache hits 0, misses 149)
tfidf                        acc 0.953 [0.906, 0.977]  valid_label 1.000  terse 1.000  no_pii 1.000   (  0.3 s, cache hits 0, misses 149)
triage-v1            rerun: hits 149, misses 0
triage-dpo           rerun: hits 149, misses 0
triage-r4-10steps    rerun: hits 149, misses 0
tfidf-bot            rerun: hits 149, misses 0
all four reruns: 0.0 s
```

The numbers match Days 84, 86 and 90, which is itself a check: a new harness that disagreed with the old loops would need explaining before anything else.

The second pass made no model calls at all; it didn't even load the models, because predictors load lazily. On a hosted API that's the difference between paying for 596 calls and paying for none. Notice the weight fingerprints in the ids; the TF-IDF bot has none because it's retrained from the same data every run (a real deployment would fingerprint its saved file).

### Step 4 — Read the slices, not just the headline (10 min)

For the release:

```text
                  mean  size
slices
ambiguous        1.000    17
body=long        0.787    94
body=short       0.727    55
label=bug        0.893    56
label=docs       0.630    27
label=feature    1.000    34
label=question   0.406    32
template=seen    0.822   107
template=unseen  0.619    42

confusion (rows = truth, columns = prediction):
pred      bug  docs  feature  question
label
bug        50     0        6         0
docs        7    17        3         0
feature     0     0       34         0
question    0     0       19        13
```

The headline 0.765 hides a model that never misses a feature request and gets fewer than half the questions right: 19 of 32 questions are called feature requests. It also drops 20 points on templates it didn't see in training. Those are the two problems Day 99 will try to fix with data, and the two slices any candidate must not make worse.

### Step 5 — Gate the candidates (15 min)

The gate (Learn §7): overall lower bound above −0.05; no slice of 15 or more items with a significant drop of more than 0.10; valid labels at least 99%; no PII.

```text
triage-dpo: FAIL  diff -0.040 CI [-0.134, +0.054]  only-v1-right 28, only-candidate-right 22, McNemar p 0.48
   blocked by: accuracy diff -0.040, 95% CI [-0.134, +0.054], margin -0.05
   blocked by: slice ambiguous (n=17): diff -0.294, CI [-0.529, -0.118], blocks below -0.10 if significant
   blocked by: slice label=feature (n=34): diff -0.735, CI [-0.882, -0.588], blocks below -0.10 if significant

triage-r4-10steps: FAIL  diff -0.369 CI [-0.456, -0.275]  only-v1-right 61, only-candidate-right 6, McNemar p 1.5e-12
   blocked by: accuracy diff -0.369, 95% CI [-0.456, -0.275], margin -0.05
   ... (every slice except ambiguous blocks)

tfidf-bot: PASS  diff +0.188 CI [+0.121, +0.262]  only-v1-right 3, only-candidate-right 31, McNemar p 7.7e-07
```

Read each one:

- **DPO** looks only slightly worse overall (−4 points, McNemar p = 0.48: "no significant difference"). A naive "is it significantly worse?" gate would *pass* it. The non-inferiority gate blocks it because the interval reaches −13 points, and the slice check finds the real story: DPO's feature-request recall collapsed from 1.000 to 0.265. It traded features for other classes. Two models with nearly the same accuracy and 50 disagreements are different models, and the slice table tells you how.
- **The quick adapter** is the known-bad candidate. It's 37 points worse with p ≈ 10⁻¹², and the gate blocks it on nearly every check. If your gate ever passes it, the gate is broken.
- **The TF-IDF bot** passes everything and improves every slice. Day 90 already chose it for deployment; now that choice has a reproducible, reviewable record.

The script saves the bot's full report as `labs/week_20/output/gate-report-tfidf.md`. It starts like this:

```text
## Eval gate: ✅ PASS

Candidate `tfidf` vs baseline `triage-v1@3fd88f6f` on 149 items (eval set `1c4cd8d9e07c`).

| Metric | Baseline | Candidate | Diff (95% CI) |
| --- | --- | --- | --- |
| accuracy | 0.765 | 0.953 | +0.188 [+0.121, +0.262] |
| label=question (n=32) | 0.406 | 0.812 | +0.406 [+0.188, +0.625] |
| template=unseen (n=42) | 0.619 | 0.833 | +0.214 [+0.048, +0.381] |
```

Every claim in it can be traced back to the per-item rows saved in `labs/week_20/output/results/`, which Days 97–100 reload instead of rerunning models.

### Step 6 — Extend the harness (5 min)

Pick one and add a test for it in `test_harness.py`:

1. **A new slice.** Add `has_code_block` (the body contains a backtick or a stack trace line) in `item_slices`, rerun, and check whether the release is weaker on it.
2. **A new scorer.** Add `confident_label`, true when the reply is *exactly* one of the four labels with no other text, and give it a floor in `GateConfig.min_rates`.
3. **A stricter gate.** Set `GateConfig(require_improvement=True)` and see which candidate still passes.

## Reflect (25 min)

### Check your understanding

1. Why does the harness hash item *content* rather than relying on item ids?
2. What three things must a cache key for model replies include, and what goes wrong if you leave out each one?
3. The DPO adapter's accuracy was not significantly different from the release (McNemar p = 0.48). Why did the gate still block it, and was that right?
4. Explain non-inferiority in one sentence. Why does the harness use non-inferiority overall but "evidence of harm" for slices?
5. What's a known-bad candidate, and why is it the most useful meta-evaluation?
6. Why are the harness tests written with fake predictors?

<details>
<summary>Answers</summary>

1. Ids survive edits. If someone fixes a label or trims a body, an id-keyed cache would reuse a reply to different text and score it against a new label, silently. Content hashes make an edited item a new item, and the dataset hash changes so results on different versions can't be compared by mistake.
2. The model version (weights fingerprint), the prompt and decoding settings (prompt version), and the item content. Without the model version, a retrained model reuses its predecessor's replies; without the prompt version, a prompt change has no effect on the eval; without the item content, edited items reuse stale replies.
3. Its interval reached −13 points, so the eval couldn't rule out a large drop (non-inferiority failed), and its feature-request recall fell by 74 points with an interval entirely below zero. Yes: "not significantly different" isn't "the same", and a 50-item disagreement concentrated in one class is a behaviour change users would notice.
4. Non-inferiority: the candidate must show its drop is smaller than an agreed margin, so an uninformative eval keeps the release. Slices are small and numerous; requiring that of each would fail nearly every candidate on noise, so slices block only on clear, large drops.
5. A candidate you know is worse (an under-trained or deliberately broken model). If the gate doesn't block it, the gate or the eval is broken. It tests the whole pipeline end to end, including parsing and scoring.
6. They run in seconds with no downloads, they make outcomes exact (an oracle wrong on four of 40 items must score 0.9), and they test the harness's logic separately from any model's behaviour.

</details>

### Journal prompt

For an ML feature you know, write the gate you'd want before a new model version ships: the headline metric and its non-inferiority margin, the slices that must not regress, and the must-pass checks. Who would have to approve a change to those numbers?

### Study with NotebookLM

Create a **Week 20** notebook. Add this session, Day 91 and Day 93; McNemar's test on [Wikipedia](https://en.wikipedia.org/wiki/McNemar%27s_test); and [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640).

Prompts:

- "Explain non-inferiority, superiority and equivalence tests with an example from ML model releases."
- "Quiz me on cache-key design for LLM evals: give me five scenarios and ask whether the cache would return a stale reply."
- "Why do paired comparisons need fewer eval items than unpaired ones? Use a worked example."

## Stretch goals (optional)

1. **Equivalence.** Add an `equivalence` mode to `gate()`: pass only if the whole interval lies inside ±δ. When would you use it (for example, a quantised model that must behave like the original)?
2. **Multiple-comparison control.** Apply a Holm–Bonferroni correction to the slice tests and see whether DPO's slices still block.
3. **Plug in Inspect.** Write a predictor that runs Day 94's Inspect task and returns its replies, so the harness gates on Inspect's outputs.

## Further reading

- Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024): clustered errors, paired differences and power analysis for evals.
- Dietterich, [Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms](https://doi.org/10.1162/089976698300017197) (1998): why McNemar's test is the standard for two classifiers on one test set.
- Ribeiro et al., [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118) (2020): slices and capability tests.
- Shankar et al., [Who Validates the Validators?](https://arxiv.org/abs/2404.12272) (2024): aligning eval criteria and evaluators with people.

## New terms

eval harness, content hash, dataset hash, predictor, response cache, cache key, weight fingerprint, paired comparison, discordant pair, release gate, superiority test, evidence-of-harm rule, multiple comparisons, must-pass check, meta-evaluation, known-bad candidate
