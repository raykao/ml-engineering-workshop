# Day 116 — Capstone design: an end-to-end model product of your choice; evals first

> **Month 6 · Week 24 · Session 116 of 120** · ~2 hours · **Final capstone, day 1 of 5**
> **Prerequisites:** Day 56 (Phase 1 capstone design), Days 96–100 (eval harness, eval gates in CI, the Month 5 capstone), Day 105 (quantization eval matrix), Day 115 (capacity planning)
> **You will leave with:** a one-page product brief, an eval spec committed *before* any training, a data contract with a contamination check, three measured baselines, and a gate that fails on all of them: the bar the next four days must clear

## Learning objectives

- **Scope** a capstone that can be trained, packaged, deployed and demonstrated in five sessions, and say what you are deliberately leaving out.
- **Write** an eval spec with five sections (quality, regression, non-inferiority, packaging, serving) and tie each section to the day and the gate that enforces it.
- **Size** a test set from the confidence interval you need, and compare two systems with a paired bootstrap rather than two separate intervals.
- **Build** training, validation and test splits with a contamination check, and explain why an in-distribution validation score flatters the model.
- **Measure** a constant, a rule-based and a zero-shot baseline, and decide whether the product needs a model at all.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Weeks 21–23 |
| 0:10–0:35 | Learn | The five-day plan, the eval spec, test-set size, data contracts, baselines |
| 0:35–1:45 | Build — Capstone design | Brief → spec → data → baselines → frozen spec |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

1. Day 105: why did you measure task accuracy for every quantized file, and not only perplexity?
2. Day 109: one label is about two output tokens. Which latency metric dominates such a request: time to first token (TTFT) or time per output token (TPOT)?
3. Day 114: what does an OpenSSF (Open Source Security Foundation) model signature over a directory catch that a single file digest doesn't?
4. Day 97: name two causes of a flaky large language model (LLM) eval gate and one mitigation for each.

<details>
<summary>Answers</summary>

1. Perplexity averages over every token of general text; a task can break on a handful of tokens it depends on (here, the four label words) while perplexity barely moves. On Day 105, Q4_K_M with an importance matrix had better perplexity than Q5_K_M yet one fewer triage item right: the two metrics can disagree.
2. TTFT. The prompt (about 70 tokens) must be prefilled before the first output token; after that only one or two decode steps remain. Day 120 measures exactly this.
3. Changes to any file in the directory (config, tokenizer, chat template, model card) and files added or removed, not just changes to the weights.
4. Sampling (temperature > 0) changes answers between runs: decode greedily, or sample several times and gate on the mean. A small test set makes the metric jump by whole items: grow the set, or gate with a tolerance on a confidence interval. (Others: numerics that differ between CPU and GPU kernels, batch-size-dependent results in servers that batch, and judge models that drift.)

</details>

## Learn (25 min)

### The five days

The final capstone is one product taken from an idea to a monitored deployment you can roll back. Every day ends with a gate, and every gate reads the same file: the **eval spec** you write today.

| Day | You produce | Gate (spec section) | Reference implementation |
| --- | --- | --- | --- |
| 116 | Brief, eval spec, data, baselines | Baselines fail `quality` (the bar is meaningful) | [`day_116_capstone_design.py`](../../../labs/week_24/day_116_capstone_design.py) |
| 117 | A trained or fine-tuned model, reproducibly | `quality` + `regression` + `non_inferiority` | [`day_117_finetune.py`](../../../labs/week_24/day_117_finetune.py) |
| 118 | Quantized export, release directory, signature, image | `packaging` | [`day_118_package.py`](../../../labs/week_24/day_118_package.py) |
| 119 | Deployment by digest, dashboards, alerts, rollback | `serving`, after every rollout | [`day_119_deploy.py`](../../../labs/week_24/day_119_deploy.py) |
| 120 | Throughput, cost, write-up, demo | Evidence checklist complete | [`day_120_demo_day.py`](../../../labs/week_24/day_120_demo_day.py) |

The reference capstone is an **issue-triage assistant**: it labels a new GitHub issue as `bug`, `feature`, `question` or `docs`. It continues the Month 5 fine-tune and the Week 21 eval set, it runs end to end on a laptop CPU, and every number in this week's sessions comes from running it. You don't have to build it. Pick any product that meets these criteria:

- **A measurable answer.** Labels, extracted fields checked against a schema, a score, a ranking. Free-form text (summaries) is possible, but needs a rubric and an LLM judge (Day 93), which takes a day of its own.
- **A baseline exists.** Something cheap that already does the job badly: rules, a regular expression, a classical model, the base model zero-shot. Without one you can't say the model was worth it.
- **It fits your hardware.** Training plus evaluation in under an hour on what you have. A 135M–1.7B parameter model with LoRA (Low-Rank Adaptation, Day 83) on a CPU or a single free-tier GPU (Colab, Kaggle) is plenty.
- **You control the deployment.** A container on Kubernetes (kind, or AKS (Azure Kubernetes Service) if you have a subscription), not a hosted API you can't roll back.

Good alternatives: a log-line classifier (severity and component); structured extraction of fields from incident reports into a JSON (JavaScript Object Notation) schema; a pull-request risk scorer; your Month 4 retrieval-augmented generation (RAG) assistant with a fine-tuned answerer; or a classical model exported to ONNX (Open Neural Network Exchange, Month 3) where Day 118 becomes "export to ONNX and quantize to INT8".

> **Watch out.** The most common capstone failure is scope. "A coding assistant" isn't a capstone; "label issues into four classes, ≥ 0.85 accuracy on 80 hand-written issues, under 1.5 s p95 on one CPU core" is. Write down what is *out of scope* (multi-label issues, languages other than English, retraining) before you start, so you can say no to it on Thursday.

### Evals first: the spec is a contract

On Day 56 you wrote evals before the Phase 1 model. The reason is the same, only stronger with LLMs: once you have seen the model's outputs, every threshold you pick is biased towards the model you have. Write the bar first, then try to clear it.

The spec is a YAML (YAML Ain't Markup Language) file in the repository, reviewed like code. The reference spec, [`spec/eval_spec.yaml`](../../../labs/week_24/spec/eval_spec.yaml), has five sections. Each answers a different question, and each is checked at a different time:

| Section | Question | Compared against | Checked |
| --- | --- | --- | --- |
| `quality` | Does it do the job? | Absolute bounds | Day 117 (HF model), Day 118 (each export) |
| `regression` | Did we break what the base model could do? | The base model | Day 117 |
| `non_inferiority` | Is it at least as good as what runs today? | The production system | Day 117, every CI run |
| `packaging` | Does the *shipped file* still do the job, and is it small? | The unquantized model | Day 118 |
| `serving` | Does the *live endpoint* do the job, fast enough? | Absolute bounds | Day 119, after every rollout |

Three of these are worth unpacking.

**Regression** guards against **catastrophic forgetting**: fine-tuning moves weights that also served other skills. The reference measures WikiText-2 perplexity and a 40-question multiple-choice set on the base and the tuned model, and allows at most a 25% perplexity increase and a 5-point accuracy drop. If your product is narrow and the model will never see other inputs, you might relax this; if it is a chat model, you'd tighten it.

**Non-inferiority** is the Month 1 gate (Day 19, [`labs/week_04/gate.py`](../../../labs/week_04/gate.py)) pointed at a new reference: the candidate may be *at most* a tolerance worse than production on each metric. Before any model ships, "production" is whatever process the model replaces: here, keyword rules.

**Serving** repeats the quality check against the deployed endpoint. It catches everything between a good file and a good service: a wrong file packaged, a chat template the server applies differently, a tokenizer mismatch, a timeout. Day 119 shows a rollout that passes every Kubernetes probe and fails this gate with accuracy 0.000.

> **Infra analogy.** The eval spec is your service-level objective (SLO) document, written before launch and enforced by automation, and the gates are your deployment pipeline's checks. **Where it breaks:** an SLO is measured on live traffic that keeps coming; an eval is measured on a fixed, small test set. Its numbers are estimates with error bars, and the test set can be "used up": every time you look at test results and change something, the test set leaks a little into your design.

### How big must the test set be?

Accuracy on *n* independent items is a proportion, so its standard error is `sqrt(p × (1 − p) / n)` and a 95% interval is about ±1.96 standard errors:

```text
n = 80,  p = 0.90  →  SE = sqrt(0.09 / 80)  = 0.034  →  ±6.6 points
n = 80,  p = 0.825 →  SE = sqrt(0.144 / 80) = 0.042  →  ±8.3 points
n = 400, p = 0.90  →  SE = sqrt(0.09 / 400) = 0.015  →  ±2.9 points
```

The reference test set has 80 items (40 easy, 40 harder), so any difference smaller than about 7 points between two separately measured numbers is noise. That is why the spec's comment says so, and why thresholds like "0.85" are set well away from the scores you expect to compare.

Comparing two systems on the *same* items is better than comparing two intervals. A **paired bootstrap** resamples items (not systems), recomputes both accuracies on each resample, and takes the 2.5th and 97.5th percentiles of the difference. Items that both systems get right or both get wrong cancel out, so the interval on the difference is much narrower than the two separate intervals suggest. `evals.paired_bootstrap_delta` implements it in a few lines of NumPy.

### The data contract

For a fine-tune you need three splits, and they should not come from the same place:

- **Training data** teaches the format and the decision. The reference *generates* it from templates in [`issues_data.py`](../../../labs/week_24/issues_data.py): 720 unique issues, deterministic for a seed, no licence or privacy questions. Substitute your Month 5 dataset if you built one.
- **Validation data** is held out from training to choose hyperparameters and stop early. Here it comes from the same generator, so it tells you whether training worked, not whether the model generalises. Tomorrow it scores 1.000 while the real test set scores 0.975.
- **Test data** is **hand-written**, by a person, in the wording real users use, and never trained on. Test set A is the Week 21 eval set; test set B has 40 harder issues (Helm, firewalls, CSV exports). The gap between the generator's distribution and the hand-written one is deliberate: it is the **distribution shift** between your training data and production, and the test set is what measures it.

Two checks belong in the contract. **Contamination**: no training row may be a near-copy of a test row. The reference computes, for each training row, the largest fraction of its word 4-grams found in any single test row, drops rows above 0.5, and records the maximum. **Balance and provenance**: label counts per split, and a SHA-256 hash of each data file, written into a data card that later days copy into the training manifest.

> **Watch out.** Generated data is only as good as the generator, and generators fail silently. The first version of `issues_data.py` drew the "expected" and "actual" values of a bug report independently, and produced bodies like "Expected 100, got local time". Nothing crashed and no test failed; reading twenty rows found it. The fix (`VALUE_PAIRS`) is in the file with a comment. Read a sample of your data every time you change how it's made.

### Baselines: does this need a model at all?

Measure three baselines before training anything:

1. **Constant**: always predict the most common label. On a balanced four-class test set that is 0.25 accuracy, and any "model" near it has learned nothing.
2. **Rules**: the cheapest thing that could work. Here, keyword lists per label (`docs`: "documentation", "readme", "typo"…; `question`: "how", "why", "is there"…), title hits counting double. This is **production v0**, the process the model replaces, and the reference for non-inferiority.
3. **Zero-shot**: the base model with a prompt and no training.

Score the zero-shot model two ways. **Logit scoring** compares the model's next-token probabilities for the first token of each label and picks the highest; it always returns a valid label, so it measures what the model "knows". **Free generation** is what a client actually gets: greedy decoding, and the reply must parse as exactly one label. The difference between the two is **format compliance**, and for a 135M base model it is brutal: logit scoring gets 0.29–0.39, free generation produces sentences like "The issue is likely related to the file size limit in the…", which isn't a label.

> **Watch out.** The keyword lists must come from the label *definitions*, written before you read the test set. While building the reference, the first keyword list was extended after looking at which test issues it got wrong, and it scored several points higher. That is training on the test set by hand, and it makes the baseline (and therefore non-inferiority) meaningless. The lists in `issues_data.py` were rewritten from the definitions alone; the docstring says so. If you notice you've done this, say so in your write-up and fix it, as here.

If the rules baseline already clears your quality bar, stop and ship the rules: they are faster, explainable, and free to run. In the reference it gets 0.825 overall, very close to the 0.85 bar, but only 0.675 on the harder test set. That gap is the case for a model.

> **In production.** Keep the baseline running after the model ships. It's your fallback when the model endpoint is down, a sanity check for drift (if model and rules start disagreeing more often, something changed), and the honest answer to "what did the model buy us?"

## Build (70 min) — Capstone design

Work in your `ml-lab` repository on a branch called `capstone`. The reference lab lives in [`labs/week_24/`](../../../labs/week_24/); run it once to see the shape of each step, then do the same for your product.

### Step 1 — Write the product brief (15 min)

Create `capstone/BRIEF.md`. One page, these headings:

```markdown
# <Product name>

## Problem and users          <!-- who uses it, what decision it supports -->
## Cost of errors             <!-- false positive vs false negative vs no answer, in minutes or dollars -->
## Success metric and bar     <!-- the one number you'd put on a dashboard, and the bar -->
## Baseline / production v0   <!-- what happens today without the model -->
## Data                       <!-- train source, test source, who labels, licence -->
## Model and hardware         <!-- base model, method (LoRA, full fine-tune, classical), where it trains -->
## Deployment target          <!-- kind or AKS, CPU or GPU, latency and throughput targets -->
## Out of scope               <!-- at least three things you will not do this week -->
```

For the reference, the cost of errors drives the spec: "a wrong label costs a human about a minute to fix; a missing label costs nothing (the issue stays in the untriaged queue)". That sentence justifies gating on format compliance (an invalid answer is treated as "no label") and on minimum per-class recall (a class the model quietly never predicts would leave its team blind).

### Step 2 — Write the eval spec (15 min)

Copy the reference spec and change the numbers and datasets for your product:

```bash
mkdir -p capstone/spec
cp labs/week_24/spec/eval_spec.yaml capstone/spec/eval_spec.yaml
```

The reference spec in full:

```yaml
product: issue-triage-assistant
version: 1

datasets:
  train: generated (labs/week_24/issues_data.py), decontaminated against both test sets
  test_a: labs/week_21/data/issue_triage_eval.jsonl   # 40 hand-written, easy wording
  test_b: labs/week_24/data/issue_triage_test_b.jsonl # 40 hand-written, harder wording

quality:
  accuracy: {min: 0.85}           # the keyword baseline scores ~0.82; we must beat it clearly
  macro_f1: {min: 0.85}
  min_class_recall: {min: 0.70}   # no label may be quietly sacrificed
  format_compliance: {min: 0.95}  # free generation must return exactly one valid label

regression:
  wikitext_ppl_ratio: {max: 1.25}  # tuned PPL / base PPL on a WikiText-2 slice
  mc_accuracy_drop: {max: 0.05}    # base MC accuracy - tuned MC accuracy

non_inferiority:
  accuracy: {direction: higher, tolerance: 0.025}
  macro_f1: {direction: higher, tolerance: 0.025}

packaging:
  max_file_mib: 150
  max_accuracy_drop_vs_hf: 0.025  # quantized GGUF vs the merged Hugging Face model

serving:
  accuracy: {min: 0.85}
  format_compliance: {min: 0.95}
  p95_latency_ms: {max: 1500}     # one label = prefill + ~2 tokens, so this is ~TTFT
  error_rate: {max: 0.0}
```

Every bound is checked by one function, `evals.check(report, spec, sections)`, and a command-line interface (CLI) that CI calls ([`evals.py`](../../../labs/week_24/evals.py)). A metric missing from the report fails, because `NaN >= 0.85` is false: a gate must never pass because someone forgot to compute something.

**Macro-F1** averages the F1 score of each class with equal weight, so a class with few examples counts as much as a common one; with a balanced test set it tracks accuracy closely, but it diverges as soon as your real label mix is skewed. If your product's classes are imbalanced, prefer macro-F1 and per-class recall over accuracy as the headline.

### Step 3 — Run the reference design script (10 min)

```bash
uv run python labs/week_24/day_116_capstone_design.py    # about 1 minute
```

It prints the spec, then the data card:

```text
 "train": {"n": 600, "labels": {"bug": 150, "question": 150, "docs": 150, "feature": 150}, "sha256": "aa369b61…"},
 "val":   {"n": 120, "labels": {"docs": 30, "question": 30, "feature": 30, "bug": 30}, "sha256": "de66005f…"},
 "test":  {"test_a": {"n": 40, …}, "test_b": {"n": 40, …}},
 "dropped_for_contamination": 0,
 "max_train_test_4gram_overlap": 0.25
```

No generated row shares more than a quarter of its 4-grams with any test row, so nothing was dropped. Then three sample rows, then the baselines:

| Baseline | Accuracy (95% CI) | test_a | test_b | Macro-F1 | Min recall | Format |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| constant `bug` | 0.250 (0.16–0.35) | 0.250 | 0.250 | 0.100 | 0.000 | 1.000 |
| keyword rules | 0.825 (0.74–0.90) | 0.975 | 0.675 | 0.833 | 0.750 | 1.000 |
| zero-shot, Week 21 prompt | 0.388 (0.29–0.49) | 0.450 | 0.325 | 0.327 | 0.050 | 0.000 |
| zero-shot, capstone prompt | 0.287 (0.19–0.39) | 0.300 | 0.275 | 0.168 | 0.000 | 0.000 |

```text
zero-shot free generation, first test item: ['The issue is likely related to the file size limit in the']
```

Finally the gate runs on each baseline. All three fail; the keyword rules fail only on accuracy (0.825 < 0.85) and macro-F1 (0.833 < 0.85):

```text
### Gate on keyword rules: FAIL
| quality | accuracy          | 0.825 | >= 0.85 | **FAIL** |
| quality | macro_f1          | 0.833 | >= 0.85 | **FAIL** |
| quality | min_class_recall  | 0.75  | >= 0.7  | pass |
| quality | format_compliance | 1     | >= 0.95 | pass |

zero-shot minus keyword accuracy: -0.537 (95% CI -0.650 to -0.413)
spec sha256: 8f59139c673f38f9
```

**What just happened?** The script built 720 unique generated issues, checked them against the 80 hand-written test issues, split them 600/120 with every label balanced, and measured three baselines on the test set. The keyword rules are almost good enough overall but collapse on the harder test set B (0.975 → 0.675), which is the distribution shift the model has to handle. The base model zero-shot is far worse than keywords, and with free generation it never produces a bare label at all. The paired bootstrap says the zero-shot model is 41–65 points worse than the rules, an interval that excludes zero by a mile. The script wrote `output/capstone/baselines.json`, `production_report.json` (the keyword rules as "production v0") and `spec_snapshot.yaml`, the spec as it stood before training.

Two details in the zero-shot rows are worth a second look. The Week 21 prompt, which defines each label in a sentence, beats the capstone's one-line prompt (0.388 vs 0.287): definitions help an untrained model. Tomorrow's fine-tune uses the *short* prompt anyway, because after training the model doesn't need the definitions, and every prompt token is prefill you pay for on every request (Day 120 measures 68 prompt tokens per request). The prompt is now part of the contract between training and serving: change it and you must retrain.

### Step 4 — Read your data (10 min)

Open `labs/week_24/output/capstone/data/train.jsonl` and read twenty rows from different labels. Then read ten rows of each test set. For each, write one line in your journal: is the label right? Is it ambiguous? Could the keyword rules get it?

```bash
uv run python - <<'EOF'
import json, random
rows = [json.loads(l) for l in open("labs/week_24/output/capstone/data/train.jsonl")]
for r in random.Random(1).sample(rows, 20):
    print(f"{r['label']:8s} | {r['title']} | {r['body']}")
EOF
```

You'll notice what the generator can't do: its bugs always contain a symptom word ("crashes", "hangs", "fails with"), its questions always start with a question word. Test set B is written to break that: "Totals in the CSV export differ from the dashboard" is a bug with no bug vocabulary. Predict now which test items tomorrow's model will get wrong, and check on Day 117.

### Step 5 — Do the same for your product (15 min)

Adapt the script (or write your own) so that it produces, for *your* data:

- the data card (counts, label balance, hashes, contamination check),
- the baseline table with confidence intervals and the per-test-set breakdown,
- the gate on each baseline, using your spec.

If a baseline passes your quality gate, you've learned something valuable: either the bar is too low or the product doesn't need a model. Revisit the brief before going on.

### Step 6 — Freeze the spec (5 min)

```bash
git add capstone/BRIEF.md capstone/spec/eval_spec.yaml
git commit -m "capstone: brief and eval spec (before training)"
git tag capstone-spec-v1
```

From now on, changing a threshold is allowed only in a pull request that says why, and the write-up on Day 120 must mention it. The reference also writes `spec_snapshot.yaml` next to its outputs; any later report can be checked against the spec's hash (`8f59139c673f38f9` for the reference).

### Acceptance criteria for today

- [ ] The brief fits on one page and lists at least three out-of-scope items.
- [ ] The spec has quality, regression, non-inferiority, packaging and serving sections, each with a comment saying why the bound is where it is.
- [ ] Test data is held out, hand-labelled (or labelled by someone other than the generator), and its size and confidence interval are written down.
- [ ] Contamination between training and test data has been checked and recorded.
- [ ] Constant, rules (or an equivalent cheap system) and zero-shot baselines are measured, and all fail the quality gate.
- [ ] The spec is committed and tagged before any training run.

## Reflect (15 min)

### Check your understanding

1. Your test set has 80 items. Model A scores 0.88, model B 0.84, measured on the same items. Can you say A is better? What would you compute?
2. Why does the reference validation set (generated) give a misleading picture of the model's real accuracy, and what is it still good for?
3. The keyword rules score 0.975 on test set A and 0.675 on test set B. What does that tell you about test set A as an eval?
4. Why must a metric that is missing from the report fail the gate, rather than be skipped?
5. Logit scoring gives the zero-shot model 0.29 accuracy; free generation gives a format compliance of 0. Which number should the gate use, and why measure both?

<details>
<summary>Answers</summary>

1. Not from the two numbers: a 4-point gap is inside the ±7-point noise of each. Compute a paired bootstrap on the per-item correctness of A and B; if the 95% interval on the difference excludes zero, A is better on this distribution. Otherwise you need more items.
2. It comes from the same generator as the training data, so it shares its vocabulary and structure; a model that memorised the templates scores perfectly. It's still the right place to tune hyperparameters and check that training converged, because it doesn't touch the test set.
3. Test set A is too easy to discriminate between good systems: simple rules nearly ace it. Keep it (it catches gross breakage), but the evidence that a model generalises comes from test set B. When you grow the test set, add more items like B.
4. Because a gate that silently skips a missing metric passes when the evaluation broke, which is exactly when you most need it to fail. `NaN` compares false, so the reference fails closed.
5. The gate uses free generation for format compliance and accuracy as served, because that's what clients get. Logit scoring tells you whether the knowledge is there and only the output format is wrong, which is useful for deciding what to fix (train the format, or change the prompt).

</details>

### Journal prompt

In `ml-lab/journal/day-116.md`: paste your brief's "Cost of errors" section and your baseline table. Then answer: which single spec bound are you least sure about, and what evidence on Day 117 would make you change it? Write the prediction you made in Step 4 about which test items the model will get wrong.

### Study with NotebookLM

Create a **Final capstone** notebook. Add this session, your `BRIEF.md`, your `eval_spec.yaml` and your baseline table. Prompts:

- "Act as a skeptical reviewer of my eval spec. For each bound, ask me why it's there and what would happen if it were 10% looser."
- "Given my test-set size, which differences between models can I and can't I detect? Show the arithmetic."
- "List the ways my training data could leak into my test data that an n-gram overlap check would miss."

## Stretch goals (optional)

- Add a third, small **adversarial** test set of ten issues written to fool the keyword rules (bug reports without bug words, questions without question marks). Report it separately; don't fold it into the gate yet.
- Replace the n-gram contamination check with embedding similarity (Day 76): embed every training and test row and report the nearest training neighbour of each test item. Do the two methods flag the same rows?
- Compute the test-set size you would need to detect a 3-point improvement with a paired bootstrap, by simulation: sample per-item correctness for two systems with a given agreement rate, and find the smallest *n* whose interval excludes zero 80% of the time.

## Further reading

- E. Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024): standard errors, clustered errors and paired differences for LLM evals.
- H. Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/): a practitioner's account of building evals before and around an LLM product.
- M. Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): Rule #1 ("Don't be afraid to launch a product without machine learning") and the heuristics-first advice.
- D. Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NeurIPS 2015): why the model is the smallest box in the diagram.

## New terms

eval spec, catastrophic forgetting, distribution shift, contamination check (n-gram overlap), production v0, logit scoring, format compliance, macro-F1, paired bootstrap, data card
