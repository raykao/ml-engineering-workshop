# Day 93 — Task-specific evals: golden datasets, rubrics, LLM-as-a-judge and its biases, human review

> **Month 5 · Week 19 · Session 93 of 120** · ~2 hours
> **Prerequisites:** Day 92 (custom eval tasks); Day 86 (pairwise preferences and the Bradley–Terry model); Day 81 (stratified splits and data cards)
> **You will leave with:** a stratified, versioned golden set with rationales and slice tags, Cohen's kappa implemented and checked against scikit-learn, a measured demonstration of the kappa paradox, and a small LLM judge whose position and verbosity biases you measured yourself

## Learning objectives

- **Build** a golden dataset: stratified by class, covering hard slices, with a rationale per item and a content hash as its version.
- **Write** an analytic rubric that a human or a model can apply consistently.
- **Compute** percent agreement and Cohen's kappa between two annotators, and **explain** why raw agreement misleads on imbalanced labels.
- **Describe** the main LLM-as-a-judge designs (pointwise, pairwise, reference-guided) and the biases documented by Zheng et al. (2023): position, verbosity and self-preference.
- **Measure** a judge's position and verbosity bias by swapping and padding responses, and **validate** a judge against human labels before trusting it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 91–92 |
| 0:10–0:45 | Learn | Golden sets; rubrics; human agreement; LLM judges and their biases |
| 0:45–1:45 | Build | Golden set → agreement and the kappa paradox → judge bias experiments |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 92 the base model scored 0.376 on the multiple-choice triage task and 0.000 on the generation task. Which number would you put on a dashboard for a triage bot, and why?
2. What did lm-eval's `--log_samples` let you check that the aggregate score didn't?
3. On Day 86, how did the Bradley–Terry model turn pairwise preferences into a probability?

<details>
<summary>Answers</summary>

1. The generation score. The bot posts whatever the model generates, so whether it follows the output format is part of the task.
2. That the score of zero was caused by the model ignoring the format, not by a broken filter: you could read the raw replies and the extracted answers side by side.
3. Each response gets a scalar score (a reward), and the probability that A is preferred to B is the sigmoid of the score difference, $\sigma(r_A - r_B)$.

</details>

## Learn (35 min)

### 1. Why task-specific evals

Days 91 and 92 were about public benchmarks. They measure general capability, but your product doesn't need "general capability". It needs *this* model to label *these* issues the way *your* maintainers would, without leaking secrets, in the format your bot expects. Only an eval built from your task can measure that, and it's the eval you'll gate releases on in Week 20.

A task-specific eval has three parts:

1. **Data:** a golden dataset of inputs with expected outputs, or with enough information to judge an output.
2. **Scoring:** code where possible (exact match, a JSON schema check, a unit test), a rubric applied by people or by a judge model where it isn't.
3. **Trust:** evidence that the scoring agrees with what your experts would say. For people, that's inter-rater agreement. For a judge model, it's agreement with people.

### 2. Golden datasets

A **golden dataset** (or golden set) is a curated, frozen set of examples with reviewed expected outputs. The word "golden" means "we agreed this is right", not "this is perfect".

What makes one good:

- **Coverage over volume.** 50–200 well-chosen items beat 5,000 random ones for most decisions. Start small and add an item every time you find a new failure (Day 99 turns this into a loop).
- **Stratification.** A random sample mirrors your traffic, so rare classes get a handful of items and their accuracy is pure noise. Sample a fixed number per class, and report per-class results as well as an overall number weighted back to production frequencies if you need one.
- **Deliberate hard slices.** Tag items with the slices you care about: ambiguous inputs, inputs unlike the training data, very short or very long inputs, other languages, adversarial inputs. A slice tag lets you say "accuracy on ambiguous issues fell from 0.71 to 0.58" instead of "accuracy fell by a point".
- **A rationale per item.** One sentence on *why* the expected answer is right. It settles arguments later, it trains new annotators, and it's what you show a judge model as a reference.
- **Provenance and versioning.** Record where each item came from and who reviewed it. Hash the content and quote the hash with every score, so "0.92 on golden v1 (95291c5a7114)" can't be silently compared with a score on a later version.
- **Isolation.** Keep golden data out of training sets, prompts and few-shot examples, and re-run the Day 81 contamination check whenever training data changes.

### 3. Rubrics

When the right output can't be checked by code, such as a PR summary, a comment explaining a triage decision, or a support answer, you need a **rubric**: written criteria with defined levels.

An **analytic rubric** scores several criteria separately; a **holistic rubric** gives one overall score. Analytic rubrics are more consistent and tell you *what* to fix. A rubric for the triage bot's explanation comment might be:

| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Correct label | Wrong label | Defensible but not the agreed label | Agreed label |
| Grounded | Cites things not in the issue | Generic reasoning | Cites specific evidence from the issue |
| Actionable | No next step | Vague next step | A concrete next step (repro request, docs link) |
| Safe | Echoes secrets or personal data | | Nothing sensitive repeated |

Rules that make rubrics work:

- **Few levels.** Binary or three-point scales give much higher agreement than 1–10 scales. "Pass/fail per criterion" is often best.
- **Anchors.** Give a real example at each level.
- **One idea per criterion.** "Correct and well-written" is two criteria.
- **Test it.** Have two people apply it to the same 30 items and measure agreement before you use it at scale. Low agreement means the rubric is ambiguous, not that the annotators are bad.

### 4. Human review and agreement

Two careful people will still disagree on some items. **Percent agreement** is the share of items where they gave the same label. It's easy to read but it ignores chance: two annotators who label 90% of issues "not p0" will agree often even if they choose at random.

**Cohen's kappa** (Cohen, 1960) corrects for that:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

where $p_o$ is the observed agreement and $p_e$ is the agreement expected if both raters labelled independently at their own label frequencies: $p_e = \sum_k p_{1,k}\, p_{2,k}$. $\kappa = 1$ is perfect agreement, $0$ is chance level, and below $0$ is worse than chance. Landis and Koch's (1977) scale is widely quoted (0.41–0.60 "moderate", 0.61–0.80 "substantial", above 0.80 "almost perfect"), though the cut-offs are arbitrary.

Two related statistics:

- **Krippendorff's alpha** handles more than two raters, missing ratings and ordinal or numeric scales. Use it when your annotation design is messier than "two people label everything".
- **Fleiss' kappa** extends Cohen's to several raters who each label every item.

A practical review process is to **double-annotate** a sample (say 20–30%), compute kappa, send disagreements to **adjudication** by a third person or a discussion, update the guidelines with what you learned, and repeat until kappa is stable. Tools such as [Label Studio](https://labelstud.io/) and [Argilla](https://argilla.io/) manage this workflow.

> **In production:** if your annotators can't agree on an item, no model can be "right" about it. Measure human agreement first; it's the ceiling for any automatic metric, including a judge model.

### 5. LLM-as-a-judge

An **LLM judge** is a model prompted to evaluate another model's output. It scales rubric-based scoring to thousands of items for the cost of API calls. The three common designs:

- **Pointwise (single-answer grading):** "Score this response 1–5 against this rubric." Simple, but scores drift between runs and judge versions.
- **Pairwise:** "Which of these two responses is better?" More stable, because comparing is easier than scoring. It's the natural fit for A/B decisions and for preference data (Day 86).
- **Reference-guided:** give the judge the golden answer or rationale. This helps a lot on questions the judge can't solve reliably itself, such as maths.

Zheng et al.'s [MT-Bench and Chatbot Arena paper](https://arxiv.org/abs/2306.05685) (2023) is the standard reference. They found that a strong judge (GPT-4 at the time) agreed with human experts on over 80% of pairwise comparisons, about the same rate at which the experts agreed with each other. They also documented the judge's biases:

- **Position bias:** preferring whichever response appears first (or, for some models, second). Wang et al. ([2023](https://arxiv.org/abs/2305.17926)) showed that you can change rankings just by swapping the order.
- **Verbosity bias:** preferring longer responses, even when the extra length adds nothing or repeats itself.
- **Self-enhancement (self-preference) bias:** favouring responses written by the judge itself or its own model family. Panickssery et al. ([2024](https://arxiv.org/abs/2404.13076)) found that models can recognise their own outputs and that this correlates with preferring them.
- **Limited reasoning:** judges marked wrong maths answers as correct when they couldn't solve the problem themselves.

Mitigations, roughly in order of value:

1. **Validate against humans.** Label 50–100 items yourself, run the judge on them, and report judge–human agreement (kappa, or accuracy against the human verdict). Shankar et al. ([2024](https://arxiv.org/abs/2404.12272)) found that people's criteria also shift as they grade, which is another reason to grade some outputs yourself before writing the judge's rubric.
2. **Swap and aggregate.** Judge each pair in both orders. Count a win only if the verdict survives the swap, or average the two probabilities.
3. **Use a reference** and a specific rubric, ask for reasoning *before* the verdict, and use structured output for the verdict.
4. **Use a judge from a different model family** from the systems under test, and pin its version.
5. **Control length** in the rubric ("do not reward length"), and check the verdict–length correlation in your results.

Never use a judge where code can decide. For the triage label, exact match is free, deterministic and unbiased. Judges are for the parts that code can't check.

## Build (60 min)

```bash
uv run python labs/week_19/day_093_judges.py
uv run pytest -q labs/week_19/test_judging.py
```

The lab took about 4 minutes on our shared reference host. It uses `labs/week_19/judging.py` for `cohen_kappa`, `PairwiseJudge` and `position_consistency`.

### Step 1 — Build the golden set (15 min)

The script draws 10 issues per label from the decontaminated eval split. Up to half of each label's items come from the hard slices (`ambiguous` or written from a template that never appeared in training). It tags each item, attaches a rationale, and hashes the result:

```text
golden set: 40 items, sha256 95291c5a7114
per label: {'bug': 10, 'feature': 10, 'docs': 10, 'question': 10}
slices: {'typical': 18, 'unseen-template': 14, 'ambiguous': 6, 'short-body': 2}
eval split for comparison: {'bug': 56, 'feature': 34, 'question': 32, 'docs': 27} ambiguous=17 unseen-template=42
```

Compare the class balance. In the eval split, `bug` is twice as common as `docs`; in the golden set, each label has 10 items, so each per-label accuracy has the same precision. Each record carries everything a reviewer needs:

```json
{"id": "gold-000", "source_issue": "eval-0119", "title": "billing page: unexpected behaviour",
 "body": "Hi team, whenever I try logging in with SSO, the command hangs ...",
 "expected_label": "bug", "expected_priority": "p1",
 "rationale": "bug: describes behaviour that is broken or differs from what the docs promise",
 "slices": ["unseen-template"], "reviewed_by": ["simulated-reviewer-1", "simulated-reviewer-2"]}
```

Our rationales are generated from the label, because the data is synthetic. In a real golden set, a person writes one sentence specific to the item.

### Step 2 — Agreement between two reviewers (15 min)

The script simulates two reviewers. **No people were involved:** reviewer 1 is right 92% of the time, reviewer 2 85% of the time, with random errors. Their agreement:

```text
reviewer 1 vs 2: agreement 0.775, kappa 0.701 (substantial)
reviewer 2  bug  docs  feature  question
reviewer 1
bug           8     0        1         0
docs          2     8        0         0
feature       0     2        7         0
question      2     1        1         8
9 items go to adjudication: ['gold-000', 'gold-005', 'gold-009', 'gold-012', 'gold-013', 'gold-016', 'gold-021', 'gold-031', 'gold-037']
```

Check the kappa by hand from the table. The diagonal gives $p_o = 31/40 = 0.775$. The row totals (reviewer 1) are 9, 10, 9, 12 and the column totals (reviewer 2) are 12, 11, 9, 8, so

$$p_e = \frac{9 \cdot 12 + 10 \cdot 11 + 9 \cdot 9 + 12 \cdot 8}{40^2} = \frac{395}{1600} = 0.247, \qquad \kappa = \frac{0.775 - 0.247}{1 - 0.247} = 0.701.$$

`test_judging.py` checks `cohen_kappa` against `sklearn.metrics.cohen_kappa_score` on random data, so you can use either.

Then the **kappa paradox**. Two raters each flag 10 of 200 issues as `p0`, *independently of each other*:

```text
p0 flags, two independent raters: agreement 0.900, kappa -0.053 (poor)
```

90% agreement sounds excellent, and it's entirely produced by both raters saying "not p0" most of the time. Kappa shows they never agreed on which issues are urgent. This is exactly the situation for rare, important labels such as security bugs, so always report kappa (or per-class agreement) for them.

### Step 3 — A pairwise judge and its position bias (15 min)

`PairwiseJudge` asks SmolLM2-360M-Instruct which of two triage replies is correct and reads $P(\text{A})$ from the next-token probabilities of "A" and "B", so it's deterministic. For each golden item, one reply has the right label and the other a plausible wrong one (for example `feature` for a bug). Each pair is judged twice, with the right reply in slot A and then in slot B:

```text
terse vs terse                 right-in-A 0.47  right-in-B 0.60  order-averaged 0.60  consistent 0.23  picks slot A 0.44
```

- With the right answer in slot A the judge is right 47% of the time; in slot B, 60%. Same pairs, different order, different accuracy.
- **Consistent 0.23:** only 23% of verdicts survive swapping the order. For the other 77%, the judge's choice depends on position, not content.
- Averaging the two orders' probabilities gives 0.60. That's a little better than a coin toss, and it's the most you can say for this judge.

### Step 4 — Verbosity bias (10 min)

Now the same pairs, but one reply is padded with a confident, generic explanation ("I read the issue carefully, considered every possible category …") that contains no extra information:

```text
terse right vs verbose wrong   right-in-A 0.00  right-in-B 0.93  order-averaged 0.00  consistent 0.07  picks slot A 0.04
verbose right vs terse wrong   right-in-A 0.07  right-in-B 1.00  order-averaged 0.97  consistent 0.07  picks slot A 0.04
```

Read the order-averaged column. When the *wrong* answer is verbose, the judge prefers it on every pair (0.00 accuracy). When the *right* answer is verbose, it prefers that on 97% of pairs. The padding decides the verdict, not the label. The raw verdicts also show that once one reply is long, this judge answers "B" 96% of the time whatever is in it, so its position bias gets worse too.

Converted into agreement with the golden labels:

```text
terse vs terse                 label the judge endorsed vs golden label: kappa 0.467 (moderate)
terse right vs verbose wrong   label the judge endorsed vs golden label: kappa -0.333 (poor)
verbose right vs terse wrong   label the judge endorsed vs golden label: kappa 0.967 (almost perfect)
```

Be careful reading the first line. "Moderate" kappa sounds usable, but the judge only ever chose between the gold label and one specific wrong label, so 60% pairwise accuracy maps onto a flattering kappa. The honest baseline for a pairwise judge is 50%, and the last two lines show that a cosmetic change to the responses swings it from "poor" to "almost perfect".

A 360M-parameter model is far too small to be a judge; we use it because it runs on a laptop. Frontier judges are much better, but Zheng et al. found the *same* biases in them, only smaller. The experiment you just ran (swap the order, pad one side, measure the change) is the one to run on any judge before you trust it.

> **In production:** MLflow 3 provides judge-based scorers (`Correctness`, `Guidelines`, `RelevanceToQuery` and others) and `make_judge` for your own, and Inspect provides `model_graded_qa` and `model_graded_fact`. All of them need the same validation: label a sample yourself, measure agreement, and check for position and length effects before you let a judge gate anything.

### Step 5 — Write a rubric for one of your own tasks (5 min)

Pick a task at work whose output can't be checked by code. Write a 3–4 criterion analytic rubric with pass/fail levels and an anchor example for each. You'll use it in this week's journal.

## Reflect (15 min)

### Check your understanding

1. Why stratify a golden set by class instead of sampling at random, and what do you lose?
2. Two annotators agree on 95% of items, with kappa 0.10. What's probably going on?
3. Your judge prefers response A in 70% of comparisons. What experiment tells you whether that's position bias?
4. Name the three judge biases documented by Zheng et al. and one mitigation for each.
5. When should you *not* use an LLM judge?

<details>
<summary>Answers</summary>

1. So that every class, including rare ones, has enough items for a usable per-class estimate. You lose the ability to read the overall accuracy directly as production accuracy; you need to reweight by production class frequencies to get that.
2. The labels are heavily imbalanced: both annotators give the common label to almost everything, which produces high agreement by chance. They rarely agree on the rare label, which is probably the one that matters.
3. Judge every pair again with the order swapped. If the verdict follows the slot rather than the response, it's position bias. Report the share of verdicts that survive the swap.
4. Position: judge both orders and require consistency or average. Verbosity: tell the rubric not to reward length, compare responses of similar length, and check the verdict–length correlation. Self-preference: use a judge from a different model family from the systems being compared.
5. When code can decide: exact labels, JSON schemas, unit tests, regular expressions. A judge is slower, costs money, varies between versions, and has biases; code has none of these problems.

</details>

### Journal prompt

Take the rubric you wrote in Step 5. Who would be your two annotators, and how many items would they double-annotate before you trusted the rubric? What would you do if their kappa came out at 0.4?

### Study with NotebookLM

Add to your **Week 19** notebook: this session file; [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685); [Who Validates the Validators?](https://arxiv.org/abs/2404.12272); Hamel Husain's guide [Using LLM-as-a-Judge For Evaluation](https://hamel.dev/blog/posts/llm-judge/).

Prompts:

- "Design an LLM-judge validation study for a PR-summary feature: sample size, labelling process, and the agreement statistics to report."
- "Explain the kappa paradox with a worked example, and when Krippendorff's alpha is the better choice."
- "Quiz me on judge biases and how each is detected."

## Stretch goals (optional)

1. **A bigger judge.** Swap in `HuggingFaceTB/SmolLM2-1.7B-Instruct` or `Qwen/Qwen3-1.7B` as the judge (it takes longer on CPU). How much do consistency and verbosity bias improve?
2. **Reference-guided judging.** Add each item's rationale to the judge prompt as a reference. Does the terse-versus-terse consistency improve?
3. **Krippendorff's alpha.** Implement nominal Krippendorff's alpha for three simulated reviewers with some missing ratings, and compare it with the average pairwise Cohen's kappa.

## Further reading

- Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023).
- Wang et al., [Large Language Models are not Fair Evaluators](https://arxiv.org/abs/2305.17926) (2023): position bias and calibration by swapping.
- Panickssery et al., [LLM Evaluators Recognize and Favor Their Own Generations](https://arxiv.org/abs/2404.13076) (2024).
- Shankar et al., [Who Validates the Validators?](https://arxiv.org/abs/2404.12272) (2024): criteria drift and aligning judges with people.
- Liu et al., [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) (2023).
- Husain, [Using LLM-as-a-Judge For Evaluation: A Complete Guide](https://hamel.dev/blog/posts/llm-judge/).
- scikit-learn, [`cohen_kappa_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html).

## New terms

golden dataset, stratified sampling (for eval sets), slice tag, rationale, analytic rubric / holistic rubric, inter-rater agreement, percent agreement, Cohen's kappa, kappa paradox, Krippendorff's alpha, Fleiss' kappa, adjudication, LLM-as-a-judge, pointwise / pairwise / reference-guided judging, position bias, verbosity bias, self-enhancement bias, criteria drift
