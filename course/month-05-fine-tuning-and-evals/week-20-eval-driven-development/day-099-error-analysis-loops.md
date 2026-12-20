# Day 99 — Error-analysis loops: slice, label, fix data, retrain

> **Month 5 · Week 20 · Session 99 of 120** · ~2 hours
> **Prerequisites:** Day 96 (the eval harness and v1's results); Day 97 (gates); Day 98 (feedback corrections); Day 82 (synthetic data); Day 84 (LoRA fine-tuning)
> **You will leave with:** one full turn of the error-analysis loop on the triage model: v1's failures sliced and coded, 35 label errors found in the training data and sent to review, a retrained triage-v2 that improves test accuracy from 0.783 to 0.954, a written waiver for the one slice it made worse, and a smaller fix that looked like a win on eval and wasn't one on test

## Learning objectives

- **Run** an error-analysis loop: slice the results, read the failures, code them, count the codes, form a hypothesis, fix, retrain, re-gate.
- **Use** per-label precision and recall, not only accuracy, to explain what a model is doing wrong.
- **Find** likely label errors in training data with cross-validated predictions (simplified confident learning) and **route** them to human review rather than relabelling automatically.
- **Attribute** an improvement honestly: name the confounds, and **confirm** on a split you didn't use to choose the fix.
- **Decide** what to do when a better model fails one slice, and record the decision as a waiver with a reason and a follow-up.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 82, 96 and 98 |
| 0:10–0:45 | Learn | The loop; reading errors; where errors come from; label noise; attributing fixes; selection on eval |
| 0:45–1:35 | Build | Slice → code → find label noise → retrain (two variants) → gate → waiver → confirm on test |
| 1:35–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Day 96's slice table said v1 gets 0.406 on questions and 1.000 on feature requests. Is v1 good at feature requests?
2. Day 82's generator injects label noise into the training split on purpose. Name two ways real issue labels get noisy.
3. Day 98 produced 13 maintainer corrections. Why can't you just add them to the eval set and carry on?

<details>
<summary>Answers</summary>

1. You can't tell from recall alone. A model that labels everything "feature" also gets 1.000 on feature requests. You need precision too: of the issues v1 calls "feature", how many are feature requests? (Today: 0.548.)
2. Any two of: the reporter picks the wrong template (a question filed as a bug report), a maintainer labels in a hurry or applies the label they're about to work on, labels drift as definitions change ("is a confusing error message a bug or docs?"), bots apply labels by keyword, an issue changes nature during the discussion and the label isn't updated.
3. They're not a random sample: maintainers correct mostly when the bot is wrong (Day 98's selection bias), so they'd skew the eval set towards hard cases without you knowing by how much. They might also be near-duplicates of training issues (contamination, Day 81). They're very valuable, but as a separate, labelled slice, deduplicated against train, not mixed silently into the main set.

</details>

## Learn (35 min)

### 1. The loop

An eval tells you how good a model is. Error analysis tells you what to do next. The loop is:

```text
   ┌──► slice ──► read failures ──► code them ──► count ──► hypothesis ──┐
   │                                                                     ▼
 confirm on test ◄── gate vs current release ◄── retrain ◄── fix (data first)
```

Each step has a trap:

- **Slice**: aggregate accuracy hides everything. A model at 0.765 can be at 1.0 on one class and 0.4 on another.
- **Read**: people skip this step. Dashboards don't tell you *why* an issue was misclassified; reading 35 issues does.
- **Code and count**: a vivid example isn't a frequency. Write a short code per failure, then count.
- **Hypothesis**: a pattern you found in the errors is a claim about the whole population. Test it on all items, including the ones the model got right.
- **Fix**: data is usually the cheapest and most effective lever for a fine-tuned model. Change one thing at a time when you can afford to.
- **Confirm**: you chose the fix by looking at the eval set, so the eval set is now biased in its favour. Confirm on data you haven't looked at.

Practitioners who build LLM products say the same thing in different words: most of the improvement comes from looking at the data, and the tools only help you look faster. Hamel Husain's [field guide](https://hamel.dev/blog/posts/field-guide/) is a good summary.

### 2. Slicing and reading

Start with three tables from the harness results:

- **Accuracy by slice**: where the model fails. The harness tags every item with its label, template (seen/unseen in training), body length and ambiguity.
- **Confusion matrix**: which label it gives instead.
- **Per-label precision and recall**: **recall** of a label is the share of issues with that label that the model gets right; **precision** is the share of the model's predictions of that label that are right. A model that over-predicts one label has high recall and low precision on it, and low recall on the labels it steals from.

Then read the failures. With 35 errors, read all of them. With 3,000, read a random 100 and then more from the biggest slices. For each one, write a short description of what went wrong in your own words (**open coding**). When you have 20 or 30, group similar descriptions into categories (**axial coding**: "question phrased like a feature request", "docs issue with bug-report filler", "unseen phrasing"), then count each category. The result is a **failure taxonomy**, ranked by frequency. It tells you what to fix first.

A category found by reading errors is a hypothesis. Today's example: several misclassified docs issues end with sentences reporters add to bug reports ("It happens roughly 1 in 86 times", "We pinned the version to v4.1.8 for now"). Is the filler causing errors, or do most docs issues have it? Check every docs issue, not just the errors: if accuracy is much lower with filler than without, the pattern is real (and worth a permanent slice in the harness).

### 3. Where errors come from

For a fine-tuned classifier, an error usually has one of five causes:

| Cause | Symptom | Fix |
| --- | --- | --- |
| **Label noise in training data** | The model learnt a wrong mapping that's in the data | Find and fix the labels (section 4) |
| **Coverage** | Fails on phrasings, topics or languages the training data lacks (unseen templates) | Add diverse examples: real ones, or paraphrases (Day 82) |
| **Priors** | Over-predicts the most common or most "attractive" label | Rebalance, or add contrastive examples for the confused pair |
| **Capacity or training** | Underfits even on training data | More steps, higher rank, bigger base model (Days 83–84) |
| **The eval itself** | The gold label is wrong, or the task definition is ambiguous | Fix the eval label, write the labelling guideline down |

Don't skip the last row. Northcutt, Athalye and Mueller [estimated](https://arxiv.org/abs/2103.14749) an average of at least 3.3% label errors in the *test* sets of ten widely used benchmarks (at least 6% of the ImageNet validation set). When you read an "error", ask whether the model or the label is wrong. Correcting eval labels changes the yardstick, so do it in a reviewed commit and recompute the baseline's score too; the harness's dataset hash (Day 96) makes this visible.

### 4. Finding label noise with cross-validated predictions

You can't read 10,000 training rows. You can let a model point at the suspicious ones:

1. Split the training data into k folds. Train a cheap classifier (TF-IDF and logistic regression is enough) on k − 1 folds and predict the held-out fold. Rotate until every row has an **out-of-fold** prediction, a prediction from a model that never saw that row.
2. A row whose given label disagrees with its out-of-fold prediction is a candidate label error. **Confident learning** ([Northcutt, Jiang and Chuang, 2021](https://arxiv.org/abs/1911.00068)) sharpens this: per class, compute the average predicted probability for rows given that label (its **self-confidence** threshold). A row is "confidently" another class only if that class's probability is above its threshold. The [cleanlab](https://github.com/cleanlab/cleanlab) library implements the full method.
3. Sort the candidates by how little the model believes the given label, and send them to a **review queue**: a person reads each one and keeps or changes the label.

Why not relabel automatically? Because the classifier has its own biases, and relabelling to its predictions teaches your model the classifier's mistakes. In the benchmark study above, only 51% of the flagged candidates turned out to be real errors when people checked them. Today's synthetic data is kinder (every flagged row is a real error), so don't take today's queue precision as typical.

### 5. Fixing data, and attributing the improvement

Typical data fixes: relabel (from the review queue), add coverage (collect or generate examples of the failing slice, then filter them as on Day 82), rebalance, add contrastive pairs for confused labels, remove near-duplicates (Day 81).

When you retrain, you'll want to say *why* the new model is better. That's only possible if you changed one thing. Today's main fix changes four things at once: reviewed labels, more rows (723 instead of 320), more steps (90 instead of 30) and so more compute. If v2 is better, you can say "the data fix worked", but not which part of it. Separating them is an **ablation**: train variants that each change one thing. Today's lab runs one ablation (labels only) and the stretch goals suggest more. In practice you often accept the confound when training is cheap and the goal is a better model rather than an explanation, but say so in the run notes.

### 6. Selection on the eval set

Every time you look at eval errors, choose a fix and keep it because eval accuracy went up, you fit the eval set a little. Do it 20 times and the eval set rewards changes that happen to suit its 149 items. This is **adaptive overfitting** (or selection on the eval set). The defences:

- Keep a **test split** nobody reads errors from, and use it only to confirm a decision you've already made. Today's lab does that.
- Refresh the eval set from new data (Day 98's random audit) so it doesn't go stale.
- Prefer fixes that make sense for a reason you can state ("the training labels were wrong") over fixes that just moved the number.

### 7. When the better model fails a slice

Gates (Day 96) block a candidate that significantly harms any slice. Sometimes the slice got "worse" for a good reason: v1's perfect feature recall came from calling 62 of 149 issues "feature". A model that stops doing that loses recall on feature requests and gains precision everywhere else. The gate can't tell an over-predicting baseline from a real regression. A person can.

The decision is a **waiver**: a named exception to one check, with a reason and a follow-up, recorded in the gate report. Good waivers are specific (one slice, one release), justified with numbers, owned by a person and come with a follow-up that would make them unnecessary. Bad waivers are permanent, vague or added to make a red build green. The harness enforces two rules: only slice checks can be waived (not the overall accuracy check or the must-pass floors), and a waiver for a slice that isn't failing is an error, so waivers can't quietly outlive their reason.

### 8. Closing the loop with production

Day 98's corrections and random audits are the best source of new data: real issues, real phrasings, labelled. Route them deliberately:

- **Into the eval set** as a separate, labelled slice ("production, corrected"), deduplicated and contamination-checked against train. Random-audit items can join the main eval set because they're a random sample.
- **Into training** only after they're out of every eval split. An issue can't be in both.
- **Back to the labelling guideline** when a correction shows the definition is unclear.

That's the **data flywheel**: production finds failures, error analysis explains them, data fixes them, gates check the fix and production finds the next ones.

## Build (50 min)

The lab is `labs/week_20/day_099_error_analysis.py`. It needs Day 96's results for v1 (`labs/week_20/output/results/triage-v1.json`). Run the full loop first; it takes about 13 minutes on the reference host, 10 of them training triage-v2. Read the Learn sections or the code while it trains.

```bash
uv run python labs/week_20/day_099_error_analysis.py                       # ~13 min (10 training)
uv run python labs/week_20/day_099_error_analysis.py --variant labels-only # ~6 min (3.5 training)
```

Reruns skip training (the adapters are saved under `labs/week_17/output/adapters/`) and take about 35 seconds, mostly cached predictions.

### Step 1 — Slice

```text
triage-v1@3fd88f6f           acc 0.765 [0.691, 0.826]  valid_label 1.000  terse 1.000  no_pii 1.000
                     mean  size
slices
ambiguous        1.000000    17
body=long        0.787234    94
body=short       0.727273    55
label=bug        0.892857    56
label=docs       0.629630    27
label=feature    1.000000    34
label=question   0.406250    32
template=seen    0.822430   107
template=unseen  0.619048    42

pred      bug  docs  feature  question
label
bug        50     0        6         0
docs        7    17        3         0
feature     0     0       34         0
question    0     0       19        13

          support  predicted  recall  precision
label
bug            56         57   0.893      0.877
feature        34         62   1.000      0.548
docs           27         17   0.630      1.000
question       32         13   0.406      1.000
```

Read the last table row by row. v1 predicts "feature" 62 times for 34 feature requests; 28 of those 62 are wrong (precision 0.548). Its perfect recall on feature requests is a side effect. "Question" and "docs" have perfect precision and poor recall: v1 says "question" rarely, and is right when it does. The model has a strong prior towards "feature" and "bug".

### Step 2 — Code the failures

The lab prints the errors grouped by confusion, with two codes the reference reading suggested: did the issue use a phrasing (template) held out of training, and does its body contain bug-report filler?

```text
                      n  unseen_template  bug_like_filler
confusion
question -> feature  19                9               11
docs -> bug           7                1                5
bug -> feature        6                6                3
docs -> feature       3                0                3

[bug -> feature] 'webhook handler: unexpected behaviour'
    ...' fork. Version v1.12.6 on Windows 11.\n\nWe pinned the version to v1.11.2 for now. Thanks for the great project!'
[docs -> bug] "Troubleshooting guide doesn't mention Helm chart"
    ...'irst noticed it on Thursday. We pinned the version to v4.1.8 for now. Reported by @lee-k in our internal chat.'
[question -> feature] 'Best practice to deploy the chart to multiple namespaces?'
    ...'ultiple namespaces? Looking for guidance before we roll this out.\n\nWe run 176 replicas behind a load balancer.'
[docs -> feature] 'Missing documentation for dashboard settings'
    ...'s not explain how the dashboard is configured. Please document the options.\n\nIt happens roughly 1 in 86 times.'
docs issues without bug-like filler: accuracy 0.818 (n=11)
docs issues with bug-like filler: accuracy 0.500 (n=16)
```

Four codes cover all 35 errors. The biggest, question → feature (19), splits into 9 unseen phrasings and 10 seen ones, so it's not only a coverage problem: v1 calls even familiar questions feature requests. All 6 bug → feature errors are the unseen bug template. And the filler hypothesis survives the test on all docs issues: 0.500 with filler against 0.818 without (small groups, 16 and 11, so treat this as a lead, not a result).

Before you trust these codes, do the reading yourself. In a notebook, print every error's title and full body, write your own code for each and compare your taxonomy with the lab's. You'll likely find something the lab didn't count.

### Step 3 — Find label noise in the training data

```text
723 training rows after dedup; out-of-fold argmax disagrees with the given label on 35, confidently on 24
review queue: 35 rows; reviewer changed 35 labels, kept 0
label errors in train (hidden truth): 35; found by the queue: 35; the 'confident' rule alone would have found 24
changes: {('question', 'bug'): 7, ('docs', 'bug'): 6, ('feature', 'bug'): 4, ('docs', 'feature'): 4, ('bug', 'feature'): 4, ('question', 'feature'): 3}
                                                    title    label suggested reviewed
Error in notifications service after upgrading to v2.10.2  feature       bug      bug
          Error in Docker image after upgrading to v3.2.6  feature       bug      bug
         Error in config loader after upgrading to v1.5.9 question       bug      bug
     Error in release workflow after upgrading to v3.12.8     docs       bug      bug
                Regression: rate limiter broken in v3.6.8  feature       bug      bug
```

The TF-IDF classifier's out-of-fold predictions disagree with 35 of 723 labels. The "reviewer" here is the generator's hidden clean label, standing in for a maintainer who reads each issue; it changes all 35, and those are exactly the 35 errors the generator injected. The stricter confident-learning rule flags only 24 of them: on this data, plain disagreement has better recall and no loss of precision. On real data, expect the opposite trade-off and a queue in which many flagged rows are fine; that's why a person reviews it.

Look at the "Error in … after upgrading" rows labelled feature, question and docs. A noisy label teaches the model that "feature" is a plausible answer for a bug report, which is one reason v1 over-predicts it. The queue is written to `labs/week_20/output/label_fixes.jsonl` with the old label, the suggestion, the reviewed label and the confidence: in a real team that file is the reviewed change to the dataset, committed like code.

### Step 4 — Retrain: the small fix first

The lab prints the label mix of v1's training sample next to the eval split (bug 119, feature 87, question 68, docs 46 against 56, 34, 32 and 27). The proportions are similar, so priors from class balance alone don't explain the feature over-prediction.

The `labels-only` variant is the cleanest experiment: v1's exact 320 rows and 30 steps, with the reviewed labels. Only the labels change.

```text
triage-v2-labels-only: 320 rows, 30 steps x batch 8 = 0.75 epochs
triage-v1@3fd88f6f           acc 0.765 [0.691, 0.826]  valid_label 1.000  terse 1.000  no_pii 1.000
triage-v2-labels-only@e80020bb acc 0.805 [0.734, 0.861]  valid_label 0.953  terse 0.960  no_pii 1.000
gate on eval: FAIL
  blocked by: valid_label 0.953 (floor 0.99)

test split (217 items):
triage-v1@3fd88f6f           acc 0.783 [0.724, 0.833]  valid_label 1.000  terse 1.000  no_pii 1.000
triage-v2-labels-only@e80020bb acc 0.779 [0.719, 0.829]  valid_label 0.968  terse 0.977  no_pii 1.000
| accuracy | 0.783 | 0.779 | -0.005 [-0.041, +0.032] |
Only baseline right: 9; only candidate right: 8; exact McNemar p = 1.
```

On eval it looks like four points of progress. Two things say otherwise:

- **The floor.** Seven eval answers aren't labels at all. Six questions get "best practice" and one docs issue "contributing": with fewer steps on cleaner labels, the model hasn't firmly learnt that the answer is one of four words, and it copies words from the issue. The `valid_label` floor blocks it, as it should; Day 88's constrained decoding would hide the symptom, not the cause.
- **The test split.** On 217 issues nobody has looked at, the small fix changes nothing: −0.005 with a 95% interval of [−0.041, +0.032], and 9 against 8 discordant pairs. The four points on eval were within noise (the two eval intervals overlap almost entirely), and you'd only have found that out by confirming on test.

Fixing 35 labels in 723 rows matters less, on its own, than the noise in a 30-step CPU fine-tune. That's an honest result, and the kind error analysis often produces.

### Step 5 — Retrain: the full fix

The default variant trains triage-v2 on all 723 deduplicated rows with reviewed labels, for one epoch (90 steps):

```text
triage-v2: 723 rows, 90 steps x batch 8 = 1.00 epochs
train summary: {'n_train_examples': 723, 'train_seconds': 582.0}
triage-v1@3fd88f6f           acc 0.765 [0.691, 0.826]  valid_label 1.000  terse 1.000  no_pii 1.000
triage-v2@c0cf7e35           acc 0.926 [0.873, 0.958]  valid_label 1.000  terse 1.000  no_pii 1.000
pred      bug  docs  feature  question
label
bug        56     0        0         0
docs        0    27        0         0
feature     1     0       23        10
question    0     0        0        32

              v1                                 v2
         support predicted recall precision support predicted recall precision
label
bug           56        57  0.893     0.877      56        57  1.000     0.982
feature       34        62  1.000     0.548      34        23  0.676     1.000
docs          27        17  0.630     1.000      27        27  1.000     1.000
question      32        13  0.406     1.000      32        42  1.000     0.762

v2's remaining errors by template: {'feat_heldout': 11}
```

Accuracy goes from 0.765 to 0.926, and every floor is at 1.000. Bugs, docs and questions are now all correct. The error pattern has flipped: v2 now calls 10 feature requests questions. All 11 remaining errors use the same unseen feature template ("Would love to …"), which reads like a question to a model that's never seen it. That's a coverage problem, the next loop's job.

Remember the confound from Learn section 5: this variant changes labels, rows and compute. The labels-only result suggests most of the gain comes from more data and more training, not the relabelling. The stretch goals include the ablation that would show it.

### Step 6 — The gate, and a waiver

```text
gate on eval: FAIL
  blocked by: slice label=feature (n=34): diff -0.324, CI [-0.471, -0.176], blocks below -0.10 if significant
```

The overall improvement is large and significant, but feature-request accuracy dropped by 32 points, which is significant too. The gate is right to stop and ask. Look at the per-label table again: v1's 1.000 on feature requests came with 0.548 precision, and v2's 0.676 comes with 1.000 precision. Every remaining error is one unseen phrasing. The triage owner decides that v2 ships and records why:

```text
waivers: {
  "label=feature": "v1's feature recall came from over-predicting feature (precision 0.55, v2 1.00); v2 misses the unseen 'Would love to ...' phrasing. Accepted by the triage owner; follow-up: add paraphrased feature requests to train"
}
gate on eval with waivers: PASS []
```

The release CLI from Day 97 makes the same decision. Evaluating both adapters takes about 20 seconds, because every prediction is already in the cache:

```bash
for m in triage-v1 triage-v2; do
  uv run python -m labs.week_20.release evaluate --model adapter:labs/week_17/output/adapters/$m --name $m
done
uv run python -m labs.week_20.release gate --baseline triage-v1 --candidate triage-v2; echo "exit $?"
uv run python -m labs.week_20.release gate --baseline triage-v1 --candidate triage-v2 \
  --waive "label=feature:v1 over-predicted feature (precision 0.55); follow-up adds paraphrases"; echo "exit $?"
```

```text
- ❌ slice label=feature (n=34): diff -0.324, CI [-0.471, -0.176], blocks below -0.10 if significant
exit 1
- ⚠️ slice label=feature (n=34): diff -0.324, CI [-0.471, -0.176], blocks below -0.10 if significant; WAIVED: v1 over-predicted feature (precision 0.55); follow-up adds paraphrases
exit 0
```

For anything that lives longer than one command, use `--waivers-file waivers.txt`: one `SLICE:REASON` per line, comments allowed, committed and reviewed like code. A CODEOWNERS entry for the file, with a ruleset that requires code-owner review (Day 19), makes the triage owner's approval mandatory. The release CLI exits with status 2 for a waiver without a reason, or for one on a slice that isn't failing: a stale waiver is a usage error, not a silent pass.

### Step 7 — Confirm on test

We chose triage-v2 by reading eval errors, so the decision is confirmed on the test split:

```text
## Eval gate: ✅ PASS

Candidate `triage-v2@c0cf7e35` vs baseline `triage-v1@3fd88f6f` on 217 items (eval set `807034edf438`).

| Metric | Baseline | Candidate | Diff (95% CI) |
| --- | --- | --- | --- |
| accuracy | 0.783 | 0.954 | +0.171 [+0.111, +0.235] |
| label=feature (n=47) | 1.000 | 0.787 | -0.213 [-0.340, -0.106] |
| label=question (n=45) | 0.400 | 1.000 | +0.600 [+0.467, +0.733] |
| template=seen (n=172) | 0.843 | 1.000 | +0.157 [+0.105, +0.215] |
| template=unseen (n=45) | 0.556 | 0.778 | +0.222 [+0.000, +0.444] |

Only baseline right: 10; only candidate right: 47; exact McNemar p = 7.51e-07.

- ⚠️ slice label=feature (n=47): diff -0.213, CI [-0.340, -0.106], blocks below -0.10 if significant; WAIVED: v1's feature recall came from ...
```

(Shortened; the full report is in `labs/week_20/output/gate-report-triage-v2-test.md`.) The improvement holds on fresh data: +17 points, 47 issues fixed against 10 broken. The feature slice fails in the same way, so the waiver is applied again and shows as ⚠️ rather than ✅. Seen templates are now perfect; unseen ones improve but stay at 0.778, so coverage is where the next loop starts.

**Try this:**

1. Turn the filler finding into a slice: in `harness.py`'s `item_slices`, add a `filler` tag when the body contains one of the lab's `FILLER` phrases, rerun Day 96 and this lab (cached, fast) and look for the new row in the gate report. Is the docs-with-filler slice still a problem for v2?
2. Write the waiver to a file and use `--waivers-file`. Then evaluate the labels-only adapter (`adapter:labs/week_17/output/adapters/triage-v2-labels-only`) with the release CLI and gate it with the same file. What happens, and why is that the right behaviour?
3. Plan loop two: Day 82's generator can paraphrase. Sketch which examples you'd add for the "Would love to …" feature requests, and how you'd make sure the new examples don't leak the held-out template into training (Day 81's contamination checks).

## Reflect (25 min)

### Check your understanding

1. v1 has recall 1.000 and precision 0.548 on "feature". Describe its behaviour in one sentence.
2. What's the difference between open coding and axial coding, and why count codes at all?
3. You find that most misclassified docs issues contain bug-report filler. What do you check before you act on it?
4. Why send confident-learning candidates to a review queue instead of relabelling them to the classifier's prediction?
5. The labels-only variant improved eval accuracy by four points. Why didn't you ship it? Give both reasons.
6. Name the confounds in the full triage-v2 result. How would you find out how much the relabelling contributed?
7. When is a waiver legitimate, and what stops waivers piling up?
8. Why did we confirm on the test split, and what would happen if you did this every week with the same test split?

<details>
<summary>Answers</summary>

1. It says "feature" far too often: it catches every feature request, but nearly half of its "feature" labels are wrong (mostly questions).
2. Open coding is writing a short free-text description of each failure; axial coding is grouping those descriptions into categories. Counting turns a pile of anecdotes into a ranked list, so you fix the most frequent failure rather than the most memorable one.
3. That the pattern holds across all docs issues, not just the errors: compare accuracy with and without filler (0.500 against 0.818 here), and check the group sizes before believing it (16 and 11 is small).
4. The classifier has its own errors. On real benchmarks, only about half the flagged candidates were real label errors. Relabelling to its predictions would replace one kind of noise with another and teach your model the classifier's biases.
5. It failed the `valid_label` floor (7 of 149 answers weren't labels), and the gain didn't hold on the test split (−0.005, interval [−0.041, +0.032]): the eval improvement was within noise.
6. Reviewed labels, more rows (723 against 320), more steps (90 against 30, so 1 epoch against 0.75) and therefore more compute. An ablation: train with all 723 rows and the original labels for 90 steps, and compare with v2. The difference is the relabelling's contribution (with its own interval).
7. When a person can explain with evidence why the slice result doesn't reflect a real harm (here, the baseline's score came from over-prediction), names themselves, and commits to a follow-up. The harness refuses waivers for slices that aren't failing, waivers live in a reviewed file and show in every report, and each one has a follow-up that would remove it.
8. Because the fix was chosen by reading eval errors, eval is biased in its favour. Reusing the same test split for every decision gradually makes it a second eval set (adaptive overfitting); refresh it from new labelled data, and keep a final hold-out you use rarely.

</details>

### Journal prompt

Think of a model or rule-based system you've worked on that got "better" after a change. How do you know the change caused the improvement, and that it would hold on data you hadn't looked at? What would an error-analysis loop have looked like there, and who would have done the reading?

### Study with NotebookLM

Add this session, [Confident Learning](https://arxiv.org/abs/1911.00068), [Pervasive Label Errors in Test Sets](https://arxiv.org/abs/2103.14749) and Hamel Husain's [field guide](https://hamel.dev/blog/posts/field-guide/) to your **Week 20** notebook.

Prompts:

- "Give me 20 misclassified support tickets with their predicted and true labels, and coach me through open and axial coding them into a failure taxonomy."
- "Explain confident learning's per-class thresholds with a worked example of five rows, and when the simpler argmax-disagreement rule is better."
- "Quiz me on confounds: describe five model changes and ask me what else changed besides the thing the author claims."

## Stretch goals (optional)

1. **The ablation.** Train `triage-ablation`: all 723 rows, the *original* labels, 90 steps (adapt section 4 of the lab; about 10 minutes). Gate it against triage-v2 on the test split. How much of v2's gain is the relabelling?
2. **Loop two.** Generate paraphrased feature requests with Day 82's tools (filter them, deduplicate against eval and test), retrain and see whether the `label=feature` waiver can be removed. The harness will tell you when it can: the waiver becomes stale and the gate refuses it.
3. **cleanlab.** Run `cleanlab.filter.find_label_issues` on the same out-of-fold probabilities (install it in a scratch environment, not the course one). Does it flag the same rows?
4. **Production corrections.** Day 98 wrote `feedback_corrections.jsonl`. Join the corrections back to the issues, deduplicate them against train, and add them to the harness as a separate "production" suite.

## Further reading

- Northcutt, Jiang and Chuang, [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068) (JAIR, 2021), and the [cleanlab](https://github.com/cleanlab/cleanlab) library.
- Northcutt, Athalye and Mueller, [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749) (NeurIPS Datasets and Benchmarks, 2021).
- Ribeiro et al., [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118) (ACL, 2020): turning failure categories into systematic tests.
- Hamel Husain, [A Field Guide to Rapidly Improving AI Products](https://hamel.dev/blog/posts/field-guide/) and [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/).

## New terms

open coding, axial coding, failure taxonomy, confident learning, self-confidence threshold, review queue, coverage, ablation, adaptive overfitting, waiver, data flywheel
