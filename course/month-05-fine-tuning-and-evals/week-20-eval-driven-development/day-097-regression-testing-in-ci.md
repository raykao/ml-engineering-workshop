# Day 97 — Regression-testing LLMs in CI: eval gates, nondeterminism, flakiness, cost control

> **Month 5 · Week 20 · Session 97 of 120** · ~2 hours
> **Prerequisites:** Day 96 (the eval harness and its gate); Day 94 (evals in GitHub Actions); Day 91 (confidence intervals); Day 19 (GitHub Actions for ML, rulesets and required checks)
> **You will leave with:** measurements of how nondeterministic your own model is, a simulation that shows how often different gate designs block a good model or pass a bad one, a tiered eval workflow for GitHub Actions, and a policy for flaky evals that doesn't involve pressing "re-run" until it goes green

## Learning objectives

- **Explain** where nondeterminism in LLM outputs comes from, including why temperature 0 isn't fully deterministic, and **measure** it for your model.
- **Compare** gate designs by their two error rates: false alarms (an equally good model blocked) and misses (a worse model shipped).
- **Size** an eval set for the regression you need to catch, and **explain** what a smaller set costs you.
- **Handle** flaky evals with fixes that keep the gate honest instead of retries.
- **Design** tiered evals (pull request, merge, nightly, release) with caching and sampling to keep cost and wait time under control.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 91, 94 and 96 |
| 0:10–0:45 | Learn | Evals as tests; nondeterminism; gate error rates; flakiness; tiers and cost |
| 0:45–1:35 | Build | Measure nondeterminism → sampling spread → simulate gates → tiers and the cache → the workflow |
| 1:35–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday's gate blocked the DPO adapter even though McNemar's test said it wasn't significantly different from the release. Which rule blocked it?
2. Day 94's workflow ran evals in GitHub Actions on every pull request. What would happen to your Actions minutes (and your patience) if each run fine-tuned a model, or called a paid API on 10,000 items?
3. A unit test that fails one time in twenty is "flaky". What do teams usually do about flaky unit tests, and why is that dangerous for an eval?

<details>
<summary>Answers</summary>

1. Non-inferiority: the lower end of the 95% interval on the accuracy difference was −0.134, below the −0.05 margin. Two slices (ambiguous issues and feature requests) also showed significant harm.
2. Runs would take hours and cost real money on every push, so people would stop waiting for them, then stop running them. Evals in CI need tiers: cheap checks on every change, expensive ones less often.
3. They retry it, or mark it as "known flaky" and move on. For an eval, a retry is a second draw from a noisy measurement: retrying until it passes turns a 5% false-alarm rate into a much higher false-pass rate, so the gate stops meaning anything.

</details>

## Learn (35 min)

### 1. An eval in CI is a statistical test with two ways to be wrong

A unit test checks a fact: `add(2, 2) == 4`. It passes or fails for a reason, every time. An eval estimates a rate (accuracy, valid-JSON rate, refusal rate) from a finite sample of items, run through a system that may not give the same answer twice. So an eval gate is a statistical test, and like every test it has two error rates:

| | Candidate is really as good | Candidate is really worse |
| --- | --- | --- |
| Gate passes | ✅ | **Miss**: a regression ships |
| Gate blocks | **False alarm**: good work is blocked | ✅ |

You can't drive both to zero with a fixed number of items. A strict gate blocks more regressions and more good changes. A lax gate does the opposite. Choosing a gate means deciding which error is more expensive for your product, then buying enough items to make both acceptable. Today's lab puts numbers on this for the triage model.

False alarms are not harmless. A gate that blocks good changes once a week teaches people to override it, rerun it or delete it. Most "our evals are useless" stories are a gate with a high false-alarm rate.

### 2. Where nondeterminism comes from

Run the same prompt through the same model twice and you can get different output. The causes, from obvious to subtle:

- **Sampling.** With `temperature > 0` the model draws the next token from a distribution. Different seeds, different text. That's by design.
- **Floating-point arithmetic isn't associative.** `(a + b) + c` and `a + (b + c)` can differ in the last bits. A matrix multiply or attention kernel sums thousands of products, and the order of that sum depends on how the work is split: across threads, across GPU blocks, and (the big one) on the **batch size and padding**. A kernel picks a different strategy for a batch of 1 than for a batch of 16, so the same prompt gets slightly different logits depending on what else is in the batch.
- **Server-side batching.** A hosted model batches your request with other people's. You don't control the batch, so you don't control the numerics. Horace He and Thinking Machines showed in [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025) that this lack of **batch invariance** is the main reason temperature-0 output from an inference server varies, more than GPU atomics or random seeds. They also showed it can be fixed with batch-invariant kernels, at some cost in speed.
- **Tiny differences become different text.** Greedy decoding picks the largest logit. If the top two are within the noise, the choice flips, and every token after it is conditioned on a different prefix. One flipped token early in a 500-token answer can change everything after it.
- **Things that aren't the model.** Library upgrades (a new tokenizer or kernel version), a provider updating the model behind an alias such as `latest`, a changed system prompt in a dependency, or a retrieval index that changed overnight.

So "temperature 0" means "no deliberate randomness", not "deterministic". Some hosted APIs accept a `seed` parameter and document it as best-effort. Treat it that way.

For our triage model the stakes are small: one label token, four choices, CPU inference in float32. The lab measures it: the logits for the four labels differ by up to 4.2 × 10⁻⁵ between batch size 1 and 16, and the closest call in the eval set has a top-2 gap of 3.4 × 10⁻². That's three orders of magnitude of headroom, so no label flips. A long free-text answer generated in bfloat16 on a GPU server has far less headroom: bfloat16 keeps about three significant decimal digits.

### 3. What to do about nondeterminism

In order of preference:

1. **Remove what you can.** Greedy decoding for classification-like tasks. Fixed seeds. Pinned library and model versions (`uv.lock`, a model revision hash, not `latest`). A fixed batch size in the eval job. Record all of it in the result, as the harness does with the weight fingerprint and prompt version.
2. **Measure what's left.** Run the eval twice on the same model and compare item by item, as in the lab. The disagreement rate is your noise floor: a gate tighter than it is a random number generator.
3. **Score at a level that's stable.** For classification, score the parsed label, not the raw text. For free text, score with rubrics or checks (valid JSON, cites a source, no PII) rather than exact match.
4. **Average over samples when the product samples.** If production runs at temperature 0.7, an eval at temperature 0 measures a different system. Run k samples per item and treat the k answers as a cluster: the interval must account for the fact that answers to the same item are correlated ([Miller 2024](https://arxiv.org/abs/2411.00640) shows how, with clustered standard errors). The lab's five seeds at temperature 0.7 give accuracies from 0.583 to 0.683 on 60 issues, a 10-point spread from sampling alone, and every one of them is below greedy's 0.733.

### 4. Gate designs and their error rates

Four common gates, each with the logic people use to justify it:

- **Fixed threshold** ("accuracy ≥ 0.75"). Simple and stable over time. But it says nothing about the release: a candidate at 0.76 passes even if the release is at 0.85.
- **Beat the last run** ("candidate ≥ release, measured today"). Compares like with like, but a tie on a noisy metric is a coin flip.
- **Non-inferiority** (Day 96: "the lower 95% bound of the paired difference is above −margin"). The candidate must show it's not much worse.
- **No significant drop** ("block only if the upper bound is below zero"). The release must be shown to be better.

The lab simulates each gate 2,000 times on items whose difficulty matches the triage eval set: once with a candidate exactly as good as the release, once with one 5 points worse. Each run draws fresh noise, as a retrained model or a sampled decode would.

| Gate (149 items) | False alarm | Catches a 5-point drop |
| --- | --- | --- |
| Fixed ≥ 0.75 | 0.500 | 0.944 |
| Beat last run | 0.469 | 0.853 |
| Non-inferior, margin 0.02 | 0.911 | 0.994 |
| Non-inferior, margin 0.05 | 0.719 | 0.964 |
| No significant drop | 0.028 | 0.211 |

Read it slowly, because it's uncomfortable:

- The fixed threshold and "beat the last run" are coin flips for a model that's as good as the release. They'd block every other pull request.
- Day 96's gate (non-inferiority at 0.05) blocks an equally good candidate 72% of the time on 149 items. It catches 96% of 5-point drops, but at the price of demanding that a candidate look clearly *better* before it passes. That's why it blocked DPO and passed only the TF-IDF bot, which was 19 points ahead.
- "No significant drop" almost never false-alarms (3%) but misses 79% of real 5-point drops. On a small eval set it's a gate that rarely says no.

With four times the items (596), non-inferiority at 0.05 falls to a 26% false-alarm rate and still catches 96% of drops, and "no significant drop" catches 65%. **More items is the only way to improve both columns at once.** The arithmetic from Day 91: detecting a 5-point drop near 77% accuracy with 80% power takes about 1,100 items per model for an unpaired comparison; a 2-point drop takes about 7,000. Pairing (same items, both models) and stable models reduce that a lot, which is why the harness compares item by item.

What to do with a small eval set, in practice:

- Pick the gate by the cost of each error. For a triage bot whose mistakes a maintainer fixes in seconds, a miss is cheap and a blocked improvement is expensive: lean towards "no significant drop", plus floors on must-pass checks. For a model that drafts medical or legal text, lean towards non-inferiority and accept being blocked.
- Use a hard gate only for what you can measure tightly: valid-label rate, no PII, latency. Make noisy metrics a **report** on the pull request, read by a person, rather than a red cross.
- Grow the eval set, especially the slices you gate on. Day 99 is about where the new items should come from.

### 5. Flakiness: never retry until green

A flaky eval gate is one whose verdict changes when nothing has changed. Retrying is tempting and wrong: if each run has a 30% chance of a false pass on a real regression, three retries give a 1 − 0.7³ = 66% chance that one of them passes. That's p-hacking with a button.

Instead:

- **Separate infrastructure failures from eval failures.** A timeout, a rate limit or a missing model file isn't a verdict. Day 100's CLI exits 2 for "couldn't evaluate" and 1 for "evaluated, and it's blocked". Retry the first (with backoff); never the second.
- **Make the run reproducible** (section 3) and cache replies, so a rerun of the same model and prompt returns the same verdict for free.
- **Fix the decision rule, not the outcome.** If a gate false-alarms too often, change its margin or its eval set in a reviewed pull request, with the simulation that justifies the change. Don't loosen it in the middle of a blocked release.
- **Quarantine with an owner and a date.** A check that's too noisy to gate becomes report-only, with an issue to fix it, not deleted.
- **Allow explicit overrides, recorded.** Sometimes a person decides a blocked change should ship. That's legitimate if it's a named person, a written reason and a visible record. Day 99 adds this to the harness as a **waiver**.

### 6. Cost control: tiers, caching and sampling

LLM evals cost compute (your runners or GPUs), money (API calls to the model or an LLM judge) and time (a pull request waiting for a check). The standard answer is **tiers**: run cheap evals often and expensive ones rarely.

| Tier | When | What | Budget |
| --- | --- | --- | --- |
| 0. Unit | Every push | Harness, parsers and gate logic with fake models | Seconds, no model |
| 1. Smoke | Every pull request | A stratified sample (30 items) of the eval set | Minutes |
| 2. Full | Merge to main | The whole eval set, all slices, the gate | Tens of minutes |
| 3. Nightly | Schedule | Full eval plus safety suites (Day 95's injections), LLM judges | An hour |
| 4. Release | A release candidate | The untouched test split, plus human review of a sample | Whatever it takes |

What each tier can and can't tell you: the lab's smoke tier of 30 items gives v1 an accuracy of 0.833 with a 95% interval [0.664, 0.927], 26 points wide. A model broken down to chance (0.25) would land in [0.118, 0.409]. So the smoke tier reliably catches *broken*: a parsing bug, a prompt that leaks the wrong template, a model that wasn't loaded. It can't see a 3-point regression; that's tier 2's job.

Other levers:

- **Cache replies** with keys that include the model fingerprint, prompt version and item content (Day 96). A pull request that changes three eval items costs three model calls per model, not 149. In CI, `actions/cache` persists the cache between runs. Restoring an older cache is safe because stale entries can't match.
- **Filter by path.** Run evals only when the model, prompt, data or harness changed.
- **Order scorers by cost.** Code checks first (valid label, JSON parses, no PII), then a small judge, then a large judge on what's left.
- **Cap everything.** Item limits per tier, job timeouts, a maximum token budget per run, `concurrency` with `cancel-in-progress` so a new push cancels the old run.
- **Estimate before you run.** Cost per run is roughly items × samples per item × (input + output tokens) × price per token, plus the judge's share. For our 149-item eval at about 110 input tokens and 1 output token per item, that's about 16,500 tokens per model per run. A 2,000-item eval with an LLM judge reading 800-token answers is roughly 100 times that, on every run.

## Build (50 min)

```bash
uv run python labs/week_20/day_097_regression_ci.py
```

It needs Day 96's results. The lab took about 9 minutes on our shared reference host, most of it in Steps 1 and 2 (each runs the model over the eval set more than once).

### Step 1 — Measure nondeterminism on your model (10 min)

The lab scores the four label tokens for all 149 eval issues twice: one issue at a time, then 16 at a time with left padding. Then it generates labels both ways.

```text
label logits, batch 1 vs batch 16: max |diff| 4.20e-05, mean 8.65e-06
argmax flips: 0 of 149
smallest top-2 logit gap: 3.38e-02  (a flip needs a gap smaller than the noise)
generated labels, batch 1 vs 16: 0 differ (276 s)
```

The numbers aren't identical, which surprises most people the first time. They're close enough that nothing changes for this model on this hardware. Your numbers may differ in the last digits on a different CPU or thread count; that's the point.

Try this: rerun the logits comparison with `torch.set_num_threads(1)` against 8 threads. On many machines that also changes the last digits, because the reduction is split differently.

### Step 2 — Sampling spread (5 min)

```text
60 issues, temperature 0.7, seeds 0-4: accuracy [0.583, 0.683, 0.683, 0.65, 0.667]  (range 0.100); greedy 0.733  (213 s)
```

Two lessons. A 10-point spread from seeds alone is bigger than most regressions you care about, so a sampled eval run once is not a measurement. And sampling is worse than greedy here: the model's second choice is usually wrong. For a classifier, sample only if production samples.

### Step 3 — Simulate the gates (10 min)

The simulation gives each of the 149 items a probability of being answered correctly, drawn so most items are easy or hard and the mean is 0.765, like v1. Release and candidate share those difficulties (that's what pairing exploits), and each run adds its own noise. Then it applies each gate 2,000 times.

```text
149 items    gate                    false alarm (same model)  catches a 5-point drop
             fixed >= 0.75                              0.500                   0.944
             beat last run                              0.469                   0.853
             non-inferior, -0.02                        0.911                   0.994
             non-inferior, -0.05                        0.719                   0.964
             no significant drop                        0.028                   0.211

596 items    gate                    false alarm (same model)  catches a 5-point drop
             fixed >= 0.75                              0.510                   0.999
             beat last run                              0.460                   0.989
             non-inferior, -0.02                        0.814                   1.000
             non-inferior, -0.05                        0.256                   0.958
             no significant drop                        0.024                   0.647

DPO vs v1: bootstrap CI [-0.134, 0.054], normal approx [-0.133, 0.053]
items needed to detect a 2-point drop near 0.77 (unpaired, 80% power): 6951; 5-point: 1113
```

The simulation uses a normal approximation to the paired interval for speed. The second-to-last line checks it against the bootstrap on the real DPO pair: they agree to three decimals.

This simulation is a model of your eval, not the truth. The per-run noise (3% of items flip, plus each item's own uncertainty) is larger than a greedy, pinned model would show. That's deliberate: it's the regime of a retrained model or a sampled decode, which is when you need a gate. Change `flip=0.03` in `draw()` to `0.0` and rerun Step 3 to see how much a deterministic model helps.

### Step 4 — Tiers and the cache (5 min)

```text
smoke (30)       accuracy 0.833, 95% CI [0.664, 0.927] (width 0.262)
full eval (149)  accuracy 0.765, 95% CI [0.691, 0.826] (width 0.135)
a broken model at chance (0.25) on the smoke tier: CI [0.118, 0.409] - no overlap with a healthy one, so a smoke tier does catch breakage

cached replies on disk: 1545. A pull request that edits 3 eval items and no model re-runs 3 items per model, not 149.
```

The count of cached replies depends on which labs you have run (it was 1,545 after Days 96–99 on the reference host). The smoke sample is stratified by label (`stratified_sample` in the harness gives exactly 30 items, in proportion, with largest remainders breaking ties) and fixed by its seed, so every pull request is measured on the same 30 items and results are comparable between pull requests.

### Step 5 — The tiered workflow (15 min)

Open `labs/week_20/workflows/eval-tiers.yml`. It's the reference for this repository's `ml-lab`; copy it to `.github/workflows/` there. Things to check:

- **Tier 1** runs on every pull request that touches the model code or the harness: the harness's unit tests, then a 30-item smoke eval with the pull request's code. No secrets: a pull request from a fork can run it safely.
- **Tier 2** runs on pushes to main, and **tier 3** on the nightly schedule (`17 3 * * *`: off the hour, because the top of the hour is when GitHub's scheduler is busiest and scheduled runs get delayed). Both run the full eval and gate `main` against the release's stored results with `release.py gate`. The nightly run adds the prompt-injection suites.
- The released adapter and its stored results come from a GitHub release (`gh release download`). Model weights don't belong in the repository, and the results must be the ones the release was approved with.
- `actions/cache@v6` keeps model replies between runs. The key includes the commit SHA, so every run saves its own entry. `restore-keys` falls back to the newest older entry, which is safe because of the cache keys.
- The event name reaches the shell through `env:`, never by `${{ }}` inside `run:`; not dangerous for `github.event_name`, but it's the habit that keeps branch names and titles out of your shell.
- `permissions: contents: read` and `concurrency` with `cancel-in-progress`.
- `actions/upload-artifact@v6` with `if: always()`, so you can read the report when the gate blocks.

Lint it:

```bash
actionlint labs/week_20/workflows/eval-tiers.yml
```

To make a gate actually block merges, the tier's check must be **required** by a ruleset on the default branch (Day 19): repository **Settings → Rules → Rulesets**, "Require status checks to pass", and add the job name. Remember Day 19's trap: tier 1 has a `paths:` filter, so a pull request that touches nothing under those paths never gets the check and waits forever. Either drop the filter and detect changed paths inside the job (passing early when there's nothing to evaluate), or don't make it required. Tier 2 runs after the merge, so it can't block that merge; it blocks the *release* (Day 100) and opens the conversation early. If you want the full gate before merging, use a merge queue: the `merge_group` event runs the expensive tier once per batch of queued pull requests instead of on every push.

## Reflect (25 min)

### Check your understanding

1. Give three reasons a model at temperature 0 can return different answers to the same prompt. Which one dominates on a hosted inference server?
2. In the lab, logits differed by up to 4.2 × 10⁻⁵ between batch sizes, but no labels changed. What would have to be true for a label to flip?
3. Day 96's gate blocks an equally good candidate 72% of the time on 149 items. Is the gate wrong?
4. Why is "rerun the eval until it passes" worse than useless? What should happen instead when an eval gate fails?
5. What can a 30-item smoke tier detect, and what can't it?
6. Why can the CI job safely restore an older reply cache?

<details>
<summary>Answers</summary>

1. Sampling (if temperature isn't really 0 or a provider ignores it); floating-point sums whose order depends on batch size, padding and parallelism; and an upstream change (model updated behind an alias, new library version). On a server that batches requests dynamically, the batch-size dependence (lack of batch invariance) dominates.
2. An issue's top two label logits would have to be closer than the noise, about 10⁻⁵ here. The closest call was 3.4 × 10⁻² apart. In bfloat16, or with long generations where many tokens each get a chance to flip, it's much more likely.
3. Not wrong, expensive. It states that the candidate must prove it's no more than 5 points worse, and 149 items can't prove that unless the candidate looks better. Either accept that (when shipping a regression is costly), loosen the rule (when it isn't), or buy more items.
4. Each rerun is another draw from a noisy test, so retrying until green inflates the false-pass rate (three tries at 30% each: 66%). Instead: separate infrastructure failures (retry) from verdicts (don't), make runs reproducible and cached, and change the gate's rule only in a reviewed change, or record an explicit, named override.
5. It reliably detects a broken model or pipeline (a chance-level model's interval doesn't overlap a healthy one's). It can't detect a few points of regression: its interval is 26 points wide.
6. Every entry's key includes the model's weight fingerprint, the prompt version and the item's content hash, so an entry can only match the exact same question to the exact same system. Old entries for other models or prompts are just never read.

</details>

### Journal prompt

Think of a test suite you've worked with that had a flaky test. What did the team do about it, and what did that teach people about the suite? Write the policy you'd want for a flaky *eval* gate, including who may override it and how that's recorded.

### Study with NotebookLM

Add this session, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) and [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) to your **Week 20** notebook.

Prompts:

- "Explain batch invariance to me as if I know what a matrix multiply is but have never written a GPU kernel."
- "Give me five eval-gate scenarios and ask me which gate design I'd choose and why. Push back on my answers."
- "Make a flashcard set: false alarm, miss, non-inferiority, superiority, power, flaky test, quarantine, smoke tier, cache key."

## Stretch goals (optional)

1. **Your noise floor.** Run Day 96's eval twice on the DPO adapter with different `batch_size` values in `adapter_predictor` and count disagreements. Then do it on any GPU you have access to in bfloat16.
2. **A sampled eval done right.** Run five samples per item at temperature 0.7 and compute a clustered standard error (Miller 2024) for the mean accuracy. Compare it with the naive one that treats 745 answers as independent.
3. **Merge queue.** Add `merge_group` to the workflow's triggers and run tier 2 there instead of on `push`. What changes about what the gate can block?

## Further reading

- He and Thinking Machines Lab, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025).
- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024): clustered errors, paired differences and power for evals.
- GitHub Docs, [Caching dependencies to speed up workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching): how `actions/cache` keys and restore keys work.
- GitHub Docs, [Managing a merge queue](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue).

## New terms

false alarm, miss, nondeterminism, batch invariance, floating-point non-associativity, noise floor, fixed-threshold gate, statistical power, flaky test, quarantine, override, tiered evals, smoke tier, stratified sample, restore key, merge queue
