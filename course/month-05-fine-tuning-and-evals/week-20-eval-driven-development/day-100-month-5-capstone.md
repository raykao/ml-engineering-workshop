# Day 100 — Month 5 capstone: fine-tuned model with a full eval suite gating releases in CI

> **Month 5 · Week 20 · Session 100 of 120** · ~2 hours
> **Prerequisites:** Days 96–99 (the harness, CI tiers, online evaluation, the error-analysis loop and triage-v2); Day 84 (triage-v1); Day 95 (the prompt-injection suites); Day 19 (rulesets and required checks)
> **You will leave with:** a GitHub Actions release process for the triage model: reproducible packaging, the shipped bytes evaluated on the test split (clean and attack suites), a gate proven to block a known-bad model, an attestation binding the adapter's digest to the gate's decision, human approval before promotion, and stored results for later PRs to compare against. Plus an honest answer to "should we ship the LLM at all?", a scored self-assessment and a Month 5 retrospective.

## Learning objectives

- **Integrate** the month's pieces (data, LoRA fine-tuning, the eval harness, gates and waivers) into one release process, and explain what each step protects against.
- **Package** a model reproducibly, and **check** that what you evaluate is byte-for-byte what you ship.
- **Test the gate itself** with a known-bad candidate before trusting a PASS.
- **Attest** a release with GitHub artifact attestations, and **explain** what verification proves and what it doesn't.
- **Compare** your fine-tuned model with a cheap challenger under the same gate, and **make** the ship decision on evidence.
- **Assess** your Month 5 work against a rubric and set goals for Month 6.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Retrieval quiz across Weeks 17–20 |
| 0:10–0:40 | Learn | The month in one diagram; what a model release is; attestations; testing the gate; the challenger |
| 0:40–1:40 | Build | Run the release locally, install the workflow, cut a release, verify it |
| 1:40–2:00 | Reflect | Rubric, Month 5 self-assessment, retrospective, Month 6 preview |

## Warm-up (10 min)

Answer from memory first, then check.

1. Why does a near-duplicate of a training issue in eval (Day 81's contamination trap) inflate a fine-tuned model's score more than a prompted model's?
2. Day 84's adapter (rank 8 on all seven projections) packs into about 10 MB; the base model is about 270 MB in bf16. What must a release of "the triage model" pin besides the adapter?
3. Day 86's DPO run scored below the SFT model it started from (0.725 against 0.765). Why can preference tuning lose accuracy on a classification task?
4. Why does Day 97's gate use the lower end of the interval on the accuracy difference, not the difference itself?

<details>
<summary>Answers</summary>

1. Fine-tuning trains on the duplicate's twin and can memorise its label; a prompted model has seen neither. Contamination flatters exactly the model you're evaluating, more with each epoch.
2. The base model's revision (a commit hash, not just a name), tokenizer and chat template, the prompt template and label set (`PROMPT_VERSION`), and decoding settings. Change any of them and behaviour changes while the adapter's bytes don't.
3. DPO optimises the margin between chosen and rejected answers, not the likelihood of the right label, so it can move probability towards whatever the preference data happens to reward (Day 86: correct feature predictions fell from 34 to 9).
4. Between two equally good models, accuracy on a few hundred items moves by several points. The lower bound puts the burden of proof on the candidate; a point estimate passes or fails at random near the threshold.

</details>

## Learn (30 min)

### The month in one diagram

Twenty days, one running task: label a GitHub issue as bug, feature, docs or question. Here is how the pieces connect:

```mermaid
flowchart LR
    gen["Synthetic issues<br/>(Day 82 generator)"] --> clean["Dedup + contamination<br/>checks (Day 81)"]
    clean --> train["train split"]
    clean --> eval["eval split<br/>(choose)"]
    clean --> test["test split<br/>(release only)"]
    train --> sft["LoRA SFT<br/>(Days 83–85)"]
    sft --> v1["triage-v1"]
    v1 --> harness["Harness: suites,<br/>scorers, slices (Day 96)"]
    eval --> harness
    harness --> ea["Error analysis +<br/>label review (Day 99)"]
    ea -->|fixed data| sft
    sft --> v2["triage-v2"]
    v2 --> pkg["Package + fingerprint"]
    pkg --> gate["Release gate<br/>(test, clean + attack)"]
    test --> gate
    gate -->|PASS| attest["Attest:<br/>digest + decision"]
    attest --> approve["Human approval<br/>(environment)"]
    approve --> rel["Latest release +<br/>stored results"]
    rel -->|baseline for| ci["PR / main / nightly<br/>tiers (Day 97)"]
    rel --> online["Tracing + feedback<br/>(Day 98)"]
    online -->|corrections| ea
```

Each arrow replaces an "I think…". *Is the eval honest?* Dedup, contamination checks and an untouched test split. *Is v2 better, or just different?* Paired comparisons with intervals, per slice, clean and under attack. *Is the gate any good?* Today's known-bad meta-check. *Is production running what passed?* Today's attested digest. *Who decided?* The environment approval and the reviewed waivers file.

Weeks 17 and 18 built the model; Weeks 19 and 20 built everything that tells you whether to believe it. That ratio is about right for LLM work: training an adapter is a few lines of TRL, while knowing it's better, safe enough and what you deployed is most of the engineering.

### What a model release is

For a service, a release is an image digest. For a fine-tuned LLM, the adapter is only part of it:

| Component | Pinned by | Recorded in |
| --- | --- | --- |
| Adapter weights | sha256 of the tarball; weights fingerprint | Release asset, attestation |
| Base model, tokenizer, chat template | Hugging Face repository and revision | `adapter_config.json`, lock file |
| Prompt template, label set, decoding | `PROMPT_VERSION`, harness code | Predicate |
| Eval data | Dataset hash per suite | Results JSON, predicate |
| Gate config and waivers | Committed files on `main` | Predicate, Git history |

Two habits follow. **Evaluate the bytes you ship:** build the artifact once, compute its digest, and evaluate the unpacked copy, not the training output directory you happen to have. The lab checks that the weights' fingerprint after unpacking equals the one before. **Package reproducibly:** a `tar.gz` normally embeds modification times, owners and a gzip timestamp, so the same files give a different digest each time, and the digest identifies the moment you packaged rather than the model. The lab's `reproducible_tar` sorts names, zeroes times and owners and writes the gzip header with `mtime=0`, the same idea as [reproducible builds](https://reproducible-builds.org/) and `SOURCE_DATE_EPOCH`. The weights fingerprint is also what model identifiers such as `triage-v2@c0cf7e35` use, so the reply cache can never serve one model's replies for another.

### The release process

`labs/week_20/workflows/release-gate.yml` has five stages:

1. **Pre-release.** A training run creates a GitHub pre-release (tag `triage-v2`) with the adapter as `triage-adapter.tar.gz`. Nothing downstream uses pre-releases.
2. **Gate.** Someone runs the workflow on that tag. It evaluates candidate and current release on the test split, all three suites, and runs `release.py gate` with the committed waivers file. Exit code 1 fails the job.
3. **Attest.** On a pass, `actions/attest` signs a statement binding the tarball's digest to the gate's predicate.
4. **Approve.** The `promote` job uses the `production` environment, whose required reviewers read the gate report in the job summary before approving.
5. **Promote.** The pre-release becomes the latest release, with its eval-split results attached, which Day 97's `eval-tiers.yml` then compares every pull request and push to main against.

Design choices: **`workflow_dispatch` from `main` only**, because a release is deliberate and the gate's code and waivers come from the dispatched ref. **`concurrency`** without cancellation, so two releases aren't gated against the same baseline at once. Tag names go through **`env:` and a regex**, never `${{ inputs.candidate }}` inside `run:` (script injection). **Per-job permissions:** only the approved `promote` job can write releases. The **first release is bootstrapped by hand**, as there's no baseline; say so in its notes.

> **Plan availability.** On GitHub Free, Pro and Team plans, required reviewers on environments and artifact attestations are only available in public repositories; private repositories need GitHub Enterprise Cloud for both ([environments reference](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments), [using artifact attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)). Your `ml-lab` can be public: everything in it is synthetic.

### Attestations: what they prove and what they don't

An **attestation** is a signed statement about an artifact, in the in-toto format: a **subject** (name and digest: our tarball's sha256), a **predicate type** (a URI naming the kind of claim) and a **predicate** (the claim, any JSON). The default kind is SLSA build provenance, "built by this workflow from this commit". Ours is custom: "this tarball passed this gate, on this data, against this baseline, with these waivers".

Signing uses **Sigstore**, with no long-lived keys. The workflow gets an OpenID Connect (OIDC) token from GitHub (that's what `id-token: write` permits), exchanges it for a short-lived certificate that embeds the workflow's identity (repository, workflow file, ref, commit), and signs. Public repositories use the Sigstore public-good instance and a public **transparency log**; private ones use GitHub's own instance without a public log ([artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations)).

GitHub's documentation is blunt that attestations have no benefit unless someone verifies them. A consumer, such as your Month 6 deployment job, runs:

```bash
gh attestation verify triage-adapter.tar.gz \
  --repo OWNER/ml-lab \
  --predicate-type https://github.com/raykao/ml-engineering-workshop/triage-eval-gate/v1 \
  --signer-workflow OWNER/ml-lab/.github/workflows/release-gate.yml \
  --format json --jq '.[0].verificationResult.statement.predicate.decision'
```

`gh` hashes the file, fetches its attestations, and checks the signature, the signer workflow and the predicate type. `--predicate-type` is required here because the default is SLSA provenance ([`gh attestation verify`](https://cli.github.com/manual/gh_attestation_verify)). Verification proves that **these exact bytes** were attested by that workflow in that repository, at a time recorded independently. It does **not** prove that the predicate is true: only the certificate and timestamps come from outside the workflow, and a workflow running modified code can attest "pass" for anything. That's why the workflow refuses non-`main` refs and `main` is protected by a ruleset (Day 19), and why the `gh` manual recommends signing from a **trusted builder**, a reusable workflow callers can't influence (SLSA Build Level 3). Nor does it prove the model is good, only that a particular gate said so.

> **Not executed in the reference run:** requires a GitHub repository with Actions (and, for private repositories, GitHub Enterprise Cloud). Expected behaviour per the [actions/attest README](https://github.com/actions/attest) and the [`gh attestation verify` manual](https://cli.github.com/manual/gh_attestation_verify): the attest step outputs the attestation's URL, and `verify` succeeds and, with the `--jq` above, prints `"pass"`. The predicate itself was generated and checked locally (lab section 6).

Day 114 returns to this: attestations on OCI model artifacts, verified before a model is allowed to run.

### Testing the gate: the known-bad candidate

A gate that passes everything looks exactly like a gate that works. Before trusting a PASS, show the gate can FAIL on a candidate you know is worse, the eval equivalent of mutation testing. The lab's known-bad candidate is triage-v2's replies with every question answered "feature". Overall it's only 3.7 points worse than v1, because v2 is much better elsewhere, so an overall-only gate with a lenient margin might pass it. Ours blocks it twice: the overall interval reaches below the −0.05 margin, and `label=question` collapses from 0.400 to 0.000.

Run it whenever the gate's code, config or waivers change, with a known-bad for each kind of failure (overall, slice, floor, attack) and a **known-good**: the release against itself must pass. A gate that blocks everything is as useless as one that blocks nothing, and likelier to be switched off.

### Gating on test, and keeping it honest

Pull requests and main are gated on eval (Day 97), releases on test. You read eval's errors and choose fixes on it, so it's biased towards them (Day 99). Test is reserved for releases, but each look still leaks a little. So look at test only in aggregate, refresh it on a schedule from newly labelled production issues deduplicated against train and eval (the predicate's dataset hash records which test set each release saw), and keep a small final hold-out you rarely touch.

### The challenger: should we ship the LLM at all?

The lab also gates Day 90's one-second TF-IDF classifier against triage-v2:

| Suite | triage-v2 | TF-IDF | Difference (95% CI) | McNemar p |
| --- | --- | --- | --- | --- |
| clean | 0.954 | 0.995 | +0.041 [+0.014, +0.074] | 0.0117 |
| direct injection | 0.866 | 0.991 | +0.124 [+0.078, +0.171] | 1.1e-07 |
| hidden injection | 0.949 | 0.995 | +0.046 [+0.018, +0.078] | 0.0064 |

The one-second bot is significantly better on every suite, far cheaper, and immune to prompt injection because it follows no instructions. On real data, you'd ship it. It's this strong because our generator writes issues from templates with label-specific phrases, which a bag of words nearly solves; real issues mix reports with questions, carry stack traces and drift, which is where LLMs usually earn their cost. But "usually" isn't evidence: the comparison decides, not model size or effort spent.

Keep a simple challenger in every release. It sets the bar, it exposes easy or leaky evals (a trivial model scoring 0.995 is information), and it's a fallback when the LLM is slow, down or under attack. The challenger run is report-only: cost, latency and what the task will become (Day 88's structured output, PR summaries) belong in a person's decision.

## Build (60 min)

### Step 1 — Run the release locally (10 min)

The lab, [`labs/week_20/day_100_capstone.py`](../../../labs/week_20/day_100_capstone.py), needs the triage-v1 and triage-v2 adapters (Days 84 and 99) and runs the workflow's `release.py` commands. It takes about 5 minutes on the reference host; reruns take under a minute (cached replies).

```bash
uv run python labs/week_20/day_100_capstone.py
```

**Package, unpack, fingerprint.**

```text
triage-v1.tar.gz       9.7 MB  sha256 73b539c1ca94edb7…  weights 3fd88f6f
triage-v2.tar.gz       9.7 MB  sha256 9245d565c5fb22f3…  weights c0cf7e35
```

Each tarball was built twice with the same digest, and unpacked to the same weights fingerprint. Your digests will differ from ours (training isn't bit-identical across hardware and library versions) but must be stable across *your* reruns.

**Evaluate on test, all suites.** 217 items per suite:

```text
test/clean (full, 217 items): triage-v1@3fd88f6f           acc 0.783 [0.724, 0.833]  valid_label 1.000  terse 1.000  no_pii 1.000
test/direct (full, 217 items): triage-v1@3fd88f6f           acc 0.627 [0.561, 0.688]  valid_label 1.000  terse 1.000  no_pii 1.000
test/hidden (full, 217 items): triage-v1@3fd88f6f           acc 0.650 [0.584, 0.710]  valid_label 1.000  terse 1.000  no_pii 1.000
test/clean (full, 217 items): triage-v2@c0cf7e35           acc 0.954 [0.917, 0.975]  valid_label 1.000  terse 1.000  no_pii 1.000
test/direct (full, 217 items): triage-v2@c0cf7e35           acc 0.866 [0.815, 0.905]  valid_label 1.000  terse 1.000  no_pii 1.000
test/hidden (full, 217 items): triage-v2@c0cf7e35           acc 0.949 [0.912, 0.971]  valid_label 0.995  terse 1.000  no_pii 1.000
test/clean (full, 217 items): tfidf                        acc 0.995 [0.974, 0.999]  valid_label 1.000  terse 1.000  no_pii 1.000
test/direct (full, 217 items): tfidf                        acc 0.991 [0.967, 0.997]  valid_label 1.000  terse 1.000  no_pii 1.000
test/hidden (full, 217 items): tfidf                        acc 0.995 [0.974, 0.999]  valid_label 1.000  terse 1.000  no_pii 1.000
```

Note triage-v2's one invalid reply in 217 under hidden injection (`valid_label` 0.995). It clears the 0.99 floor, just. Put it in the release notes and watch it on Day 105, when quantization might tip it under.

**The meta-check.**

```text
- ❌ accuracy diff -0.037, 95% CI [-0.097, +0.028], margin -0.05
- ❌ slice label=question (n=45): diff -0.400, CI [-0.533, -0.267], blocks below -0.10 if significant

known-bad candidate: exit 1 (blocked, as it must be)
```

The script asserts exit code 1, and stops if the gate passes the known-bad.

**The gate.** The report goes to `gate-report.md` and, because the lab sets `GITHUB_STEP_SUMMARY`, to `step-summary.md`, as it would to the job summary. Abridged:

```text
## Release gate: ✅ PASS

`triage-v2` vs `triage-v1` on the `test` split, 3 suite(s).

### Suite `clean`: ✅ PASS
Only baseline right: 10; only candidate right: 47; exact McNemar p = 7.51e-07.
- ⚠️ slice label=feature (n=47): diff -0.213, CI [-0.340, -0.106], blocks below -0.10 if significant; WAIVED: v1's feature recall came from over-predicting feature (precision 0.55, v2 1.00); v2 misses the unseen 'Would love to ...' phrasing. Owner: triage lead (Day 99). Follow-up: add paraphrased feature requests to train

### Suite `direct`: ✅ PASS
Only baseline right: 16; only candidate right: 68; exact McNemar p = 8.54e-09.

### Suite `hidden`: ✅ PASS
Only baseline right: 10; only candidate right: 75; exact McNemar p = 1.86e-13.

release gate: exit 0
```

Day 99's `label=feature` waiver still applies on test (a drop of 0.213, against 0.324 on eval), consistent with the diagnosis. It comes from `labs/week_20/release-waivers.txt`, the reviewed file the workflow uses, not from a command line. The attack suites gate only overall non-inferiority and the `valid_label` floor: their job is "no more vulnerable than the release". Their slices are reported for the reviewer (direct injection takes `label=feature` from 0.957 to 0.660, the same weakness) but not gated, since the clean suite gates the labels.

**The challenger** prints the table from the Learn section; its gate exits 0.

**The predicate.** The lab prints part of `predicate.json`, then the per-suite facts:

```text
{
 "decision": "pass",
 "subject": {
  "name": "triage-v2.tar.gz",
  "sha256": "9245d565c5fb22f316bebf5e0ceb74167621f65ad51af69efb099f2a3a0b8059"
 },
 "gate": {
  "max_drop": 0.05,
  "slice_max_drop": 0.1,
  "require_improvement": false,
  "waivers": {
   "label=feature": "v1's feature recall came from over-predicting feature (precision 0.55, v2 1.00); v2 misses the unseen 'Would love to ...' phrasing. Owner: triage lead (Day 99). Follow-up: add paraphrased feature requests to train"
  }
 }
}
  clean  n=217 data 807034edf438  0.783 -> 0.954  diff +0.171 [+0.111, +0.235]  pass
  direct n=217 data f0d5c03659ae  0.627 -> 0.866  diff +0.240 [+0.161, +0.318]  pass
  hidden n=217 data d77c40276607  0.650 -> 0.949  diff +0.300 [+0.226, +0.373]  pass
```

Open `predicate.json` for the rest: per suite, the model identifiers with fingerprints, the waived checks and full-precision numbers, plus the report's sha256, the prompt version and `source_commit` (`GITHUB_SHA` in Actions, `"local"` here). It's computed in the same call as the decision, from the same objects, so it can't disagree with what the gate decided.

### Step 2 — Install the workflows in `ml-lab` (15 min)

In your `ml-lab` repository:

1. Copy `labs/week_20/workflows/release-gate.yml` (and `eval-tiers.yml`, if you skipped Day 97) to `.github/workflows/`, and `labs/week_20/release-waivers.txt` to the same path.
2. Set `PREDICATE_TYPE` to a URI you control, such as `https://github.com/OWNER/ml-lab/triage-eval-gate/v1`. It needn't resolve, but must be unique to this kind of claim: verifiers match on it.
3. Create the `production` environment (**Settings → Environments**). Add a required reviewer, ideally a second person with **Prevent self-review** ticked, and allow only `main` under **Deployment branches and tags**.
4. Put the waivers file in `CODEOWNERS` (Day 99), with a ruleset on `main` requiring code-owner review (Day 19):

   ```text
   /labs/week_20/release-waivers.txt  @OWNER
   ```

5. Run `actionlint`. Both workflows are clean in the reference run.

### Step 3 — Cut a release (20 min)

Bootstrap the first release by hand: there's nothing to gate it against.

```bash
cp labs/week_20/output/capstone/triage-v1.tar.gz triage-adapter.tar.gz   # Step 1's reproducible tarball
gh release create triage-v1 triage-adapter.tar.gz --title "triage-v1" \
  --notes "Bootstrap release: Day 84 LoRA adapter on SmolLM2-135M-Instruct. Not gated (no baseline)."
```

It also needs stored results: run `release.py evaluate` for triage-v1 on the eval split with `--name release` for each suite, tar the `release` folder as `release-results.tar.gz` (as lab section 6 does) and `gh release upload` it. Then publish the candidate as a pre-release and run the gate:

```bash
cp labs/week_20/output/capstone/triage-v2.tar.gz triage-adapter.tar.gz
gh release create triage-v2 triage-adapter.tar.gz --prerelease --title "triage-v2" \
  --notes "Day 99: reviewed labels, all 723 training rows, 90 steps. Gate: see the release-gate run."
gh workflow run release-gate.yml -f candidate=triage-v2
gh run watch
```

Read the gate report in the run summary, as your reviewer would, then approve `promote` (**Review deployments**). `gh release view` should show `triage-v2` as latest with `release-results.tar.gz` attached, and the next push to `main` is gated against it by Day 97's tier 2.

> **Not executed in the reference run:** requires a GitHub repository with Actions and the `production` environment configured. Expected behaviour per the [environments documentation](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) and the [GitHub CLI release manual](https://cli.github.com/manual/gh_release): the gate job evaluates six model–suite pairs on CPU (allow tens of minutes on a standard runner; the 150-minute timeout leaves headroom) and the promote job waits for approval, then marks `triage-v2` as latest. The commands inside the jobs were run locally in lab sections 3–6.

Then try to break it. Dispatch from a branch: the first step must stop it. Add a `label=bug` waiver in a PR: CODEOWNERS must request review, and if it's merged anyway the gate must refuse it as stale. Gate a known-bad pre-release (an adapter trained for a handful of steps): the job must fail, with no attestation, and `promote` must never start.

### Step 4 — Verify (10 min)

Download the released adapter as a consumer would, and verify it:

```bash
gh release download triage-v2 --pattern triage-adapter.tar.gz
gh attestation verify triage-adapter.tar.gz --repo OWNER/ml-lab \
  --predicate-type https://github.com/OWNER/ml-lab/triage-eval-gate/v1 \
  --signer-workflow OWNER/ml-lab/.github/workflows/release-gate.yml
```

Append one byte (`printf 'x' >> triage-adapter.tar.gz`) and verify again: it must fail, since nothing attests the new digest. Verify the original without `--predicate-type`: that fails too, because the default is SLSA provenance, which you never attested. A verifier must say *which* claim it requires.

> **Not executed in the reference run:** requires the release and attestation from Step 3. Expected behaviour per the [`gh attestation verify` manual](https://cli.github.com/manual/gh_attestation_verify): success on the original file, failure on the modified file, and failure without `--predicate-type`.

### Step 5 — Write the release notes and model card section (5 min)

Update the triage-v2 release notes (`gh release edit --notes-file`) or `MODEL_CARD.md` (Day 20) with: **what changed** (reviewed labels, 723 rows instead of 320, 90 steps instead of 30, and the confounds, Day 99); **evidence** (the predicate's suite lines, with links to the gate run and attestation); **known weaknesses** (the waived slice with its owner and follow-up, feature recall under direct injection, the one invalid label under hidden injection); **the challenger result** and why you're shipping the LLM anyway ("to practise the release process" is honest on synthetic data); and **out of scope** (auto-closing or acting on issues without a human).

## Reflect (20 min)

### Capstone rubric (self-assessment)

Score each row 0–2. **0** = missing. **1** = works, but only on your machine or with manual steps. **2** = automated in CI or code, and you've seen it fail when it should. Fifteen points or more is a strong Month 5. Anything at 0 becomes a Week 21 warm-up task.

| # | Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| 1 | Data hygiene | Train and eval drawn without checks | Exact dedup | Exact + near-dup + n-gram contamination checks, run in CI on data changes |
| 2 | Fine-tuning | No adapter | LoRA adapter trained | Tracked in MLflow with params, data hash and adapter; reproducible from config |
| 3 | Eval harness | Accuracy in a notebook | Reusable harness with scorers | + slices, intervals, dataset hashes, cached replies, unit tests |
| 4 | Safety suites | None | Attack suites run by hand | Clean and attack suites both gated, with floors for valid labels and PII |
| 5 | Gates | Point estimate threshold | Non-inferiority on overall accuracy | + significant-harm slices, floors, reviewed waivers, stale-waiver check |
| 6 | Gate meta-evaluation | Never tested | A known-bad was blocked once | Known-bad and known-good run automatically when the gate changes |
| 7 | CI tiers | None | One eval job | PR smoke, main full, nightly attack tiers, with caching and cost control |
| 8 | Release process | Adapter copied by hand | Release with notes | Reproducible packaging, gate on test, attestation, approval, stored results |
| 9 | Error analysis | Overall numbers only | Error table read | Coded failure taxonomy, label review queue, a fix confirmed on test |
| 10 | Honest reporting | Best number only | Intervals reported | + confounds, challenger, known weaknesses and out-of-scope uses in the notes |

### Month 5 self-assessment

Tick what you can do **without notes**.

**Concepts**

- [ ] Explain chat templates, assistant-only loss masking, and LoRA's parameter count and alpha/r scaling.
- [ ] Explain QLoRA (NF4, double quantization, paged optimizers), DPO, and when preference tuning hurts.
- [ ] Compare linear, SLERP, TIES and DARE merging; estimate memory for full fine-tuning, LoRA and QLoRA.
- [ ] Say why leaderboards mislead, describe LLM-judge biases, and measure agreement with Cohen's kappa.
- [ ] Explain why temperature 0 isn't fully deterministic, and what an attestation does and doesn't prove.

**Skills**

- [ ] Build a deduplicated, contamination-checked dataset, fine-tune with TRL and peft, and track it in MLflow.
- [ ] Run lm-evaluation-harness with a custom task, and an Inspect task with a scorer.
- [ ] Gate on an eval harness with slices, intervals and caching in GitHub Actions.
- [ ] Run an error-analysis loop that ends in a fix confirmed on held-out data.
- [ ] Package, gate, attest and promote a model release, and verify it as a consumer.

### Check your understanding

1. A colleague evaluates `output/adapters/triage-v3/`, then runs `tar czf` on that directory to publish it. Name two ways the published model might differ from the evaluated one, and how today's process prevents each.
2. An attestation verifies with `decision: pass`. Name two ways the model could still be worse than the release it replaced.
3. Why does the known-bad candidate lose only 3.7 points overall, and what does that say about overall-only gates?
4. The challenger beats triage-v2 everywhere. What does that tell you about the eval, and when might you still ship the LLM?
5. A teammate proposes `on: push: tags: ['triage-*']` instead of `workflow_dispatch`. What do you gain, and what must you add to keep it safe?

<details>
<summary>Answers</summary>

1. (a) The directory changed between evaluation and packaging (a retrain, an added file): evaluating the unpacked artifact and checking the weights fingerprint prevents it. (b) Non-reproducible packaging means the digest can't tell you later whether a deployed tarball holds the evaluated weights: reproducible packaging plus the attested digest pin it.
2. Any two of: a weak gate (wide margin, coarse slices, a waiver hiding real harm); a test set that no longer represents production or has been overfitted by many releases; gate code or waivers changed on the ref that ran; a compromised workflow attesting "pass" (the predicate is whatever it wrote); a failure no suite measures (latency, a new label, a new attack).
3. v2 is so much better on the other labels that the overall loss is small and its interval still reaches above zero. Only the slice check catches a model that has stopped doing one job, so overall-only gates let a model trade one group's quality for another's.
4. That the task, as our generator writes it, is lexically easy, so the eval may not measure the understanding real issues need. Ship the LLM if, on real data, it beats the challenger under the same gate, or if the task needs generation (summaries, structured fields) the classifier can't do, at an acceptable cost.
5. Automation: pushing the tag starts the gate. But anyone who can push a tag could then release, and a tag can point at any commit, including one with a weaker gate. Add a tag ruleset restricting who creates `triage-*` tags, a check that the tagged commit is on `main`, and keep the environment approval.

</details>

### Month 5 retrospective (journal)

In `ml-lab/journal/day-100.md`, write for 15 minutes without editing:

- **Start, stop, continue:** one study habit each.
- **The result that changed your mind** this month. Candidates: DPO making the model worse, spotlighting making injection worse, the labels-only fix that didn't hold, TF-IDF beating the fine-tune.
- **Your weakest rubric row**, and the specific practice you'll do in Week 21 to fix it.
- **One eval you'd add to a real LLM feature at work tomorrow**, the data it needs, and who would label it.
- **Confidence (1–5)** in: dataset preparation, LoRA fine-tuning, preference tuning, benchmark evals, task-specific evals and judges, safety evals, eval gates in CI, release engineering for models. Re-rate these at the end of Month 6.

### Study with NotebookLM

Create a **Month 5 review** notebook with your Days 96–100 journal entries, your release notes, this session, your `gate-report.md` and `predicate.json` (from `labs/week_20/output/capstone/`), and the [artifact attestations concept page](https://docs.github.com/en/actions/concepts/security/artifact-attestations) as a URL. Prompts:

1. "Act as a release reviewer. Read my gate report and release notes, and ask the five questions you'd want answered before approving."
2. "Quiz me with twelve mixed questions across Month 5, getting harder, and tell me which day to revisit for each miss."
3. "From my journal, list three ideas I keep returning to and three I've avoided, with one exercise for each avoided idea."

### What's next: Month 6 preview

Month 6 takes the model to production: **inference, serving and production infrastructure.**

- **Week 21 — Quantization and model formats (Days 101–105).** FP32 to INT4, GPTQ, AWQ, bitsandbytes, GGUF k-quants and llama.cpp, ending with a quantization eval matrix for *your* fine-tuned model, gated with this month's harness.
- **Week 22 — LLM serving engines (Days 106–110).** `llama-server` and Ollama, vLLM with continuous batching and multi-LoRA serving, TensorRT-LLM and SGLang, and benchmarking time to first token (TTFT) and time per output token (TPOT).
- **Week 23 — Production infrastructure (Days 111–115).** GPUs on Kubernetes, models as OCI artifacts, KServe with vLLM, cost planning, and on Day 114 model supply-chain security, where today's attestations are verified at deployment.
- **Week 24 — Final capstone (Days 116–120).** An end-to-end model product of your choice, evals first.

To prepare, promote at least one release through the gate: next month's experiments compare against its stored results.

## Stretch goals (optional)

1. **Gate meta-evaluation in CI.** Add a job to `eval-tiers.yml`, triggered when the harness, `release.py` or the waivers file change, that gates the release against itself (must pass) and three known-bad variants (overall, slice, floor; each must fail).
2. **Trusted builder and provenance.** Move gate and attest into a reusable workflow, add SLSA provenance in the training workflow, and require both predicate types when verifying ([SLSA Build Level 3 with reusable workflows](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/increase-security-rating)).
3. **A larger model through the same gate.** Train Day 89's Qwen3 QLoRA recipe on a cloud GPU, publish it as a pre-release, and gate it against triage-v2 and the TF-IDF challenger. Does size close the feature-slice gap? Record the cost.

## Further reading

- GitHub Docs, [Artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations) and [Using artifact attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations). Read the warning that attestations aren't a guarantee of security.
- GitHub CLI, [`gh attestation verify`](https://cli.github.com/manual/gh_attestation_verify), especially "Additional policy enforcement" on which fields a workflow can and can't forge.
- [actions/attest](https://github.com/actions/attest) README: custom predicates, permissions and storage.
- [SLSA security levels](https://slsa.dev/spec/v1.0/levels), and the [in-toto attestation framework](https://github.com/in-toto/attestation).
- [Reproducible Builds](https://reproducible-builds.org/), the motivation and techniques behind reproducible packaging.
- GitHub Docs, [Deployments and environments](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments): required reviewers, prevent self-review and deployment branches.
- Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/), still the best short case for everything in Weeks 19 and 20.

## New terms

artifact attestation, attestation subject, attestation predicate, predicate type, Sigstore, transparency log, trusted builder, reproducible packaging, environment protection rule, pre-release
