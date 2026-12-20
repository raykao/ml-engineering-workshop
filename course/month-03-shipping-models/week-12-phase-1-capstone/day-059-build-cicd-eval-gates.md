# Day 59 — Build: CI/CD with eval gates, attestations, deployment, monitoring

> **Month 3 · Week 12 · Session 59 of 120** · ~2 hours
> **Prerequisites:** Day 19 (GitHub Actions for ML), Day 45 (attestations), Day 49 (rollouts), Day 53 (drift), Day 54 (retraining), Day 58 (your manifests and smoke test)
> **You will leave with:** a GitHub Actions workflow in which a failing eval gate prevents an image from existing, the image digest is attested and the attestation is verified before deployment, a post-deploy smoke test rolls back on failure, and a label-free monitor that alerts when traffic drifts.

## Learning objectives

- **Design** a CI/CD workflow for a model with the order *test, train and gate, build and attest, approve and deploy, smoke test*, and **justify** the order.
- **Run** the eval gate as a CI step whose exit code is the control, and **publish** its report.
- **Apply** least-privilege workflow permissions: read-only by default, with the attestation scopes only on the job that needs them.
- **Explain** what an artifact attestation proves, what it does not, and where verification happens.
- **Build** a label-free monitor from prediction logs, with thresholds read from `evals.yaml`, and **show** it alerting on drifted traffic.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:40 | Learn | The workflow, the gate in CI, attestations, deployment, monitoring |
| 0:40–1:40 | Build | Run the lab; read the workflow; build yours |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Where in a CI/CD pipeline would you put a check that "the model is good enough", and why *before* the image build rather than after?
2. What problem do artifact attestations solve that a checksum does not?
3. A model monitor has no labels. Which two signals can it still watch?

<details>
<summary>Answers</summary>

1. Before the image is built: if the gate fails, no image with a tag exists to be deployed by accident, and you do not spend time building and pushing an artifact you will throw away. Anything after the build is a control on something that already exists.
2. A checksum tells you the bytes are the ones someone *claimed*; an attestation is a signed statement of *who built them, from which source and in which workflow run*, verifiable with a trust root you do not have to run yourself. The checksum answers "are these the bytes?"; the attestation answers "where did these bytes come from?".
3. The **distribution of the model's scores** and the **flag rate** (the share of predictions above the decision threshold), plus the distributions of the input features. All can be computed from predictions alone; quality metrics need labels, which arrive later.

</details>

## Learn (30 min)

### The pipeline, and why in this order

[`workflows/ci-cd.yml`](../../../labs/week_12/workflows/ci-cd.yml) has five jobs:

```text
 test ──> train-and-gate ──> build-and-attest ──> deploy ──> (smoke test, rollback)
                                  │                  │
              push to main only ──┘                  └── `production` environment (human approval)
```

| Job | What it does | Why here |
| --- | --- | --- |
| `test` | `ruff` and `pytest` on the capstone code | Cheap; fails fast |
| `train-and-gate` | Validate data, train and package, run the eval gate, upload the bundle and gate report | The gate runs on every pull request, so a reviewer sees the verdict before merge |
| `build-and-attest` | Re-verify checksums, assemble the context, build and push the image to GHCR, attest it | Runs only on `main`; the image exists only if the gate passed |
| `deploy` | Verify the attestation, `kubectl apply` by digest, wait for the rollout, smoke test, roll back on failure | Runs in the `production` environment, which can require a human approval |

Three details carry most of the value:

1. **The artifact crosses a job boundary, so it is re-verified.** The bundle is uploaded by one job and downloaded by another; `sha256sum -c SHA256SUMS` in the second job proves the bytes are the ones the gate approved.
2. **Deployment is by digest.** `build-and-attest` outputs the image *digest*; the deploy job substitutes `registry/image@sha256:…` into the manifest. A tag can move; a digest cannot.
3. **Concurrency:** the workflow cancels superseded pull-request runs, but never cancels a run on `main`: you do not want to abort a half-finished rollout because another commit landed.

> **In production:** the gate job trains the model in CI. For a model that takes hours, you would instead *promote* a bundle produced by a training pipeline (Day 54) and run only the gate and the build in this workflow. The structure is the same; the first step changes.

### The gate in CI

The gate is a command with an exit code:

```bash
uv run python -m labs.week_12.eval_gate \
  --bundle out/bundle --reference out/parity_reference.npy --report out/gate.json
```

It prints a Markdown table, appends it to `$GITHUB_STEP_SUMMARY` when that variable exists (so the verdict appears on the run's summary page) and exits `1` on any failed check. GitHub Actions treats a non-zero exit as a failed step, which fails the job, which skips every downstream job (their `needs:` is not met). That chain is the entire control; there is no separate "approval" API to learn.

> **Where it breaks:** a gate that only runs on the pull request can be skipped by pushing directly to `main`. Protect the branch (required status checks, no force pushes) so that the checks are not advisory. A control that can be bypassed by the person it constrains is a suggestion.

### Least privilege

The workflow sets `permissions: contents: read` at the top. Only `build-and-attest` asks for more:

| Permission | Why |
| --- | --- |
| `packages: write` | Push the image to GitHub Container Registry |
| `id-token: write` | Request the short-lived OpenID Connect token that Sigstore exchanges for a signing certificate |
| `attestations: write` | Store the attestation with the repository |
| `artifact-metadata: write` | Let `actions/attest` record the artifact's storage location (the setting used in Day 45) |

Training and testing never get those scopes, so a compromised dependency in the test job cannot mint a signed attestation.

### Attestations, in one paragraph

On Day 45 you met **artifact attestations**: `actions/attest` asks Sigstore for a short-lived certificate bound to this workflow run's identity, signs a **SLSA build provenance** statement ("this digest was built from this repository, commit and workflow"), and stores it. `gh attestation verify oci://IMAGE@DIGEST --repo OWNER/REPO` checks the signature, the certificate chain and that the claimed repository matches. The deploy job runs exactly that before touching the cluster. Two limits to say out loud on demo day:

- An attestation proves **provenance**, not **quality**. It tells you the image came from your repository's workflow at a given commit. It is the *gate inside that workflow* that tells you the model was good, so verifying the attestation is meaningful only if the workflow itself is protected (reviewed changes, protected branch). To pin *which* workflow is acceptable, `gh attestation verify` also accepts `--signer-workflow`.
- Verification in a script is **advisory** unless something enforces it. The stronger pattern is an admission controller in the cluster that refuses images without a valid attestation (see GitHub's documentation on enforcing attestations in Kubernetes).

### Deployment: what this workflow assumes

The deploy job uses a kubeconfig secret (`KUBE_CONFIG`) for a service account restricted to the `capstone` namespace. That is the simplest thing that works and a reasonable demo, but know its costs: a long-lived credential in a secret, and a GitHub-hosted runner that needs network access to your API server. In production the usual alternatives are (a) **GitOps**: CI commits the new digest to a config repository and Argo CD or Flux pulls it into the cluster, so no credential leaves the cluster, or (b) cloud **OIDC federation**, where the job exchanges its GitHub token for short-lived cloud credentials.

### Monitoring: what to watch without labels

[`monitor.py`](../../../labs/week_12/monitor.py) reads the service's **prediction log** (JSON lines with a probability and a decision per request, written by the Day 50 observability layer) and compares it with the reference scores. It judges:

| Signal | Threshold in `evals.yaml` | Severity |
| --- | --- | --- |
| Score PSI (population stability index, Day 53) | ≥ 0.10 watch, ≥ 0.25 alert | watch or alert |
| Flag rate change (share above the decision threshold) | absolute change > 0.15 | alert |
| Per-feature PSI, when the log carries inputs (`log_inputs=True`; off by default for privacy) | ≥ 0.25 | alert |
| Window size | fewer than 500 rows | "not judged" |

The last row is a design choice worth copying: a PSI computed on 50 rows is mostly noise, so the monitor says so rather than raising an alert.

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_12/day_059_build_cicd_monitoring.py
```

About two minutes. (The workflow itself runs only on GitHub; this lab exercises every command it calls.)

### Step 2: the workflow's shape

```text
test               needs=[]                                 permissions={'contents': 'read'}
train-and-gate     needs=test                               permissions={'contents': 'read'}
build-and-attest   needs=train-and-gate                     permissions={'contents': 'read', 'packages': 'write', 'id-token': 'write', 'attestations': 'write', 'artifact-metadata': 'write'}
deploy             needs=['train-and-gate', 'build-and-attest'] permissions={'contents': 'read'}
actionlint exit code: 0
```

`actionlint` (a static checker for workflows) is clean. A clean lint is *not* a working workflow: this one has **not been run on GitHub** in the reference build, so expect to debug the first real run (repository settings, the `production` environment, the `KUBE_CONFIG` secret, GHCR package visibility).

### Step 3: the gate as a CI step

```text
--- candidate 'good': exit code 0
### Release gate: PASS
--- candidate 'shuffled': exit code 1
### Release gate: FAIL
| AUC | **FAIL** | 0.5020 | >= 0.68 |
| AUC lower bound (95% CI) | **FAIL** | [0.4841, 0.5224] | low >= 0.65 |
| beats heuristic baseline | **FAIL** | 0.5020 vs 0.5903 | margin >= 0.08 |
| behavioural tests | **FAIL** | 5/10 pass | all pass |
```

Exit code `0` and `1` are exactly what the workflow step sees.

### Step 4: what can be verified without GitHub

The lab runs `sha256sum -c SHA256SUMS` on the good bundle (`MODEL_CARD.md: OK`, `manifest.json: OK`, `model.onnx: OK`) and *states* that the attestation step is not executed locally: it needs GitHub's OIDC token and Sigstore. Do not claim you verified an attestation you never produced. When you push your workflow, run the verification yourself:

```bash
gh attestation verify oci://ghcr.io/OWNER/REPO/failure-predictor@sha256:DIGEST --repo OWNER/REPO
```

### Step 5: monitoring, with traffic replayed through the real API

The lab serves the model in-process, replays 1,500 requests of normal traffic and then 1,500 of the drifted dataset through `POST /v1/predict`, collects the prediction log and runs the monitor each time. (The "normal" window is the most recent part of the same dataset the model trained on, so it is an easy control, not a fair test of generalisation.)

```text
== normal traffic: 1500 logged predictions
monitor status: ok  (rows=1500)
  score PSI 0.003, KS p=1
  flag rate 0.468 -> 0.475

== drifted traffic: 1500 logged predictions
monitor status: ALERT  (rows=1500)
  score PSI 0.196, KS p=6e-33
  flag rate 0.468 -> 0.645
  [watch] score PSI: 0.196 >= 0.1
  [alert] flag rate: 0.468 -> 0.645 (|change| > 0.15)
  [alert] feature runner_os: PSI 0.347
  [alert] feature branch_type: PSI 0.277
```

Read it carefully. The *score* PSI (0.196) only reaches **watch**; it is the **flag rate** (+17 points) and the feature-level PSI for `runner_os` and `branch_type` that raise alerts. Two lessons: the score distribution is a blunt aggregate that can hide a shift in a categorical feature, and the KS test's p-value (6e-33) is overwhelming at this sample size regardless of whether the shift matters, which is why PSI and effect sizes, not p-values, set the thresholds (Day 53). The final case is a 50-row window:

```text
monitor status: watch  (rows=50)
  [watch] window: only 50 rows (< 500); not judged
```

Note what this monitor does *not* tell you: whether the model got *worse*. Drift is a reason to look and, per Day 54, perhaps to retrain; confirming damage needs labels. The Day 54 `retrain.yml` can be triggered by a `repository_dispatch` event, so the monitor's CLI (`python -m labs.week_12.monitor --log LOG --bundle BUNDLE`) exits 1 on ALERT, so a scheduled job could fire it; this lab does not wire that up.

### Step 6: build your CI/CD

Create `.github/workflows/ci-cd.yml` in your `ml-lab` repo from the reference, adapting paths, the image name and your gate. Acceptance criteria:

| # | Criterion | How you will demo it |
| --- | --- | --- |
| 1 | `actionlint` passes on the workflow | The command output |
| 2 | The gate runs on pull requests; a deliberately bad model turns the check red and **no image is pushed** | A PR with the red check |
| 3 | Default permissions are read-only; only the build job can write packages and attestations | The workflow YAML |
| 4 | The image is attested and `gh attestation verify` passes for its digest | The command output |
| 5 | Deploy is by digest, behind an environment with required reviewers | The approval screen |
| 6 | A failing smoke test triggers a rollback | A run where you broke it on purpose |
| 7 | The monitor alerts on drifted data using thresholds from `evals.yaml` | The monitor output |

If you cannot run on GitHub (no repository or no cluster), do criteria 1, 3 and 7 and mark the rest "not executed" with the reason.

### Extension tasks

1. Add a `repository_dispatch` step (or a scheduled workflow) that runs the monitor and sends `drift-detected` to trigger the Day 54 retrain workflow when it exits non-zero.
2. Add the **champion non-inferiority check** to the CI gate by saving each released bundle as a workflow artifact, downloading the last one in the gate job and passing it with `--champion`.
3. Replace the kubeconfig secret with GitOps: have the workflow commit the new digest into a `deploy/` directory and describe how Argo CD or Flux would apply it.

## Reflect (15 min)

### Check your understanding

1. Why is the gate placed before the image build rather than after?
2. What does `gh attestation verify` prove, and what does it not?
3. Why do only some jobs get `id-token: write`?
4. The monitor's score PSI was 0.196, below the 0.25 alert threshold, but the monitor reported ALERT. Why is that not a contradiction?
5. Why does the monitor refuse to judge a 50-row window?

<details>
<summary>Answers</summary>

1. So that a model that fails its evals never produces a deployable artifact, and no time is spent building it. The workflow's dependency graph (`needs:`) turns a failed step into "no image".
2. It proves the image digest was produced by a specific repository and workflow run, signed via Sigstore. It does not prove the model is good (the gate does) and it is only as trustworthy as the workflow's protections; verification must also be *enforced* (in an admission controller, or by deploy tooling that refuses on failure) to have teeth.
3. The OIDC token is what lets a job obtain a signing certificate. Restricting it to the build job means a compromised test dependency cannot produce a valid attestation. Least privilege applies to CI as much as to a cluster.
4. The monitor judges several signals independently and escalates on the worst. The flag-rate change and two feature PSIs exceeded their alert thresholds; the score PSI only reached "watch". Alerts are per-signal.
5. With few rows, PSI and flag-rate changes fluctuate from sampling noise alone. Alerting on noise teaches people to ignore the alert; saying "not judged" is honest and cheap.

</details>

### Journal prompt

In `ml-lab/journal/day-059.md`: *"Which control in my pipeline could I bypass if I were in a hurry, how, and what would I change so that I could not?"*

### Study with NotebookLM

Add to your Week 12 notebook:

- this session file,
- [`ci-cd.yml`](../../../labs/week_12/workflows/ci-cd.yml), [`eval_gate.py`](../../../labs/week_12/eval_gate.py) and [`monitor.py`](../../../labs/week_12/monitor.py) (upload the files),
- [GitHub: Artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations) and [SLSA provenance](https://slsa.dev/provenance/v1) (as URLs).

Prompts to run:

1. "Compare GitOps deployment (Argo CD or Flux) with a CI job that runs `kubectl apply`, for a model service."
2. "What would an attacker need to compromise to get a malicious model deployed in this pipeline, and which control stops each step?"
3. "Design an alert policy for model drift that avoids both alert fatigue and silent decay."

## Stretch goals (optional)

- Add a **canary** step: deploy the new digest as a second Deployment behind the same Service with a small share of replicas, run the monitor on its predictions alone and promote only if it is quiet (Day 54).
- Sign the *bundle* (not just the image) with `actions/attest` and verify `model.onnx` in the deploy job (Day 45).
- Add `pytest` and `actionlint` as required status checks and describe the branch protection that enforces them.

## Further reading

- [GitHub Docs: Artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations).
- [GitHub Docs: Enforce artifact attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/enforce-artifact-attestations).
- [`actions/attest`](https://github.com/actions/attest).
- [SLSA: Build provenance v1](https://slsa.dev/provenance/v1).
- [Google SRE Workbook: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/).

## New terms

**CI/CD gate**, **build provenance**, **admission control for artifacts**, **GitOps**, **flag rate**, **label-free monitoring**
