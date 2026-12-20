# Day 119 — Deploy with CI/CD, monitoring, eval gates and rollback

> **Month 6 · Week 24 · Session 119 of 120** · ~2 hours · **Final capstone, day 4 of 5**
> **Prerequisites:** Day 118 (a signed release and model image), Day 113 (large language model (LLM) serving on Kubernetes), Day 109 (serving metrics), Month 4 Weeks 15–16 (monitoring, CI/CD (continuous integration and delivery) for models)
> **You will leave with:** a model deployed to Kubernetes by digest from a model image, Prometheus recording and alert rules tested with `promtool`, a post-deploy eval gate that catches a healthy-but-wrong model, a measured rollback, and a deploy workflow that refuses unverified releases

## Learning objectives

- **Deploy** a model as data: a server image plus a model image mounted as an image volume, both pinned by digest, so a release is one field.
- **Verify** a release's provenance, eval attestation and signature before it reaches the cluster.
- **Gate** a rollout on task quality measured against the live endpoint, and explain why probes can't do that job.
- **Monitor** an LLM server with recording rules and alerts, and map them to vLLM's metrics for a GPU (graphics processing unit) deployment.
- **Roll back** automatically on a failed gate, and measure how long the bad model served.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Weeks 22–23 and Month 4 |
| 0:10–0:30 | Learn | Model as data; three layers of checks; LLM metrics; rollback |
| 0:30–1:45 | Build — Deploy, gate, roll back | Run the reference on kind, read the gate and the metrics, break it, read the deploy workflow |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

1. Day 109: define TTFT (time to first token) and TPOT (time per output token). Which one does a classification endpoint that returns two tokens care about?
2. Day 113: what does a readiness probe on `llama-server`'s `/health` endpoint tell you, and what doesn't it?
3. Month 4: what does `kubectl rollout undo` actually change, and where does the previous version come from?
4. Day 112: why mount a model from an image instead of baking it into the server image?
5. Day 118: the release's image digest is reproducible. What does that let the deploy step check?

<details>
<summary>Answers</summary>

1. TTFT is the time from request to the first generated token (queueing plus prefill); TPOT is the average time between later tokens (decode). With a 68-token prompt and a two-token answer, nearly all of the latency is TTFT; TPOT barely matters.
2. That the process is up and the model is loaded (`/health` returns 503 while loading, 200 when ready). It says nothing about whether the model's answers are any good.
3. It replaces the Deployment's pod template with the template of the previous ReplicaSet revision, which starts a normal rolling update. Previous templates are kept as scaled-down ReplicaSets, up to `revisionHistoryLimit`.
4. The server image and the model change at different rates and are owned by different teams. With separate images, a model release changes one field (the model image digest), the server image is shared and cached, and each can be signed, scanned and rolled back independently.
5. That the image it's about to deploy contains exactly the signed release files: rebuild the image from the verified release directory (or compare the layer's file digest with `SHA256SUMS`) and compare digests. A signature on the files and a digest on the image then describe the same bytes.

</details>

## Learn (20 min)

### A release is one field

The Deployment in [`deploy/triage-server.yaml`](../../../labs/week_24/deploy/triage-server.yaml) runs the official llama.cpp server image (`ghcr.io/ggml-org/llama.cpp:server-b13499`) and mounts the model from Day 118's model image:

```yaml
volumeMounts:
  - {name: model, mountPath: /models, subPath: models, readOnly: true}
volumes:
  - name: model
    image:
      reference: MODEL_IMAGE   # replaced with <registry>/triage-model@sha256:… at deploy time
      pullPolicy: IfNotPresent
```

Image volumes (Kubernetes Enhancement Proposal [KEP-4639](https://github.com/kubernetes/enhancements/issues/4639)) went generally available (GA) in Kubernetes 1.36, the AKS (Azure Kubernetes Service) default as of December 2026. The kubelet pulls the image with the container runtime's normal machinery (registry credentials, caching, `imagePullSecrets`) and mounts its filesystem read-only. `subPath: models` mounts the image's `models/` directory, so the file appears at `/models/model.gguf`.

Everything else in the manifest is ordinary hardening: non-root user, read-only root filesystem, all capabilities dropped, no service account token, requests and limits. The one LLM-specific detail is the **startup probe** with `failureThreshold: 60` × `periodSeconds: 2`: model loading takes seconds for 100 MiB and minutes for 40 GiB, and you don't want the liveness probe killing a pod that's still reading weights.

Because the model is a separate image pinned by digest, **a release is one field**: the volume's `image.reference`. Rolling forward patches that field; rolling back restores it. The server image changes on its own schedule, with its own gate.

### Three layers of checks, and what each can't see

| Layer | Checks | Catches | Blind to |
| --- | --- | --- | --- |
| Before deploy (in the workflow) | Build provenance attestation, eval-report attestation, model signature, checksums | Tampered files, images not built by the release workflow, releases whose offline gate failed | Anything about this cluster: config, runtime, hardware, traffic |
| Kubernetes probes | `/health` on startup, readiness, liveness | Crashes, failed loads, hangs | Whether the answers are right |
| **Post-deploy eval gate** | The held-out test sets, sent to the live Service through the same client as production | The wrong model, a broken chat template, a runtime upgrade that changes tokenization, a mis-set flag | Drift that happens *after* the deploy |

The third row is the point of today. A Deployment that serves the wrong model is, as far as Kubernetes is concerned, perfectly healthy: the process starts, the model loads, `/health` returns 200, the rollout "succeeds". Only a task-level check can tell, so the **post-deploy gate** ([`post_deploy_gate.py`](../../../labs/week_24/post_deploy_gate.py)) runs the 80 test items against the live endpoint and applies the spec's `serving` section (accuracy, format compliance, p95 latency, error rate). Its exit code drives the rollback. Run on a schedule with `--limit 20`, the same command is a **canary eval**, which covers the fourth column's gap.

> **Infra analogy.** It's a smoke test after a deploy, and an `AnalysisTemplate` in Argo Rollouts or Flagger's metric checks would host it the same way. **Where it breaks:** a web smoke test checks that the endpoint *responds*; an eval gate checks that it responds *correctly on a labelled sample*, so it needs a held-out dataset, a metric with a threshold, and enough items for the threshold to mean something. With 80 items, an accuracy bound of 0.85 has about ±7 points of sampling noise; a 20-item canary is a tripwire for disasters, not a measurement.

### What to monitor on an LLM server

Day 109 defined the user-facing metrics. On the server side, the useful signals are throughput (tokens per second, prompt and generated separately), per-token latency for prefill and decode, the queue (requests waiting for a slot) and, on GPUs, the KV-cache (key–value cache) utilisation that decides when the queue starts growing. The two servers expose them differently:

| Signal | llama-server (`--metrics`) | vLLM (`/metrics`) |
| --- | --- | --- |
| Generated tokens | `llamacpp:tokens_predicted_total` (counter) | `vllm:generation_tokens_total` (counter) |
| Prompt tokens | `llamacpp:prompt_tokens_total` | `vllm:prompt_tokens_total` |
| Decode time per token | `llamacpp:tokens_predicted_seconds_total` ÷ tokens (mean only) | `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds` (histograms) |
| Time to first token | — (measure client-side) | `vllm:time_to_first_token_seconds` (histogram) |
| Queue | `llamacpp:requests_deferred` (gauge) | `vllm:num_requests_waiting` (gauge), `vllm:request_queue_time_seconds` (histogram) |
| KV-cache pressure | — | `vllm:kv_cache_usage_perc` (gauge, 0–1) |

llama-server gives you counters and two gauges, so the reference's **recording rules** ([`monitoring/rules.yml`](../../../labs/week_24/monitoring/rules.yml)) compute rates and *means*: `triage:generated_tokens:rate5m`, `triage:time_per_output_token_seconds:mean5m`, `triage:prompt_seconds_per_token:mean5m` and `triage:requests_deferred:max`. With vLLM, replace the means with `histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))`, which is what an SLO (service level objective) on TTFT needs, and alert on `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc` together: a full KV cache with a growing queue means scale out; a full cache with no queue is just efficient batching. Those are the same two signals Day 113's KEDA (Kubernetes Event-Driven Autoscaling) scaler used.

The **alerts** are: `TriageServerDown` (scrape fails for 2 minutes), `TriageQueueBacklog`, `TriageSlowDecode` (mean TPOT above 100 ms for 10 minutes), and two for the canary: `TriageCanaryAccuracyLow`, on a `triage_canary_accuracy` gauge pushed by the scheduled canary through a Pushgateway, and `TriageCanaryMissing`, `absent()` for 2 hours, because a canary that silently stopped running looks exactly like a healthy one. `rules_test.yml` tests every rule with `promtool test rules`, and CI runs it.

### Rollback, and its limits

`kubectl rollout undo` restores the previous ReplicaSet's pod template, which for this Deployment means the previous model digest. It's fast because the old image is usually still cached on the node. Three limits to know:

- **No previous revision on the first deploy.** `rollout undo` fails with "no rollout history found"; your runbook needs a known-good digest to fall back to (the previous release tag).
- **Undo is one step.** A second `undo` goes *forward* again, to the bad revision (the revisions swap). For anything further back, use `rollout undo --to-revision=N` or, better, redeploy a known-good release tag through the same pipeline, so the gate runs again.
- **Only what's in the pod template rolls back.** A ConfigMap the server reads (a changed system prompt, a sampling parameter) isn't versioned with the Deployment. Put model-affecting configuration in the pod template, or in the release.

> **In production.** For a large model, replace the all-at-once switch with a **canary rollout**: a second Deployment (or an Argo Rollouts canary) gets a few per cent of traffic through Gateway API `HTTPRoute` weights, the eval gate and the live SLOs are checked on it, and only then is traffic shifted. A 40 GiB model also changes the economics of rollback: if the old image has been evicted from the node, "undo" is a multi-minute pull. Keep the previous release pre-pulled (Day 112's cold-start math) on the node pool.

## Build (75 min) — Deploy, gate, roll back

### Step 1 — Run the deployment on kind (5 min, runs ~2 minutes)

```bash
uv run python labs/week_24/day_119_deploy.py      # KEEP=1 keeps the cluster afterwards
```

[`day_119_deploy.py`](../../../labs/week_24/day_119_deploy.py) runs the same sequence as the deploy workflow, on a local kind cluster `ml-m06` (Kubernetes 1.37, containerd 2.3) with a registry on `localhost:18650`, using the Week 23 helpers. It needs Day 118's release and Week 21's base-model GGUF (llama.cpp format) file, and it deletes the cluster and registry at the end.

### Step 2 — Verify, publish, deploy (10 min)

```text
model_signing verify: Verification succeeded
v1.0.0: localhost:18650/capstone/triage-model@sha256:93f390ba4926a941a39e774dcc9ffd00368c90b0a3cb2a735ad96603e03c0cee  (model.gguf)
v1.1.0: localhost:18650/capstone/triage-model@sha256:3db41bed8348c10f27d44fd2d7e12943ee2d6b4604aa0eda7df189f858195d12  (smollm2-135m-instruct-Q4_K_M.gguf)
v1.0.0 rebuilt from the release directory has Day 118's digest: sha256:93f390ba4926
cluster and images ready: 49 s
v1.0.0 ready in 2.6 s
```

Four things happened in order. The script refused to continue unless the signature verified. It published two releases: v1.0.0 from Day 118's signed directory, and v1.1.0, a deliberately broken release in which someone packaged the *base* model's GGUF from Week 21 instead of the fine-tune. It checked that rebuilding v1.0.0 from the release directory gives exactly Day 118's digest, which is what makes "deploy by digest" and "verify the signature of the files" the same release. And it applied the Deployment with the v1.0.0 digest substituted for `MODEL_IMAGE`: 2.6 s from apply to ready, because a 100 MiB model loads almost instantly.

### Step 3 — The post-deploy gate passes (10 min)

```text
### Post-deploy gate (v1.0.0): PASS
| serving | accuracy          | 0.9875 | >= 0.85 | pass |
| serving | format_compliance | 1      | >= 0.95 | pass |
| serving | p95_latency_ms    | 212.6  | <= 1500 | pass |
| serving | error_rate        | 0      | <= 0    | pass |
```

The accuracy matches Day 118's offline evaluation of the same file (0.9875), so the cluster's server build (`server-b13499`) behaves like the binary that evaluated it (b13526) on this task. That's not guaranteed: a llama.cpp upgrade can change chat-template handling, and the gate would catch it. p95 is higher than on Day 118 (213 ms vs 139 ms) because the pod has a 2-CPU (central processing unit) limit and runs with 2 threads.

> **Watch out.** The gate reaches the Service through `kubectl port-forward`, which connects to *one* pod. With several replicas, a mixed rollout could pass the gate on the good pod. In production, run the gate as a Kubernetes Job inside the cluster against the Service, or through the gateway, and only after `rollout status` reports every replica updated.

### Step 4 — Read the metrics (10 min)

```text
up{job='triage-server'}                          ['1']
triage:generated_tokens:rate5m                   ['0.5604893333333333']
triage:time_per_output_token_seconds:mean5m      ['0.006009760608587258']
triage:prompt_seconds_per_token:mean5m           ['0.004003275628735357']
triage:requests_deferred:max                     ['0']
rule health: {'ok'}  firing: []
```

Prometheus ([`deploy/prometheus.yaml`](../../../labs/week_24/deploy/prometheus.yaml), `prom/prometheus:v3.17.0`, Kubernetes service discovery) scraped the server during the gate. The numbers tell you about this workload: 4.0 ms per prompt token against 6.0 ms per generated token (prefill processes tokens in parallel, so it's cheaper per token). Each request carries about 68 prompt tokens and generates 2, so even though llama-server skips the system-prompt prefix already cached in the slot (`cache_prompt` is on by default; `llamacpp:prompt_tokens_total` counts only tokens actually processed, and recent builds also export `llamacpp:prompt_tokens_cached_total`, from which you can record a prefix-cache hit ratio), prefill dominates the server's time. Optimising decode (speculative decoding, Day 108) would buy nothing here; a shorter prompt or more prefix caching would. All rules evaluated (`health: ok`) and none fired.

Check the rules the way CI does:

```bash
docker run --rm -v "$PWD/labs/week_24/monitoring:/w:ro" -w /w --entrypoint promtool \
  prom/prometheus:v3.17.0 test rules rules_test.yml
```

> **Not executed in the reference run:** requires an AKS cluster with Azure Monitor managed service for Prometheus. There the scrape is a `PodMonitor` in API group `azmonitoring.coreos.com/v1` (the managed add-on deliberately ignores `monitoring.coreos.com` resources), and the rules become a Prometheus rule group (`az alerts-management prometheus-rule-group create`, or the [`prometheusrule.yaml`](../../../labs/week_24/monitoring/prometheusrule.yaml) form for clusters running the Prometheus Operator). Expected behaviour per [Microsoft Learn: custom scrape jobs with custom resource definitions (CRDs)](https://learn.microsoft.com/en-us/azure/azure-monitor/containers/prometheus-metrics-scrape-crd).

### Step 5 — Ship the wrong model (10 min)

```text
v1.1.0 rollout 'succeeded' in 3.0 s: every probe is green
### Post-deploy gate (v1.1.0): FAIL
| serving | accuracy          | 0     | >= 0.85 | **FAIL** |
| serving | format_compliance | 0     | >= 0.95 | **FAIL** |
| serving | p95_latency_ms    | 247.6 | <= 1500 | pass     |
| serving | error_rate        | 0     | <= 0    | pass     |
```

**What just happened?** The script patched one field, the model image reference, to v1.1.0. Kubernetes did a textbook rolling update: the new pod started, loaded the model, passed its startup and readiness probes, took traffic, and the old pod was removed. `rollout status` reported success in 3.0 s. Every infrastructure signal was green, and latency and error rate were fine. Meanwhile, every single answer was wrong: the base model replies in sentences ("The issue is likely related to…", as on Day 116), so not one reply parsed as a label. Only the eval gate noticed.

This is the failure mode the whole capstone is built around. A "wrong model" deploy is common in practice: a misnamed file, a tag that points to last month's artifact, an export of the base instead of the merged weights. It is invisible to everything except a check that knows the task.

### Step 6 — Roll back and re-gate (10 min)

```text
### Post-deploy gate (after rollback): PASS
| serving | accuracy          | 0.9875 | >= 0.85 | pass |
| serving | format_compliance | 1      | >= 0.95 | pass |
| serving | p95_latency_ms    | 249.7  | <= 1500 | pass |
| serving | error_rate        | 0      | <= 0    | pass |

REVISION  CHANGE-CAUSE
2         v1.1.0 (wrong GGUF packaged)
3         v1.0.0 (Day 118 release)

serving: localhost:18650/capstone/triage-model@sha256:93f390ba4926…
undo 2.9 s; bad deploy -> recovered 47.7 s
total 128 s
```

`rollout undo` took 2.9 s. Notice the history: the v1.0.0 template that was revision 1 is now revision 3. Undo doesn't go *back* in the numbering; it creates a new revision from the old template, and revision 1 disappears. The change-cause annotation is how you can still tell what each revision is.

The number that matters is **47.7 s from bad deploy to recovered**: rollout, a full 80-item gate, undo, and a second gate. For that whole time the bad model was serving. The gate's duration is your exposure window, which is the argument for a canary (a small share of traffic sees the bad model) and for a gate fast enough to run before traffic is shifted. Write this number in your write-up.

### Step 7 — Read the deploy workflow (15 min)

[`capstone-deploy.yml`](../../../labs/week_24/workflows/capstone-deploy.yml) is run by hand (`workflow_dispatch`) with a release tag. It uses the `production` environment, which holds the Azure federated credential and can require a reviewer, and a `concurrency` group with `cancel-in-progress: false`, so two deploys never interleave and none is killed half-way. Its job permissions are read-only except `id-token: write` for Azure login. The steps:

1. **Resolve** the tag to a digest with `oras resolve`; everything after uses the digest.
2. **Verify build provenance**: `gh attestation verify oci://$IMAGE@$DIGEST --repo … --signer-workflow <repo>/.github/workflows/capstone-release.yml --source-ref refs/tags/$TAG --deny-self-hosted-runners`. An image pushed by hand, from another workflow, or from a branch fails here.
3. **Verify the eval report**: the attestation with the eval-report predicate type must exist and its predicate must have `gate_passed == true` (`jq -e`).
4. **Verify the model signature** of the release files with `model_signing verify sigstore`, requiring the release workflow's identity at this tag, then `sha256sum -c`.
5. **Log in to Azure** with OIDC (OpenID Connect; `azure/login@v3`, no client secret), get credentials with `azure/aks-set-context@v5` and kubelogin.
6. **Deploy pinned by digest**, annotate the change cause with tag, digest and run ID, and wait for `rollout status`.
7. **Post-deploy gate** against the Service through a port-forward; its table goes to the job summary.
8. **Roll back** if, and only if, the gate step failed (`if: failure() && steps.gate.conclusion == 'failure'`), then write the rollout history to the summary and fail the run with `::error::`. A failure in steps 1–6 doesn't roll back, because nothing new was serving yet.

All inputs reach shell scripts through `env:` rather than `${{ }}` interpolation, so a crafted tag name can't inject commands. The workflow passes `actionlint`.

> **Not executed in the reference run:** requires an AKS cluster on Kubernetes 1.36+, an Entra ID app with a federated credential for the `production` environment, and a release created by `capstone-release.yml`. The same sequence was executed on kind in Steps 2–6. Expected behaviour per [Azure Login action](https://github.com/Azure/login) and [`gh attestation verify`](https://cli.github.com/manual/gh_attestation_verify). The federated credential's subject is `repo:<owner>/<repo>:environment:production` for repositories created before 2026-07-15; newer repositories use the immutable form `repo:<owner>@<ownerId>/<repo>@<repoId>:environment:production`.

> **Not executed in the reference run:** requires a GPU node pool. For a vLLM deployment, the release is a safetensors directory instead of a GGUF (Day 118), the server is a `vllm/vllm-openai` image with `nvidia.com/gpu` requests (Day 111), and the monitoring uses the vLLM column of the table above; the gate, verification and rollback are unchanged. Expected behaviour per [vLLM production metrics](https://docs.vllm.ai/en/latest/usage/metrics.html).

### Step 8 — Make it yours (10 min)

Adapt the reference to your capstone: change the `serving` thresholds in your spec to your SLO (with reasons in comments), set your model image and server image, and add one alert that's specific to your task (for example, the share of replies that fail to parse, counted by your client and pushed with the canary). Run `promtool test rules` with a test case for the new alert.

### Acceptance criteria for today

- [ ] The model is deployed by digest, separate from the server image, and a release changes one field.
- [ ] The deploy refuses a release whose provenance, eval attestation or signature doesn't verify.
- [ ] A post-deploy eval gate runs against the live endpoint and its exit code drives rollback.
- [ ] You've demonstrated a healthy-but-wrong deploy being caught and rolled back, and recorded the time from bad deploy to recovery.
- [ ] Recording and alert rules exist, pass `promtool test rules`, and include a canary-missing alert.

## Reflect (15 min)

### Check your understanding

1. The v1.1.0 rollout passed every probe and `rollout status` succeeded. Name two other checks that would also have passed, and the only one that didn't.
2. Why does the deploy workflow verify the eval-report attestation when the post-deploy gate will run the eval anyway?
3. Prefill dominates server time for this workload. Which optimisations from Weeks 21–22 would help, and which wouldn't?
4. Why must the rollback step run only when the gate step failed, and not on any failure?
5. You run `kubectl rollout undo` twice in a row. What's serving afterwards?

<details>
<summary>Answers</summary>

1. Latency (p95 247.6 ms, well under 1500) and error rate (0) passed, as did the signature and provenance checks, because v1.1.0 was a legitimately built and signed release of the wrong file. Only the eval gate's accuracy and format checks failed.
2. They answer different questions. The attestation proves the release passed its *offline* gate (the full quality and packaging spec, including regression checks that need the training data) before anyone spends cluster time on it. The post-deploy gate proves the *deployed* system serves it correctly. A release that fails offline should never reach the cluster.
3. Prompt-side optimisations: a shorter system prompt, prompt (prefix) caching of the shared system prompt, more CPU for prefill or a GPU, batching concurrent requests. Decode-side optimisations such as speculative decoding wouldn't help with two output tokens.
4. If verification or deploy fails, the old version is still serving (or nothing was changed), and an undo would roll back the *previous* change, to whatever was before the current good version. Rollback is a response to a specific event: a new version is serving and it's bad.
5. The bad version again: undo swaps to the previous revision, which after the first undo is the bad one. Redeploy a known-good tag through the pipeline instead.

</details>

### Journal prompt

In `ml-lab/journal/day-119.md`: paste your gate tables (pass, fail, pass after rollback) and your time from bad deploy to recovery. What's the worst model mistake your pipeline would *still* not catch? Write the runbook paragraph an on-call engineer would follow when `TriageCanaryAccuracyLow` fires at 3 a.m.

### Study with NotebookLM

Add to your **Final capstone** notebook: this session, your `deploy_report.json`, your rules file and your deploy workflow. Prompts:

- "Walk through my deploy workflow as an attacker who can push a tag. Which step stops them, and which step would stop them if that one were removed?"
- "Explain the difference between probes, the post-deploy gate and the canary eval using my run as the example."
- "Quiz me on the vLLM metric I'd use for each of my llama-server recording rules."

## Stretch goals (optional)

- Run the post-deploy gate as a Kubernetes Job in the cluster (with the test set in a ConfigMap) instead of through a port-forward, and wire its exit code into the workflow with `kubectl wait --for=condition=complete`.
- Add a CronJob that runs the gate with `--limit 20` every 15 minutes and pushes `triage_canary_accuracy` to a Pushgateway; make `TriageCanaryAccuracyLow` fire by deploying v1.1.0 with `KEEP=1`.
- Replace the all-at-once rollout with an Argo Rollouts canary whose `AnalysisTemplate` runs the gate as a Job.
- Add a Grafana dashboard with throughput, mean TPOT, prefill seconds per token, deferred requests and the latest canary accuracy.

## Further reading

- Kubernetes, [Use an image volume with a pod](https://kubernetes.io/docs/tasks/configure-pod-container/image-volumes/).
- Kubernetes, [Deployments: rolling back a Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#rolling-back-a-deployment).
- vLLM, [Metrics](https://docs.vllm.ai/en/latest/usage/metrics.html).
- Prometheus, [Unit testing for rules](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/).
- Breck et al. 2017, [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/).

## New terms

model as data (model image), post-deploy eval gate, canary eval, healthy-but-wrong deploy, exposure window, recording rule, absent() alert, rollout revision
