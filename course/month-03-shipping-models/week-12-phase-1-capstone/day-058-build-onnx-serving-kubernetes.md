# Day 58 — Build: ONNX export, serving container, Kubernetes manifests

> **Month 3 · Week 12 · Session 58 of 120** · ~2 hours
> **Prerequisites:** Day 42–43 (ONNX export and parity), Day 45 (bundles and checksums), Day 47 (the FastAPI service and image), Day 49 (Kubernetes for inference)
> **You will leave with:** a gated ONNX bundle baked into a hardened container, Kubernetes manifests that pass a server-side dry-run and run on a Pod-Security-restricted namespace, a smoke test that works the same against a container and a cluster, and a rollout you have deliberately broken and rolled back.

## Learning objectives

- **Export** the trained model to ONNX, **stamp** it with provenance metadata and **verify** it through the same gate as before.
- **Build** a serving image whose only per-release difference is the model bundle, and **run** it read-only, as a non-root user, with all capabilities dropped.
- **Write** Kubernetes manifests (Deployment, Service, HorizontalPodAutoscaler, PodDisruptionBudget, NetworkPolicy) with a reason for each field that is not a default.
- **Deploy** with kustomize, **validate** with a server-side dry-run, **smoke-test** through a port-forward, and **roll back** a bad release.
- **Explain** why the image digest is the model version.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:35 | Learn | Bundle to image to cluster; the manifest choices; smoke test; rollback |
| 0:35–1:40 | Build | Run the lab (image, kind deployment, broken rollout); then adapt it to your capstone |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. You roll out a Deployment whose new pods never become Ready. With `maxUnavailable: 0`, what happens to traffic?
2. Why would a model baked into the image be easier to roll back than a model downloaded from object storage at start-up?
3. Which probe should fail while a model is loading, and which should not?

<details>
<summary>Answers</summary>

1. Nothing: the old pods keep serving, because the controller will not remove an old pod until a new one is Ready. The rollout stalls (`ProgressDeadlineExceeded` after the deadline) but users see no outage.
2. The image is immutable and addressed by digest: one artifact is both code and model, so "the previous release" is one pointer, and it is already in the node's cache or registry. A start-up download adds a second moving part (the bucket's state at that moment), a network dependency on the start-up path, and a version that is not in the Deployment spec.
3. **Readiness** fails (no traffic until the model is loaded and warm); **liveness** does not (killing a pod that is just slow to load makes it slower). This is why the service has separate `/readyz` and `/healthz`, and why the Deployment adds a **startup probe** that gives loading time before liveness begins.

</details>

## Learn (35 min)

### From model to bundle

[`package_bundle`](../../../labs/week_12/pipeline.py) turns the fitted pipeline into the release bundle in four steps you have already met:

1. **Export** with skl2onnx (`export_sklearn`, ONNX opset 20) so the one-hot encoding and imputation are *inside* the graph.
2. **Stamp** the ONNX metadata properties with the model name, version, git SHA and threshold (Day 45).
3. **Re-evaluate through ONNX Runtime** to compute the metrics that go in the manifest: what the manifest claims is what the shipped file does.
4. **Write** `MODEL_CARD.md`, `manifest.json` and `SHA256SUMS`.

Then the Day 56 gate judges the bundle. If your model is a **PyTorch** network from Month 2, the export step is `torch.onnx.export(..., dynamo=True)` (Day 42) and the parity check compares ONNX Runtime with the PyTorch module; the rest of this day is identical.

> **Where it breaks:** the service in `labs/week_10/service` is specific to this problem's input schema (a `CIRun` with typed, bounded fields) and its featurization. A different problem needs its own schema and featurization module. The *structure* (typed request, `/healthz`, `/readyz`, `/metrics`, a runtime that verifies the bundle at start-up) transfers; the field list does not.

### The container

[`build_context.py`](../../../labs/week_12/build_context.py) calls the Day 47 `assemble_context` to copy the service code, a pinned `requirements.txt` and the bundle into a build context, and the Week 10 Dockerfile does the rest. The properties worth restating:

- **Dependency layers first, then code, then the model**: the model is the layer that changes on every release, so only that layer is re-pushed.
- **A numeric non-root user** (`USER 10001:10001`), so Kubernetes `runAsNonRoot` can verify it without reading `/etc/passwd`.
- **No model download at start-up**, and no write access to the filesystem: the lab runs the container with `--read-only`, `--cap-drop=ALL` and `--security-opt=no-new-privileges`.
- The runtime **verifies `SHA256SUMS` on start-up**. A bundle that was altered between the gate and the image makes the pod fail readiness with a clear error instead of serving something unvetted.

The image in the lab is about 532 MB (`python:3.12-slim` plus ONNX Runtime, FastAPI and pandas for request handling). That is mostly dependencies, not the model, which is 3 KB. If image size matters to you (pull time on a cold node), slimming the dependency set is the lever, not the model.

### The Kubernetes manifests

Plain Kubernetes is enough here; KServe (Day 49) is the right tool when you need its model-serving conventions, a standard inference protocol or multiple model frameworks. A single typed FastAPI service does not need a CRD, and fewer moving parts means fewer things to explain on demo day. The fields that are not defaults:

| Manifest | Field | Reason |
| --- | --- | --- |
| Namespace | `pod-security.kubernetes.io/enforce: restricted` | The API server *rejects* pods that do not meet the restricted profile, so the hardening is enforced, not merely requested |
| Deployment | `strategy.rollingUpdate.maxUnavailable: 0`, `maxSurge: 1` | Never drop below capacity while a new model warms up |
| Deployment | `startupProbe` on `/readyz`, 30 failures at 2 s | Gives the model up to a minute to load before liveness applies |
| Deployment | `readinessProbe` `/readyz`, `livenessProbe` `/healthz` | A loading model is *not ready* but is not *dead* |
| Deployment | `resources.requests` cpu 250m, memory 256Mi; memory limit 512Mi; **no CPU limit** | Memory is incompressible, so cap it; a CPU limit causes throttling of a latency-sensitive service. The HPA reads CPU as a percentage of the *request* |
| Deployment | `securityContext`: non-root, read-only root filesystem, no privilege escalation, drop `ALL`, `seccompProfile: RuntimeDefault` | The restricted Pod Security profile requires these |
| Deployment | `automountServiceAccountToken: false` | The service never talks to the Kubernetes API |
| Deployment | `image:` placeholder replaced by kustomize | CI substitutes the *digest* that was gated and attested |
| HPA | 2 to 6 replicas, 60 % CPU of request, scale-down window of 300 s | CPU tracks load for a CPU-bound ONNX service; a long scale-down window avoids flapping |
| PDB | `minAvailable: 1` | A node drain cannot take every replica at once |
| NetworkPolicy | ingress on 8080, egress denied | The service makes no outbound calls; add an OTLP collector rule if you enable tracing |

> **In production:** a HorizontalPodAutoscaler on CPU suits a model whose cost is dominated by compute on the pod. For a GPU model, or a model behind a queue, scale on a *workload* signal (requests in flight, queue depth) with KEDA (Day 49), because CPU is not the bottleneck.

The mechanics of the digest override are deliberately plain: `kubectl kustomize labs/week_12/k8s` renders every manifest with the namespace applied, and a replace of the placeholder image string with `registry/image@sha256:…` gives a manifest that names an immutable artifact. CI does the same.

### The smoke test

[`smoke.py`](../../../labs/week_12/smoke.py) uses only the standard library, so it runs in a bare CI step, against a local container, through a port-forward or against a service URL. It waits for `/readyz`, then checks `/healthz`, `/v1/model` (and, if you pass `--expect-sha256`, that the *served* model's checksum is the one the gate approved), a 20-row prediction, a request that must be rejected with 422 and `/metrics`. "The pods are Ready" is a statement about the container; the smoke test is a statement about the model.

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_12/day_058_build_onnx_serve_k8s.py
```

It needs Docker, kind and kubectl; `SKIP_KIND=1` skips the cluster part and each section skips itself if its tool is missing. The cluster is named `ml-m03` and uses its own kubeconfig under `labs/week_12/output/day58/`; the script deletes it at the end. Allow about three to five minutes (the first run also builds the image, which needs network access).

### Step 2: the candidate and the gate

The script trains and packages a candidate (the same logistic regression as Day 57) and runs the gate. All twelve checks pass (AUC 0.7140, parity max difference 1.1e-07, single-row p95 0.30 ms on this host), and the bundle contains exactly four files: `MODEL_CARD.md`, `SHA256SUMS`, `manifest.json`, `model.onnx`.

### Step 3: the image, run hardened

```text
size 531743875 bytes
PASS  readyz becomes 200: within 60s
PASS  healthz: HTTP 200
PASS  predict: HTTP 200, 20 predictions
PASS  rejects invalid input: HTTP 422 (want 422)
PASS  metrics exposed: HTTP 200, 11251 bytes
whoami: uid=10001 gid=10001 groups=10001
```

The container ran with a read-only root filesystem, no capabilities and no privilege escalation, and the service worked: it needs no writable path.

### Step 4: render and deploy

```text
rendered kinds: ['Namespace', 'Service', 'Deployment', 'PodDisruptionBudget', 'HorizontalPodAutoscaler', 'NetworkPolicy']
```

The script creates the `capstone` namespace, runs `kubectl apply --dry-run=server` (the API server validates the objects, including the restricted Pod Security admission, without persisting anything), then applies them for real:

```text
deployment "failure-predictor" successfully rolled out
NAME                                READY   UP-TO-DATE   AVAILABLE   AGE
deployment.apps/failure-predictor   2/2     2            2           4s
...
horizontalpodautoscaler.autoscaling/failure-predictor   Deployment/failure-predictor   cpu: <unknown>/60%   2         6
```

Notice `cpu: <unknown>/60%`: the HPA has nothing to read because **metrics-server is not installed** on this bare kind cluster. Day 49 installed it and watched the HPA scale; this lab does not repeat that, so the HPA here is validated (the API accepts it) but not exercised. Likewise the NetworkPolicy is accepted by the API server; whether this kind cluster's CNI *enforces* it was not tested.

The smoke test, run through `kubectl port-forward svc/failure-predictor 18302:80`, passes the same five steps as against the bare container.

### Step 5: break a rollout and roll it back

The script applies the same manifests with an image that does not exist (`mlw-m03-capstone:does-not-exist`):

```text
NAME                                 READY   STATUS             RESTARTS   AGE
failure-predictor-798b8f454b-nbqs6   1/1     Running            0          23s
failure-predictor-798b8f454b-swtxm   1/1     Running            0          23s
failure-predictor-85cdcd787d-l7n7r   0/1     ImagePullBackOff   0          15s
```

With `maxUnavailable: 0`, the two good pods keep serving while the new one cannot start. `kubectl rollout undo` restores the previous ReplicaSet, and the history shows revisions 2 and 3 (an undo creates a *new* revision whose template equals the old one, and the old revision number is retired). The script then deletes the cluster and the image:

```text
Deleted nodes: ["ml-m03-control-plane"]
clusters left: No kind clusters found.
```

> **In production:** the failure here was caught by Kubernetes (the image could not be pulled). A *bad model* in a *good image* is not: the pod is Ready, the HPA is happy, and only the smoke test and monitoring (Day 59) can tell you. That is why the CI workflow runs the smoke test after rollout and rolls back if it fails.

### Step 6: adapt it to your capstone

Acceptance criteria for today:

| # | Criterion | How you will demo it |
| --- | --- | --- |
| 1 | A candidate bundle passes *your* gate | The gate's Markdown report |
| 2 | The image builds from the bundle with no model download at start-up | `docker build` output and the Dockerfile |
| 3 | The container runs non-root, read-only, no capabilities, and its smoke test passes | The smoke output and `docker exec ... id` |
| 4 | Manifests render with `kubectl kustomize` and pass `kubectl apply --dry-run=server` | The command output |
| 5 | Pods become Ready on a cluster with the `restricted` Pod Security label | `kubectl get pods` |
| 6 | You have broken a rollout on purpose and rolled it back | The history before and after |

If you do not have Docker or a cluster, do criteria 1 and 4 (render only), and state in your demo that the rest was not executed, as the course does.

### Extension tasks

1. Install metrics-server on the kind cluster (see the Day 49 lab for the `--kubelet-insecure-tls` patch that kind needs) and drive load with the Day 47 locustfile; confirm the HPA scales from 2 toward 6 replicas.
2. Replace the NetworkPolicy's open ingress with a `from:` selector that admits only a `gateway` namespace, and test from a pod in another namespace. (Check first that your cluster's CNI enforces NetworkPolicy.)
3. Change the Deployment so the **model is a separate OCI artifact** mounted as an image volume (a Kubernetes feature that has been maturing across recent versions; check the current status for your cluster version before relying on it). What would you gain, and what would you give up compared with baking it in?

## Reflect (15 min)

### Check your understanding

1. Why does the HPA read `cpu: <unknown>` in the lab, and what would you install to fix it?
2. A bad model in a good image is Ready. What catches it?
3. Why leave the CPU limit off but keep the memory limit?
4. What does `--dry-run=server` check that `--dry-run=client` cannot?
5. The image digest changes whenever the bundle changes. Why is that a feature?

<details>
<summary>Answers</summary>

1. The HPA gets pod CPU from the metrics API, which is served by metrics-server; a bare kind cluster does not have it. Install metrics-server (on kind, with `--kubelet-insecure-tls`, as in Day 49).
2. The post-rollout smoke test (does the served model's checksum match the gated one, do predictions make sense?), and then monitoring: score drift, flag rate, errors. Kubernetes only knows the container is healthy.
3. Exceeding a memory limit gets the container OOM-killed, which protects the node; exceeding a CPU limit just throttles, adding latency to a latency-sensitive service for no benefit when there is spare capacity. (Some organisations require CPU limits; if yours does, set it generously.)
4. It sends the objects to the API server, which runs admission (including Pod Security) and schema validation against the *actual* CRDs and API versions in that cluster, without persisting. A client dry-run only validates locally.
5. It makes the artifact content-addressed: a digest names exactly one set of bytes, so "what is running" and "what was gated and attested" can be compared by equality, and a rollback is a pointer to a previous digest.

</details>

### Journal prompt

In `ml-lab/journal/day-058.md`: *"Which part of this deployment would I be most uncomfortable defending in a production review, and what would I change or test first?"*

### Study with NotebookLM

Add to your Week 12 notebook:

- this session file,
- the [`k8s/`](../../../labs/week_12/k8s/) manifests, [`smoke.py`](../../../labs/week_12/smoke.py) and [`day_058_build_onnx_serve_k8s.py`](../../../labs/week_12/day_058_build_onnx_serve_k8s.py) (upload the files),
- [Kubernetes: Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/) and [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) (as URLs).

Prompts to run:

1. "Explain the difference between startup, liveness and readiness probes for a service with a slow, memory-heavy start-up."
2. "What are the trade-offs between baking a model into an image and loading it at start-up from object storage?"
3. "What checks could a smoke test run that tell me the model, not just the container, is healthy?"

## Stretch goals (optional)

- Add a `PrometheusRule` that alerts on the Day 46 service SLO using the Week 10 metrics (the Week 10 [`prometheusrule.yaml`](../../../labs/week_10/k8s/prometheusrule.yaml) is a starting point).
- Add a **Kyverno** or **ValidatingAdmissionPolicy** rule that only admits images with a verified attestation (Day 45), and describe what happens when CI pushes an unattested image.
- Run the same manifests with KServe's `InferenceService` (Day 49) and compare what you gain and lose.

## Further reading

- [Kubernetes: Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/).
- [Kubernetes: Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/).
- [Kubernetes: Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).
- [Kustomize documentation](https://kubectl.docs.kubernetes.io/references/kustomize/).
- [ONNX Runtime: Deploy](https://onnxruntime.ai/docs/).

## New terms

**Release bundle**, **content-addressed artifact**, **startup probe**, **Pod Security Standards**, **smoke test**, **rollout undo**
