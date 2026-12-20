# Day 113 — LLM serving on Kubernetes: KServe + vLLM, Gateway API Inference Extension, autoscaling on queue depth

> **Month 6 · Week 23 · Session 113 of 120** · ~2 hours
> **Prerequisites:** Day 107 (vLLM, continuous batching), Day 109 (TTFT/TPOT and goodput), Day 112 (the model image), Docker, kind, kubectl, Helm
> **You will leave with:** a llama-server Deployment on kind serving your GGUF from an image volume, KEDA scaling it on queue depth under real load, and server-validated manifests for the Gateway API Inference Extension, llm-d and a KServe `LLMInferenceService`

## Learning objectives

- **Explain** why CPU utilisation and round-robin load balancing are the wrong signals for LLM servers, and what to use instead.
- **Deploy** an OpenAI-compatible model server with correct startup, readiness and liveness probes, graceful termination and a rollout strategy that never drops capacity.
- **Autoscale** a model server on queue depth with KEDA, and read the HPA arithmetic that decides the replica count.
- **Describe** how an `InferencePool`, an Endpoint Picker and an `HTTPRoute` route a request to the best replica, and what KServe's `LLMInferenceService` generates for you.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 112 |
| 0:10–0:50 | Learn | The serving pod, the signals that matter, KEDA, Gateway API Inference Extension, llm-d, KServe |
| 0:50–1:45 | Build | Deploy on kind, load it, watch it scale, dry-run the gateway and KServe manifests |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Which OCI artifact shape can a Kubernetes image volume mount, and what happens with the others?
2. What does KServe do with `oci+native://` that it doesn't do with `oci://`?
3. In the cold-start formula, which term does an image volume on a warm node remove?
4. From Day 109: what's the difference between throughput and goodput?

<details>
<summary>Answers</summary>

1. An image: tar layers plus an image config whose `rootfs.diff_ids` lists them. Raw artifacts, ModelKits and ModelPacks pull fine but mount as empty directories.
2. `oci+native://` mounts the model image as a Kubernetes image volume; `oci://` runs it as a "modelcar" sidecar and reaches its file system through the shared process namespace.
3. The fetch (network pull) term, because the runtime already has the unpacked image.
4. Throughput counts all completed requests or tokens per second; goodput counts only requests that met the SLOs (for example TTFT ≤ 1 s and TPOT ≤ 100 ms).

</details>

## Learn (40 min)

You know how to run a stateless HTTP service on Kubernetes. An LLM server looks like one (a Deployment behind a Service, speaking HTTP and JSON), but three things are different:

1. **Requests are wildly uneven.** One request is 20 tokens in and 5 out; the next is 8,000 in and 1,000 out. Their cost differs by 1,000×, so "requests per second" says little about load.
2. **Each replica has a hard memory budget: the KV cache.** Continuous batching (Day 107) packs requests together until the KV cache is full; then new requests queue (or preempt others). Latency rises sharply at that point, while CPU or GPU utilisation barely moves.
3. **Replicas hold state.** A replica that has just served a 6,000-token system prompt has it in its prefix cache; sending the next request with that prompt anywhere else wastes the cached prefill.

Everything in today's session is the Kubernetes ecosystem adapting to those three facts.

### 1. The serving pod

[`labs/week_23/manifests/serving/llama-server.yaml`](../../../labs/week_23/manifests/serving/llama-server.yaml) is a CPU stand-in for a vLLM pod. The LLM-specific parts:

```yaml
strategy:
  rollingUpdate: {maxSurge: 1, maxUnavailable: 0}   # never drop capacity during a rollout
...
terminationGracePeriodSeconds: 60                    # let in-flight generations finish
containers:
  - name: server
    image: ghcr.io/ggml-org/llama.cpp:server-b13499
    args: [-m, /models/smollm2-135m-instruct-Q4_K_M.gguf, --metrics, --parallel, "1", ...]
    startupProbe:   {httpGet: {path: /health, port: http}, periodSeconds: 2, failureThreshold: 60}
    readinessProbe: {httpGet: {path: /health, port: http}, periodSeconds: 5}
    livenessProbe:  {httpGet: {path: /health, port: http}, periodSeconds: 10, timeoutSeconds: 5, failureThreshold: 6}
    volumeMounts: [{name: model, mountPath: /models, subPath: models, readOnly: true}]
volumes:
  - name: model
    image: {reference: localhost:18650/models/smollm2-135m-instruct:q4_k_m-image, pullPolicy: IfNotPresent}
```

- **Startup probe sized for model load.** Here 2 s × 60 = 2 minutes. For a 70B model in vLLM, allow 10–20 minutes. Liveness checks don't start until the startup probe succeeds, which stops the kubelet from killing a pod that's still loading.
- **Readiness on the server's own health endpoint.** Both llama-server and vLLM return an error status on `/health` until the model is loaded, so the Service only sends traffic to replicas that can generate.
- **A forgiving liveness probe.** A server saturated with a long batch can answer `/health` slowly. A tight liveness timeout turns "busy" into "restart", which throws away the KV cache and every in-flight request. That's the worst response to overload.
- **Graceful termination.** Generations take seconds to minutes. Give the server time to finish in-flight requests, check what your server does on SIGTERM, and consider a short `preStop` sleep so the endpoint leaves the load balancers before shutdown starts.
- **`maxUnavailable: 0`.** With expensive GPU replicas you're rarely over-provisioned, so a rollout must add a new replica before removing an old one. On GPU nodes, `maxSurge: 1` also needs a spare GPU; if there isn't one the rollout stalls, which is safer than losing capacity.
- **`--parallel 1`.** One slot, so a second concurrent request waits. That's deliberately tiny, so a laptop can create a queue to scale on. vLLM's equivalent knobs are `--max-num-seqs` and the KV-cache size.

### 2. The signals that matter

| Signal | llama.cpp metric (`--metrics`) | vLLM metric | What it tells you |
| --- | --- | --- | --- |
| Queue depth | `llamacpp:requests_deferred` | `vllm:num_requests_waiting` | Requests that arrived but can't start: TTFT is about to grow |
| Running requests | `llamacpp:requests_processing` | `vllm:num_requests_running` | Current batch size |
| KV-cache usage | (not exported as a ratio in b13499) | `vllm:kv_cache_usage_perc` (0–1) | How close to the "full batch" cliff this replica is |
| Latency | `llamacpp:prompt_seconds_total`, `…tokens_predicted_seconds_total` | `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds` (histograms) | What users feel: alert on these, scale on the leading indicators above |
| Preemptions | `llamacpp:kv_preemptions_total` | `vllm:num_preemptions` | KV cache too small for the load: requests get evicted and recomputed |

**Why not CPU or GPU utilisation?** A GPU running one request at batch size 1 reports close to 100% "utilisation" (the DCGM `GPU_UTIL` metric means "a kernel was running", not "the GPU is full"), and so does a GPU running 128 requests. Utilisation can't distinguish an idle-ish replica from a saturated one. Queue depth and KV-cache usage can.

> **In production.** A common pattern: scale on `num_requests_waiting` (fast reaction to bursts), cap with KV-cache usage (catch long-context load that fills memory without queueing much), and alert on the TTFT and TPOT histograms against your SLO. On AKS, the managed GPU node feature's DCGM exporter gives you GPU memory and health; the model server's `/metrics` gives you the serving signals.

### 3. KEDA: scaling on queue depth

The HPA can scale on any metric exposed through the external metrics API. [KEDA](https://keda.sh/) (Kubernetes Event-driven Autoscaling, v2.21.2) supplies that API, plus scale-to-zero and 70-odd scalers. Its `metrics-api` scaler can read Prometheus text straight from the pods, so you don't even need Prometheus for a first version ([`keda-scaledobject.yaml`](../../../labs/week_23/manifests/serving/keda-scaledobject.yaml)):

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata: {name: llama-server}
spec:
  scaleTargetRef: {name: llama-server}
  minReplicaCount: 1
  maxReplicaCount: 3
  pollingInterval: 5
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleUp:   {stabilizationWindowSeconds: 0,  policies: [{type: Pods, value: 2, periodSeconds: 15}]}
        scaleDown: {stabilizationWindowSeconds: 30, policies: [{type: Pods, value: 1, periodSeconds: 30}]}
  triggers:
    - type: metrics-api
      metadata:
        url: http://llama-server.default.svc.cluster.local:8080/metrics
        format: prometheus
        valueLocation: llamacpp:requests_deferred
        targetValue: "1"
        aggregateFromKubeServiceEndpoints: "true"   # scrape every pod behind the Service...
        aggregationType: sum                         # ...and add the queues up
```

KEDA creates an HPA named `keda-hpa-llama-server` with an external metric of type `AverageValue`. The HPA's rule for that type is:

```text
desired replicas = ceil( total metric / targetValue )      (clamped to [min, max], then rate-limited by behavior)
```

In words: "add replicas until each one has, on average, at most `targetValue` requests waiting". With `targetValue: 1` and 5 requests queued, the HPA wants 5 replicas.

For production, the more common shape is the `prometheus` scaler with a PromQL query such as `sum(vllm:num_requests_waiting{model_name="..."})`, which is what the KServe manifest below uses. Prometheus smooths the data and works across namespaces, at the cost of a scrape interval of extra delay.

> **Watch out.** Scaling up an LLM server isn't instant: a new GPU replica may need a node (minutes) and a model load (Day 112). The autoscaler is there for trends, not for absorbing a burst that lasts 10 seconds. Burst absorption comes from the queue itself, from admission control (section 4), or from headroom (`minReplicas` sized for your p95 load, not your average).

### 4. Gateway API Inference Extension: routing that knows about KV caches

A Kubernetes Service load-balances connections at random (kube-proxy) or round-robin. For LLMs that's poor: it sends a request to a replica with 30 requests queued while another is idle, and it ignores prefix-cache affinity. The [Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/) (GAIE, v1.6.2) fixes this by letting a Gateway route to an **`InferencePool`** instead of a Service, and asking an **Endpoint Picker (EPP)** which pod to use for each request:

```text
client ─▶ Gateway (Envoy-based: Istio, Agentgateway, NGINX Gateway Fabric, ...) ─▶ HTTPRoute
                │  backendRef: kind InferencePool
                ├─ ext-proc gRPC ─▶ Endpoint Picker: "which pod?" (scores live metrics from every pod)
                ▼
         the chosen model-server pod
```

The pool and route ([`inference-gateway.yaml`](../../../labs/week_23/manifests/gateway/inference-gateway.yaml)):

```yaml
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata: {name: llama-server}
spec:
  selector:
    matchLabels: {app: llama-server}
  targetPorts:
    - number: 8080
  endpointPickerRef:
    name: llama-server-epp            # Service in front of the EPP
    port: {number: 9002}              # its ext-proc gRPC port
    failureMode: FailClose            # if the EPP is down, fail rather than route blindly
---
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: {name: llm}
spec:
  parentRefs: [{name: inference-gateway}]
  rules:
    - matches: [{path: {type: PathPrefix, value: /v1}}]
      backendRefs:
        - {group: inference.networking.k8s.io, kind: InferencePool, name: llama-server}
      timeouts: {request: 300s}       # generations outlive the usual 15 s defaults
```

The EPP scrapes each pod's metrics continuously and runs a pipeline of **filters** and **scorers** per request: queue depth, KV-cache utilisation, prefix-cache affinity (send a request to the pod most likely to hold its prompt prefix), LoRA affinity (prefer a pod that already has the adapter loaded, Day 107), and more. It can also **shed** low-priority requests when every pod is saturated.

**Where the pieces live (December 2026).** The project has split:

- The **GAIE repository** (kubernetes-sigs) now hosts the `InferencePool` API (`inference.networking.k8s.io/v1`), `InferencePoolImport` for multi-cluster pools, and the conformance tests.
- The **EPP implementation**, the **`InferenceObjective`** resource (request priority) and `InferenceModelRewrite` moved to the [llm-d Router](https://github.com/llm-d/llm-d-router) (API group `llm-d.ai/v1`), formerly called the "inference scheduler". [llm-d](https://llm-d.ai/) is the open-source, Kubernetes-native distributed-inference stack built around vLLM, adding disaggregated prefill/decode and KV-cache-aware scheduling.

```yaml
apiVersion: llm-d.ai/v1
kind: InferenceObjective
metadata: {name: interactive}
spec:
  priority: 10                   # interactive beats batch when the pool is saturated
  poolRefs: [{name: llama-server}]
```

Gateways that implement `InferencePool` v1 include Istio (1.28 and later), Agentgateway, NGINX Gateway Fabric, Higress, GKE Gateway and Alibaba Cloud ACK. Check the [implementations page](https://gateway-api-inference-extension.sigs.k8s.io/implementations/gateways/) before choosing; the list moves quickly.

> **Infra analogy.** The EPP is to an LLM pool what a "least outstanding requests" load-balancer algorithm is to an HTTP pool, but it reads the server's internal state (queue, KV cache, which prefixes and adapters are loaded) instead of counting connections. The analogy breaks on affinity: the EPP will deliberately send a request to a *busier* pod if that pod already holds the request's 6,000-token prefix, because the saved prefill is worth more than the queue wait.

### 5. KServe: one resource that generates the rest

[KServe](https://kserve.github.io/website/) (v0.21.0) offers two ways to run vLLM:

- **`InferenceService`** (`serving.kserve.io/v1beta1`) with `modelFormat: huggingface`: KServe's Hugging Face serving runtime, which uses vLLM as the backend for generative models. This is the classic predictive-serving resource, extended for LLMs.
- **`LLMInferenceService`** (`serving.kserve.io/v1alpha2`; `v1alpha1` is still served): the LLM-specific resource, built on llm-d. One object describes the model, the vLLM pods, the router and scaling, and the controller generates a Deployment (or a LeaderWorkerSet for multi-node models), a Service, an `InferencePool` plus EPP, an `HTTPRoute` on your Gateway and, if you ask, a KEDA `ScaledObject`. It also supports disaggregated prefill/decode (`spec.prefill`), multi-LoRA and KV-cache offloading.

The GPU shape ([`llmisvc-gpu.yaml`](../../../labs/week_23/manifests/kserve/llmisvc-gpu.yaml), adapted from KServe's sample):

```yaml
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata: {name: llama-3-1-8b-instruct}
spec:
  model:
    uri: hf://meta-llama/Llama-3.1-8B-Instruct
    name: meta-llama/Llama-3.1-8B-Instruct
    lora: {maxAdapters: 4, maxRank: 16}       # multi-LoRA serving
  replicas: 2
  router:
    scheduler: {}                             # managed InferencePool + EPP
    route: {}                                 # managed HTTPRoute
    gateway: {}                               # the default Gateway from KServe's config
  template:
    tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]
    containers:
      - name: main
        resources:
          requests: {cpu: "4", memory: 32Gi, nvidia.com/gpu: "1"}
          limits:   {cpu: "8", memory: 48Gi, nvidia.com/gpu: "1"}
```

The CPU version ([`llmisvc-cpu.yaml`](../../../labs/week_23/manifests/kserve/llmisvc-cpu.yaml)) swaps `replicas` for a `scaling` block (a KEDA Prometheus trigger on `vllm:num_requests_waiting`) and uses the `vllm/vllm-openai-cpu` image. The CRD's validation rules make `replicas` and `scaling` mutually exclusive, as the lab's dry run would tell you if you set both.

> **In production.** On AKS you have three realistic routes: KServe's `LLMInferenceService` with a GAIE-capable gateway (most control); the [AI toolchain operator (KAITO)](https://learn.microsoft.com/azure/aks/ai-toolchain-operator) add-on, which provisions GPU nodes and a vLLM deployment from one resource (least effort); or your own Deployment, KEDA and gateway, as in this lab (most transparent). Whichever you pick, the signals, probes and routing ideas above are the same.

## Build (55 min)

### Step 1: Run the lab

```bash
uv run python labs/week_23/day_113_kind_serving.py      # about 6 minutes; KEEP=1 keeps the cluster
```

[`day_113_kind_serving.py`](../../../labs/week_23/day_113_kind_serving.py) creates the kind cluster `ml-m06` (Kubernetes 1.37) with the Day 112 registry, pushes the model image, pre-pulls the llama.cpp server image onto the node, installs KEDA 2.21.2, Gateway API v1.7.1, the GAIE v1.6.2 CRDs, the llm-d Router v1.1.0 CRDs and KServe v0.21.0's `LLMInferenceService` CRDs (CRDs only, no controllers), and then runs the steps below.

> **Watch out.** `kind load docker-image` can fail for multi-platform images when Docker uses the containerd image store, because only one platform's content is present locally. The lab sidesteps it by pulling inside the node with `crictl pull` (`k8s.prepull`).

### Step 2: Deploy and call the server

```text
cluster + images ready in 39 s
Kubernetes v1.37.0
pod llama-server-799fc9f775-sj6vp Ready after 3.5 s
Pulled: Successfully pulled image "localhost:18650/models/smollm2-135m-instruct:q4_k_m-image" in 345ms (345ms including waiting). Image size: 105462540 bytes.
Pulled: Container image "ghcr.io/ggml-org/llama.cpp:server-b13499" already present on machine and can be accessed by the pod
0.00.244.752 I srv  server_run_i: model loaded
```

The script port-forwards the Service and calls it with the `openai` client, exactly as on Day 106:

```text
{"text": "A Kubernetes Pod is a containerized version of a container that runs on a Kubernetes cluster.",
 "usage": {"completion_tokens": 23, "prompt_tokens": 42, "total_tokens": 65, ...}, "latency_s": 0.79}
```

(It's a 135M model; the answer is fluent and wrong. Your Month 5 fine-tune would answer triage questions, not this.)

Then it reads `/metrics`:

```text
llamacpp:prompt_tokens_total 42
llamacpp:tokens_predicted_total 23
llamacpp:prompt_tokens_seconds 150.883
llamacpp:predicted_tokens_seconds 51.1617
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:kv_preemptions_total 0
...
```

**What just happened?** The pod went Ready 3.5 s after creation: a 345 ms image-volume pull plus a 0.24 s model load. That's the cold start from Day 112's table for a 100 MB model on a warm registry. Two of those gauges, `requests_processing` and `requests_deferred`, are the section 2 signals; the second one is what we scale on next.

### Step 3: Load it and watch KEDA scale

The script applies the `ScaledObject`, then starts a Job with six workers that each send chat completions back to back for 120 s through the Service ([`loadgen-job.yaml`](../../../labs/week_23/manifests/serving/loadgen-job.yaml)). It samples the HPA every ~5 s (`metric_avg` is the HPA's view of total queue ÷ replicas, in Kubernetes quantity notation, so `1334m` = 1.334):

```text
{'t': 0,   'desired': 0, 'replicas': 1, 'ready': 1, 'metric_avg': None}
{'t': 11,  'desired': 0, 'replicas': 1, 'ready': 1, 'metric_avg': None}
{'t': 16,  'desired': 3, 'replicas': 3, 'ready': 3, 'metric_avg': '5'}
{'t': 33,  'desired': 3, 'replicas': 3, 'ready': 3, 'metric_avg': '1334m'}
{'t': 44,  'desired': 3, 'replicas': 3, 'ready': 3, 'metric_avg': '1'}
...
worker done: 32 requests   (x6: 32, 32, 30, 29, 33, 32 = 188 requests)
{'t': 137, 'desired': 3, 'replicas': 3, 'ready': 3, 'metric_avg': '0'}
{'t': 152, 'desired': 2, 'replicas': 2, 'ready': 2, 'metric_avg': '0'}
{'t': 182, 'desired': 1, 'replicas': 1, 'ready': 1, 'metric_avg': '0'}
```

And the HPA's events:

```text
Warning  FailedGetExternalMetric  4m11s  unable to get external metric default/s0-metric-api-llamacpp-requests_deferred/...
Normal   SuccessfulRescale        3m56s  New size: 3; reason: external metric s0-metric-api-llamacpp-requests_deferred(...) above target
Normal   SuccessfulRescale        100s   New size: 2; reason: All metrics below target
Normal   SuccessfulRescale        70s    New size: 1; reason: All metrics below target
```

**What just happened?** Walk through the arithmetic:

- **t = 16 s:** six workers, one replica with one slot: 1 processing, **5 deferred**. Desired = ceil(5 / 1) = 5, clamped to `maxReplicaCount: 3`. The scale-up policy allows +2 pods per 15 s, so 1 → 3 in one step.
- **t = 33–44 s:** three replicas, three slots: 3 processing, 3 deferred, average 1 per replica. Desired = ceil(3 / 1) = 3, exactly at target. With `maxReplicaCount: 6` the HPA would have gone to 6 and the queue would have emptied.
- **t = 137–182 s:** load ends, the queue drops to 0, and the scale-down policy removes one pod per 30 s after a 30 s stabilisation window.
- **The warning** is normal: the HPA asked for the metric before KEDA's first poll. It only matters if it persists.

Note what *didn't* happen: CPU never told anyone anything. The signal was "requests waiting".

### Step 4: Validate the gateway, llm-d and KServe manifests

There's no Gateway controller, EPP or KServe controller in the cluster, so these can't serve traffic here. But the CRDs are installed, so the API server can validate every field with a server-side dry run:

```text
inference-gateway.yaml: exit 0
gateway.gateway.networking.k8s.io/inference-gateway created (server dry run)
inferencepool.inference.networking.k8s.io/llama-server created (server dry run)
httproute.gateway.networking.k8s.io/llm created (server dry run)
inferenceobjective.llm-d.ai/interactive created (server dry run)
llmisvc-cpu.yaml: exit 0
llminferenceservice.serving.kserve.io/smollm2-135m-instruct created (server dry run)
llmisvc-gpu.yaml: exit 0
llminferenceservice.serving.kserve.io/llama-3-1-8b-instruct created (server dry run)
broken pool: The InferencePool "broken" is invalid:
* spec.targetPorts: Required value
```

> **Not executed in the reference run:** routing through a real Gateway and Endpoint Picker, KServe's `llmisvc` controller, and vLLM on GPU. They need a GAIE-capable gateway, the llm-d Router EPP and GPU nodes. Expected behaviour per the [GAIE documentation](https://gateway-api-inference-extension.sigs.k8s.io/), the [llm-d Router README](https://github.com/llm-d/llm-d-router) and [KServe's LLMInferenceService docs](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview): requests to the Gateway's `/v1/chat/completions` are routed per request by the EPP to the best vLLM pod, and the `LLMInferenceService` reports `Ready` once its generated Deployment, pool and route are up.

**What just happened?** A dry run checks schemas, defaults and CEL validation rules (the broken pool lacks the required `targetPorts`). It doesn't check that `llama-server-epp` exists or that `gatewayClassName: istio` is installed; that's the job of your integration environment.

The script deletes the cluster and the registry unless `KEEP=1`. Confirm with `kind get clusters` and `docker ps`.

### Step 5: Your turn

1. Rerun with `KEEP=1`, edit the ScaledObject to `maxReplicaCount: 6` (`kubectl edit scaledobject llama-server`), and rerun the load Job (`kubectl delete job loadgen; kubectl apply -f labs/week_23/manifests/serving/loadgen-job.yaml`). Predict the steady-state replica count first.
2. Change `--parallel 1` to `--parallel 4` in the Deployment. What happens to `requests_deferred` and to the scaling, and why is that closer to how vLLM behaves?
3. Write the `prometheus` trigger you'd use for vLLM, combining `vllm:num_requests_waiting` with a second trigger on `vllm:kv_cache_usage_perc` (KEDA takes the maximum across triggers).

Delete the cluster when done: `kind delete cluster --name ml-m06 && docker rm -f mlw-m06-registry`.

## Reflect (15 min)

### Check your understanding

1. Why is GPU utilisation a poor autoscaling signal for a vLLM server? Name two better ones and what each predicts.
2. With an `AverageValue` target of 4 waiting requests, 3 replicas and 26 requests waiting in total, how many replicas does the HPA want? What else limits how fast it gets there?
3. Why should an LLM server's liveness probe be more forgiving than a web API's?
4. What does the Endpoint Picker know that kube-proxy doesn't, and give one case where it would pick a busier pod on purpose.
5. Which resources does a KServe `LLMInferenceService` with `router: {scheduler: {}, route: {}, gateway: {}}` and a `scaling.keda` block generate?

<details>
<summary>Answers</summary>

1. "Utilisation" reports that a kernel was running, so it's near 100% at batch size 1 and at batch size 128 alike. Better: `vllm:num_requests_waiting` (queueing; TTFT is about to rise) and `vllm:kv_cache_usage_perc` (memory; the batch is about to stop growing and preemptions are near).
2. ceil(26 / 4) = 7 replicas (within `maxReplicaCount`). The HPA `behavior` policies (pods or percent per period, stabilisation windows), node provisioning for GPU capacity, and model load time all slow the actual scale-up.
3. A busy server can answer health checks slowly; a liveness failure restarts it, losing in-flight requests and its KV and prefix caches, and adding a cold start, under exactly the load that caused the slowness.
4. Per-pod queue depth, KV-cache usage, which prompt prefixes are cached and which LoRA adapters are loaded. It may pick a busier pod that already holds a long shared prefix (or the needed adapter), because skipping that prefill saves more time than the extra queue wait costs.
5. A vLLM Deployment (or LeaderWorkerSet), its Service, an `InferencePool` and Endpoint Picker, an `HTTPRoute` attached to the Gateway, and a KEDA `ScaledObject`.

</details>

### Journal prompt

Your team runs a shared vLLM pool for three products: an interactive chat (TTFT SLO 1 s), a nightly batch summariser, and an internal code assistant using two LoRA adapters. Sketch the Kubernetes resources (pools, objectives, autoscaling triggers, priorities) and explain what happens at 9 a.m. when chat traffic doubles while the batch job is still running.

### Study with NotebookLM

Add: this session, the [GAIE documentation](https://gateway-api-inference-extension.sigs.k8s.io/), the [llm-d Router README](https://github.com/llm-d/llm-d-router), [KServe's LLMInferenceService docs](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview), and [KEDA's metrics-api scaler docs](https://keda.sh/docs/latest/scalers/metrics-api/). Prompts:

- "Trace one chat-completion request from the client through Gateway, HTTPRoute, InferencePool and Endpoint Picker to a vLLM pod. What can go wrong at each hop?"
- "Compare scaling on queue depth vs KV-cache usage vs TTFT for an LLM server. When does each one mislead?"
- "Quiz me on the HPA formula for AverageValue external metrics with worked numbers."

## Stretch goals (optional)

- Install Istio (1.28+) and the llm-d Router EPP on kind with the CPU vLLM image, and route through a real `InferencePool`. Compare per-pod queue depth with and without the EPP under the same load.
- Add Prometheus and swap the `metrics-api` trigger for a `prometheus` trigger with `rate()` smoothing; compare reaction time.
- Turn on scale-to-zero (`minReplicaCount: 0`) and measure the first-request latency, including the cold start.

## Further reading

- [Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/) and its [InferencePool API reference](https://gateway-api-inference-extension.sigs.k8s.io/reference/spec/).
- [llm-d](https://llm-d.ai/) and the [llm-d Router](https://github.com/llm-d/llm-d-router).
- [KServe: LLMInferenceService](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview).
- [KEDA scalers: Metrics API](https://keda.sh/docs/latest/scalers/metrics-api/) and [Prometheus](https://keda.sh/docs/latest/scalers/prometheus/).
- [Kubernetes HPA algorithm details](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/#algorithm-details).
- [vLLM production metrics](https://docs.vllm.ai/en/latest/usage/metrics.html).
- [AKS: AI toolchain operator (KAITO)](https://learn.microsoft.com/azure/aks/ai-toolchain-operator).

## New terms

queue depth (LLM serving), deferred request (llama.cpp), KV-cache usage (metric), preemption (LLM serving), KEDA, ScaledObject, external metric (HPA), AverageValue target, HPA scaling behavior (policies, stabilisation window), Gateway API Inference Extension (GAIE), InferencePool, Endpoint Picker (EPP), ext-proc (Envoy external processing), prefix-cache-aware routing, LoRA affinity, InferenceObjective, llm-d, llm-d Router, LLMInferenceService, disaggregated prefill/decode, KAITO (AI toolchain operator), server-side dry run
