# Day 49 — Kubernetes for inference: KServe, autoscaling (HPA, KEDA, scale-to-zero), GPU scheduling, canary rollouts

> **Month 3 · Week 10 · Session 49 of 120** · ~2 hours
> **Prerequisites:** Day 45 (the container image), Day 47 (the service), Day 48 (model servers and the v2 protocol). You already know Kubernetes; this session is about what changes when the workload is a model.
> **You will leave with:** a real KServe installation on a throwaway kind cluster, a `InferenceService` serving yesterday's model, a measured HPA scale-out from 1 to 4 replicas under load, KEDA generating a `ScaledObject` from the same resource, and validated manifests for the parts that need infrastructure we do not have (Knative scale-to-zero and canaries, GPU scheduling).

## Learning objectives

- **Explain** what KServe adds on top of a Deployment, Service and HPA, and the difference between its **Standard** and **Knative** deployment modes.
- **Install** KServe in Standard mode and **deploy** an `InferenceService` with a custom container.
- **Choose** an autoscaling signal for an inference workload (CPU, concurrency, request rate, queue depth, GPU utilisation) and explain why CPU is a weak proxy for some of them.
- **Describe** scale-to-zero and its cold-start cost for models, GPU scheduling mechanics, and what a canary rollout needs from the platform.
- **Tear down** the cluster and verify nothing is left behind.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | KServe's model, modes, autoscaling signals, GPUs, canaries |
| 0:45–1:45 | Build | Run the kind lab end to end; read the generated objects; watch the HPA |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. An HPA targets 60% CPU utilisation, there is one pod, and its measured utilisation is 379% of its request. How many replicas does the HPA algorithm ask for, if `maxReplicas` is 4?
2. Why does a node with `nvidia.com/gpu: 1` in `limits` and nothing in `requests` still schedule correctly?
3. Yesterday's FastAPI service takes about 2.7 s to become ready. Which Kubernetes probe fields does that affect?

<details>
<summary>Answers</summary>

1. The HPA computes `ceil(currentReplicas × currentMetric / target)` = ceil(1 × 379 / 60) = 7, and then clamps to `maxReplicas`, so 4.
2. For extended resources such as GPUs, Kubernetes requires that `requests` equal `limits` if both are given, and if only `limits` is set the request defaults to the limit. GPUs are not overcommittable and not fractional.
3. `readinessProbe` (`initialDelaySeconds`/`periodSeconds`, so that traffic is not routed too early) and, for slow loaders, a `startupProbe` so that the liveness probe does not kill a pod that is still loading a big model.

</details>

## Learn (35 min)

### What KServe is

**KServe** is a Kubernetes-native model-serving platform (a CNCF project that began inside Kubeflow). It is an **operator**: you install CRDs and a controller, then describe a model as an `InferenceService`, and the controller creates the Deployment, Service, autoscaler and (in some modes) routing. If you have used Knative Serving or an Ingress controller, the shape is familiar.

What it adds over hand-written manifests:

- **A model-shaped API.** `spec.predictor.model` takes a `modelFormat` (`sklearn`, `onnx`, `pytorch`, `huggingface`, `tensorflow`, `triton`...) and a `storageUri` (S3, GCS, Azure, OCI, PVC, Hugging Face), and KServe picks a **serving runtime** (a `ClusterServingRuntime` or namespaced `ServingRuntime`: a container spec plus the formats it supports) and downloads the model into the pod with a storage-initializer. Day 48 mentioned the built-in `kserve-tritonserver` runtime, which supports `onnx` among other formats, speaks the v2 protocol and exposes Prometheus metrics on 8002.
- **A custom container path.** If no runtime fits, `spec.predictor.containers` lets you run your own image. This is what we do, because our service already exists.
- **Optional components.** A **transformer** (pre/post-processing container in front of the predictor, for feature-to-tensor logic), an **explainer**, and **InferenceGraph** (routing across models: sequence, splitter, ensemble, switch).
- **Standard operational vocabulary.** One resource and one status (`READY`) for every model, which is valuable to a platform team and the reason you would adopt it for more than a handful of models.

What it costs: another controller, CRD upgrades to manage, and, in Knative mode, a service mesh and Knative. For one model and one team, a plain Deployment with an HPA (what Standard mode generates) is perfectly reasonable.

### Two deployment modes

KServe v0.21 has two modes, selected cluster-wide or per resource (annotation `serving.kserve.io/deploymentMode`):

| | **Standard** (formerly "RawDeployment") | **Knative** (formerly "Serverless") |
| --- | --- | --- |
| Creates | Deployment, Service, HPA (or a KEDA `ScaledObject`) | A Knative `Service`, with revisions, routes and the activator |
| Install needs | cert-manager only | cert-manager, Istio (or another ingress), Knative Serving |
| Scale to zero | No | **Yes** |
| Autoscaling signals | CPU or memory (HPA), or anything via KEDA | Concurrency and request rate (the Knative Pod Autoscaler), CPU, memory |
| **`canaryTrafficPercent`** | **Not supported** | **Supported** |
| Fit | Simple, GitOps-friendly, you control networking | Spiky traffic, many rarely-used models, built-in traffic splitting |

The last row is the one people get wrong: KServe's own canary field only works in Knative mode, because it is implemented with Knative revisions and traffic targets. In Standard mode you get a Deployment `strategy` (RollingUpdate with `maxSurge` and `maxUnavailable`) and must do weighted routing yourself (see below).

### Why CPU is a weak autoscaling signal for models

The default HPA scales on CPU. For CPU-bound inference (our ONNX tree/linear model, small CNNs) that is not unreasonable, and the lab does exactly that. But think about the signals:

- **CPU** works when a replica's throughput is bounded by cores. It lags (the HPA samples every 15 s by default, and metrics-server adds its own delay), and it says nothing about **queueing**: a replica at 100% CPU with a growing queue and one at 100% CPU with an empty queue look identical.
- **Concurrency or in-flight requests** per replica maps directly to capacity if you know how many concurrent requests one replica handles at your SLO (Day 46's Little's law). It is Knative's native signal.
- **Request rate** is a good proxy for CPU-bound models with stable per-request cost, and a poor one when request cost varies (batch sizes, text length, image size).
- **Queue depth or batch wait time** (Day 46) is the earliest signal that you are saturating, especially with a batching server.
- **GPU utilisation** is hard: it can read 100% while the GPU is half idle, because it means "a kernel was running", not "all SMs were busy". Prefer queue-based or latency-based signals for GPU services.

Anything other than CPU or memory in Standard mode needs an **external metrics** pipeline: the Prometheus adapter, or **KEDA** (Kubernetes Event-driven Autoscaling). KEDA is a CNCF project that drives HPA from external scalers (Prometheus, Kafka lag, cloud queues, cron) via a `ScaledObject`, and can scale to zero on its own.

### Scale-to-zero, and what a cold start means for a model

Scale-to-zero saves money when a model is rarely used. The first request after idle pays for: scheduling a pod, pulling the image (532 MB for ours, multiple GB for a CUDA image), downloading model artifacts, loading weights into memory (and, on GPU, onto the device), and warm-up. For our model that is seconds. For a multi-gigabyte model it is minutes. Knative's activator buffers requests during the cold start so they are not dropped, but they wait.

Mitigations: bake the weights into the image or use a node-local cache, use image pre-pulling or lazy-loading snapshotters, keep a minimum of 1 replica for latency-sensitive services, and set a generous `scale-to-zero-pod-retention-period` or **grace period** so that bursty traffic does not flap. For GPU models you almost never want zero.

### GPU scheduling

Kubernetes does not know about GPUs natively. Hardware vendors ship a **device plugin** (NVIDIA's is part of the **GPU Operator**, along with the driver, container toolkit and DCGM exporter) that advertises an **extended resource**, `nvidia.com/gpu`, on nodes. Rules to remember:

- Request it in `resources.limits` (`nvidia.com/gpu: 1`). Whole units only; no overcommit. If you also set `requests` they must equal `limits`.
- Sharing a GPU between pods needs an explicit mechanism: **time-slicing** (no memory isolation), **MIG** (hardware partitions on A100/H100-class cards) or MPS. Without one, a pod holds a whole GPU even at 5% utilisation.
- GPU nodes are expensive, so they are normally **tainted** (managed Kubernetes platforms usually add an `nvidia.com/gpu:NoSchedule` taint to GPU node pools, or you add your own) and your pod needs a matching **toleration**. Use `nodeSelector` or node affinity on a GPU-feature-discovery label such as `nvidia.com/gpu.product` to choose the card model.
- The container needs a CUDA-enabled image whose CUDA/cuDNN versions match what the ONNX Runtime GPU build expects (Day 43), and the driver on the node must be new enough for that CUDA version.
- Autoscaling GPU pods means adding *nodes*: the cluster autoscaler (or Karpenter) has to provision a GPU node, which takes minutes. Plan capacity accordingly.

### Canary rollouts for models

A new model version differs from a new code version: it can be *wrong without failing*. The rollout checks therefore include **behavioural** signals (score distribution, agreement with the champion, business metric), on top of the usual 5xx and latency. Mechanisms:

- **KServe `canaryTrafficPercent`** (Knative mode only): update the predictor spec (new image or `storageUri`), set `canaryTrafficPercent: 10`. KServe tracks the last revision that was fully rolled out and sends the remaining 90% to it; a new revision that fails to become ready gets no traffic. Promote by removing the field or setting 100; roll back by setting 0.
- **Standard mode**: no KServe canary field. Options are two `InferenceService`s behind a weighted route (**Gateway API** `HTTPRoute` `backendRefs` with `weight`, or a mesh), or a progressive-delivery controller (**Argo Rollouts**, **Flagger**) that shifts weights while watching Prometheus.
- **Shadow** (mirror traffic to the new model but discard its responses) and **A/B** variants are Day 54's subject.

## Build (60 min)

> **Cost and safety:** everything here runs locally on kind. It needs Docker, `kind`, `kubectl` and `helm` on your PATH and network access to pull the node image, charts and `registry.k8s.io`/`quay.io`/`ghcr.io` images (several GB across the whole lab on a cold start). The script uses its own kubeconfig file (`labs/week_10/output/kubeconfig-ml-m03`), never touches `~/.kube/config`, and deletes the cluster at the end, even on failure. Check `kind get clusters` before and after.

### Step 1: run the lab

If you have not yet built the image on Day 47, build it first (`uv run python labs/week_10/day_047_build_image.py`; the tag is `mlw-m03-failure-predictor:0.3.0`). Then:

```bash
uv run python labs/week_10/day_049_kserve_on_kind.py
```

It takes about ten minutes the first time. What it does, so that you can do it by hand later:

1. `kind create cluster --name ml-m03 --image kindest/node:v1.35.0` (about 25 s here).
2. Install cert-manager **v1.22.0** with Helm (`oci://quay.io/jetstack/charts/cert-manager --set crds.enabled=true`). KServe's admission webhooks need certificates, and cert-manager issues them.
3. Install KServe **v0.21.0** with two charts, CRDs first: `oci://ghcr.io/kserve/charts/kserve-crd`, then `oci://ghcr.io/kserve/charts/kserve-resources --set kserve.controller.deploymentMode=Standard`. About 30 s each. The controller pod comes up `2/2` (two containers; we did not inspect what the second one is).
4. `kind load docker-image mlw-m03-failure-predictor:0.3.0 --name ml-m03`. A kind node cannot see your host's Docker images; this copies the image into the node's containerd. (The manifest sets `imagePullPolicy: IfNotPresent` so that the kubelet uses it instead of trying to pull a tag that exists in no registry.)
5. Apply [`inferenceservice.yaml`](../../../labs/week_10/k8s/inferenceservice.yaml) and wait for `Ready`.

The script checks which mode is active by reading the ConfigMap:

```text
default deploy config: {
  "defaultDeploymentMode": "Standard"
}
```

and the CRDs the chart installs are `clusterservingruntimes`, `clusterstoragecontainers`, `inferencegraphs`, `inferenceservices`, `servingruntimes` and `trainedmodels` (all in `serving.kserve.io`).

### Step 2: read what KServe generated

The `InferenceService` became Ready in about nine seconds:

```text
NAME                                  URL                                               READY
inferenceservice.../failure-predictor http://failure-predictor-ml-serving.example.com   True

deployment.apps/failure-predictor-predictor   1/1
service/failure-predictor-predictor           ClusterIP   10.96.32.16   <none>   80/TCP
horizontalpodautoscaler.../failure-predictor-predictor   Deployment/failure-predictor-predictor   cpu: <unknown>/60%   1   4   0
pod/failure-predictor-predictor-679c4868b6-v6pnk   1/1   Running
```

One YAML file produced a Deployment, a Service and an HPA, all named `<isvc>-predictor`, owned by the `InferenceService` (delete it and they go). Read the manifest and the objects side by side. Note:

- `scaleMetric: cpu` and `scaleTarget: 60` became the HPA's metric and target; `minReplicas`/`maxReplicas` carried over. KServe also injected an `INFERENCE_SERVICE_NAME` environment variable.
- The URL is `http://failure-predictor-ml-serving.example.com`: KServe builds `<name>-<namespace>.<domain>`, and `example.com` is its default domain. In Standard mode nothing routes that host for you; you attach a Gateway or Ingress.
- Port 80 on the Service maps to the container's 8080. We reach it through `kubectl port-forward svc/failure-predictor-predictor 18330:80`, and both `GET /v1/model` and `POST /v1/predict` returned the right answers (the first reports `"version":"0.3.0"` and `"providers":["CPUExecutionProvider"]`).
- **The HPA shows `0` replicas and `cpu: <unknown>/60%`.** There is no metrics-server on a fresh kind cluster, so the HPA cannot read CPU. The HPA events say so (`FailedGetResourceMetric`: unable to fetch metrics from resource metrics API). Metrics-server is a prerequisite for *any* resource-metric HPA, not a KServe feature.

> **Where it breaks:** (1) Forgetting `kind load` gives `ErrImagePull`/`ImagePullBackOff` for an image that exists only on your host. (2) A pod can be `Running` while the `InferenceService` is not Ready: KServe reads the Deployment's availability, so a failing `readinessProbe` (a model that failed checksum verification, as on Day 47) shows up as `READY False` with a reason in `status.conditions`. Always `kubectl describe isvc` first.

### Step 3: metrics-server and the HPA under load

The script installs metrics-server **v0.9.2** (`kubectl apply -f` of the release's `components.yaml`) and patches in `--kubelet-insecure-tls`, because kind's kubelet serves a self-signed certificate. That flag is for local clusters only; real clusters give the kubelet a proper certificate and metrics-server verifies it.

It then runs a `loadgen` pod *inside* the cluster (the service image running a small Python client: 6 threads, each posting batches of 64 rows to the service DNS name for 150 s) and prints the HPA's view every 15 s:

| t (s) | replicas | HPA CPU reading (target 60%) |
| ---: | ---: | --- |
| 0 | 1 | not yet available |
| 16 | 1 | not yet available |
| 31 | 1 | 1% |
| 47 | **4** | **379%** |
| 62 | 4 | 188% |
| 77 | 4 | 97% |
| 92 | 4 | 100% |
| 123 | 4 | 98% |
| 169 | 4 | 95% |

The loadgen sent 17,716 requests (about 1.13 million rows) before it stopped. Read the table the way an SRE would:

- **A one-step jump.** At 379% over a 60% target the algorithm wants 7 replicas; `maxReplicas: 4` capped it. The HPA event reads `New size: 4; reason: cpu resource utilization (percentage of request) above target`. A scale *up* has no stabilisation delay by default; the delay was metrics availability.
- **It saturated.** With 4 replicas CPU still averaged 95–100% of *request* (not of limit: requests were 250m and limits 1 CPU, so pods can burst above 100%), above the 60% target. The HPA wanted more but was capped. If this were production, that is a page-worthy "HPA at max" condition. Your alert should be `kube_horizontalpodautoscaler_status_current_replicas == kube_horizontalpodautoscaler_spec_max_replicas` for some minutes.
- **Utilisation is a percentage of the request.** That makes `resources.requests.cpu` a *scaling parameter*, not just a scheduling one: halve the request and the same load triggers twice the replicas.
- **Scale-down was not observed.** The HPA's default scale-down stabilisation window is 5 minutes, and the script tears everything down before then. Expect replicas to hold for five minutes after load ends. For models with slow starts, you may want a longer window, normally set through the HPA `behavior` field. We did not check how (or whether) KServe v0.21 exposes `behavior`, so look at its autoscaling docs, or use KEDA, whose `ScaledObject` has an `advanced.horizontalPodAutoscalerConfig.behavior` section, before you rely on it.

Note also that the laptop-class kind node has to run the load generator and all the pods on the same host, so the *absolute* numbers are about this machine; the *shape* (lag, then jump, then cap) is what generalises.

### Step 4: KEDA from the same resource

Next the script installs **KEDA 2.21.2** (`helm install keda kedacore/keda --version 2.21.2`) and applies [`inferenceservice-keda.yaml`](../../../labs/week_10/k8s/inferenceservice-keda.yaml), which differs in annotations (`serving.kserve.io/autoscalerClass: keda`) and in a metrics block that replaces `scaleMetric`:

```yaml
autoScaling:
  metrics:
    - type: External
      external:
        metric:
          backend: prometheus
          serverAddress: http://prometheus.monitoring.svc:9090
          query: sum(rate(http_requests_total{route="/v1/predict"}[1m]))
        target:
          type: Value
          value: "50"
```

KServe created a KEDA `ScaledObject`, and KEDA in turn created an HPA:

```text
scaledobject.keda.sh/failure-predictor-keda-predictor   Deployment  MIN 1  MAX 8  READY True  ACTIVE Unknown  TRIGGERS prometheus
horizontalpodautoscaler.../keda-hpa-failure-predictor-keda-predictor   <unknown>/50 (avg)   1   8   1
```

`READY True` means KEDA accepted the object; `ACTIVE Unknown` and the `<unknown>/50` target are correct, because there is no Prometheus in this cluster for the trigger to query. We have therefore demonstrated the **wiring** (KServe → ScaledObject → HPA), not a Prometheus-driven scale-out. To see the latter, install `kube-prometheus-stack`, point `serverAddress` at it, and add a `ServiceMonitor` or pod annotations so it scrapes `/metrics` (Day 50). Two further caveats: the query in the manifest assumes the metric and label names of our Day 47 service and a Prometheus address that is only illustrative here, and `autoscalerClass: none` or `external` tells KServe not to create an HPA at all, which is how you bring your own autoscaler.

Two autoscalers must never target one Deployment: the lab deletes the KEDA `InferenceService` before moving on.

### Step 5: the parts we cannot run here

[`inferenceservice-knative-canary.yaml`](../../../labs/week_10/k8s/inferenceservice-knative-canary.yaml) (Knative mode, `minReplicas: 0`, `scaleMetric: concurrency`, `scaleTarget: 8`, `canaryTrafficPercent: 10`) and [`inferenceservice-gpu.yaml`](../../../labs/week_10/k8s/inferenceservice-gpu.yaml) (`nvidia.com/gpu: "1"` limit, a `nodeSelector` on `nvidia.com/gpu.product`, a toleration for the `nvidia.com/gpu` taint) were checked with `kubectl apply --dry-run=server` against the live KServe CRD, and both returned `created (server dry run)`.

> **Not executed in the reference run:** Knative scale-to-zero and canary traffic splitting need the Knative-mode install (cert-manager, Istio, the Knative operator and Serving), which we did not install. GPU scheduling needs a GPU node with the NVIDIA device plugin. A server-side dry run validates the object against the CRD *schema* and admission webhooks, nothing more: it proves the manifests are well-formed, not that traffic splits or pods schedule. Expected behaviour per the KServe [canary rollout](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary) and [HPA](https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/hpa-autoscaler) and [KPA](https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/kpa-autoscaler) autoscaler docs.

### Step 6: tear down

The script's `finally` block runs `kind delete cluster --name ml-m03` and then prints:

```text
Deleted nodes: ["ml-m03-control-plane"]
clusters left: (none)
```

Verify yourself with `kind get clusters` and `docker ps --filter name=ml-m03`. Remember that Helm releases and everything in the cluster went with it.

If you later install KServe onto a real cluster, uninstall with `helm uninstall kserve-resources kserve-crd -n kserve` (resources chart first; removing the CRD chart deletes every `InferenceService`) and then delete the namespace.

### Extension tasks

1. Change `scaleTarget` to 30 and `requests.cpu` to 500m. Predict, then measure, the replica count under the same load. (Run the script's HPA section, not the whole thing, to save time.)
2. Add a `PodDisruptionBudget` and `topologySpreadConstraints` to the predictor spec. When do they matter for inference?
3. Write a Gateway API `HTTPRoute` that splits 90/10 between two Standard-mode `InferenceService`s. You do not need a controller to validate the YAML against the CRDs (install the Gateway API CRDs and dry-run).

## Reflect (15 min)

### Check your understanding

1. In Standard mode, you set `canaryTrafficPercent: 20` on an `InferenceService`. What happens, and what do you use instead?
2. The HPA target for your model reads `cpu: 140%/60%` but `maxReplicas` is reached and latency is climbing. Name three things you would check or change.
3. Why is scale-to-zero a poor default for a 6 GB GPU model, and what is the cheaper mitigation?
4. A pod requests `nvidia.com/gpu: 1` and stays `Pending`. List four possible causes.
5. Why do we measure CPU utilisation as a percentage of the *request*, and what is the consequence for how you set requests on an inference pod?

<details>
<summary>Answers</summary>

1. The field is a Knative-mode feature; in Standard mode it has no effect (the rollout is a plain Deployment rollout). Use a weighted route (Gateway API/mesh) across two services, or Argo Rollouts/Flagger, and gate it on behavioural metrics. Check the exact validation behaviour for your KServe version, since we did not test this combination.
2. For example: raise `maxReplicas` or node capacity (check pending pods and the cluster autoscaler); check whether CPU is actually the bottleneck (a thread pool or a single-process Python server may be limited by something else); raise `requests` or fix the thread count so that per-pod throughput is higher; add batching (Day 46); check the downstream dependency; tune the HPA's `behavior` for faster scale-up.
3. Cold starts of minutes (node provisioning, image pull, weight loading) break any latency SLO, and a GPU node held idle costs more than the saving. Keep `minReplicas: 1`, and use a smaller or time-sliced GPU for low-traffic models.
4. No node has a free GPU; the device plugin is not installed or not running; the pod lacks a toleration for the GPU taint; the `nodeSelector` label does not exist; requests do not equal limits for the extended resource; a quota blocks it.
5. The HPA divides usage by the request, so the request defines "100%". Setting requests to what the pod uses at your target load makes the percentage meaningful; setting requests very low makes the HPA scale out too eagerly, and very high makes it scale too late (and wastes the node's schedulable capacity).

</details>

### Journal prompt

In `ml-lab/journal/day-049.md`: *"For my capstone model, which autoscaling signal would I choose and what would I need to measure on Day 58 to justify its target value? What is my cold-start budget?"*

### Study with NotebookLM

Add to your Week 10 notebook:

- this session file,
- [`day_049_kserve_on_kind.py`](../../../labs/week_10/day_049_kserve_on_kind.py) and the four manifests in [`k8s/`](../../../labs/week_10/k8s/) (upload the files),
- KServe's [Standard mode (raw deployment)](https://kserve.github.io/website/docs/admin-guide/kubernetes-deployment) and [KEDA autoscaler](https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/keda-autoscaler) docs, and the [KEDA scalers list](https://keda.sh/docs/latest/scalers/) (as URLs).

Prompts to run:

1. "Explain the Kubernetes HPA algorithm including tolerance, stabilisation windows and the `behavior` field. What changes when the metric is an external metric?"
2. "Compare KServe Standard and Knative modes in a table, and say when I would pick each."
3. "Explain how GPU time-slicing, MIG and MPS differ, and which would suit many small models."

## Stretch goals (optional)

- Install `kube-prometheus-stack` in the cluster, expose the service's `/metrics`, and make the KEDA trigger actually fire. Record the scale-out lag compared with CPU.
- Install Knative Serving in the cluster (read the KServe admin guide for the exact current versions) and run the canary manifest for real.
- Put an Envoy Gateway or Istio ingress in front of Standard mode, and add a weighted canary using the Gateway API.
- Use `kubectl top pod` and the HPA's `behavior` to build a scale-down policy that waits 10 minutes.

## Further reading

- KServe, [documentation](https://kserve.github.io/website/) and [admin guide: Kubernetes deployment installation](https://kserve.github.io/website/docs/admin-guide/kubernetes-deployment).
- Kubernetes, [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) (the algorithm and `behavior`).
- Kubernetes, [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/).
- KEDA, [concepts: scaling deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/).
- Knative, [autoscaling](https://knative.dev/docs/serving/autoscaling/).
- NVIDIA, [GPU Operator documentation](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/).

## New terms

**KServe**, `InferenceService`, **serving runtime** (`ClusterServingRuntime`), storage initializer, **transformer** (KServe component), `InferenceGraph`, Standard mode, Knative mode, **scale-to-zero**, **cold start**, **KEDA**, `ScaledObject`, **extended resource**, device plugin, GPU time-slicing, MIG (Multi-Instance GPU), **canary rollout**, `canaryTrafficPercent`
