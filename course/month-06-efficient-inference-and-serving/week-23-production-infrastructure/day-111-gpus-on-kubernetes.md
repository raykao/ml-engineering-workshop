# Day 111 — GPUs on Kubernetes: NVIDIA GPU Operator, device plugin, MIG (Multi-Instance GPU), time-slicing, AKS node pools

> **Month 6 · Week 23 · Session 111 of 120** · ~2 hours
> **Prerequisites:** Day 107 (vLLM and what fills GPU memory: weights, KV cache, activations), Day 110 (your serving report), a working Docker + kind + kubectl + helm setup
> **You will leave with:** a clear model of how a pod gets a GPU (device plugin or Dynamic Resource Allocation), validated GPU manifests for vLLM, time-slicing, MIG and DRA, a DRA claim actually allocated on a kind cluster, and the exact AKS commands for a GPU node pool

## Learning objectives

- **Explain** the GPU software stack on a Kubernetes node: driver, container toolkit, device plugin, feature discovery and metrics exporter, and what the NVIDIA GPU Operator automates.
- **Compare** the four ways to share or split a GPU (whole GPU, time-slicing, MPS (Multi-Process Service), MIG (Multi-Instance GPU)) on isolation, predictability and fit for LLM serving.
- **Write** Dynamic Resource Allocation (DRA) claims with CEL (Common Expression Language) selectors and device constraints, and explain what DRA fixes compared with `nvidia.com/gpu: 1`.
- **Configure** an AKS (Azure Kubernetes Service) GPU node pool in each of its three driver modes and pick one.
- **Diagnose** "my GPU pod is Pending" from the scheduler's message.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Week 22 |
| 0:10–0:50 | Learn | The node stack, sharing modes, DRA, AKS GPU pools, LLM-specific pod settings |
| 0:50–1:45 | Build | Fake GPUs, server-side validation of real GPU manifests, DRA with the example driver |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. For Llama-3.1-8B in BF16 (bfloat16), what are the three big consumers of GPU memory while serving, and which one grows with concurrency?
2. What does vLLM's `--gpu-memory-utilization 0.90` control?
3. In Day 110's comparison, why did llama-server at concurrency 4 deliver more requests per second than at concurrency 1, while its time per output token (TPOT) went up?
4. Why is single-stream decoding memory-bandwidth-bound?

<details>
<summary>Answers</summary>

1. Weights (about 15 GiB at 16 bits), KV cache (key-value cache: 128 KiB per token for this model, so it grows with concurrent sequences × context length), and activations (a working buffer). The KV cache grows with concurrency.
2. The fraction of the GPU's total memory vLLM may use for weights + activations + KV cache. Whatever remains after weights and the profiled activation peak becomes KV-cache blocks.
3. Continuous batching: each decode step reads the weights once and produces one token for every active sequence, so the batch shares the weight reads. Each step takes a little longer, so TPOT rises, but more tokens come out per second in total.
4. Every new token needs every weight read from memory once, but does only about two floating-point operations per weight. The memory system, not the arithmetic units, sets the pace.

</details>

## Learn (40 min)

You already know how Kubernetes schedules CPU and memory, how node pools and taints work, and how a DaemonSet gets an agent onto every node. Today is only about what changes when the scarce resource is a GPU, and why LLM serving makes those differences matter more.

### 1. Why a GPU is not "just another resource"

CPU and memory are **native resources**: the kubelet discovers them, you can request less than the limit, and the scheduler can overcommit them. A GPU is an **extended resource**, which has three hard rules:

- It is an **integer** count. There's no `nvidia.com/gpu: 0.5`.
- It can't be overcommitted. If you set both a request and a limit, they must be equal (in practice you set only `limits`, and the request defaults to it).
- Kubernetes knows nothing about it beyond the count. It doesn't know the GPU's memory size, model, NVLink topology or health.

That last point is the root of most GPU-on-Kubernetes pain. "One GPU" might be a 16 GB T4 or a 141 GB H200, and the default scheduler can't tell them apart. Teams work around it with node labels and node affinity, and the newer fix is Dynamic Resource Allocation (section 4).

> **In production.** An 8B model in BF16 doesn't fit on a T4 (16 GB), fits with little KV-cache room on an A10 (24 GB), and is comfortable on an 80 GB card. A pod that lands on the wrong "one GPU" fails at load time with CUDA out-of-memory, or starts with so little KV cache that it can batch only a handful of requests. Pin GPU type with labels (or DRA selectors), never by hoping.

### 2. The node stack, bottom to top

```mermaid
flowchart TB
    subgraph node["GPU node"]
        drv["NVIDIA kernel driver"]
        ctk["NVIDIA Container Toolkit<br/>(runtime hook / CDI specs)"]
        dp["Device plugin DaemonSet<br/>advertises nvidia.com/gpu"]
        gfd["GPU Feature Discovery<br/>labels: product, memory, MIG"]
        dcgm["DCGM exporter<br/>Prometheus metrics"]
        kubelet["kubelet"]
        drv --> ctk --> kubelet
        dp -- "gRPC: Register, ListAndWatch, Allocate" --> kubelet
    end
    kubelet -- "node.status.capacity<br/>nvidia.com/gpu: N" --> api["API server / scheduler"]
```

1. **NVIDIA driver.** The kernel module and user-space libraries (`libcuda.so`). The container image carries the CUDA *runtime*. The driver on the host must be new enough for that runtime. This version coupling (driver on the node, CUDA in the image) is the GPU version of "glibc on the host must match the binary".
2. **NVIDIA Container Toolkit.** Makes the device files (`/dev/nvidia*`) and driver libraries appear inside containers. Current versions do it through **CDI (Container Device Interface)**: a JSON/YAML spec that tells the runtime (containerd, CRI-O) which device nodes and mounts make up "GPU 0".
3. **Device plugin.** A DaemonSet that speaks the kubelet's device-plugin gRPC API. It registers `nvidia.com/gpu`, streams the list of healthy devices (`ListAndWatch`), and, when a pod is bound, tells the kubelet which device to inject (`Allocate`). The kubelet puts the count into `node.status.capacity`, and the scheduler subtracts what pods have taken.
4. **GPU Feature Discovery (GFD).** Labels the node with what the scheduler can't see: `nvidia.com/gpu.product`, `nvidia.com/gpu.memory`, `nvidia.com/gpu.count`, MIG capabilities and similar. You use these labels in node affinity.
5. **DCGM exporter.** DCGM (Data Center GPU Manager) metrics for Prometheus: utilisation, framebuffer memory used (`DCGM_FI_DEV_FB_USED`), temperature, power, XID errors, and profiling counters such as `DCGM_FI_PROF_SM_ACTIVE`.

> **In production.** `DCGM_FI_DEV_GPU_UTIL` means "a kernel was running at some point in the sample window", not "the GPU is busy". An LLM server decoding one sequence can show 100% while its streaming multiprocessors (SMs) are mostly idle, waiting on memory. For capacity, watch the server's own metrics (queue depth, KV-cache usage, tokens/s) and the profiling counters, not GPU_UTIL.

**The NVIDIA GPU Operator** installs and upgrades all of this with one Helm chart and one custom resource, `ClusterPolicy`. It also handles the driver (as a container, so nodes need no pre-installed driver), MIG reconfiguration (the MIG manager) and validation pods. As of December 2026 the current release is v26.7.3:

```bash
helm install --wait gpu-operator -n gpu-operator --create-namespace \
  oci://nvcr.io/nvidia/cloud-native-charts/gpu-operator --version=v26.7.3
```

Think of the Operator as cluster-API-style lifecycle management for a whole node software stack. It's the right tool when you run GPUs on many kinds of clusters, or need a feature the managed offering doesn't expose. On a managed service that already installs the driver, you either disable the Operator's driver (`driver.enabled=false`) or tell the managed service not to install one (section 5).

### 3. Sharing and splitting a GPU

LLM serving usually wants *more* GPU than one card (tensor parallelism across 2, 4 or 8). But the long tail of small models, embedding services, rerankers and dev environments wants *less*. There are four options:

| Mode | How it works | Memory isolation | Fault isolation | Predictable latency | Typical LLM use |
| --- | --- | --- | --- | --- | --- |
| **Whole GPU** | One pod owns the device | Yes | Yes | Yes | Production serving of anything ≥ 7B |
| **Time-slicing** | The device plugin advertises each GPU N times; CUDA contexts take turns | **No**: one pod can allocate all memory and make the others OOM | No | No: neighbours steal time | Dev, notebooks, demos |
| **MPS (Multi-Process Service)** | Kernels from several processes run concurrently, each capped to a share of SMs and pinned memory | Limits, not hardware walls | Limited: a fatal fault can affect all clients | Better than time-slicing | Many small inference pods on one big GPU |
| **MIG (Multi-Instance GPU)** | The hardware is split into up to 7 instances, each with its own SMs, L2 cache slice and memory | **Yes** (hardware) | **Yes** | **Yes** | Small models in production, multi-tenant clusters |

**Time-slicing** is configured on the device plugin. The lab's [`02-time-slicing-config.yaml`](../../../labs/week_23/manifests/gpu/02-time-slicing-config.yaml) advertises each GPU as four:

```yaml
sharing:
  timeSlicing:
    resources:
      - name: nvidia.com/gpu
        replicas: 4
```

The node then reports `nvidia.com/gpu: 4` for one physical card. Nothing stops pod A from allocating 15 GB of a 16 GB card, so pod B's model load fails. For LLMs, whose KV-cache allocators deliberately grab most of the memory up front (vLLM's `--gpu-memory-utilization`), time-slicing two servers on one card fails almost immediately unless you lower that flag on both.

**MIG** is a hardware feature of data-centre GPUs from the A100 onwards (A100, H100, H200, B200 and later). On an 80 GB A100 or H100 the profiles are named like `1g.10gb` (one-seventh of the compute, 10 GB), `2g.20gb`, `3g.40gb`, `4g.40gb` and `7g.80gb`. The device plugin exposes them with one of two strategies:

- **single**: every slice on the node is the same size and is still called `nvidia.com/gpu`. Pods don't change.
- **mixed**: each profile becomes its own resource, e.g. `nvidia.com/mig-1g.10gb: 1` (the lab's [`03-mig-pod.yaml`](../../../labs/week_23/manifests/gpu/03-mig-pod.yaml)).

Changing a GPU's MIG layout needs the GPU to be idle and reset, so it's a node-level operation (the Operator's MIG manager does it when you change the `nvidia.com/mig.config` node label). Plan MIG layouts like you plan node pools, not per pod.

> **Infra analogy.** time-slicing is CPU overcommit without cgroups limits; MPS is cgroups `cpu.max` with a shared kernel; MIG is carving a host into VMs with dedicated cores and memory. The analogy breaks on memory: a GPU has no swap and no paging to fall back on, so a memory overrun is an immediate CUDA out-of-memory error, not a slowdown.

### 4. Dynamic Resource Allocation: devices with attributes

A count-based extended resource can't say "a GPU with more than 40 GiB", "two GPUs on the same PCIe root", or "share this GPU with MPS at 50%". **Dynamic Resource Allocation (DRA)** can. It's an API (`resource.k8s.io/v1`) modelled on PersistentVolumes:

| DRA object | Storage analogy | Who creates it |
| --- | --- | --- |
| **ResourceSlice** | The inventory of disks a CSI driver reports | The DRA driver on each node publishes its devices, with typed **attributes** (model, driver version, PCIe root) and **capacity** (memory, compute) |
| **DeviceClass** | StorageClass | Cluster admin or the driver's Helm chart: "devices from driver `gpu.nvidia.com` of type `gpu`" |
| **ResourceClaim** | PersistentVolumeClaim | You, or a **ResourceClaimTemplate** that generates one claim per pod |
| Pod `spec.resourceClaims` + container `resources.claims` | `volumes` + `volumeMounts` | You |

The scheduler reads the ResourceSlices and allocates specific devices that satisfy the claim's **CEL (Common Expression Language) selectors** and **constraints**. The driver's kubelet plugin then prepares the device (through CDI) for the container. From the lab's [`04-dra.yaml`](../../../labs/week_23/manifests/gpu/04-dra.yaml):

```yaml
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: big-gpu
spec:
  spec:
    devices:
      requests:
        - name: gpu
          exactly:
            deviceClassName: gpu.nvidia.com
            selectors:
              - cel:
                  expression: device.capacity['gpu.nvidia.com'].memory.isGreaterThan(quantity("40Gi"))
```

and a two-GPU request for tensor parallelism that must not cross PCIe roots:

```yaml
      requests:
        - name: gpus
          exactly:
            deviceClassName: gpu.nvidia.com
            allocationMode: ExactCount
            count: 2
      constraints:
        - requests: ["gpus"]
          matchAttribute: resource.kubernetes.io/pcieRoot
```

Where DRA stands as of December 2026 (Kubernetes v1.38.0 was released on 2026-12-16):

| Feature | Status |
| --- | --- |
| Core DRA with structured parameters (`resource.k8s.io/v1`) | GA in 1.34 |
| Prioritized list (`firstAvailable`: "an H100, else two A100s") | GA in 1.36 |
| Extended-resource mapping (DeviceClass `extendedResourceName`: unchanged `limits: nvidia.com/gpu` pods served through DRA) | GA in 1.37 |
| Device taints and tolerations | GA in 1.37 |
| Partitionable devices (MIG-style slices advertised dynamically) | GA in 1.38 |
| Consumable capacity (several claims share one device's memory) | GA in 1.38 |

The GPU *driver* side is newer than the API. NVIDIA's DRA driver now lives at [kubernetes-sigs/dra-driver-nvidia-gpu](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu) (v0.5.1). It publishes the `gpu.nvidia.com` and `mig.nvidia.com` DeviceClasses and supports MPS/time-slicing configuration through an opaque `GpuConfig`. Its README still describes the GPU kubelet plugin as disabled by default and not yet officially supported. The ComputeDomains feature (multi-node NVLink on GB200-class systems) is the supported part. Treat DRA for single-node GPUs as "ready to pilot": the API is stable, the driver is maturing. Today's lab runs DRA for real with the community **dra-example-driver**, which publishes fake GPUs with the same shape.

> **In production.** The extended-resource bridge is how a cluster migrates. Install a DRA driver whose DeviceClass sets `extendedResourceName: nvidia.com/gpu`, remove the device plugin from those nodes, and existing pods that say `limits: nvidia.com/gpu: 1` keep working: the scheduler generates a ResourceClaim for them. New workloads use claims with selectors.

### 5. AKS GPU node pools

AKS offers three driver modes for an NVIDIA GPU node pool (docs updated November 2026). Minimum supported size is `Standard_NC4as_T4_v3`, and the VM size and taints can only be set at node-pool creation.

| Mode | Command flags (on `az aks nodepool add`) | AKS installs | You install |
| --- | --- | --- | --- |
| **Managed GPU** (recommended by Microsoft) | `--enable-managed-gpu=true` (Azure CLI ≥ 2.85.0) | Driver, device plugin, DCGM exporter (port 19400), GPU health conditions in Node Problem Detector | Your workloads |
| **Driver only** | `--enable-managed-gpu=false` | Driver | Device plugin and exporter, e.g. the GPU Operator with `driver.enabled=false` |
| **Bring your own** | `--enable-managed-gpu=false --gpu-driver None` (`--gpu-driver` needs Azure CLI ≥ 2.72.2) | Nothing | Everything, e.g. the full GPU Operator |

```bash
az aks nodepool add \
  --resource-group rg-llm --cluster-name aks-llm --name gpunp \
  --node-vm-size Standard_NC24ads_A100_v4 \
  --node-taints sku=gpu:NoSchedule \
  --enable-cluster-autoscaler --min-count 0 --max-count 3 \
  --enable-managed-gpu=true \
  --gpu-mig-strategy Single --gpu-instance-profile MIG1g   # optional: 7 MIG slices per A100
```

Two details to read carefully in the current docs:

- **The default is described two ways.** The managed-GPU article's comparison table lists `--enable-managed-gpu=true` "(or neither flag)", but its *Defaults* paragraph says that with neither flag AKS applies the **Driver only** profile. Don't rely on the default: always pass `--enable-managed-gpu` explicitly.
- **It's immutable.** There's no in-place move from a self-managed GPU pool to a managed one. Create a new pool and drain the old one.

On AKS Automatic or with node auto-provisioning (NAP, Karpenter-based), the same choice lives on the `AKSNodeClass` (`spec.gpu.mode: Driver`, `spec.gpu.nvidia.managementMode: Managed`).

> **Not executed in the reference run:** creating AKS GPU node pools requires an Azure subscription with GPU quota. Expected behaviour per [Create an AKS-managed GPU node pool](https://learn.microsoft.com/azure/aks/aks-managed-gpu-nodes): the pool's nodes report `nvidia.com/gpu` in `kubectl describe node` within a few minutes of joining, and DCGM exporter pods appear in `kube-system`. A `Standard_NC4as_T4_v3` node costs about $0.53/hour pay-as-you-go in East US 2 (Azure Retail Prices API, 19 December 2026); scale to zero when idle.

### 6. What an LLM server pod needs that a web pod doesn't

The lab's [`01-vllm-gpu-deployment.yaml`](../../../labs/week_23/manifests/gpu/01-vllm-gpu-deployment.yaml) shows the shape:

- **`limits: nvidia.com/gpu: "1"`** plus a toleration for the GPU pool's taint (`sku=gpu:NoSchedule` on AKS).
- **A long `startupProbe`** (`failureThreshold: 90` × 10 s = 15 minutes). Downloading 16 GB of weights, loading them and capturing CUDA graphs takes minutes. A readiness or liveness probe without a startup probe will kill the pod in a loop.
- **A memory-backed `/dev/shm`** (`emptyDir: {medium: Memory}`). PyTorch and NCCL (the NVIDIA Collective Communications Library) use shared memory between processes; the container default of 64 MB breaks tensor parallelism.
- **A model cache volume.** An `emptyDir` re-downloads on every restart; Day 112 replaces it with an image volume or a pre-populated cache.
- **CPU and host memory.** The GPU server still tokenizes, schedules and detokenizes on CPU, and loads weights through host memory. Starving it of CPU shows up as high time to first token (TTFT).

## Build (55 min)

You have no GPU, and you don't need one to learn the scheduling half of this. The lab runs three experiments on a kind cluster named `ml-m06`.

### Step 1: Run the lab

```bash
uv run python labs/week_23/day_111_gpu_k8s.py        # about 1-2 minutes; KEEP=1 keeps the cluster
```

The script is [`labs/week_23/day_111_gpu_k8s.py`](../../../labs/week_23/day_111_gpu_k8s.py), with helpers in [`k8s.py`](../../../labs/week_23/k8s.py). It creates the cluster if needed and prints:

```text
cluster ready in 32 s; Kubernetes v1.37.0; node ml-m06-control-plane
NAME                     SHORTNAMES   APIVERSION           NAMESPACED   KIND
deviceclasses                         resource.k8s.io/v1   false        DeviceClass
devicetaintrules                      resource.k8s.io/v1   false        DeviceTaintRule
resourceclaims                        resource.k8s.io/v1   true         ResourceClaim
resourceclaimtemplates                resource.k8s.io/v1   true         ResourceClaimTemplate
resourceslices                        resource.k8s.io/v1   false        ResourceSlice
```

**What just happened?** kind v0.33's default node image runs Kubernetes 1.37, where DRA is GA and served at `resource.k8s.io/v1` with no feature gates. `DeviceTaintRule` is the device-taints feature (GA in 1.37).

### Step 2: Fake GPUs, real scheduling

The device plugin's only job, from the scheduler's point of view, is to make `nvidia.com/gpu: N` appear in `node.status.capacity`. The lab does that step by hand with a status patch (a JSON patch on the node's `status` subresource, retried because a freshly started kubelet can overwrite the first one), then creates three busybox pods that each ask for one GPU:

```text
capacity/allocatable nvidia.com/gpu: 2 2
gpu-pod-0: Running
gpu-pod-1: Running
gpu-pod-2: Pending 0/1 nodes are available: 1 Insufficient nvidia.com/gpu. preemption: 0/1 nodes are available: 1 No preemption victims found for incoming pod.
```

**What just happened?** The scheduler counted: two GPUs, two pods holding one each, the third has nowhere to go. `Insufficient nvidia.com/gpu` is the message you'll see in real clusters when a GPU pool is full or has scaled to zero. On AKS with the cluster autoscaler, this Pending pod is what triggers a GPU node scale-up (minutes, not seconds, for GPU VMs). Notice what the scheduler did *not* check: memory size, model, health. The busybox containers also got no device at all, because no device plugin's `Allocate` ran. The lab removes the fake capacity afterwards.

### Step 3: Validate the real GPU manifests against the API server

```text
01-vllm-gpu-deployment.yaml: exit 0
deployment.apps/vllm-llama-3-1-8b created (server dry run)
02-time-slicing-config.yaml: exit 0
configmap/time-slicing-config-all created (server dry run)
03-mig-pod.yaml: exit 0
pod/small-model-on-a-mig-slice created (server dry run)
04-dra.yaml: exit 0
resourceclaimtemplate.resource.k8s.io/big-gpu created (server dry run)
resourceclaimtemplate.resource.k8s.io/two-gpus-same-pcie-root created (server dry run)
resourceclaimtemplate.resource.k8s.io/mps-shared-gpu created (server dry run)
pod/vllm-dra created (server dry run)
deviceclass.resource.k8s.io/gpu.nvidia.com created (server dry run)
```

`kubectl apply --dry-run=server` runs full admission, including CEL compilation for DRA selectors. Client-side dry-run would not catch the next mistake, which the lab makes on purpose: comparing a memory *quantity* with a plain integer.

```text
a CEL type error is caught at admission:
 The ResourceClaimTemplate "typo" is invalid: spec.spec.devices.requests[0].exactly.selectors[0].cel.expression: Invalid value: "device.capacity['gpu.nvidia.com'].memory > 40": compilation failed: ERROR: <input>:1:42: found no matching overload for '_>_' applied to '(kubernetes.Quantity, int)'
```

**What just happened?** CEL in DRA is typed. Capacities are `Quantity` values, compared with `.isGreaterThan(quantity("40Gi"))`, not `>`. Put `--dry-run=server` in CI for every manifest you ship (Week 24 does).

> **Not executed in the reference run:** these manifests were admitted but not run on a GPU. On a real GPU node, `01-vllm-gpu-deployment.yaml` needs an `hf-token` Secret with access to the gated Llama 3.1 weights; expect the startup probe to pass after a few minutes once weights are downloaded and loaded, per the [vLLM Kubernetes deployment guide](https://docs.vllm.ai/en/stable/deployment/k8s.html).

### Step 4: DRA for real, with fake devices

The lab installs [dra-example-driver](https://github.com/kubernetes-sigs/dra-example-driver) 0.5.0 from its OCI Helm chart with four devices, an extended-resource name and PCIe-root attributes:

```bash
helm upgrade -i --create-namespace -n dra-example-driver dra-example-driver \
  oci://registry.k8s.io/dra-example-driver/charts/dra-example-driver --version 0.5.0 \
  --set kubeletPlugin.numDevices=4 \
  --set deviceClass.extendedResourceName=example.com/gpu \
  --set gpuPublishPCIeRoot=true
```

The driver publishes a ResourceSlice. One device, as the scheduler sees it:

```json
{
 "attributes": {
  "driverVersion": {"version": "1.0.0"},
  "index": {"int": 0},
  "model": {"string": "LATEST-GPU-MODEL"},
  "resource.kubernetes.io/pcieRoot": {"string": "pci0000:00"},
  "uuid": {"string": "gpu-50bd4a40-6da4-19bd-fc51-6a0b3b3abfdb"}
 },
 "capacity": {"compute": {"value": "100"}, "memory": {"value": "80Gi"}},
 "name": "gpu-0"
}
```

Then it applies [`05-dra-example-driver.yaml`](../../../labs/week_23/manifests/gpu/05-dra-example-driver.yaml): four pods asking for devices in three different ways.

```text
== one-gpu-by-claim: Running
GPU_DEVICE_0=gpu-0
GPU_DEVICE_0_SHARING_STRATEGY=TimeSlicing
== two-gpus-tensor-parallel: Running
GPU_DEVICE_1=gpu-1
GPU_DEVICE_3=gpu-3
== one-gpu-by-extended-resource: Running
GPU_DEVICE_2=gpu-2
== one-too-many: Pending 0/1 nodes are available: 1 cannot allocate all claims. preemption: 0/1 nodes are available: 1 Preemption is not helpful for scheduling.
CLAIM                                                   STATE         FOR
one-gpu-by-claim-gpu-m95jt                              gpu-0         one-gpu-by-claim
one-gpu-by-extended-resource-extended-resources-xmsmr   gpu-2         one-gpu-by-extended-resource
two-gpus-tensor-parallel-gpus-vgpq4                     gpu-1,gpu-3   two-gpus-tensor-parallel
total 66 s
```

(The exact device each pod gets can differ between runs.)

**What just happened?**

- `one-gpu-by-claim` used a ResourceClaimTemplate (`gpu-over-40gi`) with a CEL selector (`memory` greater than 40 Gi). The scheduler picked a matching device and the driver injected environment variables naming it. A real driver would inject `/dev/nvidia*` through CDI instead.
- `two-gpus-tensor-parallel` asked for `count: 2` with `matchAttribute: resource.kubernetes.io/pcieRoot`. All four fake devices share one root, so any pair works; on a real 8-GPU server this keeps a tensor-parallel pair on one PCIe switch.
- `one-gpu-by-extended-resource` has **no claim at all**. It says `limits: example.com/gpu: 1`, exactly like a device-plugin pod. Because the DeviceClass sets `extendedResourceName`, the scheduler created the claim `…-extended-resources-xmsmr` for it. That's the migration bridge from section 4.
- `one-too-many` also uses `limits: example.com/gpu: 1`, but all four devices are taken. Its message, "cannot allocate all claims", is the DRA version of `Insufficient nvidia.com/gpu`.

### Step 5: Explore and clean up

With `KEEP=1`, poke around before deleting:

```bash
kubectl --context kind-ml-m06 get resourceslices -o wide
kubectl --context kind-ml-m06 get resourceclaims -A
kubectl --context kind-ml-m06 describe pod one-too-many | tail -5
kind delete cluster --name ml-m06
```

Without `KEEP`, the script deletes the cluster itself.

### Step 6: Your turn

1. Change the `one-gpu-by-claim` selector in `05-dra-example-driver.yaml` to require `memory` greater than 100 Gi, re-run, and read the Pending message.
2. Write (don't apply) a ResourceClaimTemplate using `firstAvailable` that prefers one device with ≥ 80 Gi and falls back to two with ≥ 40 Gi. Validate it with `kubectl apply --dry-run=server`. The [DRA docs](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/) show the field layout.

## Reflect (15 min)

### Check your understanding

1. A colleague time-slices one 24 GB A10 four ways and runs four vLLM pods with default settings. What happens, and what's the minimum fix?
2. Why does MIG need a node-level process (the MIG manager) instead of per-pod configuration?
3. What three things can a DRA claim express that `limits: nvidia.com/gpu: 2` can't?
4. You create an AKS GPU pool with neither `--enable-managed-gpu` nor `--gpu-driver`, then install the full GPU Operator. What might go wrong, and how do you avoid it?
5. A GPU pod has been Pending for six minutes with `Insufficient nvidia.com/gpu`. List three possible causes in a cluster with an autoscaled GPU pool.
6. Why does `DCGM_FI_DEV_GPU_UTIL` at 100% not mean you should add replicas?

<details>
<summary>Answers</summary>

1. The first pod's vLLM grabs about 90% of the 24 GB (default `--gpu-memory-utilization 0.9`); the others fail with out-of-memory at startup. Time-slicing shares compute time, not memory. Minimum fix: set `--gpu-memory-utilization` on each to about 0.22 (and accept a small KV cache), or better, use MIG-capable hardware or one server with multi-LoRA instead of four servers.
2. MIG geometry is set in the GPU itself and changing it needs the GPU to be idle and reset. That's a node operation that would kill every pod on that GPU, so it's done by draining and relabelling the node, not per pod.
3. Device attributes (e.g. memory > 40 Gi, a specific model or driver version), constraints across devices (same PCIe root or NVLink domain), and device configuration (MPS or time-slicing parameters). Also alternatives through prioritized lists, and shared consumable capacity.
4. Depending on which description of the default applies, AKS installs the driver (Driver only) or the managed stack, and then the Operator also tries to install a driver and device plugin. You get conflicting drivers or two device plugins. Avoid it by being explicit: `--enable-managed-gpu=false --gpu-driver None` for the full Operator, or `--enable-managed-gpu=false` plus `driver.enabled=false` in the Operator.
5. The pool is at `--max-count` already; the autoscaler is still provisioning a GPU VM (they're slow, and quota or regional capacity can block them); the pod lacks the toleration for the pool's taint so it only "fits" nowhere; the device plugin on the new node isn't healthy yet, so capacity hasn't appeared. Check `kubectl describe pod`, the autoscaler status ConfigMap, and the node's `capacity`.
6. It only says a kernel ran during each sample period. A memory-bound decode can keep it at 100% with most SMs idle, so it says nothing about headroom. Scale on the serving engine's queue depth, KV-cache usage or latency against your SLO (Day 113).

</details>

### Journal prompt

Your platform team runs about 30 small models (embeddings, rerankers, a 1B classifier) and three 8B chat models. Sketch the node pools and sharing modes you'd use, and what would make you switch from device plugin to DRA.

### Study with NotebookLM

Add to this week's notebook: this session, the [NVIDIA GPU Operator docs](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/index.html), the [Kubernetes DRA concept page](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/), and the [AKS managed GPU node pools article](https://learn.microsoft.com/azure/aks/aks-managed-gpu-nodes). Prompts:

- "Make a decision table: time-slicing vs MPS vs MIG vs whole GPU for five workload types, with one risk for each."
- "Quiz me on the DRA objects and their storage-API analogues, then on which DRA features are GA in which Kubernetes version."
- "Explain the three AKS GPU driver modes and when the GPU Operator should install the driver itself."

## Stretch goals (optional)

- Install the NVIDIA device plugin's Helm chart on kind anyway and read its logs: it should report that it can't find NVML (the NVIDIA Management Library) and advertise nothing. That's what a GPU node with a broken driver looks like.
- Write a Prometheus alert on `DCGM_FI_DEV_XID_ERRORS` and research which XID codes mean "drain this node".
- Read the KEP (Kubernetes Enhancement Proposal) for partitionable devices (KEP-4815) and explain how it could replace the MIG manager's node relabelling.

## Further reading

- [NVIDIA GPU Operator documentation](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/index.html), including the time-slicing and MIG pages.
- [Kubernetes: Dynamic Resource Allocation](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/).
- [Kubernetes: Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/).
- [AKS: Create an AKS-managed GPU node pool](https://learn.microsoft.com/azure/aks/aks-managed-gpu-nodes) and [Use GPUs on AKS (self-managed)](https://learn.microsoft.com/azure/aks/use-nvidia-gpu).
- [NVIDIA Multi-Instance GPU User Guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/index.html).
- [kubernetes-sigs/dra-example-driver](https://github.com/kubernetes-sigs/dra-example-driver).

## New terms

extended resource, device plugin, NVIDIA Container Toolkit, CDI (Container Device Interface), GPU Feature Discovery (GFD), DCGM exporter, NVIDIA GPU Operator, `ClusterPolicy`, time-slicing (GPU), MPS (Multi-Process Service), MIG (Multi-Instance GPU), MIG profile (`1g.10gb`), MIG strategy (single, mixed), Dynamic Resource Allocation (DRA), ResourceSlice, DeviceClass, ResourceClaim / ResourceClaimTemplate, CEL selector, device constraint (`matchAttribute`), extended-resource mapping (DRA), managed GPU node pool (AKS), `/dev/shm` for NCCL, startup probe (model load)
