# Day 112 — Model storage and distribution: object storage, OCI (Open Container Initiative) artifacts for models, caching, cold starts

> **Month 6 · Week 23 · Session 112 of 120** · ~2 hours
> **Prerequisites:** Day 104 (your Q4_K_M GGUF file), Day 111 (the kind cluster helpers), Docker and kind
> **You will leave with:** your GGUF pushed to an OCI registry four different ways with an eval report attached, proof of which shapes a Kubernetes image volume can mount, a reproducible "modelcar" image built without Docker, and a cold-start budget for real model sizes

## Learning objectives

- **Compare** the places model weights can live (model hub, object storage, shared file systems, OCI registries) on cold-start time, caching, provenance and operational fit.
- **Explain** how an OCI artifact differs from a container image, and what `artifactType`, media types, digests and referrers give you for models.
- **Package** one model as a raw ORAS artifact, a KitOps ModelKit, a CNCF ModelPack and a modelcar image, and say which one each runtime (KServe, Kubernetes image volumes, Docker Model Runner) can consume.
- **Calculate** a scale-from-zero budget (pull, load, warm-up) and name the caching layer that removes each term.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 111 |
| 0:10–0:50 | Learn | Where weights live, OCI artifacts for models, KServe storage URIs, image volumes, cold-start maths |
| 0:50–1:45 | Build | Push, attach, pull, mount and time your model |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What does the device plugin put in `node.status.capacity`, and what does the scheduler *not* know about a GPU?
2. Why does a vLLM pod need a long `startupProbe`?
3. In DRA (Dynamic Resource Allocation), what plays the role of a StorageClass, and what plays the role of a PersistentVolumeClaim?
4. Why is time-slicing a poor fit for two vLLM servers on one GPU?

<details>
<summary>Answers</summary>

1. An integer count such as `nvidia.com/gpu: 2`. The scheduler doesn't know the GPU's memory size, model, topology or health.
2. Startup downloads and loads gigabytes of weights, profiles memory and may capture CUDA graphs. That takes minutes; without a startup probe, liveness or readiness checks restart the pod before it's ready.
3. DeviceClass plays StorageClass; ResourceClaim (or a ResourceClaimTemplate) plays PersistentVolumeClaim.
4. Time-slicing shares compute time but not memory. Each vLLM grabs about 90% of GPU memory for weights and KV cache by default, so the second one fails with out-of-memory.

</details>

## Learn (40 min)

A container image for a web service is typically tens to hundreds of megabytes and changes on every commit. A model is 0.1 to several hundred gigabytes and changes rarely. Most of today follows from that inversion: the model, not the code, dominates your pull time, your node disk, your cold start and your supply chain.

### 1. Where weights can live

| Option | How the pod gets the weights | Strengths | Weaknesses |
| --- | --- | --- | --- |
| **Model hub** (Hugging Face Hub, `hf://` URIs) | Server downloads at startup (`vllm serve org/model`) | Zero packaging work | Internet dependency at startup; rate limits; a mutable `main` revision unless you pin a commit; no control over availability |
| **Object storage** (Azure Blob, S3, GCS) | Init container or the server's own loader downloads; or a FUSE mount (BlobFuse2 via the Azure Blob CSI driver) | Cheap, huge, regional; fine-grained access with workload identity | Each new pod re-downloads unless you add a cache; FUSE mounts make the loader's random reads slow |
| **Shared file system** (Azure Files, NFS, Azure Managed Lustre) via a PersistentVolume | Mounted read-only into every replica | One copy for many pods; instant "download" | Load time is then bound by the file system's throughput; a single storage dependency for every replica |
| **OCI registry** (ACR, GHCR, Harbor) as an artifact or image | Pulled by the container runtime (image volume, modelcar) or by a tool (`oras pull`, storage initializer) | Same registry, auth, geo-replication, immutability, signing and admission policy as your images; node-level caching by the runtime | Multi-gigabyte layers stress registries and node disks; the shape of the artifact decides who can consume it (section 3) |

None of these is "right". But for a platform team the OCI option has a property the others don't: **you already operate it**, and every control you've built for container images (digest pinning, Notation or cosign signatures, admission policies, vulnerability-scan gates, geo-replication) applies to models for free.

> **In production.** Pin model versions by *content*, not name. `meta-llama/Llama-3.1-8B-Instruct` on the Hub is a moving `main` branch unless you pass a revision (commit SHA); an OCI tag can move too. Pin the OCI digest (`@sha256:…`) or the Hub commit in your deployment, exactly as you do for images.

### 2. OCI artifacts: the registry doesn't care what's in the blob

An OCI registry stores **blobs** addressed by their SHA-256 digest, and **manifests** that list blobs. Since OCI image and distribution specs 1.1, a manifest can declare an **`artifactType`** that says "this isn't a runnable image", and each layer has a **media type** that says what the blob is. Here's the manifest the lab pushes with [ORAS](https://oras.land/) (OCI Registry As Storage) 1.5.0:

```json
{
  "mediaType": "application/vnd.oci.image.manifest.v1+json",
  "artifactType": "application/vnd.mlw.model.v1",
  "config": {"mediaType": "application/vnd.oci.empty.v1+json", "size": 2, "data": "e30="},
  "layers": [
    {
      "mediaType": "application/vnd.mlw.model.gguf.v1",
      "digest": "sha256:058f4a4c59ea596e21e922ab2fa3d71829da5f038fcf1f6215fca9dcfb05febe",
      "size": 105459424,
      "annotations": {"org.opencontainers.image.title": "smollm2-135m-instruct-Q4_K_M.gguf"}
    }
  ],
  "annotations": {"io.mlw.quantization": "Q4_K_M", "org.opencontainers.image.licenses": "Apache-2.0", "...": "..."}
}
```

Three things to notice:

- The layer's digest **is** the SHA-256 of your GGUF file. Content addressing gives you an integrity check on every pull, with no extra tooling.
- The config is the 2-byte empty JSON object `{}` (`e30=` in base64), the OCI-recommended placeholder for artifacts that need no config.
- Nothing here tells a container runtime how to turn the blob into a file system. That matters in section 4.

**Referrers.** OCI 1.1 also added a **`subject`** field: a manifest can point at another manifest's digest. The registry's referrers API lists everything pointing at a model: signatures, SBOMs (software bills of materials), provenance, and, today, an eval report. Attaching a referrer doesn't change the model's digest, so you can add evidence after publishing without re-tagging.

> **Infra analogy.** referrers are to an artifact what annotations on a Kubernetes object are, if annotations were themselves immutable, signed objects. The analogy breaks on discovery: you list referrers through a registry API call, not by reading the original manifest.

### 3. Four ways to package a model as OCI

| Format | Who defines it | What's in the manifest | Who consumes it today |
| --- | --- | --- | --- |
| **Raw ORAS artifact** | You (custom media types) | Your files as layers, your media types | Anything you write with `oras pull`; KServe's storage initializer with `oci+fetch://` expects an image shape, not this |
| **KitOps ModelKit** | KitOps (CNCF sandbox project), the `kit` CLI | `application/vnd.kitops.modelkit.*` config and layers for model, code, datasets and docs, described by a `Kitfile` | `kit pull` / `kit unpack`; KitOps' own Kubernetes init container |
| **CNCF ModelPack** | The CNCF [ModelPack specification](https://github.com/modelpack/model-spec) (vendor-neutral) | `application/vnd.cncf.model.*` media types (e.g. `application/vnd.cncf.model.weight.v1.tar`) | `kit pack --use-model-pack`, Docker Model Runner (`docker model package --format cncf`), the ModelPack tools |
| **Modelcar / model image** | Convention: a normal OCI *image* whose file system holds the model (KServe's name is "modelcar") | Image config with `rootfs.diff_ids`, tar layers | Every container runtime: Kubernetes image volumes, KServe `oci+native://` and `oci+fetch://`, plain `FROM scratch` + `COPY` builds. KServe `oci://` also needs a shell in the image (see below) |

**Docker Model Runner** deserves a mention because it's on many laptops: `docker model pull ai/smollm2` pulls GGUF models packaged as OCI artifacts from Docker Hub, `docker model run` serves them through llama.cpp with an OpenAI-compatible API, and `docker model package --gguf ./model.gguf --push <ref>` publishes your own (`--format docker` or `--format cncf`).

> **Not executed in the reference run:** Docker Model Runner isn't installed on the reference machine (it needs Docker Desktop, or the Docker Engine `docker-model-plugin` on Linux). Expected behaviour per [the Docker Model Runner docs](https://docs.docker.com/ai/model-runner/): `docker model package` pushes an OCI artifact that `docker model pull` and `docker model run` consume. The lab covers the same idea with ORAS and KitOps.

### 4. Getting a model into a Kubernetes pod

**Kubernetes image volumes** (KEP-4639: alpha in 1.31, beta in 1.34, **GA in 1.36**) mount an OCI image's file system read-only into a pod, without running it:

```yaml
volumes:
  - name: model
    image:
      reference: myregistry.azurecr.io/models/smollm2-135m-instruct:q4_k_m-image
      pullPolicy: IfNotPresent
containers:
  - name: server
    volumeMounts:
      - {name: model, mountPath: /models, subPath: models, readOnly: true}
```

The kubelet asks the runtime to pull it, using the same credentials, caching and garbage collection as container images, and the runtime unpacks it once per node. That's the point: **ten replicas on one node share one unpacked copy**, and a rescheduled pod on a warm node starts with zero download.

There's a catch that the lab proves, and that most blog posts skip: the runtime unpacks **image-shaped** content only. It needs tar layers plus an image config whose `rootfs.diff_ids` lists them. Raw ORAS artifacts, ModelKits and ModelPacks pull successfully, and then mount as **empty directories**. You'll see this with your own eyes in Build step 4.

**KServe storage URIs** (v0.21.0) offer several paths for the same registry:

| `storageUri` scheme | Mechanism |
| --- | --- |
| `hf://org/model`, `s3://`, `gs://`, `https://` (Azure Blob), `pvc://` | The **storage initializer** init container downloads into an `emptyDir` (or the PVC is mounted) |
| `oci://registry/repo:tag` | **Modelcar**: the image runs as a sidecar container sharing the pod's process namespace; the server reads the model through `/proc/<pid>/root`. The sidecar's command is `sh -c "ln -sf /proc/$$/root/models … && sleep infinity"`, so the image needs a shell: build it `FROM busybox`, not `FROM scratch` |
| `oci+native://registry/repo:tag` | A Kubernetes **image volume** (needs a runtime that supports them) |
| `oci+fetch://registry/repo:tag` | The storage initializer pulls the image's layers and extracts them (useful for air-gapped clusters or runtimes without image volumes) |

All three OCI schemes expect a model *image*, which is why the lab builds one.

### 5. Cold starts: the arithmetic

Scale-from-zero time for an LLM replica is roughly:

```text
cold start = node provisioning (if no warm node)
           + container start
           + fetch weights   = model bytes × 8 / network bits per second   (0 if cached on the node)
           + load weights    = model bytes / storage→host→GPU bytes per second
           + warm-up         (CUDA graph capture, torch.compile, first-request JIT)
```

In words: you pay for moving every byte across the network once, then across the storage and PCIe paths once, plus fixed overheads. The lab computes the middle three terms with [`capacity.cold_start_seconds`](../../../labs/week_23/capacity.py) for a 5 s container start and a 2 GB/s load path:

| Model | Size | 1 Gbit/s | 10 Gbit/s | 25 Gbit/s | Cached on node |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M Q4_K_M | 0.1 GB | 6 s | 5 s | 5 s | 5 s |
| Llama-3.1-8B Q4_K_M | 4.9 GB | 46 s | 11 s | 9 s | 7 s |
| Llama-3.1-8B BF16 | 16.1 GB | 142 s | 26 s | 18 s | 13 s |
| Llama-3.1-70B BF16 | 141.2 GB | 1,205 s | 189 s | 121 s | 76 s |

Reading the table: once a model is tens of gigabytes, the network term dominates unless the bytes are already on the node, and even then loading 141 GB takes over a minute. Add GPU node provisioning (several minutes for a new GPU VM) and warm-up (often 30–90 s for vLLM with CUDA graphs) and you see why "scale to zero" for big models is a batch-workload pattern, not an interactive one.

What removes each term:

| Term | Mitigation |
| --- | --- |
| Node provisioning | Keep a warm minimum (`minReplicas: 1`, or a buffer of idle GPU nodes); scheduled pre-scaling before known peaks |
| Fetch | Image volumes or modelcars with node-level image caching; a pre-pull DaemonSet; peer-to-peer distribution between nodes (Spegel, Dragonfly); registry geo-replication (ACR) close to the cluster |
| Load | Local NVMe instead of network storage; safetensors with memory mapping; parallel streaming loaders (vLLM `--load-format runai_streamer` streams safetensors from object storage with concurrency); smaller weights (quantization, Week 21) |
| Warm-up | Cache compiled artefacts (vLLM's torch.compile cache) on a volume; send a warm-up request before marking Ready |

> **In production.** The cheapest cold start is the one you don't take. Most LLM platforms keep at least one warm replica per model and scale *out* on load (Day 113), reserving scale-from-zero for rarely used models where a minute of latency on the first request is acceptable, and say so in the SLO.

## Build (55 min)

### Step 1: Run the lab

```bash
uv run python labs/week_23/day_112_oci_models.py      # about 3 minutes; KIND=0 skips the cluster part
```

The script is [`labs/week_23/day_112_oci_models.py`](../../../labs/week_23/day_112_oci_models.py), with packaging helpers in [`oci.py`](../../../labs/week_23/oci.py). It starts a local `registry:3` container on `localhost:18650` (named `mlw-m06-registry`), and downloads `oras` 1.5.0 and `kit` 1.17.0 into `~/.cache/mlw-m06/bin`, verifying their published SHA-256 checksums.

> On your own machine, any registry works: `docker run -d -p 5000:5000 registry:3` locally, or ACR (`oras login myregistry.azurecr.io` with an Entra token) and GHCR (`oras login ghcr.io`) for real. Drop `--plain-http` when the registry has TLS.

### Step 2: Push the raw artifact, pull it back, verify

```text
registry localhost:18650/models; smollm2-135m-instruct-Q4_K_M.gguf: 100.6 MiB
Version:        1.5.0
push 0.45 s, pull 0.19 s, sha256 matches: True
```

The equivalent commands:

```bash
oras push localhost:18650/models/smollm2-135m-instruct:q4_k_m --plain-http \
  --artifact-type application/vnd.mlw.model.v1 \
  --annotation io.mlw.quantization=Q4_K_M \
  smollm2-135m-instruct-Q4_K_M.gguf:application/vnd.mlw.model.gguf.v1
oras pull localhost:18650/models/smollm2-135m-instruct:q4_k_m --plain-http -o pulled/
oras manifest fetch localhost:18650/models/smollm2-135m-instruct:q4_k_m --plain-http
```

**What just happened?** The script asserts that the layer digest in the manifest equals the SHA-256 of your GGUF: the registry is your integrity check. Look at the manifest's annotations in the log, though: `oras push` adds `org.opencontainers.image.created` with the current time, so pushing the same file twice gives two different *manifest* digests (same layer digest). Step 5 deals with that.

### Step 3: Attach an eval report as a referrer

```bash
oras attach localhost:18650/models/smollm2-135m-instruct:q4_k_m --plain-http \
  --artifact-type application/vnd.mlw.eval-report.v1+json eval-report.json:application/json
oras discover localhost:18650/models/smollm2-135m-instruct:q4_k_m --plain-http --format tree
```

```text
localhost:18650/models/smollm2-135m-instruct@sha256:da21fff8ffe75e44c60a152118dcae4897279ff2bb8b9fd66ceef07bee192c18
└── application/vnd.mlw.eval-report.v1+json
    └── sha256:26afa0fd2cfd9cec7bfd7942901526c3cdbd2ba84477c595b685cd88dac435d6
        └── [annotations]
            └── org.opencontainers.image.created: "2026-12-20T05:20:09Z"
```

(Your manifest digests will differ because of the timestamps.) The report holds Day 105's perplexity and accuracy numbers for Q4_K_M. Day 114 attaches a signature the same way, and Week 24's pipeline attaches both.

### Step 4: KitOps ModelKit and CNCF ModelPack

`kit init` writes a `Kitfile`:

```yaml
manifestVersion: 1.0.0
package:
  name: smollm2-135m-instruct
  description: Q4_K_M GGUF
  authors: [mlw]
model:
  name: smollm2-135m-instruct-Q4_K_M
  path: smollm2-135m-instruct-Q4_K_M.gguf
docs:
  - path: README.md
    description: Readme file
```

and `kit pack … --push` (plus `--use-model-pack` the second time) produces:

```text
modelkit   artifactType application/vnd.kitops.modelkit.manifest.v1+json
           layers: application/vnd.kitops.modelkit.model.v1.tar (105461248), application/vnd.kitops.modelkit.docs.v1.tar (2048)
modelpack  artifactType application/vnd.cncf.model.manifest.v1+json
           layers: application/vnd.cncf.model.weight.v1.tar (105461248), application/vnd.cncf.model.doc.v1.tar (2048)
```

**What just happened?** Both formats separate *kinds* of content (weights, docs, and optionally code and datasets) into typed layers, so tools can pull only the weights. ModelPack is the vendor-neutral version of the same idea. Both are tar layers, but neither has an image config with `rootfs.diff_ids`.

### Step 5: Build a reproducible modelcar image without Docker

[`oci.push_model_image`](../../../labs/week_23/oci.py) writes a tar with fixed owners, modes and timestamps (`mtime` 0, uid/gid 0, sorted entries), an image config listing that tar's digest as its only `diff_id`, and pushes both with ORAS, pinning `org.opencontainers.image.created` to 1970-01-01 (the same idea as `SOURCE_DATE_EPOCH` in reproducible builds). It builds the image twice from scratch:

```text
modelcar image sha256:f0a1071bd07e97887dc13f3d23430338609c200410def93a3a902e3dacd04433 (rebuilt: sha256:f0a1071bd07e97887dc13f3d23430338609c200410def93a3a902e3dacd04433, identical: True)
```

**What just happened?** Same inputs, same digest, on any machine. That makes "did this model change?" a string comparison, and lets a signature from Day 114 or a provenance attestation from Week 24 refer to something you can rebuild and check. A `Dockerfile` with `FROM scratch` and `COPY model.gguf /models/` gives a working modelcar too, but BuildKit only produces stable digests if you also pin timestamps (`SOURCE_DATE_EPOCH`, `rewrite-timestamp=true`).

### Step 6: Which shapes can an image volume mount?

The script creates a kind cluster (`ml-m06`, Kubernetes 1.37) and one busybox pod with **four image volumes**, one per format, then lists each from inside the container:

```text
/m/image: 1 files, 102996 KiB
/m/modelkit: 0 files, 4 KiB
/m/modelpack: 0 files, 4 KiB
/m/raw: 0 files, 4 KiB
```

and the kubelet's events:

```text
Pulled: Successfully pulled image "localhost:18650/models/smollm2-135m-instruct:q4_k_m" in 236ms
Pulled: Successfully pulled image "localhost:18650/models/smollm2-modelkit:q4_k_m" in 237ms
Pulled: Successfully pulled image "localhost:18650/models/smollm2-modelpack:q4_k_m" in 28ms
Pulled: Successfully pulled image "localhost:18650/models/smollm2-135m-instruct:q4_k_m-image" in 436ms
```

**What just happened?** All four pulls *succeeded*: containerd downloaded every blob (the image sizes reported match the GGUF). Only the image-shaped artifact produced files. For the other three, containerd had nothing it recognised as a file-system layer to unpack, so the pod got an empty directory **and no error**. If you ship a ModelKit or raw artifact to an `image:` volume or KServe `oci+native://`, your server starts, finds no model, and fails with a confusing "file not found". Build model images for runtime consumption; keep ModelKits/ModelPacks for tool-driven pulls, or convert.

(The pull times here are loopback with no TLS: about 4.4 Gbit/s effective.)

### Step 7: Cold-start table

The script finishes with the table from Learn section 5. Change the assumptions in `cold_start_seconds` (e.g. `load_gbps=0.5` for a FUSE-mounted blob, `warmup_s=60` for vLLM with CUDA graphs) and re-read it.

The script stops the registry and deletes the cluster unless you set `KEEP=1`. Check with `docker ps` and `kind get clusters`.

### Step 8: Your turn

1. Push your Month 5 merged fine-tune (or the base model's `model.safetensors` and `config.json`) as a modelcar image with `oci.push_model_image`, mapping each file under `models/`. Confirm the digest is stable across two pushes.
2. Write the `LLMInferenceService` (or `InferenceService`) snippet that would serve it with `storageUri: oci+native://…` and compare with Day 113's manifests.

## Reflect (15 min)

### Check your understanding

1. Why is the GGUF's SHA-256 equal to a layer digest in the raw ORAS manifest, and why might the *manifest* digest still change between two pushes of the same file?
2. What's the difference between a referrer and a tag, and why use a referrer for an eval report?
3. A teammate packs a model with `kit pack --use-model-pack`, deploys it with KServe `oci+native://` and the server logs "model file not found". Explain what happened and two fixes.
4. Using the cold-start formula, estimate scale-from-zero time for a 16 GB model over 10 Gbit/s with a 60 s vLLM warm-up and a 5-minute GPU node provisioning. Which term would you attack first?
5. Name one advantage of object storage over an OCI registry for models, and one of the reverse.

<details>
<summary>Answers</summary>

1. ORAS uploads the file as a blob unchanged, and a blob's digest is the SHA-256 of its bytes. The manifest also contains annotations, and `oras push` adds a `created` timestamp by default, so a second push makes a different manifest (and digest) around the same layer. Pin the timestamp to make it reproducible.
2. A tag is a mutable name for one manifest; a referrer is an immutable manifest whose `subject` points at another manifest's digest. Attaching the eval report as a referrer binds it to that exact model version without changing the model's digest or moving any tag.
3. ModelPack layers are typed tar blobs without an image config listing `rootfs.diff_ids`, so the runtime pulls them but unpacks nothing; the volume is empty. Fix: package the model as an image (modelcar) for `oci+native://`/`oci://`, or use a consumer that understands ModelPack (e.g. a `kit unpack` init container, or `oci+fetch://` if the storage initializer supports that format in your KServe version).
4. About 300 s (node) + 5 s (container) + 13 s (fetch) + 8 s (load at 2 GB/s) + 60 s (warm-up) ≈ 6.5 minutes. Attack node provisioning first: keep a warm GPU node or a minimum replica.
5. Object storage: cheap, practically unlimited, easy to stream ranges in parallel, and usable by non-Kubernetes consumers. Registry: the same auth, signing, admission policy, digest pinning and node-level caching you already run for images.

</details>

### Journal prompt

Your organisation already runs ACR with geo-replication, Notation signing and an admission policy that only allows signed images. Write a paragraph arguing for (or against) storing production models in ACR as images instead of in Blob storage, including what would have to change in the model-release pipeline.

### Study with NotebookLM

Add: this session, the [OCI image spec's artifact guidance](https://github.com/opencontainers/image-spec/blob/main/manifest.md#guidelines-for-artifact-usage), the [Kubernetes image volume docs](https://kubernetes.io/docs/tasks/configure-pod-container/image-volumes/), the [KServe OCI storage docs](https://kserve.github.io/website/docs/model-serving/storage/providers/oci), and the [ModelPack spec](https://github.com/modelpack/model-spec). Prompts:

- "Compare raw ORAS artifacts, ModelKits, ModelPacks and model images: who can consume each, and what breaks if you pick the wrong one?"
- "Walk me through the cold-start formula for a 70B model and propose a cache design that keeps p99 scale-out under 60 seconds."
- "Quiz me on OCI 1.1: artifactType, subject, referrers API, empty config."

## Stretch goals (optional)

- Split a large safetensors model into one layer per shard and measure parallel pull time against a single-layer image.
- Install [Spegel](https://github.com/spegel-org/spegel) on a three-node kind cluster and measure the second node's image-volume pull time.
- Sign the modelcar image with cosign or Notation and write a Kyverno or Ratify policy that refuses unsigned model images.

## Further reading

- [OCI Image Format Specification: manifest and artifact guidelines](https://github.com/opencontainers/image-spec/blob/main/manifest.md).
- [ORAS documentation](https://oras.land/docs/).
- [Kubernetes: Use an Image Volume With a Pod](https://kubernetes.io/docs/tasks/configure-pod-container/image-volumes/).
- [KServe: OCI storage (modelcars and image volumes)](https://kserve.github.io/website/docs/model-serving/storage/providers/oci).
- [KitOps documentation](https://kitops.org/docs/overview/) and the [CNCF ModelPack specification](https://github.com/modelpack/model-spec).
- [Docker Model Runner](https://docs.docker.com/ai/model-runner/).

## New terms

OCI artifact, `artifactType`, media type, blob (OCI), empty config descriptor, referrer (`subject`, referrers API), ORAS (OCI Registry As Storage), KitOps ModelKit, Kitfile, CNCF ModelPack, modelcar, model image, Kubernetes image volume, storage initializer, `oci+native://` / `oci+fetch://`, Docker Model Runner, reproducible artifact (pinned timestamps), cold start (model serving), warm-up (CUDA graphs, compile cache), Run:ai Model Streamer, peer-to-peer image distribution
