# Day 118 — Quantize and export (GGUF and/or ONNX), package, sign

> **Month 6 · Week 24 · Session 118 of 120** · ~2 hours · **Final capstone, day 3 of 5**
> **Prerequisites:** Day 117 (a gated, merged model), Days 103–105 (GGUF, llama.cpp's model format; llama.cpp; the quantization eval matrix), Day 108 (ONNX Runtime GenAI; ONNX is the Open Neural Network Exchange format), Days 112 and 114 (Open Container Initiative (OCI) artifacts, model signing and attestations)
> **You will leave with:** a quantized export chosen by a pre-registered packaging gate, a release directory (model, model card, eval report, training manifest, Kitfile, checksums), a signature that breaks on a one-byte edit, a model image in a registry with its signature and eval report attached as referrers, and a release workflow that does all of it keylessly on a tag

## Learning objectives

- **Choose** an export format and precision from the target runtime, and calibrate an importance matrix on your own task's prompts.
- **Evaluate** every exported file through the server that will run it, and select a release with a rule written before you saw the results.
- **Assemble** a release directory whose every file is evidence, and generate the model card's factual sections from the eval reports.
- **Sign** the directory with OpenSSF (Open Source Security Foundation) model signing, keyed locally and keyless in CI (continuous integration), and explain what the signature does and doesn't bind.
- **Publish** the model as an OCI (Open Container Initiative) image with a deterministic digest, attach evidence as referrers, and attest it in GitHub Actions.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Weeks 21 and 23 |
| 0:10–0:30 | Learn | Format by runtime; task-calibrated quantization; the release as evidence; signing and distribution |
| 0:30–1:45 | Build — Package and sign | Run the reference, read the gate, inspect the release, tamper, publish, read the release workflow |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

1. Day 103: what does the `K` in `Q4_K_M` refer to, and what does the `M` mean?
2. Day 104: what does an importance matrix change in the quantized file, and what does it need as input?
3. Day 112: a Kubernetes image volume mounts a raw ORAS (OCI Registry As Storage) artifact as an empty directory. What shape must the artifact have instead?
4. Day 114: in keyless Sigstore signing from GitHub Actions, what identity ends up in the signing certificate?
5. Day 117: name four things the training manifest records, and why the release should carry it.

<details>
<summary>Answers</summary>

1. **K-quants**: weights are quantized in super-blocks of 256 values split into sub-blocks, each with its own quantized scale (and minimum), which spends a few extra bits on scales to cut error. `M` (medium) is the mix: most tensors in Q4_K, with some sensitive ones (parts of the attention value and feed-forward down projections) kept in Q6_K. `S` and `L` mixes keep fewer or more.
2. It weights the rounding error per input channel by how strongly that channel is activated on calibration text, so the quantizer chooses scales that protect the weights that matter most. It needs a set of representative text, run through the F16 (16-bit float) model with `llama-imatrix`. The file format of the quantized model doesn't change.
3. Image-shaped content: one or more tar layers plus an image config whose `rootfs.diff_ids` lists them, as `docker build` or ORAS with an explicit image config produces.
4. The workflow's identity: the certificate's subject alternative name is the workflow file's URL (Uniform Resource Locator) at the ref, `https://github.com/OWNER/REPO/.github/workflows/FILE.yml@refs/tags/TAG`, issued by `https://token.actions.githubusercontent.com`. No long-lived key exists to steal.
5. The base model and its exact revision, SHA-256 hashes of the training and validation data, the training configuration (steps, learning rate, LoRA (Low-Rank Adaptation) rank and target modules, seed), and the loss curve and training time. Shipping it with the model lets anyone rebuild the weights and check that the loss matches, which is the only way to connect a released file to the data it learned from.

</details>

## Learn (20 min)

### Format follows the runtime

The export format isn't a free choice; it's whatever the serving runtime you chose loads best:

| Runtime (Week 22) | Format | Typical precision for a small model on CPU (central processing unit) | On a GPU (graphics processing unit) |
| --- | --- | --- | --- |
| llama.cpp, `llama-server`, Ollama | GGUF | Q4_K_M or Q5_K_M with an importance matrix; Q8_0 if size doesn't matter | Same files, offloaded with `-ngl` |
| vLLM, SGLang, TensorRT-LLM | safetensors (Hugging Face layout) | rarely used on CPU | BF16 (bfloat16), or a pre-quantized checkpoint: FP8 (8-bit float), AWQ (Activation-aware Weight Quantization) or GPTQ (post-training quantization for generative pre-trained transformers) INT4 (4-bit integer) |
| ONNX Runtime GenAI | ONNX graph + `genai_config.json` | INT4 (`MatMulNBits`, Day 108) | INT4 or FP16 (16-bit float) for CUDA (NVIDIA GPUs) and DirectML |
| A classical model (Month 3) | ONNX | INT8 (8-bit integer) dynamic quantization | — |

The reference ships GGUF because it serves with `llama-server` on CPU. If your capstone deploys vLLM on a GPU node pool, your "export" is the merged safetensors directory (optionally quantized to FP8 with a calibration step) and the rest of today is identical: evaluate it through the server, gate, package, sign. For ONNX, Day 108's builder command (`python -m onnxruntime_genai.models.builder -i <merged dir> -o <out> -p int4 -e cpu`) produces the directory you'd package.

### Calibrate on your task, not on Wikipedia

Day 105 calibrated the importance matrix on WikiText. For a fine-tuned model the right calibration text is what it will see in production: prompts in the chat template, with answers. The reference renders 200 *training* issues with the system prompt, the user turn and the assistant's label, and runs `llama-imatrix` over 40 chunks of 512 tokens. Never use the test set for calibration: the quantizer would then be tuned to the items that judge it.

### Evaluate through the server, choose by a rule

Every candidate file is served by `llama-server` with the alias the clients use and evaluated with the same HTTP (Hypertext Transfer Protocol) client the post-deploy gate uses (`triage.predict_http`). That tests the file *and* everything llama.cpp does with it: the chat template stored in the GGUF's metadata, the tokenizer conversion, the stop token. A file that's numerically fine but has a broken template scores zero here, not in production.

The **packaging gate** applies two spec sections to each file: `quality` (the same absolute bounds as Day 117) and `packaging` (at most 150 MiB, and at most 2.5 points below the merged FP32 (32-bit float) model). The **selection rule**, written into the script before the results existed, is: the smallest file that passes, comparing sizes rounded to whole MiB; among files of the same rounded size, the higher accuracy wins. Pre-registering the rule matters for the same reason as the spec: with four files and 80 items, there's always a story that favours the one you like.

### The release directory is evidence

The release is a directory, not a file:

| File | Purpose | Written by |
| --- | --- | --- |
| `model.gguf` | The weights you ship | `llama-quantize` |
| `MODEL_CARD.md` | What it is, what it's for, how good it is, what it must not be used for | Template + eval reports (factual sections); you (judgement sections) |
| `eval_report.json` | Every metric the gate used, per variant, with predictions | The packaging step |
| `training_manifest.json` | How to reproduce the model (Day 117) | Training |
| `Kitfile` | A KitOps manifest describing the directory, so `kit pack` can turn it into a ModelKit | The packaging step |
| `SHA256SUMS` | Digests of all the above, checkable with `sha256sum -c` | The packaging step |

The **model card** follows Mitchell et al. (Day 20) with an operations section added. Its results, file size, digest, base-model revision and prompt contract are generated from the reports, so they can't drift from the artifact; intended use, out-of-scope uses, limitations and owner are `TODO`s for you, because they're judgements. The template rendering is strict: a missing value raises an error rather than leaving `{{placeholder}}` in a shipped card.

### Signing: what it binds, and what it doesn't

OpenSSF model signing (Day 114) hashes every file in the directory into a manifest, and signs the manifest. Verification fails if any file changes, appears or disappears. Two practical details:

- **The signature lives outside the signed directory.** A signature file inside it would change the directory it signs. The reference writes `release.sig` next to `release/`, and the release workflow uploads both.
- **Key versus keyless.** Locally the reference signs with an elliptic-curve (ECDSA P-256) key it generates; you verify with the public key. In CI, `sign sigstore --use_ambient_credentials` uses the workflow's OpenID Connect (OIDC) token: the certificate names the workflow file and ref, and verification checks that identity. A keyless signature answers "which workflow, at which tag, built this?" A key signature only answers "who had the key?"

A signature binds bytes to an identity. It does not say the model is good: that's what the eval report and the attestations carry, and why both travel with the image.

> **Watch out.** `model-signing` 1.1.1 imports `certifi` and `pyopenssl` without declaring them as dependencies (with `sigstore` 4.6.0, as of December 2026). Even `verify key` fails with `ModuleNotFoundError: No module named 'certifi'`. Run it as `uvx --from model-signing==1.1.1 --with certifi --with pyopenssl model_signing …`, as the lab and the workflows do, until a release fixes it.

### Distribution: a model image with referrers

Day 119 mounts the model into the server pod with a Kubernetes **image volume**, so the model must be an image: one tar layer holding `models/model.gguf`, plus an image config. Two properties make it a good release artifact:

- **A deterministic digest.** The reference builds the layer reproducibly (fixed timestamps, owners and order) and its labels depend only on the version, so the same `model.gguf` and version always produce `sha256:93f390ba4926…`. Anyone with the release directory can rebuild the image and compare digests, and Day 119 does exactly that. `docker build` is *not* reproducible by default (the config records the build time); BuildKit supports `SOURCE_DATE_EPOCH` and a `rewrite-timestamp` exporter option for reproducible builds.
- **Referrers.** `oras attach` stores the signature and the eval report as artifacts whose `subject` is the image digest. `oras discover` lists them, so whoever pulls `triage-model@sha256:…` can find its evidence in the same registry, without a side channel.

> **Infra analogy.** This is a signed container release with SBOM (software bill of materials) and provenance attached, and you already know the tooling. **Where it breaks:** a binary's correctness is mostly a property of its source; a model's quality is a property of the weights *and* the prompt, the runtime, the quantization and the data it's judged on. The eval report is part of the release, bound to the digest, and the serving gate on Day 119 re-checks it, because the bytes alone can't tell you the model works.

> **Watch out.** KServe's `oci://` "modelcar" mode runs the model image as a sidecar and executes a shell in it (`sh -c "ln -sf /proc/$$/root/models … && sleep infinity"`), so a `FROM scratch` image like the reference's won't start there; use `FROM busybox` for modelcars. Image volumes and KServe's `oci+native://` don't run anything in the image, so `scratch` is fine for them.

## Build (75 min) — Package and sign

### Step 1 — Run the packaging script (5 min, runs ~4 min)

```bash
uv run python labs/week_24/day_118_package.py
```

[`day_118_package.py`](../../../labs/week_24/day_118_package.py) needs Day 117's model and Docker. It downloads the prebuilt llama.cpp release b13526 and a matching source checkout for the converter into `~/.cache/ml-workshop/llama.cpp` (the Week 21 helper, [`labs/week_21/llamacpp.py`](../../../labs/week_21/llamacpp.py)), starts a throwaway registry on `localhost:18650`, and stops it at the end.

### Step 2 — Convert, calibrate, quantize (5 min)

```text
llama.cpp version: 1.2.0-dev (build 13526, commit d2413cefa)
convert: 0 s, 258.3 MiB
F16               258.3 MiB
Q8_0              138.1 MiB
Q4_K_M            100.6 MiB
Q4_K_M-imatrix    100.6 MiB
```

Conversion of a 135M model takes a few seconds. The importance-matrix log (in `output/capstone/gguf/`) reports `loaded 210 importance matrix entries … computed on 40 chunks` when quantizing: one entry per weight matrix that has a calibration signal.

The Q4_K_M file is 100.6 MiB for 134.5M parameters: 6.3 bits per weight, not 4. As on Day 105, a small model's embedding table (49,152 × 576, shared with the output layer) is a large fraction of all weights and is kept at higher precision, and every K-quant block also stores scales. At 7–8B parameters, where the embedding table is a small fraction, the same mix comes out just under 5 bits per weight.

### Step 3 — Evaluate each file through `llama-server` (10 min)

```text
HF merged model (FP32, transformers): accuracy 0.975
variant             MiB    acc     F1 minrec format agreeHF  p50ms  p95ms
F16               258.3  0.975  0.975  0.950  1.000   1.000    120    151
Q8_0              138.1  0.975  0.975  0.950  1.000   1.000     80    104
Q4_K_M            100.6  0.975  0.975  0.950  1.000   1.000    106    141
Q4_K_M-imatrix    100.6  0.988  0.987  0.950  1.000   0.988    110    139
```

Three files agree with the FP32 model on all 80 items. The importance-matrix file disagrees on one: item 133 ("Totals in the CSV export differ from the dashboard"), which the FP32 model called `docs` and the imatrix file correctly calls `bug`. That item was a near-tie between two labels, and quantization noise tipped it. It's one item out of 80: the imatrix file is not *better* in any sense you could defend; it's *different by one item*, inside the noise.

The latency columns are single-request times on a shared laptop CPU (one slot, 8 threads) and vary by tens of milliseconds between runs. Don't read the order of Q4_K_M and Q8_0 into them: at 135M parameters the whole model fits in cache and prefill is compute-bound, so Q8_0's simpler dequantization can be as fast as Q4_K_M's.

### Step 4 — The packaging gate (5 min)

```text
F16             FAIL  file_mib=258
Q8_0            PASS
Q4_K_M          PASS
Q4_K_M-imatrix  PASS

release candidate: Q4_K_M-imatrix
### Day 118 packaging gate: Q4_K_M-imatrix: PASS
| quality   | accuracy            | 0.9875  | >= 0.85  | pass |
| quality   | macro_f1            | 0.9875  | >= 0.85  | pass |
| quality   | min_class_recall    | 0.95    | >= 0.7   | pass |
| quality   | format_compliance   | 1       | >= 0.95  | pass |
| packaging | file_mib            | 100.6   | <= 150   | pass |
| packaging | accuracy_drop_vs_hf | -0.0125 | <= 0.025 | pass |
```

**What just happened?** F16 fails only on size. The two Q4_K_M files tie on size (they differ by 224 bytes), so the tie-break, higher accuracy, chose the imatrix file. The rule did what it was written to do, and the outcome is defensible for a reason that has nothing to do with one item: the imatrix was calibrated on the task's own prompts, which is the principled choice. But notice that if item 133 had tipped the other way, the rule would have picked plain Q4_K_M, and that would have been fine too. When a rule's decision rests on a difference inside the noise, write that down rather than reporting the winner as "best".

### Step 5 — Inspect the release directory (10 min)

```text
Kitfile                           416 B
MODEL_CARD.md                   2,739 B
SHA256SUMS                        403 B
eval_report.json                3,448 B
model.gguf                105,459,072 B
training_manifest.json          1,166 B
SHA256SUMS mismatches: []
```

Open `labs/week_24/output/capstone/release/MODEL_CARD.md`. The header and results are generated:

```markdown
> **Release:** v1.0.0 · **File:** `model.gguf` (100.6 MiB, Q4_K_M-imatrix) ·
> **sha256:** `46d3958fc3cf0995eb0b85e9b25b40ba2c2f3e23a977bf5a45ad811a15f7d626` · **Card generated:** 2026-12-20

| Model | Accuracy (95% CI) | Macro-F1 | Min class recall | Format compliance |
| --- | --- | ---: | ---: | ---: |
| Keyword rules (previous process) | 0.825 (0.74-0.90) | 0.833 | 0.750 | 1.000 |
| Merged HF model (FP32) | 0.975 (0.94-1.00) | 0.975 | 0.950 | 1.000 |
| **This release (Q4_K_M-imatrix)** | **0.988 (0.96-1.00)** | 0.987 | 0.950 | 1.000 |
```

The **prompt contract** section records the exact system prompt and user-message format; the **operations** section says how to serve it, gate it, verify it and roll it back. Fill in the `TODO`s now in your template ([`model_card_template.md`](../../../labs/week_24/model_card_template.md)), not in the generated file: the next release regenerates it. Then check the directory like any downloaded release:

```bash
cd labs/week_24/output/capstone/release && sha256sum -c SHA256SUMS && cd -
cat labs/week_24/output/capstone/release/Kitfile
```

The [`Kitfile`](https://kitops.org/docs/kitfile/kf-overview/) (KitOps `manifestVersion: 1.0.0`) names the model file, licence and documentation. With the `kit` CLI (command-line interface) from Day 112, `kit pack labs/week_24/output/capstone/release -t <registry>/triage:v1.0.0` turns the same directory into a ModelKit for teams that use KitOps; the reference deploys the image form because image volumes can mount it.

### Step 6 — Sign, verify, tamper (10 min)

```text
signed in 0.8 s -> release.sig (2463 B)
SHA256SUMS mismatches after the edit: ['MODEL_CARD.md']
verify (untouched        ): exit 0  Verification succeeded
verify (model card edited): exit 1  Verification failed with error: Signature mismatch: ["Hash mismatch for 'MODEL_CARD.md': Expected 'Digest(algo…
verify (restored         ): exit 0  Verification succeeded
```

The script adds one space to the model card. Both the checksums and the signature catch it, but only the signature proves *who* produced the original: anyone who can edit the card can regenerate `SHA256SUMS`. Restoring the byte makes verification pass again, because the signature is over content, not over time or location.

Try it yourself with the key the script generated:

```bash
uvx --from model-signing==1.1.1 --with certifi --with pyopenssl model_signing verify key \
  labs/week_24/output/capstone/release \
  --signature labs/week_24/output/capstone/release.sig \
  --public_key labs/week_24/output/capstone/keys/release-key.pub
```

> **In production.** Keep the private key out of the repository (the reference's `output/` is git-ignored) or, better, don't have one: sign keylessly in the release workflow. If you must use a key (air-gapped consumers, no Sigstore access), keep it in a key management service such as Azure Key Vault and use model-signing's PKCS #11 (Public-Key Cryptography Standards #11) signer, so the key never leaves the HSM (hardware security module).

### Step 7 — Publish the image and its evidence (10 min)

```text
pushed localhost:18650/capstone/triage-model@sha256:93f390ba4926a941a39e774dcc9ffd00368c90b0a3cb2a735ad96603e03c0cee
localhost:18650/capstone/triage-model@sha256:93f390ba4926a941a39e774dcc9ffd00368c90b0a3cb2a735ad96603e03c0cee
├── application/vnd.dev.sigstore.bundle.v0.3+json
│   └── sha256:b9948167928e37ba55835de6d01aa1dfa62cf3e18fa3b845e859a09bd82f2f16
└── application/vnd.mlw.eval-report.v1+json
    └── sha256:1c2e39aedbf3329bddd26a9a04f388f81f5b4394b89a14a20aa1febc2d3e29c9

docker index: [({'architecture': 'amd64', 'os': 'linux'}, 482), ({'architecture': 'unknown', 'os': 'unknown'}, 836)]
docker build+push 1 s: application/vnd.oci.image.layer.v1.tar+gzip, 97.3 MiB
```

The image is pushed by [`release.push_model_image`](../../../labs/week_24/release.py), which uses the Week 23 ORAS helper to build an image-shaped artifact (a tar layer plus an image config). The signature bundle and the eval report are attached as referrers. Your digest will match `sha256:93f390ba4926…` only if your `model.gguf` is byte-identical to the reference's; rebuilding the *same* file always gives the same digest.

Then the script builds the same thing with [`Dockerfile.model`](../../../labs/week_24/deploy/Dockerfile.model) (`FROM scratch`, `COPY model.gguf /models/model.gguf`), which the release workflow uses. Two observations:

- Docker with the containerd image store pushed an **image index** with two entries: the `linux/amd64` image and an attestation manifest marked `unknown/unknown` (BuildKit's provenance). Kubernetes picks the platform entry; tools that expect a single manifest need to follow the index.
- The gzipped layer is 97.3 MiB for a 100.6 MiB file: quantized weights are close to random bits and barely compress. Budget registry storage and pull time on the uncompressed size.

### Step 8 — Read the release workflow (15 min)

[`capstone-release.yml`](../../../labs/week_24/workflows/capstone-release.yml) runs on a pushed tag `v*`, with `contents: write`, `packages: write`, `id-token: write`, `attestations: write` and `artifact-metadata: write` (the last one is required by `actions/attest@v4` to create the storage record). Its steps:

1. Train and gate (Days 116–117), then `day_118_package.py` with `RELEASE_ONLY=1` and `RELEASE_VERSION=${{ github.ref_name }}`: convert, quantize, evaluate, gate, release directory, and stop. Rebuilding the reference from the same merged model gives a byte-identical `model.gguf`.
2. **Keyless signature**: `model_signing sign sigstore "$OUT_DIR/release" --signature "$OUT_DIR/release.sig" --use_ambient_credentials`.
3. **Image**: `docker/build-push-action@v7` with `Dockerfile.model` and the release directory as context, to `ghcr.io/<owner>/<repo>/triage-model:<tag>` (GitHub Container Registry, GHCR, needs a lowercase name, hence `${GITHUB_REPOSITORY,,}`).
4. **Attestations** with `actions/attest@v4`: SLSA (Supply-chain Levels for Software Artifacts) build provenance for the image (`subject-name`, `subject-digest`, `push-to-registry: true`), provenance for the release files (`subject-path`), and a custom attestation whose predicate is `eval_report.json`.
5. **Referrer**: `oras attach` puts the model signature on the image, as in the lab.
6. **GitHub release** with every file, the signature and the two gate tables as notes.

> **Not executed in the reference run:** requires a GitHub repository with Actions and GHCR. Keyless signing, attestations and the GitHub release need the workflow's OIDC token, which only exists inside GitHub Actions. The workflow passes `actionlint`; the commands it runs were executed locally with a key (signing) and a local registry (publishing). Expected behaviour per [GitHub's artifact attestation docs](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations) and [model-signing's README](https://github.com/sigstore/model-transparency).

A consumer, or the deploy workflow tomorrow, verifies three things:

```bash
IMAGE=ghcr.io/<owner>/<repo>/triage-model; TAG=v1.0.0
DIGEST=$(oras resolve "$IMAGE:$TAG")
# 1. built by the release workflow, from this repository, at this tag
gh attestation verify "oci://$IMAGE@$DIGEST" --repo <owner>/<repo> \
  --signer-workflow <owner>/<repo>/.github/workflows/capstone-release.yml \
  --source-ref "refs/tags/$TAG"
# 2. the eval report attested for this digest says the gate passed
gh attestation verify "oci://$IMAGE@$DIGEST" --repo <owner>/<repo> \
  --predicate-type https://github.com/raykao/ml-engineering-workshop/capstone/eval-report/v1 \
  --format json --jq '.[0].verificationResult.statement.predicate.gate_passed'
# 3. the release files were signed by that workflow at that tag
gh release download "$TAG" --dir release && mv release/release.sig .
uvx --from model-signing==1.1.1 --with certifi --with pyopenssl model_signing verify sigstore release \
  --signature release.sig \
  --identity "https://github.com/<owner>/<repo>/.github/workflows/capstone-release.yml@refs/tags/$TAG" \
  --identity_provider https://token.actions.githubusercontent.com
```

The `--format json` shape (`.[].verificationResult.statement.predicate`) was checked against a real attestation with `gh` 2.103.3. Change the predicate type URI (Uniform Resource Identifier) to one you own; it's just a name for your eval-report schema.

### Acceptance criteria for today

- [ ] The export format matches the runtime you'll deploy, and every candidate file was evaluated through that runtime.
- [ ] The release was chosen by a rule written before the results, and the write-up notes any decision that rests on a difference inside the noise.
- [ ] The release directory contains the model, a model card with generated results and human-written intended use and limitations, the eval report, the training manifest and checksums.
- [ ] The directory is signed; verification passes untouched and fails after a one-byte edit.
- [ ] The model is published as an image by digest with its evidence attached, and the release workflow passes `actionlint`.

## Reflect (15 min)

### Check your understanding

1. Why calibrate the importance matrix on training prompts in the chat template rather than on WikiText, and why never on the test set?
2. The imatrix file scored one item higher than the FP32 model. Is quantization improving the model? How would you report it?
3. Why does the signature file sit outside the signed directory, and what would happen if you put it inside?
4. Anyone who can edit `MODEL_CARD.md` can also regenerate `SHA256SUMS`. What does the signature add?
5. The release workflow's image digest comes from `docker/build-push-action`. Why might two runs of the workflow on the same tag produce different digests, while the lab's ORAS-built image doesn't?

<details>
<summary>Answers</summary>

1. The importance matrix protects weights in proportion to how much they're used on the calibration text, so it should look like production traffic: issue prompts in the template, with labels. Calibrating on the test set would tune the quantization to the items that judge it, biasing the packaging gate upwards.
2. No. The FP32 model was near a tie on item 133, and quantization noise tipped it the right way; on another item it could tip the wrong way. Report agreement with FP32 (79 of 80) and say that accuracy is equal within noise.
3. The signature covers every file in the directory. A signature file inside would have to cover itself, which is impossible, and a later re-sign would see an extra file. Keeping it alongside (and uploading it with the release) leaves the signed set exactly the release files.
4. Identity. Checksums show the files are consistent with each other; the signature shows they're the files a specific key, or a specific workflow at a specific tag, produced. An attacker who edits the card can regenerate checksums but can't produce a valid signature for that identity.
5. A default `docker build` records the build time in the image config and BuildKit adds a provenance attestation with run-specific data, so the config, the index and hence the digest change. The lab fixes timestamps and labels, so its layer and config are byte-identical for the same input. Use `SOURCE_DATE_EPOCH` with BuildKit's `rewrite-timestamp` option if you need reproducible Docker builds; either way, deploy by digest.

</details>

### Journal prompt

In `ml-lab/journal/day-118.md`: paste your packaging-gate table and your release directory listing. Which file did your rule choose, and would you have chosen it by hand? Write the "Out of scope" and "Limitations" sections of your model card here first, in plain sentences, then copy them into your template.

### Study with NotebookLM

Add to your **Final capstone** notebook: this session, your model card and your `eval_report.json`. Prompts:

- "Read my model card as a product manager deciding whether to use this model for automatic issue closing. What would you ask, and what does the card fail to tell you?"
- "Explain the difference between a checksum, a signature and an attestation using my release as the example."
- "Quiz me on which export format and precision each serving runtime needs."

## Stretch goals (optional)

- Export the merged model to ONNX INT4 with Day 108's builder, evaluate it with ONNX Runtime GenAI on the same 80 items, and add it as a fifth row to the packaging gate.
- Add a Q5_K_M-imatrix variant and a Q3_K_M-imatrix variant. Where does the accuracy cliff start for this task, and does the perplexity ratio warn you first?
- Make the Docker build in the release workflow reproducible (`SOURCE_DATE_EPOCH`, `rewrite-timestamp=true`, `provenance: false` plus a separate attestation) and show that two runs produce the same digest.
- `kit pack` the release directory and `kit inspect` the result; compare its manifest with the image's.

## Further reading

- llama.cpp, [`llama-imatrix` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md) and [`llama-quantize` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md).
- OpenSSF, [model-transparency (model signing)](https://github.com/sigstore/model-transparency): CLI and library, keyless and key-based signing.
- GitHub Docs, [Using artifact attestations to establish provenance for builds](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations).
- Docker Docs, [Reproducible builds with GitHub Actions](https://docs.docker.com/build/ci/github-actions/reproducible-builds/).
- OCI, [Distribution specification: listing referrers](https://github.com/opencontainers/distribution-spec/blob/main/spec.md#listing-referrers).

## New terms

packaging gate, selection rule (pre-registered), task-calibrated importance matrix, release directory, prompt contract, keyless signing, OCI referrer, reproducible image digest, eval-report attestation
