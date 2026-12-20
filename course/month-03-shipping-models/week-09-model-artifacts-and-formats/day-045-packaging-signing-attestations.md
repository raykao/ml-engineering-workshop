# Day 45 — Packaging and supply chain: containers, model cards, signing and GitHub artifact attestations + week review

> **Month 3 · Week 9 · Session 45 of 120** · ~2 hours · **Friday: week review**
> **Prerequisites:** Days 41–44 (model formats, ONNX export, ONNX Runtime parity, quantization); Day 20 (model card); Day 19 (GitHub Actions for ML)
> **You will leave with:** a **release bundle** (model, model card, manifest, checksums) packaged as an OCI artifact image, signed with cosign, a reference GitHub Actions workflow that attaches **artifact attestations** (SLSA build provenance) to both the file and the image, and a verified attestation check against a real public release. You will also close out Week 9 with a self-assessment.

## Learning objectives

- **Define** what must travel together with a model artifact (card, manifest, checksums, provenance) and why a bare `.onnx` file is not a release.
- **Package** a model as an OCI (Open Container Initiative) image, and explain when to ship a model *inside* the service image versus as a separate artifact.
- **Explain** the Sigstore model (identity, short-lived certificates, transparency log), the difference between a **signature** and an **attestation**, and what SLSA (Supply-chain Levels for Software Artifacts) provenance claims.
- **Create and verify** attestations: `actions/attest` in a workflow, `gh attestation verify` and `cosign verify` on the command line.
- **Assess** your Week 9 skills against the checklist, and identify gaps before serving begins.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | Release bundle, model cards, containers, provenance, signing, attestations |
| 0:45–1:45 | Build | Bundle, tamper-test, build the image, sign with cosign, verify a real attestation, lint the workflow |
| 1:45–2:00 | Reflect | Week 9 self-assessment + journal + NotebookLM |

## Warm-up (10 min)

1. After quantizing a model you compared it to the fp32 original. What three numbers went into the pass/fail decision, and who decides what counts as a pass?
2. Why can a graph optimised offline on one machine be a bad artifact to ship to another?
3. Why does loading an ONNX or safetensors file not carry the code-execution risk that loading a pickle does?

<details>
<summary>Answers</summary>

1. The change in the headline metric (AUC), label agreement at the operating threshold and the tail of per-row differences. A person decides: the budget encodes the business cost of a flipped decision and belongs in code review next to the gate.
2. The optimiser can choose CPU- or provider-specific rewrites; the ORT docs say such a model must be used on the same hardware, providers and options. Ship the portable model and optimise on the target.
3. A safetensors file is a JSON header plus raw bytes, and ONNX is a declarative graph of named operators; neither encodes callables for the loader to run. A pickle contains opcodes that import and call arbitrary functions when loaded (Day 41).

</details>

## Learn (35 min)

### A model file is not a release

You know the difference between a binary and a release: a release has a version, a changelog, checksums, a licence, provenance and a way to verify them. Models need the same, plus things binaries do not:

| Item | Answers | In this lab |
| --- | --- | --- |
| The model (`model.onnx`) | What do I run? | Stamped with `metadata_props` (name, version, git commit, training data) |
| **Model card** | What is it for, how good is it, where does it fail, what should I not do with it? | `MODEL_CARD.md` |
| **Manifest** | Exact input and output contract, versions, build environment, headline metrics | `manifest.json` |
| **Checksums** | Is this exactly the file that was released? | `SHA256SUMS` |
| **Signature / attestation** | Who built it, from which source, in which workflow? | cosign signature; GitHub attestation |
| **SBOM** (software bill of materials) | Which libraries went into the training and serving environment? | Optional: `actions/attest` can attach one |

The model card idea comes from Mitchell et al., *Model Cards for Model Reporting* (2019). On Day 20 you built a long-form card with sections generated from the registry. For a release bundle, a shorter card travels *inside* the artifact: identity, intended use, inputs, measured quality, limitations and verification steps. Its quality numbers are computed by the packaging script from the same evaluation the gate uses, not typed by hand, so the card cannot drift from the model. Parts a human must write (intended use, limitations) are placeholders that a reviewer sees in the pull request.

### Containers for models: three patterns

A container image is already the universal "versioned, content-addressed, signed, scanned artifact" in your organisation, so reusing it for models is attractive. There are three designs:

| Pattern | Image contains | Good for | Trade-offs |
| --- | --- | --- | --- |
| **Model baked into the service image** | Runtime, service code *and* `model.onnx` | Small models (tens of MB), simplest rollout, one artifact to sign and deploy | Every model change rebuilds and pushes the whole service image. Rollback is an image rollback. Fine for this course's models |
| **Model as a separate OCI artifact** (`FROM scratch`) | Only the bundle files and labels, no OS and no runtime | Medium models, several services sharing one model, independent versioning | The service must fetch it at start (init container, image volume, or a copy step), so there is a second artifact to pin and verify. This is today's lab |
| **Model in a bucket or registry, fetched at start-up** | Service image only; the model is downloaded from blob storage or a model registry by version | Very large models (multi-GB), shared caches, fast model swaps | A start-up dependency on the store, download time in cold starts, and a separate trust path to sign. KServe's storage initializer works this way (Day 49) |

A few details specific to models in containers:

- **Weight layers dominate the image.** Put the model in its own layer after dependencies so that code changes do not re-push gigabytes, and keep layers stable between builds.
- **A `FROM scratch` image cannot run**, since it has no filesystem to execute. That is intentional: it is a distribution format for files that happens to ride on the registry's content-addressing, access control and replication. Kubernetes can mount OCI artifacts as read-only volumes through image volumes (check the feature's stability in your cluster's version before you depend on it). The more portable pattern is an init container that copies the files into an `emptyDir`.
- **Use OCI labels.** The `org.opencontainers.image.*` annotations (`title`, `version`, `revision`, `description`, `licenses`, `source`) are what scanners and registries read to answer "what is this?". The lab sets them.
- **Reproducibility is partial.** Pin dependencies (`uv sync --locked`), but expect differences: in the lab, two successive builds of the same ONNX bundle produced different `model.onnx` SHA-256 values. Do not promise byte-identical rebuilds. Instead make *one* build the release and sign that.

### What problem is supply-chain security solving?

The same one as for software: an attacker (or an honest mistake) puts something in your artifact between the code you reviewed and the thing you run. For models there are extra routes. A poisoned checkpoint from a public hub (Day 41), a swapped file in a bucket, training data tampered with upstream, a compromised CI runner that trains and registers a model, or a model registry promoted by an account that should not have promotion rights.

Three questions a consumer should be able to answer, with cryptographic evidence rather than trust:

1. **Integrity:** is this exactly the bytes that were published? (A hash.)
2. **Authenticity:** who published them? (A signature by an identity.)
3. **Provenance:** from which source and which build process? (A signed statement about the build.)

### Sigstore in five minutes

**Sigstore** is the open-source project that made signing practical by removing long-lived keys:

| Component | What it does | Analogy |
| --- | --- | --- |
| **OIDC (OpenID Connect) identity** | The signer proves who it is: a GitHub Actions job presents a short-lived token that names the repository, the workflow file, the commit and the trigger | The same OIDC federation you use to log CI into Azure without secrets (Day 19) |
| **Fulcio**, the certificate authority | Exchanges the OIDC token for a **short-lived (minutes) X.509 certificate** that binds a fresh public key to that identity | An internal CA issuing ephemeral client certificates |
| **Rekor**, the transparency log | An append-only public log of signing events. Verifiers check that the signature was logged while the certificate was valid | Certificate Transparency |
| **cosign** | The CLI and library that signs and verifies container images and blobs, and stores the signature **in the registry next to the image** | `docker trust` done well |

This is **keyless signing**: the signer generates a key pair, uses it once, and discards it. The certificate says "this was signed by the workflow `…/package-and-attest.yml@refs/tags/model-v1.2.0` in `owner/repo`", and the log proves *when*. The verifier does not need to hold the signer's key; it needs to know the **identity it expects**. Verification is a policy statement: "accept only images signed by *this* workflow in *this* repository".

The caveat that makes this a real discipline: a signature says *who*, not *whether it is good*. A signed model can be wrong, biased or backdoored by the legitimate pipeline. Signing makes the pipeline accountable and the artifact traceable; evaluation (Week 11) judges quality.

### Signature versus attestation

- A **signature** says "identity X vouches for this digest".
- An **attestation** is a signed *statement about* an artifact: "this artifact (identified by this digest) was built from this source in this workflow". It uses the **in-toto** statement format: `subject` (name and digest), `predicateType` (what kind of claim), and `predicate` (the claim). Both are wrapped in a **DSSE** (Dead Simple Signing Envelope) and distributed as a **Sigstore bundle**.

Common predicate types: **SLSA provenance** (`https://slsa.dev/provenance/v1`), an **SBOM** (SPDX or CycloneDX), and **custom predicates**. For ML a custom predicate is the interesting one: you can attest "this model passed the eval gate with these metrics" and have your deploy step *require* that attestation. The lab's cosign experiment does exactly that on a small scale.

**SLSA** ("salsa") is a framework for supply-chain levels. GitHub's documentation says artifact attestations by themselves provide **SLSA v1.0 Build Level 2**, and that building inside a *reusable workflow* that is shared and vetted can reach **Build Level 3**, because the build instructions are isolated from the calling repository.

### GitHub artifact attestations

GitHub packages this up so that you do not run Sigstore yourself:

- **Generating:** the `actions/attest` action (the older `actions/attest-build-provenance` is now a thin wrapper around it; new work should use `actions/attest` directly). Your job needs `id-token: write` (to get the OIDC token) and `attestations: write`; `artifact-metadata: write` lets it record the artifact's storage record, and pushing to GitHub Container Registry needs `packages: write` as well.
- **Subjects:** either `subject-path` (a file or glob) or `subject-name` and `subject-digest` (for images you pushed; `subject-digest` is the digest output from the build step). With `push-to-registry: true` the attestation is also stored in the registry next to the image, which is what lets `gh attestation verify oci://…` and admission controllers find it.
- **Predicate types:** provenance by default; with `sbom-path` it creates an SBOM attestation; with `predicate-type` plus `predicate` or `predicate-path` it creates a custom one.
- **Where it is stored:** for **public repositories** the attestation is signed through the Sigstore *public-good* instance and written to the public Rekor log. For **private repositories**, GitHub uses *its own* Sigstore instance (same code, no public transparency log, federates only with GitHub Actions); the feature for private repositories requires GitHub Enterprise Cloud.
- **Verifying:** `gh attestation verify <file> --repo owner/repo` (or `--owner`), or `gh attestation verify oci://ghcr.io/owner/image@sha256:… --repo owner/repo`. Add `--signer-workflow` to pin *which workflow* may sign, and `--format json` for policy checks. The GitHub documentation also describes an admission-controller policy (built on the Sigstore policy-controller) for Kubernetes clusters, so the cluster can refuse images that lack an attestation from your pipeline.

GitHub's own warning applies: attestations are not a guarantee that an artifact is secure. They link an artifact to the source and build that produced it. *You* define the policy and decide what to trust.

> **In production:** sign what people deploy, not every CI build. Generating attestations for artifacts that nothing ever verifies adds cost and no security. Put the **verify** step in the place that enforces policy (the deploy workflow, an admission controller), and pin the signer workflow.

## Build (60 min)

Everything in this section runs from [`day_045_package_and_sign.py`](../../../labs/week_09/day_045_package_and_sign.py), with helpers in [`package.py`](../../../labs/week_09/package.py), the card template [`model_card_onnx.md`](../../../labs/week_09/model_card_onnx.md) and the workflow [`workflows/package-and-attest.yml`](../../../labs/week_09/workflows/package-and-attest.yml).

### Step 0 — Optional tools (5 min)

Docker is needed for Steps 3–4. For Step 4 you also need cosign, which the script looks for at `labs/week_09/output/bin/cosign`. Without it, Step 4 prints a "skipped" message and nothing breaks:

```bash
gh release download --repo sigstore/cosign --pattern cosign-linux-amd64 --dir labs/week_09/output/bin
mv labs/week_09/output/bin/cosign-linux-amd64 labs/week_09/output/bin/cosign
chmod +x labs/week_09/output/bin/cosign && labs/week_09/output/bin/cosign version | grep GitVersion
```

The reference run used cosign `v3.1.7`. (On macOS or Windows use the matching release asset, or `brew install cosign`.)

### Step 1 — Build the bundle (10 min)

```bash
uv run python labs/week_09/day_045_package_and_sign.py 2>&1 | grep -v "^\[torch.onnx\]"
```

The script trains the logistic-regression pipeline, exports it with skl2onnx, **stamps** metadata into the model file, evaluates it, fills the model card from the real metrics, writes the manifest, and then computes checksums:

```text
<sha256>  MODEL_CARD.md
<sha256>  manifest.json
<sha256>  model.onnx

metrics: {'roc_auc': 0.714, 'pr_auc': 0.4579, 'n_test': 4000, 'threshold': 0.2}
```

Open `labs/week_09/output/day45/bundle/MODEL_CARD.md`. The SHA-256 in its table is the hash of the exact `model.onnx` beside it. Your hashes will differ from anyone else's: the ONNX serialisation is not guaranteed to be byte-stable between runs, which is a reason to hash and sign the *release you actually publish* rather than rebuild it later.

The same file format works for any model in this course: if you have a Month 2 network, export it (Day 42), parity-test it (Day 43), and point `stamp_onnx` at it.

### Step 2 — Tamper with it (5 min)

```text
clean bundle:    {'MODEL_CARD.md': 'ok', 'manifest.json': 'ok', 'model.onnx': 'ok'}
tampered bundle: {'MODEL_CARD.md': 'ok', 'manifest.json': 'ok', 'model.onnx': 'MISMATCH'}
```

Appending a single byte to `model.onnx` in a copy makes verification fail. `SHA256SUMS` is in the format that `sha256sum -c SHA256SUMS` understands, so consumers need no custom tooling. A checksum file proves integrity only if the checksum file itself is trustworthy, which is the problem signing solves.

### Step 3 — The artifact image (10 min)

The script writes this Dockerfile and builds it:

```dockerfile
FROM scratch
LABEL org.opencontainers.image.title="build-failure-predictor"
LABEL org.opencontainers.image.version="0.3.0"
LABEL org.opencontainers.image.revision="<git sha>"
LABEL org.opencontainers.image.description="ONNX model bundle (artifact image, no runtime)"
LABEL org.opencontainers.image.licenses="MIT"
COPY bundle/ /model/
```

The image in the reference run was about 30 KB: four small files (model, card, manifest, checksums). A `.dockerignore` keeps the build context to the Dockerfile and the bundle, so the sandbox files from the other steps are never sent to the daemon. The script prints the labels with `docker image inspect <image> --format '{{json .Config.Labels}}'`. It removes the image at the end, so to poke at it yourself, run that command from a debugger or add a pause before the cleanup.

### Step 4 — Sign by digest with cosign (15 min)

The script starts a throwaway registry (`registry:3`) bound to `127.0.0.1:18301`, pushes the image, signs it with a freshly generated key pair, and verifies it:

```text
pinned reference: 127.0.0.1:18301/ml/build-failure@sha256:fe07bb97…
keys: ['cosign.key', 'cosign.pub']
sign exit code: 0
verify digest exit code: 0
verify tampered tag exit code: 10
error during command execution: no signatures found
```

Four things to notice:

1. **You sign a digest, not a tag.** Tags are movable; `@sha256:…` is the content. The script's last step rebuilds the image with an extra file and pushes it to the *same tag*: the new digest has no signature, so verifying by tag fails with `no signatures found` (exit code 10 in this run). A deploy that pins digests and verifies them cannot be tricked by a retagged image.
2. **The signature lives in the registry**, as a separate OCI artifact tagged by the image digest. No separate store is needed.
3. **Key-based signing is the offline demo.** Here a local key pair is used with `--use-signing-config=false --tlog-upload=false` and `--rekor-threshold=0` at verify time, so nothing contacts Sigstore's public services and *no transparency log is involved*. cosign 3 prints deprecation warnings for these flags and a warning that skipping the log "lacks transparency and auditability". That is accurate: this proves integrity and key possession only. Production uses keyless signing from CI, as in the workflow below.
4. cosign can also attach a **custom attestation** (`cosign attest --type custom --predicate eval.json`) and verify it with `cosign verify-attestation`. In a trial run this worked with the same key pair. The pattern for ML: attest "passed the eval gate, with these metrics", and let the deploy step demand it.

### Step 5 — Verify a real GitHub attestation (5 min)

The GitHub CLI project publishes provenance for its release assets, so you can run a genuine verification without any setup of your own. The script downloads one asset and verifies it (requires `gh auth login`):

```bash
gh release download v2.103.3 --repo cli/cli --pattern 'gh_2.103.3_linux_amd64.tar.gz'
gh attestation verify gh_2.103.3_linux_amd64.tar.gz --repo cli/cli
```

On success the command prints the verified claims and exits `0`. With `--format json` the script extracts the signer identity:

```text
predicateType: https://slsa.dev/provenance/v1
  issuer: https://token.actions.githubusercontent.com
  buildSignerURI: https://github.com/cli/cli/.github/workflows/deployment.yml@refs/heads/trunk
  sourceRepositoryURI: https://github.com/cli/cli
  runnerEnvironment: github-hosted
wrong-repo exit code: 1
```

Read the first four lines as the policy decision you would encode: *accept this binary only if it was built by `deployment.yml` in `cli/cli`, on a GitHub-hosted runner*. The last line shows what verification against the *wrong* repository does: it fails. (Here it is a `404` from the attestation API because no attestation exists for that file in that repository.)

### Step 6 — The reference workflow (10 min)

Read [`workflows/package-and-attest.yml`](../../../labs/week_09/workflows/package-and-attest.yml). It is the reusable shape of the whole day, to copy into your own repository as `.github/workflows/package-and-attest.yml`:

1. Triggered on tags `model-v*` (or manually). Default permissions are `contents: read`; the job adds exactly `packages: write`, `id-token: write`, `attestations: write` and `artifact-metadata: write`, each commented with why.
2. Installs locked dependencies, builds the bundle and runs `sha256sum -c`.
3. `docker/login-action` to GHCR with the built-in token, `docker/metadata-action` for tags and labels, `docker/build-push-action` to push; the push step's `digest` output feeds the next step.
4. **Two attestations:** `actions/attest@v4` with `subject-path` for `model.onnx`, and with `subject-name` + `subject-digest` + `push-to-registry: true` for the image.
5. A final step that *verifies what it just attested* with `gh attestation verify`, including the `oci://` form. A pipeline that signs without verifying has not proven that verification works.

Lint it. Your CI should lint every workflow, and Month 1 already uses `actionlint`:

```bash
actionlint labs/week_09/workflows/package-and-attest.yml     # no output means clean
```

> **Not executed in the reference run:** the workflow itself, because it needs a GitHub repository, GHCR permissions and a tag push to run (the reference host has no remote). Its building blocks were run locally: the bundle, the image build, cosign signing and verification, and `gh attestation verify` against a real attested release. Expected behaviour of each action is per [actions/attest](https://github.com/actions/attest) and GitHub's [artifact attestation docs](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations). Note the private-repository limitation above (GitHub Enterprise Cloud).

## Week 9 review (inside Reflect)

You now have the full *artifact* half of shipping a model. Where each piece sits:

```text
train ──► state_dict / sklearn pipeline ──► ONNX export ──► parity gate ──► (optimise, quantize) ──► accuracy gate
                (Day 41)                      (Day 42)        (Day 43)            (Day 44)             (Day 44)
                                                                                      │
                          model card + manifest + checksums ◄─────────────────────────┘
                                         │  (Day 45)
                                         ▼
                      OCI image ──► signature + attestations ──► registry ──► (Week 10: serve it)
```

## Reflect (15 min)

### Check your understanding

1. What is wrong with a deployment that pulls `registry/model:latest`, even if the image is signed?
2. What is the difference between `cosign sign` and `actions/attest`, in terms of what the consumer learns?
3. A teammate says: "We sign the model, so we know it is safe." Respond in three sentences.
4. Your workflow has `permissions: contents: read` at the top. Which job-level permissions does attestation add, and what does each one do?
5. Why does the lab verify by digest and then show a *failure* when the tag moves?
6. When would you bake the model into the service image, and when would you keep it as a separate artifact?

<details>
<summary>Answers</summary>

1. `latest` is a movable tag; the digest behind it can change between pull and verify, or between environments. Pin and verify the *digest*. The signature check should be on `@sha256:…`, or the tag should be resolved to a digest once and that digest promoted.
2. `cosign sign` says "this identity (or key) vouches for this digest". An attestation adds a *claim* about the artifact: which repository, workflow, commit and trigger built it, or any custom predicate such as the eval gate result. Consumers can then write policy on the claim.
3. A signature proves who produced the file and that it has not changed since; it says nothing about whether the model is accurate, fair or free of a backdoor. Safety comes from evaluation, review and least-privilege deployment; signing makes those claims traceable to a specific build. Attestations are evidence for a policy you define.
4. `id-token: write` lets the job request the OIDC token that Sigstore exchanges for a signing certificate; `attestations: write` stores the attestation with the repository; `artifact-metadata: write` lets the action record the artifact's storage record; `packages: write` lets the job push the image to GHCR.
5. A tag is a pointer that can be re-pointed, so tag-based trust is weak. The digest identifies content. The demo re-pushes different content under the same tag to show that the signature stays with the old digest and verification of the new one fails.
6. Bake in when the model is small, changes with the service, and you want one artifact to sign, scan and roll back. Separate when the model is large or shared, changes on a different cadence from the code, or when you want to roll the model without rebuilding the service.

</details>

### Week 9 self-assessment

Rate yourself 0 (not yet), 1 (with notes), 2 (without notes). Anything below 4 of 6 in a row means: redo that day's Build before Monday.

| Skill | Day | 0–2 |
| --- | --- | --- |
| I can explain what is in a `.pt` file, why pickle can run code on load, and which loaders block it | 41 | |
| I can export a PyTorch model and a scikit-learn pipeline to ONNX with a dynamic batch dimension and prove parity | 42 | |
| I can explain IR versus opset, and what skl2onnx cannot convert | 42 | |
| I can set execution providers, assert them at startup, and explain silent fallback | 43 | |
| I can design a parity policy and explain why a tree model can fail a strict one | 43 | |
| I can apply dynamic and static INT8 quantization and decide, from measurements, whether to ship it | 44 | |
| I can build a release bundle, an OCI artifact image, and verify a signature and an attestation | 45 | |

### Journal prompt

In `ml-lab/journal/day-045.md`: *"Week 9 in one page. For the model I will ship in Week 10, list: the file format and why, the opset and provider, the parity policy, whether I will quantize (and the measurement that decides), and what a consumer will verify before running it. What is the weakest link in that chain?"*

### Study with NotebookLM

Add to your Week 9 notebook (it should now hold all five sessions):

- this session file, and [`package.py`](../../../labs/week_09/package.py) and [`package-and-attest.yml`](../../../labs/week_09/workflows/package-and-attest.yml) (upload the files),
- GitHub's [artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations) concept page and [`actions/attest`](https://github.com/actions/attest) README (as URLs),
- the [Sigstore documentation](https://docs.sigstore.dev/) and the [SLSA levels](https://slsa.dev/spec/v1.0/levels) page.

Prompts to run:

1. "Create a 10-question quiz covering all five Week 9 sessions, mixing formats, runtimes, quantization and supply chain. Give answers separately."
2. "Draw the trust chain from a GitHub Actions run to a Kubernetes admission decision: OIDC token, Fulcio certificate, Rekor entry, attestation, policy. What does an attacker need to compromise at each step?"
3. "Compare signing a container image with cosign against `actions/attest` with `push-to-registry`. What can a verifier check in each case?"

## Stretch goals (optional)

- Add an SBOM attestation: generate an SPDX file with `anchore/sbom-action` or `syft` and attest it with `actions/attest` using `sbom-path`.
- Add a custom predicate that records the Day 43 and Day 44 gate results (JSON) and attest it. Write the `gh attestation verify --predicate-type …` command that a deploy step would run.
- Run `gh attestation verify` with `--signer-workflow cli/cli/.github/workflows/deployment.yml`. What does pinning the workflow add?
- Make the model-card generator (from Day 20) emit the *same* metrics table as `MODEL_CARD.md`, so there is one source of truth.
- Try keyless signing in a scratch public repository on GitHub-hosted runners, with `cosign sign` and `permissions: id-token: write`, then look at the entry in the Rekor public log.

## Further reading

- GitHub Docs, [Artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations) and [Using artifact attestations to establish provenance for builds](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations).
- GitHub Docs, [Enforcing artifact attestations with a Kubernetes admission controller](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/enforce-artifact-attestations).
- [`actions/attest`](https://github.com/actions/attest), the action README (inputs, outputs, permissions).
- Sigstore, [documentation](https://docs.sigstore.dev/) and [cosign signing overview](https://docs.sigstore.dev/cosign/signing/overview/).
- SLSA, [Security levels (v1.0)](https://slsa.dev/spec/v1.0/levels).
- M. Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (2019).
- Open Container Initiative, [Image annotations](https://github.com/opencontainers/image-spec/blob/main/annotations.md).

## New terms

**Release bundle**, **model card**, manifest, checksum (SHA-256), **OCI (Open Container Initiative) artifact**, OCI labels, **supply chain**, **Sigstore**, Fulcio, Rekor, **keyless signing**, **cosign**, signature versus **attestation**, in-toto statement, DSSE, **provenance**, **SLSA**, **SBOM** (software bill of materials), `gh attestation verify`
