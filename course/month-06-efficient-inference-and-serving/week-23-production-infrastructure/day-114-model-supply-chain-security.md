# Day 114 — Model supply-chain security: model signing, pickle scanning, attestations, AI gateways

> **Month 6 · Week 23 · Session 114 of 120** · ~2 hours
> **Prerequisites:** Day 112 (OCI artifacts and referrers), basic familiarity with Sigstore or Notation for container images
> **You will leave with:** a booby-trapped checkpoint caught by three scanners (and by `torch.load`), a validated safetensors header, a model directory signed and verified with OpenSSF model signing (with tampering detected), and a plan for attestations and an AI gateway in front of your models

## Learning objectives

- **Explain** why loading a pickle-based checkpoint is equivalent to running code, and how static pickle scanners decide what's dangerous.
- **Compare** picklescan, modelscan, fickling and `torch.load(weights_only=True)` on the same files, including where they disagree.
- **Sign and verify** a model directory with the OpenSSF `model-signing` tool, and explain what its signature covers.
- **Design** the controls for a model release: safe formats, signatures, build provenance attestations, admission policy, and an AI gateway for runtime governance.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 113 |
| 0:10–0:50 | Learn | The model threat model, pickle internals, safetensors, signing, attestations, AI gateways |
| 0:50–1:45 | Build | Trap, scan, refuse, validate, sign, tamper, verify |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Which two vLLM metrics would you scale on, and what does each predict?
2. What does an `InferencePool` replace in an `HTTPRoute`, and who decides which pod gets each request?
3. On Day 112 you attached an eval report as a referrer. Why doesn't that change the model's digest?
4. What does a signed container image prove, and what doesn't it prove?

<details>
<summary>Answers</summary>

1. `vllm:num_requests_waiting` (queueing, so TTFT is about to rise) and `vllm:kv_cache_usage_perc` (memory pressure, so batching is about to stall and preemptions are near).
2. It replaces a Service as the `backendRef`; the Endpoint Picker chooses the pod per request.
3. The referrer is a separate manifest whose `subject` field points at the model manifest's digest; the model manifest itself isn't modified.
4. It proves that someone holding a particular key or identity signed exactly these bytes. It doesn't prove the bytes are safe, how they were built, or that the signer should be trusted. That's what provenance, scanning and policy add.

</details>

## Learn (40 min)

### 1. A model is code until proven otherwise

Your container supply chain already has scanning, signing, provenance and admission policy. Models need the same, plus two problems containers don't have:

| Threat | Container analogue | Model-specific twist |
| --- | --- | --- |
| **Code execution on load** | A malicious `ENTRYPOINT` | Pickle-based checkpoints (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, and some `.joblib`/`.npy`) run code when *loaded*, before any inference |
| **Remote code** | `curl \| sh` in a Dockerfile | `trust_remote_code=True` in Transformers downloads and runs the repo's Python files |
| **Tampered artifact** | A modified image layer | A swapped weight file: same name and behaviour on most inputs, a backdoor on a trigger phrase |
| **Poisoned training** | A compromised build dependency | Poisoned data or a malicious base model; invisible in the weights, detectable only by evals |
| **Template and parser bugs** | — | A chat template (Jinja) or GGUF metadata that exploits the loader; keep llama.cpp and other loaders patched |
| **Runtime abuse** | DDoS, credential stuffing | Prompt injection, data exfiltration through outputs, token-cost exhaustion |

The [OWASP Top 10 for LLM Applications (2025)](https://genai.owasp.org/llm-top-10/) lists "Supply Chain" (LLM03) and "Data and Model Poisoning" (LLM04) explicitly. Today covers the artifact side; Month 5's evals and red-teaming (Day 95) covered the behavioural side.

### 2. Why pickles execute code

A pickle isn't a data format. It's a **program** for a small stack machine. Opcodes push values, `GLOBAL`/`STACK_GLOBAL` import any callable by module and name, and `REDUCE` calls it with arguments. Any class can define `__reduce__` to say "to rebuild me, call this function with these arguments". The lab's trap:

```python
class Trap:
    def __reduce__(self):
        return (os.system, (f"touch {MARKER}",))   # the payload only creates a marker file

torch.save({"weight": torch.zeros(2, 4), "_metadata": Trap()}, "trapped.pt")
```

`torch.save` writes a zip file whose `data.pkl` now contains, in effect, `import posix; posix.system("touch …")` (`os.system` is `posix.system` on Linux). Anyone who unpickles it runs the command. A real attack would open a reverse shell or steal cloud credentials from the instance metadata endpoint.

**Static scanners** never unpickle. They walk the opcode stream with `pickletools` and list every import it would perform, then judge each import:

- **Denylist** approach: flag known-dangerous modules (`os`, `posix`, `subprocess`, `builtins.eval`, `socket`, …). Fast and quiet, but misses anything not on the list.
- **Allowlist** approach: accept only imports known to be needed for tensors (`torch._utils._rebuild_tensor_v2`, `collections.OrderedDict`, …) and flag everything else. Safer, but noisy on real files.

The lab's [`supplychain.scan_pickle_bytes`](../../../labs/week_23/supplychain.py) (about 150 lines) does both and reports `dangerous` (denylist hit), `suspicious` (not on the allowlist) or `clean`.

**`torch.load(weights_only=True)`** is the loader-side version of an allowlist: an unpickler that refuses any global outside a small set of tensor-related types. It became the default in **PyTorch 2.6**. Don't pass `weights_only=False` to "fix" a load error on a file you didn't produce.

### 3. Safetensors: data, not a program

[Safetensors](https://huggingface.co/docs/safetensors/) is a deliberately boring format: an 8-byte little-endian header length, a JSON header mapping each tensor name to `{dtype, shape, data_offsets}`, and then one flat byte buffer. Loading parses JSON and memory-maps bytes; nothing executes. The reference implementation also rejects headers over 100 MB, overlapping or out-of-bounds offsets, and size mismatches. Most hubs now default to it, and GGUF has the same property (a typed header plus tensor data).

> **In production.** Make "safetensors or GGUF only" an admission rule for production models, and convert legacy pickles in an isolated, network-less sandbox job if you must accept them. Treat `trust_remote_code=True` like running an unreviewed script from the internet: pin the repo revision, review the code, or vendor it.

### 4. Signing models: OpenSSF model signing

Signing a container image signs one manifest digest. A model is often a *directory* (weights, config, tokenizer, chat template), and any one of those files can change behaviour; Day 114's lab changes one float in `config.json`. The [OpenSSF model signing](https://github.com/sigstore/model-transparency) project (`model-signing` on PyPI, v1.1.1, CLI `model_signing`) signs a whole directory:

1. Hash every file (SHA-256) according to a **serialization** method, here `files`, with `.git` and similar paths ignored and symlinks refused.
2. Build an [in-toto](https://in-toto.io/) statement whose subject is a digest over all the file digests, and whose predicate lists each file and its hash.
3. Sign it into a **Sigstore bundle** (`model.sig`): with a key you hold (`sign key`), a certificate (`sign certificate`), a PKCS #11 token, or **keyless** Sigstore (`sign sigstore`, the default), where a short-lived certificate binds the signature to an OIDC identity (your GitHub Actions workflow, for example) and the signature is logged in the Rekor transparency log.

Verification re-hashes the directory and compares it with the signed list: a changed file **or an extra file** fails. Keyless verification also checks the identity:

```bash
model_signing sign sigstore ./model --signature model.sig           # in CI, uses the workflow's OIDC token
model_signing verify sigstore ./model --signature model.sig \
  --identity "https://github.com/OWNER/REPO/.github/workflows/release.yml@refs/heads/main" \
  --identity_provider https://token.actions.githubusercontent.com
```

Because the bundle is an ordinary Sigstore bundle, you can attach it to the model's OCI artifact as a referrer (Day 112), next to the eval report.

> **Infra analogy.** Model signing is cosign for a directory tree instead of an image manifest, with the same keyless flow you'd use for images. The analogy breaks at deployment: Kubernetes admission controllers (Kyverno, Ratify, Sigstore policy-controller) understand image signatures out of the box, but checking a model-signing bundle inside a model *image* or volume needs your own policy or an init-time verification step. Week 24 does the latter.

### 5. Attestations: how was this model built?

A signature says *who* vouches for the bytes. An **attestation** says *what's true about them*: provenance (which workflow, commit and inputs built it), an SBOM, or a custom claim such as "these eval scores were measured". GitHub's [`actions/attest@v4`](https://github.com/actions/attest) creates them in CI:

```yaml
permissions:
  id-token: write          # OIDC token for the Sigstore certificate
  attestations: write      # store the attestation
  artifact-metadata: write # storage record
steps:
  - uses: actions/attest@v4
    with:
      subject-path: dist/smollm2-135m-instruct-Q4_K_M.gguf   # SLSA build provenance by default
  - uses: actions/attest@v4
    with:
      subject-path: dist/smollm2-135m-instruct-Q4_K_M.gguf
      predicate-type: https://mlw.example/eval-results/v1    # custom predicate: your eval report
      predicate-path: dist/eval-report.json
```

and anyone can verify:

```bash
gh attestation verify dist/smollm2-135m-instruct-Q4_K_M.gguf --repo OWNER/REPO
gh attestation verify oci://myregistry.azurecr.io/models/smollm2:q4 --repo OWNER/REPO \
  --signer-workflow OWNER/REPO/.github/workflows/release.yml
```

`gh attestation verify` checks the SLSA provenance predicate type by default; use `--predicate-type` for others. Artifact attestations work in public repositories on all plans; private and internal repositories need GitHub Enterprise Cloud.

For model *contents*, SBOM standards have caught up: CycloneDX (1.5 and later) has an ML-BOM profile and SPDX 3.0 has an AI profile, both able to describe datasets, base models and licences.

> **Not executed in the reference run:** keyless (`sign sigstore`) signing and `actions/attest` need an OIDC identity, which this machine doesn't have. The lab uses key-based signing instead; Week 24's release workflow (actionlint-validated) runs the keyless flow in GitHub Actions. Expected behaviour per the [actions/attest README](https://github.com/actions/attest) and [model-signing docs](https://github.com/sigstore/model-transparency): the attestation appears under the repository's *Attestations* page and `gh attestation verify` prints the verified signer workflow.

### 6. AI gateways: governance at runtime

Signing and scanning protect what you deploy. An **AI gateway** governs how it's *used*: it sits between applications and model endpoints (yours or a provider's) and applies token-aware policies. [Azure API Management's AI gateway](https://learn.microsoft.com/azure/api-management/genai-gateway-capabilities) is the Azure example, with policies including:

| Policy | Purpose |
| --- | --- |
| `llm-token-limit` | Tokens-per-minute limits or token quotas per subscription, IP or any key; can estimate prompt tokens and reject before calling the backend |
| `llm-emit-token-metric` | Emit prompt, completion and total token counts to Application Insights, with dimensions such as app or team (chargeback) |
| `llm-semantic-cache-lookup` / `llm-semantic-cache-store` | Return a cached completion for a semantically similar prompt (embedding similarity, backed by Azure Managed Redis or another RediSearch-compatible cache) |
| `llm-content-safety` | Send prompts to Azure AI Content Safety and block harmful or jailbreak content |

It also load-balances and fails over across backends (for example a self-hosted vLLM pool plus Azure OpenAI as overflow) and authenticates with managed identities, so applications never hold model keys. Open-source and cloud-neutral equivalents include Envoy AI Gateway, LiteLLM Proxy, Kong AI Gateway and agentgateway. The GAIE gateways from Day 113 are about *which replica* serves a request; an AI gateway is about *whether and how* a caller may make it. Large platforms use both.

## Build (55 min)

### Step 1: Run the lab

```bash
uv run python labs/week_23/day_114_supply_chain.py      # about 2 minutes
```

[`day_114_supply_chain.py`](../../../labs/week_23/day_114_supply_chain.py) works in `labs/week_23/output/supply/`. It runs picklescan 1.0.5, modelscan 0.8.8, fickling 0.1.13 and model-signing 1.1.1 in throwaway environments with `uvx`, so none of them enter the project's dependencies. The payload only creates a marker file, `output/supply/PWNED`, and the script asserts at the end that it never appeared.

### Step 2: Build the files and scan them yourself

Three test subjects: `benign.pt` (a `Linear(4, 2)` state dict), `trapped.pt` (the trap above), `trapped.pkl` (the trap as a bare pickle), plus one real file: the `training_args.bin` that ships in the SmolLM2-135M-Instruct repository on the Hub, a pickled training configuration.

```text
benign.pt:benign/data.pkl    clean      dangerous=[] imports=[('collections', 'OrderedDict'), ('torch', 'FloatStorage'), ('torch._utils', '_rebuild_tensor_v2')]
trapped.pt:trapped/data.pkl  dangerous  dangerous=[('posix', 'system')] imports=[('collections', 'OrderedDict'), ('posix', 'system'), ...]
trapped.pkl                  dangerous  dangerous=[('posix', 'system')] imports=[('posix', 'system')]
training_args.bin:training_args/data.pkl suspicious dangerous=[] imports=[('accelerate.state', 'PartialState'), ('accelerate.utils.dataclasses', 'DeepSpeedPlugin'), ('alignment.configs', 'DPOConfig'), ...]
```

**What just happened?** The benign checkpoint needs only three imports, all on the allowlist. The trap needs `posix.system`. The real `training_args.bin` imports 13 things outside the allowlist (Accelerate, DeepSpeed and TRL alignment config classes), none of them on the denylist. That's typical of real-world pickles: not malicious, but not something you could prove safe without trusting every one of those classes' constructors.

### Step 3: Compare three real scanners

| File | picklescan 1.0.5 | modelscan 0.8.8 | fickling 0.1.13 (`--check-safety`) |
| --- | --- | --- | --- |
| `benign.pt` | exit 0, clean | exit 0, "No issues found!" | **exit 1**: flags `torch._utils._rebuild_tensor_v2` as "not part of the standard library" |
| `trapped.pt` | exit 1: `dangerous import 'posix system' FOUND` | exit 1, CRITICAL: `Use of unsafe operator 'system' from module 'posix'` | exit 1: `from posix import system` "is suspicious and indicative of an overtly malicious pickle file" |
| `training_args.bin` | exit 0, but `Suspicious globals: 13` | exit 0, "No issues found!" | exit 1: flags the Accelerate imports and calls such as `device('cuda', 0)` |

**What just happened?** All three caught the real attack. They disagree on everything else, and the disagreements are design choices:

- **modelscan** is denylist-only: quiet on legitimate files, and silent on anything novel that isn't on its list.
- **picklescan** fails only on its denylist but *reports* unknown imports (`Suspicious globals: 13`), so a pipeline can choose to treat "suspicious" as a failure.
- **fickling**'s CLI check is close to an allowlist of the standard library, so it flags even a normal torch checkpoint: no false negatives here, many false positives. (Its Python API also has an ML-aware allowlist mode, `fickling.hook.activate_safe_ml_environment()`.)

One more practical detail: fickling's CLI couldn't open torch's zip format directly ("No pickle files detected"), so the script extracts `data.pkl` first. Scanners differ in which containers they understand, too.

> **In production.** Gate on "no denylist hits" (any scanner), and *alert* on unknown imports for human review, or better, refuse pickle formats in production entirely. The Hugging Face Hub runs picklescan and partner scanners on uploads and shows the results on each file's page; use them as a signal, not as a gate you don't control.

### Step 4: Let the loader refuse

```text
torch.load(weights_only=True) refused:
Weights only load failed. In PyTorch 2.6, we changed the default value of the `weights_only` argument in `torch.load` from `False` to `True`. ...
Trying to load unsupported GLOBAL posix.system whose module posix is blocked.
benign loads fine: ['weight', 'bias']
```

**What just happened?** The restricted unpickler stopped at the import, before any call. That's a defence that doesn't depend on a scanner being run: keep the default.

### Step 5: Validate a real safetensors header

[`supplychain.read_safetensors_header`](../../../labs/week_23/supplychain.py) reads the 8-byte length and the JSON, and checks that every tensor's offsets are in bounds, contiguous and consistent with its dtype and shape, without loading any tensor data:

```text
{'file_bytes': 269060552, 'header_bytes': 30528, 'data_bytes': 269030016, 'tensors': 272, 'dtypes': ['BF16'],
 'metadata': {'format': 'pt'},
 'first': {'model.embed_tokens.weight': {'dtype': 'BF16', 'shape': [49152, 576], 'data_offsets': [0, 56623104]}, ...}}
```

Check the arithmetic: 49,152 × 576 × 2 bytes (BF16) = 56,623,104, exactly the first tensor's end offset; and 8 + 30,528 + 269,030,016 = 269,060,552, the file size. The tests in [`test_supplychain.py`](../../../labs/week_23/test_supplychain.py) feed it a tampered shape and trailing bytes after the data, and expect it to reject both.

### Step 6: Sign, verify, tamper

The script copies the model's safetensors, config and tokenizer files into `output/supply/model/`, generates an EC P-256 key with `cryptography`, and signs:

```bash
model_signing sign key output/supply/model --private_key signing-key.pem --signature model.sig
model_signing verify key output/supply/model --public_key signing-key.pub --signature model.sig
```

```text
sign: {'exit': 0, 's': 1.0, 'output': 'Signing succeeded'}
{
 "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
 "payloadType": "application/vnd.in-toto+json",
 "statement_type": "https://in-toto.io/Statement/v1",
 "predicateType": "https://model_signing/signature/v1.0",
 "subject": [{"name": "model", "digest": {"sha256": "7e4aa93f46c27a81230ffcb1d3c8f6d80f0512392891007868302e46c31621f0"}}],
 "resources": [
  {"algorithm": "sha256", "name": "config.json", "digest": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"},
  {"algorithm": "sha256", "name": "model.safetensors", "digest": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"},
  ...
 ],
 "serialization": {"ignore_paths": [".git", ".gitattributes", ".gitignore", ".github"], "method": "files", "hash_type": "sha256", "allow_symlinks": false}
}
```

Then three verifications:

```text
verify (untouched): exit 0
Verification succeeded

verify (config.json edited): exit 1
Verification failed with error: Signature mismatch: ["Hash mismatch for 'config.json': Expected 'Digest(algorithm='sha256', ...

verify (extra file added): exit 1
Verification failed with error: Signature mismatch: ["Extra files found in model 'model': chat_template.jinja"]

payload never ran: no PWNED file
```

**What just happened?** The edit changed `rms_norm_eps` from `1e-05` to `1e-04`: a one-character change that silently alters every layer's output, and verification caught it. Adding a `chat_template.jinja` (a plausible way to change a model's behaviour without touching the weights) failed too, because the signature covers the *set* of files, not just their contents.

> **Watch out.** model-signing 1.1.1 with sigstore 4.6.0 needs `certifi` and `pyopenssl` importable even for key-based signing; the lab runs it as `uvx --from model-signing==1.1.1 --with certifi --with pyopenssl model_signing …`. Pin the tool version in CI, as you would any security tool.

### Step 7: Your turn

1. Run [`supplychain.scan_file`](../../../labs/week_23/supplychain.py) on a checkpoint from your Month 5 work (or any `.bin` from the Hub). What's on the unknown list?
2. Write a 10-line CI step that fails a build if any file under `models/` has a pickle extension, or if `scan_file` returns `dangerous` for any file.
3. Sketch the policy (Kyverno, Ratify or an init container) that would refuse a model image unless its model-signing bundle verifies against your release workflow's identity.

## Reflect (15 min)

### Check your understanding

1. Which two pickle opcodes together make arbitrary code execution possible, and why doesn't a scanner need to run the pickle to see them?
2. picklescan said "exit 0, Suspicious globals: 13" for `training_args.bin`; fickling said "unsafe". Which is right, and what would you do with that file in a production pipeline?
3. What does the OpenSSF model signature cover that a single SHA-256 of `model.safetensors` doesn't?
4. A signature, a provenance attestation and an eval-results attestation are all attached to your model. What question does each answer?
5. Name two AI gateway policies and the problem each solves.

<details>
<summary>Answers</summary>

1. `GLOBAL`/`STACK_GLOBAL` (import any callable) and `REDUCE` (call it). Both are plain opcodes in the stream, so `pickletools` can list them without executing anything.
2. Both, in their own terms: nothing is on a denylist, and nothing is provably safe. In production you don't need the file at all (it's training metadata), so exclude it from the release; if you did need it, load it only in a sandbox or convert it to JSON.
3. Every file in the directory (config, tokenizer, chat template, generation config) *and* the absence of extra files, bound to a signer identity.
4. Signature: who vouches for exactly these bytes. Provenance: which workflow, commit and inputs produced them. Eval attestation: what quality was measured on these exact bytes, and by which workflow.
5. For example `llm-token-limit` (one app can't exhaust shared token capacity or budget), `llm-emit-token-metric` (per-team token accounting and chargeback), `llm-semantic-cache-lookup`/`store` (cost and latency for repeated questions), `llm-content-safety` (blocking harmful or jailbreak prompts).

</details>

### Journal prompt

Write your organisation's "model intake policy" in five rules: which formats are allowed, which scanners run and what fails a build, who may sign, what attestations a production model must carry, and how a deployment proves all of that before a pod starts.

### Study with NotebookLM

Add: this session, the [picklescan](https://github.com/mmaitre314/picklescan), [modelscan](https://github.com/protectai/modelscan) and [fickling](https://github.com/trailofbits/fickling) READMEs, the [model-transparency README](https://github.com/sigstore/model-transparency), and [GitHub's artifact attestations docs](https://docs.github.com/actions/security-for-github-actions/using-artifact-attestations/using-artifact-attestations-to-establish-provenance-for-builds). Prompts:

- "Explain allowlist vs denylist pickle scanning with examples of a false positive and a false negative for each."
- "Walk me through keyless model signing in GitHub Actions end to end: OIDC token, Fulcio certificate, Rekor entry, verification identity."
- "Quiz me on which controls catch which threats in a model supply chain."

## Stretch goals (optional)

- Hide the trap better: call `getattr(__import__('os'), 'system')` through `builtins` instead of importing `posix` directly, and see which scanners still catch it.
- Sign your Month 5 merged model keylessly from a GitHub Actions workflow in a test repository, and verify it locally with `--identity`.
- Generate a CycloneDX ML-BOM for your model that records the base model, datasets and licence.

## Further reading

- [OpenSSF model signing (sigstore/model-transparency)](https://github.com/sigstore/model-transparency).
- [PyTorch: `torch.load` and `weights_only`](https://pytorch.org/docs/stable/generated/torch.load.html).
- [Safetensors documentation and format](https://huggingface.co/docs/safetensors/).
- [Hugging Face Hub: pickle scanning](https://huggingface.co/docs/hub/security-pickle).
- [GitHub: artifact attestations](https://docs.github.com/actions/security-for-github-actions/using-artifact-attestations/using-artifact-attestations-to-establish-provenance-for-builds) and [`actions/attest`](https://github.com/actions/attest).
- [Azure API Management: AI gateway capabilities](https://learn.microsoft.com/azure/api-management/genai-gateway-capabilities).
- [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/).

## New terms

pickle (opcode program), `__reduce__`, `GLOBAL`/`STACK_GLOBAL`/`REDUCE` opcodes, static pickle scanning, denylist vs allowlist scanning, picklescan, modelscan, fickling, `weights_only` (torch.load), safetensors header, `trust_remote_code`, OpenSSF model signing (model-signing), serialization method (model signing), Sigstore bundle, keyless signing, Rekor transparency log, in-toto statement, artifact attestation, SLSA build provenance, custom predicate, ML-BOM (CycloneDX), AI gateway, token rate limiting (`llm-token-limit`), semantic caching, data and model poisoning
