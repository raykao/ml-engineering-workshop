# %% [markdown]
# # Day 118 - Quantize and export (GGUF), package, sign
#
# 1. convert the Day 117 merged model to GGUF (F16), then quantize: Q8_0, Q4_K_M, and Q4_K_M
#    with an importance matrix calibrated on *our* prompts;
# 2. evaluate every file the way it will be served (llama-server, free generation) and apply the
#    spec's packaging gate: small enough, and within 2.5 points of the Hugging Face model;
# 3. assemble a release directory (model, model card, eval report, manifest, Kitfile, SHA256SUMS);
# 4. sign it with OpenSSF model-signing (a local key here; keyless Sigstore in CI), show that
#    a one-byte edit breaks verification;
# 5. publish it to an OCI registry as a model image and attach the signature and eval report as
#    referrers; build the same image with the release workflow's Dockerfile.
# Needs Day 117 output, Docker. Run: uv run python labs/week_24/day_118_package.py  (~4 minutes)
# RELEASE_ONLY=1 stops after step 3 (what CI does); RELEASE_VERSION sets the version (v1.0.0).

# %%
from __future__ import annotations

import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from transformers import AutoTokenizer

from labs.week_21 import llamacpp
from labs.week_21.llm_evals import load_jsonl
from labs.week_23 import k8s, oci
from labs.week_23.supplychain import sha256_file
from labs.week_24 import evals, release, triage
from labs.week_24.issues_data import load_test_sets

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "capstone"
MODEL_DIR = OUT / "model"
GGUF_DIR = OUT / "gguf"
REL = OUT / "release"
VERSION = os.environ.get("RELEASE_VERSION", "v1.0.0")
THREADS = int(os.environ.get("THREADS", "8"))
if not (MODEL_DIR / "model.safetensors").exists():
    sys.exit("run labs/week_24/day_117_finetune.py first")
GGUF_DIR.mkdir(parents=True, exist_ok=True)
spec = evals.load_spec()
tests = load_test_sets()
test_rows = tests["test_a"] + tests["test_b"]
y = [r["label"] for r in test_rows]
hf = json.loads((OUT / "candidate_hf.json").read_text())
manifest = json.loads((MODEL_DIR / "training_manifest.json").read_text())
assert manifest["gate_passed"], "Day 117's gate failed: nothing to package"
llamacpp.ensure_llama_cpp()
print("llama.cpp", llamacpp.version())

# %% [markdown]
# ## 1. Convert and quantize
#
# The importance matrix is computed from training prompts rendered with the chat template, so
# the quantizer protects the weights that matter for *this* task (never from the test set).

# %%
t0 = time.perf_counter()
f16 = llamacpp.convert_hf_to_gguf(MODEL_DIR, GGUF_DIR / "triage-F16.gguf", "f16")
print(f"convert: {time.perf_counter() - t0:.0f} s, {f16.stat().st_size / 2**20:.1f} MiB")

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
calib = GGUF_DIR / "calibration.txt"
train = load_jsonl(OUT / "data" / "train.jsonl")
calib.write_text(
    "\n".join(
        tok.apply_chat_template(
            [*triage.messages(r), {"role": "assistant", "content": r["label"]}], tokenize=False
        )
        for r in train[:200]
    )
)
imat = llamacpp.imatrix(f16, calib, GGUF_DIR / "triage.imatrix.gguf", chunks=40, ctx=512,
                        threads=THREADS)  # fmt: skip

variants = {"F16": f16}
for name, qtype, im in (("Q8_0", "Q8_0", None), ("Q4_K_M", "Q4_K_M", None),
                        ("Q4_K_M-imatrix", "Q4_K_M", imat)):  # fmt: skip
    out = GGUF_DIR / f"triage-{name}.gguf"
    llamacpp.quantize(f16, out, qtype, imatrix=im, threads=THREADS)
    variants[name] = out
for name, path in variants.items():
    print(f"{name:15s} {path.stat().st_size / 2**20:7.1f} MiB")

# %% [markdown]
# ## 2. Evaluate each file the way it will be served

# %%
results = {}
for name, path in variants.items():
    t0 = time.perf_counter()
    with llamacpp.llama_server(path, ctx=2048, parallel=1, threads=THREADS,
                               extra=["--alias", "triage"],
                               log_path=GGUF_DIR / f"server-{name}.log") as base:  # fmt: skip
        preds, lat, errors = triage.predict_http(base, test_rows)
    m = evals.classification_metrics(y, preds)
    lat_ms = sorted(x * 1000 for x in lat)
    results[name] = {
        "file_mib": path.stat().st_size / 2**20,
        **{k: m[k] for k in ("accuracy", "macro_f1", "min_class_recall", "format_compliance")},
        "agreement_with_hf": sum(p == q for p, q in zip(preds, hf["preds"])) / len(y),
        "p50_latency_ms": statistics.median(lat_ms),
        "p95_latency_ms": lat_ms[int(0.95 * (len(lat_ms) - 1))],
        "errors": errors,
        "preds": preds,
        "seconds": round(time.perf_counter() - t0, 1),
    }

hf_acc = hf["quality"]["accuracy"]
print(f"\nHF merged model (FP32, transformers): accuracy {hf_acc:.3f}")
print(f"{'variant':15s} {'MiB':>7s} {'acc':>6s} {'F1':>6s} {'minrec':>6s} {'format':>6s} "
      f"{'agreeHF':>7s} {'p50ms':>6s} {'p95ms':>6s}")  # fmt: skip
for name, r in results.items():
    print(f"{name:15s} {r['file_mib']:7.1f} {r['accuracy']:6.3f} {r['macro_f1']:6.3f} "
          f"{r['min_class_recall']:6.3f} {r['format_compliance']:6.3f} "
          f"{r['agreement_with_hf']:7.3f} {r['p50_latency_ms']:6.0f} {r['p95_latency_ms']:6.0f}")  # fmt: skip

# %% [markdown]
# ## 3. The packaging gate picks the release
#
# Rule (from the spec, written on Day 116): the smallest file that passes the quality and
# packaging sections. Files within 1 MiB of each other count as the same size; among those, the
# higher test accuracy wins.

# %%
gates = {}
for name, r in results.items():
    report = {
        "quality": {
            k: r[k] for k in ("accuracy", "macro_f1", "min_class_recall", "format_compliance")
        },
        "packaging": {"file_mib": r["file_mib"], "accuracy_drop_vs_hf": hf_acc - r["accuracy"]},
    }
    rows = evals.check(report, spec, ["quality", "packaging"])
    gates[name] = (evals.passed(rows), report, rows)
    print(f"{name:15s} {'PASS' if gates[name][0] else 'FAIL'}  "
          + ", ".join(f"{c.metric}={c.value:.3g}" for c in rows if not c.passed))  # fmt: skip
passing = [n for n in results if gates[n][0]]
assert passing, "no quantization passed the packaging gate"
chosen = min(passing, key=lambda n: (round(results[n]["file_mib"]), -results[n]["accuracy"]))
print(f"\nrelease candidate: {chosen}")
gate_md = evals.render_markdown(gates[chosen][2], f"Day 118 packaging gate: {chosen}")
print(gate_md)

# %% [markdown]
# ## 4. The release directory

# %%
for p in REL.glob("*") if REL.exists() else []:
    p.unlink()
REL.mkdir(parents=True, exist_ok=True)
release.place(variants[chosen], REL / "model.gguf")
release.place(MODEL_DIR / "training_manifest.json", REL / "training_manifest.json")
production = json.loads((OUT / "production_report.json").read_text())
q = results[chosen]
eval_report = {
    "version": VERSION,
    "quantization": chosen,
    "llama_cpp": llamacpp.TAG,
    "quality": gates[chosen][1]["quality"],
    "packaging": gates[chosen][1]["packaging"],
    "regression": hf["regression"],
    "serving_reference": {k: q[k] for k in ("p50_latency_ms", "p95_latency_ms")},
    "hf_quality": hf["quality"],
    "variants": {n: {k: v for k, v in r.items() if k != "preds"} for n, r in results.items()},
    "preds": q["preds"],
    "gate_passed": True,
}
(REL / "eval_report.json").write_text(json.dumps(eval_report, indent=2))


def fmt_ci(rep: dict) -> str:
    lo, hi = evals.bootstrap_ci([p == t for p, t in zip(rep["preds"], y)])
    return f"{sum(p == t for p, t in zip(rep['preds'], y)) / len(y):.3f} ({lo:.2f}-{hi:.2f})"


baselines = json.loads((OUT / "baselines.json").read_text())
card = release.render_template(
    release.CARD_TEMPLATE.read_text(),
    {
        "model_name": "issue-triage",
        "version": VERSION,
        "model_file": "model.gguf",
        "file_mib": f"{q['file_mib']:.1f}",
        "quantization": chosen,
        "sha256": sha256_file(REL / "model.gguf"),
        "date": dt.date.today().isoformat(),
        "base_model": manifest["base_model"],
        "base_revision": manifest["base_revision"],
        "lora_r": manifest["config"]["lora_r"],
        "top_layers": manifest["config"]["top_layers"],
        "train_steps": manifest["config"]["steps"],
        "train_n": baselines["data"]["train"]["n"],
        "llama_cpp_tag": llamacpp.TAG,
        "system_prompt": triage.SYSTEM_PROMPT,
        "max_overlap": baselines["data"]["max_train_test_4gram_overlap"],
        "kw_accuracy": fmt_ci(production),
        "kw_macro_f1": f"{production['quality']['macro_f1']:.3f}",
        "kw_min_recall": f"{production['quality']['min_class_recall']:.3f}",
        "hf_accuracy": fmt_ci(hf),
        "hf_macro_f1": f"{hf['quality']['macro_f1']:.3f}",
        "hf_min_recall": f"{hf['quality']['min_class_recall']:.3f}",
        "hf_format": f"{hf['quality']['format_compliance']:.3f}",
        "q_accuracy": fmt_ci(q),
        "q_macro_f1": f"{q['macro_f1']:.3f}",
        "q_min_recall": f"{q['min_class_recall']:.3f}",
        "q_format": f"{q['format_compliance']:.3f}",
        "ppl_ratio": f"{hf['regression']['wikitext_ppl_ratio']:.3f}",
        "base_mc": f"{hf['regression']['base_mc']:.3f}",
        "tuned_mc": f"{hf['regression']['tuned_mc']:.3f}",
    },
)
(REL / "MODEL_CARD.md").write_text(card)
(REL / "Kitfile").write_text(
    release.kitfile(
        "issue-triage", VERSION, f"Issue-triage model ({chosen} GGUF)", "ml-workshop",
        "model.gguf",
        {"MODEL_CARD.md": "Model card", "eval_report.json": "Eval report",
         "training_manifest.json": "How it was trained"},
    )
)  # fmt: skip
sums = release.write_sha256sums(REL)
for name in sorted(p.name for p in REL.iterdir()):
    print(f"{name:24s} {(REL / name).stat().st_size:>12,d} B")
print("SHA256SUMS mismatches:", release.check_sha256sums(REL))
(OUT / "gate_day118.md").write_text(gate_md)
if os.environ.get("RELEASE_ONLY"):
    # CI (capstone-release.yml) stops here: it signs keylessly and publishes to GHCR itself.
    sys.exit(0)

# %% [markdown]
# ## 5. Sign, verify, tamper
#
# The same OpenSSF model-signing CLI as Day 114. Locally: an elliptic-curve key. In the release
# workflow: `sign sigstore --use_ambient_credentials` (keyless, the GitHub OIDC token is the
# identity), verified with `verify sigstore --identity <workflow URL> --identity_provider ...`.

# %%
SIGNING = ["--from", "model-signing==1.1.1", "--with", "certifi", "--with", "pyopenssl"]
UVX = str(Path.home() / ".local" / "bin" / "uvx")
key_dir = OUT / "keys"
key_dir.mkdir(exist_ok=True)
if not (key_dir / "release-key.pem").exists():
    key = ec.generate_private_key(ec.SECP256R1())
    (key_dir / "release-key.pem").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))  # fmt: skip
    (key_dir / "release-key.pub").write_bytes(key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))  # fmt: skip
SIG = OUT / "release.sig"  # next to the directory: a file inside would change what is signed


def model_signing(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([UVX, "--quiet", "--python", "3.12", *SIGNING, "model_signing", *args],
                          capture_output=True, text=True, check=False)  # fmt: skip


t0 = time.perf_counter()
r = model_signing("sign", "key", str(REL), "--private_key", str(key_dir / "release-key.pem"),
                  "--signature", str(SIG))  # fmt: skip
assert r.returncode == 0, r.stderr
print(f"signed in {time.perf_counter() - t0:.1f} s -> {SIG.name} ({SIG.stat().st_size} B)")


def verify() -> tuple[int, str]:
    r = model_signing("verify", "key", str(REL), "--public_key", str(key_dir / "release-key.pub"),
                      "--signature", str(SIG))  # fmt: skip
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1]


signing = {"untouched": verify()}
card_text = (REL / "MODEL_CARD.md").read_text()
(REL / "MODEL_CARD.md").write_text(card_text.replace("Release:", "Release: "))  # one byte
signing["model card edited"] = verify()
print("SHA256SUMS mismatches after the edit:", release.check_sha256sums(REL))
(REL / "MODEL_CARD.md").write_text(card_text)
signing["restored"] = verify()
for case, (code, last) in signing.items():
    print(f"verify ({case:17s}): exit {code}  {last[:110]}")
assert signing["untouched"][0] == 0 and signing["model card edited"][0] != 0
assert signing["restored"][0] == 0

# %% [markdown]
# ## 6. Publish: a model image plus referrers
#
# The image is what Kubernetes pulls (Day 119); the signature and eval report travel with it as
# OCI referrers, so whoever pulls the image by digest can also find its evidence.

# %%
ORAS = k8s.tool("oras")
registry = k8s.ensure_registry()  # localhost:18650
try:
    ref = f"{registry}/capstone/triage-model:{VERSION}"
    pushed = release.push_model_image(ORAS, f"{registry}/capstone/triage-model", VERSION,
                                      REL / "model.gguf", OUT / "image")  # fmt: skip
    digest = pushed["digest"]
    pinned = f"{registry}/capstone/triage-model@{digest}"
    print("pushed", pinned)
    oci.oras(ORAS, "attach", pinned, f"{SIG.name}:application/vnd.dev.sigstore.bundle.v0.3+json",
             "--artifact-type", "application/vnd.dev.sigstore.bundle.v0.3+json", "--plain-http",
             cwd=SIG.parent)  # fmt: skip
    oci.oras(ORAS, "attach", pinned, "eval_report.json:application/json",
             "--artifact-type", "application/vnd.mlw.eval-report.v1+json", "--plain-http",
             cwd=REL)  # fmt: skip
    tree = oci.oras(ORAS, "discover", pinned, "--plain-http", "--format", "tree")
    print(tree)

    # The release workflow builds the same thing with Docker; prove its Dockerfile works.
    t0 = time.perf_counter()
    docker_tag = f"{registry}/capstone/triage-model:{VERSION}-docker"
    k8s.run(["docker", "build", "-q", "-f", str(HERE / "deploy" / "Dockerfile.model"),
             "-t", docker_tag, str(REL)])  # fmt: skip
    k8s.run(["docker", "push", "-q", docker_tag])
    docker_index = oci.fetch_manifest(ORAS, docker_tag)
    # Docker's containerd image store pushes an image *index*: the image plus a provenance
    # attestation manifest (platform "unknown/unknown"). The classic store pushes the image.
    docker_manifest = docker_index
    for m in docker_index.get("manifests", []):
        if m.get("platform", {}).get("os") != "unknown":
            repo = docker_tag.rsplit(":", 1)[0]
            docker_manifest = oci.fetch_manifest(ORAS, f"{repo}@{m['digest']}")
    docker_layer = docker_manifest["layers"][-1]
    print(
        "docker index:", [(m.get("platform"), m["size"]) for m in docker_index.get("manifests", [])]
    )
    print(
        f"docker build+push {time.perf_counter() - t0:.0f} s: {docker_layer['mediaType']}, "
        f"{docker_layer['size'] / 2**20:.1f} MiB"
    )
finally:
    k8s.stop_registry()  # the registry is throwaway; Day 119 pushes again

# %%
summary = {
    "version": VERSION,
    "chosen": chosen,
    "variants": eval_report["variants"],
    "hf_accuracy": hf_acc,
    "release_files": {n: (REL / n).stat().st_size for n in sorted(p.name for p in REL.iterdir())},
    "sha256sums": sums,
    "signing": {k: v[0] for k, v in signing.items()},
    "image": {"ref": ref, "digest": digest, "diff_id": pushed["diff_id"]},
    "referrers_tree": tree,
    "docker_layer": docker_layer,
    "docker_index": [
        (
            m["mediaType"],
            m.get("platform"),
            m.get("annotations", {}).get("vnd.docker.reference.type"),
        )
        for m in docker_index.get("manifests", [])
    ],
}
(OUT / "package_report.json").write_text(json.dumps(summary, indent=2))
print("wrote", (OUT / "package_report.json").relative_to(HERE.parent.parent))
