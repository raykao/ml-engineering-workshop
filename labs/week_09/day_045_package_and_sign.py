# %% [markdown]
# # Day 45 — Package, checksum, containerise, sign
#
# 1. Build a release bundle: stamped `model.onnx`, `MODEL_CARD.md`, `manifest.json`, `SHA256SUMS`.
# 2. Verify it, then tamper with it and watch verification fail.
# 3. Wrap it in a `FROM scratch` OCI artifact image with provenance labels.
# 4. Sign the image by digest with cosign (key-based, local registry) and watch a tampered tag fail.
# 5. Verify a *real* GitHub artifact attestation with `gh attestation verify`.
#
# Steps 3–5 need Docker, a cosign binary and (for 5) network + an authenticated `gh`; each is
# skipped with a message when its tool is missing. Get cosign with:
#   gh release download --repo sigstore/cosign --pattern cosign-linux-amd64 \
#       --dir labs/week_09/output/bin && mv labs/week_09/output/bin/cosign-linux-amd64 \
#       labs/week_09/output/bin/cosign && chmod +x labs/week_09/output/bin/cosign

# %%
import json
import os
import shutil
import subprocess
import time
import warnings
from pathlib import Path

import onnx
import onnxruntime as ort

from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import export_sklearn, positive_probability
from labs.week_09.package import (
    render_model_card,
    sha256_file,
    stamp_onnx,
    verify_checksums,
    write_checksums,
    write_manifest,
)
from labs.week_09.servable import get_splits, train_sklearn

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "day45"
BUNDLE = OUT / "bundle"
COSIGN = HERE / "output" / "bin" / "cosign"
REGISTRY_PORT = 18301
REGISTRY = f"127.0.0.1:{REGISTRY_PORT}"
IMAGE = f"{REGISTRY}/ml/build-failure:0.3.0"
THRESHOLD = 0.2
if BUNDLE.exists():
    shutil.rmtree(BUNDLE)
BUNDLE.mkdir(parents=True)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


# %% [markdown]
# ## 1. Build the bundle

# %%
from sklearn.metrics import average_precision_score, roc_auc_score

splits = get_splits()
pipe = train_sklearn(splits, "logreg")
raw = export_sklearn(pipe, OUT / "logreg_raw.onnx")
git_sha = run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE).stdout.strip() or "unknown"
stamp_onnx(
    raw,
    BUNDLE / "model.onnx",
    {
        "model_name": "build-failure-predictor",
        "model_version": "0.3.0",
        "training_data": "labs/data/ci_runs.csv, oldest 80% by timestamp",
        "git_sha": git_sha,
    },
)

sess = ort.InferenceSession(str(BUNDLE / "model.onnx"), providers=["CPUExecutionProvider"])
proba = positive_probability(sess.run(None, frame_to_onnx_feed(splits.test_raw)))
metrics = {
    "roc_auc": round(float(roc_auc_score(splits.y_test, proba)), 4),
    "pr_auc": round(float(average_precision_score(splits.y_test, proba)), 4),
    "n_test": len(proba),
    "threshold": THRESHOLD,
}
table = "\n".join(
    ["| Metric | Value |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in metrics.items()]
)
opsets = ", ".join(
    f"{o.domain or 'ai.onnx'} {o.version}"
    for o in onnx.load(str(BUNDLE / "model.onnx")).opset_import
)
card = render_model_card(
    (HERE / "model_card_onnx.md").read_text(),
    {
        "name": "build-failure-predictor",
        "version": "0.3.0",
        "opset": opsets,
        "model_sha256": sha256_file(BUNDLE / "model.onnx"),
        "training_data": "`labs/data/ci_runs.csv`, oldest 80% by timestamp",
        "git_sha": git_sha,
        "threshold": str(THRESHOLD),
        "metrics_table": table,
    },
)
(BUNDLE / "MODEL_CARD.md").write_text(card)
write_manifest(
    BUNDLE,
    name="build-failure-predictor",
    version="0.3.0",
    metrics=metrics,
    extra={"git_sha": git_sha},
)
write_checksums(BUNDLE)
print((BUNDLE / "SHA256SUMS").read_text())
print("metrics:", metrics)

# %% [markdown]
# ## 2. Verify, then tamper

# %%
print("clean bundle:   ", verify_checksums(BUNDLE))
tampered = OUT / "tampered"
if tampered.exists():
    shutil.rmtree(tampered)
shutil.copytree(BUNDLE, tampered)
with open(tampered / "model.onnx", "ab") as fh:
    fh.write(b"\x00")  # one appended byte is enough
print("tampered bundle:", verify_checksums(tampered))

# %% [markdown]
# ## 3. The OCI artifact image
#
# `FROM scratch` means no OS, no shell, no CVEs from a base image: the image is only a tarball of
# files with labels. An inference *service* image (Day 47) copies the model in from this one.

# %%
dockerfile = f"""FROM scratch
LABEL org.opencontainers.image.title="build-failure-predictor"
LABEL org.opencontainers.image.version="0.3.0"
LABEL org.opencontainers.image.revision="{git_sha}"
LABEL org.opencontainers.image.description="ONNX model bundle (artifact image, no runtime)"
LABEL org.opencontainers.image.licenses="MIT"
COPY bundle/ /model/
"""
(OUT / "Dockerfile").write_text(dockerfile)
(OUT / ".dockerignore").write_text("*\n!Dockerfile\n!bundle\n")  # keep the build context tiny
print(dockerfile)

have_docker = shutil.which("docker") is not None and run(["docker", "info"]).returncode == 0
if not have_docker:
    print("Docker not available — steps 3b and 4 skipped.")
else:
    built = run(["docker", "build", "-q", "-t", IMAGE, str(OUT)], cwd=OUT)
    print("docker build:", built.stdout.strip() or built.stderr.strip()[:300])
    info = run(["docker", "image", "inspect", IMAGE, "--format", "{{json .Config.Labels}}"])
    print("labels:", info.stdout.strip())
    size = run(["docker", "image", "inspect", IMAGE, "--format", "{{.Size}}"]).stdout.strip()
    print("image size (bytes):", size)

# %% [markdown]
# ## 4. Sign by digest with cosign (key pair, local registry, no transparency log)
#
# Production uses *keyless* signing (OIDC identity + Fulcio certificate + Rekor log). That needs a
# CI identity; here a throwaway key pair shows the same mechanics with nothing external.

# %%
if have_docker and COSIGN.exists():
    keydir = OUT / "keys"
    if keydir.exists():
        shutil.rmtree(keydir)
    keydir.mkdir()
    env = {**os.environ, "COSIGN_PASSWORD": ""}
    reg = run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            "mlw-m03-registry",
            "-p",
            f"127.0.0.1:{REGISTRY_PORT}:5000",
            "registry:3",
        ]
    )
    try:
        time.sleep(2)
        run(["docker", "push", "-q", IMAGE])
        digest = run(["docker", "image", "inspect", IMAGE, "--format", "{{index .RepoDigests 0}}"])
        ref = digest.stdout.strip()
        print("pinned reference:", ref)
        gen = run([str(COSIGN), "generate-key-pair"], cwd=keydir, env=env)
        print("keys:", sorted(p.name for p in keydir.iterdir()))
        sign = run(
            [
                str(COSIGN),
                "sign",
                "--key",
                "cosign.key",
                "--use-signing-config=false",
                "--tlog-upload=false",
                "--yes",
                ref,
            ],
            cwd=keydir,
            env=env,
        )
        print("sign exit code:", sign.returncode)
        flags = ["--key", "cosign.pub", "--rekor-threshold=0"]
        ok = run([str(COSIGN), "verify", *flags, ref], cwd=keydir)
        print("verify digest exit code:", ok.returncode)
        # Re-push different bytes under the same tag: the tag now points at an unsigned digest.
        (OUT / "bundle" / "NOTES.txt").write_text("tampered\n")
        run(["docker", "build", "-q", "-t", IMAGE, str(OUT)], cwd=OUT)
        run(["docker", "push", "-q", IMAGE])
        bad = run([str(COSIGN), "verify", *flags, IMAGE], cwd=keydir)
        print("verify tampered tag exit code:", bad.returncode)
        print(bad.stderr.strip().splitlines()[-1] if bad.stderr.strip() else "")
    finally:
        run(["docker", "stop", "mlw-m03-registry"])
        run(["docker", "image", "rm", IMAGE])
        (OUT / "bundle" / "NOTES.txt").unlink(missing_ok=True)
else:
    print(f"Skipped: needs Docker and {COSIGN} (see the header of this file).")

# %% [markdown]
# ## 5. Verify a real attestation: the GitHub CLI's own release
#
# `cli/cli` publishes SLSA provenance for every release asset. Verification checks the Sigstore
# bundle, the certificate chain, and that the signer identity matches the repository you named.

# %%
if shutil.which("gh") and run(["gh", "auth", "status"]).returncode == 0:
    asset = OUT / "gh_2.103.3_linux_amd64.tar.gz"
    if not asset.exists():
        run(
            [
                "gh",
                "release",
                "download",
                "v2.103.3",
                "--repo",
                "cli/cli",
                "--pattern",
                asset.name,
                "--dir",
                str(OUT),
            ]
        )
    good = run(["gh", "attestation", "verify", str(asset), "--repo", "cli/cli", "--format", "json"])
    print("verify exit code:", good.returncode)
    if good.returncode == 0:
        result = json.loads(good.stdout)[0]["verificationResult"]
        cert = result["signature"]["certificate"]
        print("predicateType:", result["statement"]["predicateType"])
        for key in ("issuer", "buildSignerURI", "sourceRepositoryURI", "runnerEnvironment"):
            print(f"  {key}: {cert[key]}")
    wrong = run(["gh", "attestation", "verify", str(asset), "--repo", "octocat/hello-world"])
    print("wrong-repo exit code:", wrong.returncode)
    print((wrong.stderr.strip().splitlines() or [""])[-1][:200])
else:
    print("Skipped: needs an authenticated `gh` and network access.")
