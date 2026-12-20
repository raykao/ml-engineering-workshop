# %% [markdown]
# # Day 112 - Model storage and distribution: OCI artifacts, image volumes, cold starts
#
# Push the Day 104 Q4_K_M GGUF to a local OCI registry four ways (raw ORAS artifact, KitOps
# ModelKit, CNCF ModelPack, and a "modelcar" image built without Docker), attach an eval report
# as a referrer, pull it back and verify the digest. Then mount each one into a pod on a kind
# cluster as a Kubernetes image volume to see which shapes a container runtime can unpack.
# Finally, cold-start arithmetic for real model sizes.
#
# Needs Docker, kind, kubectl. Downloads oras 1.5.0 and kit 1.17.0 (checksums verified) into
# ~/.cache/mlw-m06/bin if missing. Run: uv run python labs/week_23/day_112_oci_models.py
# (~3 minutes). KIND=0 skips the cluster part; KEEP=1 keeps the registry and cluster.

# %%
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from labs.week_23 import capacity as cap
from labs.week_23 import k8s, oci
from labs.week_23.supplychain import sha256_file

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
GGUF = HERE.parent / "week_21" / "output" / "smollm2-135m-instruct-Q4_K_M.gguf"
if not GGUF.exists():
    sys.exit(f"{GGUF} not found: run labs/week_21/day_104_llama_cpp.py first")
ORAS, KIT = k8s.tool("oras"), k8s.tool("kit")
REPO = f"{k8s.ensure_registry()}/models"
report: dict = {"gguf": GGUF.name, "gguf_bytes": GGUF.stat().st_size, "sha256": sha256_file(GGUF)}
print(f"registry {REPO}; {GGUF.name}: {GGUF.stat().st_size / 2**20:.1f} MiB")
print(
    subprocess.run(
        [ORAS, "version"], check=False, capture_output=True, text=True
    ).stdout.splitlines()[0]
)

# %% [markdown]
# ## 1. A raw ORAS artifact: the GGUF is the layer
#
# The artifactType says "this is a model"; the layer media type says "this blob is a GGUF".

# %%
RAW = f"{REPO}/smollm2-135m-instruct:q4_k_m"
t0 = time.perf_counter()
pushed = oci.push_raw_artifact(
    ORAS, RAW, GGUF,
    artifact_type="application/vnd.mlw.model.v1",
    media_type="application/vnd.mlw.model.gguf.v1",
    annotations={
        "org.opencontainers.image.source": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct",
        "org.opencontainers.image.licenses": "Apache-2.0",
        "io.mlw.quantization": "Q4_K_M",
    },
)  # fmt: skip
push_s = time.perf_counter() - t0
manifest = oci.fetch_manifest(ORAS, RAW)
print(json.dumps(manifest, indent=2))
report["raw"] = {"ref": RAW, "digest": pushed["digest"], "push_s": round(push_s, 2)}

pulled = OUT / "pulled"
subprocess.run(["rm", "-rf", str(pulled)], check=True)
t0 = time.perf_counter()
oci.oras(ORAS, "pull", RAW, "--plain-http", "-o", str(pulled))
pull_s = time.perf_counter() - t0
same = sha256_file(pulled / GGUF.name) == report["sha256"]
report["raw"] |= {"pull_s": round(pull_s, 2), "pulled_sha256_matches": same}
print(f"push {push_s:.2f} s, pull {pull_s:.2f} s, sha256 matches: {same}")
assert same
# The layer digest in the manifest IS the file's sha256: content addressing for free.
assert manifest["layers"][0]["digest"] == "sha256:" + report["sha256"]

# %% [markdown]
# ## 2. Attach an eval report as a referrer (OCI 1.1 subject/referrers)
#
# Signatures, SBOMs and eval results can point at the model's digest without changing it.

# %%
eval_report = OUT / "eval-report.json"
week21 = HERE.parent / "week_21" / "output" / "day105_matrix.json"
row = next(
    (r for r in json.loads(week21.read_text()) if r["variant"] == "Q4_K_M"), {}
) if week21.exists() else {}  # fmt: skip
eval_report.write_text(json.dumps({k: row.get(k) for k in ("ppl", "mc_acc", "triage_acc")}))
oci.oras(
    ORAS, "attach", RAW, f"{eval_report.name}:application/json",
    "--artifact-type", "application/vnd.mlw.eval-report.v1+json", "--plain-http",
    cwd=OUT,
)  # fmt: skip
tree = oci.oras(ORAS, "discover", RAW, "--plain-http", "--format", "tree")
print(tree)
report["referrers_tree"] = tree

# %% [markdown]
# ## 3. KitOps ModelKit and CNCF ModelPack
#
# Same file, packaged with a Kitfile; `--use-model-pack` switches to the CNCF ModelPack media
# types.

# %%
kit_src, kit_home = OUT / "kit-src", OUT / "kit-home"
subprocess.run(["rm", "-rf", str(kit_src)], check=True)
kit_src.mkdir(parents=True)
os.link(GGUF, kit_src / GGUF.name)  # a hard link: no second 100 MB copy
(kit_src / "README.md").write_text("# SmolLM2-135M-Instruct, Q4_K_M GGUF (workshop Day 112)\n")
kit = [KIT, "--config", str(kit_home), "--progress", "none"]
k8s.run([*kit, "init", str(kit_src), "--name", "smollm2-135m-instruct",
         "--desc", "Q4_K_M GGUF", "--author", "mlw", "--force"])  # fmt: skip
print((kit_src / "Kitfile").read_text())
for name, extra in (("modelkit", []), ("modelpack", ["--use-model-pack"])):
    ref = f"{REPO}/smollm2-{name}:q4_k_m"
    k8s.run([*kit, "pack", str(kit_src), "-t", ref, "--plain-http", "--push", *extra])
    m = oci.fetch_manifest(ORAS, ref)
    report[name] = {
        "ref": ref,
        "artifactType": m.get("artifactType"),
        "config": m["config"]["mediaType"],
        "layers": [(lay["mediaType"], lay["size"]) for lay in m["layers"]],
    }
    print(name, json.dumps(report[name], indent=1))

# %% [markdown]
# ## 4. A "modelcar" image, built without Docker
#
# The model under /models/ in a tar layer, plus an image config whose rootfs.diff_ids lists the
# layer. This is what image volumes and KServe's oci+native:// and oci+fetch:// expect
# (KServe's oci:// modelcar sidecar additionally needs a shell, i.e. a busybox base).

# %%
IMG = f"{REPO}/smollm2-135m-instruct:q4_k_m-image"
FILES = {f"models/{GGUF.name}": GGUF}
LABELS = {"io.mlw.model": "smollm2-135m-instruct", "io.mlw.quantization": "Q4_K_M"}
img = oci.push_model_image(ORAS, IMG, FILES, OUT / "modelcar", labels=LABELS)
again = oci.push_model_image(ORAS, IMG, FILES, OUT / "modelcar-rebuild", labels=LABELS)
report["image"] = {"ref": IMG, "digest": img["digest"], "diff_id": img["diff_id"]}
print(f"modelcar image {img['digest']} (rebuilt: {again['digest']}, identical: "
      f"{img['digest'] == again['digest']})")  # fmt: skip
assert img["digest"] == again["digest"]

# %% [markdown]
# ## 5. Which shapes can a Kubernetes image volume mount?
#
# One pod, four image volumes (Kubernetes 1.37 in kind, containerd 2.x). Each is listed from
# inside the container.

# %%
if os.environ.get("KIND", "1") != "0":
    t0 = time.perf_counter()
    k8s.ensure_cluster()
    print(f"kind cluster {k8s.CLUSTER} ready in {time.perf_counter() - t0:.0f} s")
    refs = {
        "raw": RAW,
        "modelkit": report["modelkit"]["ref"],
        "modelpack": report["modelpack"]["ref"],
        "image": IMG,
    }
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "image-volume-shapes"},
        "spec": {
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "ls",
                    "image": "busybox:1.37",
                    "command": [
                        "sh",
                        "-c",
                        (
                            "for d in /m/*; do echo \"$d: $(find $d -type f "
                            "| wc -l) files, $(du -sk $d | cut -f1) KiB\"; done"
                        ),
                    ],
                    "volumeMounts": [
                        {"name": n, "mountPath": f"/m/{n}", "readOnly": True} for n in refs
                    ],
                }
            ],
            "volumes": [{"name": n, "image": {"reference": r}} for n, r in refs.items()],
        },
    }  # fmt: skip
    k8s.kubectl("delete", "pod", "image-volume-shapes", "--ignore-not-found")
    k8s.kubectl("apply", "-f", "-", input=json.dumps(pod))
    k8s.kubectl("wait", "pod/image-volume-shapes", "--for=jsonpath={.status.phase}=Succeeded",
                "--timeout=180s")  # fmt: skip
    listing = k8s.kubectl("logs", "image-volume-shapes").stdout
    print(listing)
    report["image_volume"] = listing.strip().splitlines()
    events = k8s.kubectl(
        "get", "events", "--field-selector", "involvedObject.name=image-volume-shapes",
        "-o", "jsonpath={range .items[*]}{.reason}{': '}{.message}{'\\n'}{end}",
    ).stdout  # fmt: skip
    report["pull_events"] = [ln for ln in events.splitlines() if "Successfully pulled" in ln]
    print("\n".join(report["pull_events"]))
    k8s.kubectl("delete", "pod", "image-volume-shapes", "--wait=false")
    if not os.environ.get("KEEP"):
        k8s.delete_cluster()

# %% [markdown]
# ## 6. Cold-start arithmetic
#
# Scale-from-zero time = container start + fetch weights + load into accelerator memory.

# %%
local_gbps = report["gguf_bytes"] * 8 / report["raw"]["pull_s"] / 1e9
print(f"\nlocal registry pull: {local_gbps:.1f} Gbit/s effective (loopback, no TLS)\n")
sizes = {
    "SmolLM2-135M Q4_K_M": report["gguf_bytes"],
    "Llama-3.1-8B Q4_K_M": cap.weight_bytes(cap.LLAMA31_8B.params, 4.85),
    "Llama-3.1-8B BF16": cap.weight_bytes(cap.LLAMA31_8B.params, 16),
    "Llama-3.1-70B BF16": cap.weight_bytes(cap.LLAMA31_70B.params, 16),
}
rows = []
print("| model | size | 1 Gbit/s | 10 Gbit/s | 25 Gbit/s | node cache |")
print("|---|---:|---:|---:|---:|---:|")
for name, size in sizes.items():
    t = [cap.cold_start_seconds(size, g, load_gbps=2.0, container_start_s=5)["total_s"]
         for g in (1, 10, 25)]  # fmt: skip
    cached = cap.cold_start_seconds(size, 10, 2.0, container_start_s=5, cached=True)["total_s"]
    rows.append({"model": name, "GB": round(size / 1e9, 2), "s": [round(x) for x in t],
                 "cached_s": round(cached)})  # fmt: skip
    print(f"| {name} | {size / 1e9:.1f} GB | {t[0]:,.0f} s | {t[1]:,.0f} s | {t[2]:,.0f} s "
          f"| {cached:,.0f} s |")  # fmt: skip
report["cold_start"] = rows

(OUT / "day112_oci.json").write_text(json.dumps(report, indent=2))
if not os.environ.get("KEEP"):
    k8s.stop_registry()
print(f"\nwrote {OUT / 'day112_oci.json'}")
