# %% [markdown]
# # Day 114 - Model supply-chain security: pickle scanning, safetensors, model signing
#
# 1. Build a booby-trapped torch checkpoint (its payload only touches a marker file) and never
#    load it.
# 2. Scan it, and a benign checkpoint, with our 150-line scanner and with picklescan, modelscan
#    and fickling (run in throwaway environments with uvx).
# 3. Show `torch.load(weights_only=True)` refusing it.
# 4. Validate a real safetensors header.
# 5. Sign a model directory with OpenSSF model-signing (key-based: keyless Sigstore signing
#    needs an OIDC identity, which Week 24's GitHub Actions workflow provides), verify it, tamper
#    with it and watch verification fail.
# Run: uv run python labs/week_23/day_114_supply_chain.py   (~2 minutes; uvx downloads the tools)

# %%
from __future__ import annotations

import base64
import json
import os
import pickle
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import torch
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from huggingface_hub import snapshot_download

from labs.week_23 import supplychain as sc

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "supply"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
MARKER = OUT / "PWNED"  # exists only if something unpickled the trap
UVX = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")
TOOLS = {
    "picklescan": ["--from", "picklescan==1.0.5", "picklescan", "-p"],
    "modelscan": ["--from", "modelscan==0.8.8", "modelscan", "-p"],
    "fickling": ["--from", "fickling==0.1.13", "fickling", "--check-safety", "-p"],
}
SIGNING = ["--from", "model-signing==1.1.1", "--with", "certifi", "--with", "pyopenssl"]
report: dict = {}


def uvx(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [UVX, "--quiet", "--python", "3.12", *args], capture_output=True, text=True, check=False
    )


# %% [markdown]
# ## 1. A benign checkpoint and a booby-trapped one


# %%
class Trap:
    """Unpickling this calls os.system. pickle.dumps only records the call; it does not run it."""

    def __reduce__(self):
        return (os.system, (f"touch {MARKER}",))


FILES = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "training_args.bin"]  # fmt: skip
snap = Path(snapshot_download("HuggingFaceTB/SmolLM2-135M-Instruct", allow_patterns=FILES))
real = snap / "training_args.bin"  # a pickle that ships in the real model repo
benign = OUT / "benign.pt"
torch.save(torch.nn.Linear(4, 2).state_dict(), benign)
trapped = OUT / "trapped.pt"
torch.save({"weight": torch.zeros(2, 4), "_metadata": Trap()}, trapped)
raw = OUT / "trapped.pkl"
raw.write_bytes(pickle.dumps(Trap(), protocol=4))
print({p.name: p.stat().st_size for p in (benign, trapped, raw)})

# %% [markdown]
# ## 2. Scan without loading

# %%
report["ours"] = {}
for path in (benign, trapped, raw, real):
    for member, r in sc.scan_file(path).items():
        report["ours"][member] = {"verdict": r.verdict, "dangerous": r.dangerous,
                                  "globals": sorted(set(r.globals))}  # fmt: skip
        print(
            f"{member:28s} {r.verdict:10s} dangerous={r.dangerous} imports={sorted(set(r.globals))}"
        )


def inner_pickle(path: Path) -> Path:
    """fickling 0.1.13's CLI wants a raw pickle stream, so hand it the zip's data.pkl."""
    with zipfile.ZipFile(path) as zf:
        member = next(m for m in zf.namelist() if m.endswith("data.pkl"))
        dest = OUT / "extracted" / f"{path.stem}.data.pkl"
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(zf.read(member))
    return dest


report["tools"] = {}
for tool, args in TOOLS.items():
    for path in (benign, trapped, real):
        t0 = time.perf_counter()
        r = uvx(*args, str(inner_pickle(path) if tool == "fickling" else path))
        out = (r.stdout + r.stderr).strip()
        report["tools"][f"{tool}:{path.name}"] = {"exit": r.returncode, "output": out[-1500:]}
        print(f"\n### {tool} {path.name}: exit {r.returncode} ({time.perf_counter() - t0:.1f} s)")
        print(out[-900:])
assert not MARKER.exists(), "something executed the payload"

# %% [markdown]
# ## 3. The loader-side defence: weights_only=True (the default since PyTorch 2.6)

# %%
try:
    torch.load(trapped, weights_only=True)
    report["weights_only"] = "loaded (unexpected)"
except pickle.UnpicklingError as exc:
    report["weights_only"] = str(exc).splitlines()[0:6]
    print("torch.load(weights_only=True) refused:\n" + "\n".join(report["weights_only"]))
print("benign loads fine:", list(torch.load(benign, weights_only=True)))
assert not MARKER.exists()

# %% [markdown]
# ## 4. safetensors: a header you can read without trusting anything

# %%
st = snap / "model.safetensors"
t0 = time.perf_counter()
header = sc.read_safetensors_header(st)
report["safetensors"] = {
    "file_bytes": st.stat().st_size,
    "header_bytes": header["header_bytes"],
    "data_bytes": header["data_bytes"],
    "tensors": len(header["tensors"]),
    "dtypes": sorted({v["dtype"] for v in header["tensors"].values()}),
    "metadata": header["metadata"],
    "first": dict(list(header["tensors"].items())[:2]),
    "parse_ms": round(1000 * (time.perf_counter() - t0), 1),
}
print(report["safetensors"])

# %% [markdown]
# ## 5. Sign, verify, tamper (OpenSSF model-signing, elliptic-curve key)

# %%
model_dir = OUT / "model"
model_dir.mkdir()
for f in FILES[:-1]:
    src = (snap / f).resolve()
    if f == "model.safetensors":
        try:
            os.link(src, model_dir / f)  # no second copy; we never modify this file
        except OSError:
            shutil.copy2(src, model_dir / f)
    else:
        shutil.copy2(src, model_dir / f)

key = ec.generate_private_key(ec.SECP256R1())
(OUT / "signing-key.pem").write_bytes(
    key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
)
(OUT / "signing-key.pub").write_bytes(key.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))  # fmt: skip
sig = OUT / "model.sig"


def sign() -> subprocess.CompletedProcess:
    return uvx(*SIGNING, "model_signing", "sign", "key", str(model_dir),
               "--private_key", str(OUT / "signing-key.pem"), "--signature", str(sig))  # fmt: skip


def verify() -> subprocess.CompletedProcess:
    return uvx(*SIGNING, "model_signing", "verify", "key", str(model_dir),
               "--public_key", str(OUT / "signing-key.pub"), "--signature", str(sig))  # fmt: skip


t0 = time.perf_counter()
r = sign()
report["sign"] = {"exit": r.returncode, "s": round(time.perf_counter() - t0, 1),
                  "output": (r.stdout + r.stderr).strip()}  # fmt: skip
print("sign:", report["sign"])
assert r.returncode == 0, r.stderr

bundle = json.loads(sig.read_text())
envelope = bundle["dsseEnvelope"]
statement = json.loads(base64.b64decode(envelope["payload"]))
report["bundle"] = {
    "mediaType": bundle.get("mediaType"),
    "payloadType": envelope["payloadType"],
    "statement_type": statement["_type"],
    "predicateType": statement["predicateType"],
    "subject": statement["subject"],
    "resources": statement["predicate"].get("resources"),
    "serialization": statement["predicate"].get("serialization"),
}
print(json.dumps(report["bundle"], indent=1))

report["verify"] = {}
for case in ("untouched", "config.json edited", "extra file added"):
    if case == "config.json edited":
        cfg = model_dir / "config.json"
        cfg.write_text(cfg.read_text().replace('"rms_norm_eps": 1e-05', '"rms_norm_eps": 1e-04'))
    if case == "extra file added":
        shutil.copy2(snap / "config.json", model_dir / "config.json")  # restore the original
        (model_dir / "chat_template.jinja").write_text("{{ messages }}")
    t0 = time.perf_counter()
    r = verify()
    out = (r.stdout + r.stderr).strip()
    report["verify"][case] = {"exit": r.returncode, "s": round(time.perf_counter() - t0, 1),
                              "output": out[-600:]}  # fmt: skip
    print(f"\nverify ({case}): exit {r.returncode}\n{out[-600:]}")
assert report["verify"]["untouched"]["exit"] == 0
assert report["verify"]["config.json edited"]["exit"] != 0
assert report["verify"]["extra file added"]["exit"] != 0

# %% [markdown]
# ## 6. A plain SHA-256 manifest (what you would pin in a deployment)

# %%
(model_dir / "chat_template.jinja").unlink()
manifest = sc.sha256_manifest(model_dir)
(OUT / "model.sha256.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: v[:16] + "..." for k, v in manifest.items()}, indent=1))
print("verify_manifest:", sc.verify_manifest(model_dir, manifest) or "OK")

(HERE / "output" / "day114_supply_chain.json").write_text(json.dumps(report, indent=2, default=str))
assert not MARKER.exists()
print("\npayload never ran: no", MARKER.name, "file")
