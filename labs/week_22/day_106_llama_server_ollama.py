# %% [markdown]
# # Day 106 - llama-server and Ollama: two OpenAI-compatible servers for one GGUF
#
# 1. Start llama-server (llama.cpp's HTTP server) on 127.0.0.1 with the Q4_K_M file from
#    Day 104 and talk to it with the official `openai` Python client: list models, chat,
#    stream, constrain output with a JSON schema, read the Prometheus /metrics and /slots.
# 2. Run the same GGUF in Ollama (the ollama/ollama container), built from a Modelfile,
#    and call Ollama's own OpenAI-compatible endpoint with the same client code.
#
# Needs Day 104's output (labs/week_21/output/*-Q4_K_M.gguf) and, for part 2, Docker.
# Run: uv run python labs/week_22/day_106_llama_server_ollama.py   (~1-2 minutes)
# SKIP_OLLAMA=1 skips part 2.

# %%
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import jsonschema
from openai import OpenAI

from labs.week_21 import llamacpp as lc

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
NAME = os.environ.get("GGUF_NAME", "smollm2-135m-instruct")
GGUF = HERE.parent / "week_21" / "output" / f"{NAME}-Q4_K_M.gguf"
THREADS = int(os.environ.get("THREADS", min(4, os.cpu_count() or 1)))
OLLAMA_IMAGE = os.environ.get("OLLAMA_IMAGE", "ollama/ollama:0.40.25")
CONTAINER = "mlw-m06-ollama"
if not GGUF.exists():
    sys.exit(f"{GGUF} not found: run labs/week_21/day_104_llama_cpp.py first")

QUESTION = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["bug", "feature", "question", "docs"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["label", "confidence"],
    "additionalProperties": False,
}
ISSUE = (
    "Classify this GitHub issue. Reply with JSON.\n\n"
    "Title: App crashes when I click Save\nBody: Stack trace attached, started in v2.3."
)


def exercise(client: OpenAI, model: str) -> dict:
    """The same client code works against any OpenAI-compatible server."""
    report: dict = {"models": [m.id for m in client.models.list().data]}

    t0 = time.perf_counter()
    r = client.chat.completions.create(model=model, messages=QUESTION, temperature=0, max_tokens=40)
    report["chat"] = {
        "text": r.choices[0].message.content,
        "finish_reason": r.choices[0].finish_reason,
        "usage": r.usage.model_dump(include={"prompt_tokens", "completion_tokens"}),
        "seconds": round(time.perf_counter() - t0, 3),
    }

    t0 = time.perf_counter()
    first, pieces = None, []
    stream = client.chat.completions.create(
        model=model, messages=QUESTION, temperature=0, max_tokens=40, stream=True
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            first = first or time.perf_counter() - t0
            pieces.append(chunk.choices[0].delta.content)
    report["stream"] = {
        "chunks": len(pieces),
        "ttft_ms": round(1000 * first, 1),
        "total_ms": round(1000 * (time.perf_counter() - t0), 1),
        "same_text_as_non_streaming": "".join(pieces) == report["chat"]["text"],
    }

    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": ISSUE}],
        temperature=0,
        max_tokens=60,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "triage", "schema": SCHEMA, "strict": True},
        },
    )
    text = r.choices[0].message.content
    # The schema becomes a grammar that constrains *structure*. Always validate anyway:
    # not every JSON-schema keyword is enforced by every server's grammar converter.
    try:
        parsed = json.loads(text)
        jsonschema.validate(parsed, SCHEMA)
        valid, error = True, None
    except (json.JSONDecodeError, jsonschema.ValidationError) as e:
        parsed = parsed if "parsed" in locals() else None
        valid, error = False, str(e).splitlines()[0]
    report["json_schema"] = {"raw": text, "parsed": parsed, "valid": valid, "error": error}
    return report


# %% [markdown]
# ## 1. llama-server
#
# `--alias` sets the model id clients send; `-np 4` = four parallel slots sharing one KV
# cache with continuous batching (on by default); `--metrics` enables Prometheus /metrics.

# %%
with lc.llama_server(
    GGUF,
    ctx=4096,
    parallel=4,
    threads=THREADS,
    extra=["--alias", "smollm2-q4km"],
    log_path=OUT / "day106_llama_server.log",
) as base:
    print(f"llama-server {lc.version()} on {base}")
    client = OpenAI(base_url=f"{base}/v1", api_key="not-needed-locally")
    server_report = exercise(client, "smollm2-q4km")
    print(json.dumps(server_report, indent=2))

    props = httpx.get(f"{base}/props").json()
    print("\n/props:", {k: props.get(k) for k in ("total_slots", "build_info")})
    print("chat template starts:", repr(props.get("chat_template", "")[:60]))
    slots = httpx.get(f"{base}/slots").json()
    print(f"/slots: {len(slots)} slots, n_ctx per slot = {slots[0].get('n_ctx')}")
    metrics = httpx.get(f"{base}/metrics").text
    print("\n/metrics (excerpt):")
    for line in metrics.splitlines():
        if line.startswith("llamacpp:") and any(
            k in line
            for k in ("prompt_tokens_total", "tokens_predicted_total", "requests_processing")
        ):
            print("  " + line)
        if line.startswith(("llamacpp:kv_cache", "llamacpp:n_decode")):
            print("  " + line)

# %% [markdown]
# ## 2. Ollama, from a Modelfile
#
# The Modelfile says: start FROM this GGUF, render chats with this (Go) TEMPLATE, stop at
# `<|im_end|>`, and use these default PARAMETERs. `ollama create` copies the GGUF into
# Ollama's content-addressed blob store and writes a manifest.
# The SYSTEM prompt arrives inside .Messages (role "system"), so the template must not also
# render .System, or the system prompt appears twice. Check `usage.prompt_tokens`: it should
# equal llama-server's count for the same conversation (42 tokens here).

# %%
MODELFILE = f'''FROM /models/{GGUF.name}
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
SYSTEM """You are a helpful AI assistant named SmolLM, trained by Hugging Face"""
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0
PARAMETER num_ctx 4096
'''


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


ollama_report = None
if os.environ.get("SKIP_OLLAMA") or not shutil.which("docker"):
    print("\nOllama part skipped (SKIP_OLLAMA set or docker not found)")
else:
    (OUT / "Modelfile").write_text(MODELFILE)
    print("\nModelfile:\n" + MODELFILE)
    port = lc.free_port(18650, 18699)
    docker("rm", "-f", CONTAINER, check=False)
    docker(
        "run", "-d", "--name", CONTAINER,
        "-p", f"127.0.0.1:{port}:11434",
        "-v", f"{GGUF.parent}:/models:ro",
        "-v", f"{OUT / 'Modelfile'}:/Modelfile:ro",
        "-e", f"OLLAMA_NUM_THREADS={THREADS}",
        OLLAMA_IMAGE,
    )  # fmt: skip
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                print("ollama version:", httpx.get(f"{base}/api/version").json()["version"])
                break
            except httpx.HTTPError:
                time.sleep(1)
        t0 = time.perf_counter()
        created = docker("exec", CONTAINER, "ollama", "create", "smollm2-q4km", "-f", "/Modelfile")
        print(
            f"ollama create: {time.perf_counter() - t0:.1f} s, success={'success' in created.stderr}"
        )
        print(docker("exec", CONTAINER, "ollama", "list").stdout)
        client = OpenAI(base_url=f"{base}/v1", api_key="ollama")
        ollama_report = exercise(client, "smollm2-q4km")
        print(json.dumps(ollama_report, indent=2))
        ps = httpx.get(f"{base}/api/ps").json()
        for m in ps.get("models", []):
            print(
                f"/api/ps: {m['name']} size={m['size'] / 2**20:.0f} MiB ctx={m.get('context_length')}"
            )
    finally:
        docker("rm", "-f", CONTAINER, check=False)

(OUT / "day106_report.json").write_text(
    json.dumps({"llama_server": server_report, "ollama": ollama_report}, indent=2)
)
