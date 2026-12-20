# %% [markdown]
# # Day 110 - Week project: serve one model three ways and benchmark them
#
# The same SmolLM2-135M-Instruct, behind three OpenAI-compatible servers, measured by the same
# streaming client (labs/week_22/bench_client.py) on the same prompts:
#
# 1. **naive**  - transformers FP32 + FastAPI, one request at a time (labs/week_22/naive_server.py)
# 2. **llama-server** - the Day 104 Q4_K_M GGUF, 4 slots, continuous batching
# 3. **Ollama** - the same GGUF from a Modelfile, OLLAMA_NUM_PARALLEL=4 (needs Docker)
#
# Every server gets the same CPU thread budget. Results go to output/day110_report.json and
# a Markdown table you can paste into your write-up.
# Run: uv run python labs/week_22/day_110_serve_three_ways.py   (~5-10 minutes on CPU)
# SKIP_OLLAMA=1 skips Ollama; MODEL_ID / GGUF_NAME substitute your Month 5 fine-tune.

# %%
from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import psutil

from labs.week_21 import llamacpp as lc
from labs.week_21.llm_evals import TRIAGE_PATH, load_jsonl
from labs.week_22.bench_client import run_benchmark, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
MODEL_ID = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-135M-Instruct")
NAME = os.environ.get("GGUF_NAME", "smollm2-135m-instruct")
GGUF = HERE.parent / "week_21" / "output" / f"{NAME}-Q4_K_M.gguf"
THREADS = int(os.environ.get("THREADS", min(4, os.cpu_count() or 1)))
OLLAMA_IMAGE = os.environ.get("OLLAMA_IMAGE", "ollama/ollama:0.40.25")
CONTAINER = "mlw-m06-ollama-bench"
N = 8 if os.environ.get("QUICK") else 16
MAX_TOKENS = 64
LEVELS = (1, 4)
SLO = {"slo_ttft": 1.0, "slo_tpot": 0.100}
if not GGUF.exists():
    sys.exit(f"{GGUF} not found: run labs/week_21/day_104_llama_cpp.py first")

rows = load_jsonl(TRIAGE_PATH)
random.Random(0).shuffle(rows)
PROMPTS = [
    [
        {
            "role": "user",
            "content": "Summarise this GitHub issue in two sentences.\n\n"
            f"Title: {r['title']}\nBody: {r['body']}",
        }
    ]
    for r in rows
]


def wait_ready(url: str, timeout: float = 300) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(url)


def rss_mib(pid: int) -> float:
    p = psutil.Process(pid)
    return round(sum(c.memory_info().rss for c in [p, *p.children(recursive=True)]) / 2**20)


def sweep(base: str, model: str) -> list[dict]:
    asyncio.run(run_benchmark(base, PROMPTS, 2, concurrency=1, max_tokens=8, model=model))
    out = []
    for c in LEVELS:
        results, wall = asyncio.run(
            run_benchmark(
                base, PROMPTS, N, concurrency=c, max_tokens=MAX_TOKENS, model=model, temperature=0
            )
        )
        s = summarize(results, wall, **SLO)
        s["mean_output_tokens"] = round(sum(r.output_tokens for r in results) / len(results), 1)
        out.append({"concurrency": c, **s})
        print(f"  c={c}: {json.dumps(s)}")
    return out


@contextmanager
def naive_server():
    port = lc.free_port(18600, 18699)
    env = {**os.environ, "MODEL_ID": MODEL_ID, "THREADS": str(THREADS), "MODEL_NAME": "naive"}
    log = open(OUT / "day110_naive.log", "w")  # noqa: SIM115 - closed in finally
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "labs.week_22.naive_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    try:
        wait_ready(f"http://127.0.0.1:{port}/health")
        yield f"http://127.0.0.1:{port}", proc.pid
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


@contextmanager
def ollama_server():
    port = lc.free_port(18650, 18699)
    (OUT / "Modelfile.bench").write_text(
        f'FROM /models/{GGUF.name}\nTEMPLATE """{{{{- range .Messages }}}}<|im_start|>'
        f"{{{{ .Role }}}}\n{{{{ .Content }}}}<|im_end|>\n{{{{ end }}}}<|im_start|>assistant\n"
        f'"""\nSYSTEM """You are a helpful AI assistant named SmolLM, trained by Hugging Face"""\n'
        'PARAMETER stop "<|im_end|>"\nPARAMETER num_ctx 4096\n'
        f"PARAMETER num_thread {THREADS}\n"
    )
    docker("rm", "-f", CONTAINER, check=False)
    docker(
        "run", "-d", "--name", CONTAINER, "-p", f"127.0.0.1:{port}:11434",
        "-e", "OLLAMA_NUM_PARALLEL=4", "-e", "OLLAMA_KEEP_ALIVE=30m",
        "-v", f"{GGUF.parent}:/models:ro",
        "-v", f"{OUT / 'Modelfile.bench'}:/Modelfile:ro",
        OLLAMA_IMAGE,
    )  # fmt: skip
    try:
        base = f"http://127.0.0.1:{port}"
        wait_ready(f"{base}/api/version", 60)
        docker("exec", CONTAINER, "ollama", "create", "smollm2-q4km", "-f", "/Modelfile")
        yield base
    finally:
        docker("rm", "-f", CONTAINER, check=False)


# %% [markdown]
# ## Run the three servers one after another (never at the same time: they share the CPU)

# %%
report: dict = {"threads": THREADS, "n": N, "max_tokens": MAX_TOKENS, "slo": SLO, "servers": {}}

print(f"1/3 naive transformers server ({MODEL_ID}, FP32, one request at a time)")
with naive_server() as (base, pid):
    results = sweep(base, "naive")
    report["servers"]["naive (transformers FP32)"] = {"sweep": results, "rss_mib": rss_mib(pid)}

print(f"2/3 llama-server ({GGUF.name}, -np 4)")
with lc.llama_server(GGUF, ctx=4096, parallel=4, threads=THREADS, extra=["-a", "q4"]) as base:
    results = sweep(base, "q4")
    port = base.rsplit(":", 1)[1]
    pid = next(
        p.pid
        for p in psutil.process_iter(["name", "cmdline"])
        if p.info["name"] == "llama-server" and port in (p.info["cmdline"] or [])
    )
    report["servers"]["llama-server Q4_K_M"] = {"sweep": results, "rss_mib": rss_mib(pid)}

if os.environ.get("SKIP_OLLAMA") or not shutil.which("docker"):
    print("3/3 Ollama skipped")
else:
    print("3/3 Ollama (same GGUF, OLLAMA_NUM_PARALLEL=4)")
    with ollama_server() as base:
        results = sweep(base, "smollm2-q4km")
        mem = docker("stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER).stdout
        report["servers"]["Ollama Q4_K_M"] = {"sweep": results, "container_mem": mem.strip()}

# %% [markdown]
# ## The comparison table

# %%
lines = [
    "| server | conc | req/s | out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | SLO met | memory |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---|",
]
for name, r in report["servers"].items():
    mem = f"{r['rss_mib']} MiB RSS" if "rss_mib" in r else r["container_mem"].split(" / ")[0]
    for s in r["sweep"]:
        lines.append(
            f"| {name} | {s['concurrency']} | {s['req_per_s']} | {s['output_tok_per_s']} | "
            f"{s['ttft_p50_ms']} | {s['ttft_p99_ms']} | {s['tpot_p50_ms']} | "
            f"{s['slo_attainment']} | {mem} |"
        )
table = "\n".join(lines)
print("\n" + table)
(OUT / "day110_table.md").write_text(table + "\n")
(OUT / "day110_report.json").write_text(json.dumps(report, indent=2))
