# %% [markdown]
# # Day 109 - Benchmarking LLM serving: TTFT, TPOT, throughput and goodput
#
# Point the async streaming client (labs/week_22/bench_client.py) at llama-server and sweep
# concurrency, once with a single slot (requests queue) and once with 8 slots (continuous
# batching). Then an open-loop Poisson run at increasing arrival rates, scored against SLOs.
#
# Needs Day 104's Q4_K_M GGUF. Run: uv run python labs/week_22/day_109_benchmarking.py
# (~3-5 minutes on CPU; QUICK=1 for fewer requests)

# %%
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from pathlib import Path

import httpx

from labs.week_21 import llamacpp as lc
from labs.week_21.llm_evals import TRIAGE_PATH, load_jsonl
from labs.week_22.bench_client import result_dicts, run_benchmark, summarize

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
NAME = os.environ.get("GGUF_NAME", "smollm2-135m-instruct")
GGUF = HERE.parent / "week_21" / "output" / f"{NAME}-Q4_K_M.gguf"
THREADS = int(os.environ.get("THREADS", min(4, os.cpu_count() or 1)))
QUICK = bool(os.environ.get("QUICK"))
N = 8 if QUICK else 24
MAX_TOKENS = 64
SLO = {"slo_ttft": 1.0, "slo_tpot": 0.100}  # seconds: first token within 1 s, then >= 10 tok/s
if not GGUF.exists():
    sys.exit(f"{GGUF} not found: run labs/week_21/day_104_llama_cpp.py first")

rows = load_jsonl(TRIAGE_PATH)
random.Random(0).shuffle(rows)
PROMPTS = [
    [
        {
            "role": "user",
            "content": f"Summarise this GitHub issue in two sentences.\n\n"
            f"Title: {r['title']}\nBody: {r['body']}",
        }
    ]
    for r in rows
]
# ignore_eos makes every request generate exactly MAX_TOKENS, so runs are comparable
EXTRA = {"temperature": 0, "ignore_eos": True}


def bench(base: str, concurrency: int, rate: float | None = None, n: int = N) -> dict:
    results, wall = asyncio.run(
        run_benchmark(
            base, PROMPTS, n, concurrency=concurrency, rate=rate, max_tokens=MAX_TOKENS, **EXTRA
        )
    )
    s = summarize(results, wall, **SLO)
    s["mean_prompt_tokens"] = round(sum(r.prompt_tokens for r in results) / len(results), 1)
    return {"summary": s, "requests": result_dicts(results)}


COLS = [
    ("concurrency", "conc"),
    ("rate", "rate"),
    ("req_per_s", "req/s"),
    ("output_tok_per_s", "out tok/s"),
    ("ttft_p50_ms", "TTFT p50 ms"),
    ("ttft_p99_ms", "TTFT p99 ms"),
    ("tpot_p50_ms", "TPOT p50 ms"),
    ("itl_p99_ms", "ITL p99 ms"),
    ("e2e_p50_ms", "E2E p50 ms"),
    ("slo_attainment", "SLO met"),
    ("goodput_req_per_s", "goodput req/s"),
]


def table(title: str, results: list[dict]) -> None:
    print(f"\n{title}\n| " + " | ".join(h for _, h in COLS) + " |")
    print("|" + "---:|" * len(COLS))
    for r in results:
        print("| " + " | ".join(str(r.get(k, "-")) for k, _ in COLS) + " |")


# %% [markdown]
# ## 1. Closed loop: concurrency sweep, 1 slot vs 8 slots

# %%
report: dict = {"slo": SLO, "max_tokens": MAX_TOKENS, "threads": THREADS}
for slots in (1, 8):
    sweep = []
    with lc.llama_server(GGUF, ctx=1024 * slots, parallel=slots, threads=THREADS) as base:
        bench(base, 1, n=2)  # warm-up
        for c in (1, 2, 4, 8):
            r = bench(base, c)
            sweep.append({"concurrency": c, **r["summary"]})
            report[f"slots{slots}_c{c}_requests"] = r["requests"]
        m = httpx.get(f"{base}/metrics").text
        report[f"slots{slots}_metrics"] = [
            ln for ln in m.splitlines() if ln.startswith("llamacpp:") and "total" in ln
        ]
    report[f"slots{slots}"] = sweep
    table(f"llama-server -np {slots} (closed loop, {N} requests per level)", sweep)

# %% [markdown]
# ## 2. Open loop: Poisson arrivals at increasing rates (8 slots), scored against the SLOs

# %%
with lc.llama_server(GGUF, ctx=8192, parallel=8, threads=THREADS) as base:
    bench(base, 1, n=2)
    peak = max(r["req_per_s"] for r in report["slots8"])
    open_loop = []
    for frac in (0.25, 0.5, 0.75, 1.0, 1.5):
        rate = round(frac * peak, 2)
        r = bench(base, concurrency=64, rate=rate)
        open_loop.append({"rate": rate, **r["summary"]})
report["open_loop"] = open_loop
table(
    f"Poisson arrivals, -np 8 (SLO: TTFT <= {SLO['slo_ttft']} s, TPOT <= "
    f"{1000 * SLO['slo_tpot']:.0f} ms)",
    open_loop,
)

(OUT / "day109_benchmark.json").write_text(json.dumps(report, indent=2))
print(f"\nraw per-request timings: {OUT / 'day109_benchmark.json'}")
