# %% [markdown]
# # Day 120 - Demo day: throughput, cost, the write-up and an evidence check
#
# 1. measure the release's throughput on this machine at 1 and 4 concurrent requests;
# 2. turn it into a cost per million classifications on a small cloud VM;
# 3. generate WRITEUP.md from every report Days 116-119 left behind;
# 4. check the evidence list: every rubric claim must point at a file.
# Needs Days 116-119 output. Run: uv run python labs/week_24/day_120_demo_day.py  (~1 minute)

# %%
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from labs.week_21 import llamacpp
from labs.week_23 import capacity
from labs.week_24 import triage, writeup
from labs.week_24.issues_data import load_test_sets

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "capstone"
MODEL = OUT / "release" / "model.gguf"
if not MODEL.exists():
    sys.exit("run day_118_package.py first")
THREADS = int(os.environ.get("THREADS", "4"))  # roughly a 4-vCPU VM
tests = load_test_sets()
rows = tests["test_a"] + tests["test_b"]
# Azure retail price, Linux pay-as-you-go, East US 2 (prices.azure.com, retrieved 2026-12-20).
VM, PRICE, PRICE_DATE = "Standard_D4as_v5 (4 vCPU, 16 GiB)", 0.172, "2026-12-20"

# %% [markdown]
# ## 1. Throughput: how many issues per second can one server label?

# %%
sweep = {}
with llamacpp.llama_server(MODEL, ctx=4096, parallel=4, threads=THREADS,
                           extra=["--alias", "triage"],
                           log_path=OUT / "server-day120.log") as base:  # fmt: skip
    triage.predict_http(base, rows[:4])  # warm-up
    usage = [
        httpx.post(f"{base}/v1/chat/completions", timeout=60, json={
            "model": "triage", "messages": triage.messages(r), "temperature": 0, "max_tokens": 4,
        }).json()["usage"]
        for r in rows
    ]  # fmt: skip
    tokens = {
        k: sum(u[k] for u in usage) / len(usage) for k in ("prompt_tokens", "completion_tokens")
    }
    print(f"mean tokens per request: {tokens}")
    for conc in (1, 4):
        chunks = [rows[i::conc] for i in range(conc)] * 2  # every item twice
        t0 = time.perf_counter()
        with ThreadPoolExecutor(conc) as pool:
            results = list(pool.map(lambda c: triage.predict_http(base, c), chunks))
        wall = time.perf_counter() - t0
        n = sum(len(c) for c in chunks)
        lat = sorted(x for _, lats, _ in results for x in lats)
        sweep[conc] = {
            "requests": n,
            "wall_s": round(wall, 2),
            "rps": n / wall,
            "p50_ms": 1000 * lat[len(lat) // 2],
            "p95_ms": 1000 * lat[int(0.95 * (len(lat) - 1))],
            "errors": sum(e for _, _, e in results),
        }
        s = sweep[conc]
        print(f"concurrency {conc}: {s['rps']:5.1f} classifications/s  "
              f"p50 {s['p50_ms']:4.0f} ms  p95 {s['p95_ms']:4.0f} ms  errors {s['errors']}")  # fmt: skip

# %% [markdown]
# ## 2. Cost per million classifications
#
# A classification is a few dozen prompt tokens and a couple of output tokens (printed above),
# so cost per *request* is the useful unit, not cost per token. Plan at 70% of measured capacity (headroom for bursts).

# %%
best = max(sweep.values(), key=lambda s: s["rps"])
assumed = 0.7 * best["rps"]
cost = capacity.cost_per_million_tokens(PRICE, assumed)  # same maths, requests instead of tokens
throughput = {
    "setup": f"llama-server, {THREADS} threads, 4 slots, this laptop's CPU",
    "mean_tokens_per_request": tokens,
    "sweep": sweep,
    "vm": VM,
    "price_per_hour": PRICE,
    "price_date": PRICE_DATE,
    "assumed_rps": assumed,
    "cost_per_million": cost,
    "replicas_for_50_rps": capacity.replicas_needed(50, best["rps"]),
}
print(f"{VM} at ${PRICE}/h, planning at {assumed:.1f}/s: ${cost:.2f} per million classifications")
print(f"replicas for a 50 issues/s peak: {throughput['replicas_for_50_rps']}")
(OUT / "throughput.json").write_text(json.dumps(throughput, indent=2))

# %% [markdown]
# ## 3. The write-up and the evidence check

# %%
checklist = writeup.evidence(OUT)
text = writeup.render(writeup.collect(OUT), checklist)
(OUT / "WRITEUP.md").write_text(text)
print(text)
missing = [item for item, ok in checklist if not ok]
print(f"evidence: {len(checklist) - len(missing)}/{len(checklist)} present")
assert not missing, f"missing evidence: {missing}"
