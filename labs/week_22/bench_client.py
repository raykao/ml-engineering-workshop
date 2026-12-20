"""An async streaming benchmark client for OpenAI-compatible LLM servers (Day 109).

Measures, per request:
- TTFT (time to first token): request sent -> first content token received. Dominated by
  queueing + prefill.
- ITL (inter-token latency): the gaps between consecutive streamed tokens.
- TPOT (time per output token): (end-to-end latency - TTFT) / (output tokens - 1), the
  average decode speed one user experiences.
- E2E latency: request sent -> last byte.

and, per run: request throughput, output-token throughput, and *goodput*: completed requests
per second that met every latency SLO (service-level objective).

Two load models:
- closed loop (``rate=None``): ``concurrency`` virtual users, each sends its next request as
  soon as the previous one finishes. Simple, but the server's slowness throttles the load.
- open loop (``rate=r``): requests arrive as a Poisson process at ``r`` per second whether or
  not earlier ones have finished (capped at ``concurrency`` in flight). Closer to real traffic.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field

import httpx


@dataclass
class RequestResult:
    ok: bool
    ttft: float = math.nan
    e2e: float = math.nan
    output_tokens: int = 0
    prompt_tokens: int = 0
    itls: list[float] = field(default_factory=list)
    error: str = ""

    @property
    def tpot(self) -> float:
        if self.output_tokens < 2:
            return math.nan
        return (self.e2e - self.ttft) / (self.output_tokens - 1)


async def stream_chat(
    client: httpx.AsyncClient,
    messages: list[dict],
    model: str = "model",
    max_tokens: int = 64,
    **extra,
) -> RequestResult:
    """One streaming /v1/chat/completions request, timed chunk by chunk."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    t0 = time.perf_counter()
    stamps: list[float] = []
    usage = None
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
            if resp.status_code != 200:
                await resp.aread()
                return RequestResult(ok=False, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue  # blank keep-alive lines between server-sent events
                data = line[len("data: ") :]
                if data.strip() == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if (choice.get("delta") or {}).get("content"):
                        stamps.append(time.perf_counter())
    except httpx.HTTPError as e:
        return RequestResult(ok=False, error=repr(e))
    t_end = time.perf_counter()
    if not stamps:
        return RequestResult(ok=False, error="no content tokens streamed")
    return RequestResult(
        ok=True,
        ttft=stamps[0] - t0,
        e2e=t_end - t0,
        # a chunk can carry more than one token, so prefer the server's own count
        output_tokens=usage["completion_tokens"] if usage else len(stamps),
        prompt_tokens=usage["prompt_tokens"] if usage else 0,
        itls=[b - a for a, b in itertools.pairwise(stamps)],
    )


async def run_benchmark(
    base_url: str,
    prompts: list[list[dict]],
    num_requests: int,
    concurrency: int = 1,
    rate: float | None = None,
    max_tokens: int = 64,
    model: str = "model",
    seed: int = 0,
    transport: httpx.AsyncBaseTransport | None = None,
    **extra,
) -> tuple[list[RequestResult], float]:
    """Send ``num_requests`` requests (cycling through ``prompts``); return results and wall time."""
    rng = random.Random(seed)
    sem = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        base_url=base_url, timeout=httpx.Timeout(300.0), limits=limits, transport=transport
    ) as client:

        async def one(i: int) -> None:
            async with sem:
                r = await stream_chat(client, prompts[i % len(prompts)], model, max_tokens, **extra)
                results.append(r)

        t0 = time.perf_counter()
        tasks = []
        for i in range(num_requests):
            if rate is not None and i > 0:
                await asyncio.sleep(rng.expovariate(rate))  # Poisson arrivals
            tasks.append(asyncio.create_task(one(i)))
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
    return results, wall


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    xs = sorted(v for v in values if not math.isnan(v))
    if not xs:
        return math.nan
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(
    results: list[RequestResult],
    wall: float,
    slo_ttft: float | None = None,
    slo_tpot: float | None = None,
) -> dict:
    ok = [r for r in results if r.ok]
    out = {
        "requests": len(results),
        "errors": len(results) - len(ok),
        "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 3),
        "output_tok_per_s": round(sum(r.output_tokens for r in ok) / wall, 1),
    }
    itls = [x for r in ok for x in r.itls]
    for name, vals in (
        ("ttft", [r.ttft for r in ok]),
        ("tpot", [r.tpot for r in ok]),
        ("itl", itls),
        ("e2e", [r.e2e for r in ok]),
    ):
        for q in (50, 90, 99):
            out[f"{name}_p{q}_ms"] = round(1000 * percentile(vals, q), 1)
    if slo_ttft is not None or slo_tpot is not None:
        good = [
            r
            for r in ok
            if (slo_ttft is None or r.ttft <= slo_ttft)
            and (slo_tpot is None or (math.isnan(r.tpot) or r.tpot <= slo_tpot))
        ]
        out["slo_attainment"] = round(len(good) / len(results), 3)
        out["goodput_req_per_s"] = round(len(good) / wall, 3)
    return out


def result_dicts(results: list[RequestResult]) -> list[dict]:
    return [{**asdict(r), "tpot": r.tpot} for r in results]
