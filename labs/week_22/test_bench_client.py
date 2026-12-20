import asyncio
import json
import math

import httpx
import pytest

from labs.week_22.bench_client import (
    RequestResult,
    percentile,
    run_benchmark,
    summarize,
)

PREFILL_S, TOKEN_S, N_TOKENS = 0.05, 0.01, 6


def _fake_server(in_flight: list[int]):
    """A mock OpenAI-compatible streaming endpoint with a fixed prefill and per-token delay."""

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True

        async def sse():
            in_flight[0] += 1
            in_flight[1] = max(in_flight[1], in_flight[0])
            await asyncio.sleep(PREFILL_S)
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            for i in range(N_TOKENS):
                if i:
                    await asyncio.sleep(TOKEN_S)
                yield f'data: {{"choices":[{{"delta":{{"content":"t{i}"}}}}]}}\n\n'.encode()
            usage = {"prompt_tokens": 9, "completion_tokens": N_TOKENS}
            yield f'data: {{"choices":[],"usage":{json.dumps(usage)}}}\n\n'.encode()
            in_flight[0] -= 1  # the client stops reading at [DONE], so count down before it
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, content=sse(), headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


def test_streaming_timings_against_mock_server():
    in_flight = [0, 0]
    results, wall = asyncio.run(
        run_benchmark(
            "http://mock",
            [[{"role": "user", "content": "hi"}]],
            num_requests=8,
            concurrency=4,
            transport=_fake_server(in_flight),
        )
    )
    assert all(r.ok for r in results) and len(results) == 8
    assert in_flight[1] == 4  # concurrency limit respected
    r = results[0]
    assert r.output_tokens == N_TOKENS and r.prompt_tokens == 9 and len(r.itls) == N_TOKENS - 1
    assert PREFILL_S * 0.9 <= r.ttft < PREFILL_S + 0.05
    assert TOKEN_S * 0.9 <= r.tpot < TOKEN_S + 0.02
    s = summarize(results, wall, slo_ttft=1.0, slo_tpot=1.0)
    assert s["errors"] == 0 and s["slo_attainment"] == 1.0
    assert s["output_tok_per_s"] == pytest.approx(8 * N_TOKENS / wall, rel=0.01)


def test_http_errors_are_counted_not_raised():
    transport = httpx.MockTransport(lambda req: httpx.Response(503, text="overloaded"))
    results, wall = asyncio.run(
        run_benchmark("http://mock", [[{"role": "user", "content": "x"}]], 3, transport=transport)
    )
    assert [r.ok for r in results] == [False] * 3 and "503" in results[0].error
    assert summarize(results, wall)["errors"] == 3


def test_percentile_matches_numpy_definition():
    xs = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert percentile(xs, 50) == 3.0
    assert percentile(xs, 90) == pytest.approx(7.6)
    assert math.isnan(percentile([], 50))


def test_goodput_counts_only_requests_meeting_every_slo():
    rs = [
        RequestResult(ok=True, ttft=0.1, e2e=1.1, output_tokens=11),  # tpot 0.1
        RequestResult(ok=True, ttft=0.9, e2e=1.9, output_tokens=11),  # misses TTFT SLO
        RequestResult(ok=True, ttft=0.1, e2e=3.1, output_tokens=11),  # tpot 0.3 misses TPOT SLO
        RequestResult(ok=False, error="boom"),
    ]
    s = summarize(rs, wall=2.0, slo_ttft=0.5, slo_tpot=0.2)
    assert s["slo_attainment"] == 0.25
    assert s["goodput_req_per_s"] == 0.5
    assert s["req_per_s"] == 1.5
