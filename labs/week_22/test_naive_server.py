import asyncio
import time

import httpx
import torch
from fastapi.testclient import TestClient
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from labs.week_22.bench_client import run_benchmark, summarize
from labs.week_22.naive_server import NaiveEngine, create_app
from labs.week_22.speculative import greedy_generate

MSGS = [{"role": "user", "content": "Say hi."}]


def _engine():
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=tok.eos_token_id,
    )
    return NaiveEngine(LlamaForCausalLM(cfg), tok)


def test_non_streaming_matches_greedy_reference():
    engine = _engine()
    client = TestClient(create_app(engine))
    r = client.post("/v1/chat/completions", json={"messages": MSGS, "max_tokens": 12})
    body = r.json()
    prompt = engine.tok.apply_chat_template(MSGS, add_generation_prompt=True, return_dict=False)
    ref, _ = greedy_generate(engine.model, prompt, 12, engine.tok.eos_token_id)
    ref = [t for t in ref if t != engine.tok.eos_token_id]
    assert body["choices"][0]["message"]["content"] == engine.tok.decode(
        ref, skip_special_tokens=True
    )
    assert body["usage"]["prompt_tokens"] == len(prompt)
    assert body["usage"]["completion_tokens"] == len(ref)


def test_streaming_works_with_the_benchmark_client_and_serialises_requests():
    engine = _engine()
    in_flight, peak, step = [0], [0], engine._step

    def counting_step(ids, cache):
        in_flight[0] += 1
        peak[0] = max(peak[0], in_flight[0])
        time.sleep(0.005)  # widen the window in which an overlap would be seen
        try:
            return step(ids, cache)
        finally:
            in_flight[0] -= 1

    engine._step = counting_step
    transport = httpx.ASGITransport(app=create_app(engine))
    results, wall = asyncio.run(
        run_benchmark("http://naive", [MSGS], 4, concurrency=4, max_tokens=8, transport=transport)
    )
    assert all(r.ok for r in results)
    assert all(r.output_tokens == 8 for r in results)  # random tiny model never says EOS
    assert peak[0] == 1  # four concurrent clients, but the model only ever ran one at a time
    assert summarize(results, wall)["errors"] == 0
