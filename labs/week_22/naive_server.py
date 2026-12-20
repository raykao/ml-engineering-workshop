"""The server you'd write yourself: Hugging Face transformers behind FastAPI (Day 110).

It speaks enough of the OpenAI chat-completions API (including SSE streaming and usage) for the
benchmark client, and it is deliberately naive: one request at a time behind a lock, so
concurrent users queue. That is the baseline that continuous batching servers improve on.

Run: MODEL_ID=HuggingFaceTB/SmolLM2-135M-Instruct uv run uvicorn labs.week_22.naive_server:app \
        --host 127.0.0.1 --port 18690
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


class ChatRequest(BaseModel):
    model: str = "naive"
    messages: list[dict]
    max_tokens: int = 128
    stream: bool = False
    stream_options: dict | None = None
    temperature: float = 0.0  # accepted for compatibility; decoding is always greedy


class NaiveEngine:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model.eval(), tokenizer
        self.lock = asyncio.Lock()  # the "naive" part: no batching, requests queue here

    def _step(self, ids: list[int], cache: DynamicCache) -> int:
        start = cache.get_seq_length()
        with torch.inference_mode():
            logits = self.model(input_ids=torch.tensor([ids[start:]]), cache=cache).logits
        return int(logits[0, -1].argmax())

    async def generate(self, messages: list[dict], max_tokens: int):
        """Async generator of (text_delta, prompt_tokens, completion_tokens, finish_reason)."""
        async with self.lock:
            prompt = self.tok.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False
            )
            ids, cache, out, text = list(prompt), DynamicCache(), [], ""
            finish = "length"
            for _ in range(max_tokens):
                tok = await asyncio.to_thread(self._step, ids, cache)
                if tok == self.tok.eos_token_id:
                    finish = "stop"
                    break
                ids.append(tok)
                out.append(tok)
                new_text = self.tok.decode(out, skip_special_tokens=True)
                delta, text = new_text[len(text) :], new_text
                yield delta, len(prompt), len(out), None
            yield "", len(prompt), len(out), finish


def create_app(engine: NaiveEngine, model_name: str = "naive") -> FastAPI:
    app = FastAPI(title="naive transformers server")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())

        def chunk(delta: dict, finish=None, usage=None) -> str:
            body = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage:
                body["usage"] = usage
            return f"data: {json.dumps(body)}\n\n"

        if req.stream:

            async def events():
                yield chunk({"role": "assistant"})
                usage = None
                async for delta, p, c, finish in engine.generate(req.messages, req.max_tokens):
                    if delta:
                        yield chunk({"content": delta})
                    if finish:
                        yield chunk({}, finish)
                        usage = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
                if usage and (req.stream_options or {}).get("include_usage"):
                    yield chunk({}, usage=usage)
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        text, p, c, finish = "", 0, 0, "length"
        async for delta, p, c, f in engine.generate(req.messages, req.max_tokens):
            text += delta
            finish = f or finish
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
        }

    return app


def _app_from_env() -> FastAPI:
    model_id = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-135M-Instruct")
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    return create_app(NaiveEngine(model, tok), os.environ.get("MODEL_NAME", "naive"))


def __getattr__(name: str):
    # `uvicorn labs.week_22.naive_server:app` loads the model lazily, so importing this
    # module (e.g. in tests) doesn't.
    if name == "app":
        return _app_from_env()
    raise AttributeError(name)
