"""Structured output helpers for Day 88: JSON validation, constrained choice decoding, tool calls,
and last-token features for a classification head.
"""

from __future__ import annotations

import json
import re
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, ValidationError

from labs.week_17.dataprep import to_messages
from labs.week_17.issues import LABELS, PRIORITIES


class TriageJSON(BaseModel):
    """The contract downstream automation relies on: exactly these two fields, these values."""

    model_config = ConfigDict(extra="forbid")
    label: Literal["bug", "feature", "docs", "question"]
    priority: Literal["p0", "p1", "p2"]


def parse_triage_json(text: str) -> tuple[TriageJSON | None, str]:
    """Returns (parsed object, status) where status is ok / invalid_json / schema_error."""
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return None, "invalid_json"
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "invalid_json"
    try:
        return TriageJSON.model_validate(payload), "ok"
    except ValidationError:
        return None, "schema_error"


@torch.no_grad()
def choose(tok, model, prefix: str, options: list[str]) -> tuple[str, np.ndarray]:
    """Constrained decoding for a choice slot: score every allowed continuation, pick the best.

    Each option is scored by the sum of its token log-probabilities after ``prefix``, so
    multi-token options (like "p0" = "p" + "0") work. The model cannot produce anything else.
    """
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    seqs = [tok(prefix + o, add_special_tokens=False)["input_ids"] for o in options]
    if any(s[: len(p_ids)] != p_ids for s in seqs):
        raise ValueError("an option merges with the prefix's last token; end the prefix earlier")
    width = max(map(len, seqs))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs])        # right-pad
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
    logps = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
    scores = []
    for i, s in enumerate(seqs):
        positions = range(len(p_ids) - 1, len(s) - 1)
        scores.append(sum(float(logps[i, t, s[t + 1]]) for t in positions))
    scores = np.array(scores)
    return options[int(scores.argmax())], scores


def constrained_triage(tok, model, row: dict) -> TriageJSON:
    """Fill the JSON skeleton slot by slot; the output is valid by construction."""
    prompt = tok.apply_chat_template(to_messages(row, "json", with_answer=False), tokenize=False,
                                     add_generation_prompt=True)
    label, _ = choose(tok, model, prompt + '{"label": "', LABELS)
    priority, _ = choose(tok, model, prompt + f'{{"label": "{label}", "priority": "', PRIORITIES)
    return TriageJSON(label=label, priority=priority)


TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)


def parse_tool_calls(text: str, tools: dict[str, dict]) -> list[dict]:
    """Extract Hermes/Qwen-style tool calls and check them against the declared JSON schemas.

    Returns one dict per call with ``name``, ``arguments`` and ``errors`` (empty when valid).
    """
    calls = []
    for raw in TOOL_CALL.findall(text):
        try:
            call = json.loads(raw)
        except json.JSONDecodeError:
            calls.append({"name": None, "arguments": None, "errors": ["invalid JSON"]})
            continue
        name, args, errors = call.get("name"), call.get("arguments", {}), []
        schema = tools.get(name, {}).get("function", {}).get("parameters")
        if schema is None:
            errors.append(f"unknown tool {name!r}")
        else:
            missing = [k for k in schema.get("required", []) if k not in args]
            extra = [k for k in args if k not in schema.get("properties", {})]
            errors += [f"missing argument {k!r}" for k in missing]
            errors += [f"unexpected argument {k!r}" for k in extra]
            types = {"integer": int, "string": str, "array": list, "boolean": bool, "object": dict}
            for k, v in args.items():
                want = schema.get("properties", {}).get(k, {}).get("type")
                if want in types and not isinstance(v, types[want]):
                    errors.append(f"argument {k!r} should be {want}")
        calls.append({"name": name, "arguments": args, "errors": errors})
    return calls


@torch.no_grad()
def last_token_features(tok, model, prompts: list[str], batch_size: int = 16) -> np.ndarray:
    """Final-layer hidden state at the last prompt token: what a classification head reads."""
    order = np.argsort([len(p) for p in prompts])
    out = None
    for i in range(0, len(prompts), batch_size):
        idx = order[i: i + batch_size]
        enc = tok([prompts[k] for k in idx], return_tensors="pt", padding=True, padding_side="left")
        h = model(**enc, output_hidden_states=True).hidden_states[-1][:, -1, :].float().numpy()
        if out is None:
            out = np.zeros((len(prompts), h.shape[1]), dtype=np.float32)
        out[idx] = h
    return out
