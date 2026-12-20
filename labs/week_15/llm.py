"""Helpers for working with Hugging Face models on CPU (Days 71-75).

Everything here was checked against transformers 5.24 and huggingface_hub 1.33.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


def load(model_id: str = MODEL_ID, dtype: torch.dtype | str = torch.float32):
    """Tokenizer + causal LM in eval mode.

    transformers 5 loads weights in the checkpoint's own dtype by default (``dtype="auto"``);
    SmolLM2 is stored in bfloat16. We default to float32 because most laptop CPUs have no fast
    bfloat16 matrix multiply, and so numbers are reproducible.
    """
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).eval()
    return tok, model


def chat_inputs(tok, messages: list[dict], add_generation_prompt: bool = True) -> dict:
    """Render a conversation with the model's chat template and tokenize it.

    In transformers 5, ``apply_chat_template`` tokenizes by default and returns a BatchEncoding
    (input_ids + attention_mask), not a bare list of ids as in 4.x.
    """
    return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                   return_tensors="pt", return_dict=True)


@torch.no_grad()
def chat(model, tok, messages: list[dict], max_new_tokens: int = 64, **gen_kwargs) -> str:
    enc = chat_inputs(tok, messages)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, **gen_kwargs)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def greedy_by_hand(model, input_ids: torch.Tensor, max_new_tokens: int,
                   eos_token_id: int | None = None) -> torch.Tensor:
    """What ``generate(do_sample=False)`` does, written out: prefill once, then decode one
    token at a time, feeding back only the new token and the cache."""
    out = model(input_ids=input_ids, use_cache=True)
    cache, ids = out.cache, input_ids
    for _ in range(max_new_tokens):
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if eos_token_id is not None and nxt.item() == eos_token_id:
            break
        out = model(input_ids=nxt, cache=cache, use_cache=True)
        cache = out.cache
    return ids


@dataclass
class Timing:
    prompt_tokens: int
    new_tokens: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.new_tokens / self.seconds


@torch.no_grad()
def timed_generate(model, input_ids: torch.Tensor, new_tokens: int, **kwargs) -> Timing:
    """Generate exactly ``new_tokens`` tokens (no early stop) and time it."""
    t0 = time.perf_counter()
    model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                   max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False, **kwargs)
    return Timing(input_ids.shape[1], new_tokens, time.perf_counter() - t0)


def count_params(model: torch.nn.Module) -> int:
    """Unique parameters (tied weights counted once)."""
    return sum(p.numel() for p in model.parameters())


def moe_param_counts(model: PreTrainedModel, num_experts: int, experts_per_token: int) -> dict:
    """Total vs active parameters of a mixture-of-experts model.

    Expert weights are stacked with a leading dimension of ``num_experts`` (as in transformers'
    gpt-oss and Qwen3-MoE implementations). Per token only ``experts_per_token`` of them run, so
    a fraction (1 - k/E) of every expert tensor is inactive. Vendors usually also exclude the input
    embedding from "active" (a lookup, not a matrix multiply) but keep the output projection.
    """
    total = count_params(model)
    expert = sum(p.numel() for n, p in model.named_parameters()
                 if ".experts." in n and p.shape[0] == num_experts)
    inactive = expert * (num_experts - experts_per_token) // num_experts
    embed = model.get_input_embeddings().weight.numel()
    return {"total": total, "expert": expert, "active": total - inactive,
            "active_excl_embedding": total - inactive - embed}


def hub_metadata(repo_ids: list[str]) -> list[dict]:
    """Licence, creation date, size and architecture straight from the Hub API (no download)."""
    from huggingface_hub import HfApi

    api, rows = HfApi(), []
    for rid in repo_ids:
        info = api.model_info(rid, expand=["createdAt", "cardData", "safetensors", "gated", "config"])
        card = info.card_data.to_dict() if info.card_data else {}
        rows.append({
            "repo": rid,
            "created": str(info.created_at)[:10],
            "license": card.get("license_name") or card.get("license"),
            "params": info.safetensors.total if info.safetensors else None,
            "gated": info.gated,
            "model_type": (info.config or {}).get("model_type"),
        })
    return rows
