"""The capstone model contract: prompt, prediction paths and a small LoRA trainer.

One prompt (``SYSTEM_PROMPT`` + ``messages``) is used for training, offline evals and the
deployed server, because a fine-tuned model is only as good as the match between the prompt
it was trained on and the prompt it is served with.

Three prediction paths, from most to least controlled:
- ``predict_logits``: argmax over the four label-token logits (what the offline gate scores);
- ``predict_generate``: free greedy generation, then exact-match parsing (format compliance);
- ``predict_http``: the same free generation through any OpenAI-compatible server.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import torch

from labs.week_21.llm_evals import LABELS

SYSTEM_PROMPT = "Triage the GitHub issue. Reply with one label: bug, feature, question or docs."


def messages(row: dict, system_prompt: str = SYSTEM_PROMPT) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Title: {row['title']}\nBody: {row['body']}"},
    ]


def parse_label(text: str) -> str | None:
    """Exact label after stripping whitespace and a trailing full stop; anything else is None."""
    cleaned = text.strip().rstrip(".").strip().lower()
    return cleaned if cleaned in LABELS else None


def label_token_ids(tok) -> list[int]:
    ids = [tok(label, add_special_tokens=False).input_ids for label in LABELS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("labels must be single tokens for logit scoring")
    return [i[0] for i in ids]


def _prompts(tok, rows: list[dict], system_prompt: str) -> list[str]:
    return [
        tok.apply_chat_template(
            messages(r, system_prompt), add_generation_prompt=True, tokenize=False
        )
        for r in rows
    ]


@torch.no_grad()
def predict_logits(
    model, tok, rows: list[dict], system_prompt: str = SYSTEM_PROMPT, batch_size: int = 16
) -> list[str]:
    ids = label_token_ids(tok)
    old, tok.padding_side = tok.padding_side, "left"
    preds: list[str] = []
    try:
        prompts = _prompts(tok, rows, system_prompt)
        for i in range(0, len(prompts), batch_size):
            enc = tok(
                prompts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            logits = model(**enc).logits[:, -1, ids]
            preds += [LABELS[j] for j in logits.argmax(-1).tolist()]
    finally:
        tok.padding_side = old
    return preds


@torch.no_grad()
def predict_generate(
    model,
    tok,
    rows: list[dict],
    system_prompt: str = SYSTEM_PROMPT,
    batch_size: int = 16,
    max_new_tokens: int = 4,
) -> list[str | None]:
    """Free greedy generation; returns the parsed label or None if the output is not a label."""
    old, tok.padding_side = tok.padding_side, "left"
    out: list[str | None] = []
    try:
        prompts = _prompts(tok, rows, system_prompt)
        for i in range(0, len(prompts), batch_size):
            enc = tok(
                prompts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            texts = tok.batch_decode(gen[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
            out += [parse_label(t) for t in texts]
    finally:
        tok.padding_side = old
    return out


def predict_http(
    base_url: str,
    rows: list[dict],
    model: str = "triage",
    system_prompt: str = SYSTEM_PROMPT,
    max_tokens: int = 4,
    timeout: float = 60,
) -> tuple[list[str | None], list[float], int]:
    """Free generation through an OpenAI-compatible server: (labels, latencies_s, errors)."""
    import httpx

    preds: list[str | None] = []
    latencies: list[float] = []
    errors = 0
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        for r in rows:
            t0 = time.perf_counter()
            try:
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": messages(r, system_prompt),
                        "temperature": 0,
                        "max_tokens": max_tokens,
                    },
                )
                resp.raise_for_status()
                preds.append(parse_label(resp.json()["choices"][0]["message"]["content"]))
            except (httpx.HTTPError, KeyError, ValueError):
                errors += 1
                preds.append(None)
            latencies.append(time.perf_counter() - t0)
    return preds, latencies, errors


# --- training ------------------------------------------------------------------------------


def encode_example(
    tok, row: dict, system_prompt: str = SYSTEM_PROMPT
) -> tuple[list[int], list[int]]:
    """Token ids and labels for one example; only the answer (label + end-of-turn) is scored."""
    prompt = tok.apply_chat_template(
        messages(row, system_prompt), add_generation_prompt=True, tokenize=False
    )
    p = tok(prompt, add_special_tokens=False).input_ids
    a = tok(row["label"] + tok.eos_token, add_special_tokens=False).input_ids
    return p + a, [-100] * len(p) + a


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int):
    width = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        labels[i, : len(y)] = torch.tensor(y)
        mask[i, : len(x)] = 1
    return ids, mask, labels


def answer_only_loss(causal_lm, ids, mask, labels) -> torch.Tensor:
    """Cross-entropy on the scored positions only, computing the vocabulary projection
    (lm_head) just where it is needed. Same value as ``model(..., labels=labels).loss``."""
    hidden = causal_lm.model(input_ids=ids, attention_mask=mask).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    logits = causal_lm.lm_head(hidden[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, targets[keep])


@dataclass
class TrainConfig:
    steps: int = 25
    batch_size: int = 16
    lr: float = 1e-3
    lora_r: int = 16
    lora_alpha: int = 32
    top_layers: int = 15  # LoRA on the top N decoder layers only: backprop stops there
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    seed: int = 0


def train_lora(model, tok, rows: list[dict], cfg: TrainConfig, log=print):
    """Returns (merged_model, history). The base model is modified in place by the merge."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(cfg.seed)
    n_layers = model.config.num_hidden_layers
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.target_modules,
        layers_to_transform=list(range(n_layers - min(cfg.top_layers, n_layers), n_layers)),
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    causal_lm = peft_model.base_model.model
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=cfg.lr)
    examples = [encode_example(tok, r) for r in rows]
    order = list(range(len(examples)))
    random.Random(cfg.seed).shuffle(order)
    history = []
    peft_model.train()
    t0 = time.perf_counter()
    for step in range(cfg.steps):
        idx = [order[(step * cfg.batch_size + k) % len(order)] for k in range(cfg.batch_size)]
        loss = answer_only_loss(causal_lm, *collate([examples[i] for i in idx], tok.pad_token_id))
        loss.backward()
        opt.step()
        opt.zero_grad()
        history.append({"step": step + 1, "loss": loss.item(), "s": time.perf_counter() - t0})
        if (step + 1) % 5 == 0 or step == 0:
            log(f"step {step + 1:3d}  loss {loss.item():.4f}  {time.perf_counter() - t0:5.1f} s")
    peft_model.eval()
    return peft_model.merge_and_unload(), {"trainable_params": trainable, "history": history}
