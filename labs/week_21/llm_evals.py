"""Small, CPU-friendly LLM evals shared by Weeks 21-24.

- ``perplexity``: next-token perplexity on a slice of WikiText-2 (a general-language check).
- ``mc_accuracy``: 40 easy multiple-choice facts scored by length-normalized log-likelihood,
  the same scoring rule lm-evaluation-harness and ``llama-perplexity --hellaswag`` use (acc_norm).
- ``triage_accuracy``: zero-shot GitHub issue triage (bug / feature / question / docs), the task
  you fine-tuned for in Month 5. Each label is a single token for SmolLM2, so we compare the
  four label logits at the first answer position: constrained greedy decoding in one forward pass.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path(__file__).resolve().parent / "data"
MC_PATH = DATA / "tiny_knowledge_mc.jsonl"
TRIAGE_PATH = DATA / "issue_triage_eval.jsonl"

LABELS = ["bug", "feature", "question", "docs"]
TRIAGE_SYSTEM_PROMPT = (
    "You triage GitHub issues. Labels: bug (something is broken), feature (a request for new "
    "functionality), question (the user asks how or why), docs (documentation is wrong or "
    "missing). Reply with the label only."
)


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_model(model_id: str, dtype: torch.dtype = torch.float32):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).eval()
    return model, tok


def wikitext_ids(tok, n_tokens: int, split: str = "test") -> torch.Tensor:
    """The first ``n_tokens`` tokens of WikiText-2 (raw), the classic perplexity corpus."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text, ids = "", []
    for line in ds["text"]:
        text += line
        if len(text) > n_tokens * 6:  # ~4 characters per token; leave headroom
            break
    ids = tok(text, add_special_tokens=False).input_ids[:n_tokens]
    return torch.tensor(ids, dtype=torch.long)


def write_wikitext_raw(path: str | Path, split: str = "test", max_chars: int | None = None) -> Path:
    """Recreate the classic ``wiki.test.raw`` text file used by ``llama-perplexity``."""
    from datasets import load_dataset

    path = Path(path)
    if not path.exists():
        text = "\n".join(
            load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
        )
        path.write_text(text[:max_chars] if max_chars else text)
    return path


@torch.no_grad()
def perplexity(
    model, ids: torch.Tensor, ctx: int = 512, batch_size: int = 4, return_top1: bool = False
):
    """Perplexity over non-overlapping ``ctx``-token windows: exp(mean negative log-likelihood).

    The first token of each window has no context and is not scored (same as llama-perplexity,
    which additionally scores only the second half of each window).
    With ``return_top1`` also returns the model's argmax prediction at every scored position,
    useful for measuring top-1 agreement between an original and a quantized model.
    """
    n_windows = len(ids) // ctx
    windows = ids[: n_windows * ctx].view(n_windows, ctx)
    nll, count, top1 = 0.0, 0, []
    for i in range(0, n_windows, batch_size):
        batch = windows[i : i + batch_size]
        logits = model(batch).logits[:, :-1].float()
        targets = batch[:, 1:]
        logp = torch.log_softmax(logits, dim=-1)
        nll -= logp.gather(-1, targets.unsqueeze(-1)).sum().item()
        count += targets.numel()
        if return_top1:
            top1.append(logits.argmax(-1).reshape(-1))
    ppl = math.exp(nll / count)
    return (ppl, torch.cat(top1)) if return_top1 else ppl


@torch.no_grad()
def choice_logprobs(model, prompt_ids: list[int], choices_ids: list[list[int]]) -> list[float]:
    """Mean log-probability per token of each choice continuation given the prompt."""
    seqs = [prompt_ids + c for c in choices_ids]
    width = max(map(len, seqs))
    ids = torch.zeros((len(seqs), width), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    logp = torch.log_softmax(model(ids, attention_mask=mask).logits.float(), dim=-1)
    scores = []
    for i, c in enumerate(choices_ids):
        start = len(prompt_ids)
        positions = torch.arange(start - 1, start - 1 + len(c))
        scores.append(logp[i, positions, torch.tensor(c)].mean().item())
    return scores


def mc_accuracy(model, tok, rows: list[dict] | None = None) -> float:
    rows = rows if rows is not None else load_jsonl(MC_PATH)
    correct = 0
    for r in rows:
        prompt = tok(r["prompt"], add_special_tokens=False).input_ids
        choices = [tok(" " + c, add_special_tokens=False).input_ids for c in r["choices"]]
        scores = choice_logprobs(model, prompt, choices)
        correct += int(max(range(len(scores)), key=scores.__getitem__) == r["answer"])
    return correct / len(rows)


def triage_messages(title: str, body: str) -> list[dict]:
    return [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Title: {title}\nBody: {body}"},
    ]


@torch.no_grad()
def triage_predict(model, tok, rows: list[dict], batch_size: int = 8) -> list[str]:
    label_ids = [tok(label, add_special_tokens=False).input_ids for label in LABELS]
    if any(len(t) != 1 for t in label_ids):
        raise ValueError("this fast path needs single-token labels; score full sequences instead")
    label_ids = [t[0] for t in label_ids]
    prompts = [
        tok.apply_chat_template(
            triage_messages(r["title"], r["body"]), add_generation_prompt=True, tokenize=False
        )
        for r in rows
    ]
    preds: list[str] = []
    old_side = tok.padding_side
    tok.padding_side = "left"  # left-pad so the last position is the first answer token
    try:
        for i in range(0, len(prompts), batch_size):
            enc = tok(
                prompts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            logits = model(**enc).logits[:, -1, label_ids]
            preds += [LABELS[j] for j in logits.argmax(-1).tolist()]
    finally:
        tok.padding_side = old_side
    return preds


def triage_accuracy(model, tok, rows: list[dict] | None = None) -> float:
    rows = rows if rows is not None else load_jsonl(TRIAGE_PATH)
    preds = triage_predict(model, tok, rows)
    return sum(p == r["label"] for p, r in zip(preds, rows)) / len(rows)


def label_token_ids(tok) -> dict[str, int]:
    ids = {label: tok(label, add_special_tokens=False).input_ids for label in LABELS}
    if any(len(v) != 1 for v in ids.values()):
        raise ValueError("labels must be single tokens for logit-bias scoring")
    return {k: v[0] for k, v in ids.items()}


def triage_predict_http(
    base_url: str, rows: list[dict], label_ids: dict[str, int], model: str = "local"
) -> list[str]:
    """Same decision rule as ``triage_predict``, through any OpenAI-compatible server.

    A +100 logit bias on the four label tokens makes one of them the argmax while keeping
    their relative order, so greedy decoding of 1 token = argmax over the four label logits.
    (A grammar such as ``root ::= "bug" | "feature" | ...`` is *not* equivalent: greedy
    decoding may start with a prefix token like "f" whose probability is higher than "feature".)
    """
    import httpx

    bias = {str(i): 100 for i in label_ids.values()}
    by_id = {v: k for k, v in label_ids.items()}
    by_text = {k: k for k in label_ids}
    preds = []
    with httpx.Client(base_url=base_url, timeout=120) as client:
        for r in rows:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": triage_messages(r["title"], r["body"]),
                    "temperature": 0,
                    "max_tokens": 1,
                    "logit_bias": bias,
                },
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            preds.append(by_text.get(text, by_id.get(text, text)))
    return preds
