# %% [markdown]
# # Day 88 — Fine-tuning for structured output, tool calling and classification
#
# Reference solution for the Day 88 lab:
#
#     uv run python labs/week_18/day_088_structured_output.py
#
# 1. JSON output: fine-tune a LoRA adapter to answer {"label": ..., "priority": ...}; measure
#    parse rate, schema validity and per-field accuracy against the base model.
# 2. Constrained decoding: fill the JSON skeleton slot by slot so the output is valid by
#    construction, for the base model and the adapter.
# 3. Tool calling: describe a Python function as a JSON schema, render it with a chat template
#    that supports tools (Qwen3), and validate a model's tool call against the schema.
# 4. Classification heads: a linear probe on frozen last-token features, and the PEFT recipe for
#    a sequence-classification head (a few verification steps, not a full run).
#
# Timing on our heavily shared reference host: ~12 min the first time (the JSON adapter trains
# once and is cached in labs/week_17/output/adapters/triage-json), ~8 min after that.

# %%
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from labs.week_17.dataprep import load_clean_splits, to_messages
from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.issues import LABELS
from labs.week_17.triage import (
    BASE_MODEL,
    build_prompts,
    generate,
    load_model,
    rows_of,
    set_threads,
    triage_metrics,
)
from labs.week_18.structured import (
    constrained_triage,
    last_token_features,
    parse_tool_calls,
    parse_triage_json,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
torch.manual_seed(0)
splits = load_clean_splits()
ev = splits["eval"].sample(n=64, random_state=0)
ev_rows = rows_of(ev)

# %% [markdown]
# ## 1. Fine-tune for JSON output

# %%
json_cfg = FinetuneConfig(fmt="json", max_steps=30, max_length=192)
t0 = time.time()
json_dir = ensure_adapter("triage-json", json_cfg)
print(f"adapter ready: {json_dir.name} ({time.time() - t0:.0f}s)")
print("training target example:", to_messages(splits["train"].iloc[0], "json")[-1]["content"])


def json_eval(tok, model, rows, constrained: bool = False) -> tuple[dict, list[str]]:
    t0 = time.time()
    if constrained:
        objs = [constrained_triage(tok, model, r) for r in rows]
        raw = [o.model_dump_json() for o in objs]
    else:
        raw = generate(tok, model, build_prompts(tok, rows, "json"), max_new_tokens=24)
    parsed = [parse_triage_json(t) for t in raw]
    status = pd.Series([s for _, s in parsed]).value_counts().to_dict()
    lab = [o.label if o else "invalid" for o, _ in parsed]
    pri = [o.priority if o else "invalid" for o, _ in parsed]
    return {
        "valid_rate": float(np.mean([s == "ok" for _, s in parsed])),
        "status": status,
        "label_accuracy": triage_metrics([r["label"] for r in rows], lab)["accuracy"],
        "priority_accuracy": float(np.mean([p == r["priority"] for p, r in zip(pri, rows, strict=True)])),
        "seconds": round(time.time() - t0, 1),
    }, raw


# %% [markdown]
# ## 2. Free generation vs constrained decoding, base model vs JSON adapter

# %%
tok, base = load_model()
_, json_model = load_model(json_dir)
results = {}
for name, model, constrained in (("base", base, False), ("json adapter", json_model, False),
                                 ("base + constrained", base, True),
                                 ("json adapter + constrained", json_model, True)):
    results[name], raw = json_eval(tok, model, ev_rows, constrained)
    r = results[name]
    print(f"{name:28s} valid={r['valid_rate']:.3f}  label acc={r['label_accuracy']:.3f}  "
          f"priority acc={r['priority_accuracy']:.3f}  {r['status']}  ({r['seconds']:.0f}s)")
    print(f"{'':28s} e.g. {raw[0]!r}")

print("priority base rates in eval:", ev["priority"].value_counts(normalize=True).round(3).to_dict())

# %% [markdown]
# ## 3. Tool calling: schema from a Python function, rendered by a tool-aware chat template

# %%
from transformers import AutoTokenizer
from transformers.utils import get_json_schema


def add_labels(issue_number: int, labels: list[str]) -> dict:
    """Add labels to a GitHub issue.

    Args:
        issue_number: The issue number.
        labels: Labels to add, for example ["bug"].
    """
    return {"ok": True}


schema = get_json_schema(add_labels)
print(json.dumps(schema, indent=1))
print("SmolLM2's chat template mentions tools:", "tools" in (tok.chat_template or ""))

qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")   # tokenizer files only, ~11 MB
example = [
    {"role": "user", "content": "Issue 42: the CLI crashes on start. Triage it."},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "add_labels", "arguments": {"issue_number": 42, "labels": ["bug"]}}}]},
    {"role": "tool", "content": json.dumps({"ok": True})},
    {"role": "assistant", "content": "Labelled issue 42 as bug."},
]
print(qwen_tok.apply_chat_template(example, tools=[add_labels], tokenize=False,
                                   enable_thinking=False))

tools = {"add_labels": schema}
for reply in ('<tool_call>\n{"name": "add_labels", "arguments": {"issue_number": 42, "labels": ["bug"]}}\n</tool_call>',
              '<tool_call>\n{"name": "add_labels", "arguments": {"issue": 42, "labels": "bug"}}\n</tool_call>'):
    print(parse_tool_calls(reply, tools))

# %% [markdown]
# ## 4a. Classification head on frozen features (a linear probe)
#
# Read the final hidden state at the last prompt token (576 numbers) and fit logistic regression
# on 160 training issues the adapters never saw.

# %%
cfg = FinetuneConfig()
train = splits["train"]
pool = train.drop(train.sample(n=cfg.n_train, random_state=cfg.seed).index).sample(n=160, random_state=0)
t0 = time.time()
x_train = last_token_features(tok, base, build_prompts(tok, rows_of(pool)))
x_eval = last_token_features(tok, base, build_prompts(tok, ev_rows))
probe = LogisticRegression(max_iter=2000).fit(x_train, pool["label"])
probe_metrics = triage_metrics(ev["label"], probe.predict(x_eval))
results["linear probe"] = probe_metrics
print(f"linear probe on frozen SmolLM2 features: accuracy={probe_metrics['accuracy']:.3f}  "
      f"macro-F1={probe_metrics['macro_f1']:.3f}  ({time.time() - t0:.0f}s)")

# %% [markdown]
# ## 4b. PEFT recipe for a sequence-classification head (verification steps only)

# %%
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification

clf = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
    label2id={v: k for k, v in enumerate(LABELS)}, dtype=torch.float32)
clf.config.pad_token_id = tok.pad_token_id        # the head reads the last non-padding token
clf = get_peft_model(clf, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16,
                                     target_modules=["q_proj", "v_proj"]))
trainable, total = clf.get_nb_trainable_parameters()
print(f"SEQ_CLS + LoRA: {trainable:,} trainable of {total:,} "
      f"(the new 'score' head is trained in full via modules_to_save)")
print("modules_to_save:", clf.peft_config["default"].modules_to_save)

batch = pool.head(16)
enc = tok([f"Title: {t}\n\n{b}" for t, b in zip(batch["title"], batch["body"], strict=True)],
          return_tensors="pt", padding=True, truncation=True, max_length=160)
y = torch.tensor([LABELS.index(v) for v in batch["label"]])
opt = torch.optim.AdamW([p for p in clf.parameters() if p.requires_grad], lr=1e-3)
clf.train()
for step in range(3):
    out = clf(**enc, labels=y)
    out.loss.backward()
    opt.step()
    opt.zero_grad()
    print(f"  step {step}: loss={out.loss.item():.3f}  logits shape={tuple(out.logits.shape)}")

(OUT / "day088.json").write_text(json.dumps(results, indent=2))
