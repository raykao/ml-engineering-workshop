# %% [markdown]
# # Day 72 — Architecture families and the open-weight landscape
#
# One representative of each family on CPU (BERT encoder-only, T5 encoder-decoder, SmolLM2
# decoder-only), an experiment that shows the difference between bidirectional and causal
# attention, config comparisons, a toy mixture-of-experts layer, total vs active parameter
# counts for two real MoE models (built on the "meta" device, so nothing is downloaded but
# config.json), and a live snapshot of the open-weight landscape from the Hub API.
#
#     uv run python labs/week_15/day_072_architectures.py
#
# About 1-2 minutes on CPU after the models are cached.

# %%
import time

import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from labs.week_15.llm import MODEL_ID, count_params, moe_param_counts
from labs.week_15.moe import MoE

torch.manual_seed(0)
torch.set_num_threads(4)
BERT, T5 = "google-bert/bert-base-uncased", "google-t5/t5-small"

# %% [markdown]
# ## Step 1 — Encoder-only: BERT fills in a blank using both sides

# %%
btok = AutoTokenizer.from_pretrained(BERT)
bert = AutoModelForMaskedLM.from_pretrained(BERT).eval()
for sentence in ["The capital of France is [MASK].",
                 "The [MASK] was barking at the mailman all morning."]:
    enc = btok(sentence, return_tensors="pt")
    with torch.no_grad():
        logits = bert(**enc).logits
    pos = (enc["input_ids"][0] == btok.mask_token_id).nonzero().item()
    top = logits[0, pos].softmax(-1).topk(3)
    guesses = ", ".join(f"{btok.decode([int(i)])} ({p:.2f})" for p, i in zip(top.values, top.indices))
    print(f"BERT  {sentence!r}: {guesses}")

# %% [markdown]
# ## Step 2 — Encoder-decoder: T5 maps an input sequence to an output sequence

# %%
ttok = AutoTokenizer.from_pretrained(T5)
t5 = AutoModelForSeq2SeqLM.from_pretrained(T5).eval()
for src in ["translate English to German: The house is wonderful.",
            "translate English to French: Where is the train station?"]:
    enc = ttok(src, return_tensors="pt")
    with torch.no_grad():
        out = t5.generate(**enc, max_new_tokens=30, do_sample=False)
    print(f"T5    {src!r} -> {ttok.decode(out[0], skip_special_tokens=True)!r}")
print(f"T5 encoder layers={t5.config.num_layers}, decoder layers={t5.config.num_decoder_layers}; "
      "the decoder cross-attends to the encoder output")

# %% [markdown]
# ## Step 3 — Decoder-only: SmolLM2 continues text left to right

# %%
stok = AutoTokenizer.from_pretrained(MODEL_ID)
smol = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
enc = stok("The capital of France is", return_tensors="pt")
with torch.no_grad():
    out = smol.generate(**enc, max_new_tokens=12, do_sample=False)
print(f"SmolLM2 'The capital of France is' -> {stok.decode(out[0, enc['input_ids'].shape[1]:])!r}")

# %% [markdown]
# ## Step 4 — Bidirectional vs causal, measured
#
# Change only the LAST word of a sentence and compare each model's hidden states for the FIRST
# tokens. In an encoder every position attends to every other, so early states change. In a
# decoder position i only sees positions <= i, so early states are bit-for-bit unaffected.

# %%
def hidden_change(model, tok, a: str, b: str, n_prefix: int) -> list[float]:
    ea, eb = tok(a, return_tensors="pt"), tok(b, return_tensors="pt")
    assert torch.equal(ea["input_ids"][0, :n_prefix], eb["input_ids"][0, :n_prefix])
    with torch.no_grad():
        ha = model(**ea, output_hidden_states=True).hidden_states[-1][0, :n_prefix]
        hb = model(**eb, output_hidden_states=True).hidden_states[-1][0, :n_prefix]
    return (ha - hb).norm(dim=-1).tolist()


a, b = "the movie was surprisingly good", "the movie was surprisingly bad"
bert_base = AutoModel.from_pretrained(BERT).eval()
bert_delta = hidden_change(bert_base, btok, a, b, n_prefix=4)    # [CLS] the movie was
smol_delta = hidden_change(smol, stok, a, b, n_prefix=3)          # the movie was
print(f"\nchange last word: {a!r} -> {b!r}")
print(f"BERT    hidden-state change at the first positions: {[round(x, 3) for x in bert_delta]}")
print(f"SmolLM2 hidden-state change at the first positions: {[round(x, 3) for x in smol_delta]}")

# %% [markdown]
# ## Step 5 — Configs side by side

# %%
print(f"\n{'model':38s} {'type':8s} {'layers':>6s} {'d_model':>7s} {'heads':>5s} {'kv':>3s} "
      f"{'vocab':>7s} {'params':>13s}")
for name, model in [(BERT, bert), (T5, t5), (MODEL_ID, smol)]:
    c = model.config
    layers = getattr(c, "num_hidden_layers", None) or c.num_layers
    d = getattr(c, "hidden_size", None) or c.d_model
    heads = getattr(c, "num_attention_heads", None) or c.num_heads
    kv = getattr(c, "num_key_value_heads", heads)
    print(f"{name:38s} {c.model_type:8s} {layers:6d} {d:7d} {heads:5d} {kv:3d} {c.vocab_size:7d} "
          f"{count_params(model):13,d}")

# %% [markdown]
# ## Step 6 — A toy mixture-of-experts layer
#
# Eight experts, top-2 routing, trained for a few hundred steps to imitate a random target
# MLP, with and without the load-balancing auxiliary loss. Watch how many tokens each expert gets.

# %%
def train_moe(aux_weight: float, steps: int = 300, seed: int = 0) -> tuple[list[int], float]:
    torch.manual_seed(seed)
    d = 32
    moe = MoE(d_model=d, d_hidden=64, num_experts=8, k=2)
    target = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.Tanh(), torch.nn.Linear(128, d))
    opt = torch.optim.AdamW(moe.parameters(), lr=3e-3)
    for _ in range(steps):
        x = torch.randn(256, d)
        with torch.no_grad():
            y = target(x)
        loss = F.mse_loss(moe(x), y)
        (loss + aux_weight * moe.last_aux_loss).backward()
        opt.step()
        opt.zero_grad()
    moe(torch.randn(4096, d))
    return moe.last_counts.tolist(), moe.last_aux_loss.item()


moe = MoE(d_model=32, d_hidden=64, num_experts=8, k=2)
total, active = moe.total_and_active_params()
print(f"\ntoy MoE: {total:,} parameters in total, {active:,} active per token (8 experts, top-2)")
for w in (0.0, 0.1):
    counts, aux = train_moe(w)
    print(f"aux weight {w}: expert slot counts over 4096 tokens = {counts}; balance loss {aux:.3f} "
          "(1.0 = uniform)")

# %% [markdown]
# ## Step 7 — Total vs active parameters of real MoE models
#
# Only config.json is downloaded; the model is built on PyTorch's "meta" device, which records
# shapes without allocating memory.

# %%
for rid in ["openai/gpt-oss-20b", "Qwen/Qwen3-30B-A3B"]:
    try:
        t0 = time.perf_counter()
        cfg = AutoConfig.from_pretrained(rid)
        e = getattr(cfg, "num_local_experts", None) or cfg.num_experts
        k = cfg.num_experts_per_tok
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(cfg)
        c = moe_param_counts(m, e, k)
        print(f"{rid}: {cfg.num_hidden_layers} layers, {e} experts, top-{k}; "
              f"total {c['total'] / 1e9:.2f}B, in experts {c['expert'] / 1e9:.2f}B, "
              f"active {c['active'] / 1e9:.2f}B ({c['active_excl_embedding'] / 1e9:.2f}B excl. input "
              f"embedding)  [{time.perf_counter() - t0:.1f}s]")
        del m
    except Exception as err:  # noqa: BLE001 -- offline
        print(f"{rid}: config unavailable ({type(err).__name__})")

# %% [markdown]
# ## Step 8 — The open-weight landscape today, from the Hub API
#
# Newest text-generation repos per organisation, sorted by creation date. This changes weekly,
# which is the point: re-run it rather than trusting any static list (including the session's).

# %%
try:
    from huggingface_hub import HfApi

    api = HfApi()
    print(f"\nnewest text-generation / image-text-to-text repos per org (queried {time.strftime('%Y-%m-%d')}):")
    for org in ["Qwen", "deepseek-ai", "google", "meta-llama", "mistralai", "openai", "allenai",
                "HuggingFaceTB", "microsoft", "zai-org", "moonshotai", "ibm-granite"]:
        seen = []
        for tag in ("text-generation", "image-text-to-text"):
            seen += list(api.list_models(author=org, pipeline_tag=tag, sort="created_at", limit=3))
        seen = sorted(seen, key=lambda m: m.created_at, reverse=True)[:3]
        print(f"  {org:14s} " + "; ".join(f"{m.id.split('/')[1]} ({str(m.created_at)[:10]})" for m in seen))
except Exception as err:  # noqa: BLE001 -- offline
    print(f"(Hub listing unavailable: {type(err).__name__})")
