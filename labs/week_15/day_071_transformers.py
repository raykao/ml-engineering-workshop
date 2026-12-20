# %% [markdown]
# # Day 71 — Hugging Face Transformers: AutoModel, pipelines, model cards, licences
#
# Load SmolLM2-135M-Instruct on CPU, look inside the tokenizer, chat template and generation
# config, generate three ways (pipeline, generate, a hand-written loop) and check they agree,
# then read model cards and licences straight from the Hub.
#
#     uv run python labs/week_15/day_071_transformers.py
#
# First run downloads about 270 MB to ~/.cache/huggingface. Takes about 1-2 minutes on CPU.

# %%
import time

import torch
import transformers
from huggingface_hub import ModelCard
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from labs.week_15.llm import MODEL_ID, chat_inputs, count_params, greedy_by_hand, hub_metadata

torch.manual_seed(0)
torch.set_num_threads(4)
print(f"transformers {transformers.__version__}, torch {torch.__version__}")

# %% [markdown]
# ## Step 1 — The Auto classes
#
# `AutoTokenizer` and `AutoModelForCausalLM` read `config.json`, find `model_type` and build the
# matching class. transformers 5 loads weights in the checkpoint's dtype unless told otherwise.

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID)
native = AutoModelForCausalLM.from_pretrained(MODEL_ID)
print(f"tokenizer class: {type(tok).__name__}; model class: {type(native).__name__}")
print(f"default load dtype: {native.dtype}  (the checkpoint's own dtype)")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
del native
cfg = model.config
print(f"parameters: {count_params(model):,}")
print(f"config: model_type={cfg.model_type} layers={cfg.num_hidden_layers} "
      f"hidden={cfg.hidden_size} heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} "
      f"vocab={cfg.vocab_size} max_positions={cfg.max_position_embeddings} "
      f"tied_embeddings={cfg.tie_word_embeddings}")
print(f"generation_config: {model.generation_config.to_diff_dict()}")

# %% [markdown]
# ## Step 2 — The tokenizer and its special tokens

# %%
text = "Kubernetes schedules pods onto nodes."
ids = tok(text)["input_ids"]
print(f"\n{text!r} -> {len(ids)} tokens: {tok.convert_ids_to_tokens(ids)}")
print(f"vocab size {len(tok):,}; bos={tok.bos_token!r} ({tok.bos_token_id}) "
      f"eos={tok.eos_token!r} ({tok.eos_token_id}) pad={tok.pad_token!r}")

# %% [markdown]
# ## Step 3 — The chat template
#
# An instruct model was fine-tuned on conversations in one exact text format. The template
# (Jinja, stored in the tokenizer files) produces that format. Note what happens with no system
# message.

# %%
question = [{"role": "user", "content": "What is the capital of France?"}]
rendered = tok.apply_chat_template(question, tokenize=False, add_generation_prompt=True)
print("\nrendered prompt (no system message given):\n" + rendered)
with_system = [{"role": "system", "content": "You are a concise assistant."}] + question
enc = chat_inputs(tok, with_system)
print(f"apply_chat_template returns {type(enc).__name__} with keys {list(enc.keys())}; "
      f"{enc['input_ids'].shape[1]} tokens")

# %% [markdown]
# ## Step 4 — Generate: greedy and sampled

# %%
prompts = [
    "What is the capital of France?",
    "Explain what a container image is in one sentence.",
    "What is 17 * 23?",
]
for p in prompts:
    enc = chat_inputs(tok, [{"role": "user", "content": p}])
    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=48, do_sample=False)
    dt = time.perf_counter() - t0
    n_new = out.shape[1] - enc["input_ids"].shape[1]
    answer = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\nQ: {p}\nA (greedy, {n_new} tokens, {n_new / dt:.0f} tok/s): {answer.strip()}")

enc = chat_inputs(tok, [{"role": "user", "content": "Write a haiku about servers."}])
for seed in (1, 2):
    torch.manual_seed(seed)
    out = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9)
    print(f"\nsampled (T=0.7, top-p 0.9, seed {seed}): "
          f"{tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()!r}")
print("17 * 23 is actually", 17 * 23)

# %% [markdown]
# ## Step 5 — Three ways to generate, one answer
#
# `pipeline` wraps template + generate + decode. A hand-written greedy loop with the KV cache
# (Day 73 explains it) must produce exactly the same tokens.

# %%
messages = [{"role": "user", "content": "Name three planets."}]
pipe = pipeline("text-generation", model=model, tokenizer=tok)
pipe_reply = pipe(messages, max_new_tokens=30, do_sample=False)[0]["generated_text"][-1]
enc = chat_inputs(tok, messages)
gen_ids = model.generate(**enc, max_new_tokens=30, do_sample=False)
hand_ids = greedy_by_hand(model, enc["input_ids"], 30, eos_token_id=tok.eos_token_id)
n_prompt = enc["input_ids"].shape[1]
gen_text = tok.decode(gen_ids[0, n_prompt:], skip_special_tokens=True)
print(f"\npipeline:  {pipe_reply}")
print(f"generate:  {gen_text!r}")
print(f"by hand == generate: {torch.equal(hand_ids, gen_ids)}; "
      f"pipeline == generate: {pipe_reply['content'] == gen_text.strip()}")

# %% [markdown]
# ## Step 6 — Model cards and licences, from the Hub

# %%
card = ModelCard.load(MODEL_ID)
print(f"\n{MODEL_ID} card metadata: license={card.data.license}, "
      f"tags={card.data.tags}, base_model={card.data.to_dict().get('base_model')}")
headings = [line for line in card.text.splitlines() if line.startswith("#")]
print(f"card sections: {headings[:10]}")

repos = [
    "HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen3.5-9B", "openai/gpt-oss-20b",
    "google/gemma-4-31B-it", "google/gemma-3-27b-it", "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct", "deepseek-ai/DeepSeek-V4-Pro",
    "allenai/Olmo-3.1-32B-Instruct", "zai-org/GLM-5.3", "Qwen/Qwen3.8-2.4T-A95B",
]
try:
    rows = hub_metadata(repos)
    print(f"\n{'repo':45s} {'created':10s} {'licence':18s} {'gated':7s} params")
    for r in rows:
        size = f"{r['params'] / 1e9:,.1f}B" if r["params"] else "?"
        print(f"{r['repo']:45s} {r['created']:10s} {r['license']!s:18s} {r['gated']!s:7s} {size}")
except Exception as e:  # noqa: BLE001 -- offline: the rest of the lab still worked
    print(f"\n(Hub metadata unavailable: {type(e).__name__})")
