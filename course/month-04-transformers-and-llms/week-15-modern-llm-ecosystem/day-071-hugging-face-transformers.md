# Day 71 — Hugging Face Transformers: `AutoModel`, pipelines, model cards, licenses

> **Month 4 · Week 15 · Session 71 of 120** · ~2 hours
> **Prerequisites:** Day 34 (transfer learning with pretrained models from the Hugging Face Hub), Day 61 (tokenizers), Day 66 (your own GPT, to compare against), Day 68 (decoding strategies), Day 45 (model cards)
> **You will leave with:** a working mental model of what `from_pretrained` actually does; a real instruction-tuned model running on your CPU through three different interfaces that you have proved give identical answers; and a habit of reading a model's card and licence before you build on it.

## Learning objectives

- **Explain** what the Auto classes do with `config.json`, the weights files and the tokenizer files, and what changed in transformers 5.
- **Load** a model in a chosen precision and **inspect** its configuration, parameter count and generation defaults.
- **Render** a chat template and **identify** what the template adds that you didn't write.
- **Generate** text with `pipeline`, with `generate`, and with a hand-written loop, and **verify** that all three agree.
- **Read** a model card and **compare** the main open-weight licences (Apache-2.0, MIT, Llama and Gemma community licences, custom licences).

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on tokenizers, decoding and your GPT's checkpoint folder |
| 0:10–0:50 | Learn | The Hub repo layout; Auto classes; precision; tokenizers and special tokens; chat templates; generation config; pipelines; model cards; licences |
| 0:50–1:45 | Build | Load SmolLM2-135M-Instruct; inspect it; render its chat template; generate three ways; read cards and licences from the Hub API |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What two files did your Day 70 checkpoint folder contain, and why two?
2. Your Day 61 tokenizer turned text into integers. What else must a tokenizer for a chat model know about, beyond ordinary text?
3. What does greedy decoding do, and why is it deterministic?
4. On Day 34 you fine-tuned a pretrained model from the Hub. What did `from_pretrained` download?

<details>
<summary>Answers</summary>

1. `config.json` (the architecture hyperparameters: layers, width, heads, vocabulary size) and `model.safetensors` (the weights). The code needs the first to build an empty model of the right shape and the second to fill it in.
2. **Special tokens** that aren't text: markers for the start and end of a message, whose turn it is, padding, end of sequence. A chat model was trained with them, so you must produce them exactly.
3. At each step it picks the single most probable next token. No random number is involved, so the same input always produces the same output.
4. A config, the weights and the tokenizer files, cached under `~/.cache/huggingface/hub`, so the second load is offline and instant.

</details>

## Learn (40 min)

### 1. What's in a model repository

A model on the Hugging Face Hub is a Git repository (with large files in Git LFS or Xet storage) containing, for a typical text model:

| File | What it is |
| --- | --- |
| `config.json` | Architecture hyperparameters and `model_type` (for example `llama`) |
| `model.safetensors` (or sharded `model-00001-of-0000N.safetensors` + an index) | The weights, in the safe format from Day 41 |
| `generation_config.json` | Default decoding settings: special token ids, and sometimes temperature or top-p |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` | The tokenizer: merges and vocabulary, special tokens, and usually the **chat template** |
| `README.md` | The **model card**: YAML metadata (licence, base model, tags) followed by prose |

It's the same shape as your Day 70 folder, with more conventions. Everything in it is versioned: `from_pretrained(repo, revision="<commit sha>")` pins an exact version, the model equivalent of pinning a container image by digest.

### 2. The Auto classes

`AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")` does four things:

1. Downloads (or finds in the cache) `config.json` and reads `model_type: "llama"`.
2. Looks that up in a registry and picks the class, here `LlamaForCausalLM`. SmolLM2 is a Llama-*architecture* model trained by Hugging Face; architecture names describe code, not who trained the weights.
3. Builds the model from the config, without allocating real memory for the weights yet.
4. Loads the safetensors weights into it, reporting any mismatch.

The suffix picks the **head**, the final layer that turns hidden states into an output:

- `AutoModel`: no head; returns hidden states (useful for embeddings, Day 76).
- `AutoModelForCausalLM`: next-token logits (decoder-only generation).
- `AutoModelForMaskedLM`, `AutoModelForSeq2SeqLM`, `AutoModelForSequenceClassification` and others: Day 72.

When you load a checkpoint with a head the class doesn't use (for example BERT's pre-training heads into a bare `AutoModel`), transformers 5 prints a **load report** listing the `UNEXPECTED` keys. That's fine when it's a different head. `MISSING` keys are the ones to worry about: they mean freshly initialised weights, usually a new classification head you're about to fine-tune. If you didn't expect them, something is wrong.

### 3. transformers 5: what changed

This course uses **transformers 5.24**. Version 5 (release candidate December 2025, final release January 2026) cleaned up a lot of the 4.x API, and many blog posts and model cards still show 4.x code. The changes you'll meet this week, all checked by running code in today's lab:

| | transformers 4.x | transformers 5.x |
| --- | --- | --- |
| Precision argument | `torch_dtype=torch.bfloat16` | `dtype=torch.bfloat16` (`torch_dtype` is deprecated) |
| Default precision | float32, whatever the checkpoint | the checkpoint's own dtype (`dtype="auto"`) |
| Tokenizer classes | "slow" Python and "Fast" Rust variants, e.g. `GPT2TokenizerFast` | one class per model backed by the Rust `tokenizers` library, e.g. `GPT2Tokenizer` |
| `apply_chat_template(...)` | returned a list of token ids | returns a `BatchEncoding` (`input_ids` + `attention_mask`) unless you pass `tokenize=False` or `return_dict=False` |
| Cache in model outputs | `outputs.past_key_values` (a tuple, later a `DynamicCache`) | `outputs.cache` (a `DynamicCache`); `past_key_values` still works but warns |

If you copy code from a 2024 tutorial and get a deprecation warning or a dict where you expected a list, check this table first.

### 4. Precision on CPU

**Precision** is the number format of the weights (Day 28). SmolLM2 is stored in **bfloat16** (bf16), 2 bytes per parameter, and transformers 5 loads it in bf16 by default. On a GPU that's what you want. On a CPU it's often not: many laptop CPUs have no fast bf16 matrix multiply and emulate it, and bf16 results differ slightly from float32 ones. The lab loads in float32 (`dtype=torch.float32`) for speed and reproducibility; at 135M parameters that's only about 540 MB of memory.

### 5. Tokenizers and special tokens

SmolLM2's tokenizer is a byte-level BPE (Day 61) with 49,152 tokens. The `Ġ` you see in token strings is how GPT-2-style byte-level BPE displays a leading space. Its special tokens:

| Token | Id | Role |
| --- | --- | --- |
| `<\|im_start\|>` | 1 | Beginning of sequence; starts each message |
| `<\|im_end\|>` | 2 | Ends each message; also the end-of-sequence and padding token |
| `<\|endoftext\|>` | 0 | Unknown token (end of document in pretraining) |

The `im_start`/`im_end` format is **ChatML**, a convention introduced by OpenAI and adopted by many open models (Qwen, SmolLM and others). Llama 3, Gemma and Mistral each use their own formats.

### 6. Chat templates

An instruction-tuned model saw conversations during fine-tuning in one exact textual format. Feed it a different format and quality drops, sometimes badly. The **chat template** is a small Jinja program stored in the tokenizer files that turns a list of `{"role", "content"}` messages into that format. You should always use it rather than hand-writing prompt strings:

```python
tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
```

`add_generation_prompt=True` appends the opening of an assistant turn, so the model's next tokens are the reply. Templates can also inject content you didn't write. SmolLM2's adds a default system prompt when you don't supply one, which you'll see in the lab. Always render the template to text once and read it.

### 7. Generation and its defaults

`model.generate(**inputs, max_new_tokens=..., do_sample=..., temperature=..., top_p=...)` runs the decoding loop you wrote on Day 68: a forward pass, pick a token, append it, repeat until an end-of-sequence token or the length limit. It uses a key-value cache so each step processes only the new token (Day 73). Its defaults come from `generation_config.json`. SmolLM2's sets only the special token ids, so `generate` is greedy unless you pass `do_sample=True`. Other models ship non-greedy defaults (for example `temperature=0.6, top_p=0.9`), which is why the same code gives different behaviour on different models. Print `model.generation_config` before trusting any comparison.

### 8. Pipelines

`pipeline("text-generation", model=...)` bundles the template, generation and decoding behind one call. It accepts a list of messages and returns the conversation with the assistant's reply appended. Pipelines are good for quick experiments and demos. For anything you need to control or measure, call the tokenizer and `generate` yourself. You'll prove in the lab that they do the same thing.

### 9. Model cards

The model card (Day 45) is the `README.md`. Its YAML header holds machine-readable metadata (`license`, `base_model`, `datasets`, `language`, `pipeline_tag`, `tags`). The prose should cover:

- intended use
- training data and procedure
- evaluation results
- limitations and biases
- how to cite it

`huggingface_hub.ModelCard.load(repo)` parses the card, and `HfApi().model_info(repo)` returns metadata without downloading weights. The `base_model` field records lineage. SmolLM2-135M-Instruct's points at `SmolLM2-135M`, and the Hub uses it to draw model trees of fine-tunes and quantisations. Cards vary enormously in quality, and claims in them are self-reported. Treat a card as the start of due diligence, not the end.

### 10. Licences

**Open weights** means you can download the weights. It doesn't automatically mean you can use them for anything. Read the licence before you build a product on a model:

| Licence | Examples | Key terms |
| --- | --- | --- |
| **Apache-2.0** | SmolLM2, Qwen3.5, gpt-oss, Gemma 4, OLMo | Permissive: use, modify, redistribute, commercially. Keep the licence and NOTICE file. Includes an explicit patent grant. |
| **MIT** | DeepSeek-V4, Phi-4-mini | Permissive and shorter; no explicit patent grant |
| **Llama community licences** (`llama3.1`, `llama4`, …) | Llama 3.1, Llama 4 | Commercial use allowed, but: a separate licence is needed if your products had over 700 million monthly active users at release; an acceptable-use policy; attribution ("Built with Llama"); derivative model names must start with "Llama". Later versions add further terms. |
| **Gemma terms of use** | Gemma 1–3 | Commercial use allowed, with a prohibited-use policy that passes on to anything you build and distribute |
| **Custom** (`other`) | Qwen3.8 flagship (`qwen3.8-max`), GLM-5.3, Kimi | Anything: read it |

Two practical points:

- **Gated** repos (Llama, Gemma 3) need you to accept the licence on the Hub before your token can download them. CI jobs then need a token from an account that accepted it.
- **The licence of the weights isn't the whole story.** Training data licences, the licence of the model whose outputs were used for distillation, and your organisation's policies all matter. The Open Source Initiative's Open Source AI Definition (2024) asks for enough information about training data and code to rebuild the model as well. By that bar, most "open" models are open-weight, not open-source. AllenAI's OLMo models, which publish their data and code, are among the few that qualify.

## Build (55 min)

The helpers are in [`labs/week_15/llm.py`](../../../labs/week_15/llm.py) and the script is [`labs/week_15/day_071_transformers.py`](../../../labs/week_15/day_071_transformers.py).

```bash
uv run python labs/week_15/day_071_transformers.py
```

The first run downloads about 270 MB to `~/.cache/huggingface`. After that the script takes about a minute on CPU, and the last step needs network access to the Hub API.

### Step 1 — Load and inspect (10 min)

```python
tok = AutoTokenizer.from_pretrained(MODEL_ID)
native = AutoModelForCausalLM.from_pretrained(MODEL_ID)          # checkpoint's dtype
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
```

```text
transformers 5.24.1, torch 2.16.0+cpu
tokenizer class: GPT2Tokenizer; model class: LlamaForCausalLM
default load dtype: torch.bfloat16  (the checkpoint's own dtype)
parameters: 134,515,008
config: model_type=llama layers=30 hidden=576 heads=9 kv_heads=3 vocab=49152 max_positions=8192 tied_embeddings=True
generation_config: {'pad_token_id': 2, 'bos_token_id': 1, 'eos_token_id': 2, '_from_model_config': True, 'transformers_version': '5.24.1'}
```

**What just happened?**

- The Auto classes resolved `model_type=llama` to `LlamaForCausalLM`, and the tokenizer to `GPT2Tokenizer`, the byte-level BPE family.
- Without `dtype=`, the model loaded in bf16, the checkpoint's own dtype.
- It has 134.5M parameters across 30 layers of width 576: deep and narrow for its size. Compare your Day 66 GPT: 4 layers of width 128.
- `kv_heads=3` with `heads=9` is **grouped-query attention**: every three query heads share one key and value head. Day 73 shows why that matters.
- `tied_embeddings=True`: the output layer reuses the input embedding matrix, as yours did.
- The generation config has only token ids, so decoding is greedy by default.

### Step 2 — The tokenizer (5 min)

```text
'Kubernetes schedules pods onto nodes.' -> 8 tokens: ['K', 'uber', 'netes', 'Ġschedules', 'Ġpods', 'Ġonto', 'Ġnodes', '.']
vocab size 49,152; bos='<|im_start|>' (1) eos='<|im_end|>' (2) pad='<|im_end|>'
```

**What just happened?** Common words are single tokens with their leading space attached (`Ġpods`). "Kubernetes" isn't common enough in the training data to have earned a merge and splits into three pieces. Padding reuses the end-of-message token. That's common, and it's why you pass an `attention_mask`: it marks which positions are real, so padding is never attended to.

### Step 3 — The chat template (10 min)

```text
rendered prompt (no system message given):
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant

apply_chat_template returns BatchEncoding with keys ['input_ids', 'attention_mask']; 27 tokens
```

**What just happened?**

- You wrote one user message. The template added a system message you never wrote, wrapped each message in ChatML markers, and opened an assistant turn for the model to complete.
- If you build a product on this model and forget to supply your own system prompt, it introduces itself as "SmolLM". That's a real source of surprise in production.
- In transformers 5, `apply_chat_template` tokenizes and returns a dict ready for `generate(**enc)`.

### Step 4 — Generate (10 min)

```text
Q: What is the capital of France?
A (greedy, 8 tokens, 9 tok/s): The capital of France is Paris.

Q: Explain what a container image is in one sentence.
A (greedy, 35 tokens, 10 tok/s): A container image is a type of image file that stores a set of images, typically in a single file, and is used to store and share images across multiple devices.

Q: What is 17 * 23?
A (greedy, 48 tokens, 9 tok/s): To calculate 17 * 23, we need to follow these steps:

1. Multiply 17 by 23: 17 * 23 = 421
2. Add 1

sampled (T=0.7, top-p 0.9, seed 1): "In the quiet, servers wait,\nFor a moment, they're silent,\nTheir eyes, a glass of water blue,\nA silent witness to their work."

sampled (T=0.7, top-p 0.9, seed 2): 'As servers, my heart beats fast,\nA symphony of power, a symphony of service,\nThe servers that bring a world together,\nA symphony of servers, a symphony of service.'
17 * 23 is actually 391
```

(The tokens-per-second figures are from a busy shared machine with 4 threads; yours will differ.)

**What just happened?** This is an honest picture of a 135M-parameter model:

- It's fluent, and it follows the chat format.
- It's right about Paris.
- It's confidently wrong about container images: it took "image" literally.
- It's wrong about arithmetic (17 × 23 is 391, not 421).
- Sampling gives varied, grammatical, slightly odd poetry.

Fluency isn't knowledge, and small models hallucinate freely. Keep this in mind on Day 77, when you ask this model to answer questions from retrieved documents. The decoding settings are the ones you implemented on Day 68; `generate` just runs them for you.

### Step 5 — Three ways to generate, one answer (10 min)

The helper `greedy_by_hand` in `llm.py` is the loop `generate` runs, written out. It does one forward pass over the prompt, then feeds back one token at a time together with the cache:

```python
out = model(input_ids=input_ids, use_cache=True)
cache, ids = out.cache, input_ids
for _ in range(max_new_tokens):
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ids = torch.cat([ids, nxt], dim=1)
    if eos_token_id is not None and nxt.item() == eos_token_id:
        break
    out = model(input_ids=nxt, cache=cache, use_cache=True)
    cache = out.cache
```

```text
pipeline:  {'role': 'assistant', 'content': 'Here are three planets:\n\n1. **Mercury**: The closest planet to Earth, with a diameter of about 4,320 kilometers'}
generate:  'Here are three planets:\n\n1. **Mercury**: The closest planet to Earth, with a diameter of about 4,320 kilometers'
by hand == generate: True; pipeline == generate: True
```

**What just happened?**

- All three produce the same tokens. There's no magic in `pipeline` or `generate`: it's the next-token loop from Week 14, plus a cache.
- This is the kind of **parity test** you wrote for ONNX on Day 43. Whenever you swap an inference path (a different server, a quantised model, a new library version), check that greedy outputs still match.
- The content is a hallucination again. Mercury is the closest planet to the Sun, not to Earth, and its diameter is about 4,880 km.

### Step 6 — Model cards and licences from the Hub (10 min)

```text
HuggingFaceTB/SmolLM2-135M-Instruct card metadata: license=apache-2.0, tags=['safetensors', 'onnx', 'transformers.js'], base_model=['HuggingFaceTB/SmolLM2-135M']
card sections: ['# SmolLM2', '##  Table of Contents', '## Model Summary', '### How to use', '### Transformers', '# for multiple GPUs install accelerate and do `model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")`', '### Chat in TRL', '### Transformers.js', '## Evaluation', '## Base pre-trained model']

repo                                          created    licence            gated   params
HuggingFaceTB/SmolLM2-135M-Instruct           2024-10-31 apache-2.0         False   0.1B
Qwen/Qwen3.5-9B                               2026-02-27 apache-2.0         False   9.7B
openai/gpt-oss-20b                            2025-08-04 apache-2.0         False   20.9B
google/gemma-4-31B-it                         2026-03-11 apache-2.0         False   31.3B
google/gemma-3-27b-it                         2025-03-01 gemma              manual  27.4B
meta-llama/Llama-3.1-8B-Instruct              2024-07-18 llama3.1           manual  8.0B
meta-llama/Llama-4-Scout-17B-16E-Instruct     2025-04-02 llama4             manual  108.6B
deepseek-ai/DeepSeek-V4-Pro                   2026-04-22 mit                False   1,598.8B
allenai/Olmo-3.1-32B-Instruct                 2025-12-10 apache-2.0         False   32.2B
zai-org/GLM-5.3                               2026-08-25 glm-5.3            False   753.3B
Qwen/Qwen3.8-2.4T-A95B                        2026-08-08 qwen3.8-max        False   2,446.2B
```

This is the snapshot from the reference run on 19 December 2026. Re-run it: licences change, and repos move.

**What just happened?**

- The card parser found the YAML (licence, tags, base model). One "heading" is actually a Python comment inside a code block, which is why parsing prose with regular expressions is fragile.
- The table shows how varied licensing is, even among a vendor's own releases. Google's Gemma 3 used the custom Gemma terms and is gated (`manual` approval); Gemma 4 moved to Apache-2.0 and isn't gated. Qwen's mid-sized models are Apache-2.0, while its 2.4-trillion-parameter flagship uses a custom licence.
- The parameter counts come from the safetensors metadata, without downloading anything. Llama 4 Scout is "17B" by its name (active parameters) but 108.6B in total; Day 72 explains the gap.

## Reflect (15 min)

### Check your understanding

1. What does `AutoModelForCausalLM.from_pretrained` read to decide which Python class to build?
2. You load a model with `from_pretrained(repo)` in transformers 5 and it's twice as slow on your laptop CPU as a colleague's script with `dtype=torch.float32`. Why might that be?
3. What does `add_generation_prompt=True` add, and what happens if you forget it?
4. Name two things SmolLM2's chat template does that you didn't write in your messages.
5. Why is printing `model.generation_config` important before comparing two models' outputs?
6. A load report lists `MISSING: classifier.weight, classifier.bias`. Is that a problem?
7. Your company has 1 billion monthly active users and wants to ship a product on Llama 3.1. What does the licence require? And on Qwen3.5-9B?
8. Why might a model with an Apache-2.0 licence still not be "open source" by the OSI's definition?

<details>
<summary>Answers</summary>

1. `config.json`, specifically `model_type` (and `architectures`), which maps to a class such as `LlamaForCausalLM` in transformers' registry.
2. Transformers 5 loads the checkpoint's own dtype by default, here bfloat16. On CPUs without fast bf16 support, those matrix multiplies are emulated and slower than float32.
3. The opening of an assistant turn (`<|im_start|>assistant\n` for ChatML). Without it the model may continue the user's message, or start an assistant turn in its own way, instead of answering.
4. It inserts a default system prompt when none is given, and wraps every message in `<|im_start|>role … <|im_end|>` markers (plus the assistant opener with `add_generation_prompt`).
5. It holds the default decoding settings. If one model's defaults are greedy and another's sample at temperature 0.6, you're comparing decoding strategies, not models.
6. Expected if you're loading a base model to fine-tune for classification: the head is new and randomly initialised. A problem if you meant to load a fine-tuned classifier: then the head you wanted wasn't in the checkpoint.
7. Llama 3.1: over 700 million monthly active users at the release date means you must request a separate licence from Meta. Plus the acceptable-use policy and attribution terms. Qwen3.5-9B: Apache-2.0, so no user threshold; keep the licence and notices.
8. The OSI definition requires enough detail about training data, and the code, to rebuild the model as well as use it. A licence on the weights alone doesn't provide that.

</details>

### Journal prompt

Pick a model you might actually use at work. Read its whole model card and licence, then write half a page:

- What does the card tell you about training data, evaluation and limitations?
- What's missing?
- Is there anything in the licence your legal team would need to see?
- Would you pin a revision, and how would you notice an upstream change?

### Study with NotebookLM

Create a **Week 15** notebook in NotebookLM (or Gemini Notebook, notebook.google.com). Add this session file, the [transformers documentation on chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating), the [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and the [Llama 3.1 community licence](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE).

Prompts:

- "Explain step by step what happens between calling `from_pretrained` and getting a model I can call. Where does each file in the repository get used?"
- "Quiz me on chat templates: give me three message lists and ask me to write the exact ChatML text the template would produce."
- "Summarise the obligations in the Llama 3.1 community licence as a checklist for a product team."

## Stretch goals (optional)

1. **Pin and diff.** Use `HfApi().list_repo_commits(MODEL_ID)` to list the repo's history, load the model at the first and the latest commit with `revision=`, and check whether the weights changed (compare a few tensors).
2. **bf16 vs fp32.** Generate 64 greedy tokens from the same prompt in both precisions. Do the tokens match? Where do they first diverge, and why?
3. **Templates side by side.** Render the same three-message conversation with the chat templates of two other models whose tokenizers you can download (for example `Qwen/Qwen3-0.6B` and `HuggingFaceTB/SmolLM3-3B`; only the tokenizer files are needed). What differs?

## Further reading

- Hugging Face, [Transformers documentation](https://huggingface.co/docs/transformers/index): "Loading models", "Chat templates" and "Generation strategies".
- Hugging Face, [Model cards](https://huggingface.co/docs/hub/model-cards) and [Licenses](https://huggingface.co/docs/hub/repositories-licenses) on the Hub.
- Allal et al., [SmolLM2: When Smol Goes Big](https://arxiv.org/abs/2502.02737) (2025): how the model you used today was trained.
- Open Source Initiative, [The Open Source AI Definition 1.0](https://opensource.org/ai/open-source-ai-definition).
- Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (2019).

## New terms

Hugging Face Hub repository, `config.json`, Auto classes, model head, load report (missing and unexpected keys), revision pinning, bfloat16 (bf16), special tokens, ChatML, chat template, generation prompt, default system prompt, generation config, pipeline, parity test (for inference paths), model card metadata, base model (lineage), open weights vs open source, Apache-2.0, MIT licence, Llama community licence, gated model, acceptable-use policy
