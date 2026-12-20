# Day 88 — Fine-tuning for structured output, tool calling and classification

> **Month 5 · Week 18 · Session 88 of 120** · ~2 hours
> **Prerequisites:** Day 81 (chat templates); Day 84 (`FinetuneConfig`, `ensure_adapter` and rank-based evaluation); Day 87 (adapters)
> **You will leave with:** a LoRA adapter that always answers in valid JSON (JavaScript Object Notation), a constrained decoder that guarantees the schema, a tool-call validator, and a linear probe that beats every generative model you've trained this month

## Learning objectives

- **Fine-tune** a model to produce JSON that matches a schema, and **measure** parse rate, schema validity and per-field accuracy separately.
- **Implement** constrained decoding for choice fields, and **explain** how grammar-based decoders such as Outlines, XGrammar and llama.cpp grammars generalise it.
- **Describe** a tool with a JSON Schema, **render** it with a tool-aware chat template, and **validate** a model's tool calls.
- **Compare** three ways to build a classifier from an LLM: generate a label, score label tokens, or train a classification head.
- **Choose** between them for a production task, given accuracy, latency and output guarantees.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 87 |
| 0:10–0:45 | Learn | Structured output; constrained decoding; tool calling; classification heads |
| 0:45–1:45 | Build | JSON adapter → constrained decoding → tool calls → linear probe and SEQ_CLS |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What does `merge_and_unload` return, and how did you check it was correct?
2. Why can't you trust the SLERP merge's 0.859 eval accuracy as an estimate of its real accuracy?
3. Why did the TF-IDF student trained on the teacher's soft labels score below the teacher?

<details>
<summary>Answers</summary>

1. A plain `LlamaForCausalLM` with $W + \frac{\alpha}{r}BA$ folded into each targeted weight. Its label logits matched the adapter model's to within about $3 \times 10^{-5}$.
2. You picked $t = 0.5$ out of several options *because* it scored best on eval, so part of its margin is luck (selection bias). Measure it once on an untouched test split.
3. Distillation teaches the student to imitate the teacher, so it inherits the teacher's mistakes. A teacher at 0.765 accuracy caps the student near that level.

</details>

## Learn (35 min)

### 1. Structured output is a contract

When an LLM's output feeds code (a label applied by a bot, a ticket created by a workflow), its format is a contract: these fields, these types, these allowed values, nothing else. Today's contract, in Pydantic:

```python
class TriageJSON(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["bug", "feature", "docs", "question"]
    priority: Literal["p0", "p1", "p2"]
```

Measure three things separately, because they fail separately:

1. **Parse rate**: is the output JSON at all?
2. **Schema validity**: does it have the right fields, types and allowed values?
3. **Field accuracy**: is each value *correct*?

There are three ways to get valid output, and they combine:

| Approach | Guarantees validity? | Cost |
| --- | --- | --- |
| Prompting ("Reply with JSON…") plus retries | no | cheap; works well with large models |
| **Fine-tuning on the format** | no, but close to 100% in practice | a training run; the format is "baked in" |
| **Constrained decoding** | yes, by construction | inference-time work; needs control of the decoder |

### 2. Constrained decoding

At each generation step, a model produces logits over the whole vocabulary. **Constrained decoding** masks every token that can't lead to a valid output, then picks among the rest. For a JSON skeleton with choice fields, it's simple: write `{"label": "` yourself, let the model choose only among the four labels, write `", "priority": "`, choose among the three priorities, and close the brace. Today's `choose()` does exactly that. It scores each allowed option by the sum of its token log-probabilities, so options that span several tokens (like `p0`, which SmolLM2 splits into `p` + `0`) are handled correctly.

General-purpose libraries compile a JSON Schema or a grammar into a token-level state machine: Outlines, XGrammar, llguidance, and llama.cpp's GBNF grammars. Serving engines expose them as "structured outputs" or "JSON mode". vLLM accepts a JSON Schema per request, and OpenAI's and Azure OpenAI's Structured Outputs do the same on hosted models.

Constrained decoding guarantees *form*, never *content*. A model that doesn't know the answer will now give a confidently formatted wrong one. Some research also finds that forcing a format too early can hurt reasoning quality. That's why a common pattern is "think freely, then emit constrained JSON".

### 3. Tool calling is structured output with a schema per tool

**Tool calling** (function calling) asks the model to emit a structured request (a function name plus arguments) that your code executes:

1. Describe each tool with a JSON Schema. `transformers.utils.get_json_schema(fn)` builds one from a Python function's type hints and Google-style docstring.
2. The **chat template** renders the tool list into the prompt. Each model family has its own format: Qwen3 uses a `<tools>` block in the system prompt and expects `<tool_call>{...}</tool_call>` back. Not every template supports tools; SmolLM2's doesn't.
3. Parse the call, **validate the arguments against the schema**, execute it, and send the result back as a `tool` message (Qwen3's template renders it as `<tool_response>`).
4. The model writes its final answer.

Fine-tuning for tool use means training on conversations that contain `tool_calls` and `tool` messages, rendered with the *same* template you'll serve with. TRL's `SFTTrainer` accepts a `tools` column for this. Most failures in production are argument errors, such as a wrong name, a wrong type or a missing required field, so validate every call before executing it. That matters even more when a tool has side effects: Day 95 covers prompt injection through tool outputs.

### 4. Three ways to classify with an LLM

| | Generate the label | Score the label tokens (rank) | Classification head |
| --- | --- | --- | --- |
| How | `generate()` and parse the text | one forward pass; compare the logits of the label tokens | a linear layer on the final hidden state; train it (and optionally LoRA) with cross-entropy |
| Output always valid? | no | yes | yes |
| Gives probabilities? | not directly | yes | yes |
| Cost per item | several forward passes | 1 forward pass | 1 forward pass |
| Library | any | Day 84's `predict_rank` | `AutoModelForSequenceClassification`, PEFT `task_type="SEQ_CLS"` |

A **linear probe** is the cheapest kind of head: freeze the whole LLM, extract the hidden state at the last token for each example, and fit logistic regression. It answers a useful question: does the model's representation already separate the classes, before any fine-tuning?

> **In production:** if the task really is classification (a closed set of labels), use a classification head or a classical model, not generation. You get calibrated probabilities you can threshold ("auto-label only if p > 0.9, otherwise ask a human"), one forward pass per item, and no parsing. Save generation for outputs that really are open-ended.

## Build (60 min)

The reference solution is [`labs/week_18/day_088_structured_output.py`](../../../labs/week_18/day_088_structured_output.py). The helpers are in [`labs/week_18/structured.py`](../../../labs/week_18/structured.py), tested in [`labs/week_18/test_structured.py`](../../../labs/week_18/test_structured.py).

```bash
uv run python labs/week_18/day_088_structured_output.py
uv run pytest labs/week_18/test_structured.py
```

This lab is over the usual 2-minute budget. On the shared reference host it took about 7 minutes to train the JSON adapter (once; it's cached in `labs/week_17/output/adapters/triage-json`) and about 10 minutes for the evaluations. To keep it shorter, every evaluation uses the same 64 eval issues.

### Step 1 — Fine-tune for JSON (15 min)

Day 81's `to_messages(row, fmt="json")` already produces a system prompt that asks for JSON, and the target `{"label": "feature", "priority": "p2"}`. Train with `FinetuneConfig(fmt="json", max_steps=30, max_length=192)`, the same recipe as Day 84 with a longer maximum length. Then write `parse_triage_json(text)`. It returns the parsed object and a status: `ok`, `invalid_json` or `schema_error`.

```text
adapter ready: triage-json (424s)
training target example: {"label": "feature", "priority": "p2"}
base                         valid=0.000  label acc=0.000  priority acc=0.000  {'invalid_json': 64}  (33s)
                             e.g. 'The issue is with the `retry` parameter in the `export` command. It should be set to 0,'
json adapter                 valid=1.000  label acc=0.609  priority acc=0.516  {'ok': 64}  (29s)
                             e.g. '{"label": "feature", "priority": "p1"}'
```

**What just happened?** Thirty LoRA steps took the format from 0% to 100% valid: the base model just chats, and the adapter always emits the exact schema. *Validity* was easy; *accuracy* wasn't. Label accuracy is 0.609, and priority accuracy is 0.516 against a base rate of 0.469 for always answering `p1`. On these same 64 issues, the label-only `triage-v1` adapter scores 0.734 with rank-based evaluation. Asking for two fields with the same 30 steps diluted the training signal for each.

### Step 2 — Constrained decoding (15 min)

Write `choose(tok, model, prefix, options)` and `constrained_triage(tok, model, row)`. The prefix check in `choose` is important. If an option's first token would merge with the last token of the prefix (BPE tokenizers do this), the scores would be meaningless, so `choose` raises an error instead. Then run all four combinations:

```text
base + constrained           valid=1.000  label acc=0.484  priority acc=0.156  {'ok': 64}  (164s)
                             e.g. '{"label":"feature","priority":"p0"}'
json adapter + constrained   valid=1.000  label acc=0.609  priority acc=0.516  {'ok': 64}  (193s)
                             e.g. '{"label":"feature","priority":"p1"}'
priority base rates in eval: {'p1': 0.469, 'p2': 0.375, 'p0': 0.156}
```

**What just happened?**

- **The base model is now 100% valid and still useless.** Its priority accuracy of 0.156 is exactly the share of `p0` in the eval sample: it chose `p0` every time. This is constrained decoding's trap in one line: perfect form, no knowledge.
- **The adapter gives identical answers with or without constraints.** It was already always valid, and at each slot its favourite option was the same one the free decoder picked. So constraining it costs latency (193 s against 29 s here, because our simple `choose` runs one forward pass per option) and buys only the *guarantee*.

That guarantee is worth having when automation acts on the output. Production decoders apply the mask inside generation, so they add almost no latency.

### Step 3 — Tool calling (15 min)

Describe a tool with a plain Python function:

```python
def add_labels(issue_number: int, labels: list[str]) -> dict:
    """Add labels to a GitHub issue.

    Args:
        issue_number: The issue number.
        labels: Labels to add, for example ["bug"].
    """
```

`get_json_schema(add_labels)` turns the type hints and docstring into a schema (`issue_number` is `integer`, `labels` is an `array` of `string`, both required). SmolLM2's template has no tool support (`SmolLM2's chat template mentions tools: False`), so the lab renders a full tool conversation with Qwen3-0.6B's tokenizer. Only the 11 MB tokenizer files are downloaded, not the model:

```text
<|im_start|>system
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "add_labels", "description": "Add labels to a GitHub issue.", ...}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
...
<|im_start|>assistant
<tool_call>
{"name": "add_labels", "arguments": {"issue_number": 42, "labels": ["bug"]}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"ok": true}
</tool_response><|im_end|>
```

Write `parse_tool_calls(text, tools)`. It extracts each `<tool_call>` block and checks the name, the required arguments, any unexpected arguments, and the types:

```text
[{'name': 'add_labels', 'arguments': {'issue_number': 42, 'labels': ['bug']}, 'errors': []}]
[{'name': 'add_labels', 'arguments': {'issue': 42, 'labels': 'bug'}, 'errors': ["missing argument 'issue_number'", "unexpected argument 'issue'", "argument 'labels' should be array"]}]
```

**What just happened?** The template, not the model, defines the wire format for tools. Notice that the tool result comes back as a *user* turn wrapped in `<tool_response>`. If you fine-tune with one template and serve with another, tool calling breaks silently. The second call shows the three most common real failures, all caught before anything executes.

> **Not executed in the reference run:** fine-tuning SmolLM2-135M for tool calling. Its template has no tool format, and at 135M parameters it can't reliably follow one. Expected behaviour per the [TRL SFT documentation on tool calling](https://huggingface.co/docs/trl/sft_trainer#tool-calling-with-sft): train Qwen3-0.6B or larger on conversations with a `tools` column using the Day 84 cloud recipe, then report parse rate, argument validity and call accuracy with `parse_tool_calls`.

### Step 4 — Classification heads (15 min)

**A linear probe.** Write `last_token_features(tok, model, prompts)`, which returns the final hidden state at the last prompt token (576 numbers for SmolLM2). Fit `LogisticRegression` on 160 training issues the adapters never saw, then evaluate on the same 64 eval issues:

```text
linear probe on frozen SmolLM2 features: accuracy=0.953  macro-F1=0.951  (85s)
```

**What just happened?** This is the headline of the day. With the LLM completely frozen and only 160 examples, a logistic regression on its features scores **0.953**, against 0.734 for the generative LoRA adapter on the same issues. The knowledge was already in the base model's representation. What 30 steps of SFT struggled with was turning that knowledge into the right *next token*. When the output space is a closed set of labels, the head is the better tool.

**A fine-tunable head.** PEFT's sequence-classification recipe adds a new `score` layer and trains it in full alongside LoRA:

```python
clf = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=4, id2label=..., label2id=...)
clf.config.pad_token_id = tok.pad_token_id      # the head reads the last non-padding token
clf = get_peft_model(clf, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
```

```text
score.weight | MISSING |
SEQ_CLS + LoRA: 463,104 trainable of 134,980,416 (the new 'score' head is trained in full via modules_to_save)
modules_to_save: ['classifier', 'score', 'pre_classifier']
  step 0: loss=2.634  logits shape=(16, 4)
  step 1: loss=1.982  logits shape=(16, 4)
  step 2: loss=1.490  logits shape=(16, 4)
```

**What just happened?** The load report says `score.weight` is `MISSING`. That's expected: the head is new and randomly initialised. With `task_type="SEQ_CLS"`, PEFT automatically adds the usual head names to `modules_to_save`, so the head trains in full and is saved with the adapter. Forget the task type and the head stays random and isn't saved, which is a classic silent bug. Three steps confirm that the loss falls and the output has shape `(batch, 4)`. A full run is Stretch goal 1.

## Reflect (15 min)

### Check your understanding

1. Your JSON adapter is 100% valid on eval. Why do you still need constrained decoding or validation in production?
2. Why does `choose` score each option by the *sum* of token log-probabilities, and when would a *mean* be fairer?
3. The base model with constrained decoding scored 0.156 on priority. What happened, and what does it teach?
4. Name two things that break if you fine-tune for tool calling with one chat template and serve with another.
5. Why did a linear probe on frozen features beat the generative LoRA adapter so easily?

<details>
<summary>Answers</summary>

1. "Valid on eval" isn't "valid on every input": unusual issues, very long bodies, or prompt injection can break the format. When code acts on the output, you want a guarantee (constraints) or at least a check (validation plus a fallback).
2. The sum is the log-probability of the whole option, which is what "how likely is this answer" means. A sum penalises options with more tokens, so a mean (or length normalisation) is fairer when the options have very different lengths, such as free-text phrases.
3. It always chose `p0`, so its accuracy equals the share of `p0` issues. Constraints guarantee the form of an answer, never its correctness; always compare against base rates.
4. Any two of: the tool schemas are rendered in a different place or format; the expected call syntax differs (`<tool_call>` tags or a JSON field); tool results come back in a different role or wrapper; special tokens differ. The model then emits calls your parser doesn't recognise.
5. The base model's hidden states already separate the four labels well. The probe reads them directly and is trained with a loss over exactly the four classes. The generative adapter has to learn, in 30 steps, to turn that knowledge into one specific token out of 49,152.

</details>

### Journal prompt

Find one place at work where an LLM's output is parsed by code: a bot, a workflow or an integration. What happens today when the output is malformed? Write down which of the three approaches (fine-tune, constrain, validate and retry) you'd add, and why.

### Study with NotebookLM

Add to your **Week 18** notebook: this session file; the [Hugging Face chat templating guide on tool use](https://huggingface.co/docs/transformers/en/chat_extras); the [vLLM structured outputs documentation](https://docs.vllm.ai/en/latest/features/structured_outputs.html); the [PEFT sequence-classification guide](https://huggingface.co/docs/peft/en/task_guides/lora_based_methods).

Prompts:

- "Explain how a JSON Schema is compiled into a token mask during constrained decoding, with a small example."
- "Compare generating, rank-scoring and classification heads for a 20-label ticket router: accuracy, latency and failure modes."
- "Quiz me on the tool-calling loop: schema, template, call, validation, result, final answer."

## Stretch goals (optional)

1. **Train the head.** Train the SEQ_CLS + LoRA model for 60 steps on the 320-issue SFT subsample, and evaluate on all 149 eval issues. Does it beat the linear probe?
2. **More steps for JSON.** Retrain `triage-json` with 60 or 90 steps. How do label and priority accuracy change, and when does validity stop being the issue?
3. **A grammar.** Write a GBNF grammar for `TriageJSON` and test it with llama.cpp after Month 6 introduces it. Compare its output with `constrained_triage`.

## Further reading

- Willard and Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (2023): the Outlines approach to constrained decoding.
- Dong et al., [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100) (2024).
- Hugging Face Transformers, [Tool use and chat templates](https://huggingface.co/docs/transformers/en/chat_extras).
- vLLM, [Structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html).
- Tam et al., [Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442) (2024).

## New terms

structured output, schema validity, parse rate, constrained decoding (grammar-constrained generation), JSON Schema, tool calling (function calling), tool-aware chat template, linear probe, classification head (sequence classification), modules_to_save
