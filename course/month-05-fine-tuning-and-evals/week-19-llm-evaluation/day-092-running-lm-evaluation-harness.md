# Day 92 — Running standard benchmarks with `lm-evaluation-harness`

> **Month 5 · Week 19 · Session 92 of 120** · ~2 hours
> **Prerequisites:** Day 91 (multiple-choice scoring, `acc` and `acc_norm`, error bars); Day 84 (the `triage-v1` adapter and its 0.765 eval accuracy); Day 87 (LoRA adapters and merging)
> **You will leave with:** lm-evaluation-harness runs reproduced digit for digit by your own scorer, a custom harness task for issue triage in both multiple-choice and generation form, a habit of reading per-sample logs, and the commands to run real benchmarks on a GPU

## Learning objectives

- **Explain** how lm-evaluation-harness turns a task into requests (`loglikelihood`, `loglikelihood_rolling`, `generate_until`) and the requests into metrics.
- **Run** standard tasks from the CLI and from Python with `simple_evaluate`, and **explain** what `--limit`, `--num_fewshot`, `--apply_chat_template` and `--log_samples` change.
- **Verify** a harness number against an independent implementation.
- **Write** a custom task in YAML, including a generation task with an output filter, and **validate** it.
- **Choose** a model backend (`hf`, `vllm`, an OpenAI-compatible server) for a real evaluation, and say which task types each supports.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 91 |
| 0:10–0:45 | Learn | Harness architecture; task YAML; the flags that change your number; backends |
| 0:45–1:45 | Build | Reproduce Day 91 → custom triage tasks → base vs adapter → read the samples |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What's the difference between `acc` and `acc_norm`, and why does the harness normalise by characters rather than tokens?
2. On Day 91, a lettered-option format dropped SmolLM2-135M to chance on ARC-Easy. What does that tell you about comparing two published numbers for the same model?
3. On Day 84 you evaluated `triage-v1` two ways, `predict_rank` and `predict_generate`. What does each measure?

<details>
<summary>Answers</summary>

1. `acc` picks the choice with the highest total log-probability, which penalises long answers. `acc_norm` divides by the length first. Characters don't depend on the tokenizer, so two models with different tokenizers are normalised the same way.
2. Two numbers are only comparable if they used the same prompt format, metric, number of few-shot examples and task version. Otherwise the gap can be entirely due to formatting.
3. `predict_rank` compares the next-token probabilities of the four label words, so the model can only pick a valid label. It measures what the model knows. `predict_generate` decodes freely and parses the reply, so it measures knowledge *and* whether the model follows the output format.

</details>

## Learn (35 min)

### 1. What the harness is

[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (often just "lm-eval" or "the harness"), from EleutherAI, is the most widely used open-source framework for running language-model benchmarks. Hugging Face's Open LLM Leaderboard ran on it, many model cards quote numbers from it, and it ships configs for thousands of tasks (`lm-eval ls tasks` lists them; the 0.4.13 release we use knows over 14,000 task and group names, counting every MMLU subject and language variant separately).

Its value is standardisation. A task config fixes the dataset, split, prompt, answer format, few-shot examples, metric and a version number. When two people run the same task version on the same model with the same flags, they should get the same number. Most of today is about the flags that break that promise.

### 2. Tasks become requests; requests become metrics

Every task declares an `output_type`, and the harness turns each document into one or more **requests** of three kinds:

| Request type | What the model must return | Used by |
| --- | --- | --- |
| `loglikelihood` | log P(continuation \| context), and whether it's the greedy continuation | `multiple_choice` tasks: ARC, HellaSwag, MMLU |
| `loglikelihood_rolling` | log P(whole text), in windows | `loglikelihood_rolling` tasks: perplexity on WikiText |
| `generate_until` | generated text, stopped at given strings or a token limit | `generate_until` tasks: GSM8K, IFEval, HumanEval |

The **model backend** only has to implement those three methods. That's why the same task runs on a local Hugging Face model, a vLLM engine or a remote API, and also why some backends can't run some tasks. A chat-completions API returns generated text but not the log-probabilities of a prompt you supply, so with `local-chat-completions` or `openai-chat-completions` you can only run `generate_until` tasks.

After the model answers, the harness applies **filters** to generated text (lowercase it, extract the answer with a regex, take the first of several samples), computes per-document **metrics** (`acc`, `exact_match`, `f1`, …), and **aggregates** them (usually the mean), with a standard error from the bootstrap or the binomial formula.

### 3. Anatomy of a task YAML

Here's the multiple-choice triage task you'll run today, `labs/week_19/lm_eval_tasks/issue_triage/issue_triage_mc.yaml`:

```yaml
task: issue_triage_mc
dataset_path: json
dataset_kwargs:
  data_files:
    test: labs/week_19/output/issue_triage_eval.jsonl
test_split: test
output_type: multiple_choice
doc_to_text: "Title: {{title}}\n\n{{body}}"
doc_to_choice: ["bug", "feature", "docs", "question"]
doc_to_target: "{{label}}"
target_delimiter: ""
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
```

- `dataset_path` and `dataset_kwargs` are passed to `datasets.load_dataset`. Here it reads a local JSON Lines file. For a Hub dataset you'd write its name (`allenai/ai2_arc`) and `dataset_name` (`ARC-Easy`).
- `doc_to_text`, `doc_to_choice` and `doc_to_target` are Jinja templates over each document's fields. `doc_to_target` may be an index or, as here, the text of the right choice.
- `target_delimiter` is the string between the context and each choice. The default is a space, which suits "Answer: Paris". In a chat template the assistant's turn starts on a fresh line, so we set it to empty; with a space, every choice would start with a space token the fine-tuned model never produced.
- `metadata.version` matters: bump it whenever you change the prompt, so old and new numbers aren't silently compared.

The generation version replaces the choices with `output_type: generate_until`, `generation_kwargs` (stop strings and `max_gen_toks`) and a filter pipeline:

```yaml
filter_list:
  - name: first_word
    filter:
      - function: lowercase
      - function: regex
        regex_pattern: "(bug|feature|docs|question)"
        fallback: "invalid"
      - function: take_first
metric_list:
  - metric: exact_match
```

The filter's `name` becomes part of the metric key: you'll read the score as `exact_match,first_word`. A task can have several filter pipelines (for example strict and flexible answer extraction for GSM8K), each producing its own score.

### 4. The flags that change your number

| Flag | What it does | Why it matters |
| --- | --- | --- |
| `--limit N` | Evaluates only the first N documents per task (or a fraction if N < 1) | For debugging only. A limited score isn't comparable with anyone's full score, and the first N items aren't a random sample |
| `--num_fewshot K` | Puts K solved examples before each question | Many reported numbers are 5-shot; 0-shot and 5-shot scores differ a lot |
| `--apply_chat_template` | Wraps the prompt in the model's chat template | Usually needed for instruct models; changes scores substantially, in either direction |
| `--fewshot_as_multiturn` | With a chat template, presents few-shot examples as previous turns | The common setting for chat models with few-shot |
| `--system_instruction` | Adds a system message | Part of the prompt, so part of the result |
| `--gen_kwargs` | Overrides generation settings (temperature, max tokens) | Sampling makes a generation score random |
| `--log_samples` + `--output_path` | Saves every document, raw response, filtered response and per-item metric | You can't debug or do paired statistics without it |
| `--seed` | Seeds Python, NumPy, torch and the few-shot sampler | Few-shot example choice is random |

When you report a harness number, report the harness version, the task version, the model revision and *all* of these flags. The harness writes most of this to the results JSON for you; keep that file with the number.

### 5. Choosing a backend for real runs

| Backend | When to use it | Notes |
| --- | --- | --- |
| `hf` | Local Transformers models, including `peft=<adapter>` and `dtype=` | Simple and exact; slow for big runs. `batch_size=auto` finds the largest batch that fits |
| `vllm` | Large models and long generation tasks on a GPU | Much faster for `generate_until`. Supports tensor parallelism and LoRA adapters through `model_args` |
| `sglang` | Same role as vLLM, with the SGLang engine | |
| `local-completions` | Any OpenAI-compatible *completions* server (vLLM, SGLang, llama.cpp) | Supports log-likelihood tasks only if the server returns prompt log-probabilities |
| `local-chat-completions`, `openai-chat-completions` | A chat API | `generate_until` tasks only |

> **Not executed in the reference run:** requires an NVIDIA GPU with about 16 GB of memory and the `vllm` extra. Expected behaviour per the [harness README](https://github.com/EleutherAI/lm-evaluation-harness): a full (no `--limit`) run of the instruction-following and maths tasks on a 1.7B model, with results and samples written to `results/`.
>
> ```bash
> lm-eval run --model vllm \
>   --model_args pretrained=Qwen/Qwen3-1.7B,dtype=bfloat16,gpu_memory_utilization=0.8 \
>   --tasks leaderboard_ifeval,gsm8k --apply_chat_template --fewshot_as_multiturn \
>   --batch_size auto --log_samples --output_path results/
> ```

A sizing rule of thumb: log-likelihood tasks cost one forward pass per choice, so MMLU (about 14,000 questions × 4 choices) is about 56,000 short forward passes, which takes minutes on a modern GPU for a small model. Generation tasks cost one forward pass per generated *token*, so GSM8K with chain-of-thought answers of a few hundred tokens is far more expensive per item. On a rented cloud GPU at a few dollars an hour, a standard suite for a 1–2B model costs a few dollars; for a 70B model across several GPUs it's tens to hundreds.

Some tasks have extra requirements. HumanEval and MBPP *execute model-generated code*, so the harness refuses to run them unless you pass `--confirm_run_unsafe_code`. Run those only in a disposable sandbox such as a container with no credentials and no network.

## Build (60 min)

Run the lab from the repository root, because the task YAMLs use a path relative to it:

```bash
uv run python labs/week_19/day_092_lm_eval.py
```

It took between 3 and 5 minutes on our shared reference host.

### Step 1 — Reproduce Day 91 through the harness (10 min)

The script calls `lm_eval.simple_evaluate`, the Python entry point behind the CLI:

```python
arc = lm_eval.simple_evaluate(
    model="hf",
    model_args=f"pretrained={MODEL},dtype=float32",
    tasks=["arc_easy"],
    limit=150,
    batch_size=8,
    device="cpu",
)
```

Output from the reference run:

```text
lm-eval arc_easy (limit 150): acc=0.5000 ± 0.0410  acc_norm=0.4533 ± 0.0408  (44s)
Day 91 hand-written scorer:   acc=0.5000           acc_norm=0.4533
```

They agree to four decimal places, because yesterday's scorer did exactly what the harness does. This is the most useful habit from today: **check a harness number against an independent implementation on a small slice before trusting it at scale.** When numbers disagree, the cause is nearly always a prompt detail, such as a missing space, a different `target_delimiter`, or a chat template applied on one side only.

Two things in the log are worth noticing. The harness warns that SmolLM2-135M-Instruct "appears to be an instruct or chat variant but chat template is not applied". It's right; we're deliberately matching the plain-text `arc_easy` prompt. And the standard error of ±0.041 is the binomial one from Day 91. With `--limit 150` it's large, and you shouldn't quote this as SmolLM2's ARC-Easy score.

### Step 2 — Register and validate the custom tasks (10 min)

The script exports the 149 decontaminated eval issues to `labs/week_19/output/issue_triage_eval.jsonl`, then points a `TaskManager` at the task folder:

```python
tm = TaskManager(include_path=str(TASK_DIR))
```

The CLI equivalent validates the YAML before you spend compute on it:

```bash
uv run lm-eval validate --tasks issue_triage_mc,issue_triage_gen \
  --include_path labs/week_19/lm_eval_tasks
```

```text
Validating tasks: ['issue_triage_mc', 'issue_triage_gen']
All tasks found and valid
```

`labs/week_19/test_lm_eval_tasks.py` checks the same registration in CI, and also that the task's choices and regex still match the label set in `labs/week_17/issues.py`. If someone adds a fifth label, that test fails instead of the eval silently scoring the new label as wrong.

### Step 3 — Base model versus adapter, two ways (20 min)

Both models run both tasks with the same chat template and the same system prompt our own code uses:

```python
res = lm_eval.simple_evaluate(
    model="hf",
    model_args=f"pretrained={MODEL},dtype=float32,peft={adapter}",
    tasks=["issue_triage_mc", "issue_triage_gen"],
    task_manager=tm,
    apply_chat_template=True,
    system_instruction=SYSTEM_PROMPT,
    log_samples=True,
    ...
)
```

The `peft=` argument loads a LoRA adapter on top of the base model, so you don't need to merge it first. Results:

```text
base              mc acc=0.3758 ± 0.0398   gen exact_match=0.0000 ± 0.0000   (61s)
triage-v1 (LoRA)  mc acc=0.7651 ± 0.0348   gen exact_match=0.7651 ± 0.0348   (74s)
Day 84's own evaluation of the same model on the same 149 issues: base 0.376 (rank), triage-v1 0.765 (generation)
```

Now read what agrees and what doesn't:

- **The harness reproduces Day 84 exactly.** Base 0.376 by ranking and adapter 0.765 by generation are the numbers our own code produced in Week 17. Three independent implementations, Day 84's code, the harness and (on Day 94) Inspect, agree on the same items. That's what makes an eval trustworthy enough to gate a release.
- **The base model's two scores tell different stories.** Ranked over four labels it gets 37.6%, better than the 25% chance level, so it knows a little about triage. Asked to *generate*, it scores zero, because it doesn't follow the one-word format at all. Both are true; they measure different things. Report the one that matches how the model will be used, which for a bot posting labels is generation.
- **For the adapter, both methods agree.** Fine-tuning taught the format so completely that the free reply is always the label it ranks highest.

### Step 4 — Read the samples (10 min)

`log_samples=True` keeps every document with its raw and filtered responses:

```text
base: 145/149 generations had no label word
  target=docs      raw='The dashboard example in' -> 'invalid'
  target=bug       raw='The issue is with'    -> 'invalid'
  target=feature   raw="Here's a revised"     -> 'invalid'
triage-v1 (LoRA): 0/149 generations had no label word
  target=docs      raw='docs'                 -> 'docs'
```

The base model starts writing an answer in prose and runs out of its 4-token budget. Four of its replies did contain a label word, and all four were wrong. Without the samples you'd see "0.0000" and might suspect a bug in the filter. With them you can see the filter is working and the model really isn't following the format.

When you run from the CLI with `--output_path`, the samples go to a `samples_<task>_<timestamp>.jsonl` file next to `results_<timestamp>.json`, in a folder named after the model (our adapter run went to `labs__week_17__output__adapters__triage-v1/`). Keep both files with every number you report.

### Step 5 — The CLI version (10 min)

The script prints the CLI equivalents. Run the adapter evaluation from the shell once, to see the results table the harness prints:

```bash
uv run lm-eval run --model hf \
  --model_args pretrained=HuggingFaceTB/SmolLM2-135M-Instruct,peft=labs/week_17/output/adapters/triage-v1 \
  --include_path labs/week_19/lm_eval_tasks --tasks issue_triage_mc,issue_triage_gen \
  --apply_chat_template \
  --system_instruction "Triage this GitHub issue. Reply with one label: bug, feature, docs, question." \
  --log_samples --output_path labs/week_19/output/lmeval
```

Then open the results JSON and find the `configs` section. It records the full task config, including `doc_to_text`, `target_delimiter`, the filters and the task version. That's the record that lets someone reproduce your number.

> **In production:** put custom harness tasks in version control beside the model code, as here, and run a small `--limit` smoke test of them in CI on every change (Day 94). Run the full suite on a GPU runner when a candidate model is ready, store the results JSON and samples as build artifacts, and compare against the previous release with paired statistics (Day 97).

## Reflect (15 min)

### Check your understanding

1. Why can't you run `arc_easy` through `local-chat-completions`?
2. A colleague reports "ARC-Easy 0.50" for SmolLM2-135M from a run with `--limit 150`. What's wrong with quoting that number?
3. Why did we set `target_delimiter: ""` in the triage tasks?
4. The base model scored 0.376 on `issue_triage_mc` and 0.000 on `issue_triage_gen`. Which is "its" triage accuracy?
5. What would you check first if the harness and your own scorer disagreed by 3 points on the same items?

<details>
<summary>Answers</summary>

1. `arc_easy` is a multiple-choice task, so it needs `loglikelihood` requests: the log-probability of each choice given the prompt. Chat-completions APIs return generated text, not the log-probabilities of text you supply.
2. `--limit` takes the *first* 150 documents, which aren't a random sample, and 150 items give a standard error of about 4 points. It's not comparable with full-set numbers from anyone else. It's fine for a smoke test or a parity check.
3. Inside a chat template the assistant's reply starts at the beginning of a turn, and the fine-tuned model was trained to produce `bug`, not ` bug`. The default space delimiter would score a token sequence the model never learned, and lower its scores for a formatting reason.
4. Both, for different questions. 0.376 says how much it knows when it's forced to choose a label; 0.000 says what happens if you deploy it as a bot that posts its reply. For a triage bot, generation is the relevant number.
5. The prompt, byte for byte: chat template on or off, system message, delimiter and whitespace, few-shot examples. Then the metric (`acc` vs `acc_norm`), and which documents were used (`--limit`, split). `--write_out` or `--log_samples` shows the exact prompts the harness built.

</details>

### Journal prompt

Pick one benchmark that matters for a model you use. Read its task YAML in the harness repository (`lm_eval/tasks/<name>/`). Write down the prompt, the metric, the number of shots and the filter. Would you change anything to make it more like how your team actually uses the model?

### Study with NotebookLM

Add to your **Week 19** notebook: this session file; the [lm-evaluation-harness README](https://github.com/EleutherAI/lm-evaluation-harness); the harness's [new task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md) and [interface docs](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md).

Prompts:

- "Explain the three request types in lm-evaluation-harness and which backends support each."
- "Walk me through writing a task YAML for a classification dataset on the Hugging Face Hub, with few-shot examples from the training split."
- "Quiz me on which CLI flags change a reported benchmark number."

## Stretch goals (optional)

1. **Few-shot triage.** Add `fewshot_split` and `num_fewshot: 3` to a copy of the multiple-choice task (with a training split in `data_files`), and run the base model with `--fewshot_as_multiturn`. How much of the adapter's gain does 3-shot prompting recover?
2. **A priority task.** Write `issue_triage_priority` (choices `p0`, `p1`, `p2`) and run it on the base model and the JSON adapter from Day 88.
3. **Paired statistics from samples.** Load the two `samples_issue_triage_gen_*.jsonl` files from base and adapter runs, align them by `doc_id`, and run Day 91's `paired_bootstrap_diff` on the per-item `exact_match` values.

## Further reading

- EleutherAI, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), especially the [new task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md) and the [task configuration guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md).
- Biderman et al., [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782) (2024): the harness authors on why reproducibility is hard.
- Hugging Face, [LightEval](https://github.com/huggingface/lighteval): an alternative harness from the team that ran the Open LLM Leaderboard.

## New terms

lm-evaluation-harness, task config (YAML), `loglikelihood` / `generate_until` requests, output filter, `--limit`, few-shot prompting (`--num_fewshot`), `fewshot_as_multiturn`, `target_delimiter`, model backend, `simple_evaluate`, per-sample log, parity check, vLLM
