# Day 84 — Hands-on: LoRA fine-tune a small open model with TRL on a cloud GPU

> **Month 5 · Week 17 · Session 84 of 120** · ~2 hours
> **Prerequisites:** Day 81 (the clean triage splits and the prompt-completion format); Day 83 (LoRA, QLoRA and the memory calculator); Month 2 (training loops, learning rate schedules)
> **You will leave with:** a LoRA adapter for issue triage trained with TRL's `SFTTrainer`, a before/after evaluation that measures it honestly, and a tested-in-config QLoRA recipe for a larger model on a rented GPU, with real prices

## Learning objectives

- **Configure** supervised fine-tuning (SFT) with TRL 1.x: `SFTConfig`, `SFTTrainer`, a `peft` `LoraConfig`, and completion-only loss.
- **Recognise** the TRL defaults that are right for GPUs and wrong for CPUs (and vice versa).
- **Evaluate** a generative classifier two ways, by free generation and by ranking the label tokens, and report the invalid-output rate.
- **Compare** the fine-tuned model with a cheap classical baseline and draw an honest conclusion.
- **Choose** a cloud GPU for a larger QLoRA run and estimate what it costs.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 83 |
| 0:10–0:50 | Learn | SFT with TRL 1.x; key hyperparameters; evaluating a generative classifier; cloud GPUs and costs |
| 0:50–1:45 | Build | Baseline → LoRA fine-tune on CPU → after → classical baseline; read the cloud recipe |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. How many trainable parameters does LoRA add to SmolLM2-135M at $r = 8$ on all seven linear projections? (Day 83 printed it.)
2. Why do you initialise LoRA's $B$ matrix to zero?
3. What is completion-only (assistant-only) loss, and what would the model learn without it?
4. QLoRA needs which library, and which kind of hardware?

<details>
<summary>Answers</summary>

1. 2,442,240, about 1.78% of the model.
2. So that $BA = 0$ at step 0: the adapted model starts as an exact copy of the base model, and training moves it away gradually.
3. The loss is computed only on the answer tokens (here, one label word and the end-of-turn token); prompt tokens get the label −100 and are ignored. Without it, most of the gradient would go into predicting the issue text itself, which the model doesn't need to generate.
4. `bitsandbytes`, which needs an NVIDIA GPU with CUDA (Compute Unified Device Architecture). That's why today's CPU lab uses plain LoRA, and the QLoRA recipe is for a cloud GPU.

</details>

## Learn (40 min)

### 1. Supervised fine-tuning, the TRL way

**Supervised fine-tuning** (SFT) is next-token training on examples of the behaviour you want: here, an issue in the prompt and its label in the completion. Hugging Face **TRL** (Transformer Reinforcement Learning) wraps the `transformers` `Trainer` with everything SFT needs: chat templates, loss masking, packing, and PEFT integration. Three objects do the work:

```python
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

peft_config = LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")
args = SFTConfig(output_dir="out", max_steps=30, per_device_train_batch_size=8,
                 learning_rate=1e-3, completion_only_loss=True, max_length=160)
trainer = SFTTrainer(model=model, args=args, train_dataset=dataset,
                     processing_class=tokenizer, peft_config=peft_config)
trainer.train()
trainer.model.save_pretrained("adapter")      # saves only the adapter (about 10 MB)
```

- `SFTConfig` is a `TrainingArguments` subclass with SFT-specific fields.
- `SFTTrainer` accepts a model or a model ID, tokenizes the dataset with the tokenizer's chat template, and, when you pass `peft_config`, wraps the model with LoRA for you.
- The tokenizer is passed as `processing_class` (the old `tokenizer=` argument is gone).

The dataset you built on Day 81 is in the **conversational prompt-completion format**: each row has a `prompt` (system and user messages) and a `completion` (the assistant message). TRL renders the prompt with the generation prompt appended, renders prompt plus completion, and marks only the tokens after the shared prefix as trainable. That's `completion_only_loss=True`, the default for this format. The alternative is a `messages` column plus `assistant_only_loss=True`, which needs a chat template with `{% generation %}` markers. SmolLM2's and Qwen3's templates don't have them, which is one reason the prompt-completion format is the safer choice.

TRL 1.x defaults are chosen for GPUs. Know them, because they surprise people on CPUs and on older GPUs:

| `SFTConfig` field | TRL 1.x default | Why it matters |
| --- | --- | --- |
| `bf16` | `True` (unless `fp16` is set) | On a machine without a GPU, `SFTConfig` raises an error unless you set `use_cpu=True`, and BF16 (bfloat16) matrix multiplication is very slow on most laptop CPUs. A T4 GPU has no native BF16: PyTorch emulates it (slowly), so use `fp16=True` there |
| `activation_checkpointing` (formerly `gradient_checkpointing`) | `True` | Recomputes activations in the backward pass: much less memory, roughly 20% more compute (TRL's estimate). Turn it off on CPU for short runs |
| `learning_rate` | `2e-5` | Suited to *full* fine-tuning. LoRA usually wants 1e-4 to 2e-4, and very short runs like today's tolerate more |
| `max_length` | `1024` | Longer examples are truncated. Check your token lengths (Day 81) and set it explicitly |
| `completion_only_loss` | `None` (on for prompt-completion data) | Set it explicitly so a format change doesn't silently switch it off |

Two more `transformers` 5 renames bite when you copy older tutorials: `warmup_ratio` no longer exists (pass a float below 1 to `warmup_steps` instead), and `gradient_checkpointing` is a deprecated alias of `activation_checkpointing`.

> **Infra analogy.** `SFTConfig` is a Helm chart's `values.yaml`: most defaults are sensible for the platform it was written for, and a few are wrong for yours. You wouldn't deploy a chart without reading its values; don't train without printing your config. **Where it breaks:** TRL's defaults differ from the `transformers` `TrainingArguments` defaults they override (checkpointing on, BF16 on, learning rate 2e-5, logging every 10 steps), and defaults change between releases. The same script can behave differently after an upgrade without any code change. Pin versions and log the full config (Day 85).

### 2. The hyperparameters that matter

For LoRA SFT on a small dataset, a handful of settings decide most of the outcome:

- **Learning rate and schedule.** The most important knob. A short warm-up, then cosine decay to zero, is the common default.
- **Effective batch size** = per-device batch × gradient-accumulation steps × number of GPUs. Larger batches give smoother gradients; gradient accumulation gets you a large effective batch on a small GPU.
- **Steps or epochs.** With a few hundred examples, 1–3 epochs is typical. Watch the eval metric, not just the training loss: training loss keeps falling long after the model starts memorising.
- **LoRA rank and targets.** $r = 8$–$16$ on all linear layers is a strong default (Day 83).
- **Sequence length.** Memory and time scale with it; set it just above your longest real example.

Today's CPU run is deliberately tiny: 30 steps of 8 examples (240 examples seen, from a 320-example subsample of the clean training split), learning rate $10^{-3}$ with a 4-step warm-up and cosine decay, $r = 8$, $\alpha = 16$, all linear layers. A learning rate that high is only reasonable because the run is so short and the task so narrow.

### 3. Evaluating a generative classifier

A chat model answers in free text, so "accuracy" needs a definition. The lab measures two:

- **Generate:** greedy decoding for up to 4 new tokens, then take the first valid label word in the reply. Replies with no valid label count as wrong, and their share is the **invalid rate**. This is how the model behaves in production.
- **Rank:** read the next-token logits right after the prompt, compare the scores of the four label tokens, and pick the highest. The model can't produce an invalid answer, so this measures what it *knows* even when it doesn't follow the format. It's the same idea as the `multiple_choice` evaluation in lm-evaluation-harness (Day 92) and as constrained decoding (Day 88).

The gap between them is informative. A large gap means the model knows the answer but won't say it in the right format; fine-tuning usually closes it quickly.

Always report **macro-F1** alongside accuracy: the classes are imbalanced (bugs are about 38% of the eval split), and a model that always says "bug" gets 38% accuracy with a terrible macro-F1.

And always compare with a **cheap baseline**. A fine-tuned LLM that loses to logistic regression is a common, useful finding. The LLM may still be worth it (it handles free-form text, can explain itself, and can do several tasks at once), but you should know what you're paying for.

> **In production.** Freeze the eval split, the prompt, the decoding settings and the parsing rules together, and version them as one "eval spec". Changing any one of them changes the number. Week 20 turns this into a release gate.

### 4. Where to run the real thing

The CPU run is a rehearsal. A real fine-tune uses a bigger model on a GPU. The Day 83 memory calculator says a 1.7-billion-parameter model needs about 1.3 GB with QLoRA and 4.3 GB with LoRA (before activations), and an 8-billion-parameter model about 4.8 GB and 16.7 GB. Here are your options, with prices checked in December 2026 (they change often):

| Option | GPU | Price | Good for |
| --- | --- | --- | --- |
| Kaggle Notebooks | 2 × T4 (16 GB each) | Free, around 30 GPU-hours a week, 12-hour sessions | Qwen3-0.6B/1.7B QLoRA or LoRA; 8B QLoRA at short sequence lengths |
| Google Colab | T4 on the free tier (not guaranteed); better GPUs with paid compute units | Free tier, or Colab Pro at about $10/month for 100 compute units | Same as Kaggle; quick experiments |
| RunPod Community Cloud | RTX 4090 (24 GB) / A100 80 GB / H100 80 GB | About $0.34 / $1.39 / $2.69 per hour, billed per second | 8B QLoRA on a 4090; 8B LoRA on an A100 |
| RunPod Secure Cloud | RTX 4090 / A100 SXM / H100 SXM | About $0.89 / $2.19 / $4.39 per hour | The same, in vetted data centres |
| Azure Machine Learning or a VM | `Standard_NC24ads_A100_v4` (1 × A100 80 GB) | About $3.67/hour pay-as-you-go (East US) | Inside your company's cloud, with its networking and compliance |
| Hugging Face Jobs | Various | Pay per second (Day 89) | Running a training script without managing a machine |

A worked cost estimate. QLoRA on Qwen3-1.7B with our ~720 clean training issues is about 45 optimizer steps per epoch at an effective batch of 16. That's minutes on a T4, so the free tiers are enough. An 8B model with QLoRA on a rented RTX 4090: if you allow two hours for setup, a few epochs and evaluation, it's about $0.70 on Community Cloud or $1.80 on Secure Cloud. The same work on an Azure A100 VM is about $7.30. The GPU-hour rarely dominates; forgotten running instances do. Set an idle shutdown on every notebook and VM.

> **Not executed in the reference run:** the cloud recipe needs an NVIDIA GPU with CUDA and `bitsandbytes`; the reference host has neither. Its `SFTConfig` was validated by constructing it with TRL 1.20 on CPU. Expected behaviour per the [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer), the [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization) and the [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-1.7B).

The recipe is [`labs/week_17/day_084_cloud_qlora_recipe.py`](../../../labs/week_17/day_084_cloud_qlora_recipe.py). What changes from the CPU version:

- **4-bit loading:** `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=...)`, then `prepare_model_for_kbit_training`.
- **Precision:** BF16 where the GPU supports it (A100, H100, RTX 4090), FP16 on a T4.
- **Paged optimizer:** `optim="paged_adamw_8bit"`, QLoRA's third idea.
- **Normal LoRA hyperparameters:** $r = 16$, $\alpha = 32$, dropout 0.05, learning rate $2 \times 10^{-4}$, cosine schedule, one epoch.
- **Qwen3's chat template.** Qwen3 is a "thinking" model. Its template renders an empty `<think></think>` block before a non-thinking answer. Passing `chat_template_kwargs={"enable_thinking": False}` in each training row (TRL forwards it to `apply_chat_template`) puts that block in the prompt, so the loss covers only the label. You must then pass `enable_thinking=False` at inference too, or the model sees a context it was never trained on.

## Build (55 min)

The reference solution is [`labs/week_17/day_084_lora_finetune.py`](../../../labs/week_17/day_084_lora_finetune.py). The training recipe is `train_adapter` in [`labs/week_17/finetune.py`](../../../labs/week_17/finetune.py), and the inference helpers are in [`labs/week_17/triage.py`](../../../labs/week_17/triage.py), tested by [`labs/week_17/test_triage.py`](../../../labs/week_17/test_triage.py).

```bash
uv run python labs/week_17/day_084_lora_finetune.py
RETRAIN=1 uv run python labs/week_17/day_084_lora_finetune.py   # ignore the cached adapter
```

This lab is over the usual 2-minute budget. On the reference host, which was heavily shared with other jobs, each evaluation pass took about 3 minutes and training took 14 minutes. An idle machine is several times faster. The adapter is cached in `labs/week_17/output/adapters/triage-v1`, so re-runs, and the labs in Weeks 18–20 that reuse it, skip training.

### Step 1 — Baseline: the model before fine-tuning (10 min)

Write `predict_generate` and `predict_rank` in `triage.py`:

- Build prompts with `apply_chat_template(..., add_generation_prompt=True)` from Day 81's `to_messages(row, with_answer=False)`.
- Batch prompts of similar length, and **pad on the left** (`padding_side="left"`), so every prompt ends at position −1. For ranking, call the model with `logits_to_keep=1` (only the last position goes through the vocabulary projection) and read the logits of the four label tokens, which are single tokens in SmolLM2's vocabulary.

Evaluate the base model on the 149-issue clean eval split:

```text
eval split: 149 issues

== 1. Baseline (no fine-tuning) ==
  before generate accuracy=0.000  macro-F1=0.000  invalid=97.3%
  before rank     accuracy=0.376  macro-F1=0.141  invalid=0.0%
  sample replies: ['The dashboard example in', 'The issue is with', "Here's a revised"]
```

**What just happened?** The base model ignores the instruction and starts discussing the issue: 97% of its replies contain no label at all. Ranking shows what it "knows": 0.376 accuracy, which is almost exactly the share of bugs in the eval split. A macro-F1 of 0.141 confirms it's predicting "bug" for nearly everything. In short, a 135M-parameter model can't do this task zero-shot.

### Step 2 — Train the adapter (20 min)

Write `train_adapter(train_df, out_dir, cfg)` in `finetune.py`:

- Subsample 320 rows from Day 81's clean training split (seeded) and convert them with `to_prompt_completion`.
- Build the `LoraConfig` and `SFTConfig` from a `FinetuneConfig` dataclass. On CPU, set `use_cpu=True`, `bf16=False` and `activation_checkpointing=False`, and load the model in float32 explicitly (the checkpoint is BF16).
- Set `completion_only_loss=True`, `max_length=160`, `logging_steps=5`, `save_strategy="no"`.
- After training, save the adapter and tokenizer, and write `train_summary.json` with the config, parameter counts, loss history and wall-clock time.

`ensure_adapter("triage-v1")` trains only if the adapter isn't there yet:

```text
== 2. LoRA fine-tune with TRL SFTTrainer ==
  config: {'r': 8, 'lora_alpha': 16, 'learning_rate': 0.001, 'max_steps': 30, 'batch_size': 8, 'n_train': 320}
[ensure_adapter] training triage-v1 (first use only)...
  trainable params: 2,442,240 of 136,957,248 | train time 834.8s
  loss: [(5, 5.711), (10, 1.02), (15, 0.517), (20, 0.368), (25, 0.403), (30, 0.258)]
  adapter files: ['adapter_config.json', 'adapter_model.safetensors']
  adapter_model.safetensors: 9.8 MB (the base model is ~540 MB in float32)
```

During training, TRL also prints a log line every 5 steps with `loss`, `grad_norm`, `learning_rate`, `entropy` and `mean_token_accuracy` (the share of answer tokens predicted correctly, which reached 0.91 by step 30).

**What just happened?** The trainable parameter count matches Day 83's hand calculation exactly. The loss is the cross-entropy on the answer tokens only. It starts high (5.7: the model puts very little probability on a bare label word) and falls fast, because the format is easy to learn. The small bump at step 25 is batch-to-batch noise. The whole result is a 9.8 MB adapter on top of an unchanged base. The loss curve is in `output/day084_loss.png`.

### Step 3 — After fine-tuning (10 min)

Load the base with the adapter (`PeftModel.from_pretrained`) and run the same two evaluations:

```text
== 3. After fine-tuning ==
  after  generate accuracy=0.765  macro-F1=0.736  invalid=0.0%
  after  rank     accuracy=0.765  macro-F1=0.736  invalid=0.0%
  sample replies: ['docs', 'bug', 'feature']
```

**What just happened?** Thirty steps took generation accuracy from 0 to 0.765 and macro-F1 from 0.141 (ranking) to 0.736. Every reply is now a bare label, so generate and rank agree exactly: the model's first token is always its top-ranked label. That's a real, measurable improvement. It's also what a quick run on a probe gave on the raw (uncleaned) eval split: 0.775, so the number is stable across splits.

### Step 4 — The honest comparison (10 min)

```text
== 4. For context: TF-IDF + logistic regression on all 723 training issues ==
  tfidf           accuracy=0.953  macro-F1=0.955

wrote output/metrics/day084.json and output/day084_loss.png
```

**What just happened?** A term frequency–inverse document frequency (TF-IDF) plus logistic regression model, trained in under a second on *all* 723 clean training issues, beats the fine-tuned LLM by almost 20 points. That isn't a failure of the lab; it's the most important result of the day. Our synthetic issues are keyword-heavy ("traceback", "would be great if", "how do I"), which is exactly what TF-IDF exploits. The LLM saw only 240 examples on a 135M-parameter model for 30 steps. On real issues, which are messier, mix intents and use vocabulary the training set never saw, the balance shifts towards LLMs, and larger models fine-tuned for longer close the gap. But you only know where the balance lies if you measure the cheap baseline every time.

The metrics file `output/metrics/day084.json` holds both evaluations and the TF-IDF result. Day 85 logs it all to MLflow.

### Step 5 — Read the cloud recipe (5 min)

Open [`day_084_cloud_qlora_recipe.py`](../../../labs/week_17/day_084_cloud_qlora_recipe.py) and match each line to Learn section 4. If you have a Kaggle or Colab account, upload `train_clean.jsonl` and `eval_clean.jsonl` from `labs/week_17/output/data/`, switch the runtime to a T4 GPU, and run it. Record the peak GPU memory it prints and compare it with the Day 83 calculator's estimate for Qwen3-1.7B.

## Reflect (15 min)

### Check your understanding

1. Your SFT script runs fine on an A100 but is several times slower than expected on a Kaggle T4. Which `SFTConfig` default is the likely cause, and what's the fix?
2. Why does the lab measure both generation and ranking accuracy? What does it mean when they differ a lot?
3. Before fine-tuning, rank accuracy was 0.376 with macro-F1 0.141. What does that combination tell you?
4. The training loss at step 30 is 0.26. Is that good? What would you need to know to tell?
5. A teammate wants to ship the fine-tuned LLM because "it improved from 0% to 77%". What do you say?
6. Estimate the cost of five experiments of 90 minutes each with 8B QLoRA on a RunPod Community Cloud RTX 4090.

<details>
<summary>Answers</summary>

1. `bf16=True`. The T4 (Turing architecture) has no native BF16, and PyTorch emulates it. Set `bf16=False, fp16=True`, and check for native support with `torch.cuda.is_bf16_supported(including_emulation=False)` as the recipe does.
2. Generation is what production sees (format-following included); ranking measures what the model knows regardless of format. A big gap means the knowledge is there but the output format isn't, which is usually cheap to fix with fine-tuning or constrained decoding.
3. Accuracy equal to the majority-class share plus a very low macro-F1 means the model is predicting the majority class ("bug") for almost everything: no real discrimination.
4. On its own, it tells you little. Training loss on answer tokens can go to zero by memorisation. You need the eval metric, ideally an eval loss curve, and a comparison with the baseline.
5. Zero percent was a model that didn't follow the format. Compare against a meaningful baseline: TF-IDF reaches 95% on the same split. Either show the LLM wins on something that matters (real, messy issues; a slice where TF-IDF fails), or ship the cheaper model.
6. $5 \times 1.5 \text{ h} \times \$0.34/\text{h} \approx \$2.55$, plus storage. Leaving one pod running over a weekend would cost more than all five experiments.

</details>

### Journal prompt

Pick a classification task at work that someone has proposed solving with an LLM. Write down the cheapest baseline you'd build first, the eval split you'd freeze, and the result that would convince you the LLM is worth its cost.

### Study with NotebookLM

Add to your **Week 17** notebook: this session file; the [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer); the [PEFT LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora); the [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B).

Prompts:

- "List every `SFTConfig` default that differs between CPU-friendly and GPU-friendly settings, and explain each in one line."
- "Give me three scenarios where generation accuracy and ranking accuracy of a fine-tuned classifier disagree, and what I should do in each."
- "Quiz me on choosing a GPU and estimating the cost for fine-tuning models of 0.6B, 1.7B and 8B parameters with LoRA and QLoRA."

## Stretch goals (optional)

1. **Learning-rate sweep.** Train 3 adapters with learning rates $2 \times 10^{-4}$, $5 \times 10^{-4}$ and $10^{-3}$ (keep 30 steps) and compare eval macro-F1. Which wins on such a short run, and would you expect the same at 300 steps?
2. **Attention only.** Retrain with `target_modules=["q_proj", "v_proj"]` (the original LoRA paper's choice). How many parameters, and how much macro-F1, do you lose?
3. **Run the cloud recipe.** Run it on Kaggle or Colab with Qwen3-0.6B and then Qwen3-1.7B. Does the larger model beat TF-IDF on our eval split?

## Further reading

- Hugging Face TRL, [SFT Trainer documentation](https://huggingface.co/docs/trl/sft_trainer) and [dataset formats](https://huggingface.co/docs/trl/dataset_formats).
- Hugging Face PEFT, [LoRA developer guide](https://huggingface.co/docs/peft/en/developer_guides/lora).
- Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (2024): when LoRA matches full fine-tuning and when it doesn't.
- Schmid, [How to fine-tune open LLMs in 2025 with Hugging Face](https://www.philschmid.de/fine-tune-llms-in-2025): an end-to-end GPU walkthrough (check API names against TRL 1.x).
- Pricing pages: [RunPod](https://www.runpod.io/pricing), [Azure Virtual Machines](https://azure.microsoft.com/en-us/pricing/details/virtual-machines/linux/), [Kaggle notebooks documentation](https://www.kaggle.com/docs/notebooks).

## New terms

supervised fine-tuning (SFT), TRL (Transformer Reinforcement Learning), SFTConfig / SFTTrainer, completion-only loss, activation checkpointing (gradient checkpointing), effective batch size, gradient accumulation, warm-up, cosine schedule, rank-based evaluation (label-token scoring), invalid rate, macro-F1, cheap baseline
