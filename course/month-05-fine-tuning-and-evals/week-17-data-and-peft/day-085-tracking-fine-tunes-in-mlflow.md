# Day 85 — Tracking fine-tunes in MLflow + week review

> **Month 5 · Week 17 · Session 85 of 120** · ~2 hours · **Friday: week review**
> **Prerequisites:** Days 81–84 (the triage dataset, synthetic data, LoRA, and the `triage-v1` adapter with its metrics file); Days 16–17 (MLflow tracking, models and the registry)
> **You will leave with:** every Week 17 fine-tune recorded in MLflow (config, data fingerprints, loss curve, before/after metrics and the adapter), a PEFT model logged with MLflow's transformers flavour and reloaded bit-for-bit, and a Week 17 self-assessment

## Learning objectives

- **Decide** what to record for a fine-tuning run so that anyone can reproduce it and compare it with others.
- **Log** a LoRA fine-tune by hand: parameters, data fingerprints, a stepped loss metric, before/after evaluation metrics and the adapter files.
- **Log** a PEFT model with `mlflow.transformers.log_model`, explain what MLflow stores (and doesn't), and **verify** that the reloaded model gives identical predictions.
- **Use** `report_to="mlflow"` to let the Trainer stream its own logs, and **compare** runs with `mlflow.search_runs`.
- **Consolidate** Week 17: data hygiene, synthetic data, LoRA and QLoRA, SFT and honest evaluation.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 81–84 |
| 0:10–0:35 | Learn | Consolidation: what to track for a fine-tune; adapters vs merged models in MLflow; the Week 17 story |
| 0:35–1:45 | Build | Week project: put every Week 17 fine-tune under tracking, compare runs, and write a fine-tune report |
| 1:45–2:00 | Reflect | Check your understanding, Week 17 self-assessment, journal, NotebookLM |

## Warm-up (10 min)

1. After Day 84's 30-step fine-tune, generation and ranking accuracy were identical (0.765). Why?
2. Name two TRL 1.x `SFTConfig` defaults you overrode for CPU training, and why.
3. On Day 82, why was Comparison A ("+ 200 variants of all 723 rows") not evidence that synthetic data helps?
4. In MLflow, what's the difference between a parameter, a metric and an artifact? Give an example of each from a fine-tuning run.

<details>
<summary>Answers</summary>

1. Every reply after fine-tuning was a bare label, so the first generated token was always the highest-scoring label token, which is exactly what ranking picks.
2. `bf16=True` (BF16 is slow or unsupported on most CPUs, so we trained in FP32 with `use_cpu=True`) and `activation_checkpointing=True` (it saves memory at about 20% extra compute; memory wasn't a problem for a 135M model). We also raised the learning rate from the default `2e-5`, which suits full fine-tuning, not LoRA.
3. The variants came from up to 200 real issues the 40-row baseline never saw. The "synthetic" arm had more real information, so the comparison measured extra real data, not synthesis.
4. A parameter is a fixed input to the run, logged once (`r=8`, `learning_rate=0.001`). A metric is a number, possibly with a step, that the run produces (`train_loss` at step 10, `eval_rank_accuracy_after`). An artifact is a file (the adapter's `adapter_model.safetensors`, the loss plot).

</details>

## Learn (25 min)

### 1. What to record for a fine-tune

A fine-tuning run has more moving parts than the classical models you tracked in Week 4. The minimum record that lets you reproduce and compare runs:

| What | Why | How (MLflow) |
| --- | --- | --- |
| Base model ID **and revision** (commit hash) | An adapter only works on the exact weights it was trained against (Day 83) | Tag or parameter; the transformers flavour records it automatically |
| Training config: LoRA (`r`, `alpha`, targets, dropout) and trainer (learning rate, schedule, steps, batch size, max length, seed) | Reproduce and compare | `log_params`, or `report_to="mlflow"` to log all of them |
| **Data fingerprints** of every split | "Same config, different data" is the most common unexplained difference | A hash of the split's content, as a parameter |
| Chat template and system prompt | Changing either changes the model's input (Day 81) | Artifact (the tokenizer files carry `chat_template.jinja`) |
| Loss curve | Diagnose divergence, a learning rate that's too high, or overfitting | `log_metric("train_loss", value, step=step)` |
| Eval metrics **before and after**, with the eval spec (split, prompt, decoding, parser) | The point of the run | `log_metric`, with names that encode mode and timing |
| Library versions (torch, transformers, trl, peft) | Defaults change between versions (Day 84) | MLflow logs requirements with a model; or log `pip freeze` |
| The adapter itself | Deploy, merge (Day 87) or evaluate it later | `log_artifacts`, or `mlflow.transformers.log_model` |
| Hardware and wall-clock time | Cost and capacity planning | Tag and metric |

A **data fingerprint** is a short content hash of a dataset: here, the first 12 hex digits of the SHA-256 hash of the split's rows serialised to JSON. Two runs with the same fingerprint trained on byte-identical data. It's cheaper than versioning the data itself with DVC (Data Version Control, Day 18), and it complements it: DVC tells you how to get the data back, the fingerprint tells you instantly whether two runs used the same data.

> **Infra analogy.** A fine-tune record is a build's provenance attestation: base image digest (base model revision), build arguments (config), inputs (data fingerprints), toolchain versions, and the output digest (the adapter). **Where it breaks:** a tag like `latest` in a Dockerfile makes builds unreproducible. A base model referenced by name without a revision does the same, because Hub repositories can be updated in place.

### 2. Two ways to store a fine-tuned model

**As raw artifacts.** `mlflow.log_artifacts(adapter_dir, artifact_path="adapter")` uploads the adapter directory as files. It's simple and it works for anything, but the consumer has to know how to rebuild the model: which base, which revision, which classes to load.

**As an MLflow model.** `mlflow.transformers.log_model(transformers_model={"model": peft_model, "tokenizer": tok}, name=..., task="text-generation")` produces a self-describing package. For a PEFT model, MLflow 3.18 does something worth understanding:

- It forces `save_pretrained=False`: the base model's weights are **not** copied. MLflow saves only the adapter (in a `peft/` subdirectory) and records the base model's Hub name and **revision**.
- When you load it, MLflow downloads the base at that revision, then reapplies the adapter.
- So a 9.8 MB package stands in for a 540 MB model, and the `MLmodel` file pins exactly which base it needs.

The trade-off: loading needs access to the Hugging Face Hub (or a mirror) at load time, and the package isn't self-contained. If you need an air-gapped, self-contained artifact, merge the adapter into the base first (Day 87) and log the merged model, or pass `base_model_path` to point at a local copy.

In MLflow 3, `log_model` creates a **logged model**: a first-class entity with its own ID (`models:/m-…`), linked to the run that created it. You can register it in the Model Registry exactly as in Day 17.

> **Where it breaks.** Round-trips through serialisation can change behaviour without changing weights. In the lab, the tokenizer reloaded from MLflow pads on the *right*, while our inference code assumed left padding. Ranking read the logits at the last position, which for right-padded short prompts is a padding token: accuracy dropped from 0.69 to 0.28 on the same 32 issues, with byte-identical adapter weights. The fix was to pass `padding_side="left"` explicitly at every tokenizer call, and the regression test in `test_triage.py` now pins it. Always verify a reloaded model against the in-memory one on real inputs.

### 3. Let the Trainer log for you

Setting `report_to="mlflow"` in `SFTConfig` attaches MLflow's callback to the Trainer. Inside an active run it logs:

- **Every** `TrainingArguments`/`SFTConfig` field and the model config as parameters (186 parameters in the reference run).
- Every training log line (loss, learning rate, gradient norm, entropy, token accuracy) as stepped metrics.

That's thorough, but noisy: the parameter names are the Trainer's, not yours. A common pattern is to let the callback log the firehose and add a few curated parameters (`cfg_r`, `cfg_max_steps`) and tags (`task`, `method`, `base_model`) that your comparison queries use. To keep the callback from creating a separate run, start your run first, as the lab does.

### 4. The Week 17 story

Every day this week built one link of a chain, and every link had a measurement:

1. **Data (Day 81).** Dedup removed 77 rows; the 13-gram contamination check at 0.5 flagged 46 test issues but only 15 were real leaks; the nearest-neighbour Jaccard check at 0.7 caught 12 with no false alarms.
2. **Synthetic data (Day 82).** A leaky comparison showed +8 points; the fair one showed synthetic paraphrases of 40 seeds *hurt*.
3. **PEFT (Day 83).** A 15-line LoRA layer matched PEFT exactly; QLoRA's memory saving was quantified before renting anything.
4. **Fine-tune (Day 84).** Zero-shot generation accuracy 0 → 0.765 after 30 steps; and a TF-IDF baseline at 0.953 kept us honest.
5. **Tracking (today).** All of it recorded, comparable and reloadable.

Week 18 builds on the adapter with preference tuning (DPO), merging, distillation and structured outputs. Weeks 19–20 turn the evaluations into a proper eval suite and a release gate.

## Build (70 min) — Week project: every fine-tune under tracking

The reference solution is [`labs/week_17/day_085_mlflow_finetunes.py`](../../../labs/week_17/day_085_mlflow_finetunes.py). It reuses `configure_tracking` and `get_or_create_experiment` from Week 4's [`labs/week_04/tracking.py`](../../../labs/week_04/tracking.py). Run Day 84 first: this lab needs its adapter and `output/metrics/day084.json`.

```bash
uv run python labs/week_17/day_085_mlflow_finetunes.py
uv run mlflow ui --backend-store-uri sqlite:///labs/week_17/output/mlflow.db --port 18500
```

The lab took about 7 minutes on the shared reference host, most of it in Step 3's short training run (189 seconds) and in loading models.

### Step 1 — Log the Day 84 run by hand (15 min)

Start a run named `triage-v1` in the experiment `m05-triage-finetunes` and log:

- Tags: `task`, `method` (`lora-sft`), `trainer` (`trl.SFTTrainer`), `base_model`.
- Parameters: every `FinetuneConfig` field (join lists such as `target_modules` into a string), the trainable parameter count, and the fingerprints of the train and eval splits: `sha256(df[["issue_id", "title", "body", "label"]].to_json(orient="records"))[:12]`.
- Metrics: `train_loss` at each logged step, and the before/after evaluation results as `eval_{mode}_{metric}_{before|after}`, for example `eval_rank_accuracy_after`.
- Artifacts: the adapter directory and the loss plot.

Read the loss history back from the tracking store to prove it's there:

```text
tracking URI: sqlite:////…/labs/week_17/output/mlflow.db

== 1. Log the Day 84 fine-tune by hand ==
run 177596c5 artifacts: ['adapter/README.md', 'adapter/adapter_config.json', 'adapter/adapter_model.safetensors', 'adapter/chat_template.jinja', 'adapter/tokenizer.json', 'adapter/tokenizer_config.json', 'adapter/train_summary.json']
loss history from the tracking store: [(5, 5.711), (10, 1.02), (15, 0.517), (20, 0.368), (25, 0.403), (30, 0.258)]
```

**What just happened?** The run now holds everything in Learn section 1 except the library versions (Step 2 adds those). The adapter directory includes the tokenizer files, so the chat template travels with the adapter. Your run ID will differ.

### Step 2 — Log and reload the PEFT model with the transformers flavour (20 min)

Load the base plus adapter as a `PeftModel`, then, inside the same run, call `mlflow.transformers.log_model(transformers_model={"model": model, "tokenizer": tok}, name="triage-model", task="text-generation")`. Download the logged model's files, reload it with `mlflow.transformers.load_model(uri, return_type="components")`, and compare its label probabilities with the in-memory model's on 32 eval issues:

```text
== 2. Log the PEFT model with the transformers flavour ==
logged models:/m-63877aea1a6b4cfbb535030ab98fb510 -> 9.8 MB, files:
    LICENSE.txt
    MLmodel
    conda.yaml
    model_card.md
    model_card_data.yaml
    peft/README.md
    peft/adapter_config.json
    peft/adapter_model.safetensors
    python_env.yaml
    requirements.txt
reloaded: PeftModelForCausalLM | tokenizer padding side: right
max |prob difference| vs the in-memory model on 32 eval issues: 0.0e+00
```

MLflow also prints an INFO line saying it's overriding `save_pretrained` to `False` for the PEFT model, and warnings about the `+cpu` suffix in the torch version.

**What just happened?** The package is 9.8 MB: the adapter plus metadata, environment files (`requirements.txt`, `conda.yaml`, `python_env.yaml`) and the base model's licence and model card. Open `MLmodel`: it records `source_model_name: HuggingFaceTB/SmolLM2-135M-Instruct` and `source_model_revision: 12fd25f7…`, the commit hash of the exact base weights. The reloaded model is a `PeftModelForCausalLM` and its predictions are identical to the in-memory model's (difference 0.0). Note the reloaded tokenizer's padding side: right. Before we fixed `triage.py` to pad on the left explicitly, this exact check failed (see "Where it breaks" in Learn section 2).

### Step 3 — Let the Trainer log a second run (15 min)

Train a deliberately weak variant inside a new run: `FinetuneConfig(r=4, lora_alpha=8, max_steps=10, n_train=80, report_to="mlflow")`. Log a few curated parameters with a `cfg_` prefix, evaluate with ranking on the eval split, and log the result with the same metric names as Step 1:

```text
== 3. A quick variant with report_to='mlflow' (r=4, 10 steps) ==
train time 188.8s; Trainer-logged metric keys: ['entropy', 'epoch', 'grad_norm', 'learning_rate', 'loss', 'mean_token_accuracy', 'num_tokens', 'total_flos']
```

**What just happened?** You wrote no logging code for training, yet the run has stepped metrics for loss, learning rate, gradient norm, entropy and token accuracy, and 186 parameters: every `SFTConfig` field plus the model's config. Open the run in the UI (`http://localhost:18500`) and compare its parameter list with Step 1's 17 hand-picked ones.

### Step 4 — Compare runs (5 min)

```text
== 4. Compare runs ==
tags.mlflow.runName params.r params.cfg_r params.max_steps params.cfg_max_steps  metrics.eval_rank_accuracy_after  metrics.eval_rank_macro_f1_after
  triage-r4-10steps      NaN            4               10                   10                          0.395973                          0.179154
          triage-v1        8          NaN               30                  NaN                          0.765101                          0.735949
```

**What just happened?** `mlflow.search_runs` returns a pandas DataFrame with one column per parameter, metric and tag. Ten steps on 80 examples barely moved the model (0.396 vs the untuned 0.376), while 30 steps reached 0.765. Notice the `NaN`s: the two runs used different parameter names for the same idea (`r` vs `cfg_r`). The Trainer's own `max_steps` happens to line up, because the callback logged it. In a team, agree on parameter names up front, or you'll be joining columns by hand forever.

### Step 5 — Write a fine-tune report (15 min)

Write `labs/week_17/output/finetune_report.md` (one page) using only what's in MLflow:

1. **Task and data:** the task, split sizes, data fingerprints, the dedup and decontamination steps.
2. **Model and method:** base model and revision, LoRA settings, trainer settings, hardware, time.
3. **Results:** before/after for generation and ranking, accuracy and macro-F1, and the TF-IDF baseline.
4. **Verdict:** would you ship this adapter? Compared with what?
5. **Next experiments:** three, each with the metric that would tell you it worked.

## Reflect (15 min)

### Check your understanding

1. Two runs have identical parameters but different eval accuracy. What two things do you check first in MLflow?
2. MLflow logged your PEFT model in 9.8 MB. What does a consumer need to load it, that isn't in the package?
3. When would you log a merged model instead of the adapter?
4. Why did Step 3's run have 186 parameters while Step 1's had 17? Which is better?
5. A reloaded model's weights are byte-identical to the original, but its accuracy fell. Give two possible causes besides padding side.

<details>
<summary>Answers</summary>

1. The data fingerprints (did they train or evaluate on the same data?) and the library versions or base model revision (did the defaults or weights change?). After that, the seed, and whether the hardware differed.
2. The base model weights at the recorded revision, from the Hugging Face Hub or a mirror (or a local `base_model_path`), plus a Python environment matching `requirements.txt`.
3. When the serving environment can't reach the Hub, when you want one self-contained artifact for audit, or when you're serving a single variant and want to avoid the adapter's small runtime overhead. Keep adapters when serving many variants on one base.
4. The callback logs every trainer and model setting; the hand-written run logs what you chose to vary. Both have a place: the firehose for forensics, curated names for comparison queries. The best practice is both.
5. A different chat template or system prompt at inference; different dtype (BF16 vs FP32) or quantization; a different tokenizer version that tokenizes the label words differently; different decoding settings (sampling instead of greedy, different `max_new_tokens`).

</details>

### Week 17 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 18. Week 18 builds preference tuning, merging, distillation and structured outputs on this week's adapter.

**Dataset design (Day 81)**

- [ ] Explain the conversational and prompt-completion formats, and render both with `apply_chat_template`. (Day 81)
- [ ] Build an assistant-only loss mask and explain why the end-of-turn token keeps its label. (Day 81)
- [ ] Implement exact dedup with content hashes, and near-dedup with shingles, Jaccard similarity and MinHash with LSH. (Day 81)
- [ ] Run an n-gram contamination check and a nearest-neighbour check, and explain why they disagree on templated text. (Day 81)

**Synthetic data and licensing (Day 82)**

- [ ] Compare templated and LLM-based generation, and build a filter pipeline that records reject reasons. (Day 82)
- [ ] Design a fair experiment to test whether synthetic data helps. (Day 82)
- [ ] Name what the major API providers' terms say about training on their outputs, and what the Apache 2.0 and Llama licences require. (Day 82)

**PEFT (Day 83)**

- [ ] Derive LoRA's update and parameter count, and explain the role of $\alpha / r$. (Day 83)
- [ ] Implement a LoRA layer that matches `peft`. (Day 83)
- [ ] Explain NF4, double quantization and paged optimizers, and estimate full/LoRA/QLoRA memory for a given model. (Day 83)

**Fine-tuning and tracking (Days 84–85)**

- [ ] Configure `SFTTrainer` with a `LoraConfig`, and name the `SFTConfig` defaults that matter on CPU and on a T4. (Day 84)
- [ ] Evaluate a generative classifier by generation and by ranking, and report the invalid rate and macro-F1. (Day 84)
- [ ] Choose a cloud GPU and estimate a fine-tune's cost. (Day 84)
- [ ] Log a fine-tune to MLflow with data fingerprints and before/after metrics, and log/reload a PEFT model with the transformers flavour. (Day 85)

### Journal prompt

Look back at the week. Which result surprised you most: the contamination false positives, the synthetic-data reversal, or TF-IDF beating the fine-tuned model? Write down how that surprise would change the way you'd approach an LLM project at work.

### Study with NotebookLM

Add to your **Week 17** notebook: this session file; the [MLflow transformers flavour guide](https://mlflow.org/docs/latest/ml/deep-learning/transformers/); the [MLflow PEFT guide](https://mlflow.org/docs/latest/ml/deep-learning/transformers/guide/#peft-models-in-mlflow-transformers-flavor); the [Hugging Face Trainer callbacks documentation](https://huggingface.co/docs/transformers/main_classes/callback).

Prompts:

- "Generate a checklist of everything to record for a fine-tuning run, and for each item, a failure that happens when it's missing."
- "Explain what MLflow stores when logging a PEFT model with the transformers flavour, and the trade-offs against logging a merged model."
- "Quiz me on Week 17 with ten questions that mix data hygiene, LoRA, QLoRA, SFT and evaluation."

## Stretch goals (optional)

1. **Register and alias.** Register the logged model as `issue-triage` in the Model Registry and set the alias `candidate` (Day 17). Load it by `models:/issue-triage@candidate`.
2. **Log a pipeline.** Log `transformers.pipeline("text-generation", model=peft_model, tokenizer=tok)` instead of the components dictionary, with an input example, and serve it locally with `mlflow models serve` on port 18501. Send it an issue with `curl`.
3. **Self-contained package.** Merge the adapter (`merge_and_unload`, Day 87 preview) and log the merged model. Compare package sizes and load times.

## Further reading

- MLflow, [Transformers flavour](https://mlflow.org/docs/latest/ml/deep-learning/transformers/) and its [guide to PEFT models](https://mlflow.org/docs/latest/ml/deep-learning/transformers/guide/#peft-models-in-mlflow-transformers-flavor).
- MLflow, [Logged models in MLflow 3](https://mlflow.org/docs/latest/ml/model/).
- Hugging Face, [`MLflowCallback`](https://huggingface.co/docs/transformers/main_classes/callback#transformers.integrations.MLflowCallback) environment variables and options.
- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) and Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993): what a fine-tune report grows into.

## New terms

data fingerprint, base model revision, logged model (MLflow 3), transformers flavour, PEFT model package (adapter plus base reference), `report_to` (Trainer logging integration), MLflow callback, run comparison (`search_runs`), fine-tune report
