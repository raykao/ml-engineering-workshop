# Day 70 — Week project: your own tiny GPT, tracked in MLflow, published to Hugging Face Hub

> **Month 4 · Week 14 · Session 70 of 120** · ~2 hours
> **Prerequisites:** Day 67 (your trained checkpoint), Days 16 and 17 (MLflow tracking and models), Day 20 (model cards), Day 41 (safetensors and why not pickle)
> **You will leave with:** your tiny GPT's training runs tracked and comparable in MLflow, a release run that holds the exact weights, curve and samples you'd ship, and a Hub-ready model folder with a generated model card, verified to reload bit-for-bit. One command away from being public.

## Learning objectives

- **Track** a PyTorch training run in MLflow with per-step metrics, parameters, figures, text and artifacts, and **compare** runs with the search API.
- **Choose** between logging a checkpoint folder and `mlflow.pytorch.log_model`, and **explain** the trade-off for a hand-written model.
- **Package** a model the way the Hugging Face Hub expects: `config.json`, `model.safetensors`, tokenizer files and a `README.md` model card with YAML metadata.
- **Generate** a model card from training metadata rather than typing numbers in by hand, and **verify** a package by reloading it.
- **Publish** to the Hub with `huggingface_hub`, handling the token safely.
- **Assess** your Week 14 skills against a checklist.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on the week |
| 0:10–0:30 | Learn | Week 14 in one picture; what "publishing a model" means; MLflow for PyTorch; tokens and licences |
| 0:30–1:40 | Build | The week project: sweep, release run, Hub folder, model card, (optional) upload |
| 1:40–2:00 | Reflect | Rubric, Week 14 self-assessment, check your understanding, journal |

## Warm-up (10 min)

1. Your model's validation loss is 1.679 nats per character. What's its perplexity, and what does that number mean?
2. Why did we save weights as safetensors instead of `torch.save` on the model?
3. With tied embeddings, why does `model.safetensors` contain no `lm_head.weight`?
4. Which decoding setting would you use to show the model's single most likely continuation, and which for varied but mostly well-formed samples?
5. How many training FLOPs did your Day 67 run use?

<details>
<summary>Answers</summary>

1. e^1.679 ≈ 5.36. On average, the model is about as uncertain as if it were choosing uniformly among 5.4 characters (down from 65 for an untrained model).
2. `torch.save` of a module uses pickle, and loading a pickle can run arbitrary code (Day 41). safetensors stores only tensors and a JSON header, so loading it can't execute anything.
3. The output projection and the token embedding are the same tensor. safetensors refuses to save two names that share storage, so we drop `lm_head.weight` and the model re-ties it when it loads.
4. Greedy decoding (or temperature close to 0) for the single most likely continuation; top-p 0.9 or a temperature around 0.8 for varied, mostly well-formed text (Day 68).
5. C ≈ 6·N·D = 6 × 809,856 × 3,072,000 ≈ 1.5 × 10¹³ FLOPs (Day 69).

</details>

## Learn (20 min)

### 1. Week 14 in one picture

```text
   Day 66                Day 67                  Day 68                  Day 69
 gpt.py  ───────►  train.py ──► checkpoint ──► sampling.py          scaling.py
 (809,856 params,   (1,500 steps,    │         greedy / T / top-k     6ND, Chinchilla,
  causal, tied)      val 1.679)      │         / top-p                iso-FLOP, data mix
                                     ▼
                     Day 70: MLflow runs ─► release run ─► Hub folder + model card ─► (push)
```

You've built every piece of a language model yourself. Today is about the engineering around it: making your experiments comparable and your result usable by someone else. That's the same work you did for a scikit-learn model in Month 1 (Days 16–20), applied to a PyTorch model and the Hugging Face ecosystem, where almost every open-weight model is published.

### 2. What "publishing a model" means

A model on the Hugging Face Hub is a Git repository (with large-file storage for the weights) containing a conventional set of files. For our model:

| File | What it holds | Why |
| --- | --- | --- |
| `config.json` | Architecture hyperparameters (layers, heads, width, context, vocabulary size) | Rebuild the right shape of model before loading weights |
| `model.safetensors` | The weights | Safe to load from strangers; memory-mappable |
| `vocab.json` | The tokenizer (here, 65 characters) | A model is useless without exactly its tokenizer (Day 61) |
| `training.json` | Training config, tokens seen, final losses, time | Provenance |
| `README.md` | The **model card**: YAML metadata, then Markdown documentation | What it is, what it's for, how it was made, how well it works |

Models built with the `transformers` library add files like `generation_config.json` and `tokenizer.json`, and use a `model_type` in `config.json` that tells `AutoModel` which class to build (Day 71). Ours is a custom architecture, so loading it needs our `gpt.py`. Being honest about that is part of the model card.

The **YAML metadata** at the top of the card is machine-readable. The Hub uses it for search filters, the licence badge and the inference widget:

```yaml
---
language: en
library_name: pytorch
license: apache-2.0
pipeline_tag: text-generation
tags: [gpt, character-level, nanogpt, educational, safetensors]
---
```

The Markdown body follows the model-card sections you met on Day 20: intended use and limitations, training data, training procedure, evaluation and how to use it. **Generate the numbers from your training metadata** rather than typing them in: a card that disagrees with the weights it ships with is worse than no card.

**Licence.** You must choose one. For your own weights trained on public-domain text, a permissive licence such as Apache-2.0 or MIT is a reasonable default. If you fine-tune someone else's model, you inherit their licence's terms (Day 71 compares the common ones).

### 3. MLflow for a PyTorch model

What you learned with scikit-learn carries over: `log_params`, `log_metrics` (now with a `step` so curves are drawn), `log_figure`, `log_text` and `log_artifacts`. The new decision is how to store the model.

- **`mlflow.log_artifacts(checkpoint_folder)`** stores the folder you already have: safetensors, config, vocabulary, metadata. It's simple and safe to load, and identical to what you publish. Loading needs your own code (`load_checkpoint`).
- **`mlflow.pytorch.log_model(model, ...)`** gives you an MLflow Model with a flavour, a signature and `mlflow.pyfunc` serving. Its default serialisation **pickles the whole module**, with all Day 41's risks, and needs the defining code importable at load time anyway. MLflow 3 also offers `serialization_format="pt2"`, which saves a `torch.export` program instead of a pickle. In the reference build, it needed a TensorSpec signature and a wrapper returning only the logits, and `torch.export` fixed the batch dimension to the input example's batch size unless dynamic dimensions were declared.

For a hand-written research model, logging the folder is the pragmatic choice, and that's what the reference does. For a model you're going to serve through MLflow, `log_model` is worth the extra work.

> **Infra analogy.** MLflow is your build system's artefact store and build log: every run records its inputs, outputs and the binary it produced, so you can answer "what exactly shipped, and how was it built?". The Hub is the package registry you publish to, and the model card is the package's README and changelog. **Where it breaks:** a package registry usually holds a deterministic build of source you also publish. A model's "source" is its training data and a non-deterministic run, so the weights *are* the artefact. You can't rebuild them bit-for-bit from the recipe, which makes recording provenance more important, not less.

### 4. Tokens and safety

Uploading needs a Hugging Face **access token** with write permission. Prefer a **fine-grained** token scoped to the repositories it needs. Keep it in an environment variable (`HF_TOKEN`, which `huggingface_hub` reads automatically) or in the credential store via `hf auth login`, and **never** in code, notebooks or MLflow parameters. If a token leaks into a Git commit, revoke it on the Hub first, then clean the history. Publish your first upload as **private**, inspect it in the browser, and only then make it public.

## Build (70 min)

### The project

**Spec.** Turn your Day 67 model into a tracked, documented, publishable artefact:

1. Run a small learning-rate sweep, one MLflow run per setting, with train and validation loss logged at every evaluation.
2. Create a **release run** for the Day 67 checkpoint: hyperparameters, final metrics, the loss curve as a figure, a text sample and the weights as artifacts.
3. Build a Hub-ready folder with a **generated** model card, and prove it's correct by reloading it.
4. Write the upload code; run it only if you have a Hugging Face account and token.

**Acceptance criteria.**

- [ ] The MLflow experiment `tiny-gpt` has at least three sweep runs and one release run, each tagged with its `stage`.
- [ ] Every run logs the full model and training config, the parameter count, `final_val_loss` and per-step `train_loss` and `val_loss`.
- [ ] The release run's artifacts contain the safetensors weights, config, vocabulary, loss-curve figure and a sample.
- [ ] The Hub folder's `README.md` parses with `huggingface_hub.ModelCard.load` and has `license`, `pipeline_tag`, `library_name` and `tags` metadata.
- [ ] Every number in the card (parameters, tokens, losses, perplexity, training time) comes from `training.json` or `config.json`, not typed by hand. A test checks this.
- [ ] Reloading the folder gives **identical** logits to the model in memory (`torch.equal`, not `allclose`).
- [ ] No token appears in any file, run parameter or commit.

The reference solution is [`labs/week_14/day_070_project.py`](../../../labs/week_14/day_070_project.py), with the card and upload code in [`labs/week_14/hub.py`](../../../labs/week_14/hub.py). Try writing your own in `ml-lab` first, then compare.

```bash
uv run python labs/week_14/day_070_project.py
```

It reuses the Day 67 checkpoint (training it first if missing) and took about 2 minutes in the reference run, most of it the sweep.

### Step 1 — Tracking setup and a sweep (20 min)

Reuse Week 4's helpers: `configure_tracking` uses `$MLFLOW_TRACKING_URI` if it's set, and a SQLite file under `output/` otherwise; `get_or_create_experiment` creates `tiny-gpt` with its artifacts under `output/mlartifacts`.

The key addition to the training loop is a **callback**. `train()` accepts an `on_eval(step, train_loss, val_loss)` function and calls it at each evaluation, so the training code doesn't need to know MLflow exists:

```python
with mlflow.start_run(run_name=f"sweep-lr{lr:g}"):
    mlflow.set_tags({"stage": "sweep", "week": "14"})
    mlflow.log_params({f"model.{k}": v for k, v in asdict(model_cfg).items()})
    mlflow.log_params({f"train.{k}": v for k, v in asdict(train_cfg).items()})

    def on_eval(step, tr, va):
        mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=step)

    hist = train(model, data, train_cfg, on_eval=on_eval)
    mlflow.log_metrics({"final_val_loss": hist.eval_val[-1], "train_seconds": hist.seconds})
```

The reference sweep trains the Day 67 architecture for 150 steps (batch 16) at three peak learning rates:

```text
tracking URI: sqlite:///…/labs/week_14/output/mlflow.db
experiment: tiny-gpt (id 1)
sweep lr=0.001  150 steps: val 2.466 (37s)
sweep lr=0.003  150 steps: val 2.429 (24s)
sweep lr=0.01   150 steps: val 2.420 (28s)
```

**What just happened?** The highest learning rate wins a 150-step race, narrowly. That's a classic trap: **short sweeps favour high learning rates**, because they make fast early progress, and the instability that hurts them later hasn't had time to appear. Day 67 used 3 × 10⁻³ for 1,500 steps. To choose a learning rate for a long run, sweep at a meaningful fraction of its length, or use a proper search such as Day 29's Optuna study. Run `--steps 500` if you have time, and see whether the order holds.

### Step 2 — The release run (15 min)

The release run doesn't train anything. It records the checkpoint you'd ship, with everything needed to trust it:

```python
with mlflow.start_run(run_name="release-day67") as run:
    mlflow.set_tags({"stage": "release", "week": "14", "checkpoint": "day67"})
    log_configs(model.cfg, TrainConfig(**meta["train_config"]))
    for s, tr, va in zip(h["eval_steps"], h["eval_train"], h["eval_val"], strict=True):
        mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=s)   # replay the curve
    mlflow.log_figure(fig, "loss_curve.png")
    mlflow.log_metrics({"final_val_loss": ..., "val_perplexity": ..., "train_seconds": ...})
    mlflow.log_text(sample, "samples/romeo_t0.8.txt")
    mlflow.log_artifacts(str(CHECKPOINT_DIR), artifact_path="tiny_gpt")
```

Then compare runs with the search API, the same data the UI shows:

```text
release run 634bab57: artifacts tiny_gpt/ -> ['tiny_gpt/config.json', 'tiny_gpt/model.safetensors', 'tiny_gpt/training.json', 'tiny_gpt/vocab.json']

tags.mlflow.runName tags.stage params.train.lr params.train.max_steps  metrics.final_val_loss
      release-day67    release           0.003                   1500                1.679388
       sweep-lr0.01      sweep            0.01                    150                2.419597
      sweep-lr0.003      sweep           0.003                    150                2.429044
      sweep-lr0.001      sweep           0.001                    150                2.465545
```

Your run ID will differ. Open the UI on this month's port range:

```bash
uv run mlflow ui --backend-store-uri sqlite:///labs/week_14/output/mlflow.db --port 18400
```

Browse to <http://127.0.0.1:18400>, open the `tiny-gpt` experiment, select all four runs and choose **Compare**. Plot `val_loss` against step, and open the release run's artifacts to see the figure, sample and weights. Stop the server with Ctrl+C when you're done.

**What just happened?** The table is a model registry in miniature: one row is labelled `release`, and its artifacts are exactly what you'll publish. In Month 1 you used the MLflow Model Registry for this (Day 17); you can register the release run's folder the same way. The sweep rows are the evidence for its choices.

### Step 3 — The Hub folder and a generated model card (20 min)

Copy the checkpoint into `output/hub/tiny-shakespeare-gpt/`, then generate `README.md` with `huggingface_hub`'s `ModelCard` and `ModelCardData`:

```python
data = ModelCardData(language="en", license="apache-2.0", library_name="pytorch",
                     pipeline_tag="text-generation",
                     tags=["gpt", "character-level", "nanogpt", "educational", "safetensors"],
                     model_name=repo_id.split("/")[-1])
body = CARD_TEMPLATE.format(n_params=n_params, val_loss=meta["final_val_loss"], ...)
card = ModelCard(f"---\n{data.to_yaml()}\n---\n{body}")
card.save(folder / "README.md")
```

Then verify the package, as a stranger would use it:

```text
model card metadata: {'language': 'en', 'library_name': 'pytorch', 'license': 'apache-2.0', 'model_name': 'tiny-shakespeare-gpt', 'pipeline_tag': 'text-generation', 'tags': ['gpt', 'character-level', 'nanogpt', 'educational', 'safetensors']}
safetensors: 52 tensors, e.g. ['blocks.0.attn.proj.bias', 'blocks.0.attn.proj.weight', 'blocks.0.attn.qkv.bias']; lm_head.weight stored: False
reloaded model gives identical logits: True
  README.md              2,498 bytes
  config.json              126 bytes
  model.safetensors  3,243,976 bytes
  training.json            402 bytes
  vocab.json                84 bytes
```

The generated card's evaluation section reads:

```text
| Split | Cross-entropy (nats/char) | Perplexity | Bits per character |
| --- | --- | --- | --- |
| Train | 1.514 | 4.54 | 2.18 |
| Validation | 1.679 | 5.36 | 2.42 |

Baselines on the same validation split: uniform over the vocabulary 4.174; character
bigram (counts, add-one smoothing) 2.482.
```

Open `labs/week_14/output/hub/tiny-shakespeare-gpt/README.md` and read the whole card. It includes intended use, limitations ("It produces Shakespeare-flavoured gibberish …"), data, a hyperparameter table, training compute (1.5 × 10¹³ FLOPs, 556 s on CPU), the evaluation above and a usage snippet.

**What just happened?**

- The weights file is 3,243,976 bytes: 809,856 float32 parameters × 4 bytes = 3,239,424, plus 4,552 bytes of header (an 8-byte length, then JSON giving each tensor's dtype, shape and byte offsets). That header is all safetensors stores besides raw numbers, which is why it's safe.
- The card **reports baselines**. A loss of 1.679 means little alone; next to "uniform 4.174, bigram 2.482" it means something.
- `torch.equal` checks bit-for-bit equality, not "close". A packaging step should change nothing. If it does (a dtype cast, a missed buffer, an untied weight), you want to know.
- The test `test_model_card_has_hub_metadata_and_real_numbers` in `labs/week_14/test_week14.py` builds a card from a tiny checkpoint and checks that its metadata and numbers match the training files. That's the acceptance criterion as code.

### Step 4 — Publishing (15 min)

The upload is three calls in `hub.py`:

```python
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                         commit_message="Upload tiny GPT trained in the ML engineering workshop")
print(info.commit_url)
```

Without `--push` and a token, the script stops before uploading:

```text
Upload NOT executed (needs --push REPO_ID and HF_TOKEN). To publish:
  HF_TOKEN=hf_... uv run python labs/week_14/day_070_project.py --skip-sweep --push your-username/tiny-shakespeare-gpt
```

> **Not executed in the reference run:** the upload needs a Hugging Face account and a write token (`HF_TOKEN`). Everything up to it was run and verified: the folder, the card, its metadata and the bit-exact reload. The `create_repo` and `upload_folder` calls were checked against `huggingface_hub` 1.33's signatures, not executed.

If you have an account:

1. Create a fine-grained token at <https://huggingface.co/settings/tokens> with write access to your own repositories.
2. Run `uv run hf auth login` and paste it, or export it for one command only, as above. Don't put it in `.env` files that might be committed.
3. Run the command with your username. The repository is created **private**.
4. Open the repo page. Check that the card renders, the licence badge shows and the files are there. Then, in a fresh directory, run the card's "How to use" snippet against your repo to prove a stranger could load it.
5. Make it public from the repo's **Settings** page if you want it on your portfolio.

**An alternative you'll see in the wild.** `huggingface_hub.PyTorchModelHubMixin` adds `save_pretrained`, `from_pretrained` and `push_to_hub` to any `nn.Module` subclass, writing `config.json` and `model.safetensors` for you. It's a good choice when you control the class definition. We wrote the steps out by hand so you can see exactly what goes in the repository.

## Reflect (20 min)

### Project rubric (self-assessment)

Score each row 0–2. **0** = missing. **1** = works, with manual steps or gaps. **2** = complete, automated and verified. Ten or more is a strong week.

| # | Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| 1 | Run tracking | No MLflow runs | Final metrics only | Full config, per-step curves, tags, timing for every run |
| 2 | Comparison | — | Compared in the UI by eye | `search_runs` table, plus a sentence on what the sweep does and doesn't show |
| 3 | Release run | Weights on disk only | Weights logged as artifacts | + curve figure, sample, config, provenance tags |
| 4 | Packaging | `torch.save` pickle | safetensors + config | + tokenizer, metadata and a bit-exact reload check |
| 5 | Model card | None | Hand-written | Generated from training files, with baselines, limitations and a licence, and a test |
| 6 | Publishing | — | Upload code written, token handled safely | Uploaded (private), loaded from a fresh directory, card renders |

### Week 14 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 15. Week 15 moves from your own model to the open-weight ecosystem: `transformers`, architecture families and inference mechanics.

**Implementing a GPT (Day 66)**

- [ ] Write the forward pass of a GPT: embeddings, positions, blocks, final LayerNorm, output head. (Day 66)
- [ ] Count a GPT's parameters, including the effect of weight tying, and check the count against GPT-2 small. (Day 66)
- [ ] Explain why the initial loss should be about ln(vocabulary size), and use it as a first test. (Day 66)
- [ ] Test causality: changing a future token must not change earlier logits. (Day 66)
- [ ] Overfit one batch to check that a model can learn at all. (Day 66)

**Training and sampling (Day 67)**

- [ ] Explain each part of the nanoGPT training recipe: AdamW, weight decay groups, warm-up and cosine decay, gradient clipping. (Day 67)
- [ ] Read a training loss curve and say whether the model is still improving, overfitting or unstable. (Day 67)
- [ ] Compare a model against unigram and bigram baselines, and convert its loss into perplexity and bits per character. (Day 67)
- [ ] Save and load a checkpoint as safetensors, and explain why tied weights need special handling. (Day 67)

**Decoding (Day 68)**

- [ ] Implement greedy decoding, temperature, top-k and top-p, and explain the order in which they're applied. (Day 68)
- [ ] Predict how temperature changes entropy and diversity, and why greedy decoding repeats itself. (Day 68)
- [ ] Measure the quality–diversity trade-off of a decoding setting with simple metrics. (Day 68)

**Scaling (Day 69)**

- [ ] Derive C ≈ 6·N·D and estimate the compute and GPU-hours for a training run. (Day 69)
- [ ] Size a compute-optimal model for a budget with the 20-tokens-per-parameter rule, and explain the Kaplan vs Chinchilla difference. (Day 69)
- [ ] Explain why production models are trained far past Chinchilla-optimal. (Day 69)
- [ ] Describe how data quality, repetition and mixture change what a model learns. (Day 69)

**Shipping (Day 70)**

- [ ] Track a PyTorch training run in MLflow with per-step metrics, and compare runs with `search_runs`. (Day 70)
- [ ] Explain the trade-off between logging a checkpoint folder and `mlflow.pytorch.log_model`. (Day 70)
- [ ] Package a model for the Hugging Face Hub with a generated model card, and verify it reloads bit-for-bit. (Day 70)
- [ ] Handle a Hub token safely, and explain what to do if one leaks. (Day 70)

### Check your understanding

1. Why does the training loop take an `on_eval` callback instead of calling MLflow directly?
2. Your 150-step sweep picks lr = 0.01. Should you use it for a 1,500-step run? Why or why not?
3. Name two things `mlflow.pytorch.log_model` gives you that `log_artifacts` doesn't, and one risk of its default format.
4. What does the YAML block at the top of a model card do that the Markdown body doesn't?
5. Your model card says "val loss 1.62", but `training.json` says 1.679. What went wrong in the process, and how does this project prevent it?
6. You accidentally committed `HF_TOKEN=hf_…` to a public GitHub repository. What do you do, in order?
7. Why can't someone load your model with `transformers.AutoModelForCausalLM.from_pretrained("you/tiny-shakespeare-gpt")`?

<details>
<summary>Answers</summary>

1. It keeps training code independent of the tracking tool. The same `train()` runs in tests, in scripts with no tracking, and with MLflow (or another tracker) just by passing a different function. It also makes the training loop easy to test.
2. Not without checking. Short sweeps favour high learning rates, because their early progress is fast and their later instability doesn't have time to show. Sweep at a meaningful fraction of the real run's length, or validate the top two candidates at full length.
3. Any two of: an MLflow Model with a flavour and a signature, `mlflow.pyfunc` loading and `mlflow models serve`, registry integration, a captured Python environment. Risk: the default format pickles the module, so loading it can execute arbitrary code (Day 41).
4. It's machine-readable: the Hub uses it for the licence, search filters (language, task, library, tags), the widget and links to datasets and base models. Tools can check it automatically.
5. Someone typed the number by hand, or copied it from a different run. Here the card is generated from `training.json`, and a test checks that its numbers match.
6. Revoke or rotate the token on Hugging Face immediately, since it may have been scraped within minutes. Check the account for unexpected activity. Then remove the token from the code and history, and add a secret scanner or pre-commit hook. Removing it from history alone isn't enough: forks and caches may already have it.
7. `transformers` doesn't know our architecture. There's no `model_type` it recognises and no matching class. You'd need either to convert the weights into an architecture `transformers` supports (GPT-2's is very close), or to ship custom modelling code and load it with `trust_remote_code=True`, which executes code from the repository and needs the same caution as pickle.

</details>

### Journal prompt

Write the "Limitations" and "Out-of-scope uses" sections for your tiny GPT's model card in your own words. Then do the same for an imaginary 7B chat model trained on web data. What risks does the bigger model have that the tiny one doesn't? Keep the second list. Month 5 will add to it.

### Study with NotebookLM

Add to your **Week 14** notebook: all five Week 14 session files, your generated `README.md` model card, and Hugging Face's [model cards documentation](https://huggingface.co/docs/hub/model-cards).

- "Make a one-page cheat sheet for Week 14: the GPT forward pass, the training recipe, the decoding methods, the 6ND rule and the publishing checklist."
- "Here's my model card. Review it as a sceptical user who wants to know whether to trust this model. What's missing or unclear?"
- "Quiz me with 10 questions mixing calculation (parameters, FLOPs, perplexity) and explanation, from my Week 14 notes. Give me feedback after each answer."

## Stretch goals (optional)

1. **Make it `transformers`-loadable.** Map your weights into `transformers.GPT2LMHeadModel` (GPT-2 stores its attention and MLP weights as `Conv1D` layers, transposed relative to `nn.Linear`, and uses the tanh approximation of GELU). Check that the logits match yours closely, explain any small difference, and publish the converted model so `pipeline("text-generation", model=...)` works.
2. **Use the mixin.** Rewrite packaging with `PyTorchModelHubMixin` and compare the files it writes with ours.
3. **Register it.** Register the release run's `tiny_gpt` folder in the MLflow Model Registry with a `champion` alias, as on Day 17.

## Further reading

- Hugging Face, [Model cards](https://huggingface.co/docs/hub/model-cards) and the [annotated model card template](https://huggingface.co/docs/hub/model-card-annotated).
- Hugging Face, [`huggingface_hub`: upload files to the Hub](https://huggingface.co/docs/huggingface_hub/guides/upload) and [user access tokens](https://huggingface.co/docs/hub/security-tokens).
- MLflow, [PyTorch within MLflow](https://mlflow.org/docs/latest/ml/deep-learning/pytorch/).
- Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (2019).
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT), the reference point for this week's model.

## New terms

release run, training callback, model card metadata (YAML front matter), Hugging Face Hub repository, fine-grained access token, `trust_remote_code`, `PyTorchModelHubMixin`
