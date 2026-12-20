# Day 34 — Transfer learning with pretrained models from Hugging Face Hub

> **Month 2 · Week 7 · Session 34 of 120** · ~2 hours
> **Prerequisites:** Day 26 (optimizers and schedules), Day 27 (regularization), Day 31 (inductive bias), Day 33 (embeddings and sentence-transformers)
> **You will leave with:** a due-diligence checklist for a model on the Hugging Face Hub (license, revision pin, weight format); an experiment that compares no pretraining, a frozen pretrained encoder and three fine-tuning depths on the same small dataset; and a sense of what each costs in parameters, time and accuracy

## Learning objectives

- **Explain** transfer learning and the difference between **feature extraction** and **fine-tuning**.
- **Inspect** a Hub model before using it: license, revision SHA, weight format and intended task.
- **Load** a pretrained model with a new task head, **pin** its revision, and **freeze** chosen layers.
- **Compare** no pretraining, a frozen encoder and fine-tuning at several depths on a small labelled dataset, and **interpret** differences with their uncertainty.
- **Name** the supply-chain risks of pulling models from a public hub.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 33 |
| 0:10–0:45 | Learn | Why transfer works; the Hub; feature extraction vs fine-tuning; supply-chain hygiene |
| 0:45–1:45 | Build | Model facts; TF-IDF and frozen baselines; fine-tune at three depths |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What is the relationship between `nn.Embedding(i)` and a one-hot vector?
2. On the CI-runs data, did entity embeddings beat one-hot encoding? Why or why not?
3. Why did semantic search beat TF-IDF on the commit messages, and which category was it weakest on?
4. What would you store next to a vector index so that you can re-embed safely?

<details>
<summary>Answers</summary>

1. The lookup returns the row `W[i]`, which equals `one_hot(i) @ W`.
2. No: they were slightly worse (mean AUC 0.7173 vs 0.7206), because the columns have tiny cardinality and the problem is near-additive in log-odds.
3. Queries used different words from the documents, so keyword overlap failed while embeddings placed paraphrases close together. It was weakest on `bugfix` and `ci` (0.36 precision@10).
4. The embedding model's name and revision (and the preprocessing), so a mismatch can be detected and the corpus re-embedded.

</details>

## Learn (35 min)

### 1. Why transfer learning works

Training a network from random weights needs a lot of labelled data, because it must learn *everything* — for text, what words are, how grammar works, what sentiment sounds like — from your labels alone. **Transfer learning** reuses a model that has already been **pretrained** on a large, general dataset (usually with a self-supervised objective that needs no labels, like predicting masked words) and adapts it to your task with a small labelled set. The early layers hold generic features (edges, textures, word pieces, syntax) that are useful for almost any task in the same modality; only the last layers need to be task-specific.

> **Infra analogy.** A pretrained model is a base image. You wouldn't build a container from scratch to run one service: you pull a base image with the OS, runtime and libraries, then add your layer. Fine-tuning is the layer on top. Where the analogy breaks: with images you can't inspect what is inside, the "layers" share weights and are not independent, and — unlike an image — the update to your layer changes weights that were already there.

There are two main ways to use a pretrained model:

| Approach | What you train | Cost | When it fits |
| --- | --- | --- | --- |
| **Feature extraction** | Only a small model (e.g. logistic regression) on the frozen model's outputs | Very cheap: one forward pass per example, no backprop through the big model | Small data, tight compute, task similar to the pretraining |
| **Fine-tuning** | A new task head, plus some or all of the pretrained weights, with a small learning rate | Needs backprop through the model, a GPU for anything large, and care | More data, task differs from pretraining, accuracy matters |

**Partial fine-tuning** sits in between: freeze the lower layers, train only the top few. It needs less memory (no gradients or optimizer state for frozen weights; the VRAM math from Day 28 applies) and can reduce overfitting on small data.

Fine-tuning rules of thumb: use a **small learning rate** (1e-5 to 5e-5 for the transformer body; the new head can take a larger one) so you adjust the pretrained weights rather than destroy them; use warm-up and decay (Day 26); train for few epochs (2 to 4); and keep an eye on validation loss, because small data overfits quickly. Large models are rarely fine-tuned fully any more; Day 83 returns with parameter-efficient methods (PEFT, LoRA) that train a tiny fraction of the weights.

We use text because that's where transfer learning is most dramatic, but the model here is a **transformer**. We don't implement transformers until Month 4. For today, treat it as a function from token ids to vectors, with a known number of layers, and focus on how to *use* it.

### 2. The Hugging Face Hub

The **Hugging Face Hub** is a Git-based registry for models, datasets and demo apps. Think of it as a package registry plus a container registry, with model cards as READMEs. Each repo has branches, commits and files, so you can pin an exact commit. The libraries you'll use:

- `transformers`: model architectures and `AutoModel…`/`AutoTokenizer` loaders.
- `datasets`: dataset loading with caching.
- `huggingface_hub`: API client to query the Hub and download files.
- `sentence-transformers`: wrappers for embedding models (Day 33).

Because the Hub is public and anyone can upload, treat a model like any other third-party dependency. A due-diligence checklist:

1. **License.** `apache-2.0` and `mit` are permissive; some models carry research-only or "community" licenses with usage limits. Check before it ships in a product. *Note that the license of a model and the license of its training data can differ.*
2. **Pin the revision.** A model repo is mutable: a branch such as `main` can change under you. `from_pretrained(..., revision="<commit sha>")` pins it, just like pinning a Docker image by digest rather than by tag.
3. **Weight format.** Prefer **safetensors**, a format that stores raw tensors only. Older `.bin`/`.pt` files are Python **pickles**, and unpickling can execute arbitrary code, so loading an untrusted pickle is equivalent to running an untrusted script. Day 41 digs into this.
4. **`trust_remote_code`.** Some repos ship Python modelling code that runs on load if you pass `trust_remote_code=True`. Don't, unless you have read the code and pinned the revision.
5. **The model card.** Intended use, training data, known limitations and evaluation. If there's no card, that's a signal too.
6. **Provenance and reproducibility.** Record the model id and SHA next to every experiment (Day 16's MLflow params are the place), and cache the weights somewhere you control for production, rather than downloading from the public Hub on every cold start.

> **In production.** Mirror the models you depend on into your own registry or object storage, scan them like any artifact, pin by SHA, and set `HF_HUB_OFFLINE=1` in the serving environment so a deployment never reaches out to the internet. Azure AI Foundry, Databricks Unity Catalog and others offer managed model catalogues for the same reason.

### 3. Judging a transfer-learning result

Three points make comparisons here honest:

- **Compare against the cheap baseline.** A TF-IDF + logistic regression model takes a second to train; a fine-tuned transformer takes minutes to hours. The gain has to justify the difference in cost, latency and operational complexity.
- **Sampling uncertainty.** A test accuracy `p` measured on `n` examples has a standard error of `sqrt(p(1−p)/n)`: with `n = 1066` and `p ≈ 0.7`, about ±1.4 points (so a 95% interval of roughly ±2.8). Differences of one or two points between single runs are not evidence.
- **Training budget is part of the result.** A mode that looks worse may just be undertrained with your settings (we'll see one).

## Build (60 min)

Code: [`labs/week_07/transfer.py`](../../../labs/week_07/transfer.py) and [`day_034_transfer.py`](../../../labs/week_07/day_034_transfer.py). Requires network access for the first run (the Hub, plus the Rotten Tomatoes dataset, in total about 100 MB).

```bash
uv run python labs/week_07/day_034_transfer.py
```

The reference run took 5m38s on a 4-thread CPU on a busy shared machine; expect 3 to 6 minutes on a quiet one. Printing a "LOAD REPORT" for each model is normal; we'll come back to it.

I first tried `distilbert/distilbert-base-uncased` (66M parameters) and abandoned it: on the loaded CPU one fine-tuning run took over 27 minutes. Choosing a model that fits your compute is the first real engineering decision in transfer learning. We use `all-MiniLM-L6-v2` (22.7M parameters, 6 layers) with 1,000 training examples and 48 tokens per input.

### Step 1 — Know what you are downloading (10 min)

The lab queries the Hub API for the facts in the checklist:

```text
{'id': 'distilbert/distilbert-base-uncased', 'revision_sha': '12040accade4e8a0f71eabdb258fecc2e7e948be',
 'license': 'apache-2.0', 'library': 'transformers', 'pipeline_tag': 'fill-mask',
 'has_safetensors': True, 'has_pickle_weights': True}
{'id': 'sentence-transformers/all-MiniLM-L6-v2', 'revision_sha': '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
 'license': 'apache-2.0', 'library': 'sentence-transformers', 'pipeline_tag': 'sentence-similarity',
 'has_safetensors': True, 'has_pickle_weights': True}
```

(The lab prints each dictionary on one line; these are wrapped.) **What just happened?** Both models are Apache-2.0 licensed and ship safetensors weights *and* pickle `.bin` files. That second fact is why the format matters: `from_pretrained` prefers safetensors when they exist, but the pickle files are also in the repo, and a library or script that picks them up will execute whatever they contain. Also note the `pipeline_tag`. `fill-mask` and `sentence-similarity` describe what each was *built* to do; neither is a sentiment classifier. They are good *encoders*, and we have to add a head.

The SHAs are the commits we ran against. They will have changed by the time you run this if the repos have been updated, and that's exactly why you pin: `AutoModel.from_pretrained(name, revision=sha)`. The lab's `finetune` takes a `revision=` argument for it.

### Step 2 — Baselines (10 min)

The task is **Rotten Tomatoes** movie review snippets, positive or negative: 1,000 random training examples (positive rate 0.49) and the full 1,066-example test split. One example: *"this is pure , exciting moviemaking . you won't exactly know what's happening but you'll be blissfully exhausted ."*

```text
TF-IDF + logistic regression (no pretraining)  : test accuracy 0.686
frozen MiniLM embeddings + logistic regression : test accuracy 0.707
```

**What just happened?** The no-pretraining baseline gets 68.6%. Swapping the TF-IDF features for the frozen MiniLM embeddings (feature extraction: forward pass only, no gradients through the transformer, train a logistic regression on the 384-dimensional output) gets 70.7%. That's a gain of 2.1 points, and with a standard error of about 1.4 points on each number, **it is not clearly significant**. What it does tell you: for this task, general-purpose sentence embeddings are not far better than word counts. They were trained to capture *topical* similarity (Day 33's search), and sentiment is a different axis.

### Step 3 — Fine-tune at three depths (30 min)

`finetune` loads `AutoModelForSequenceClassification` (the encoder plus a new, randomly initialised classification head), freezes some layers, and trains with AdamW, a one-cycle learning-rate schedule, 2 epochs, batch size 16. Three modes:

- `head`: freeze the encoder; train only the pooler and classifier.
- `top2`: also train the last two of the six transformer layers.
- `full`: train everything.

```text
mode          trainable     of total  test acc  seconds
head            148,610   22,713,986     0.644       37
top2          3,697,538   22,713,986     0.760       66
full         22,713,986   22,713,986     0.776      140
```

**What just happened?**

- **Fine-tuning beat both baselines** when enough of the network is allowed to move: 76.0% for `top2` and 77.6% for `full`, against 70.7% (frozen) and 68.6% (TF-IDF). The gaps to the baselines (5 to 9 points) are well outside the ±1.4-point standard error. The gap between `top2` and `full` (1.6 points) is not.
- **`head` is *worse* than the frozen baseline** (64.4% vs 70.7%), and the reason is instructive, not a bug. A pooler and classifier trained at lr 1e-3 for 126 steps on a frozen encoder whose output was never shaped for sentiment is undertrained: the frozen-feature baseline trains a logistic regression to convergence on exactly the same kind of features. Treat the number as "this budget is too small", not as "head-only training is bad". I did not tune it. Do tune it, if you like (an experiment below).
- **Cost scales with what you unfreeze.** `top2` trained 16% of the parameters and took 66 s; `full` trained them all and took 140 s, about twice the time. Here the time is dominated by the forward pass and the 6-layer backward pass; on a GPU the picture changes, but memory (gradients and Adam state for every trainable weight, per Day 28) scales the same way.
- **One seed, one subset, one split.** We have not repeated this, so treat the ordering `full ≥ top2 > frozen > TF-IDF > head` as suggestive. Repeat with three seeds and look at the spread before you believe a 1.6-point difference.

Now the LOAD REPORT, which you will see for every `from_pretrained` of an encoder into a classification model:

```text
[transformers] BertForSequenceClassification LOAD REPORT from: sentence-transformers/all-MiniLM-L6-v2
Key               | Status  |
classifier.bias   | MISSING |
classifier.weight | MISSING |
- MISSING: those params were newly initialized because missing from the checkpoint.
```

It's the library telling you which weights it *invented*: the classifier head is not in the checkpoint, so it's randomly initialised, and anything you evaluate before training it is noise. **Always read the load report.** The opposite message — *unexpected* keys or large numbers of missing keys in the body — means you loaded the wrong architecture or the wrong checkpoint, and the model is silently broken.

> **Scope note:** everything ran on CPU with 4 threads; no GPU was used. On a GPU you would also use `torch.autocast` (Day 28), larger batches and larger models.

### Experiments to try (optional)

1. Run `finetune(data, mode="head", lr=1e-2)` and `epochs=6`. Does the `head` gap to the frozen baseline close? What does that say about the 0.644?
2. Repeat `top2` and `full` for seeds 0, 1 and 2 (the `seed` argument) and compute the mean and spread.
3. Change `n_train` to 200 and 4000. Where do fine-tuned and frozen/TF-IDF models cross over?
4. Pin `revision=` to the SHA from Step 1 in `finetune` and confirm the loaded model is unchanged.

## Reflect (15 min)

### Check your understanding

1. What's the difference between feature extraction and fine-tuning? Give one reason to prefer each.
2. Why is a small learning rate used when fine-tuning the body of a pretrained model?
3. Name four things you'd check on a Hub model page before using it in a product.
4. Why is pinning `revision=` important, and what's the Docker equivalent?
5. In the experiment, `head` (0.644) scored below the frozen-embedding baseline (0.707). Give the most likely explanation and how you'd test it.
6. `top2` scored 0.760 and `full` 0.776 on 1,066 test examples. Can you say `full` is better?

<details>
<summary>Answers</summary>

1. Feature extraction keeps the model frozen and trains a small model on its outputs: cheap, stable, good for small data or a task close to the pretraining. Fine-tuning updates (some of) the weights: more accurate when the task differs or data is sufficient, but costs compute and memory and can overfit.
2. The pretrained weights already encode useful structure; a large step can overwrite it ("catastrophic forgetting") and destabilise training. Small steps adapt the model gently.
3. Any four of: license, intended task and training data (model card), revision SHA, weight format (safetensors vs pickle), `trust_remote_code`, who published it, download counts and community discussion, evaluation results.
4. A branch like `main` can change, so the same name can give different weights over time. Pinning to a commit SHA freezes it, like referencing an image by digest instead of by the `latest` tag.
5. The head-only run is undertrained (126 optimizer steps at a fixed lr on features not tuned for sentiment), whereas the baseline fits a logistic regression to convergence. Test by training longer and at several learning rates, and see whether it approaches the baseline.
6. No. The standard error on each accuracy is about 1.3 points and the two models were evaluated on the same examples once, with one seed. A 1.6-point difference is within the noise; you'd need repeated seeds or a paired test.

</details>

### Journal prompt

In `ml-lab/journal/day-034.md`: *"Think of a task at work (classifying support tickets, tagging incident reports, triaging alerts). Write the due-diligence checklist you would require before a pretrained model from a public hub is allowed into that system. Who signs off? Where is the model stored? What do you do when the upstream repo changes or disappears?"*

### Study with NotebookLM

Add to your Week 7 notebook: this session, the Hugging Face [Fine-tuning a pretrained model](https://huggingface.co/docs/transformers/training) guide, the [Hub security documentation on pickle](https://huggingface.co/docs/hub/security-pickle), and the [model card documentation](https://huggingface.co/docs/hub/model-cards).

Prompts to run:

1. "Explain feature extraction versus fine-tuning with a table of cost, accuracy, risk of overfitting and when to use each."
2. "Why are pickle files dangerous, and how does safetensors avoid the problem? What can still go wrong?"
3. "Quiz me with eight questions on supply-chain hygiene for pretrained models."

## Stretch goals (optional)

- Add a **validation split** from the training subset and use it to choose the number of epochs and the learning rate for each mode, instead of fixing them.
- Compare against a model of a different family on the same budget (for example `distilbert/distilbert-base-uncased` with 200 training examples, if you have the time).
- Write a CI check that fails if a `from_pretrained(` call in the repo has no `revision=` argument.
- Use `huggingface_hub.scan_cache_dir()` to list what you have downloaded and how large it is.

## Further reading

- Howard and Ruder, [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146): the paper that made the recipe (gradual unfreezing, discriminative learning rates) mainstream in NLP.
- Yosinski et al., [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792).
- Hugging Face, [Transformers documentation: Fine-tuning](https://huggingface.co/docs/transformers/training) and [Hub documentation: Security](https://huggingface.co/docs/hub/security).
- [safetensors](https://github.com/huggingface/safetensors) and the [pickle security guide](https://huggingface.co/docs/hub/security-pickle).
- Next: [Day 35](day-035-evaluating-deep-models-and-week-review.md) evaluates a deep model properly.

## New terms

**transfer learning**, **pretrained model**, **feature extraction**, **fine-tuning**, **partial fine-tuning**, **Hugging Face Hub**, **model card**, **revision (commit SHA)**, **safetensors**, **pickle**, **catastrophic forgetting**, **classification head**, **self-supervised learning**
