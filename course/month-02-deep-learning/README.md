# Month 2 — Deep learning with PyTorch and training at scale

> Days 21–40 · ~40 hours · laptop CPU is enough · Databricks Free Edition for Week 8 (optional)

## Why this month matters

Month 1 gave you the pipe: environment, data versions, tracking, a registry and CI. Month 2 puts a
**deep model** in it, and opens the black box. You build a neural network and an automatic
differentiation engine from scratch, move to PyTorch, learn why training is hard to debug and how
to evaluate what comes out, and then move the pipeline onto a managed platform, Databricks.

You keep the running project from Month 1, the **Build Failure Predictor**, and use its CI-runs
dataset ([make_ci_dataset.py](../../labs/common/make_ci_dataset.py)) to ask an honest question on
Day 24: does a neural network beat XGBoost on tabular data? On this data it roughly ties logistic
regression and XGBoost (test ROC-AUC around 0.71–0.725). The month uses that result to teach when
deep learning does *not* help. Deep learning earns its keep on images, sequences, text and
representations, which Week 7 covers with FashionMNIST, a small sequence task, embeddings with
vector search, and transfer learning from the Hugging Face Hub.

## Outcomes

By Day 40 you can:

1. Explain forward pass, loss, backpropagation and the optimiser step, and build a tiny autograd
   engine that matches PyTorch's gradients.
2. Write a PyTorch training loop with a `Dataset`/`DataLoader`, validation, checkpointing and
   seeds, and debug training with overfit-one-batch, loss-curve reading and gradient checks.
3. Choose optimisers, learning-rate schedules, regularisation and initialisation; do VRAM
   arithmetic; explain mixed precision; and run hyperparameter search with Optuna and nested
   MLflow runs.
4. Build CNNs, sequence models, embeddings with vector search, and fine-tune a pretrained model,
   then evaluate it with confidence intervals, slices and robustness checks.
5. Explain the lakehouse (Delta Lake, Unity Catalog), managed MLflow, and Databricks bundles
   deployed from GitHub Actions with OIDC (no stored secret).
6. Run real multi-process data-parallel training and explain DDP, FSDP and model parallelism with
   memory arithmetic.

## Sessions

| Week | Day | Session |
| --- | --- | --- |
| **5 — Neural networks from first principles** | 21 | [From logistic regression to neural networks: neurons, layers, activations](week-05-neural-networks-from-first-principles/day-021-neurons-layers-activations.md) |
| | 22 | [Backpropagation and automatic differentiation: build a tiny autograd engine](week-05-neural-networks-from-first-principles/day-022-backprop-and-autograd.md) |
| | 23 | [PyTorch fundamentals: tensors, devices, autograd, `nn.Module`](week-05-neural-networks-from-first-principles/day-023-pytorch-fundamentals.md) |
| | 24 | [The training loop and an MLP vs XGBoost on CI runs](week-05-neural-networks-from-first-principles/day-024-training-loop-mlp-vs-xgboost.md) |
| | 25 | [Debugging training + week review](week-05-neural-networks-from-first-principles/day-025-debugging-training-and-week-review.md) |
| **6 — Training in practice** | 26 | [Optimization deep dive: schedules, weight decay, batch size, initialization, normalization](week-06-training-in-practice/day-026-optimization-deep-dive.md) |
| | 27 | [Regularization for deep nets; checkpointing and resuming](week-06-training-in-practice/day-027-regularization-and-checkpointing.md) |
| | 28 | [Hardware for training: CPU vs GPU, CUDA, VRAM math, mixed precision](week-06-training-in-practice/day-028-hardware-and-vram.md) |
| | 29 | [Hyperparameter optimization with Optuna and MLflow nested runs](week-06-training-in-practice/day-029-optuna-mlflow.md) |
| | 30 | [Structuring training code: configs, seeds, PyTorch Lightning + week project](week-06-training-in-practice/day-030-structuring-code-lightning-week-project.md) |
| **7 — Architectures and representation learning** | 31 | [Convolutional neural networks (CNNs) for images](week-07-architectures-and-representations/day-031-cnns-for-images.md) |
| | 32 | [Sequence models: RNNs, LSTMs, and why attention was needed](week-07-architectures-and-representations/day-032-sequence-models-and-why-attention.md) |
| | 33 | [Embeddings and representation learning; vector similarity search](week-07-architectures-and-representations/day-033-embeddings-and-vector-search.md) |
| | 34 | [Transfer learning with pretrained models from Hugging Face Hub](week-07-architectures-and-representations/day-034-transfer-learning-hugging-face.md) |
| | 35 | [Evaluating deep models: slices, robustness, error analysis + week review](week-07-architectures-and-representations/day-035-evaluating-deep-models-and-week-review.md) |
| **8 — Data platforms and distributed training (Databricks)** | 36 | [Databricks fundamentals: workspace, compute, notebooks, Git folders with GitHub](week-08-databricks-and-distributed-training/day-036-databricks-fundamentals-workspace-compute-notebooks-git-folders.md) |
| | 37 | [Lakehouse data: Delta Lake, Unity Catalog, Spark DataFrames for ML data prep](week-08-databricks-and-distributed-training/day-037-lakehouse-data-delta-lake-unity-catalog-spark-dataframes-for-ml-data-prep.md) |
| | 38 | [Managed MLflow on Databricks; Unity Catalog model registry; Databricks Asset Bundles + GitHub Actions](week-08-databricks-and-distributed-training/day-038-managed-mlflow-unity-catalog-registry-asset-bundles-github-actions.md) |
| | 39 | [Distributed training concepts: data parallel (DDP), sharded (FSDP), model parallel; when you need them](week-08-databricks-and-distributed-training/day-039-distributed-training-concepts-ddp-fsdp-model-parallel-when-you-need-them.md) |
| | 40 | [Month 2 capstone: train a deep model on Databricks, tracked, registered and deployed from GitHub Actions](week-08-databricks-and-distributed-training/day-040-month-2-capstone-databricks-deep-model.md) |

## Reference labs

Each session's Build section links to a reference solution in [labs/](../../labs/): `week_05`
to `week_08`. Do the lab yourself in your own `ml-lab` repository first, then compare.

```bash
uv sync --group month-02                    # once: PyTorch (CPU), Lightning, Optuna, faiss, deltalake, ...
uv run python labs/week_05/day_022_tiny_autograd.py        # run any lab as a script
uv run pytest labs/week_05 labs/week_06 labs/week_07 labs/week_08 -q   # run the Month 2 lab tests
uv run ruff check labs/week_05 labs/week_06 labs/week_07 labs/week_08  # lint
```

Everything runs on a laptop CPU. A few labs download data or a small model on first use
(FashionMNIST on Day 31, `all-MiniLM-L6-v2` on Day 33, a small Hugging Face model on Day 34), so
you need internet access once. Lab timings vary with your machine; treat the times in the
sessions as rough.

The Day 39 distributed demos launch two processes on your CPU with `torchrun` and the `gloo`
backend, for example `uv run torchrun --nproc_per_node=2 labs/week_08/ddp_train.py`.

## A note on Databricks

Week 8 teaches Databricks against its current documentation, but the lab host has no Databricks
workspace, Spark or Java. The course handles that in three ways:

- **Code that runs in both places.** The training, gating and packaging code runs locally on
  pandas and PyTorch with SQLite-backed MLflow, and unchanged on Databricks with managed MLflow
  and Unity Catalog. Delta Lake is demonstrated locally with `delta-rs` (the `deltalake` package).
- **Spark code is shown, explained and paired with a pandas twin that runs.** The Spark code was
  only checked for syntax and API names against PySpark.
- **Every Databricks-only step is labelled** *Not executed in the reference run*, with the
  expected behaviour and a link to the documentation. That includes `databricks bundle validate`,
  `deploy` and `run`, and the Databricks steps of the GitHub Actions workflows.

You can follow the whole week without a workspace. To run the Databricks steps yourself, create a
free [Databricks Free Edition](https://www.databricks.com/learn/free-edition) workspace (Day 36).
Free Edition is serverless-only, has usage quotas and has no GPU, so Days 38–40 deploy a small CPU
job. Naming has moved on since older tutorials: Databricks Asset Bundles are now documented as
"Declarative Automation Bundles", Repos are "Git folders", and the CLI and `databricks.yml` are
unchanged.

## Suggested NotebookLM setup for this month

As in Month 1, create one NotebookLM notebook per week. For each week, add:

- the five session files for that week (upload the Markdown files),
- the "Further reading" links from each session that you actually read,
- your own journal entries for the week.

Day 40 asks you to build a **Month 2 review** notebook from Week 8 and your capstone model card,
and to run a self-quiz across the whole month.

## What's next

Month 3 turns a trained model into a product: portable formats (safetensors, ONNX), inference
servers, Kubernetes, observability, testing and drift monitoring, and a Phase 1 capstone. The
packaging and the isolated-load test from Day 38 are the first step.
