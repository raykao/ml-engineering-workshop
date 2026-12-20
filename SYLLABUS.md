# Syllabus

**Goal:** become proficient at creating, training, evaluating, packaging and serving machine
learning (ML) models, and understand the full stack underneath them. That stack runs from the math
in a training loop to the GPU (Graphics Processing Unit) node pool serving a quantized model behind
an autoscaled endpoint, with evals gating every release in CI.

**Format:** 24 weeks · 5 sessions a week · ~2 hours a session · **120 sessions, ~240 hours**.

## Why 6 months, not 3

You asked for 3 months at 2 hours a day if that's enough. Honest assessment: it isn't enough for the
end goal you described.

| Scope | Approx. hours to "can do it unassisted" |
| --- | --- |
| Data handling, ML math intuition, classical ML, evaluation | ~40 |
| Reproducibility: experiment tracking, data versioning, CI for ML | ~20 |
| Deep learning and PyTorch, training at scale, data platforms (Databricks) | ~40 |
| Packaging and serving: ONNX, inference servers, Kubernetes, monitoring | ~40 |
| Transformers and large language models (LLMs) from the inside | ~40 |
| Fine-tuning and LLM evaluation | ~40 |
| Quantization, GGUF and llama.cpp, LLM serving engines, GPU infrastructure | ~40 |
| **Total (incl. capstones)** | **~260** |

Three months is 120 hours: enough for the first half. So the course is split into two
**phases**, each of which stands on its own:

- **Phase 1 (Months 1–3): Ship a classical or deep learning model end to end.** At the end of Day 60 you
  can take a problem from raw data to a tested, versioned, ONNX (Open Neural Network Exchange)
  model served from Kubernetes, with evals and monitoring. If you stop here, you have a complete
  and useful skill set.
- **Phase 2 (Months 4–6): Do the same for language models.** Build a tiny GPT (Generative
  Pre-trained Transformer) from scratch, fine-tune open-weight models, build serious LLM evals,
  quantize to GGUF, and serve with llama.cpp, Ollama and vLLM on GPU infrastructure.

Your infrastructure background saves real time. Containers, Kubernetes, CI/CD (Continuous
Integration / Continuous Delivery), observability and cloud are already solved for you, so those
sessions focus on what's *different* about ML workloads. The time goes into the parts that are
genuinely new: math intuition, training dynamics and evaluation.

> **Pacing tip:** life happens. If you miss a day, don't skip ahead. Use the Friday session (which
> is lighter on new material) to catch up. Adding one buffer week per phase (26 weeks total) is
> completely reasonable.

## The daily rhythm

Every session is ~2 hours with the same shape:

| Time | Block | What you do |
| --- | --- | --- |
| 0:00–0:10 | **Warm-up** | Recall questions from last session (spaced repetition) |
| 0:10–0:50 | **Learn** | The "academic" part: concepts, math, papers, architecture |
| 0:50–1:45 | **Build** | Hands-on lab, demo or workshop |
| 1:45–2:00 | **Reflect** | Self-check questions, learning journal, NotebookLM study prompts |

Fridays are **consolidation days**: a short review, then a week project that ties the week
together and becomes part of your portfolio.

## Tools you'll use

| Tool | Role in the course |
| --- | --- |
| **Python, uv, Jupyter, VS Code** | Your workbench. `uv` manages Python versions and dependencies; Jupyter (via VS Code) for exploration. |
| **GitHub** | Source of truth for code, data pointers, models and decisions. Your `ml-lab` portfolio repo. |
| **GitHub Actions** | CI for ML: tests, training jobs, eval gates, model packaging, attestations and deploys. |
| **GitHub Copilot** | Pair programmer, especially for boilerplate. Learn concepts yourself first. |
| **Google NotebookLM** (renamed **Gemini Notebook** in July 2026) | Study companion grounded in *your* sources: papers, docs and these session notes. Audio overviews, quizzes, flashcards. The course keeps the familiar NotebookLM name. |
| **MLflow** | Experiment tracking, model registry, model packaging and (later) LLM evaluation and tracing. |
| **DVC (Data Version Control)** | Versioning datasets and pipelines alongside Git. |
| **scikit-learn, XGBoost** | Classical ML. |
| **PyTorch** | Deep learning and LLMs. |
| **Databricks** | Managed data and ML platform: Spark, Delta Lake, Unity Catalog, managed MLflow, distributed training. |
| **Hugging Face** | Model hub, `transformers`, `datasets`, PEFT (Parameter-Efficient Fine-Tuning), TRL (Transformer Reinforcement Learning). |
| **ONNX and ONNX Runtime** | Portable model format and fast cross-platform inference. |
| **GGUF, llama.cpp, Ollama** | Quantized LLM format and the CPU/edge-friendly inference stack. |
| **vLLM, Triton, KServe** | Production model serving on GPUs and Kubernetes. |

**Compute:** Months 1–3 run on a laptop CPU. From Month 2 onwards some labs need a GPU. Use
Google Colab, Databricks or a cloud GPU VM (Virtual Machine) on Azure. Each lab says
what it needs, and there's always a CPU-sized fallback.

## Milestones

| End of | You can… | Portfolio artifact |
| --- | --- | --- |
| Month 1 (Day 20) | Train, evaluate and compare classical models reproducibly, with CI gating on eval metrics | `ml-lab`: build-failure predictor with MLflow, DVC and GitHub Actions |
| Month 2 (Day 40) | Build and train neural networks in PyTorch; run training on Databricks | Deep model trained on Databricks, deployed via bundles (Declarative Automation Bundles, formerly Databricks Asset Bundles) from Actions |
| Month 3 (Day 60) | **Ship it**: export to ONNX, serve on Kubernetes, monitor drift, gate releases on evals | Phase 1 capstone, a production-shaped ML service |
| Month 4 (Day 80) | Explain and implement a transformer; train a tiny GPT; build retrieval-augmented generation (RAG) | Your own tiny GPT on Hugging Face Hub, plus a RAG demo with evals |
| Month 5 (Day 100) | Fine-tune open-weight LLMs with LoRA (Low-Rank Adaptation) and DPO (Direct Preference Optimization); build an LLM eval suite | Fine-tuned model with an eval suite gating releases in CI |
| Month 6 (Day 120) | Quantize (GGUF, INT4), serve with llama.cpp and vLLM on GPU Kubernetes, benchmark, secure the model supply chain | Final capstone, an end-to-end model product |

---

## Month 1 — Foundations: data, math, classical ML, reproducibility

**Month overview:** [Month 1 README](course/month-01-foundations/README.md): setup, weekly plan and capstone.

**Theme:** learn the ML mental model on problems small enough to understand completely. By the end
of the month you'll have trained dozens of models on a synthetic "will this CI build fail?" dataset
and wired the whole thing into MLflow, DVC and GitHub Actions.

**Running project:** *Build Failure Predictor*: predict whether a GitHub Actions run will fail from
features of the change (lines changed, files touched, tests touched, runner OS, author history…).

### Week 1 — Orientation and tooling

| Day | Session | Learn | Build |
| --- | --- | --- | --- |
| [1](course/month-01-foundations/week-01-orientation-and-tooling/day-001-the-ml-landscape.md) | **The ML landscape for an infrastructure engineer** | What ML is (and isn't); training vs inference; the model lifecycle mapped to the software lifecycle; the full stack from data to serving | Course setup; explore the course map; run your first model in 10 lines |
| [2](course/month-01-foundations/week-01-orientation-and-tooling/day-002-your-ml-workstation.md) | **Your ML workstation** | Python environments, `uv`, Jupyter kernels, notebooks vs scripts, dev containers and Codespaces | Create your `ml-lab` repo with `uv`, a dev container, Jupyter in VS Code and a first CI check |
| [3](course/month-01-foundations/week-01-orientation-and-tooling/day-003-numpy-and-arrays.md) | **NumPy and the array mental model** | Arrays, shapes, dtypes, vectorization, broadcasting (the precursor to tensors) | Vectorize slow Python loops; measure speedups; shape-debugging drills |
| [4](course/month-01-foundations/week-01-orientation-and-tooling/day-004-pandas-and-eda.md) | **pandas and exploratory data analysis (EDA)** | DataFrames, dtypes, missing data, groupby, distributions, correlation vs causation | EDA (exploratory data analysis) of the CI-runs dataset; find the imbalance, the skew, the missing values, and the suspicious column |
| [5](course/month-01-foundations/week-01-orientation-and-tooling/day-005-learning-system-and-review.md) | **Your learning system + Week 1 review** | How to study a technical field: spaced repetition, Feynman technique, reading papers | Set up NotebookLM notebooks and your learning journal; week challenge: EDA report |

### Week 2 — The math you actually need

| Day | Session | Learn | Build |
| --- | --- | --- | --- |
| [6](course/month-01-foundations/week-02-math-you-actually-need/day-006-vectors-and-similarity.md) | **Linear algebra I: vectors and similarity** | Vectors as data points, norms, dot product, cosine similarity, distance | Build a tiny "find similar CI runs" search with cosine similarity |
| [7](course/month-01-foundations/week-02-math-you-actually-need/day-007-matrices-and-transformations.md) | **Linear algebra II: matrices as transformations** | Matrix multiplication, shapes, `y = Wx + b`, a neural layer as a matrix, intuition for embeddings | Implement a dense layer and batch inference by hand in NumPy |
| [8](course/month-01-foundations/week-02-math-you-actually-need/day-008-calculus-and-gradient-descent.md) | **Calculus for ML: gradients and gradient descent** | Derivatives, partial derivatives, gradients, the chain rule, learning rate | Implement gradient descent from scratch; visualize it converging and diverging |
| [9](course/month-01-foundations/week-02-math-you-actually-need/day-009-probability-and-statistics.md) | **Probability and statistics for ML** | Distributions, expectation, variance, conditional probability, Bayes' rule, likelihood, sampling | Simulate and estimate; bootstrap a confidence interval for a failure rate |
| [10](course/month-01-foundations/week-02-math-you-actually-need/day-010-regression-from-scratch.md) | **Putting it together: regression from scratch** | Loss functions, maximum likelihood, linear and logistic regression | Build linear and logistic regression in pure NumPy; check against scikit-learn |

### Week 3 — Classical machine learning with scikit-learn

| Day | Session | Learn | Build |
| --- | --- | --- | --- |
| [11](course/month-01-foundations/week-03-classical-ml/day-011-supervised-learning-workflow.md) | **The supervised learning workflow** | Features, labels, train/validation/test splits, baselines, **data leakage** | Train your first build-failure model; fall into (and climb out of) the leakage trap |
| [12](course/month-01-foundations/week-03-classical-ml/day-012-metrics-your-first-evals.md) | **Metrics: your first evals** | Confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC, calibration, cost-based thresholds | Write an evaluation report; pick a decision threshold from a cost model |
| [13](course/month-01-foundations/week-03-classical-ml/day-013-generalization-and-overfitting.md) | **Generalization and overfitting** | Bias–variance trade-off, regularization (L1/L2), cross-validation, learning curves | Diagnose under- and overfitting with learning and validation curves |
| [14](course/month-01-foundations/week-03-classical-ml/day-014-trees-and-ensembles.md) | **Trees and ensembles** | Decision trees, random forests, gradient boosting (XGBoost), feature importance, hyperparameter search | Beat your logistic regression with gradient boosting; tune it properly |
| [15](course/month-01-foundations/week-03-classical-ml/day-015-pipelines-and-feature-engineering.md) | **Feature engineering, Pipelines + Week 3 project** | Encoding, scaling, imputation, interactions, time-based splits, `Pipeline` | Week project: best model you can build, with a written eval report |

### Week 4 — Reproducible ML: MLflow, data versioning and CI

| Day | Session | Learn | Build |
| --- | --- | --- | --- |
| [16](course/month-01-foundations/week-04-reproducible-ml/day-016-experiment-tracking-with-mlflow.md) | **Experiment tracking with MLflow** | Why tracking matters; experiments, runs, parameters, metrics, artifacts; autologging; tracking server architecture | Track every week 3 experiment in MLflow; compare runs in the UI |
| [17](course/month-01-foundations/week-04-reproducible-ml/day-017-mlflow-models-and-registry.md) | **MLflow Models and the Model Registry** | Model flavors, signatures, `pyfunc`, registry, versions and aliases (champion/challenger) | Register a model, promote it with aliases, serve it over REST with `mlflow models serve` |
| [18](course/month-01-foundations/week-04-reproducible-ml/day-018-data-versioning-with-dvc.md) | **Data and artifact versioning** | Why Git isn't enough for data; DVC vs Git LFS (Large File Storage); remotes on object storage; pipelines (`dvc.yaml`) | Put the dataset and training pipeline under DVC; reproduce a run from a commit |
| [19](course/month-01-foundations/week-04-reproducible-ml/day-019-github-actions-for-ml.md) | **GitHub Actions for ML** | Testing ML code, data validation, training in CI, eval gates, reporting metrics on PRs | Workflow that trains, evaluates, blocks regressions and comments metrics on the PR |
| [20](course/month-01-foundations/week-04-reproducible-ml/day-020-month-1-capstone.md) | **Month 1 capstone** | Model cards; reproducibility checklist; retrospective | Ship a reproducible build-failure predictor: DVC data, MLflow registry, CI eval gate, model card |

---

## Month 2 — Deep learning with PyTorch and training at scale

**Month overview:** [Month 2 README](course/month-02-deep-learning/README.md): setup, weekly plan and capstone.

**Theme:** open the black box. Build a neural network and an automatic differentiation engine from
scratch, then move to PyTorch, the hardware that makes training fast, and Databricks for data and
training at scale.

| Week | Day | Session |
| --- | --- | --- |
| **5 — Neural networks from first principles** | [21](course/month-02-deep-learning/week-05-neural-networks-from-first-principles/day-021-neurons-layers-activations.md) | From logistic regression to neural networks: neurons, layers, activations |
| | [22](course/month-02-deep-learning/week-05-neural-networks-from-first-principles/day-022-backprop-and-autograd.md) | Backpropagation and automatic differentiation: build a tiny autograd engine |
| | [23](course/month-02-deep-learning/week-05-neural-networks-from-first-principles/day-023-pytorch-fundamentals.md) | PyTorch fundamentals: tensors, devices, autograd, `nn.Module` |
| | [24](course/month-02-deep-learning/week-05-neural-networks-from-first-principles/day-024-training-loop-mlp-vs-xgboost.md) | The training loop: `Dataset`/`DataLoader`, loss, optimizers (SGD, Adam); a multilayer perceptron (MLP) vs XGBoost on CI runs |
| | [25](course/month-02-deep-learning/week-05-neural-networks-from-first-principles/day-025-debugging-training-and-week-review.md) | Debugging training (overfit one batch, loss curves, gradient checks) + week review |
| **6 — Training in practice** | [26](course/month-02-deep-learning/week-06-training-in-practice/day-026-optimization-deep-dive.md) | Optimization deep dive: learning-rate schedules, weight decay, batch size, initialization, normalization |
| | [27](course/month-02-deep-learning/week-06-training-in-practice/day-027-regularization-and-checkpointing.md) | Regularization for deep nets: dropout, early stopping, augmentation; checkpointing and resuming |
| | [28](course/month-02-deep-learning/week-06-training-in-practice/day-028-hardware-and-vram.md) | Hardware for training: CPU vs GPU, CUDA, VRAM (video memory) math, mixed precision (FP16/BF16), cloud GPU options |
| | [29](course/month-02-deep-learning/week-06-training-in-practice/day-029-optuna-mlflow.md) | Hyperparameter optimization with Optuna and MLflow nested runs |
| | [30](course/month-02-deep-learning/week-06-training-in-practice/day-030-structuring-code-lightning-week-project.md) | Structuring training code: configs, seeds, PyTorch Lightning + week project |
| **7 — Architectures and representation learning** | [31](course/month-02-deep-learning/week-07-architectures-and-representations/day-031-cnns-for-images.md) | Convolutional neural networks (CNNs) for images |
| | [32](course/month-02-deep-learning/week-07-architectures-and-representations/day-032-sequence-models-and-why-attention.md) | Sequence models: RNNs (recurrent neural networks), LSTMs (long short-term memory networks), and why attention was needed |
| | [33](course/month-02-deep-learning/week-07-architectures-and-representations/day-033-embeddings-and-vector-search.md) | Embeddings and representation learning; vector similarity search |
| | [34](course/month-02-deep-learning/week-07-architectures-and-representations/day-034-transfer-learning-hugging-face.md) | Transfer learning with pretrained models from Hugging Face Hub |
| | [35](course/month-02-deep-learning/week-07-architectures-and-representations/day-035-evaluating-deep-models-and-week-review.md) | Evaluating deep models: slices, robustness, error analysis + week review |
| **8 — Data platforms and distributed training (Databricks)** | [36](course/month-02-deep-learning/week-08-databricks-and-distributed-training/day-036-databricks-fundamentals-workspace-compute-notebooks-git-folders.md) | Databricks fundamentals: workspace, compute, notebooks, Git folders with GitHub |
| | [37](course/month-02-deep-learning/week-08-databricks-and-distributed-training/day-037-lakehouse-data-delta-lake-unity-catalog-spark-dataframes-for-ml-data-prep.md) | Lakehouse data: Delta Lake, Unity Catalog, Spark DataFrames for ML data prep |
| | [38](course/month-02-deep-learning/week-08-databricks-and-distributed-training/day-038-managed-mlflow-unity-catalog-registry-asset-bundles-github-actions.md) | Managed MLflow on Databricks; Unity Catalog model registry; Databricks Asset Bundles (now called Declarative Automation Bundles) + GitHub Actions |
| | [39](course/month-02-deep-learning/week-08-databricks-and-distributed-training/day-039-distributed-training-concepts-ddp-fsdp-model-parallel-when-you-need-them.md) | Distributed training concepts: data parallel (DDP), sharded (FSDP), model parallel; when you need them |
| | [40](course/month-02-deep-learning/week-08-databricks-and-distributed-training/day-040-month-2-capstone-databricks-deep-model.md) | **Month 2 capstone:** train a deep model on Databricks, tracked, registered and deployed from GitHub Actions |

## Month 3 — Shipping models: packaging, serving, evals and MLOps

**Month overview:** [Month 3 README](course/month-03-shipping-models/README.md): setup, weekly plan and capstone.

**Theme:** turn a trained model into a product. Portable formats, inference servers, Kubernetes,
observability, testing, drift monitoring and continuous training. This is where your background
pays off most.

| Week | Day | Session |
| --- | --- | --- |
| **9 — Model artifacts and portable formats** | [41](course/month-03-shipping-models/week-09-model-artifacts-and-formats/day-041-model-files-and-safetensors.md) | What is a model file? Weights, architecture, `state_dict`, pickle risks, safetensors |
| | [42](course/month-03-shipping-models/week-09-model-artifacts-and-formats/day-042-onnx-graph-opsets-export.md) | ONNX: the graph intermediate representation (IR), opsets, exporting from PyTorch and scikit-learn |
| | [43](course/month-03-shipping-models/week-09-model-artifacts-and-formats/day-043-onnx-runtime-providers-parity.md) | ONNX Runtime: execution providers (CPU, CUDA, TensorRT, DirectML), output-parity testing |
| | [44](course/month-03-shipping-models/week-09-model-artifacts-and-formats/day-044-graph-optimization-int8-quantization.md) | Graph optimization and INT8 quantization with ONNX Runtime; benchmarking size, latency, accuracy |
| | [45](course/month-03-shipping-models/week-09-model-artifacts-and-formats/day-045-packaging-signing-attestations.md) | Packaging and supply chain: containers, model cards, signing and GitHub artifact attestations + week review |
| **10 — Serving and inference infrastructure** | [46](course/month-03-shipping-models/week-10-serving-infrastructure/day-046-inference-patterns-latency-slos.md) | Inference patterns: batch, online, streaming, edge; latency, throughput, SLOs (service-level objectives) |
| | [47](course/month-03-shipping-models/week-10-serving-infrastructure/day-047-fastapi-onnx-inference-api.md) | Building an inference API: FastAPI + ONNX Runtime, schemas, health checks, load testing |
| | [48](course/month-03-shipping-models/week-10-serving-infrastructure/day-048-model-servers-mlflow-bentoml-triton.md) | Model servers: MLflow serving, BentoML, NVIDIA Triton Inference Server, dynamic batching |
| | [49](course/month-03-shipping-models/week-10-serving-infrastructure/day-049-kubernetes-kserve-autoscaling.md) | Kubernetes for inference: KServe, autoscaling (HPA, KEDA, scale-to-zero), GPU scheduling, canary rollouts |
| | [50](course/month-03-shipping-models/week-10-serving-infrastructure/day-050-observability-for-models.md) | Observability for models: metrics, logs, traces (OpenTelemetry), prediction logging + week project |
| **11 — Evals, testing and monitoring** | [51](course/month-03-shipping-models/week-11-evals-testing-and-monitoring/day-051-evaluation-strategy.md) | Evaluation strategy: offline vs online, golden sets, slices, statistical significance |
| | [52](course/month-03-shipping-models/week-11-evals-testing-and-monitoring/day-052-testing-ml-systems.md) | Testing ML systems: data validation, behavioral tests, the ML Test Score rubric |
| | [53](course/month-03-shipping-models/week-11-evals-testing-and-monitoring/day-053-drift-and-monitoring.md) | Drift and monitoring: data drift vs concept drift, PSI (population stability index) and KS (Kolmogorov–Smirnov) tests, Evidently |
| | [54](course/month-03-shipping-models/week-11-evals-testing-and-monitoring/day-054-continuous-training-pipelines.md) | Continuous training pipelines: retraining triggers, champion/challenger, shadow and A/B deployments |
| | [55](course/month-03-shipping-models/week-11-evals-testing-and-monitoring/day-055-responsible-ml-governance.md) | Responsible ML: fairness, explainability (SHAP), governance + week review |
| **12 — Phase 1 capstone** | [56](course/month-03-shipping-models/week-12-phase-1-capstone/day-056-capstone-design-evals-first.md) | Capstone design: choose a problem, **define evals first**, write the architecture doc |
| | [57](course/month-03-shipping-models/week-12-phase-1-capstone/day-057-build-data-pipeline-training.md) | Build: data pipeline, training, tracking |
| | [58](course/month-03-shipping-models/week-12-phase-1-capstone/day-058-build-onnx-serving-kubernetes.md) | Build: ONNX export, serving container, Kubernetes manifests |
| | [59](course/month-03-shipping-models/week-12-phase-1-capstone/day-059-build-cicd-eval-gates.md) | Build: CI/CD with eval gates, attestations, deployment, monitoring |
| | [60](course/month-03-shipping-models/week-12-phase-1-capstone/day-060-demo-day-self-assessment.md) | **Demo day** and Phase 1 self-assessment |

## Month 4 — Transformers and language models from the inside

**Month overview:** [Month 4 README](course/month-04-transformers-and-llms/README.md): setup, weekly plan and capstone.

**Theme:** demystify LLMs by building one. Tokenizers, attention, a GPT you train yourself, and the
mechanics of LLM inference that drive every serving decision in Month 6.

| Week | Day | Session |
| --- | --- | --- |
| **13 — Text as data** | [61](course/month-04-transformers-and-llms/week-13-text-as-data/day-061-tokenization-and-bpe.md) | Tokenization: BPE (byte-pair encoding), WordPiece, SentencePiece; build a BPE tokenizer |
| | [62](course/month-04-transformers-and-llms/week-13-text-as-data/day-062-bigram-language-model.md) | Language modeling as next-token prediction; a bigram model; cross-entropy and perplexity |
| | [63](course/month-04-transformers-and-llms/week-13-text-as-data/day-063-attention-from-scratch.md) | Attention from scratch: queries, keys, values, scaled dot-product, causal masking |
| | [64](course/month-04-transformers-and-llms/week-13-text-as-data/day-064-the-transformer-block.md) | The transformer block: multi-head attention, MLP, residuals, LayerNorm, positional encodings (RoPE) |
| | [65](course/month-04-transformers-and-llms/week-13-text-as-data/day-065-paper-day-attention.md) | Paper day: *Attention Is All You Need* with NotebookLM + week review |
| **14 — Build and train a small GPT** | [66](course/month-04-transformers-and-llms/week-14-build-a-small-gpt/day-066-implement-a-gpt.md) | Implement a GPT in PyTorch (nanoGPT-style) |
| | [67](course/month-04-transformers-and-llms/week-14-build-a-small-gpt/day-067-train-and-sample.md) | Train it on a small corpus; read the loss curve; sample from it |
| | [68](course/month-04-transformers-and-llms/week-14-build-a-small-gpt/day-068-decoding-strategies.md) | Decoding strategies: greedy, temperature, top-k, top-p |
| | [69](course/month-04-transformers-and-llms/week-14-build-a-small-gpt/day-069-scaling-laws-and-compute.md) | Scaling laws and compute budgets (FLOPs ≈ 6·N·D), data quality and mixture |
| | [70](course/month-04-transformers-and-llms/week-14-build-a-small-gpt/day-070-week-project-tiny-gpt.md) | Week project: your own tiny GPT, tracked in MLflow, published to Hugging Face Hub |
| **15 — The modern LLM ecosystem** | [71](course/month-04-transformers-and-llms/week-15-modern-llm-ecosystem/day-071-hugging-face-transformers.md) | Hugging Face Transformers: `AutoModel`, pipelines, model cards, licenses |
| | [72](course/month-04-transformers-and-llms/week-15-modern-llm-ecosystem/day-072-architecture-families.md) | Architecture families: decoder-only, encoder-only, encoder-decoder, mixture of experts (MoE); open-weight model landscape |
| | [73](course/month-04-transformers-and-llms/week-15-modern-llm-ecosystem/day-073-inference-mechanics-kv-cache.md) | Inference mechanics: prefill vs decode, KV (key-value) cache, memory math, why decode is memory-bandwidth bound |
| | [74](course/month-04-transformers-and-llms/week-15-modern-llm-ecosystem/day-074-the-llm-training-pipeline.md) | The LLM training pipeline: pretraining → SFT (supervised fine-tuning) → RLHF (reinforcement learning from human feedback) / DPO |
| | [75](course/month-04-transformers-and-llms/week-15-modern-llm-ecosystem/day-075-paper-day-instructgpt-and-llama.md) | Paper day: InstructGPT and the Llama papers + week review |
| **16 — Embeddings, retrieval, and when not to train** | [76](course/month-04-transformers-and-llms/week-16-embeddings-and-retrieval/day-076-embeddings-and-vector-search.md) | Embedding models and vector databases; semantic search |
| | [77](course/month-04-transformers-and-llms/week-16-embeddings-and-retrieval/day-077-retrieval-augmented-generation.md) | Retrieval-augmented generation (RAG): chunking, retrieval, reranking |
| | [78](course/month-04-transformers-and-llms/week-16-embeddings-and-retrieval/day-078-prompting-rag-or-fine-tuning.md) | Prompting vs RAG vs fine-tuning vs pretraining: a decision framework |
| | [79](course/month-04-transformers-and-llms/week-16-embeddings-and-retrieval/day-079-evaluating-retrieval-and-generation.md) | Evaluating retrieval and generation: recall@k, MRR (mean reciprocal rank), faithfulness |
| | [80](course/month-04-transformers-and-llms/week-16-embeddings-and-retrieval/day-080-month-4-capstone.md) | **Month 4 capstone:** tiny GPT + RAG demo with evals |

## Month 5 — Fine-tuning and evaluating LLMs

**Month overview:** [Month 5 README](course/month-05-fine-tuning-and-evals/README.md): setup, weekly plan and capstone.

**Theme:** adapt open-weight models to your own tasks, and prove it worked. Evals are the core
discipline this month.

| Week | Day | Session |
| --- | --- | --- |
| **17 — Data and parameter-efficient fine-tuning** | [81](course/month-05-fine-tuning-and-evals/week-17-data-and-peft/day-081-dataset-design.md) | Dataset design: instruction formats, chat templates, deduplication, contamination |
| | [82](course/month-05-fine-tuning-and-evals/week-17-data-and-peft/day-082-synthetic-data-and-licensing.md) | Synthetic data generation and filtering; data licensing |
| | [83](course/month-05-fine-tuning-and-evals/week-17-data-and-peft/day-083-peft-lora-qlora.md) | PEFT: LoRA math, QLoRA (quantized LoRA), adapters |
| | [84](course/month-05-fine-tuning-and-evals/week-17-data-and-peft/day-084-lora-finetune-with-trl.md) | Hands-on: LoRA fine-tune a small open model with TRL on a cloud GPU |
| | [85](course/month-05-fine-tuning-and-evals/week-17-data-and-peft/day-085-tracking-fine-tunes-in-mlflow.md) | Tracking fine-tunes in MLflow + week review |
| **18 — Advanced tuning** | [86](course/month-05-fine-tuning-and-evals/week-18-advanced-tuning/day-086-preference-optimization-rlhf-dpo.md) | Preference optimization: RLHF overview, DPO hands-on |
| | [87](course/month-05-fine-tuning-and-evals/week-18-advanced-tuning/day-087-merging-and-distillation.md) | Merging adapters, model merging, knowledge distillation |
| | [88](course/month-05-fine-tuning-and-evals/week-18-advanced-tuning/day-088-structured-output-tool-calling-classification.md) | Fine-tuning for structured output, tool calling and classification |
| | [89](course/month-05-fine-tuning-and-evals/week-18-advanced-tuning/day-089-fine-tuning-at-scale.md) | Fine-tuning at scale: multi-GPU, DeepSpeed/FSDP, managed jobs, cost estimation |
| | [90](course/month-05-fine-tuning-and-evals/week-18-advanced-tuning/day-090-week-project-github-fine-tune.md) | Week project: fine-tune a model for a GitHub task (issue triage or PR summarization) |
| **19 — LLM evaluation in depth** | [91](course/month-05-fine-tuning-and-evals/week-19-llm-evaluation/day-091-eval-landscape.md) | The eval landscape: benchmarks, contamination, why leaderboards mislead |
| | [92](course/month-05-fine-tuning-and-evals/week-19-llm-evaluation/day-092-running-lm-evaluation-harness.md) | Running standard benchmarks with `lm-evaluation-harness` |
| | [93](course/month-05-fine-tuning-and-evals/week-19-llm-evaluation/day-093-task-specific-evals-and-judges.md) | Task-specific evals: golden datasets, rubrics, LLM-as-a-judge and its biases, human review |
| | [94](course/month-05-fine-tuning-and-evals/week-19-llm-evaluation/day-094-eval-tooling-and-ci.md) | Eval tooling: MLflow GenAI evaluation, Inspect, promptfoo; evals in GitHub Actions |
| | [95](course/month-05-fine-tuning-and-evals/week-19-llm-evaluation/day-095-safety-evals-and-red-teaming.md) | Safety evals and red-teaming: jailbreaks, toxicity, PII (personally identifiable information) + week review |
| **20 — Eval-driven development** | [96](course/month-05-fine-tuning-and-evals/week-20-eval-driven-development/day-096-offline-eval-harness.md) | Build an offline eval harness for your fine-tuned model |
| | [97](course/month-05-fine-tuning-and-evals/week-20-eval-driven-development/day-097-regression-testing-in-ci.md) | Regression-testing LLMs in CI: eval gates, nondeterminism, flakiness, cost control |
| | [98](course/month-05-fine-tuning-and-evals/week-20-eval-driven-development/day-098-online-evaluation.md) | Online evaluation: tracing, user feedback, A/B tests |
| | [99](course/month-05-fine-tuning-and-evals/week-20-eval-driven-development/day-099-error-analysis-loops.md) | Error-analysis loops: slice, label, fix data, retrain |
| | [100](course/month-05-fine-tuning-and-evals/week-20-eval-driven-development/day-100-month-5-capstone.md) | **Month 5 capstone:** fine-tuned model with a full eval suite gating releases in CI |

## Month 6 — Efficient inference and production LLM serving

**Month overview:** [Month 6 README](course/month-06-efficient-inference-and-serving/README.md): setup, weekly plan and capstone.

**Theme:** make models small, fast and cheap, then run them like any other production service on
infrastructure you already know.

| Week | Day | Session |
| --- | --- | --- |
| **21 — Quantization and model formats** | [101](course/month-06-efficient-inference-and-serving/week-21-quantization-and-formats/day-101-numeric-formats-and-quantization-math.md) | Numeric formats: FP32, FP16, BF16, FP8, INT8, INT4; quantization math (scale, zero-point) |
| | [102](course/month-06-efficient-inference-and-serving/week-21-quantization-and-formats/day-102-post-training-quantization.md) | Post-training quantization: GPTQ, AWQ, bitsandbytes; measuring quality loss with evals |
| | [103](course/month-06-efficient-inference-and-serving/week-21-quantization-and-formats/day-103-gguf-internals.md) | GGUF internals: metadata, tensor layout, k-quants (`Q4_K_M` and friends), importance matrices |
| | [104](course/month-06-efficient-inference-and-serving/week-21-quantization-and-formats/day-104-llama-cpp.md) | llama.cpp: build it, convert Hugging Face → GGUF, quantize, `llama-bench`, perplexity |
| | [105](course/month-06-efficient-inference-and-serving/week-21-quantization-and-formats/day-105-quantization-eval-matrix.md) | Week project: quantization eval matrix for your fine-tuned model |
| **22 — LLM serving engines** | [106](course/month-06-efficient-inference-and-serving/week-22-llm-serving-engines/day-106-llama-server-and-ollama.md) | `llama-server` and Ollama: OpenAI-compatible APIs, Modelfiles, CPU, Apple Silicon and edge |
| | [107](course/month-06-efficient-inference-and-serving/week-22-llm-serving-engines/day-107-vllm.md) | vLLM: PagedAttention, continuous batching, multi-LoRA serving |
| | [108](course/month-06-efficient-inference-and-serving/week-22-llm-serving-engines/day-108-the-wider-field-and-speculative-decoding.md) | The wider field: TensorRT-LLM, SGLang, ONNX Runtime GenAI; speculative decoding |
| | [109](course/month-06-efficient-inference-and-serving/week-22-llm-serving-engines/day-109-benchmarking-llm-serving.md) | Benchmarking LLM serving: TTFT (time to first token), TPOT (time per output token), throughput, goodput |
| | [110](course/month-06-efficient-inference-and-serving/week-22-llm-serving-engines/day-110-serve-three-ways-and-benchmark.md) | Week project: serve your model three ways and benchmark them |
| **23 — Production infrastructure** | [111](course/month-06-efficient-inference-and-serving/week-23-production-infrastructure/day-111-gpus-on-kubernetes.md) | GPUs on Kubernetes: NVIDIA GPU Operator, device plugin, MIG (Multi-Instance GPU), time-slicing, AKS node pools |
| | [112](course/month-06-efficient-inference-and-serving/week-23-production-infrastructure/day-112-model-storage-and-distribution.md) | Model storage and distribution: object storage, OCI (Open Container Initiative) artifacts for models, caching, cold starts |
| | [113](course/month-06-efficient-inference-and-serving/week-23-production-infrastructure/day-113-llm-serving-on-kubernetes.md) | LLM serving on Kubernetes: KServe + vLLM, Gateway API Inference Extension, autoscaling on queue depth |
| | [114](course/month-06-efficient-inference-and-serving/week-23-production-infrastructure/day-114-model-supply-chain-security.md) | Model supply-chain security: model signing, pickle scanning, attestations, AI gateways |
| | [115](course/month-06-efficient-inference-and-serving/week-23-production-infrastructure/day-115-cost-and-capacity-planning.md) | Cost and capacity planning: tokens per second per dollar, GPU selection, batching economics + week review |
| **24 — Final capstone** | [116](course/month-06-efficient-inference-and-serving/week-24-final-capstone/day-116-capstone-design-evals-first.md) | Capstone design: an end-to-end model product of your choice; evals first |
| | [117](course/month-06-efficient-inference-and-serving/week-24-final-capstone/day-117-train-then-evaluate.md) | Train or fine-tune, then evaluate |
| | [118](course/month-06-efficient-inference-and-serving/week-24-final-capstone/day-118-quantize-package-sign.md) | Quantize and export (GGUF and/or ONNX), package, sign |
| | [119](course/month-06-efficient-inference-and-serving/week-24-final-capstone/day-119-deploy-gates-and-rollback.md) | Deploy with CI/CD, monitoring, eval gates and rollback |
| | [120](course/month-06-efficient-inference-and-serving/week-24-final-capstone/day-120-demo-day-and-learning-plan.md) | **Demo day**, write-up, and your next-12-months learning plan |

---

## Status of course content

| Part | Status |
| --- | --- |
| Syllabus (this file), [glossary](GLOSSARY.md), [authoring guide](docs/authoring-guide.md) | Done |
| [Month 1](course/month-01-foundations/README.md) sessions (Days 1–20) with reference labs (`labs/week_01`–`week_04`) | Done |
| [Month 2](course/month-02-deep-learning/README.md) sessions (Days 21–40) with reference labs (`labs/week_05`–`week_08`) | Done |
| [Month 3](course/month-03-shipping-models/README.md) sessions (Days 41–60) with reference labs (`labs/week_09`–`week_12`) | Done |
| [Month 4](course/month-04-transformers-and-llms/README.md) sessions (Days 61–80) with reference labs (`labs/week_13`–`week_16`) | Done |
| [Month 5](course/month-05-fine-tuning-and-evals/README.md) sessions (Days 81–100) with reference labs (`labs/week_17`–`week_20`) | Done |
| [Month 6](course/month-06-efficient-inference-and-serving/README.md) sessions (Days 101–120) with reference labs (`labs/week_21`–`week_24`) | Done |

Steps that need a GPU, a cloud account or a live GitHub repository were not run on the reference
host. Each session marks them with a **"Not executed in the reference run"** callout and gives the
expected behaviour instead.
