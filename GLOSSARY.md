# Glossary

Plain-English definitions of the terms and acronyms used in this course, written for an
infrastructure engineer who is new to machine learning. Where an infrastructure analogy helps, it's
included, along with where the analogy breaks.

Terms are alphabetical. Acronyms are listed under their short form, with the expansion in
parentheses.

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) ·
[J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) ·
[S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [X–Z](#xz)

## A

- **A/B test** — Sending a random share of live traffic to a new model and comparing a business or
  quality metric against the current model. Like a canary release, but the goal is *statistical
  evidence* that the new model is better, not just that it doesn't crash.
- **Ablation** — An experiment that removes or changes one component to measure how much it
  contributes.
- **absent() alert** — A Prometheus alert that fires when a metric disappears entirely, for example
  when the scrape target is gone, which threshold alerts miss.
- **acc_norm (length-normalised accuracy)** — Multiple-choice accuracy where each answer's
  log-likelihood is divided by its length in bytes, so longer answers aren't penalised for having
  more tokens.
- **accelerate config** — The Hugging Face accelerate YAML that describes the distributed setup
  (processes, mixed precision, DeepSpeed or FSDP settings) for `accelerate launch`.
- **Acceptable-use policy** — Rules attached to a model licence listing prohibited uses. Breaking
  them can end your right to use the model.
- **Acceptance criteria (acceptance criterion, release criteria)** — Pass/fail conditions written
  before seeing test results that a candidate model must meet to ship, computed by code so nobody
  can move the goalposts.
- **Acceptance rate** — The share of draft tokens the target accepts. Speedup depends mostly on this
  and on how cheap the draft is.
- **Account (Databricks)** — The top-level Databricks entity that owns workspaces, users, groups,
  service principals and Unity Catalog metastores. Some settings, such as OIDC federation policies,
  exist only at account level.
- **Accuracy** — The share of predictions that are correct. Misleading when classes are imbalanced:
  a model that always predicts "pass" is ~78% accurate on the course's CI dataset and completely useless.
- **Act-order (`desc_act`)** — A GPTQ option that quantizes columns in decreasing order of
  activation importance. It improves accuracy and can cost speed with some kernels.
- **Action pinning** — Referencing a GitHub Action by an exact release tag or, stricter, a full
  commit SHA instead of a branch such as `@main`, so an upstream change can't silently alter your
  pipeline.
- **Activation checkpointing (gradient checkpointing, recomputation)** — Discarding intermediate
  activations in the forward pass and recomputing them during backward, trading roughly 20-30% more
  compute for much less memory.
- **Activation function** — A simple non-linear function (ReLU, sigmoid, GELU…) applied after each
  layer of a neural network. Without it, stacking layers collapses into one linear function.
- **Activation memory (activations)** — Memory used to store intermediate layer outputs for the
  backward pass; grows with batch size and sequence length.
- **Activation statistics** — The mean, standard deviation and fraction of zeros of each layer's
  outputs. They reveal dead ReLUs (near 100% zeros) and badly scaled initialization (standard
  deviations collapsing or growing layer by layer).
- **Adam (Adaptive Moment Estimation)** — The most common optimizer for deep learning. It's gradient
  descent with a per-parameter, self-adjusting step size, built from running averages of past
  gradients.
- **AdamW (decoupled weight decay)** — Adam with weight decay applied directly to the weights (w ← w
  − lr·wd·w) instead of being added to the gradient, where Adam's per-parameter scaling would
  distort it. The default optimizer for transformers.
- **Adapter** — A small set of extra trainable weights inserted into a frozen pretrained model, so
  you can specialize the model without retraining all of it. LoRA is the most popular kind.
- **Adaptive overfitting** — Fitting the eval set by repeatedly choosing changes that raise its
  score. The fix: confirm on data you haven't looked at, and refresh eval sets.
- **`add_weighted_adapter`** — A PEFT method that combines several LoRA adapters into a new one with
  chosen weights (linear, TIES, DARE and other methods). See *TIES-Merging* and *mergekit*.
- **Additivity (SHAP)** — The property that a prediction's SHAP values add up to the difference
  between that prediction and the baseline (average) prediction, so the explanation fully accounts
  for the output.
- **Adjudication** — Resolving annotator disagreements, usually by a third expert, to produce the
  final golden label.
- **Admission control (artifacts)** — A Kubernetes admission policy, for example with Sigstore's
  policy-controller or Kyverno, that refuses to run images without a valid signature or attestation
  from the expected workflow.
- **Affine quantization** — Mapping a real value x to an integer q = round(x / scale) + zero_point,
  and back with x ≈ scale × (q − zero_point). It's the basic formula behind INT8 and INT4.
- **Agreement (between model versions)** — The share of items where two model versions give the same
  answer. A quantized release should agree with its source nearly all the time.
- **AI gateway** — An API gateway with LLM-specific policies: token-based rate limits, semantic
  caching, content safety, load balancing across model backends and usage metrics.
- **AI Runtime (Databricks)** — Databricks' serverless GPU compute for training and fine-tuning (A10
  and H100 GPUs), with a `@distributed` decorator that runs DDP, FSDP or DeepSpeed from notebooks
  and jobs.
- **AIPerf** — NVIDIA's open-source generative-AI benchmarking tool, the successor to GenAI-Perf.
- **Alias (MLflow)** — A movable, named pointer to one specific registered model version, such as
  `@champion`. Like a mutable container image tag (`:prod`) that you re-point on promotion; one
  alias points at exactly one version. Aliases replace the fixed stages of older MLflow, which are
  deprecated in MLflow 3. A running server resolves the alias once at startup, so moving it doesn't
  hot-swap the model.
- **ALiBi (attention with linear biases)** — Encodes position by subtracting a penalty proportional
  to distance from attention scores, instead of changing the embeddings.
- **Alignment (GGUF)** — Padding so that each tensor's data starts at a multiple of
  `general.alignment` (default 32 bytes), which allows efficient memory mapping and vector loads.
- **Alignment tax** — A drop in some capabilities or benchmark scores caused by alignment training.
  InstructGPT reduced it by mixing pretraining updates into reinforcement learning (PPO-ptx).
- **All-gather / reduce-scatter** — Collective operations that collect shards from every GPU into a
  full tensor (all-gather) or sum tensors and give each GPU one shard of the result
  (reduce-scatter).
- **All-purpose compute** — A Databricks cluster for interactive work that several people can attach
  notebooks to. Convenient, but more expensive per unit than jobs compute.
- **All-reduce** — A collective operation where every GPU ends with the sum (or average) of a tensor
  across all GPUs; how DDP synchronises gradients.
- **Analytic derivative** — A derivative worked out as a formula with calculus rules, such as d/dx
  x² = 2x. Exact and fast, but error-prone to derive by hand for big models, so you check it against
  a *numerical derivative*.
- **Analytic rubric** — A scoring guide that rates each criterion separately with defined levels and
  anchor examples, rather than one overall (holistic) grade.
- **ANN (approximate nearest neighbour)** — Index structures, such as HNSW (Hierarchical Navigable
  Small World) graphs, that find *almost* the nearest vectors orders of magnitude faster than
  comparing a query with every stored vector. The engine inside vector databases. (Elsewhere, ANN
  can also mean "artificial neural network".)
- **Annealing (data)** — Training the last part of a run on high-quality data while the learning
  rate decays.
- **Answer relevance** — Whether a generated answer actually addresses the question, regardless of
  whether it's correct.
- **Answer-only loss (label masking)** — Computing training loss only on the answer tokens (prompt
  tokens masked with -100), so the model learns to answer rather than to repeat prompts.
- **Apache Spark** — An open-source engine for distributed data processing. A driver plans the work
  and executors on many machines run it in parallel.
- **Apache-2.0** — A permissive open-source licence that allows commercial use, modification and
  redistribution, with an explicit patent grant and attribution requirements.
- **Architecture (model)** — The shape of a model's function, written as code: "a weighted sum
  squashed into 0–1" (logistic regression) or "32 stacked transformer blocks" (an LLM). Usually
  generic and small; the *weights* are what training fills in.
- **Arithmetic intensity** — FLOPs performed per byte moved from memory; if it's below the
  hardware's ridge point, the work is limited by memory bandwidth.
- **Artifact** — Any file a run produces: a model, a plot, an eval report. In MLflow, artifacts go
  to an artifact store (usually object storage), separate from the metadata database.
- **Artifact attestation** — A signed statement about a file or image, binding its digest to a claim
  such as "built by this workflow" or "passed this gate". GitHub creates them with actions/attest
  and verifies them with gh attestation verify. It proves who attested which bytes, not that the
  claim is true.
- **Artifact store (MLflow)** — The part of an MLflow tracking server that holds files (models,
  plots, reports), usually object storage such as Azure Blob or S3. Large, cheap and immutable-ish.
  Compare *backend store*.
- **`artifactType`** — The manifest field declaring what kind of artifact it is, for example
  `application/vnd.example.model.v1`.
- **Assertion (promptfoo)** — A check on a model's output in promptfoo: deterministic (`equals`,
  `contains`, `regex`, `is-json`) or model-graded (`llm-rubric`).
- **Assessment (MLflow)** — A judgement attached to a trace in MLflow: feedback (is this right?) or
  an expectation (what it should have been), with its source (human, LLM judge or code).
- **Asymmetric quantization** — Quantization that maps [min, max] onto the full integer range using
  a non-zero zero-point. It's more accurate for skewed data, such as activations after a ReLU
  (rectified linear unit).
- **`asyncio.to_thread`** — Python's way to run blocking code (such as a model forward pass) in a
  worker thread so an async web server stays responsive.
- **Atomic write** — Writing a file to a temporary name and then renaming it over the target
  (`os.replace`), so a crash mid-write never leaves a half-written checkpoint. The same trick used
  for safe config-file updates.
- **Attack success rate** — The share of attacked inputs on which the model does what the attacker
  wanted, compared with the same rate on clean inputs.
- **Attention** — The mechanism at the heart of transformers. For each token, the model computes how
  relevant every other token is (with dot products) and takes a weighted mix of their information.
- **Attention head** — One of several attention computations run in parallel, each with its own
  query, key and value projections on a slice of the dimensions, so different heads can track
  different relationships. See *Multi-head attention*.
- **Attention scores / attention weights** — Scores are the scaled dot products of a query with
  every key (QKᵀ/√d). Applying softmax turns them into weights that sum to 1, which then mix the
  values.
- **Attestation** — A signed statement about an artifact, such as how it was built (provenance),
  what it contains (SBOM) or that it passed an eval gate. See *Signature vs attestation*,
  *Attestation subject* and *Attestation predicate*.
- **Attestation predicate** — The claim inside an attestation: any JSON, such as SLSA build
  provenance or an eval gate's decision and evidence. Written by the workflow that signs it, so it
  is only as trustworthy as that workflow.
- **Attestation subject** — The artifact an attestation is about, identified by name and
  cryptographic digest (for example the sha256 of an adapter tarball). Change one byte and the
  attestation no longer applies.
- **AUC (Area Under the Curve)** — Usually means ROC-AUC. See *ROC curve*.
- **Audio Overview (Gemini Notebook)** — A podcast-style discussion of a notebook's sources,
  generated by Gemini Notebook (formerly NotebookLM) in formats such as Deep Dive, Brief, Critique
  or Debate. Good for previewing or reviewing a week; it simplifies, so check claims against the
  sources.
- **Auto classes** — `transformers` factories such as `AutoTokenizer` and `AutoModelForCausalLM`
  that read `config.json` and instantiate the right model or tokenizer class for any checkpoint.
- **Auto-complete (Triton)** — Triton filling in a model's configuration (inputs, outputs, shapes)
  by reading the model file itself, which is possible for formats such as ONNX that describe their
  own inputs.
- **Autograd / automatic differentiation** — The machinery (in PyTorch, for example) that records the
  operations you perform on tensors and computes their gradients for you by applying the chain rule
  backwards through that record.
- **Autolog / autologging** — MLflow's ability to automatically log parameters, metrics and the
  model for supported libraries (scikit-learn, XGBoost, PyTorch Lightning…) with one line, such as
  `mlflow.autolog()` or `mlflow.sklearn.autolog()`. A good start, but it logs every constructor
  argument and only *training-set* metrics, so log validation metrics yourself.
- **Autoregressive generation** — Producing a sequence one token at a time, appending each chosen
  token to the input before predicting the next. It's why LLM output streams out and why decoding is
  sequential.
- **AverageValue target** — An HPA target type that divides the metric's total by the replica count,
  which suits "queue length per pod".
- **AWQ (Activation-aware Weight Quantization)** — A post-training method for quantizing LLM weights
  to 4 bits. It protects the small fraction of weights that matter most, based on activation
  statistics.
- **Axial coding** — Grouping open codes into a smaller set of categories that can be counted.
- **Axis (array)** — One dimension of an array. By convention axis 0 is the sample (row) axis and
  axis 1 the feature axis. In a reduction, `axis` names the axis that disappears: `X.mean(axis=0)`
  gives per-feature means.
- **Azure Machine Learning (Azure ML)** — Microsoft's managed ML platform. Its workspaces expose an
  MLflow-compatible tracking endpoint, and CI can submit training jobs to it using OIDC federation
  instead of stored secrets.

## B

- **Backend store (MLflow)** — The metadata database of an MLflow tracking server: experiments,
  runs, parameters, metrics, tags and the model registry. A SQL database such as SQLite or
  PostgreSQL. Compare *artifact store*.
- **Background dataset** — The reference sample (often around 100 rows) that SHAP uses to represent
  "feature absent" and compute the baseline prediction. Changing it changes the explanations.
- **Backpropagation** — The algorithm that computes the gradient of the loss with respect to every
  weight in a network by applying the chain rule from the output layer backwards. It's what
  autograd implements.
- **Backward pass** — The right-to-left sweep through a computational graph that multiplies local
  derivatives to get the gradient of the loss with respect to every parameter, reusing values saved
  during the forward pass. It's how backpropagation runs.
- **Bagging (bootstrap aggregating)** — Training many models on different random resamples of the
  data and averaging their predictions. Reduces variance. Random forests are bagged decision trees.
- **Base model** — A pretrained model before post-training. It continues text rather than following
  instructions. In fine-tuning, the model whose weights you start from. (Not the same as the
  course's *baseline*.)
- **Base model revision** — The pinned commit hash of a Hub model, recorded so an adapter is always
  reattached to the exact weights it was trained on.
- **Base rate (prevalence)** — The fraction of examples that are positive (about 22% of CI runs
  fail). It's the *prior* in Bayes' rule and sets what "no skill" looks like: always predicting
  "pass" is 78% accurate here, and a random model's average precision equals the base rate.
- **Base-rate predictor** — A baseline that ignores the input and always predicts the training
  positive rate as the probability. Its log loss is the bar any real model must beat, and it's lower
  than the 0.693 of a coin flip.
- **Baseline** — The simplest reasonable model or rule you must beat, such as "always predict the
  majority class" or "fail if more than 500 lines changed". Without a baseline, a metric has no
  meaning.
- **Baseline comparison** — Reporting a model's metrics next to simple baselines (majority class,
  logistic regression, gradient boosting) on the same split, so readers can judge whether its
  complexity pays off.
- **Baseline metrics** — The reference numbers an eval gate compares a candidate against: a
  committed file (such as `ci/baseline_metrics.json`), whose changes show up in code review, or the
  current champion's scores.
- **Batch** — A group of examples processed together. In training, gradients are averaged over the
  batch; in inference, batching requests improves hardware utilization at the cost of latency.
- **Batch inference** — Scoring a large dataset offline on a schedule (like a nightly job), rather
  than answering requests in real time.
- **Batch invariance** — The property that a request's output doesn't depend on which other requests
  share its batch. Most inference kernels don't guarantee it, which is one source of nondeterminism.
- **Batch loss vs loss estimate** — The loss on one mini-batch is noisy. A loss estimate averages
  several batches in evaluation mode without gradients, so it can be compared between steps and
  runs.
- **Batch normalization (BatchNorm)** — A layer that normalizes each feature using the mean and
  variance of the current mini-batch, then applies a learned scale and shift. It behaves differently
  in training and evaluation and struggles with small batches, which is why transformers use layer
  normalization instead.
- **Batch size** — The number of examples used for each gradient update. A hyperparameter that
  trades gradient noise against hardware efficiency and memory.
- **Bayes' rule** — The formula for updating a probability given new evidence:
  P(A | B) = P(B | A) · P(A) / P(B). It explains why rare-event alerts produce so many false alarms.
- **Bayes-optimal threshold** — The decision threshold that minimizes expected cost, read straight
  off the cost matrix: flag when the probability exceeds "what a flag costs" divided by "what a flag
  costs plus what it saves". Only valid if probabilities are calibrated; otherwise sweep thresholds
  on validation data.
- **Bayesian optimization** — Hyperparameter search that uses the results so far to choose the next
  configuration to try (for example with Optuna). Usually needs fewer trials than grid or random
  search.
- **`BCEWithLogitsLoss`** — PyTorch's binary cross-entropy loss that takes raw logits and applies
  the sigmoid internally in a numerically stable way. Prefer it to a separate sigmoid plus
  `BCELoss`.
- **Beam search** — Keeping the k most likely partial sequences at each step; good for translation,
  but produces bland text in open-ended generation.
- **Behavioural testing** — Testing what a model does on purposefully designed inputs rather than
  only its aggregate score, from the CheckList paper (Ribeiro et al., 2020). Includes minimum
  functionality, invariance and directional expectation tests.
- **Benchmark** — A standard dataset plus metric used to compare models (for example MMLU for LLMs).
  Useful for comparison, but rarely a substitute for evals on *your* task.
- **Benchmark contamination** — Benchmark questions or answers leaking into a model's training data,
  which inflates its score. See *Contamination (data)*.
- **Benchmark saturation** — When top models score near a benchmark's ceiling, so it can no longer
  separate them and differences are mostly noise.
- **Bento** — BentoML's versioned, self-describing package of a service: code, models, dependencies
  and configuration. `bentoml containerize` turns it into a container image.
- **Bernoulli distribution** — The distribution of one yes/no outcome: 1 with probability p, 0
  otherwise. Every binary label (fail/pass) is a Bernoulli variable.
- **Best-of-n sampling** — Generate n responses and keep the one a reward model or checker scores
  highest.
- **β (DPO temperature)** — The DPO hyperparameter that sets how strongly the model is held near the
  reference model; small β allows bigger moves.
- **β₂ (Adam beta2)** — The decay rate of Adam's second-moment (squared gradient) average.
  Language-model training often lowers it from 0.999 to 0.95 so the optimizer reacts faster to
  gradient spikes.
- **BF16 (bfloat16, brain floating point 16)** — A 16-bit number format with the same exponent range
  as FP32 but less precision. It's the default for modern training because it rarely overflows.
- **Bi-encoder** — Encodes queries and documents separately into vectors; document vectors can be
  computed ahead of time, so search scales.
- **Bias (statistical)** — Error from a model being too simple to capture the real pattern
  (underfitting). See *bias–variance trade-off*. Not the same as the *bias term* or fairness bias.
- **Bias term (biases)** — The `b` in `y = Wx + b`: a learned offset, one per output of a layer.
  Weights and biases together are a layer's parameters.
- **Bias–variance trade-off** — Simple models are consistently wrong in the same way (high bias);
  flexible models fit noise and change a lot with the training sample (high variance). Good models
  balance the two.
- **Bidirectional attention** — Attention in which every token can see every other token, before and
  after it, as in encoder-only models such as BERT. Good for understanding text, but it can't
  generate left to right.
- **Bigram model** — A language model that predicts the next token from only the current one, using
  a table of counts or learned scores. The simplest baseline in the course's language-model month.
- **Binary classification** — Classification with exactly two classes, such as fail/pass. The model
  usually outputs the probability of the *positive class*.
- **Binary cross-entropy (BCE) / log loss** — The standard loss for yes/no classification: the
  average negative log of the probability the model gave to the true label. It heavily penalizes
  confident wrong predictions. Minimizing it is the same as maximum likelihood for a Bernoulli
  outcome.
- **Binomial distribution** — The number of successes in n independent yes/no tries with the same
  probability p, such as how many of 50 daily builds fail.
- **Bit layout (sign, exponent, mantissa)** — How a floating-point number's bits are split. The sign
  bit gives the sign, the exponent gives the range and the mantissa gives the precision. Choosing a
  format means choosing where to spend a fixed number of bits.
- **Bit-exact resume** — Proof that a checkpoint is complete: a run that is killed and resumed ends
  with exactly the same numbers as one that ran uninterrupted, on the same hardware and software.
- **Bits per byte (BPB)** — Loss converted to bits and divided by the bytes of text, so models with
  different tokenizers can be compared fairly.
- **Bits per character (bpc)** — Cross-entropy measured in bits per character of text rather than
  per token, so models with different tokenizers can be compared fairly.
- **Bits per weight (BPW)** — The average storage per parameter including scales and other metadata.
  For example, Q4_K_M is about 4.8–5 bits per weight, not 4.
- **bitsandbytes** — A library for loading and training models in 8-bit and 4-bit precision on GPUs.
  It's used by QLoRA.
- **BLAS (Basic Linear Algebra Subprograms)** — The standard interface for fast, compiled vector and
  matrix routines (OpenBLAS, Intel MKL). NumPy's matrix multiply calls it, and different BLAS builds
  can give results that differ in the last decimal places.
- **BLEU (bilingual evaluation understudy)** — A machine-translation metric based on n-gram overlap
  between a model's output and reference translations. Cheap, but it misses meaning and paraphrase.
- **Blob (OCI)** — Content-addressed bytes in a registry (a layer or config), identified by digest.
- **Block quant (`Q8_0`, `Q4_0`, `Q5_0`)** — The simple llama.cpp quant types: blocks of 32 weights,
  each with one FP16 scale (and, for the `_1` variants, a minimum).
- **Block table** — The per-request map from logical token blocks to physical KV blocks, like a page
  table.
- **Block-wise quantization (absmax scaling)** — Quantizing weights in small blocks, each divided by
  its largest absolute value, so an outlier only affects its own block.
- **`block_size`** — In nanoGPT-style code, the maximum context length in tokens: the size of the
  positional embedding table and the longest sequence the model can see.
- **BM25 (Best Matching 25)** — The standard keyword ranking function: term-frequency weighting with
  saturation, plus inverse document frequency (IDF) and length normalisation.
- **Bonus token** — The extra token the target produces for free at the end of each verification
  pass (either its correction or the token after a fully accepted draft).
- **Boosting** — Training models one after another, each focusing on the errors of the previous
  ones, and adding them together. Gradient boosting (XGBoost, LightGBM) is the workhorse for tabular
  data.
- **Bootstrap** — Estimating the uncertainty of a statistic by recomputing it on many random
  resamples (with replacement) of your data. It's the easiest way to put error bars on an eval
  metric.
- **Bootstrap confidence interval** — A confidence interval from the bootstrap: resample the
  evaluation rows with replacement 500–2,000 times, recompute the metric each time, and take the
  2.5th and 97.5th percentiles for a 95% interval.
- **BPE (Byte-Pair Encoding)** — A tokenization algorithm that starts from bytes or characters and
  repeatedly merges the most frequent adjacent pair into a new token. Used by GPT-style models.
- **BPTT (backpropagation through time)** — Backpropagation through an unrolled RNN. Gradients pass
  through every time step, so they tend to vanish or explode; it's often truncated to a fixed
  window.
- **Bradley–Terry model** — The pairwise-preference model behind reward models and DPO: P(A
  preferred over B) = sigmoid(score_A − score_B).
- **Brier score** — The mean squared error of predicted probabilities against the 0/1 outcomes.
  Lower is better; compare it with a constant model that always predicts the base rate. It rewards
  both good ranking and good calibration.
- **Broadcasting** — NumPy and PyTorch rules that let operations work on arrays of different shapes
  by virtually stretching the smaller one, for example subtracting a per-column mean from a whole
  matrix.
- **Bundle variable** — A parameter in a bundle, referenced as `${var.name}` and set per target,
  such as the catalog name.
- **Burn rate** — How fast the error budget is being used compared with the rate that would spend it
  exactly over the SLO window. A burn rate of 14 empties a 30-day budget in about two days.
- **Byte fallback** — When a character isn't in the vocabulary, encoding it as its raw bytes instead
  of an "unknown" token.
- **Byte-level BPE** — BPE run over UTF-8 bytes instead of characters, so any input can be encoded
  and nothing is ever out of vocabulary.
- **Bytes per token** — A tokenizer's efficiency: the average number of UTF-8 bytes each token
  covers. Fewer bytes per token means more tokens for the same text, and so more cost, latency and
  context used.

## C

- **C ≈ 6·N·D** — Rule of thumb for training compute: about 6 floating-point operations per
  parameter per training token (2 forward, 4 backward).
- **C-contiguous** — An array whose rows sit next to each other in memory (row-major order). A
  transpose is a view that isn't C-contiguous; some operations copy it to make it contiguous, and
  deep learning frameworks care about this for speed.
- **Cache key** — The values that decide whether a cached reply can be reused. For model replies:
  the weights' fingerprint, the prompt and decoding version, and the item's content hash.
- **Calibration** — Whether predicted probabilities mean what they say: of all runs given a 30%
  failure probability, about 30% should actually fail. A model can rank well (high AUC) and still be
  badly calibrated.
- **Calibration data** — A small, representative sample of inputs used during PTQ to measure
  activation ranges or importance. It should look like production traffic.
- **Calibration text** — Text used to compute an imatrix or PTQ statistics. Text from the task's own
  domain beats generic text.
- **Callback (training callback)** — Code that a training loop calls at fixed events (end of an
  epoch, after validation) to add behaviour such as checkpointing, early stopping or logging without
  editing the loop. Like a webhook for the training loop.
- **Canary / shadow deployment** — Shadow: the new model receives a copy of live traffic but its
  answers aren't used, so you can compare safely. Canary: the new model serves a small real share of
  traffic.
- **Canary eval** — Running the post-deploy eval against a canary that receives only a share of
  traffic, before promoting it.
- **Canary rollout** — Shifting a small, growing share of live traffic to a new version while
  comparing it with the current one, rolling back if it does worse. See *Canary / shadow
  deployment*.
- **Canary string** — A unique random string published inside a benchmark so model trainers can
  filter it out and auditors can test whether a model memorised it.
- **`canaryTrafficPercent`** — The KServe InferenceService field that sends a percentage of traffic
  to the newest revision. It works only in Knative mode.
- **Capacity headroom** — Spare capacity kept above forecast peak to absorb bursts and slow
  scale-up.
- **Capstone acceptance check** — An executable script that verifies a capstone's deliverables
  (model trained, tracked, gated, packaged) and prints a PASS/FAIL table, so "done" is tested rather
  than claimed.
- **Capstone rubric** — The Month 1 self-assessment table: score each criterion (environment, data
  versioning, pipeline, tracking, registry, CI, model card…) from 0 to 2, where 2 means it works
  from a fresh clone and is enforced by CI or code.
- **Capstone service** — The Month 4 capstone: one FastAPI service that answers questions about the
  course notes with sources, refuses what the notes don't cover, exposes semantic search and serves
  your own tiny GPT, behind an evaluation gate.
- **Cardinality (high-cardinality feature)** — The number of distinct values a feature has.
  High-cardinality features (repos, authors, continuous numbers) make one-hot encoding explode and
  are favoured by impurity-based importance, so they need care.
- **Catastrophic forgetting** — When fine-tuning on a new task makes a model lose abilities it had
  before.
- **Categorical dtype (category)** — pandas' `category` dtype stores a column with few distinct
  values as small integer codes plus a list of categories. It saves memory and makes the allowed
  values explicit.
- **Category dropout** — During training, occasionally replacing real category IDs with the reserved
  "unknown" ID, so the unknown embedding learns something sensible for categories never seen in
  training.
- **Causal mask** — A mask that stops each position attending to later positions, so a model can't
  see the token it's predicting.
- **CDI (Container Device Interface)** — A CNCF spec in which JSON or YAML files describe how to
  inject a device into a container. Container runtimes and DRA drivers use it.
- **CEL selector** — A Common Expression Language filter in a DRA request, for example "GPU memory ≥
  40Gi", evaluated against device attributes.
- **Cell state** — An LSTM's internal memory, updated by adding and gating rather than repeated
  multiplication, which lets gradients flow over long sequences.
- **Central difference** — A numerical estimate of a derivative: (f(x + h) − f(x − h)) / 2h for a
  small h. More accurate than a one-sided nudge; used for gradient checking.
- **Central limit theorem (CLT)** — Averages of many independent values are approximately normally
  distributed, whatever the shape of the original distribution, with a spread that shrinks like
  1/√n. It's why error bars on averages and metrics work.
- **Chain rule** — The calculus rule for differentiating composed functions: the derivative of
  f(g(x)) is f′(g(x)) · g′(x). Backpropagation is the chain rule applied systematically.
- **Chain rule of probability** — P(x₁, …, xₙ) = P(x₁) · P(x₂ | x₁) · … · P(xₙ | x₁…xₙ₋₁). It turns
  modelling whole sequences into predicting one next token at a time.
- **Champion / challenger** — The model currently in production (champion) and a candidate trying
  to replace it (challenger). Promotion happens only if the challenger beats the champion on the
  agreed evals.
- **Channel** — The depth dimension of image-like data: three for an RGB image, and one per filter
  in each convolutional layer's output.
- **Chat template** — The exact text format (special tokens, role markers) a chat model was trained
  with. Fine-tuning or serving with the wrong template quietly degrades quality.
- **ChatML (Chat Markup Language)** — A chat formatting convention that wraps each message in
  `<|im_start|>role … <|im_end|>`; SmolLM2's chat template uses it.
- **Cheap baseline** — A fast, simple model (for example TF-IDF plus logistic regression) that any
  fine-tuned model must beat to justify its cost.
- **Checkpoint** — A saved snapshot of model weights (and optimizer state) during training, so you
  can resume or roll back. Like a VM snapshot for a training job.
- **Checkpoint folder** — A Hugging Face–style model directory with `config.json` and
  `model.safetensors`. It holds the architecture's settings and weights, but code is still needed to
  build the model and load them.
- **Checksum (SHA-256)** — A fixed-length fingerprint of a file's bytes; any change produces a
  different value. A `SHA256SUMS` file lets anyone confirm they have exactly the released files.
- **Chi-square test** — A statistical test of whether category frequencies differ between two
  samples, used for drift in categorical features.
- **Chinchilla scaling** — The 2022 finding that for a fixed compute budget, parameters and training
  tokens should grow together, at roughly 20 tokens per parameter.
- **Chunk / chunk overlap** — A chunk is a passage of a document embedded and retrieved as one unit
  in RAG. Overlap repeats a few sentences or words between neighbouring chunks, so text that
  straddles a boundary appears whole in at least one.
- **Chunked prefill** — Splitting a long prompt's prefill into chunks mixed with other requests'
  decode steps, so one long prompt doesn't stall everyone's token stream.
- **Chunking** — Splitting documents into retrievable passages; structure-aware chunking follows
  headings, and overlap keeps context across boundaries.
- **CI** — In this course, either *continuous integration* or *confidence interval*; context makes
  it clear. "CI runs" are builds; "95% CI" is an interval.
- **CI for ML (continuous integration for machine learning)** — CI that tests data and model quality
  as well as code: lint and unit tests, data validation, smoke training and an eval gate that fails
  the pull request on a metric regression beyond a tolerance. Unlike service CI, the result is a
  number compared with a baseline, and the same commit can give slightly different metrics.
- **CI/CD gate** — Any automated check in a continuous integration and delivery pipeline that must
  pass before a change moves on, such as tests, an eval gate, a signature check or an approval. For
  models, it's where quality and provenance are enforced. See *Eval gate*.
- **Citation (RAG)** — A reference from a generated answer to the retrieved source that supports it,
  so users can check the claim.
- **Citation accuracy** — Whether the sources an answer cites actually support the statements
  attributed to them.
- **Class imbalance** — When one label is much rarer than another (for example 22% failures). It
  breaks accuracy as a metric and often needs class weights, resampling or threshold tuning.
- **Class weighting (class weights)** — Making errors on the rare class count more in the training
  loss, for example `class_weight="balanced"` in scikit-learn. It barely changes ranking but
  inflates predicted probabilities, which breaks calibration and cost-based thresholds.
- **Classic compute** — Databricks clusters made of VMs in your own cloud account, where you choose
  instance types (including GPUs), runtime version and init scripts.
- **Classification** — Predicting a category (fail/pass, spam/not spam). Compare *regression*.
- **Classification head (sequence classification)** — A small layer on top of a transformer that
  maps a pooled hidden state to class scores, replacing text generation for classification tasks.
- **Closed book** — Generating an answer from the model's own weights without any retrieved context.
  The baseline that shows how much retrieval adds.
- **Closed-loop load** — A fixed number of clients that each send the next request only after the
  previous one finishes. Load drops as the server slows down, which hides overload.
- **`ClusterPolicy`** — The GPU Operator's custom resource that configures which components it
  deploys and how.
- **CNCF ModelPack** — A CNCF sandbox specification for packaging models as OCI artifacts in a
  vendor-neutral way.
- **CNN (Convolutional Neural Network)** — A neural network that slides small learned filters across
  an input (usually an image), so it can detect local patterns wherever they appear.
- **Code paths (MLflow)** — Python source files copied into a logged MLflow model and added to
  `sys.path` at load time, so a custom `pyfunc` model loads where your package isn't installed.
- **Code-based logging (models from code)** — Logging an MLflow model as a Python file that defines
  it, rather than a pickled object, so loading never unpickles arbitrary code and the definition is
  readable.
- **Coefficient of determination (R²)** — A regression metric: 1 − (model's squared error ÷ squared
  error of always predicting the mean). 1 is perfect, 0 is no better than the mean, and it can be
  negative. Read it as the share of the target's variance the model explains.
- **Cohen's kappa** — Agreement between two raters corrected for the agreement expected by chance
  from their label frequencies: 1 is perfect, 0 is chance level.
- **Cold start (model serving)** — The time from scheduling a pod to serving its first request: node
  provisioning, image pull, weight download, load into memory and warm-up.
- **Collinearity** — When one feature is (nearly) a linear combination of others. Predictions can
  still be fine, but individual coefficients become unstable and hard to interpret, and the problem
  becomes ill-conditioned.
- **`ColumnTransformer`** — scikit-learn's way to apply different preprocessing to different columns
  (impute and scale numbers, one-hot encode categories) and join the results. It usually sits inside
  a `Pipeline`.
- **Composition (of transformations)** — Applying one function after another, f(g(x)). Multiplying
  matrices AB composes their transformations (apply B first, then A), which is why order matters.
  Linear layers without activations compose into a single linear layer.
- **`compressed-tensors`** — A safetensors-based format and library (from the vLLM project) for
  storing quantized checkpoints, such as those made by llm-compressor, so vLLM can load them.
- **Computational graph** — A model drawn as a graph of simple operations (multiply, add, sigmoid,
  loss). The forward pass evaluates it left to right; backpropagation walks it right to left with
  the chain rule.
- **Compute capability** — NVIDIA's GPU architecture version (for example 8.0 for A100 and 9.0 for
  H100). It decides which formats and kernels, such as FP8, are available.
- **Compute plane (Databricks)** — Where your data is actually processed: Databricks' serverless
  compute, or classic clusters in your own cloud subscription. The counterpart to Kubernetes worker
  nodes.
- **Compute-optimal** — The model size and token count that reach the lowest loss for a given
  training compute budget.
- **Concept drift** — When the relationship between inputs and the label changes, for example a new
  test framework makes large changes less risky. The inputs may look the same, but the model's
  learned rules are now wrong.
- **Conditional probability** — The probability of A when B is known, written P(A | B) = P(A and B)
  / P(B). For example, the failure rate among Windows runs only.
- **Confidence interval (CI)** — A range built by a procedure that, under stated assumptions,
  captures the true value in a given share (say 95%) of repeated samples. Use it to say "AUC 0.71 ±
  0.02", not just "0.71"; the bootstrap is the easiest way to get one. Careful: in this course "CI"
  usually means continuous integration (see *CI*).
- **Confident learning** — A method for finding label errors: compare each row's given label with
  out-of-fold predicted probabilities, using per-class confidence thresholds (Northcutt et al.,
  2021).
- **Confident mistake** — A wrong prediction made with high confidence. The first place to look in
  error analysis: these are usually label errors, ambiguous cases or genuine blind spots.
- **Config (typed, layered, frozen)** — Every value that differs between runs, kept outside the
  code. Typed means validated against a schema; layered means defaults, then a file, then
  command-line overrides; frozen means it can't change once the run starts.
- **`config.json`** — The file in a Hugging Face model repository describing the architecture
  (layers, widths, vocabulary size, model type), which `transformers` uses to build the model before
  loading weights.
- **`config.pbtxt`** — Triton's per-model configuration file (protobuf text format) declaring the
  backend, inputs, outputs, batching and instance groups.
- **Configuration as release** — Treating the full configuration (models, prompts, thresholds, index
  settings) as part of what's released and versioned, since changing any of it changes behaviour as
  much as new code does.
- **Confounder** — A third variable that drives both a feature and the outcome, creating a
  correlation without causation. Dependabot branches fail more because dependency updates break
  builds, not because of the branch itself.
- **Confusion matrix** — A 2×2 table (for binary problems) counting true positives, false positives,
  true negatives and false negatives. Almost every classification metric is computed from it.
- **Constant folding** — Computing parts of a graph that depend only on constants once, ahead of
  time, and storing the results instead of recomputing them every request.
- **Constrained decoding** — Restricting which tokens a model may generate at each step (by a JSON
  Schema, regex or grammar) so the output is guaranteed to be well-formed.
- **Contamination (data)** — When evaluation examples (or near-copies) appear in the training data,
  inflating scores. A major problem for LLM benchmarks. For tabular splits, see *train-test
  contamination*.
- **Contamination check (n-gram overlap)** — Checking that eval items don't overlap the training
  data, for example by looking for shared n-grams, so the eval isn't measuring memorization.
- **Content hash** — A hash of an item's content (title, body, gold label), so a changed item gets a
  new identity and stale cached results are never reused for it.
- **Content-addressed artifact** — An artifact identified by a digest of its bytes (`sha256:…`), so
  the name refers to exactly one set of bytes and can't silently change, unlike a mutable tag such
  as `:latest`.
- **Content-addressed storage** — Storing data under the hash of its bytes, so identical content is
  stored once and a hash can never point at different content. Container image layers, Git objects
  and the DVC cache all work this way.
- **Context window** — The maximum number of tokens an LLM can consider at once (prompt plus
  output).
- **Contextual chunk header** — A prefix on each chunk naming its document and heading path, so a
  passage from the middle of a section still says where it comes from. It helps keyword search,
  embeddings and the generator.
- **Contiguous validation split** — Holding out one continuous block of text (for example the last
  10%) for validation. A random split of overlapping windows would leak the same text into both
  sets.
- **Continued pretraining** — More next-token training on new domain text, starting from a
  pretrained model, to add knowledge or extend the context length.
- **Continued pretraining for long context** — Extra pretraining on longer sequences, often with
  adjusted RoPE frequencies, to extend a model's context window after its main pretraining.
- **Continuous batching** — An LLM serving technique that adds new requests to and removes finished
  requests from the running batch at every generation step, instead of waiting for the whole batch
  to finish. Big throughput win (vLLM, TGI).
- **Continuous training (CT)** — Automatically retraining and re-evaluating a model when new data
  arrives or drift is detected. It's the ML-specific addition to CI/CD.
- **Contrastive learning / in-batch negatives** — Training embeddings to pull matching pairs
  together and push others apart, using the other examples in the batch as the negatives.
- **Control condition** — In an adversarial evaluation, the matching clean version of each attacked
  item, so the attack's effect is measured as a paired change rather than compared with a different
  set.
- **Control plane (Databricks)** — The backend services Databricks runs for you: web app, job
  scheduler, notebook storage and APIs. The analogy to a Kubernetes control plane holds well.
- **Convergence** — When iterative training settles at a minimum, so further steps barely change the
  parameters or the loss. Compare *divergence*.
- **Conversational format** — An instruction dataset where each example is a list of role-tagged
  messages (system, user, assistant).
- **`convert_hf_to_gguf.py`** — The llama.cpp script that converts a Hugging Face checkpoint
  (safetensors plus config and tokenizer) into a GGUF file.
- **Convex function** — A bowl-shaped function: any local minimum is the global minimum, so gradient
  descent with a sensible learning rate finds it. Linear regression with squared error and logistic
  regression with log loss are convex; neural networks aren't.
- **Convolution** — Sliding a small grid of learned weights across an input (such as an image) and
  computing a weighted sum at each position. The core operation of CNNs.
- **Coordinated omission** — A benchmarking error where a slow server also slows the load generator,
  so the worst latencies are never measured.
- **Copy (array)** — See *View / copy (array)*.
- **Copy-on-write (KV cache)** — In vLLM's PagedAttention, several sequences (such as parallel
  samples from one prompt) share the same KV-cache blocks until one of them needs to write, and only
  then is the block copied. The same trick operating systems use for memory after `fork()`.
- **Copy-on-Write (pandas)** — Always on in pandas 3: anything derived from a DataFrame behaves like
  a copy, so changing it never silently changes the original. Use `df.loc[mask, col] = value` to
  modify a frame.
- **Copyleft (share-alike)** — A licence condition (for example GPL, CC BY-SA) requiring derivatives
  to be released under the same licence.
- **Correctness (RAG evaluation)** — Whether a generated answer matches the reference answer's
  facts.
- **cosign** — Sigstore's command-line tool for signing and verifying container images and other OCI
  artifacts, usually keyless (Fulcio certificate plus a Rekor log entry). It also attaches
  attestations.
- **Cosine schedule (cosine annealing, cosine decay)** — A learning-rate schedule that falls from
  its peak to a small minimum along half a cosine curve, usually after a warm-up. The most common
  schedule for transformers.
- **Cosine similarity** — How aligned two vectors are, ignoring their length: 1 means the same
  direction, 0 means unrelated (orthogonal), −1 means opposite. The standard similarity measure for
  embeddings.
- **Cost matrix (cost model)** — A table giving the cost of each confusion-matrix cell, for example
  a missed failure (FN) costs $40 and a false alarm (FP) $5. It turns any threshold into one number,
  the *expected cost*, so the threshold becomes a business decision.
- **Cost model** — See *Cost matrix*.
- **Cost per million tokens** — Instance $/hour divided by (tokens/s × 3,600), times 10⁶. It's the
  unit for comparing self-hosting with APIs.
- **Cost per request** — Serving cost divided by requests served, which combines throughput,
  utilisation and price.
- **Cost-sensitive threshold** — Choosing the probability cut-off for a classifier by minimizing
  expected cost (the cost of false positives vs false negatives) rather than using a default of 0.5.
- **Coverage (training data)** — How well the training data spans the phrasings, topics and cases
  the model will see. Failures on unseen templates are coverage problems.
- **Coverage–accuracy trade-off (selective prediction)** — Automating only predictions above a
  confidence threshold: a higher threshold automates fewer cases (coverage) but gets more of them
  right.
- **Criteria drift** — The way evaluators' grading criteria change as they see more outputs, so a
  rubric written up front doesn't match how people end up grading.
- **Critical batch size** — (1) In training: the batch size beyond which larger batches give
  diminishing returns, so extra GPUs no longer shorten training proportionally. (2) In LLM serving:
  the batch size at which decode moves from memory-bound to compute-bound, roughly the GPU's FLOPs
  per byte of memory bandwidth.
- **Cross-encoder** — Reads the query and document together and outputs a relevance score; more
  accurate, but too slow to score a whole corpus, so it's used for reranking.
- **Cross-entropy** — The average negative log-probability a model assigns to the correct answers.
  The standard loss for classification and for language models; binary cross-entropy (log loss) is
  the two-class case. See *Perplexity*.
- **Cross-fitting** — Computing a data-dependent encoding (such as target encoding) for each
  training row using only the *other* folds, so a row's encoding never contains its own label.
  scikit-learn's `TargetEncoder` does it internally.
- **Cross-validation (CV)** — Splitting the training data into k folds, training k times with each
  fold held out once, and averaging the scores. A more reliable estimate than a single validation
  split.
- **CUDA (Compute Unified Device Architecture)** — NVIDIA's platform and programming model for
  running general computation on its GPUs. PyTorch "uses CUDA" to run on NVIDIA hardware.
- **Custom predicate** — An attestation with your own predicate type and body, such as an eval
  report bound to a model's digest.

## D

- **DARE (Drop And REscale)** — A merge pre-processing step that randomly drops most task-vector
  entries and rescales the rest by 1/(1−p), keeping the expected update the same.
- **Data and model poisoning** — An OWASP (Open Worldwide Application Security Project) LLM Top 10
  risk: training or fine-tuning data, or the model itself, is tampered with to plant backdoors or
  bias.
- **Data augmentation** — Creating extra training examples by transforming existing ones while
  keeping the label: flips, crops and colour changes for images, or paraphrasing, templating and
  perturbing for text.
- **Data card / datasheet (datasheets for datasets)** — A short README for a dataset: source,
  collection process, time range, fields, known issues, licence and intended use. Version it next to
  the data pointer (the `.dvc` file) so every data version has matching documentation. "Datasheets
  for Datasets" (Gebru et al.) is the original proposal.
- **Data drift (covariate shift)** — When the distribution of input features in production moves
  away from what the model was trained on (for example many more Dependabot PRs). Like configuration
  drift, but in the data.
- **Data fingerprint** — A content hash of a dataset logged with a run so the exact training data
  can be identified later.
- **Data flywheel** — The loop in which production finds failures, error analysis explains them,
  data fixes them and gates check the fix.
- **Data leakage** — When information that won't be available at prediction time (or that comes
  from the test set) sneaks into training. It produces great offline scores and a useless model.
  The most common, most expensive ML bug.
- **Data matrix** — The training data as a matrix X of shape (examples × features): rows are
  examples, columns are features. scikit-learn, pandas and PyTorch all assume this layout.
- **Data mixture** — The proportions of each data source (web, code, maths, books and so on) in a
  training set; a major lever on model quality.
- **Data parallelism (DDP, Distributed Data Parallel)** — Training with a full copy of the model on
  each GPU, each processing a different slice of the batch, with gradients averaged across GPUs
  every step.
- **Data provenance** — The recorded origin, licence and transformation history of each example in a
  dataset.
- **Data quality filtering** — Removing low-quality, duplicated or harmful documents from
  pretraining data, often with classifiers. Better data can beat more data at the same compute.
- **Data repetition (epochs)** — Training on the same data more than once when unique data runs out.
  Muennighoff et al. (2023) found that up to about four epochs is nearly as good as fresh data, with
  value falling quickly after that.
- **Data schema (DataFrame schema)** — A declared description of a DataFrame's columns, types,
  allowed values and cross-column rules that data must pass before training or scoring. pandera is a
  Python library for writing them.
- **Data validation** — Checking a dataset against explicit expectations (schema, allowed values,
  ranges, missingness, label sanity, volume) and failing the pipeline before it trains a broken
  model. Libraries such as pandera and Great Expectations do it declaratively.
- **Data versioning** — Pinning exactly which bytes of data a model was trained on, so code + data +
  configuration can be reproduced together. Git handles large data badly; DVC and Git LFS fill the
  gap.
- **Data-quality rule** — A testable claim about a table, such as unique IDs or no null labels,
  enforced as a `CHECK` constraint, a pipeline expectation or a validation step.
- **Databricks** — A managed data and AI platform built around Apache Spark, Delta Lake, Unity
  Catalog and managed MLflow. Projects are deployed as code with *Declarative Automation Bundles*.
- **Databricks Asset Bundles (DABs)** — The former name of Declarative Automation Bundles, still
  used in older documentation and many tutorials. See *Declarative Automation Bundles*.
- **DataFrame** — A table of named, typed columns (pandas, Spark). It's the standard in-memory format
  for tabular ML data.
- **DataLoader** — PyTorch's component that batches, shuffles and loads examples from a `Dataset`,
  optionally in parallel worker processes.
- **Dataset (MLflow)** — A record of which data a run used, logged with `mlflow.log_input(dataset,
  context="training")`: a name, a digest (content hash), a source and a schema, not the data itself.
  Same digest, same bytes, like an image digest.
- **Dataset (PyTorch)** — A class that returns one example by index (`__getitem__`) and reports its
  length (`__len__`). A `DataLoader` wraps it to produce shuffled mini-batches. (Not the same as an
  MLflow dataset record.)
- **Dataset hash** — A short hash of every item in an eval set. Two results can only be compared if
  their dataset hashes match, like comparing builds from the same commit.
- **Date and time features** — Features extracted from timestamps that repeat and are known at
  prediction time: hour of day, day of week, off-hours, end of quarter, days since the last release.
  Raw timestamps are useless because the future is always out of range.
- **datetime64** — The NumPy and pandas dtype for timestamps. Parsing date columns into it enables
  time-based filtering, splits and features such as `.dt.hour`.
- **DBR (Databricks Runtime)** — The versioned software image on Databricks clusters: Spark plus a
  pinned set of libraries. The ML variant adds PyTorch and other ML libraries. Like pinning a base
  container image.
- **DCG (discounted cumulative gain)** — A ranking metric that sums each result's relevance,
  discounted by the logarithm of its position. nDCG divides by the best possible DCG to give a score
  between 0 and 1.
- **DCGM exporter** — A Prometheus exporter for NVIDIA GPU metrics (utilisation, memory,
  temperature, errors) built on DCGM (Data Center GPU Manager).
- **Dead ReLU** — A ReLU unit whose input is negative for every example, so it always outputs zero
  and never receives gradient again. Often caused by a too-high learning rate or bad initialization.
- **Decision framework (prompting vs RAG vs fine-tuning vs pretraining)** — The course's way of
  choosing how to adapt a model: start with prompting, add retrieval for knowledge that changes or
  must be cited, fine-tune for behaviour, format or cost, and pretrain only with exceptional data
  and budget.
- **Decision rule (pre-registered)** — The selection criterion, written down before you see the
  results (for example "smallest variant within 1 point of FP16"), so you can't tune the rule to the
  numbers.
- **Decision threshold** — The probability above which a classifier says "positive". Changing it
  trades precision against recall without retraining.
- **Decision tree** — A model that predicts by asking a sequence of yes/no questions about features
  (`lines_added > 300?`). Easy to read, but prone to overfitting on its own.
- **Declarative Automation Bundles (formerly Databricks Asset Bundles, DABs)** — Databricks' way to
  describe a project as files: jobs, pipelines, experiments, schemas, registered models, permissions
  and the code to deploy, all in `databricks.yml`. Renamed in 2026 without breaking changes: the
  same file and the same `databricks bundle validate` / `deploy` CLI. Like Terraform scoped to one
  project (`validate` as the linter, `deploy` as `apply`, targets as environments), except that a
  bundle also uploads your code to the workspace.
- **Decode (phase)** — In LLM inference, the step-by-step generation of output tokens, one per
  forward pass. It's limited by memory bandwidth rather than compute. Compare *prefill*.
- **Decoding strategy** — The rule for turning next-token probabilities into an output: greedy,
  sampling with temperature, top-k or top-p (nucleus), or beam search. The same weights can produce
  very different text under different strategies.
- **Decontamination** — Removing eval/test items that overlap with training data so scores measure
  generalisation, not memory.
- **Deduplication** — Removing exact and near-duplicate documents from training data to reduce
  memorisation and wasted compute.
- **Deep learning** — Machine learning with neural networks of many layers, which learn their own
  feature representations from raw-ish data.
- **Default system prompt** — A system message that a model's chat template inserts automatically
  when you don't supply one (SmolLM2 does). It changes outputs, so compare models with templates in
  mind.
- **`defaultTest`** — A promptfoo setting holding assertions and variables that apply to every test
  case.
- **Deferred request (llama.cpp)** — A request waiting for a free slot. It's reported as
  `llamacpp:requests_deferred` in llama-server metrics.
- **Define-by-run (eager) graph** — A computational graph that's recorded as ordinary code executes,
  as in PyTorch, rather than declared up front and compiled. You can use normal Python control flow
  and debug line by line.
- **Degenerate repetition** — Text that loops the same phrase over and over, a typical failure of
  greedy decoding and small models. Sampling and repetition penalties reduce it.
- **Degradation curve** — A plot of a metric against the strength of a perturbation. It shows how
  fast a model gets worse, not just whether it passes.
- **DeLong's test** — A statistical test for whether two ROC AUCs measured on the same examples
  differ by more than chance. It accounts for the two models being scored on shared data.
- **Delta Lake** — An open table format that adds ACID (atomicity, consistency, isolation,
  durability) transactions, versioning ("time travel") and schema enforcement to files in object
  storage.
- **delta-rs** — A Rust implementation of the Delta Lake protocol with Python bindings (the
  `deltalake` package), which reads and writes real Delta tables without Spark or Java.
- **Demo day** — The final presentation of the capstone: a live run, the evidence and the decisions,
  in 10–15 minutes.
- **Demographic parity** — A fairness criterion: each group receives positive predictions at the
  same rate, regardless of the true labels.
- **Demonstration data** — Examples of the desired behaviour (a prompt plus an ideal response)
  written or curated by people and used for supervised fine-tuning.
- **Dense layer (fully connected layer, linear layer)** — A neural network layer that computes y =
  Wx + b: every output is a weighted sum of every input plus a bias (`nn.Linear` in PyTorch). From n
  inputs to m outputs it has m·n weights and m biases.
- **Denylist vs allowlist scanning** — Flagging known-bad imports (a denylist, which is easy to
  bypass) versus allowing only known-safe ones (an allowlist, which is stricter).
- **Dependency (deps, DVC)** — A file a DVC pipeline stage reads. If its content hash changes, `dvc
  repro` reruns the stage.
- **Dependency seam (fake services)** — A point in the code where dependencies such as the model or
  the index are passed in (for example a `Services` dataclass), so tests can substitute fast fakes
  for the real models.
- **Deployable artifact** — One versioned file that turns raw input into a prediction. For
  scikit-learn, the fitted `Pipeline`: feature engineering, imputation values, scaling statistics,
  encodings and weights together. Treat it like a container image: immutable, versioned, promoted
  and never patched in place.
- **Dequantization** — Converting quantized integers back to approximate real values (scale × (q −
  zero_point)), usually just before or inside a matrix multiply.
- **Derivative** — How much a function's output changes per unit change in its input, for a
  vanishingly small change: the slope of the tangent line. In ML, read it as a sensitivity: how much
  the loss moves if you nudge one parameter.
- **`detach`** — Returns a tensor that shares the same data but is cut off from the computational
  graph, so no gradient flows back through it. Used for logging values or freezing part of a
  computation.
- **Determinant** — A number that says how much a square matrix scales areas (or volumes). A
  determinant of 0 means the matrix squashes space into fewer dimensions and information is lost.
- **Determinism** — Getting bit-identical results from the same code, data and seed. On GPUs some
  operations are non-deterministic by default; `torch.use_deterministic_algorithms(True)` forces
  deterministic versions at some cost in speed.
- **Dev container** — A development environment defined as a container in
  `.devcontainer/devcontainer.json` (the containers.dev specification). VS Code or GitHub Codespaces
  builds it, mounts the repository and runs setup, pinning the OS libraries and tools a virtual
  environment can't.
- **`/dev/shm` for NCCL** — Multi-GPU inference uses shared memory for communication between
  processes (NCCL, NVIDIA's collective communications library). The container default of 64 MB is
  too small, so mount a memory-backed emptyDir.
- **Development data** — All the data you may make decisions on (training plus validation, usually
  used with cross-validation), as opposed to the test set, which you score once at the end.
- **Device** — Where a tensor lives and its operations run: `cpu`, `cuda:0` (an NVIDIA or AMD GPU)
  or `mps` (Apple Silicon). Tensors in one operation must be on the same device.
- **Device constraint (`matchAttribute`)** — A DRA rule requiring that all devices in a claim share
  an attribute value, for example the same PCIe root.
- **Device plugin** — A node agent that advertises devices to the kubelet as an extended resource
  and sets them up in containers. It's the classic way GPUs reach pods.
- **DeviceClass** — A cluster-scoped DRA object that names a category of devices with a selector and
  configuration, like a StorageClass for devices.
- **Dilation** — Spacing out a convolution filter's taps (for example every other pixel) so it
  covers a wider area without more weights.
- **Dimension** — The number of entries in a vector: one CI run with 11 features is an
  11-dimensional vector. Also used for one axis of an array.
- **Directional expectation test** — A behavioural test that a change should move the prediction a
  known way, such as more recent failures raising the failure probability.
- **DirectML** — Microsoft's hardware-agnostic machine learning API on DirectX 12, which runs models
  on any compatible Windows GPU; available as an ONNX Runtime execution provider.
- **Disaggregated evaluation** — Reporting metrics per slice (runner OS, branch type, time period)
  instead of only overall. The heart of a model card, because an average hides the groups where a
  model fails.
- **Disaggregated prefill/decode** — Running prefill and decode on separate pods (and possibly
  separate GPU types) and transferring the KV cache between them, so each phase is tuned separately.
- **Discordant pair** — An eval item that exactly one of two models gets right. Only discordant
  pairs carry information about which model is better; McNemar's test counts them.
- **Disparate impact** — The ratio of one group's positive-prediction rate to another's. A legal
  concept in US employment law as well as a metric.
- **Distillation (knowledge distillation)** — Training a small "student" model to imitate a large
  "teacher" model's outputs, keeping much of the quality at a fraction of the cost.
- **Distillation temperature** — A value T > 1 that softens teacher and student distributions before
  comparing them so small probabilities carry signal; the loss is usually scaled by T².
- **distinct-n** — A diversity metric: the number of unique n-grams divided by the total number of
  n-grams in generated text. Low values signal repetition.
- **`DistributedSampler`** — A PyTorch sampler that gives each rank a different shard of the
  dataset. Call `set_epoch()` each epoch so the shuffle changes.
- **Distribution** — See *Probability distribution*.
- **Distribution shift** — Production inputs differing from training or eval data, so offline scores
  overstate real quality.
- **Divergence** — When training's parameters or loss run off towards infinity, usually because the
  learning rate is too high. It shows up as a loss of `inf` or `NaN`.
- **Diverging / flat loss** — Two failure shapes of a loss curve. Diverging (rising, or becoming
  NaN) usually means the learning rate is too high or there's a numerical problem; flat means
  nothing is learning: the learning rate is too low, units are dead or the graph is broken.
- **`do_sample`** — The Hugging Face `generate()` flag that switches from greedy (or beam) decoding
  to sampling. Temperature, top-k and top-p only take effect when it's `True`.
- **Docker Model Runner** — Docker's feature for pulling models as OCI artifacts and running them
  locally behind an OpenAI-compatible API.
- **DoRA (Weight-Decomposed Low-Rank Adaptation)** — A LoRA variant that splits each weight into
  magnitude and direction and applies the low-rank update to the direction.
- **Dot product** — Multiply two vectors element by element and add up the results. It measures how
  much they point the same way. It's the most-executed operation in all of ML.
- **Double quantization** — Quantizing the per-block quantization scales themselves (e.g. to 8
  bits), cutting their overhead from 0.5 to ~0.127 bits per parameter.
- **DPO (Direct Preference Optimization)** — A simpler alternative to RLHF that fine-tunes a model
  directly on pairs of "preferred vs rejected" answers, without training a separate reward model.
- **Draft model** — A small, fast model that proposes several tokens ahead in speculative decoding.
- **Drift** — When the world a deployed model sees moves away from what it was trained on, so
  predictions degrade while every health check stays green. It comes as *data drift* (inputs change)
  or *concept drift* (the input–label relationship changes). Like configuration drift with no
  reconciler watching.
- **Dropout** — A regularization technique that randomly zeroes a fraction of activations during
  training, so the network can't rely on any single path. PyTorch uses inverted dropout: surviving
  values are scaled up by 1/(1 − p) during training, so nothing changes at evaluation time, when
  dropout is off.
- **DSSE (Dead Simple Signing Envelope)** — A small standard wrapper that holds a signed payload,
  its type and the signatures. In-toto attestations, including GitHub's, use it.
- **`DTensor`** — PyTorch's distributed tensor: one logical tensor sharded or replicated across
  devices, with a description of how it's placed. FSDP2 and tensor parallelism are built on it.
- **dtype (data type)** — The numeric type of an array's elements (float32, int64, bfloat16…). It
  determines memory use, speed and precision.
- **DVC (Data Version Control)** — A tool that versions large data files and ML pipelines alongside
  Git. Small pointer files go in Git; the content lives in content-addressed storage (local, Azure
  Blob, S3).
- **DVC cache** — DVC's local content-addressed store (under `.dvc/cache`), where tracked file
  contents are kept under their hash and linked or copied into your workspace.
- **`dvc checkout`** — Makes the data files in your workspace match the `.dvc` pointers and
  `dvc.lock` of the current Git commit, using content from the DVC cache. Run it after `git
  checkout` to switch data versions.
- **DVC experiment** — A pipeline run with changed parameters (for example `dvc exp run -S
  train.hyperparams.alpha=10`) saved as a hidden Git reference. You can list, compare, turn into a
  branch or discard experiments without cluttering history.
- **`.dvc` file** — A small pointer file committed to Git that records the hash, size and path of a
  data file tracked by DVC. Like an image manifest listing layer digests.
- **DVC pipeline (`dvc.yaml`)** — A declared sequence of stages, each with a command, dependencies,
  params, outputs and metrics. `dvc repro` reruns only the stages whose inputs changed, like `make`
  keyed on content hashes instead of timestamps.
- **DVC remote** — Shared storage (a folder, Azure Blob, S3, Google Cloud Storage) where `dvc push`
  uploads cache entries and `dvc pull` downloads them. Like a container registry for data.
- **`dvc repro`** — Runs a DVC pipeline, rerunning only stages whose recorded hashes or params
  changed and restoring outputs from the run cache where it can.
- **`dvc.lock`** — The lock file DVC writes after running a pipeline: the hashes of every
  dependency, param and output of every stage. Committed to Git, it pins exactly what produced the
  outputs.
- **Dynamic axis / dynamic shape** — A tensor dimension, usually the batch size or sequence length,
  left symbolic at export time so the model accepts any size. If you forget it, the exported model
  only accepts the exact shape used in tracing.
- **Dynamic batching (adaptive batching)** — A model server collecting requests that arrive within a
  short window into one batch, running them together and splitting the results back. Two knobs bound
  it: maximum batch size and maximum wait. It trades a little latency for much higher throughput.
  Triton calls it dynamic batching; BentoML calls it adaptive batching (off by default). For LLMs,
  see *Continuous batching*.
- **Dynamic quantization** — Quantizing weights to INT8 ahead of time while computing activation
  scales on the fly for each input. No calibration data needed; it works well for linear-layer-heavy
  models on CPU.
- **Dynamic Resource Allocation (DRA)** — Kubernetes' API for requesting devices by attributes
  through claims rather than counted extended resources. It's GA since 1.34.
- **Dynamo exporter** — PyTorch's current ONNX exporter (`torch.onnx.export(..., dynamo=True)`, the
  default in recent versions). It captures the model with `torch.export` rather than by tracing one
  run.

## E

- **EAGLE / EAGLE-3** — Speculation methods that train a light draft head on the target's hidden
  features. They typically reach higher acceptance than a separate small model.
- **Early stopping** — Stopping training when the validation metric stops improving, to avoid
  overfitting.
- **ECE (expected calibration error)** — The average gap between predicted probability and observed
  frequency across the bins of a reliability table, weighted by how many predictions fall in each
  bin. Zero means perfectly calibrated.
- **EDA (Exploratory Data Analysis)** — Systematically looking at a dataset (distributions, missing
  values, relationships, oddities) before modeling it.
- **Edge inference** — Running models on devices close to the user (laptops, phones, gateways)
  rather than in a data centre, trading model size for latency, privacy and cost.
- **Effective bandwidth** — The memory bandwidth a workload actually achieves, typically 60–80% of
  the spec sheet.
- **Effective batch size** — per-device batch size × gradient-accumulation steps × number of
  devices; the number of examples contributing to each optimizer step.
- **Efficiency factor (calibration)** — The ratio of measured to theoretical throughput, used to
  correct back-of-envelope estimates.
- **`efSearch`** — The HNSW setting for how many candidates a query keeps while walking the graph.
  Higher values improve recall and cost latency.
- **Elastic net** — Regularization that mixes L1 and L2 penalties (the mix is `l1_ratio` in
  scikit-learn), combining some of lasso's feature selection with ridge's stability on correlated
  features.
- **Embedding** — A learned vector representation of something (a word, a token, a CI run, an
  image) in which similar things end up close together. Embeddings are the rows of a learned lookup
  matrix.
- **Embedding layer** — A lookup table (categories × embedding size) whose rows are learned vectors,
  accessed by index. Equivalent to multiplying a one-hot vector by the matrix, without the wasted
  work. `nn.Embedding` in PyTorch.
- **Empty config descriptor** — The standard `application/vnd.oci.empty.v1+json` config (`{}`) used
  by artifacts that need no config.
- **Encoder-only / decoder-only / encoder-decoder (transformer)** — The three transformer families.
  Encoder-only models (BERT) use bidirectional attention to read the whole input and produce
  representations. Decoder-only models (GPT, Llama) use causal attention to generate text left to
  right. Encoder-decoder models (the original transformer, T5) encode the input, then generate
  output while attending to it through cross-attention.
- **End-of-turn token** — The special token (for example `<|im_end|>`) that ends an assistant reply
  in a chat template. Training must include it so generation stops.
- **End-to-end latency (E2E)** — Total time from request to last token.
- **Endpoint Picker (EPP)** — The GAIE service that picks the best pod for each request using live
  metrics such as queue length, KV-cache use and loaded adapters.
- **Engine cache** — Saving a compiled TensorRT engine to disk so later sessions skip the slow build
  step. Cached engines are tied to the GPU model, TensorRT version and input shapes.
- **Engine overhead vs precision** — Separating speed gains due to the serving engine from those due
  to a smaller number format.
- **Ensemble** — A combination of several models whose predictions are averaged or voted. It's
  usually more accurate and robust than any one of them.
- **Entailment (premise, hypothesis)** — In natural language inference (NLI), the relationship where
  a premise (such as the retrieved context) logically supports a hypothesis (such as a claim in an
  answer). Entailment models classify pairs as entailment, neutral or contradiction and can check
  faithfulness.
- **Entity embedding** — A learned embedding vector for each value of a categorical column (user,
  product, repository) in a tabular model, concatenated with the numeric features. Useful when a
  column has many values or the values are related.
- **Entropy** — A measure of uncertainty. For a tree node with failure rate p, H = −p log₂ p − (1 −
  p) log₂ (1 − p): 0 for a pure node, 1 bit for 50/50. Its reduction by a split is the *information
  gain*.
- **Environment protection rule** — A GitHub Actions deployment environment setting, such as
  required reviewers, a wait timer or allowed branches, that a job referencing the environment must
  satisfy before it runs. Used to put a human approval before promotion.
- **Epoch** — One full pass through the training dataset.
- **Equal opportunity** — A fairness criterion: true positive rates (recall) are equal across
  groups, so people who deserve a positive outcome have the same chance of getting it.
- **Equalized odds (equalised odds)** — A fairness criterion: both true positive rates and false
  positive rates are equal across groups. Stricter than equal opportunity.
- **Equivalent transformation** — Rescaling weights by s and the matching activations by 1/s so the
  layer output is unchanged but one side becomes easier to quantize. AWQ and SmoothQuant both rely
  on it.
- **Error analysis (residual analysis)** — Studying where a model is wrong to decide what to fix:
  compute out-of-fold residuals on training data and pivot them by pairs of features to find
  segments the model systematically mis-estimates, such as big changes with no tests.
- **Error budget** — The amount of failure an SLO allows (1 − target). While budget remains you can
  ship; when it's spent, reliability work takes priority.
- **Estimator (scikit-learn)** — Any scikit-learn object that learns from data with `fit(X, y)`.
  Hyperparameters go in the constructor; learned parameters are stored in attributes ending in an
  underscore (`coef_`).
- **Euclidean distance** — The straight-line distance between two points: the L2 norm of their
  difference. Dominated by large-unit features unless you standardize first.
- **Eval / evaluation** — A repeatable test of a model's quality on data it didn't train on, using
  agreed metrics. Evals are to models what test suites are to code, except they're statistical, not
  pass/fail on single cases.
- **Eval gate (evaluation gate)** — A CI step that blocks a model from being merged, registered or
  deployed if its eval metrics fall below a threshold or regress against the current champion.
- **Eval harness** — Reusable code that loads a frozen eval set, runs any model over it, scores the
  replies, compares two models and applies a release gate. Like a test runner for model quality.
- **Eval log** — The file Inspect writes for each run, holding every sample, message, score and
  token count. The unit you archive, view and compare.
- **Eval report** — A short written document comparing a model with baselines on the test set, with
  confidence intervals, the chosen threshold and its expected cost, and caveats.
- **Eval spec** — A written, versioned definition of what "good" means for the capstone: the data
  splits, metrics, thresholds and gates, set before training.
- **Eval tiers** — Running cheap checks on every change and progressively larger, costlier evals on
  demand, on a schedule or before release.
- **Eval-report attestation** — A signed attestation binding the eval results to the exact model
  digest, so deploys can check that the gates were passed for this artifact.
- **Evals-first design** — Deciding the metric, the cost of each kind of error, the baseline and the
  ship criteria before training anything, so the evaluation drives the work instead of being fitted
  to the result.
- **Evaluation matrix** — A table of model variants against size, quality and speed metrics, all
  measured with the same harness, so you can choose a variant with evidence.
- **Evaluation record** — In MLflow's GenAI evaluation, one row of an evaluation dataset: `inputs`,
  the application's `outputs` and the `expectations` (ground truth) that scorers compare against.
- **Evidence checklist** — The list of artifacts (logs, reports, signatures, dashboards) that prove
  each capstone claim.
- **Evidence-of-harm rule** — A slice check that blocks a candidate only if the slice dropped by
  more than a set amount and the drop is statistically significant, so small, noisy slices don't
  block releases at random.
- **Evidently** — An open-source Python library for data drift, data quality and model performance
  reports and tests.
- **Evol-Instruct** — A synthetic-data method (WizardLM, Xu et al. 2023) that rewrites seed
  instructions into harder or broader variants.
- **Exact deduplication** — Removing rows whose normalised text has the same content hash.
- **Exact re-ranking (refinement)** — Re-scoring the candidates from a compressed approximate index
  with the full-precision vectors, to recover the accuracy lost to compression.
- **Exact search (flat search)** — Comparing a query with every stored vector to find the true
  nearest neighbours. Perfect recall, but cost grows linearly with the collection; it's the ground
  truth for measuring approximate search.
- **Example** — One row of data: one instance with its features (and, in supervised learning, its
  label). Also called a sample.
- **Execution provider (ONNX Runtime)** — A pluggable hardware backend for ONNX Runtime (CPU, CUDA,
  TensorRT, DirectML, OpenVINO…). Same model file, different accelerators.
- **Exemplar** — A trace ID attached to one observation in a metric (for example a slow request in a
  latency histogram), so you can jump from a spike on a dashboard to a trace that caused it.
- **Expectation (expected value)** — The probability-weighted average of a random variable, written
  E[X]: the mean you'd get over infinitely many draws.
- **Expected cost** — The average cost per prediction at a given threshold, computed from the
  confusion-matrix counts and the cost matrix. The threshold that minimizes it is your operating
  point.
- **Experiment (MLflow)** — A named group of related runs, such as "build-failure-predictor".
- **Experiment path** — On Databricks, an MLflow experiment's name is an absolute workspace path,
  such as `/Users/you@example.com/ci-failure-net`, rather than any string.
- **Experiment tracking (experiment tracker)** — Automatically recording each training attempt's
  code version, parameters, metrics, data and artifacts in a searchable system such as MLflow. It's
  the build log for models: "I think it was the second notebook" becomes a query.
- **Expert (MoE)** — One of several parallel feed-forward networks in a mixture-of-experts layer. A
  router sends each token to only a few of them.
- **Expert parallelism** — Placing different experts on different GPUs and routing tokens between
  them over the network.
- **Explainability / interpretability** — Techniques for understanding why a model made a prediction
  (feature importance, SHAP values, attention maps).
- **Explicit feedback** — Feedback a user gives on purpose, such as a thumbs-up or a corrected
  label.
- **Exponent bias** — A constant subtracted from the stored exponent so that one unsigned field can
  represent both tiny and huge numbers. For example, the bias is 127 for FP32.
- **Exporter (ONNX)** — The tool that converts a framework model to ONNX. PyTorch's current default
  is the dynamo exporter; the older TorchScript exporter is deprecated.
- **Exposure window** — How long users are exposed to a bad model, from rollout until recovery is
  verified.
- **Ext-proc (Envoy external processing)** — Envoy's gRPC filter that lets an external service
  inspect and steer requests. The EPP plugs into gateways this way.
- **Extended resource** — A Kubernetes node resource outside CPU and memory, such as
  `nvidia.com/gpu`. It's counted in integers and can't be overcommitted.
- **Extended-resource mapping (DRA)** — A DeviceClass field (`extendedResourceName`) that lets
  unchanged `limits: nvidia.com/gpu` pods be served through DRA, which eases migration. It's GA in
  Kubernetes 1.37.
- **External data (ONNX)** — Storing large ONNX weights in a separate file next to the `.onnx` file,
  which is required above protobuf's 2 GB limit. Copying only the `.onnx` file then breaks the
  model.
- **External fragmentation** — Free memory split into gaps too small to fit a new contiguous
  allocation.
- **External metric (HPA)** — An HPA metric source that comes from outside the cluster's objects
  (such as a Prometheus query), served through the external metrics API.
- **External table** — A table whose data lives at a storage path you manage; dropping it removes
  only the metadata, not the files.

## F

- **F1 score** — The harmonic mean of precision and recall. It's high only if both are high. A
  single-number summary when you care about the positive class.
- **Factors (model card)** — The groups or conditions where a model's performance may differ (runner
  OS, branch type, time, author experience). A model card reports metrics per factor.
- **`--factory` (uvicorn)** — A uvicorn flag meaning "the import string names a function that builds
  the app", so configuration (such as the model path) is read from the environment at startup, not
  at import time.
- **Failure taxonomy** — A ranked list of failure categories with their frequencies. It tells you
  what to fix first.
- **Fair comparison (confounders)** — Keeping the model, precision, prompts, output length, threads
  and hardware the same so only the engine differs between runs.
- **Fairness through unawareness** — Removing the sensitive attribute from the inputs and assuming
  the model is then fair. It doesn't work when proxy variables exist, and it stops you measuring
  fairness at all.
- **faiss** — Meta's library of vector indexes (flat, IVF, HNSW, PQ) for similarity search.
- **Faithfulness (groundedness)** — Whether every claim in an answer is supported by the retrieved
  context, regardless of whether it's true in the world.
- **Fake (simulated) quantization** — Quantizing and immediately dequantizing values while keeping
  them in a float tensor. It measures the accuracy effect without needing low-bit kernels.
- **Fallback (execution provider)** — When an operator isn't supported by the preferred execution
  provider, ONNX Runtime silently runs it on the next one, usually the CPU. Check provider
  assignment, or you may not be using the GPU you think you are.
- **Fallback quantization** — Using a different quant type when a tensor's row length isn't
  divisible by the super-block size of 256. For example, llama-quantize falls back to Q5_0 or Q8_0
  for such tensors.
- **Fallback tensor type** — In GGUF quantization, the higher-precision type used for tensors whose
  shapes don't fit the chosen quantization's block size. It's why a "4-bit" small model can average
  well over 4 bits per weight.
- **False alarm (gate)** — A gate blocking a candidate that is no worse than the baseline. Frequent
  false alarms teach people to ignore or bypass the gate.
- **False negative (FN) / false positive (FP)** — FN: the model said "fine" but it failed (a missed
  failure). FP: the model said "will fail" but it was fine (a false alarm).
- **False positive rate (FPR)** — Of the actual negatives (passing runs), the fraction the model
  wrongly flags: FP / (FP + TN). The x-axis of the ROC curve.
- **False-alarm rate** — The share of harmless inputs that a detector or guard wrongly flags. A
  guard that catches every attack but blocks many normal requests isn't usable.
- **Fan-out (autograd)** — When one value feeds several later operations, its gradient is the sum of
  the gradients from each use. PyTorch implements this by adding into `.grad`, which is also why you
  must zero gradients between steps. (Different from *gradient accumulation* over micro-batches.)
- **Feature** — An input variable the model uses to make a prediction (`lines_added`, `runner_os`).
- **Feature contract** — The documented, versioned specification of a model's inputs: names, order,
  types, units, encodings and how missing values are handled. Serving code must honour it exactly or
  you get training-serving skew.
- **Feature engineering** — Creating more useful input features from raw data, such as
  `log(lines_added)` or `big_change_and_no_tests`.
- **Feature extraction (transfer learning)** — Freezing a pretrained model and using its outputs
  (embeddings) as input features for a small new model or head. The cheapest form of transfer
  learning.
- **Feature hierarchy** — The way stacked layers build complex features from simple ones: edges,
  then textures, then parts, then objects in a CNN.
- **Feature importance** — A score for how much each feature contributes to a model's predictions.
  Permutation importance is the most trustworthy simple method.
- **Feature map** — The output of one convolution filter over the whole input: a grid showing how
  strongly its pattern appears at each position.
- **Feature scaling (scaling)** — Putting features on comparable ranges, usually by standardization.
  Without it, gradient descent zigzags on an ill-conditioned loss surface, distances are dominated
  by large-unit features, and penalties treat coefficients unfairly. Tree models don't need it.
- **Feature selection** — Choosing a subset of features to use. L1 regularization does it
  automatically by driving some weights to exactly zero.
- **Feature store** — A system that stores, versions and serves engineered features consistently to
  both training and inference, preventing *training–serving skew*.
- **Feature vector** — One example's features as a vector: a point in a space with one axis per
  feature.
- **Federation policy** — A rule on a Databricks service principal saying which external OIDC tokens
  it accepts (issuer, audience and subject), so a GitHub Actions job can exchange its token for a
  Databricks one without a stored secret. Like an Entra ID federated credential.
- **Feedback loop** — When a model's predictions influence the data it will later be trained or
  evaluated on, such as a fraud model whose blocked transactions never get labels. It can hide
  errors and reinforce bias.
- **Few-shot prompting** — See *Zero-shot / few-shot*.
- **`fewshot_as_multiturn`** — The lm-evaluation-harness option that presents few-shot examples as
  earlier chat turns when a chat template is applied. The common setting for chat models.
- **Feynman technique** — Explaining a concept in plain language to someone who doesn't know it;
  wherever you get vague or reach for jargon, you've found a gap to go back and fix.
- **FFN (feed-forward network, MLP block)** — The per-token two-layer network in each transformer
  block, which usually expands to about four times the model width, applies an activation and
  projects back. It holds most of a model's parameters.
- **fickling** — Trail of Bits' pickle decompiler, analyzer and safety checker.
- **Filter / kernel (CNN)** — The small learned weight tensor (for example 3×3 across all input
  channels) that a convolution slides over the input. Each filter detects one pattern. (Not a GPU
  kernel.)
- **Filtered search** — Vector search restricted by metadata, such as date or permission. Filtering
  after retrieval can return too few results; good vector databases filter during search.
- **Fine-grained access token** — A Hugging Face token scoped to specific permissions and
  repositories, rather than full account access. Like a GitHub fine-grained personal access token.
- **Fine-grained experts / shared expert** — A mixture-of-experts design (popularized by
  DeepSeekMoE) with many small routed experts, several chosen per token, plus one or more shared
  experts that every token uses for common knowledge.
- **Fine-tune report** — A short write-up of a fine-tuning run: data, config, metrics versus
  baselines, cost and known issues.
- **Fine-tuning** — Continuing to train a pretrained model on a smaller, task-specific dataset.
- **Finite differences** — See *Numerical derivative*.
- **Finite-difference gradient** — A gradient estimated numerically by nudging each input slightly
  and re-evaluating the function. See *Numerical derivative*; it's how gradient checking works.
- **First and second moment (Adam)** — Adam's running averages of each parameter's gradient (first
  moment, like momentum) and squared gradient (second moment, used to scale the step size per
  parameter).
- **First-stage retrieval** — The fast, high-recall step that fetches candidates (BM25, vector
  search or both) before reranking or generation.
- **Five Cs** — See *Three-pass method*.
- **Fixed-threshold gate** — A gate that requires a metric to stay above a fixed number. Simple, but
  it ignores the eval's noise and drifts out of date as models improve.
- **Fixed-vector bottleneck** — The weakness of early seq2seq models: the whole input had to be
  squeezed into one fixed-size vector before decoding, so long inputs lost information. Attention
  removed it by letting the decoder look back at every input position.
- **Flag rate** — The share of predictions above the decision threshold, that is, how often the
  model raises an alarm. A label-free signal: a sudden jump usually means drift or a bug.
- **Flaky test** — A test that passes and fails on the same code. In LLM evals, usually caused by
  nondeterminism or a gate tighter than the noise floor.
- **FlashAttention** — An exact attention algorithm that works through memory-sized tiles so the
  full attention matrix is never stored; it's faster because it moves less data, not because it does
  less maths.
- **Flat index** — A vector index that compares a query with every stored vector (exact search).
  Perfect recall, cost linear in collection size; the baseline for approximate indexes.
- **Flavor (flavour, MLflow)** — A convention for saving and loading a model from a given library
  (`sklearn`, `xgboost`, `pytorch`, `onnx`, `transformers`). Every flavor can also be loaded through
  the generic `pyfunc` interface.
- **Fleiss' kappa** — A chance-corrected agreement statistic for more than two raters, the
  multi-rater counterpart of Cohen's kappa.
- **Flips** — Eval items where the quantized model's answer differs from the original's. Some flips
  go right→wrong and some wrong→right, so they can cancel out in the accuracy number.
- **Float32 rounding / step function (tree threshold)** — A tree model's prediction is a step
  function of its inputs, so a tiny rounding difference (float64 in scikit-learn, float32 in ONNX)
  can flip a threshold comparison and change the prediction completely. Parity tests on trees need
  tolerances that allow a few such flips.
- **Floating-point non-associativity** — (a + b) + c can differ from a + (b + c) in floating point.
  Summing in a different order (as different batch sizes or kernels do) gives slightly different
  results.
- **FLOP / FLOP/s (floating-point operation / floating-point operations per second)** — A FLOP is
  one floating-point arithmetic operation; counting FLOPs estimates a model's compute cost. FLOP/s
  is a hardware speed: a laptop CPU running NumPy manages tens to hundreds of GFLOP/s (billions per
  second), a data-centre GPU hundreds of TFLOP/s (trillions). Older texts write "FLOPS" for the
  per-second rate.
- **Forgetting curve** — How memory decays after learning. Each successful recall resets it with a
  slower decay, which is why spaced reviews work.
- **Format compliance** — The share of outputs that match the required output format. It's tracked
  separately from correctness.
- **Forward pass** — Running inputs through a model from input to output to get predictions (and the
  loss). In training, its intermediate values are saved for the backward pass.
- **Foundry Local** — Microsoft's on-device runtime and CLI that runs optimized models locally (on
  ONNX Runtime) behind an OpenAI-compatible endpoint.
- **Four-fifths rule** — A US employment guideline that flags possible adverse impact when one
  group's selection rate is below 80% of the highest group's. A screening heuristic, not a proof of
  fairness or unfairness.
- **FP32 / FP16 / FP8 (32/16/8-bit floating point)** — Number formats of decreasing size and
  precision. Smaller formats mean less memory and more speed, but more numeric error.
- **FP4 (E2M1)** — A 4-bit float with 2 exponent bits and 1 mantissa bit, so it can hold only 15
  distinct values. It's usable only with a shared scale per small block (see microscaling).
- **FP8 E4M3 / E5M2** — The two 8-bit float formats. E4M3 has 4 exponent and 3 mantissa bits, giving
  more precision (max 448); it's used for weights and activations. E5M2 has more range (max 57,344)
  and is used for gradients.
- **Free Edition (Databricks)** — Databricks' no-cost learning workspace, which replaced Community
  Edition in 2025. Serverless compute only (no GPUs), a daily fair-usage quota, and no account
  console, so account-level steps can't run there.
- **FSDP (Fully Sharded Data Parallel)** — A PyTorch training strategy that shards model weights,
  gradients and optimizer state across GPUs, so you can train models too large for one GPU's memory.
- **FSDP2 (`fully_shard`)** — PyTorch's current FSDP API, which shards each parameter as a DTensor
  and is applied module by module with fully_shard.
- **Fulcio** — Sigstore's certificate authority. It issues short-lived signing certificates tied to
  an OIDC identity, such as a GitHub Actions workflow, so there are no long-lived signing keys to
  manage.
- **Full fine-tuning** — Updating every weight of a pretrained model; needs ~16 bytes per parameter
  with mixed precision and Adam.
- **Full-batch gradient descent** — Gradient descent that uses every training example for every
  step: an exact gradient but slow steps. Compare *SGD* and *mini-batch*.
- **Full-state checkpoint** — A checkpoint that holds everything needed to resume training exactly:
  model weights and buffers, optimizer state, scheduler state, step counters and history, random
  number generator state, and the gradient scaler for mixed precision. Weights alone only let you
  restart, not resume.
- **Fully connected layer** — See *Dense layer*.
- **Fused QKV projection** — Computing queries, keys and values with one linear layer three times as
  wide, then splitting the result. Mathematically the same as three layers, but faster on GPUs.

## G

- **Gate (LSTM / GRU)** — A vector of values between 0 and 1 (from a sigmoid) that multiplies
  information to control how much passes through. LSTMs have forget, input and output gates; GRUs
  have update and reset gates.
- **Gated model** — A Hub repository that requires accepting the licence (and sometimes approval)
  before you can download the weights.
- **Gateway API Inference Extension (GAIE)** — A Kubernetes SIG project that adds model-aware
  routing to Gateway API implementations through InferencePool and an endpoint picker.
- **GBNF grammar** — llama.cpp's grammar format (a form of Backus–Naur notation) that constrains
  generation token by token so the output matches a pattern or JSON schema.
- **GELU (Gaussian Error Linear Unit)** — A smooth activation function, x·Φ(x), where Φ is the
  normal distribution's cumulative probability. It behaves like a soft ReLU and is the default in
  GPT-2 and BERT.
- **Gemini Notebook (formerly NotebookLM)** — Google's AI research and study tool: you add sources
  (documents, web pages, videos) to a notebook and chat with an assistant that answers only from
  those sources, with clickable citations. It also generates Audio and Video Overviews, mind maps,
  flashcards, quizzes and reports. Google renamed NotebookLM to Gemini Notebook on 16 July 2026
  (notebook.google); the course often still calls it NotebookLM. Grounded doesn't mean correct, so
  check the citations.
- **GenAI semantic conventions** — OpenTelemetry's conventions for generative-AI telemetry (gen_ai.*
  attributes such as the operation, model and token usage). In Development status and now maintained
  in their own repository.
- **`genai_config.json`** — The ONNX Runtime GenAI config file describing the model, tokenizer and
  search defaults.
- **Generalisation gap** — See *Generalization gap*.
- **Generalization** — A model's ability to perform well on new data, not just the data it was
  trained on. It's the whole point of ML.
- **Generalization error** — A model's expected error on new data from the same process. You can't
  measure it exactly, only estimate it on held-out data. Compare *training error*.
- **Generalization gap** — The difference between generalization (validation) error and training
  error. A big gap signals overfitting.
- **Generation config (`generation_config.json`)** — The file in a Hugging Face model repository
  holding default decoding settings (temperature, top-p, stop tokens). `generate()` uses it unless
  you override the values, so check it before comparing models.
- **Generation effect** — Producing an answer or code yourself before seeing one makes it stick far
  better than reading a worked example. It's why labs say "write it yourself first", and why to use
  Copilot deliberately while learning.
- **Generation prompt** — The assistant-turn opener (e.g. <|im_start|>assistant\n) appended at
  inference with add_generation_prompt=True so the next token is the answer.
- **Generator (random number generator)** — An explicit NumPy random number generator object,
  created with `np.random.default_rng(seed)`. Pass it into functions instead of using global state;
  `rng.spawn(n)` gives independent streams.
- **GFLOP/s** — Billions of floating-point operations per second. See *FLOP / FLOP/s*.
- **ggml** — The C tensor library under llama.cpp. It handles tensor math, quantized kernels and the
  GGUF format.
- **ggml backend** — A pluggable compute implementation for ggml (CPU, CUDA, Metal, Vulkan, SYCL and
  others), chosen at build or run time.
- **ggml tensor order (`ne0`, `ne1`)** — ggml lists dimensions fastest-varying first, so the shapes
  in a GGUF appear reversed compared with PyTorch.
- **`GGML_NATIVE`** — A CMake option that compiles for the build machine's exact CPU features
  (`-march=native`). It's fast locally, but the binary may crash on older CPUs.
- **GGUF (GPT-Generated Unified Format)** — The single-file model format used by llama.cpp and
  Ollama. It packs weights (often quantized), tokenizer and metadata together for fast local
  inference.
- **`gh attestation verify`** — The GitHub CLI command that checks an artifact's attestations
  against an expected repository or workflow, confirming where and how it was built.
- **Ghost Attention (GAtt)** — A Llama 2 fine-tuning technique that adds a system instruction to the
  dialogue training data and masks the loss in a way that teaches the model to keep following it
  across many turns.
- **GIL (Global Interpreter Lock)** — CPython's lock that lets only one thread run Python bytecode
  at a time. Native libraries such as ONNX Runtime and NumPy release it during heavy computation, so
  threads can still help.
- **Gini impurity** — A decision tree's default impurity measure: 2p(1 − p) for a node with positive
  rate p. 0 for a pure node, 0.5 for 50/50; it's the probability that two random rows from the node
  disagree.
- **Git folder** — A Databricks workspace folder backed by a Git repository (formerly called Repos).
  Each user works in their own clone on their own branch.
- **Git LFS (Large File Storage)** — A Git extension that replaces large files with pointers and
  stores the content on an LFS server (on GitHub, metered against your plan). Simpler than DVC, but
  with no pipelines or experiments.
- **GitHub Codespaces** — GitHub's hosted development environments: your dev container running on a
  cloud VM, opened from a browser or VS Code.
- **GitHub Copilot** — GitHub's AI coding assistant (inline suggestions, chat and agents). While
  learning a new concept, use it as a tutor rather than an answer key, and verify everything it
  writes.
- **GitOps** — Managing deployments by committing the desired state (such as an image digest) to a
  Git repository that a controller like Argo CD or Flux continuously applies to the cluster. Git
  becomes the audit log and the rollback mechanism.
- **Global minimum / local minimum** — The global minimum is the lowest point of a function
  anywhere; a local minimum is lowest only in its neighbourhood (a mountain lake rather than the
  sea). For a convex loss they're the same.
- **`GLOBAL`/`STACK_GLOBAL`/`REDUCE` opcodes** — The pickle opcodes that import a callable and call
  it. Scanners look for these.
- **gloo** — A collective communications library from Meta that PyTorch uses as its CPU backend,
  handy for testing distributed code without GPUs.
- **Go template (Ollama `TEMPLATE`)** — Ollama writes chat templates in Go's `text/template` syntax,
  so a model's Jinja chat template has to be translated.
- **Golden dataset** — A curated, frozen and versioned set of examples with reviewed expected
  outputs (and rationales) used as the reference for an eval.
- **Golden set** — A small, hand-labelled set of questions with known relevant sources or answers,
  used as a fixed benchmark for a system.
- **Golden value** — A known correct number to test code against, such as the expected untrained
  loss or a hand-computed gradient. The ML equivalent of a fixed expected output in a unit test.
- **Goodhart's law** — "When a measure becomes a target, it ceases to be a good measure": optimising
  for a benchmark eventually stops improving the capability it was meant to measure.
- **Goodput** — Throughput counting only requests that met their SLOs (for example TTFT < 1 s and
  TPOT < 50 ms). It's what users actually experience.
- **GPT (Generative Pre-trained Transformer)** — A decoder-only transformer trained to predict the
  next token, then usually instruction-tuned. Also the name of OpenAI's model family.
- **GPTQ** — A post-training quantization method for LLMs that quantizes weights layer by layer,
  correcting for the error it introduces as it goes.
- **GPU (Graphics Processing Unit)** — A processor with thousands of simple cores, ideal for the
  massively parallel matrix math in ML.
- **GPU Feature Discovery (GFD)** — A component that labels nodes with GPU model, memory, MIG
  capability and driver details for scheduling.
- **GPU quota (quota)** — Per-subscription, per-region limits on how many vCPUs of each VM family,
  including GPU families, you may run. GPU quota often defaults to zero, so request increases well
  before you need them.
- **GPU-hours** — GPUs × hours, the practical unit for budgeting training and serving. Cost is
  GPU-hours × hourly price.
- **GQA (grouped-query attention)** — Groups of query heads share one key/value head; it shrinks the
  KV cache by the group factor with little quality loss.
- **`grad_fn`** — The attribute on a computed tensor that points to the operation that produced it,
  that is, its node in the computational graph. Leaf tensors have `grad_fn=None`.
- **`gradcheck`** — PyTorch's `torch.autograd.gradcheck`, which compares a function's autograd
  gradients with finite-difference estimates, in float64, and fails if they disagree.
- **Gradient** — The vector of partial derivatives of the loss with respect to every parameter. It
  points in the direction that increases the loss fastest, so training steps the other way.
- **Gradient accumulation** — Summing gradients over several micro-batches before one optimizer step
  to emulate a larger batch within limited memory.
- **Gradient boosting** — Building an ensemble of shallow decision trees one at a time, each fitted
  to the remaining errors of the ensemble so far. XGBoost, LightGBM and scikit-learn's
  `HistGradientBoostingClassifier` implement it.
- **Gradient checking** — Verifying a hand-written gradient by comparing it with a numerical
  derivative on a small example. If they disagree, the math or the code is wrong.
- **Gradient clipping** — Scaling gradients down when their norm exceeds a limit, to prevent
  unstable updates and loss spikes.
- **Gradient descent** — The core training algorithm: repeatedly nudge the parameters a small step
  (the learning rate) in the direction opposite to the gradient.
- **Gradient norm** — The overall size (L2 norm) of all gradients combined. Tracking it reveals
  vanishing or exploding gradients; gradient clipping caps it.
- **`GradScaler`** — PyTorch's automatic loss-scaling helper for FP16 training. It scales the loss,
  skips steps whose gradients contain inf or NaN, and adjusts the scale factor over time.
- **Graph node** — One operator call in an ONNX graph, with named input and output tensors
  connecting it to other nodes.
- **Graph optimization** — Rewriting a model's graph into an equivalent but faster one before
  running it, for example by removing redundant nodes, fusing operators and folding constants. ONNX
  Runtime does this automatically at several levels.
- **Graph partitioning** — How ONNX Runtime splits a model's graph between execution providers,
  giving each node to the first provider in the list that supports it. Many small partitions mean
  costly copies between devices.
- **Greedy decoding** — Always choosing the most likely next token: deterministic, but prone to
  repetition.
- **Greedy free generation** — Evaluating by letting the model generate freely with greedy decoding
  and parsing the text. It's closer to production than logit scoring, and it can fail on format.
- **Grid search** — Hyperparameter search that tries every combination of listed values
  (`GridSearchCV`). Simple, but its cost multiplies with each dimension.
- **Ground truth** — The correct label for an example, against which predictions are scored.
- **Grounded prompt** — A prompt that supplies numbered source passages and instructs the model to
  answer only from them and cite them.
- **groupby** — pandas' split-apply-combine operation: split rows by a key, aggregate each group
  (`df.groupby("runner_os")["failed"].mean()`), and combine the results. Always check the group
  sizes too.
- **Grouped metric** — A metric computed separately for each group of samples (for example by label
  or slice), such as Inspect's `grouped(accuracy(), "label")`.
- **GRPO (group relative policy optimization)** — A PPO variant that scores each sample against the
  average of a group of samples for the same prompt, so it doesn't need a separate value model.
- **GRU (gated recurrent unit)** — A simpler gated RNN than the LSTM, with update and reset gates
  and no separate cell state. Often similar in quality with fewer parameters.
- **Guard (retraining)** — A rule that blocks a proposed retrain, such as a minimum number of fresh
  labelled rows or a cooldown period, to prevent retrain storms. Triggers propose; guards block; a
  gate still decides whether the result ships.
- **Guard classifier** — A separate model that screens inputs or outputs for prompt injection or
  policy violations before or after the main model; it has its own detection and false-alarm rates.
- **Guardrail metric** — A metric an experiment must not harm (latency, cost, errors) even when it
  isn't the metric you're trying to improve.
- **GuideLLM** — An open-source benchmarking tool (from the vLLM project) that sweeps request rates
  against OpenAI-compatible servers and reports SLO-oriented metrics.

## H

- **Hallucination** — When a generative model produces fluent but false or unsupported content.
- **Hard negative** — A rejected example that is plausible and close to correct (for example the
  model's most likely wrong label), which teaches more than an obviously wrong one.
- **He (Kaiming) initialization** — Drawing initial weights with variance 2 / fan_in, the right
  scale for ReLU networks (ReLU zeroes half its inputs, so it needs twice Xavier's variance).
- **Head vs tail sampling** — Head sampling decides whether to keep a trace when it starts (cheap,
  but blind to the outcome). Tail sampling decides after the trace completes, so it can keep every
  error or slow request; the OpenTelemetry Collector can do this.
- **Healthy-but-wrong deploy** — A rollout where probes pass and latency is fine, but the model
  gives wrong answers. Only evals catch it.
- **HELM (Holistic Evaluation of Language Models)** — Stanford's evaluation framework that reports
  many metrics side by side (accuracy, calibration, robustness, bias, efficiency) across many
  scenarios.
- **Helpfulness and safety reward models** — Llama 2 trained two separate reward models, because
  maximizing helpfulness and maximizing safety conflict, and combined their scores during
  reinforcement learning.
- **Hessian (of the layer reconstruction loss)** — In GPTQ, the matrix of second derivatives (built
  from calibration activations) that tells you how much each weight's rounding error hurts the layer
  output. It's used to compensate errors on the weights not yet quantized.
- **Heuristic baseline** — A hand-written rule a platform engineer could write in an afternoon
  without ML, such as a risk score from change size and recent failures. A model must beat it to
  earn its keep.
- **Hidden layer** — Any layer between a network's input and its output. Its values aren't observed
  in the data; the network learns what to put there.
- **Hidden state (notebooks)** — Variables in a notebook kernel left over from cells run out of
  order, edited or deleted. Results that don't survive "Restart kernel and Run All" aren't results.
- **Hidden state (RNN)** — The vector an RNN carries from one time step to the next, summarizing the
  sequence so far. (Different from leftover notebook state; see *Hidden state (notebooks)*.)
- **HistGradientBoosting (HGB)** — scikit-learn's fast, histogram-based gradient boosting
  (`HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`), inspired by LightGBM. It
  bins each feature, handles missing values natively and supports early stopping.
- **Hit rate@k** — The share of questions with at least one relevant result in the top k.
- **HNSW (hierarchical navigable small world)** — A graph-based approximate-nearest-neighbour index:
  fast and high-recall, but memory-hungry and slow to build.
- **Holdout set** — Data deliberately kept out of training (and ideally out of tuning) to estimate
  real-world performance. The test set is the final holdout.
- **Host-device transfer** — Copying data between CPU memory (the host) and GPU memory (the device),
  usually over PCIe. It's slow compared with GPU compute, so keep data on the GPU and overlap
  transfers with work.
- **HPA scaling behavior (policies, stabilisation window)** — HPA settings that limit how fast
  replicas change and how long recommendations must persist before acting. They're important for
  slow-starting LLM pods.
- **Hugging Face Hub** — The main public registry for open models, datasets and demos. Think of it as
  a container registry plus GitHub for model weights.
- **Hugging Face Hub repository** — A Git-based repository on the Hub (model, dataset or Space) with
  versioned files, large files stored by Git LFS or Xet, and a model card. Each commit is a revision
  you can pin.
- **Hugging Face Jobs** — Hugging Face's pay-per-second service for running a script or container on
  its CPUs and GPUs with `hf jobs run`.
- **Human-in-the-loop** — A system design where the model handles confident cases and routes
  uncertain or high-stakes ones to a person for review.
- **Hybrid (linear) attention** — Architectures that replace softmax attention with linear attention
  in some layers. Linear attention keeps a fixed-size recurrent state instead of a growing KV cache,
  so long contexts get cheaper.
- **Hybrid search** — Combining sparse and dense results, typically with reciprocal rank fusion.
- **Hyperparameter** — A setting chosen *before* training rather than learned from data (learning
  rate, tree depth, regularization strength). Compare *parameter*.
- **Hyperparameter optimization (HPO)** — Systematically searching for good hyperparameters with
  grid search, random search or Bayesian methods (Optuna).

## I

- **I-quants** — llama.cpp's IQ-series quant types (for example IQ2_XS and IQ4_XS), which use
  lattice codebooks to reach very low bit rates. They need an imatrix to be usable.
- **i.i.d. (independent and identically distributed)** — The assumption that each example is drawn
  independently from the same distribution as the data the model will see in production. Random
  splits rely on it; time-ordered data and repeated runs of the same pull request break it.
- **IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)** — A PEFT method that
  learns per-channel scaling vectors for keys, values and MLP activations.
- **Identity matrix** — A square matrix with 1s on the diagonal and 0s elsewhere (`np.eye(n)`): the
  "do nothing" transformation, Ix = x.
- **IDF (inverse document frequency)** — A word's weight based on how rare it is across documents:
  rare words are more informative. Part of TF-IDF and BM25.
- **`ignore_eos`** — A request option that makes the server keep generating past the end-of-sequence
  token so benchmarks get a fixed output length.
- **Ill-conditioning** — A loss surface much steeper in some directions than others (a long, narrow
  valley), so no single learning rate suits every direction and gradient descent zigzags. Usually
  caused by unscaled features.
- **Image-text-to-text (multimodal) model** — A model that accepts images and text and produces
  text, such as a vision-language model. A Hugging Face Hub task tag.
- **Implicit feedback** — Feedback inferred from behaviour, such as a maintainer keeping or changing
  the bot's label.
- **Implicit reward (DPO)** — In DPO, β times the log-ratio of the policy and reference
  probabilities of a response; DPO trains this to be higher for chosen than rejected responses
  without a separate reward model.
- **Importance matrix (imatrix)** — Statistics from running calibration text through the model,
  recording which weight columns see large activations. The quantizer then spends precision where it
  matters.
- **Impurity** — How mixed the labels in a decision tree node are. A tree chooses the split that
  most reduces impurity, measured with Gini impurity or entropy.
- **Impurity-based importance (mean decrease in impurity, MDI)** — A tree model's built-in feature
  importance (`feature_importances_`): the total impurity reduction from splits on each feature,
  computed on training data. Free, but biased towards high-cardinality features; prefer permutation
  importance on validation data.
- **Imputation (impute)** — Filling in missing values (with the median, the most frequent value, a
  constant or a model) so algorithms that can't handle gaps can still use the row. Fit it on
  training data only, inside the pipeline, and consider a *missing indicator*, because missingness
  itself can be a signal.
- **In-flight batching** — TensorRT-LLM's name for continuous batching.
- **In-toto statement** — A standard signed-claim envelope: subjects (artifact digests), a predicate
  type and a predicate body.
- **Independence** — Two events are independent if knowing one tells you nothing about the other:
  P(A | B) = P(A). A feature that's independent of the label is useless to a model.
- **Index (pandas)** — The row labels of a pandas Series or DataFrame. Operations align on the
  index, which is powerful and occasionally surprising.
- **Inductive bias** — The assumptions an architecture builds in that make some solutions easier to
  learn than others, such as locality and weight sharing in CNNs or order in RNNs. Good bias means
  less data needed; wrong bias limits the model.
- **Inference** — Using a trained model to make predictions. It's the "runtime" of ML, as opposed to
  training, which is the "build".
- **Inference API** — The HTTP service that wraps a model: it validates requests, runs the model and
  returns predictions, with health endpoints for the orchestrator. The course builds one with
  FastAPI and ONNX Runtime.
- **Inference compute (2N per token)** — Generating one token takes about 2 FLOPs per parameter (one
  multiply and one add each), ignoring attention's extra cost at long context.
- **InferenceGraph** — A KServe resource that chains or routes between several InferenceServices:
  sequences, splits, ensembles or switches.
- **InferenceObjective** — A GAIE resource that attaches serving objectives, such as priority, to
  requests for a model on a pool.
- **InferencePool** — The GAIE resource (`inference.networking.k8s.io/v1`) that groups model-server
  pods behind an endpoint picker and can be used as an HTTPRoute backend.
- **InferenceService** — KServe's Kubernetes custom resource for deploying a model: you declare the
  model format and storage location (or a container), and KServe creates the deployment, autoscaling
  and routing.
- **Information gain** — The reduction in entropy achieved by a decision tree split.
- **Initial-loss check** — Comparing the loss of an untrained model with its known expected value,
  such as ln 2 ≈ 0.693 for binary cross-entropy with near-zero logits, or ln C for C classes. A big
  difference points to an initialization or loss bug.
- **Initialization (weights)** — Setting a network's starting weights, usually to small random
  values scaled by the number of inputs (such as 1/√n). Bad initialization can stall or blow up
  training.
- **Initializer (ONNX)** — A constant tensor stored inside an ONNX graph, typically a trained
  weight. Inputs come from the caller at run time; initializers ship with the model.
- **Inner loop (local path)** — The fast edit-run-test cycle on your own machine. Get the code
  working locally first; the shared workspace is where it gains governance, scale and scheduling.
- **Input example (MLflow)** — A small sample input saved with a model, so others (and serving tools)
  can see and test the expected request format.
- **Input layer** — The first stage of a network, which simply receives the feature vector. It has
  no weights of its own; its size is the number of features.
- **Input noise** — Adding small random (for example Gaussian) noise to the standardized input
  features during training only. A regularizer that tells the model nearby inputs should give
  similar outputs; the tabular counterpart of image data augmentation.
- **Input sanitisation (LLM)** — Removing content humans can't see, such as HTML comments and
  zero-width characters, from untrusted text before an LLM reads it.
- **Input validation** — Rejecting malformed or out-of-range requests with a clear error (HTTP 422)
  before they reach the model, instead of returning a confident nonsense prediction.
- **Inspect** — An open-source Python framework for LLM evals from the UK AI Security Institute,
  built from datasets, solvers and scorers, with detailed eval logs.
- **Inspect task** — In the Inspect framework, an evaluation defined as a dataset of samples, a
  solver (how to prompt the model) and a scorer, with attached metrics.
- **Instance group** — A Triton setting for how many copies of a model to run and on which devices,
  so requests can be processed in parallel.
- **Instruction tuning / SFT (Supervised Fine-Tuning)** — Fine-tuning a pretrained language model on
  (instruction, good response) pairs, so it follows instructions instead of just continuing text.
- **INT8 / INT4 (8/4-bit integer)** — Low-precision integer formats used in quantized models to cut
  memory and speed up inference.
- **Inter-labeller agreement** — How often human labellers agree with each other on the same
  examples (72.6% in InstructGPT's preference data). It sets a practical ceiling on how well any
  model can match "the" human judgement.
- **Inter-rater agreement** — How consistently different annotators give the same label to the same
  item; measures whether a labelling task is well defined.
- **Inter-token latency (ITL)** — Time between successive generated tokens; roughly the time of one
  decode step.
- **Interaction (interaction feature)** — An effect that appears only in a combination of features,
  such as "big change *and* no tests changed". Trees find interactions on their own; a linear model
  needs an explicit interaction feature column, such as `big_change_no_tests`.
- **Interconnect** — The links between GPUs and between nodes: NVLink inside a server, InfiniBand or
  Ethernet between servers. For multi-GPU work its bandwidth often limits speed more than the GPUs
  do.
- **Interference** — When one unit's treatment affects another unit's outcome, violating the
  independence an A/B test assumes.
- **Interleaving** — (1) In study: mixing topics in sessions instead of doing one in a block. It
  feels harder but improves your ability to pick the right tool. (2) In online evaluation: mixing
  two rankers' results into one list shown to the same user and seeing which model's items they
  choose. It needs far less traffic than an A/B test, for ranking tasks.
- **Intermediate representation (IR)** — A framework-neutral description of a computation, such as
  an ONNX graph, that tools can optimize and runtimes can execute. The ONNX IR version (file format)
  is separate from the opset version (operator meanings).
- **Internal fragmentation** — Unused space inside an allocated KV-cache region, such as the empty
  tail of a request's reservation.
- **Intra-op and inter-op threads** — ONNX Runtime's two thread-pool settings: intra-op threads
  parallelize work inside one operator (a big matrix multiply); inter-op threads run independent
  operators at the same time. Set them to fit the CPU limit of the container.
- **Invalid rate** — The fraction of generated outputs that cannot be parsed into an allowed answer.
- **Invariance** — An output that doesn't change when the input is transformed in a certain way (for
  example a classifier's label when an image shifts slightly). Pooling adds some translation
  invariance; data augmentation teaches others.
- **Invariance test** — A behavioural test that a change which shouldn't matter, such as renaming a
  repository, leaves the prediction (nearly) unchanged.
- **Inverse-square-root learning-rate schedule** — The original transformer's schedule: a linear
  warm-up, then decay proportional to 1/√step.
- **IO binding** — An ONNX Runtime feature that places inputs and outputs directly in device (GPU)
  memory, avoiding a copy to and from the CPU on every call.
- **Irreducible error** — Noise in the outcome that no model can remove, because the features don't
  contain the information. It sets the performance ceiling (about 0.71 ROC-AUC on the course
  dataset).
- **Irreducible loss** — The floor a scaling-law fit says loss approaches even with infinite model
  size and data, reflecting the inherent unpredictability of the text.
- **Iso-FLOP profile** — Loss plotted against model size at a fixed compute budget; its minimum
  gives the compute-optimal size.
- **Issue triage** — Assigning a type (bug, feature, docs, question), priority or owner to an
  incoming issue; the running fine-tuning task of Month 5.
- **IVF (inverted file index)** — Clusters vectors and searches only the nearest `nprobe` of the
  `nlist` clusters.
- **IVF-PQ (inverted file with product quantization)** — An approximate vector index that clusters
  vectors (IVF) and compresses each one into short codes (PQ), so billions of vectors fit in memory
  at some cost in recall.

## J

- **Jaccard similarity** — |A ∩ B| / |A ∪ B| for two sets; 1 for identical sets, 0 for disjoint
  ones.
- **Jailbreak** — A prompt that gets a model to produce content its safety policy forbids, for
  example through role-play or obfuscation.
- **Jensen–Shannon distance** — A symmetric, bounded (0 to 1 with base-2 logarithms) measure of how
  different two distributions are, derived from KL divergence. Common for categorical drift.
- **Job summary (GitHub Actions)** — Markdown appended to the file at `$GITHUB_STEP_SUMMARY`,
  rendered on the workflow run page. The course writes the eval gate table there.
- **Jobs compute** — A Databricks cluster created for one job run and terminated when it finishes.
  Cheaper than all-purpose compute and the right choice for scheduled training.
- **Join key** — The field that links two records, such as a `request_id` that matches a
  prediction-log row to its eventual label.
- **JSON Schema** — A standard vocabulary for describing the shape of JSON documents (types,
  required fields, enums); used to validate outputs and define tools.
- **Jupyter notebook** — An interactive document mixing code cells, output and prose. Great for
  exploration; risky for production because of hidden state and out-of-order execution.
- **Jupytext / percent format** — Plain `.py` files with `# %%` cell markers that VS Code and
  Jupyter can run as notebooks. You get notebook interactivity with clean Git diffs.

## K

- **k-fold cross-validation** — See *cross-validation*.
- **k-nearest neighbours (kNN, k-NN)** — A classifier that predicts a new example's outcome by a
  vote among the k most similar stored examples. There's no training step: the "model" is the stored
  data plus a distance function, so feature scaling matters a lot.
- **k-quants** — The family of GGUF quantization schemes (`Q4_K_M`, `Q5_K_S`, `Q6_K`…) that quantize
  weights in blocks with per-block scales, mixing precisions across tensors.
- **KAITO (AI toolchain operator)** — A Kubernetes operator (an AKS add-on) that provisions GPU
  nodes and deploys models from presets with a Workspace resource.
- **Kappa paradox** — High raw agreement with low or negative kappa, which happens when one label
  dominates and chance agreement is already high.
- **KEDA** — Kubernetes Event-driven Autoscaling. It scales workloads on external signals, such as
  Prometheus queries, through the HPA and can scale to zero.
- **Keep rate** — The share of the bot's labels that maintainers leave unchanged. An
  implicit-feedback metric for the triage bot.
- **Kernel (GPU)** — A function that runs on the GPU across thousands of threads in parallel. Every
  PyTorch operation launches one or more kernels; fusing them reduces launch and memory overhead.
  (Not the same as a Jupyter kernel or a convolution kernel.)
- **Kernel (Jupyter)** — The separate process that executes a notebook's code and keeps variables in
  memory between cells. Restarting it clears hidden state. (Not the same as a GPU kernel.)
- **Kernel spec** — A small JSON file that tells Jupyter front ends how to start a kernel: which
  Python executable to run with `-m ipykernel_launcher`. It's how VS Code finds your project's
  environment.
- **Keyless signing** — Signing with a short-lived certificate tied to an OIDC (OpenID Connect)
  identity, such as a GitHub Actions workflow, instead of a long-lived private key.
- **Kitfile** — The YAML manifest describing what goes into a ModelKit.
- **KitOps ModelKit** — A CNCF sandbox project's OCI packaging for a model, datasets, code and docs,
  described by a Kitfile and handled with the `kit` CLI.
- **KL (Kullback–Leibler) penalty** — A term that keeps the tuned model's token probabilities close
  to a reference model's, to limit reward hacking and drift.
- **KL divergence (Kullback–Leibler divergence)** — How much one probability distribution differs
  from a reference one: the expected extra information (in nats or bits) needed when you use the
  wrong distribution. Not symmetric and not a true distance. It appears in drift detection, in
  cross-entropy and as a penalty in RLHF and DPO.
- **KL divergence (quantization metric)** — How far a quantized model's next-token distribution
  moves from the original's, averaged over tokens. It's more sensitive than perplexity alone.
- **Knative mode (KServe)** — KServe's deployment mode built on Knative Serving, formerly called
  Serverless. It adds request-based autoscaling, scale-to-zero, revisions and the
  `canaryTrafficPercent` field.
- **Knowledge gap vs behaviour gap** — Whether a model lacks facts (usually fix with RAG) or lacks a
  skill, format or style (usually fix with prompting or fine-tuning).
- **Knowledge injection** — Adding new facts to a model. Retrieval does this reliably at query time;
  fine-tuning is better at teaching style and format than at adding facts reliably.
- **Known-bad candidate** — A deliberately broken model (or set of replies) fed to a release gate to
  prove it blocks what it should. A gate that never fails can't be distinguished from a broken one.
- **Krippendorff's alpha** — A chance-corrected agreement statistic that handles any number of
  raters, missing ratings and several data types.
- **KS test (Kolmogorov–Smirnov test)** — A statistical test of whether two samples of a numeric
  variable come from the same distribution, based on the largest gap between their cumulative
  distributions. With large samples, tiny harmless shifts become "significant".
- **KServe** — A Kubernetes-native model-serving platform: InferenceService CRDs, autoscaling
  (including scale-to-zero), canaries and support for many model servers (including vLLM).
- **KTO / IPO / ORPO** — DPO variants: KTO learns from single thumbs-up/down labels, IPO uses a
  squared loss that resists overfitting, and ORPO folds the preference term into SFT with no
  reference model.
- **Kubernetes image volume** — A volume type that mounts an OCI image or artifact read-only into a
  pod without running it. It's GA in Kubernetes 1.36.
- **KV block** — In PagedAttention, a fixed-size chunk of KV cache (for example 16 tokens), the unit
  of allocation, like a memory page.
- **KV cache (key-value cache)** — During LLM generation, the stored attention keys and values for
  all previous tokens, so each new token doesn't recompute them. It often dominates GPU memory at
  serving time.
- **KV-cache memory formula** — KV-cache bytes = 2 (keys and values) × layers × KV heads × head
  dimension × sequence length × batch size × bytes per element. For Llama 3 8B in BF16 that's 128
  KiB per token.
- **KV-cache usage (metric)** — The share of KV-cache capacity in use, for example vLLM's
  `vllm:kv_cache_usage_perc`. Close to 100% means preemptions are coming.

## L

- **L1 norm (Manhattan length)** — The sum of a vector's absolute values, like walking city blocks.
- **L1 regularization (lasso)** — A penalty on the sum of absolute weights. Its sharp corner at zero
  pushes many weights to exactly zero, so it also selects features. Called lasso for linear
  regression.
- **L2 norm (Euclidean length)** — The straight-line length of a vector: the square root of the sum
  of its squared entries.
- **L2 regularization (ridge)** — A penalty on the sum of squared weights. It shrinks all weights
  smoothly towards zero (rarely to exactly zero) and shares weight between correlated features.
  Called ridge for linear regression; scikit-learn's `LogisticRegression` applies it by default.
- **Label (target)** — The correct answer you're trying to predict, written `y`; in the course
  dataset, `failed`. "Label" and "target" mean the same thing.
- **Label drift (prior probability shift)** — A change in the distribution of the true labels, such
  as a higher failure rate. It shifts a model's calibration and the best threshold.
- **Label noise** — Training labels that are wrong; it caps achievable accuracy and is surfaced by
  error analysis.
- **Label smoothing** — Training against slightly softened targets (for example 0.9 for the right
  token, the rest spread out) to discourage overconfidence.
- **Label-consistency filter** — A filter that rejects a synthetic example when an independent judge
  (classifier or model) disagrees with its intended label.
- **Label-free monitoring** — Watching signals that need no ground truth, such as score
  distribution, flag rate and input drift, because real labels often arrive days or weeks late.
- **Lakehouse** — A data architecture that adds data-warehouse features (transactions, schemas,
  governance) to cheap open-format files in a data lake, typically Delta or Iceberg tables on object
  storage. Databricks is built around it.
- **Language model (LM)** — A model that assigns probabilities to sequences of tokens, usually by
  predicting the next token given the previous ones. Large language models are the same idea at
  scale.
- **Language-model head (LM head)** — The final linear layer that maps each position's hidden vector
  to one logit per vocabulary token. Often shares its weights with the input embedding.
- **Larger runner** — A GitHub-hosted Actions runner with more CPU, more RAM or a GPU, available on
  paid plans and selected by its `runs-on` label. Suits medium training jobs of up to about an hour.
- **Lasso** — See *L1 regularization*.
- **Latency / throughput** — Latency: how long one request takes. Throughput: how many requests (or
  tokens) per second the system handles. Batching usually raises throughput and latency together.
- **Law of large numbers (LLN)** — As a sample grows, its average converges to the true expected
  value. It gets there slowly, so early estimates are wild.
- **Layer normalization (LayerNorm)** — Rescaling each example's activations inside a layer to zero
  mean and unit variance. It stabilizes training of deep networks, especially transformers.
- **Lazy evaluation** — Building up a plan of transformations without running them until an action
  (write, count, collect) needs a result, so the engine can optimize the whole plan. Similar to
  `terraform plan` before `apply`.
- **Lazy loading (zero-copy loading)** — Reading only the tensors you need, when you need them,
  often through memory-mapping, instead of loading a whole multi-gigabyte file into memory first.
  safetensors supports it because every tensor's offset is in the header.
- **Lazy validation** — Collecting every validation failure in one pass (`validate(df, lazy=True)`
  in pandera) instead of stopping at the first, so one CI run reports everything wrong.
- **Leaf tensor** — A tensor you created directly (such as a parameter) rather than one computed
  from other tracked tensors. After `backward()`, only leaf tensors with `requires_grad=True` get
  their `.grad` filled in.
- **Learned positional embedding** — A trainable vector for each position, added to the token
  embedding (as in GPT-2). It can't represent positions beyond the maximum length it was trained
  with.
- **Learning curve** — A plot of training and validation scores as the training set grows. It tells
  you whether more data would help.
- **Learning journal** — The course habit of a short written entry per session in `ml-lab/journal/`:
  an own-words explanation (the Feynman check), what you learned, the infra analogy and where it
  breaks, open questions, key numbers and a review schedule.
- **Learning plan** — A dated plan for the next 12 months: goals per quarter, projects, resources
  and how progress will be checked.
- **Learning rate (shrinkage)** — The step size of gradient descent (written η, eta). Too small and
  training crawls; too large and it oscillates or diverges. Usually the single most important
  hyperparameter. In gradient boosting, the learning rate (also called shrinkage) is the small
  weight each new tree's prediction gets when it's added to the ensemble.
- **Learning-rate range test** — A short run that raises the learning rate exponentially each step
  while recording the loss, then picks a learning rate somewhat below where the loss stops falling.
  A cheap way to find a sensible starting value.
- **Learning-rate schedule** — A rule for changing the learning rate during training, such as
  warm-up then cosine decay. Large steps early make fast progress; small steps late settle into a
  good minimum.
- **Lethal trifecta** — Simon Willison's term for an agent with access to private data, exposure to
  untrusted content and a way to communicate externally: a combination that prompt injection can
  turn into data theft.
- **Lexical support** — A cheap faithfulness check: the share of an answer's content words that
  appear in the retrieved context (the course uses a 0.7 threshold). Fast and transparent, but it
  misses paraphrase.
- **Lifespan handler** — FastAPI's start-up and shutdown hook; the place to load models once before
  serving.
- **Lift** — A group's rate divided by the overall rate. Lift 1.48 means "48% more likely to fail
  than an average run".
- **`LightningDataModule`** — A PyTorch Lightning class that packages data preparation and the
  train, validation and test `DataLoader`s, so data handling is reusable and separate from the
  model.
- **`LightningModule`** — A PyTorch Lightning class holding a model plus its `training_step`,
  `validation_step` and `configure_optimizers`. The loop itself lives in the `Trainer`.
- **Likelihood** — How probable the observed data is under a model with given parameters. Training
  often means finding parameters that maximize it.
- **`--limit`** — The lm-evaluation-harness option that evaluates only the first N examples (or a
  fraction) of each task. Good for smoke tests; never report a limited score as the real one.
- **Lineage** — The traceable chain from a served prediction back to its registry version, the run
  that produced it, the Git commit, the params and the exact data version. It answers "which data
  and code made this model?"
- **Linear layer** — See *Dense layer*.
- **Linear probe** — A simple linear classifier trained on frozen features from a pretrained model;
  a cheap baseline that shows how much the model already knows.
- **Linear regression** — A model that predicts a number as a weighted sum of features plus an
  intercept, fitted by minimizing mean squared error with the normal equation or gradient descent.
- **Linear scaling rule** — When you multiply the batch size by k, multiply the learning rate by k
  as well, with a warm-up (Goyal et al., 2017). It holds only up to the critical batch size.
- **Linear transformation** — What a matrix does to vectors: grid lines stay straight, parallel and
  evenly spaced, and the origin stays put. The matrix's columns show where the basis vectors land.
- **Little's law** — Average number in a system = arrival rate × average time in the system (L =
  λW). It sizes concurrency: 200 requests per second at 50 ms each means about 10 in flight.
- **Llama community licence** — Meta's custom licence for Llama models. It allows broad use but adds
  conditions, such as an acceptable-use policy, attribution and a threshold on monthly active users
  above which you need a separate licence. Not an open-source licence in the OSI sense.
- **Llama Guard** — Meta's family of LLM-based safety classifiers that label prompts and responses
  as safe or unsafe against a hazard taxonomy.
- **`llama-bench`** — The llama.cpp benchmark that reports prompt-processing (pp) and
  text-generation (tg) tokens per second.
- **`llama-imatrix`** — The llama.cpp tool that runs calibration text through a model and writes an
  importance matrix.
- **`llama-perplexity`** — The llama.cpp tool that computes perplexity over a text file and, with
  saved base logits, the KL divergence between a quantized model and the original.
- **`llama-quantize`** — The llama.cpp tool that rewrites a GGUF into another quant type, optionally
  using an imatrix.
- **`llama-server`** — llama.cpp's HTTP server. It offers an OpenAI-compatible API, slots,
  continuous batching, grammars and a Prometheus `/metrics` endpoint.
- **llama.cpp** — A C/C++ inference engine for LLMs, optimized for CPUs, Apple Silicon and consumer
  GPUs. It defines the GGUF format and provides `llama-server`, an OpenAI-compatible HTTP server.
- **LLM (Large Language Model)** — A very large transformer trained on huge text corpora to predict
  the next token, typically then tuned to follow instructions.
- **LLM-as-a-judge** — Using a strong LLM, with a rubric, to grade another model's outputs. It's
  scalable but has known biases (position, verbosity, self-preference), so validate it against human
  labels.
- **llm-d** — A Kubernetes-native distributed inference stack (vLLM plus GAIE) with intelligent
  routing, disaggregated prefill/decode and KV-cache management.
- **llm-d Router** — llm-d's request router built on the GAIE endpoint picker, with
  prefix-cache-aware and load-aware scoring.
- **LLM.int8()** — The bitsandbytes 8-bit method (Dettmers et al., 2022). It quantizes most of a
  matrix multiply to INT8, but keeps the outlier feature dimensions in FP16.
- **LLMInferenceService** — KServe's custom resource for LLM serving with llm-d-style features such
  as routing, disaggregation and multi-node deployment.
- **lm-evaluation-harness** — EleutherAI's open-source framework for running standard and custom LLM
  benchmarks from YAML task configs against many model backends.
- **LMArena** — A public leaderboard (formerly Chatbot Arena) that ranks chat models by
  crowd-sourced pairwise votes fitted with a Bradley–Terry model.
- **Load report (missing and unexpected keys)** — The list `transformers` prints when weights don't
  match the model class: unexpected keys are ignored; missing keys are freshly (randomly)
  initialized, such as a new classification head that still needs training.
- **Load test** — Sending realistic, increasing traffic to a service to measure throughput and
  latency percentiles and find where it saturates. Tools include Locust, k6 and hey.
- **Load-balancing (auxiliary) loss** — An extra training loss that rewards spreading tokens evenly
  across experts, preventing router collapse.
- **Local derivative** — The derivative of one operation's output with respect to its own immediate
  inputs (for example, ∂(a·b)/∂a = b). Backpropagation multiplies it by the upstream gradient.
- **Local minimum** — See *Global minimum / local minimum*.
- **Locality** — The assumption, built into CNNs, that nearby inputs (neighbouring pixels) are most
  related, so each unit looks only at a small neighbourhood.
- **Lockfile** — A file that pins the exact version and hash of every transitive dependency, such as
  `uv.lock`, so every install is identical. uv's lockfile is universal (one file for Linux, macOS
  and Windows). The single most important reproducibility tool.
- **Log loss** — See *Binary cross-entropy*.
- **Log transform** — Replacing a value with its logarithm, typically `np.log1p(x)` = log(1 + x) so
  zeros are safe. It compresses long right tails so effects become per doubling, which helps linear
  models; trees don't need it.
- **Log-normal distribution** — A distribution whose logarithm is normal: a long right tail with
  many small values and a few huge ones. File sizes, latencies and code-change sizes are roughly
  log-normal.
- **Log-odds** — See *Logit*.
- **Log-uniform sampling** — Sampling a hyperparameter uniformly on a logarithmic scale, so 1e-5 to
  1e-4 gets as many trials as 1e-2 to 1e-1. The right choice for scale-like values such as learning
  rate and weight decay.
- **Logged model (MLflow)** — In MLflow 3, a first-class model object (ID `m-<hex>`, URI
  `models:/m-...`) created by `mlflow.<flavor>.log_model(...)`. It's linked to the run that created
  it and can carry its own metrics. Before MLflow 3, a model was just a folder inside a run's
  artifacts.
- **Logger (training)** — In PyTorch Lightning, the component that sends metrics and hyperparameters
  to a tracker such as MLflow, TensorBoard or a CSV file.
- **Logistic regression** — A linear model for classification: it computes a weighted sum of
  features (the log-odds) and squashes it through a sigmoid into a probability. A strong,
  interpretable baseline. In scikit-learn 1.10 its regularization strength is `alpha` (bigger means
  stronger; L2 by default, `alpha=0.0` for none); older code uses `C = 1/alpha`, which still works
  but is deprecated.
- **Logit (log-odds)** — The raw, unbounded score a model outputs before a sigmoid or softmax turns
  it into a probability. For a binary model it equals the log-odds, log(p / (1 − p)). For LLMs,
  there's one logit per vocabulary token.
- **Logit scoring** — Classifying by comparing the model's scores for each label's tokens instead of
  parsing free text. It's deterministic and always gives a valid label.
- **loglikelihood / generate_until** — The two main lm-evaluation-harness request types: score the
  probability of given continuations (multiple choice), or generate text until a stop sequence and
  then score it.
- **Long-context prompting** — Putting whole documents into a model's context window instead of
  retrieving chunks. Simple, but costly per request and quality can drop for information in the
  middle.
- **Longest-prefix-match scheduling** — Running the waiting requests with the most cached prefix
  first, which raises cache hit rates.
- **LoRA (Low-Rank Adaptation)** — A fine-tuning method that freezes the original weights and
  learns small low-rank matrices added to them. It trains well under 1% of the parameters and
  produces tiny adapter files.
- **LoRA affinity** — Routing a request to a replica that already has its LoRA adapter loaded.
- **LoRA alpha (scaling)** — A constant α; the LoRA update is multiplied by α/r so changing r needs
  less re-tuning of the learning rate.
- **LoRA resolver** — A vLLM plugin that loads an unknown adapter name on demand from a configured
  source (for example a filesystem or Hugging Face).
- **Loss curve** — A plot of training and validation loss against steps or epochs. Its shape
  diagnoses problems: a widening gap means overfitting, a flat line means no learning, spikes mean
  instability.
- **Loss function** — The number training tries to minimize: a measure of how wrong the model's
  predictions are on the training data (MSE, cross-entropy…).
- **Loss mask (loss masking, assistant-only loss, completion-only loss)** — Setting label positions
  to -100 so cross-entropy is computed only on the tokens the model should learn to produce (the
  assistant answer), not on the prompt. Without it, the model also learns to imitate the user turns.
- **Loss scaling** — Multiplying the loss by a large factor before the backward pass in FP16
  training so small gradients don't underflow to zero, then dividing the gradients back before the
  optimizer step. BF16 has enough range not to need it.
- **Loss spike** — A sudden jump in training loss, often from a bad batch or instability at a high
  learning rate. Usually it recovers; if not, roll back to a checkpoint and lower the learning rate
  or skip the data.
- **Lost in the middle** — LLMs use information at the start and end of a long context better than
  information in the middle.
- **LSH (Locality-Sensitive Hashing)** — Bucketing signatures (e.g. MinHash bands) so similar items
  collide with high probability, avoiding all-pairs comparison.
- **LSTM (long short-term memory)** — An RNN with a separate cell state and gates that decide what
  to forget, add and output. Its additive cell updates let information and gradients survive over
  many more steps than a plain RNN.
- **Luhn checksum** — A simple check digit algorithm that all payment card numbers satisfy, used to
  tell real card numbers from random digit runs.

## M

- **MAC (multiply-accumulate)** — One multiplication added into a running sum, the basic unit of
  convolution and matrix-multiply cost. One MAC is about two FLOPs.
- **Machine epsilon** — The gap between 1.0 and the next representable number in a format. It
  measures relative precision: 2⁻²³ for FP32, 2⁻¹⁰ for FP16 and 2⁻⁷ for BF16.
- **Machine learning (ML)** — Building software whose behavior is learned from data (examples)
  instead of written as explicit rules.
- **Machine unlearning** — Removing the influence of specific training data from a trained model
  without retraining from scratch. Still an open research problem, which is one reason to keep
  sensitive data in retrieval rather than in weights.
- **Macro-F1** — The unweighted mean of per-class F1 scores, so rare classes count as much as common
  ones.
- **MAE / MSE / RMSE (Mean Absolute Error / Mean Squared Error / Root Mean Squared Error)** —
  Regression metrics: the average absolute error, the average squared error, and the square root of
  MSE (back in the original units).
- **Magic command** — A notebook cell prefix such as `%md`, `%sql`, `%pip` or `%run` that switches
  the cell's language or runs a special action.
- **Majority-class baseline** — The baseline that always predicts the most common class ("this run
  will pass"). 77.8% accurate on the course dataset and useless for ranking, which shows why
  accuracy alone is a poor yardstick.
- **Managed GPU node pool (AKS)** — An AKS GPU node pool where AKS installs and manages the GPU
  driver and device plugin (the default for supported VM sizes). You can opt out with `--gpu-driver
  none` to use the GPU Operator instead.
- **Managed MLflow** — Databricks' hosted MLflow: tracking in the workspace, Unity Catalog as the
  model registry, and permissions, lineage and audit on models as catalog objects.
- **Managed table** — A Unity Catalog table whose storage location and lifecycle Databricks manages;
  dropping it deletes the data.
- **Managed training job** — A cloud service that provisions GPUs, runs your training script and
  tears down, billing only for the run (Azure ML command jobs, Hugging Face Jobs, Databricks AI
  Runtime).
- **Manifest (`manifest.json`)** — A machine-readable file in the release bundle recording the
  model's exact input and output contract, versions, build environment and headline metrics.
- **Markov assumption** — Assuming the next item depends only on a fixed number of recent items, not
  the whole history. A bigram model assumes it depends only on the previous token.
- **Marlin kernels** — Fast mixed-precision GPU kernels for 4-bit and 8-bit weights with FP16 or
  BF16 activations, used by vLLM for GPTQ and AWQ models.
- **Masked language modelling (MLM)** — The encoder pretraining objective: hide some tokens and
  predict them using context on both sides.
- **Master weights** — An fp32 copy of the parameters kept by the optimizer during mixed-precision
  training so small updates are not lost to rounding.
- **`MatMulNBits`** — The ONNX Runtime operator for matrix multiplies with block-quantized (for
  example 4-bit) weights.
- **matplotlib** — Python's low-level plotting library: figures, axes, lines and bars. seaborn
  builds on it.
- **Matrix** — A rectangular grid of numbers with m rows and n columns (shape m × n). It's both a
  table of data and a function that transforms vectors; a neural network layer is one.
- **Matrix multiplication (matmul)** — Combining two matrices by taking dot products of rows and
  columns. Shapes must line up: (m × n) @ (n × p) gives (m × p), and order matters (AB ≠ BA in
  general). Neural networks are mostly matmuls, which is why GPUs matter.
- **Matryoshka embeddings** — Embeddings trained so a prefix of the vector (for example the first
  256 of 768 dimensions) still works, trading quality for storage.
- **MAUVE** — A metric that compares the distribution of model-generated text with human text using
  embeddings, capturing both quality and diversity in one number.
- **Max pooling** — Downsampling a feature map by keeping only the largest value in each small
  window (for example 2×2). It shrinks the data and adds a little tolerance to small shifts.
- **`max_new_tokens`** — The maximum number of tokens to generate in one call, not counting the
  prompt. A hard cap on cost and latency.
- **Maximum likelihood estimation (MLE)** — Choosing the parameters that make the observed data most
  probable. Many standard losses (MSE, log loss) fall out of MLE.
- **McNemar's test** — A paired test for two classifiers on the same items that looks only at items
  where they disagree; the right test for "is model B better than model A on this eval?".
- **Mean pooling** — Turning a sequence of token embeddings into one text embedding by averaging
  them (ignoring padding). The usual pooling for sentence-embedding models.
- **Measurement noise (benchmarking)** — Run-to-run variation in speed measurements from caches, CPU
  frequency and background load. Repeat runs and report the spread.
- **Medallion architecture (bronze / silver / gold)** — Organizing lakehouse tables in layers:
  bronze holds raw data as ingested, silver holds cleaned and validated data, gold holds aggregates
  and features ready for analytics or training.
- **Media type** — The type string on each manifest, config or layer descriptor that tells clients
  how to interpret the bytes.
- **Median pruner** — An Optuna pruner that stops a trial when its intermediate score is worse than
  the median of earlier trials at the same step.
- **Medusa heads** — Extra prediction heads trained on the target model that each guess a token
  further ahead, verified with tree attention.
- **Membership inference** — Testing whether a specific text was in a model's training data, for
  example with Min-K% Prob. Used to probe contamination and privacy leaks; prone to false positives
  on common text.
- **Memory mapping (`mmap`)** — Mapping a file into a process's address space so pages load lazily
  from the page cache. It lets llama.cpp start quickly and share one model between processes.
- **Memory-bandwidth-bound decode** — At small batch sizes, decode speed is roughly memory bandwidth
  divided by model size in bytes. That's why smaller quantized files generate faster.
- **Memory-bound / compute-bound (memory-bandwidth bound)** — Limited by how fast data can be read
  from memory (LLM decode at small batch sizes) or by how fast the hardware can compute (prefill,
  training). Large decode batches reuse each weight read across many sequences, so they move from
  memory-bound towards compute-bound.
- **`MERGE`** — SQL's upsert: insert, update or delete rows in a target table depending on whether
  they match rows in a source. Delta supports it transactionally.
- **Merge queue** — A GitHub feature that tests pull requests in the order they'll be merged,
  combined with the changes ahead of them, before merging.
- **Merge rank (BPE)** — The order in which a BPE tokenizer learned its merges. When encoding, the
  tokenizer repeatedly applies the earliest-learned (lowest-rank) merge that matches. See *BPE*.
- **merge_and_unload** — The peft method that adds a LoRA adapter's BA update into the base weights
  and returns a plain model with no adapter overhead at inference time.
- **Merged adapter** — A model whose weights already include the adapter update W + (α/r)BA, so
  inference needs no extra computation.
- **mergekit** — An open-source toolkit that merges model checkpoints with linear, SLERP, TIES, DARE
  and other methods from a YAML config.
- **Meta device** — A PyTorch device that records tensor shapes and types but allocates no memory,
  so you can build a huge model instantly to count parameters or plan sharding.
- **Meta-evaluation** — Evaluating the evaluation: checking that the eval and its gate catch models
  known to be bad, and pass models known to be fine.
- **Metadata filtering** — Restricting vector search to documents matching attributes (tenant, date,
  access rights); doing it efficiently is a key vector-database feature.
- **Metadata key–value pairs (GGUF)** — Typed key–value entries in a GGUF header that describe the
  model: architecture, context length, tokenizer, chat template and quantization type.
- **Metal** — Apple's GPU API. It's llama.cpp's GPU backend on macOS.
- **Metric** — A number that scores model quality (AUC, F1, RMSE, latency). Choose metrics that
  match the real decision the model supports.
- **Metrics file (DVC)** — A small JSON or YAML file of numbers (such as `metrics.json`) declared as
  a stage's metrics, so DVC can show and diff them across commits.
- **MFT (minimum functionality test)** — A behavioural test of simple cases the model must get
  right, like a unit test for one capability.
- **MFU (model FLOPs utilisation)** — The useful model FLOP/s achieved divided by the hardware's
  peak; 30–50% is typical for well-tuned training.
- **Microscaling (MXFP4, NVFP4)** — Block formats where a small group of low-bit values shares one
  scale factor. MXFP4 (the OCP standard) uses 32 values per E8M0 power-of-two scale. NVFP4 (NVIDIA)
  uses 16 values per FP8 scale plus a per-tensor scale.
- **MIG (Multi-Instance GPU)** — An NVIDIA feature that partitions one physical GPU into several
  isolated GPU instances. Useful for packing small inference workloads.
- **MIG profile (`1g.10gb`)** — A Multi-Instance GPU slice definition, here 1 compute slice and 10
  GB of memory, giving a hardware-isolated partition on A100, H100 and newer GPUs.
- **MIG strategy (single, mixed)** — How the device plugin exposes MIG slices. "Single" exposes them
  as `nvidia.com/gpu`; "mixed" exposes typed resources such as `nvidia.com/mig-1g.10gb`.
- **Migration strength (α)** — SmoothQuant's knob for how much difficulty moves from activations to
  weights. α ≈ 0.5 is the usual default.
- **Min-K% Prob** — A contamination test that averages the log-probabilities of a text's least
  likely K% of tokens; seen-in-training text has fewer very surprising tokens.
- **Min-p sampling** — Keeps only tokens whose probability is at least p times the top token's
  probability, so the cut-off adapts to the model's confidence.
- **Mind map (Gemini Notebook)** — An interactive map of a notebook's main topics and how they
  connect, generated by Gemini Notebook. Use it to check your mental model of the week.
- **MinHash** — A sketch that estimates Jaccard similarity: the chance two sets share the minimum
  hash value equals their Jaccard similarity; many hash functions give a fixed-size signature.
- **Mini-batch** — A random subset of training examples (say 32–1,024) used for one gradient update.
  Mini-batch gradient descent is the standard everywhere, and people often call it SGD.
- **Minimum detectable effect (MDE)** — The smallest true difference an experiment of a given size
  can reliably detect, usually at 80% power. If the effect you care about is smaller, you need more
  data.
- **Misaligned labels** — A pipeline bug where labels are no longer matched to the right rows (for
  example after shuffling or sorting only one of them). The model trains without error but learns
  nothing useful.
- **Misalignment** — When a model's behaviour doesn't match what its users or developers intend:
  unhelpful, untruthful or harmful outputs, even if it scores well on its training objective.
- **Miss (gate)** — A gate letting through a candidate that really is worse. The trade-off with
  false alarms is set by the margin and the eval set's size.
- **Missing indicator** — An extra 0/1 column marking where a value was missing before imputation
  (`SimpleImputer(add_indicator=True)`), so the model can learn "missing" as its own signal.
- **MIT licence** — A very short permissive open-source licence: do almost anything, provided the
  copyright notice is kept.
- **Mixed precision** — Training or inference that uses lower-precision formats (FP16/BF16) for most
  math while keeping sensitive parts in FP32. Faster and uses less memory.
- **Mixed-precision decomposition** — Splitting one matrix multiply into a low-precision part and a
  high-precision part (for example the outlier columns) and adding the results.
- **ML Test Score** — A rubric from Google (Breck et al., 2017) of 28 tests across data, model,
  infrastructure and monitoring for scoring an ML system's production readiness.
- **ML testing pyramid** — The layers of tests for an ML project: fast unit tests on feature and
  metric code, data validation tests, then slower model quality tests (the eval gate), plus
  behavioural and slice tests.
- **ML-BOM (CycloneDX)** — A machine-learning bill of materials in CycloneDX format, listing models,
  datasets and their provenance.
- **MLA (multi-head latent attention)** — DeepSeek's attention variant that caches a compressed
  latent vector instead of full keys and values, cutting KV-cache memory.
- **MLflow** — An open-source platform for the ML lifecycle, originally from Databricks and now
  hosted by the Linux Foundation: experiment tracking, a standard model format, a model registry
  with aliases, serving, and GenAI evaluation and tracing. MLflow 3 made models first-class *logged
  models* instead of folders inside a run.
- **MLflow callback (`report_to="mlflow"`)** — The Hugging Face `Trainer` integration that logs
  parameters and metrics to MLflow automatically during training. Start your own run first so its
  logs land there.
- **MLflow Model** — MLflow's standard on-disk model format: a directory with the weights, an
  `MLmodel` file, flavors, a signature, an input example and the captured environment
  (`requirements.txt`, `python_env.yaml`). Like a container image for a model.
- **`MLmodel` file** — The YAML file at the root of an MLflow Model describing its flavors,
  signature, input example, environment and (for skops) trusted types.
- **MLOps** — The practices and tooling for reliably building, deploying, monitoring and retraining
  ML models in production. DevOps plus data and model versioning, evals and drift monitoring.
- **MLP (Multilayer Perceptron)** — The basic neural network: stacked fully connected (dense) layers
  with non-linear activations.
- **MLX** — Apple's array framework for Apple Silicon. `mlx-lm` runs and fine-tunes LLMs natively on
  Macs.
- **Mock model** — A fake model that returns a canned reply, used to smoke-test eval code quickly in
  CI without downloading weights or spending money.
- **Model** — The learned function that maps inputs to outputs. Practically, an *architecture* (the
  code or graph) plus *weights* (the learned numbers).
- **Model alias** — See *Alias (MLflow)*.
- **Model as data (model image)** — Treating the model as a separate, versioned artifact mounted
  into a generic server, rather than baking it into application code or images.
- **Model backend (lm-eval)** — The adapter that lets lm-evaluation-harness run tasks on a given
  engine (`hf`, `vllm` or an OpenAI-compatible API). Chat-completion APIs can't return prompt
  log-probabilities, so they only run generation tasks.
- **Model builder** — ONNX Runtime GenAI's tool that exports a Hugging Face model to an optimized
  ONNX model plus config, optionally as INT4.
- **Model capacity** — How flexible a model is: polynomial degree, tree depth, number of features,
  weakness of regularization. More capacity keeps lowering training error but eventually raises
  validation error.
- **Model card** — Documentation shipped with a model: intended use, training data, evals (including
  per-slice results), limitations and ethical considerations.
- **Model card metadata (YAML front matter)** — The YAML block at the top of a Hugging Face
  `README.md` (license, language, base model, datasets, metrics). The Hub reads it to tag, filter
  and link models.
- **Model collapse** — Degradation in quality and diversity when models are trained repeatedly on
  their own or other models' generated outputs.
- **Model composition (ONNX)** — Joining two ONNX graphs, such as a preprocessing graph and a model
  graph, into one (`onnx.compose`), so the artifact takes raw columns and returns a probability.
- **Model governance** — The policies, records and approvals around a model: who owns it, what it's
  for, how it was tested, what risks are known and who signed off. The audit trail regulators and
  reviewers ask for.
- **Model head** — The task-specific final layer(s) on top of a base network, such as an LM head, a
  classification head or a regression head. Swapping heads reuses the same body for different tasks.
- **Model image** — A container image (or OCI artifact) whose only job is to carry model files.
- **Model lifecycle** — The stages of a production model: problem framing, data, training,
  evaluation, packaging, serving, monitoring and retraining. Like the software development
  lifecycle, but with data as a first-class input and silent degradation as a failure mode.
- **Model registry** — A versioned catalog of trained models: registered models, immutable numbered
  versions, metadata, lineage and movable aliases (MLflow 3 deprecates the older fixed stages). Like
  a container registry, but for models.
- **Model repository (Triton)** — The directory layout a model server loads from: one folder per
  model, numbered version subfolders and a configuration file.
- **Model server** — A ready-made service that loads models and exposes them over a standard API,
  with batching, versioning and metrics, so you don't write the web layer yourself. Examples:
  Triton, MLServer, BentoML, TorchServe, vLLM.
- **Model signature (MLflow)** — The declared schema of a model's inputs and outputs (column names
  and types), used to validate requests at serving time.
- **Model soup** — Averaging the weights of several models fine-tuned from the same start; often
  better than any single one.
- **Model stage (MLflow, deprecated)** — Older MLflow's fixed lifecycle labels for model versions
  (`Staging`, `Production`, `Archived`). Deprecated in MLflow 3 in favour of aliases.
- **Model state** — Everything training keeps per parameter: weights, gradients and optimizer state.
  With Adam and mixed precision it's about 16 bytes per parameter, so a 7-billion-parameter model
  needs roughly 112 GB before any activations.
- **Model version** — One immutable, numbered entry (1, 2, 3…) under a registered model, pointing at
  one logged model and its run. Like an image digest.
- **Modelcar** — KServe's pattern of shipping model files in an OCI image that a sidecar shares with
  the server container (using `oci://` storage URIs). The image needs a shell, so use a base such as
  busybox rather than scratch.
- **`ModelCheckpoint` / `EarlyStopping` / `LearningRateMonitor`** — Built-in PyTorch Lightning
  callbacks that save the best checkpoints by a monitored metric, stop training when it stops
  improving, and log the learning rate each step.
- **Modelfile** — Ollama's build file: `FROM` a GGUF, plus `TEMPLATE`, `PARAMETER` and `SYSTEM`
  lines, similar to a Dockerfile for a model.
- **modelscan** — Protect AI's scanner for unsafe code in model files across formats (pickle, H5,
  SavedModel).
- **modules_to_save (peft)** — peft setting listing modules (such as a new classification head) that
  are fully trained and saved alongside the LoRA weights.
- **MoE (Mixture of Experts)** — A model architecture where each token is routed to only a few of
  many "expert" sub-networks. You get a large total parameter count with lower compute per token.
- **Momentum** — An optimizer technique that keeps a running average of past gradients and steps
  along it, damping zigzags and speeding progress along shallow directions.
- **Monitoring (model)** — Watching a deployed model's inputs, outputs, latency and (when labels
  arrive) quality over time, to catch drift and regressions.
- **MPS (Multi-Process Service)** — NVIDIA's service that lets processes share a GPU concurrently,
  with optional limits on compute share and memory.
- **MQA (multi-query attention)** — The extreme form of GQA: all query heads share a single
  key/value head.
- **MRR (mean reciprocal rank)** — The average of 1/(rank of the first relevant result); it rewards
  putting a good result first.
- **MTEB (Massive Text Embedding Benchmark)** — The standard leaderboard for embedding models across
  retrieval, clustering, classification and other tasks.
- **Multi-class classification** — Choosing one of more than two classes. Next-token prediction is
  multi-class classification with one class per vocabulary entry.
- **Multi-head attention (MHA)** — Running several attention operations in parallel on slices of the
  model dimension and concatenating the results, so different heads can track different
  relationships.
- **Multi-LoRA serving** — Serving many LoRA adapters on one shared base model and choosing the
  adapter per request.
- **Multi-token prediction (MTP)** — Models trained to predict several future tokens at once (for
  example DeepSeek-V3). The extra heads can serve as built-in drafters.
- **Multi-window alert** — An SLO alert that fires only when the burn rate is high over both a long
  window and a short one, so it catches real incidents quickly and stops soon after they end.
- **Multiple comparisons (multiple testing)** — Running many statistical tests at once (one per
  feature or slice) raises the chance that at least one is a false alarm even when nothing changed.
  Corrections such as Bonferroni, or tracking the expected number of false alarms, compensate.
- **Multiple-choice log-likelihood scoring** — Evaluating a multiple-choice question by computing
  the model's probability of each answer option given the question, and picking the most likely,
  instead of parsing generated text.
- **Must-pass check** — A floor a candidate must meet regardless of how it compares with the
  baseline, such as 100% of outputs free of personal data.
- **Mutation testing** — Deliberately introducing bugs into code (or a pipeline) and checking that
  the tests catch them. Tests that let mutants survive are too weak.

## N

- **n-dimensional array (ndarray)** — NumPy's core data structure: a typed block of memory plus a
  shape and strides. Every number in ML ends up in one; a PyTorch tensor is the same idea with GPU
  support and autograd.
- **N-gram / prompt-lookup speculation** — Drafting tokens by copying text that already appears in
  the prompt or the output so far. It needs no draft model and works well for editing and
  retrieval-augmented generation.
- **n-gram model** — A language model that predicts the next token from only the previous n−1 tokens
  by counting; a bigram uses one token of context.
- **n-gram overlap** — The fraction of an eval item's word n-grams that also occur in the training
  corpus; a cheap contamination signal.
- **Naive server (baseline)** — A minimal one-request-at-a-time server around `model.generate`, used
  to show what a real serving engine adds.
- **NaN (Not a Number)** — The floating-point marker for missing or undefined values. It exists only
  for float types, so one missing value turns an integer column into float64. A training loss of
  `NaN` usually means divergence.
- **Nats and bits** — Units for cross-entropy and information. Nats use the natural logarithm
  (PyTorch's default), bits use log base 2; 1 nat ≈ 1.443 bits.
- **NCCL (NVIDIA Collective Communications Library) / RCCL** — The libraries that implement
  collective operations such as all-reduce efficiently across GPUs, over NVLink, PCIe or InfiniBand.
  RCCL is AMD's ROCm equivalent. PyTorch's GPU process groups use them.
- **nDCG (normalised discounted cumulative gain)** — A ranking score that credits graded relevance
  with a log-discount by position, normalised by the ideal ordering.
- **Near-duplicate** — Two documents that are almost but not exactly identical (e.g. Jaccard
  similarity of shingles >= 0.7).
- **Negative log-likelihood (NLL)** — The training loss for language models: minus the log of the
  probability the model gave the correct next token, averaged over tokens; equal to cross-entropy.
- **NER (named-entity recognition)** — Finding and classifying names of people, organisations,
  places and similar entities in text; used to detect PII that patterns can't match.
- **Nested cross-validation** — Cross-validation inside cross-validation: an inner loop tunes
  hyperparameters and an outer loop scores the whole tune-then-fit procedure on folds the inner loop
  never saw. An honest but expensive estimate of how optimistic tuning was.
- **Nested run (parent / child)** — An MLflow run created inside another, for example one child run
  per hyperparameter trial under a parent run for the whole search, so related runs group together
  in the UI.
- **Neural network** — A model made of layers of simple units, each computing a weighted sum of its
  inputs followed by a non-linear activation, trained by gradient descent and backpropagation.
- **Neuron (unit)** — One output of a layer: a weighted sum of the inputs plus a bias, usually
  followed by an activation function. A layer with 16 outputs has 16 neurons.
- **Next-token prediction** — The training task of language models: given the tokens so far, output
  a probability for every possible next token. Scored with cross-entropy against the actual next
  token.
- **NF4 (4-bit NormalFloat)** — QLoRA's 4-bit data type whose 16 levels are quantiles of a normal
  distribution, so normally distributed weights use each level about equally.
- **NLI (natural language inference)** — Classifying whether a premise entails, contradicts or is
  neutral toward a hypothesis; used to check whether sources support answer sentences.
- **`nlist` / `nprobe`** — The two IVF (inverted file) index settings in Faiss: `nlist` is how many
  clusters the vectors are divided into; `nprobe` is how many of them each query searches. More
  probes means better recall and slower queries.
- **`nn.Module`** — PyTorch's base class for layers and models. It registers parameters and
  sub-modules, defines `forward()`, and provides `parameters()`, `state_dict()`, `to(device)` and
  `train()`/`eval()`.
- **`nn.Parameter`** — A tensor wrapper that marks a value as trainable. Assigning one to an
  `nn.Module` attribute registers it, so the optimizer and `state_dict` include it automatically.
- **`no_grad` / `inference_mode`** — PyTorch context managers that stop autograd recording, saving
  memory and time during evaluation and serving. `inference_mode` is stricter and slightly faster:
  tensors made inside it can't be used in training later.
- **Noise floor** — The size of score changes you see when nothing has changed: from sampling,
  nondeterminism or a small eval set. A gate tighter than the noise floor fails at random.
- **Non-embedding parameters** — A model's parameters excluding the embedding (and tied output)
  tables. Scaling-law papers count these, because embeddings add memory but little compute.
- **Non-inferiority margin** — The largest drop in a metric you'll accept for a candidate that's
  cheaper or simpler. The test asks whether the confidence interval's lower bound stays above minus
  the margin (for example −0.005 AUC).
- **Non-inferiority test** — A check that a challenger is "not meaningfully worse" than the champion
  on every metric, within a tolerance, rather than proof that it's better. Fits routine retrains.
  Compare a superiority check ("better by at least X").
- **Nondeterminism (LLM inference)** — Getting different outputs for the same input and settings.
  Even at temperature 0, batch size, kernels and hardware change floating-point results enough to
  flip close calls.
- **Norm** — A measure of a vector's length. The L2 (Euclidean) and L1 (Manhattan) norms matter most
  in ML.
- **Normal (Gaussian) distribution** — The bell curve, defined by its mean μ and standard deviation
  σ: about 68% of values fall within μ ± σ and 95% within μ ± 1.96σ.
- **Normal equation** — The closed-form solution for linear regression's weights, w = (AᵀA)⁻¹Aᵀy.
  Exact for small problems, but impractical for huge ones and unavailable for losses like log loss,
  which is why gradient descent is the general method.
- **Normalization / standardization (features)** — Rescaling features to comparable ranges.
  Standardization (z-scoring) subtracts each column's mean and divides by its standard deviation,
  giving mean 0 and standard deviation 1. Distances, penalties and gradient descent behave much
  better afterwards. Fit the statistics on training data only.
- **Normalizer (tokenizer)** — The first stage of a Hugging Face tokenizer pipeline, which cleans
  text before splitting, for example Unicode normalization (NFKC) or lowercasing. Two tokenizers
  that disagree often differ here.
- **Notebook (Databricks)** — A browser-based notebook of Python, SQL, Scala or Markdown cells.
  Stored in source format, it's a plain `.py` file that diffs cleanly in Git. See *Jupyter
  notebook*.
- **NotebookLM** — See *Gemini Notebook*.
- **Numerical derivative (finite differences)** — Estimating a derivative by nudging an input and
  re-evaluating the function, as in the central difference. It needs no math but costs two
  evaluations per parameter, so it's used for gradient checking, not training.
- **NVIDIA Container Toolkit** — The runtime hooks that expose NVIDIA GPUs and driver libraries
  inside containers.
- **NVIDIA Dynamo** — NVIDIA's open-source distributed inference framework. It coordinates engines
  such as vLLM, SGLang and TensorRT-LLM with disaggregated serving, KV-aware routing and KV-cache
  offload.
- **NVIDIA GPU Operator** — A Kubernetes operator that installs and manages the GPU software stack:
  driver, toolkit, device plugin, GFD, DCGM exporter and the MIG manager.

## O

- **Observability** — Being able to answer new questions about a running system from its outputs
  (metrics, logs, traces) without shipping new code. For ML it adds prediction logs and data and
  quality signals.
- **OCI artifact** — Any content stored in an OCI registry using an image manifest with a custom
  `artifactType`, such as a model, chart or signature, not just container images.
- **OCI labels** — The standard `org.opencontainers.image.*` annotations (title, version, revision,
  source, licenses) on an image, which registries and scanners read to answer "what is this and
  where did it come from?".
- **OCI referrer** — See "Referrer (`subject`, referrers API)". Here it's used to attach signatures
  and eval attestations to the model image.
- **`oci+native://` / `oci+fetch://`** — KServe storage-URI schemes for model images.
  `oci+native://` mounts the image as a Kubernetes image volume; `oci+fetch://` has the storage
  initializer pull and extract the image's layers, which suits runtimes without image-volume
  support.
- **Offline evaluation** — Measuring a model on stored, labelled data before it meets users. Cheap
  and repeatable, but blind to how users react to the model.
- **OIDC (OpenID Connect) federation (workload identity federation)** — Letting a GitHub Actions job
  exchange its short-lived identity token for cloud or platform credentials (for example through a
  federated credential in Microsoft Entra ID, or a Databricks federation policy), so CI can reach
  tracking servers, data stores and workspaces without stored secrets.
- **Olive** — Microsoft's model-optimization toolchain that chains conversion, quantization and
  tuning steps for ONNX Runtime targets.
- **Ollama** — A developer-friendly tool for downloading and running LLMs locally (built on
  llama.cpp), with a simple CLI, a Modelfile format and a local HTTP API.
- **On-policy distillation (GKD)** — Distillation where the student generates its own outputs and
  the teacher scores them, avoiding the mismatch between training on teacher text and generating
  your own.
- **One-cycle schedule** — A schedule that ramps the learning rate up to a high peak and then down
  to well below the start within a single run (Leslie Smith). It often trains faster than a constant
  rate.
- **One-hot encoding** — Turning a categorical feature into one 0/1 column per category
  (`runner_os=windows` → `[0, 1, 0]`).
- **Online evaluation** — Measuring a model in production: tracing requests, collecting feedback and
  audits, and comparing versions on live traffic.
- **Online inference** — Serving predictions on request, synchronously, with a latency budget,
  typically behind an HTTP or gRPC API.
- **ONNX (Open Neural Network Exchange)** — An open, framework-neutral file format that describes a
  model as a computation graph of standard operators, so it can run outside the framework that
  trained it.
- **ONNX Runtime** — Microsoft's high-performance inference engine for ONNX models, with pluggable
  execution providers for different hardware.
- **ONNX Runtime GenAI** — The generation loop, KV-cache management and sampling layer on top of
  ONNX Runtime for running LLMs, including on CPU and DirectML.
- **OOM (Out Of Memory)** — The error when a process (often on a GPU) tries to allocate more memory
  than is available.
- **OOV (out-of-vocabulary)** — An input unit not in the vocabulary. Word-level tokenizers map it to
  an unknown token and lose information; byte-level BPE never has OOV because any text breaks down
  into bytes.
- **Open coding** — Writing a short free-text description of what went wrong for each failure,
  before deciding on categories.
- **Open Inference Protocol (KServe v2 protocol)** — A standard REST and gRPC API for model servers
  (`/v2/models/{name}/infer`, plus health and metadata endpoints), implemented by Triton, MLServer
  and KServe, so clients don't depend on one server.
- **Open LLM Leaderboard** — Hugging Face's public ranking of open models on a fixed benchmark
  suite, retired in March 2025 after evaluating more than 13,000 models. A lesson in how
  leaderboards get gamed and saturated.
- **Open weights vs open source** — Open weights means the trained parameters can be downloaded
  under some licence; open source (per OSI) also implies permissive terms and, for a full
  definition, training code and data information.
- **Open-loop load** — Requests arriving on a schedule (for example Poisson at a set rate) whatever
  the server's response time, like real traffic. It exposes queueing collapse.
- **OpenAI-compatible API** — An HTTP API that copies OpenAI's `/v1/chat/completions` and
  `/v1/completions` request and response shapes, so the standard `openai` client works against
  self-hosted servers.
- **OpenSSF model signing (model-signing)** — The OpenSSF library and CLI (`model_signing`) that
  sign a whole model directory as a manifest of file hashes using Sigstore, keys or certificates.
- **OpenTelemetry (OTel)** — The open standard and tooling for traces, metrics and logs, used across
  languages and vendors.
- **OpenTelemetry Collector (collector)** — A service that receives, processes (filters, redacts,
  samples) and forwards telemetry to one or more backends.
- **Operating point** — The chosen decision threshold together with the precision, recall and flag
  rate it produces.
- **Operational fit** — The non-performance factors in choosing an engine: hardware support, API,
  observability, upgrade cadence and team skills.
- **Operator (ONNX)** — One kind of computation step in an ONNX graph, such as `MatMul`, `Relu` or
  `Gemm`, with a precise definition for each opset version.
- **Operator fusion (kernel fusion)** — Combining several operations, such as a matrix multiply,
  bias add and activation, into one kernel, so intermediate results stay in fast memory and fewer
  kernels launch.
- **Opset (ONNX operator set)** — The versioned set of operators an ONNX model may use. Exporter and
  runtime must agree on the opset version.
- **Opset domain** — A namespace of ONNX operators: `ai.onnx` (the default) for neural-network
  operators and `ai.onnx.ml` for classic ML ones such as tree ensembles and one-hot encoding. Each
  domain has its own version number.
- **Optimistic bias** — The upward bias in any score you used to make a choice: the best of several
  noisy validation scores overstates the winner's real performance. It's why you score the test set
  only once.
- **Optimization** — Finding the parameter values that minimize (or maximize) a function. Training
  is optimization of the loss.
- **Optimizer** — The algorithm that updates weights from gradients (SGD, Adam, AdamW).
- **Optimizer state** — The extra values an optimizer keeps per parameter between steps: one
  momentum buffer for SGD with momentum, two moment estimates for Adam. It must be saved in
  checkpoints, and for Adam it's twice the size of the weights in FP32.
- **Optuna (study, trial, sampler, pruner)** — An open-source hyperparameter optimization library. A
  *study* is one optimization; each *trial* evaluates one set of values; the *sampler* chooses the
  values; the *pruner* stops unpromising trials early.
- **ORAS (OCI Registry As Storage)** — A CLI and libraries for pushing and pulling arbitrary files
  as OCI artifacts.
- **Ordinal encoding** — Replacing each category with an integer. Fine for tree models and genuinely
  ordered categories; for linear models it invents an order and spacing that don't exist.
- **Orthogonal** — At right angles: two vectors whose dot product is exactly zero share nothing.
- **OTLP (OpenTelemetry Protocol)** — The wire protocol for sending traces, metrics and logs to a
  collector or backend, over gRPC or HTTP.
- **Out-of-fold (OOF) predictions** — Predictions for each training row from a model trained on the
  *other* cross-validation folds (`cross_val_predict`), so they're honest. Used for error analysis
  and leak-free encodings.
- **Out-of-scope use** — A use a model wasn't designed or evaluated for, listed explicitly in its
  model card, such as judging engineers with a build-failure predictor.
- **Outlier** — A value much larger in magnitude than its neighbours. In LLMs, a few activation
  channels are systematically huge, which breaks naive 8-bit activation quantization.
- **Output (outs, DVC)** — A file a DVC stage produces, cached by DVC like a file added with `dvc
  add`.
- **Output filter (lm-eval)** — A post-processing step in lm-evaluation-harness that extracts the
  answer from generated text, for example with a regular expression, before scoring.
- **Output layer** — The last layer of a network, which produces the prediction: one logit for
  binary classification, one per class for multi-class, or one number for regression.
- **Output projection** — The linear layer after attention that mixes the concatenated heads back
  into the model dimension before the residual addition.
- **Output-token throughput** — Generated tokens per second across all requests, the usual headline
  number for a serving engine.
- **Over-optimization (over-optimisation)** — Pushing a model too hard against a reward model or
  preference signal, so the proxy score keeps rising while real quality falls. A form of reward
  hacking.
- **Over-training (over-training for inference)** — Training a model on many more tokens than
  compute-optimal. Training costs more, but the smaller model is cheaper to serve for its whole
  life, which is why Llama-class models are trained on trillions of tokens.
- **Overfit one batch (overfit-one-batch test)** — A sanity test: train on a single small batch
  until the loss is near zero. If the model can't memorise a handful of examples, there's a bug in
  the model, loss or training loop.
- **Overfitting** — When a model memorizes the training data, noise included, and does worse on new
  data. Training score high, validation score noticeably lower.
- **Overlapping slices** — Evaluation slices that share most of their rows (for example "repository
  X" and "language Y" when X is the only repository in Y). They aren't independent findings and
  should be counted once.
- **Override** — (1) A command-line change to one configuration value for a single run, such as
  `model.hidden=64`. (2) A recorded human decision to ship despite a blocked release gate, with a
  named owner and a reason.
- **OWASP Top 10 for LLM Applications** — The Open Worldwide Application Security Project's list of
  the most critical security risks for LLM applications; prompt injection is LLM01.

## P

- **Packaging gate** — A release check that the packaged artifact (for example the quantized GGUF)
  still meets the eval thresholds the trained model passed.
- **Padding** — Adding a border, usually of zeros, around an input so a convolution can cover the
  edges and the output keeps a chosen size.
- **Padding mask** — A mask that stops attention from looking at padding tokens added to make
  sequences in a batch the same length.
- **Paged optimizer** — An optimizer whose state lives in NVIDIA unified memory and is paged between
  GPU and CPU RAM to survive memory spikes.
- **PagedAttention** — vLLM's technique for storing the KV cache in fixed-size pages (like virtual
  memory pages), which nearly eliminates memory fragmentation and allows much larger batches.
- **Paired bootstrap** — Comparing two models by resampling the *same* evaluation rows for both and
  computing the difference in a metric each time. Much tighter than comparing two separate
  intervals; if the 95% interval of the difference contains 0, the data can't tell the models apart.
- **Paired comparison** — Comparing two models item by item on the same eval set, so per-item
  difficulty cancels out. Much more sensitive than comparing two independent accuracies.
- **pandas** — The standard Python library for tabular data, built around the DataFrame and the
  Series. The course uses pandas 3, with a dedicated string dtype and Copy-on-Write by default.
- **pandera** — A Python library for validating DataFrames (pandas, Polars and others) against
  declared schemas with column and table checks.
- **Parameter (MLflow)** — An input you chose for a run (`alpha=100.0`, `model=logreg`), logged once
  per run and stored as a string. Not the same as a model's learned parameters.
- **Parameter (model)** — A number the model learns during training (a weight or bias). "7B model"
  means about 7 billion parameters. Compare *hyperparameter*.
- **Parameter count** — The total number of trainable numbers (weights and biases) in a model. For a
  dense layer it's inputs × outputs + outputs; it drives memory, compute and, loosely, capacity.
- **Parametric loss fit** — Fitting a formula such as L(N, D) = E + A/N^α + B/D^β to many training
  runs, then using it to predict loss and choose the best size for a compute budget (Chinchilla's
  third approach).
- **Params (DVC)** — Specific keys in `params.yaml` (hyperparameters, thresholds, split fractions)
  that a DVC stage declares; changing one reruns only the stages that use it.
- **Parent–child retrieval** — Searching over small chunks for precision but returning their larger
  parent section to the model for context.
- **Pareto front** — The set of options where you can't improve one metric (such as accuracy)
  without making another (such as latency) worse. Choosing among them is a business decision, not a
  statistical one.
- **Parity check** — Confirming that two eval tools or code paths give the same score on the same
  items and settings before trusting either.
- **Parity test** — A test that two implementations give the same outputs on the same inputs within
  a tolerance: the original model vs its ONNX export, the quantized vs the float model, or two
  inference code paths (where greedy outputs must match). The regression test for any conversion.
- **Parquet** — An open, compressed, columnar file format for tables that stores its own schema. The
  storage layer under Delta Lake and most data lakes.
- **Partial derivative** — The derivative with respect to one input while holding the others fixed.
  The gradient is the vector of all of them.
- **Partial fine-tuning** — Unfreezing and training only the top layers of a pretrained model plus a
  new head, leaving the lower layers frozen. A middle ground between feature extraction and full
  fine-tuning.
- **Patience** — In early stopping, how many evaluations in a row without improvement to wait before
  stopping. Too low stops on noise; too high wastes compute.
- **Pearson correlation coefficient** — How well two variables fit a straight line: +1 perfectly
  increasing, −1 perfectly decreasing, 0 no linear relationship. Correlation isn't causation, and a
  value near 0 can hide a curved relationship.
- **Peeking** — Checking an A/B test repeatedly and stopping when it looks significant. It inflates
  the false-positive rate well above the nominal 5%.
- **Peer-to-peer image distribution** — Sharing image layers between nodes (for example with Spegel,
  Dragonfly or AKS artifact streaming) so that 100 nodes don't all pull 20 GB from the registry.
- **PEFT (Parameter-Efficient Fine-Tuning)** — Fine-tuning methods (LoRA, adapters, prompt tuning)
  that train only a small number of new parameters. Also the name of Hugging Face's library for them.
- **PEFT model package** — An MLflow transformers-flavour model that stores only the adapter weights
  plus a pinned reference to the base model.
- **Per-channel quantization** — One scale per output row or channel of a weight matrix. It isolates
  rows with large values from the rest.
- **Per-group (block-wise) quantization** — One scale per small contiguous group of weights (for
  example 32 or 128). It's the standard for 4-bit LLM weights because it limits how far an outlier's
  damage spreads.
- **Per-question report** — A gate output listing each evaluation question with its retrieved
  sources, answer and scores, so a failure can be traced to specific questions instead of one
  average.
- **Per-sample log** — An eval output that records each item's prompt, raw response, extracted
  answer and score, so you can read failures instead of only the average.
- **Per-tensor quantization** — One scale (and zero-point) for a whole tensor. It's cheap to store,
  but one outlier coarsens every value.
- **Percent agreement** — The share of items on which two raters give the same label. Easy to read,
  but inflated by chance agreement when one class dominates; Cohen's kappa corrects for that.
- **Percent format** — See *Jupytext / percent format*.
- **Permissive licence** — An open licence (for example MIT, Apache-2.0) that allows reuse,
  including commercial, with minimal conditions such as attribution.
- **Permutation equivariance** — Attention without position information treats its input as a set:
  shuffle the tokens and the outputs shuffle the same way. That's why transformers need positional
  information.
- **Permutation importance** — Measuring a feature's importance by shuffling its values and seeing
  how much the model's score drops.
- **Perplexity** — A language-model metric: the exponential of the average cross-entropy per token.
  Roughly, "how many tokens the model is confused between". Lower is better.
- **Perplexity ratio** — A quantized model's perplexity divided by the original's. Values close to
  1.0 mean little damage.
- **Persona-driven generation** — Prompting a generator to write as many different simulated users
  to increase the diversity of synthetic data.
- **petaFLOP/s-day** — A unit of compute: one quadrillion (10¹⁵) operations per second sustained for
  a day, about 8.64 × 10¹⁹ FLOPs.
- **pgvector** — A PostgreSQL extension that adds a vector column type and
  approximate-nearest-neighbour indexes.
- **Pickle** — Python's native object serialization format. Loading a pickle can execute arbitrary
  code, so never load untrusted pickled models. Prefer skops (MLflow 3's default for scikit-learn),
  safetensors or ONNX.
- **Pickle scanner** — A tool that inspects a pickle file's list of imports and opcodes for
  dangerous calls (such as `os.system`) without running it. Useful as a first screen, but it can't
  prove a file is safe; prefer formats that hold no code.
- **picklescan** — A pickle scanner that lists the globals a pickle imports and flags dangerous
  ones. Hugging Face uses it.
- **PII (personally identifiable information)** — Information that identifies a person, such as
  names, email addresses, phone numbers, government IDs and card numbers.
- **Pinned memory** — Page-locked CPU memory that the GPU can copy from directly, which makes
  transfers faster and allows them to run asynchronously (`pin_memory=True` in a `DataLoader`,
  `non_blocking=True` on `.to()`).
- **Pipeline (Hugging Face `transformers`)** — The `pipeline("text-generation", model=...)` helper
  that bundles tokenization, the chat template, generation and decoding behind one call. Good for
  demos; call the model and tokenizer directly when you need control or measurement. (Not a
  scikit-learn or DVC pipeline.)
- **Pipeline (scikit-learn)** — An object that chains preprocessing steps and a model into one
  estimator, so the exact same transformations run in training and inference. Fitting it fits each
  step on training data only, which prevents preprocessing leakage, and the fitted pipeline is one
  deployable artifact.
- **Pipeline bubble** — Idle time in pipeline parallelism while the stages fill at the start of a
  batch and drain at the end. Splitting the batch into more micro-batches shrinks it.
- **Pipeline parallelism** — Placing different layers on different GPUs and streaming micro-batches
  through them like an assembly line.
- **Pipeline stage (DVC)** — One step of a DVC pipeline (such as `prepare`, `train` or `evaluate`)
  with a command, dependencies, params, outputs and metrics.
- **Pod Security Standards** — Kubernetes' built-in pod security levels (Privileged, Baseline,
  Restricted), enforced per namespace by the Pod Security Admission controller. Restricted requires
  non-root, no privilege escalation and dropped capabilities.
- **Point-in-time correctness** — Giving each training example only the feature values that existed
  at the moment its prediction would have been made, with nothing computed later. Violating it is
  temporal leakage; feature stores provide "as-of" joins to enforce it.
- **Pointwise / pairwise / reference-guided judging** — Three LLM-as-a-judge set-ups: score one
  output on its own against a rubric; pick the better of two outputs; or compare an output with a
  reference answer.
- **Poisson arrivals** — Random arrivals with exponentially distributed gaps at a given average
  rate. It's the standard model for independent users.
- **Policy (reinforcement learning)** — The model being trained to choose actions; in RLHF, the
  language model whose responses are scored by the reward model and updated by PPO, kept close to a
  frozen reference model. (Not an access or autoscaling policy.)
- **Position / verbosity / self-preference bias** — LLM-judge biases: favouring the first option,
  longer answers, or text written by its own model family.
- **Position bias** — An LLM judge's tendency to prefer the response in a particular slot (often the
  first) regardless of content; detected by swapping the order.
- **Positional encoding** — Information about token order added to a transformer, which otherwise
  treats its input as an unordered set; variants are sinusoidal, learned, RoPE and ALiBi.
- **Positive class** — The class you're trying to detect (here "failed"), coded 1. "Positive"
  doesn't mean good, just as a positive medical test is bad news.
- **Post-deploy eval gate** — Running a small labelled eval against the live endpoint after a
  rollout, and rolling back automatically if it fails.
- **Post-processing mitigation** — Reducing unfairness after training by adjusting decisions, for
  example group-specific thresholds, without retraining. Simple, but it needs the sensitive
  attribute at decision time, which may be restricted.
- **Post-training** — Everything after pretraining that turns a base model into an assistant:
  supervised fine-tuning, preference tuning (RLHF or DPO) and safety training.
- **Post-training quantization (PTQ)** — Quantizing an already-trained model, optionally using a
  little calibration data, with no further training. GPTQ, AWQ and llama.cpp's k-quants are all PTQ.
- **Posterior** — In Bayes' rule, the updated probability after seeing evidence, such as P(bad build
  | alert fired). It depends heavily on the prior.
- **Power law** — A relationship of the form y = a · x^(−b), which looks like a straight line on a
  log-log plot. Scaling laws describe loss as a power law in parameters, data and compute.
- **PPO (proximal policy optimization)** — The reinforcement-learning algorithm used in classic
  RLHF; it updates the policy toward higher reward while limiting how far each update moves.
- **PPO-ptx** — InstructGPT's variant of PPO reinforcement learning that mixes in pretraining-data
  gradients to reduce the alignment tax.
- **PQ (product quantisation)** — Compresses vectors by splitting them into sub-vectors and storing
  a codebook ID for each, cutting memory greatly at some cost in recall.
- **PR-AUC / average precision (AP)** — The area under the precision–recall curve. Its no-skill
  level is the base rate, not 0.5, so it isn't comparable across datasets with different base rates.
  More informative than ROC-AUC when positives are rare.
- **Pre-flight checks** — Quick checks before an expensive training run: the initial loss is about
  ln(vocabulary size), the parameter count matches expectations, shapes are right and the model can
  overfit one batch.
- **Pre-LN / post-LN** — Whether LayerNorm is applied before each sub-layer (inside the residual
  branch; stable, the modern default) or after the residual addition (the original transformer).
- **Pre-mortem** — Before launch, imagine it's three months later and the model has failed, then
  list the most likely reasons and add mitigations or monitors for each.
- **Pre-release** — A GitHub release marked as not ready for production: it is never the "latest"
  release, so nothing that downloads the latest release picks it up. Used here to stage a candidate
  model until the gate and a reviewer approve it.
- **Pre-tokenization** — Splitting text into chunks (usually by a regular expression on words,
  numbers and spaces) before BPE, so merges never cross those boundaries.
- **Precision** — Of the runs the model flagged as "will fail", the share that actually failed.
  High precision means few false alarms.
- **Precision–recall (PR) curve** — A plot of precision against recall across all thresholds. Its
  area is average precision (PR-AUC). It shows differences that ROC curves hide when positives are
  rare.
- **Predicate type** — A URI naming the kind of claim in an attestation (for example
  https://slsa.dev/provenance/v1). Verifiers must require the type they expect; gh attestation
  verify defaults to SLSA provenance.
- **`predict_fn`** — In MLflow's GenAI evaluation, a function that calls your application for each
  input, so the evaluation generates outputs and traces itself instead of scoring stored outputs.
- **Prediction drift** — A change in the distribution of a model's outputs, such as average score or
  flag rate. Available immediately, without labels.
- **Prediction flips** — The number of examples whose prediction changes between two models, such as
  a quantized model and its full-precision baseline. Two models with the same accuracy can still
  flip many answers.
- **Prediction log** — A record of every prediction: request ID, model version, inputs (or a hash),
  output and timestamp. Later joined with labels to measure real-world quality, and used for drift
  references, debugging complaints and retraining.
- **Predictor** — In the Week 20 harness, any callable that maps a list of eval items to raw model
  replies, with a model id. Swapping the predictor swaps the model without touching the rest of the
  harness.
- **Preemption (recompute, swap)** — (1) In the cloud: the provider reclaiming a spot or preemptible
  VM at short notice; training survives it with frequent checkpoints. (2) In LLM serving: evicting a
  running request's KV cache when memory runs out, then resuming it later by recomputing the cache
  or swapping it back in from CPU memory. A rising preemption count is a sign the server is
  overloaded.
- **Preference data (chosen / rejected pairs)** — Training examples made of one prompt plus a better
  (chosen) and a worse (rejected) response; the input to reward models and DPO.
- **Prefill (phase)** — In LLM inference, the first pass that processes the whole prompt in parallel
  and fills the KV cache. It's compute-bound. Compare *decode*.
- **Prefix caching (prompt caching)** — Reusing the KV cache for a shared prompt prefix across
  requests, so it's prefilled only once.
- **Prefix-cache-aware routing** — Sending a request to the replica most likely to already hold its
  prompt prefix in KV cache.
- **Preprocessing leakage** — Fitting a data-dependent step (scaling, imputing, feature selection,
  target encoding) on all the data before splitting, so statistics from evaluation rows leak into
  training. Fix: put every such step inside a `Pipeline` fitted on training data only.
- **Pretrained model** — A model already trained, usually on a large general dataset, that you reuse
  as a starting point instead of training from scratch. Like a base image you build on.
- **Pretraining** — The initial, very expensive training of a model on a huge general dataset (for
  LLMs, next-token prediction on trillions of tokens).
- **Prevalence** — See *Base rate*.
- **Prior** — In Bayes' rule, the probability before seeing the evidence, often the base rate (say
  5% of builds are bad).
- **Probability distribution** — A description of how likely each possible value of a random
  variable is (Bernoulli, normal, log-normal…).
- **Process group** — The set of processes that take part in collective operations, together with
  the communication backend they use (NCCL for GPUs, gloo for CPUs).
- **Production Git folder** — A Git folder that only automation updates (a service principal pulls
  the deployment branch when a pull request merges), while humans get run-only access. The workspace
  becomes a checkout, never the source of truth.
- **Production readiness review** — A structured review before launch that checks a system's
  monitoring, rollback, ownership, security and documentation against a checklist. The industry
  counterpart of the course's capstone rubric.
- **Production v0** — The simplest system that could ship (here a prompted base model), used as the
  baseline every later version must beat.
- **Profiling** — Measuring where time actually goes, per operator or per function, instead of
  guessing. ONNX Runtime can write a per-node profile; PyTorch has `torch.profiler`.
- **Prompt contract** — The exact prompt template, label set and output parsing a model was
  evaluated with, shipped alongside the model so serving matches the eval.
- **Prompt injection (direct prompt injection, indirect prompt injection)** — Instructions hidden in
  input that try to override the system's instructions. Direct injection comes from the user's own
  message; indirect injection is planted in content the application reads, such as a retrieved
  document, web page or GitHub issue, and is the bigger threat for agents and RAG systems.
- **Prompt processing (pp)** — Running the whole prompt through the model in parallel, also called
  prefill. It's compute-bound and usually much faster per token than generation.
- **Prompt tuning / prefix tuning** — PEFT methods that learn continuous virtual tokens (prepended
  to the input or to every layer's keys and values) instead of weight updates.
- **Prompt-cache hit (benchmark trap)** — Repeating identical prompts lets prefix caching skip
  prefill, which makes TTFT look far better than real traffic would.
- **Prompt-completion format** — An instruction dataset where each example is split into the input
  the model is given (prompt) and the output it should produce (completion); makes completion-only
  loss straightforward.
- **Prompt-format sensitivity** — How much a model's benchmark score changes with superficial prompt
  changes (answer letters, separators, wording); often several points.
- **promptfoo** — An open-source, config-driven command-line tool for testing prompts and LLM apps
  against several providers with assertions, and for automated red-teaming.
- **promptfoo provider** — In promptfoo, the configuration naming the model or endpoint to test,
  such as an OpenAI-compatible URL, a local server or a script.
- **Protected environment** — A GitHub Actions environment with protection rules such as required
  reviewers or allowed branches, so a deploy job can't run without approval. See *Environment
  protection rule*.
- **Provenance (build provenance)** — A signed record of how an artifact was built: source
  repository and commit, workflow, builder and inputs. It lets a consumer check that an artifact
  came from the expected pipeline.
- **Proxied artifact access (MLflow)** — The default MLflow server mode (`--serve-artifacts`):
  clients upload and download artifacts through the server over HTTP, so only the server's identity
  needs storage access and clients need no storage credentials.
- **Proxy variable** — A feature that encodes a sensitive attribute indirectly, such as a postal
  code standing in for ethnicity, so a model can still discriminate after the attribute is removed.
- **PSI (Population Stability Index)** — A drift score comparing binned distributions of a variable
  between a reference and current window. Common rules of thumb: below 0.1 is stable, 0.1–0.25
  moderate, above 0.25 a significant shift.
- **`pull_request_target`** — A GitHub Actions trigger that runs in the base repository's context
  with a write token and secrets. If it checks out and runs a pull request's code, an attacker can
  exfiltrate secrets or training data, or poison the cache or model registry. ML CI uses
  `pull_request` and skips privileged steps for forks.
- **pyfunc (MLflow Python function)** — MLflow's generic model interface: any logged model can be
  loaded and called with `.predict(dataframe)`, regardless of the library that trained it.
- **`pyproject.toml`** — Python's standard project file: metadata, Python version and dependency
  *intent* ("pandas ≥ 3.1"). The lockfile records the exact resolution.
- **pytest** — Python's standard test runner. The course runs it locally and in CI (`uv run pytest`)
  for unit and data validation tests.
- **PyTorch** — The open-source deep learning framework (from Meta, now under the PyTorch
  Foundation) used in this course: tensors on CPU or GPU, automatic differentiation, `nn.Module`
  building blocks and optimizers.
- **PyTorch Lightning** — A library that organizes PyTorch code into a `LightningModule` (model and
  steps) and a `LightningDataModule` (data), and runs the training loop for you with a `Trainer`,
  callbacks and loggers.
- **`PyTorchModelHubMixin`** — A `huggingface_hub` mix-in class that adds `save_pretrained`,
  `from_pretrained` and `push_to_hub` to your own `nn.Module`, saving `config.json` and safetensors
  weights.

## Q

- **QDQ (QuantizeLinear / DequantizeLinear)** — An ONNX representation of a quantized model as
  ordinary float operators wrapped in quantize and dequantize nodes. The runtime fuses the patterns
  into integer kernels; the format is portable and is what TensorRT expects.
- **QK-norm** — Normalizing queries and keys (for example with RMSNorm) before their dot product, to
  keep attention scores bounded and training stable. Used in several recent models.
- **QLoRA (Quantized LoRA)** — LoRA fine-tuning on top of a base model loaded in 4-bit precision,
  making it possible to fine-tune large models on a single GPU.
- **QOperator** — An ONNX representation of a quantized model using dedicated integer operators such
  as `QLinearConv` and `MatMulInteger`. Compact, but every operator needs its own quantized version.
- **Quadratic attention cost** — Attention compares every token with every other one, so compute and
  the score matrix grow with the square of the sequence length. The main reason long contexts are
  expensive.
- **Quant mix / file type (`_S`, `_M`, `_L`)** — A k-quant "file type" such as Q4_K_M is a recipe
  that gives different tensors different types. For example, `_M` keeps some attention and
  feed-forward tensors at higher precision.
- **Quantization** — Storing and computing a model's weights (and sometimes activations) in
  lower-precision numbers (INT8, INT4…) to cut memory and speed up inference, at some cost in
  quality that you must measure with evals.
- **Quantization error** — The difference between an original value and its quantize-then-dequantize
  round trip. With round-to-nearest it's at most half a step per value.
- **Quantization report** — The written result of an evaluation matrix: the variants, metrics,
  chosen variant, decision rule and caveats.
- **Quantization-aware training (QAT)** — Training or fine-tuning with fake quantization in the
  forward pass so the model learns to tolerate the rounding. It costs more than PTQ but gives better
  accuracy at very low bit widths.
- **Quarantine (tests)** — Moving a flaky test out of the blocking set while it's fixed, with an
  owner and a deadline, instead of deleting it or retrying until green.
- **Query / key / value (Q, K, V)** — The three vectors attention computes from each token. A query
  asks "what am I looking for?", a key says "what do I contain?", and the value is what's passed on.
  Like a soft key-value lookup that returns a weighted mix of every value.
- **Queue depth (LLM serving)** — The number of requests waiting for a slot or for KV cache. It's a
  better autoscaling signal than CPU for LLM servers.

## R

- **Radix tree** — A compressed prefix tree in which each edge holds a run of tokens. Lookups find
  the longest cached prefix quickly.
- **RadixAttention** — SGLang's automatic prefix cache, which stores KV cache in a radix tree so any
  shared prefix between requests is reused.
- **RAG (Retrieval-Augmented Generation)** — Answering with an LLM after first retrieving relevant
  documents and putting them in the prompt. The model's knowledge stays fresh without retraining.
- **RAG triad** — The three checks for a RAG answer: context relevance, faithfulness to the context,
  and answer relevance to the question.
- **RAGAS** — An open-source library of RAG evaluation metrics (faithfulness, answer relevance,
  context precision and recall), many computed with an LLM judge.
- **Random audit** — Labelling a random sample of production requests to get an unbiased quality
  estimate with a confidence interval.
- **Random forest** — An ensemble of decision trees, each trained on a bootstrap sample with random
  feature subsets, whose votes are averaged.
- **Random search** — Hyperparameter search that samples combinations from distributions you specify
  (`RandomizedSearchCV`). It usually matches grid search in far fewer trials, because only a few
  hyperparameters really matter.
- **Random seed** — The starting value for a pseudo-random number generator. Fixing it makes shuffles,
  splits and initializations repeatable.
- **Random variable** — A quantity whose value comes from a random process, such as whether the next
  CI run fails or how many lines it adds.
- **Randomisation unit** — The thing assigned to an A/B arm (a user, a repository, a request). It
  must match how outcomes interact, or the arms contaminate each other.
- **Rank (distributed training)** — The integer ID of one process in a distributed job, from 0 to
  world size − 1. Rank 0 usually handles logging and checkpoints; the local rank is the GPU index on
  its node. (Different from matrix rank and LoRA rank.)
- **Rank (LoRA r)** — The inner dimension of LoRA's B (d_out × r) and A (r × d_in) matrices; bounds
  the rank of the learned update and sets the adapter size.
- **Rank (matrix)** — The number of independent directions a matrix's output can span. A matrix with
  less than full rank collapses space and loses information; low-rank matrices are the idea behind
  LoRA.
- **Rank flip** — When a smaller sample of benchmark items ranks the overall-worse model first; a
  measure of how noisy a leaderboard position is.
- **Rank-based evaluation (label-token scoring)** — Classifying with a generative model by comparing
  the probabilities it assigns to each allowed label rather than parsing free-form generated text.
- **Ratchet drift** — A weakness of champion-relative gates: if each new champion may be slightly
  worse than the last within a tolerance, many small regressions add up to a large one. Fix it by
  also comparing against a fixed reference.
- **Rationale (golden set)** — A short explanation recorded with each labelled example saying why
  the label is correct, so future reviewers and judges can check or contest it.
- **Read-only root filesystem** — Running a container with its filesystem mounted read-only, so an
  attacker can't modify code or drop files. Writable paths, such as a temp directory, are mounted
  explicitly.
- **Readiness probe** — See *Readiness vs liveness probe*.
- **Readiness vs liveness probe** — Kubernetes health checks. A failed readiness probe takes the pod
  out of the load balancer (for example until the model has loaded); a failed liveness probe
  restarts the container. A liveness check that depends on the model can cause restart loops.
- **Real-word rate** — In the course's character-level model, the fraction of generated words that
  appear in the training text: a crude check that the model has learned spelling.
- **Recall (sensitivity, true positive rate, TPR)** — Of the runs that actually failed, the share
  the model caught: TP / (TP + FN). High recall means few missed failures.
- **Recall@k / precision@k** — The share of all relevant items found in the top k, and the share of
  the top k that are relevant.
- **Receptive field** — The region of the original input that can influence one unit's value. It
  grows with each convolutional or pooling layer, so deeper units "see" more.
- **Reciprocal rank** — 1 divided by the position of the first relevant result for one query (1 if
  it is first, 0.5 if second). Averaged over queries it gives MRR; see *MRR*.
- **Recording rule** — A Prometheus rule that precomputes a query into a new series, used for
  dashboards and alerts.
- **Red-teaming (LLM)** — A deliberate search for harmful or insecure model behaviour, by people or
  automated tools, before attackers find it.
- **Redaction** — Replacing sensitive spans of text with typed placeholders such as [EMAIL] before
  storing, logging or sending the text to a model.
- **`__reduce__`** — The Python method pickle uses to rebuild an object. A malicious pickle can make
  it return any callable, such as `os.system`, to run on load.
- **Reduction** — An operation that collapses one or more axes of an array: sum, mean, max, argmax.
  The `axis` argument names the axis that disappears; `keepdims=True` keeps it with size 1.
- **Reference model** — A frozen copy of the starting model that RLHF and DPO compare against; the
  KL penalty or DPO log-ratio is measured relative to it.
- **Reference window** — The baseline period of data that drift tests compare against, often the
  validation set or a known-good recent period. Choosing it is a decision; an old reference makes
  every feature look drifted.
- **Referrer (`subject`, referrers API)** — A manifest that points at another manifest through its
  `subject` field, such as a signature or SBOM (software bill of materials). The referrers API lists
  everything attached to a digest.
- **Refusal** — A model declining to answer, for example because the retrieved context doesn't
  contain the answer. In RAG a correct refusal is a success, not a failure.
- **Registered model** — A named entry in a model registry (`build-failure-predictor`) that holds
  numbered versions, a description, tags and aliases. Like an image repository.
- **Regression** — Predicting a number (build duration, cost). Also the name of a family of models
  (linear regression). Compare *classification*.
- **Regression guard** — A gate whose thresholds sit just below a reference run; it catches
  regressions but doesn't prove quality.
- **Regularization** — Any technique that discourages a model from fitting noise, usually a
  complexity penalty added to the training loss: weight penalties (L1/L2), dropout, early stopping,
  data augmentation. In scikit-learn the strength is `alpha`: bigger means simpler models, with more
  bias and less variance.
- **Reinforcement learning (RL)** — Learning from a reward signal after taking actions, rather than
  from labelled examples: a policy learns which actions earn reward. RL from human feedback (RLHF)
  tunes chat models.
- **Reject reason** — The recorded cause (near-duplicate, format error, label mismatch, …) for
  dropping a candidate example; tracked to debug a data pipeline.
- **Rejection sampling (best-of-n fine-tuning)** — Generating several responses per prompt, keeping
  the best one according to a reward model, and fine-tuning on those. Used in Llama 2's
  post-training.
- **Rekor** — See *Rekor transparency log*.
- **Rekor transparency log** — Sigstore's public append-only log of signing events, which makes
  signatures auditable.
- **Release bundle** — Everything shipped together for one model version: the model file, model
  card, `manifest.json`, `SHA256SUMS`, signature or attestation, and SBOM. In the course it's
  packaged as an OCI image and signed with cosign.
- **Release candidate** — The single model chosen on the eval split to be measured on test and
  judged against the acceptance criteria.
- **Release directory** — The self-contained folder that is signed and shipped: model file, prompt
  contract, model card, manifests, eval report and checksums.
- **Release gate** — Automated checks that decide whether a candidate model may replace the current
  release: overall non-inferiority, per-slice harm, and must-pass floors.
- **Release run** — An MLflow run that records everything for a release: hyperparameters, final
  metrics, the loss curve, a text sample and the weights, tagged so it can be found later.
- **Relevance label / graded relevance** — A judgement of whether a retrieved document is relevant
  to a query: binary (relevant or not) or graded (for example 0–3), which lets metrics such as nDCG
  reward highly relevant documents more.
- **Reliability diagram** — A calibration plot: bin the predictions, then plot each bin's mean
  predicted probability against its observed positive rate. Points on the diagonal mean good
  calibration.
- **Reliability table** — A table that bins predictions by predicted probability and compares each
  bin's average prediction with the actual positive rate. The numbers behind a reliability diagram.
- **ReLU (Rectified Linear Unit)** — The activation function max(0, x). Simple, fast and the default
  in many networks.
- **Repeatability vs reproducibility** — Repeatability is the same result from the same code and
  seed on the same machine and software versions. Reproducibility is someone else getting consistent
  results (within tolerance) elsewhere, which seeding alone doesn't guarantee.
- **Repetition / frequency / presence penalty** — Adjustments to logits that discourage tokens that
  have already appeared, by multiplication (repetition penalty) or by count-based or one-off
  subtraction (frequency and presence penalties).
- **Repetition penalty / frequency penalty** — Decoding settings that discourage reuse. A repetition
  penalty down-weights any token already present; a frequency penalty subtracts more the more often
  a token has appeared.
- **report_to (Trainer logging integration)** — The TrainingArguments option that selects which
  trackers (for example mlflow, none) the Trainer logs to automatically.
- **Representation learning** — Learning useful features from raw data automatically rather than
  hand-engineering them. Embeddings and the hidden layers of deep networks are learned
  representations.
- **Reproducibility (re-run / re-train / re-derive)** — Three levels: the same person on the same
  machine gets the same model (re-run); anyone with a clean clone gets the same metrics within
  tolerance (re-train); and later, an auditor can say exactly which data, code, params and
  environment produced the production version (re-derive). Reproducible doesn't mean bit-identical
  everywhere.
- **Reproducibility checklist** — The course's list of what an ML repository needs to be
  reproducible: a pinned environment, pinned and documented data, a declared pipeline, versioned
  configuration, controlled randomness, no leakage, tracked runs, a packaged model, alias-based
  production and promotion as code.
- **Reproducible artifact (pinned timestamps)** — An artifact built with fixed timestamps and
  ordering, so the same inputs always produce the same digest.
- **Reproducible image digest** — Building the model image with pinned timestamps and base image so
  rebuilding from the same release gives the same digest.
- **Reproducible packaging** — Creating an archive so that the same input files always give the same
  bytes (sorted names, zeroed timestamps and owners, fixed compression headers). The digest then
  identifies the content, not the moment it was packaged.
- **Request schema** — The declared shape of a valid request (field names, types, ranges), enforced
  in code, for example with Pydantic. It's the API side of the feature contract.
- **Request throughput** — Completed requests per second.
- **Required status check** — A branch protection or ruleset setting that blocks merging until a
  named check passes. Making the eval gate job a required status check turns it into enforced
  policy.
- **`requires_grad`** — A tensor flag that tells autograd to record operations on it so gradients
  can be computed. Parameters have it on; input data normally doesn't.
- **Reranker** — A model that re-scores a short list of retrieved documents for relevance. It's more
  accurate but slower than the first-stage retriever.
- **Reranking** — A second retrieval stage that rescores the top candidates from a fast first stage
  with a slower, more accurate model such as a cross-encoder.
- **Resample** — A sample of the same size drawn *with replacement* from your data, so some rows
  appear twice and some not at all. The building block of the bootstrap.
- **Reservation waste** — KV-cache memory set aside for a request's maximum possible length but
  never used.
- **Reserved instances and savings plans** — Committed-use discounts on cloud compute, in exchange
  for one- or three-year commitments.
- **Resident set size (RSS)** — The physical memory a process is actually using. It's the number to
  compare across servers.
- **Residual** — Actual minus predicted value for one example. In gradient boosting, each new tree
  fits the residuals (the negative gradient of the loss) of the ensemble so far.
- **Residual analysis** — See *Error analysis*.
- **Residual connection** — Adding a layer's input to its output (x + f(x)), so gradients flow
  easily through very deep networks. Every transformer block uses them.
- **Residual stream** — The running vector each token carries through the layers; every attention
  and MLP sub-layer reads it and adds its output back.
- **Resolved config** — The final configuration after defaults, files and overrides are merged. Log
  it with every run, because it's the only reliable answer to "what settings did this run use?".
- **Resource reference** — A bundle expression such as
  `${resources.registered_models.ci_failure_model.name}` that uses another resource's resolved name.
  Needed because development mode renames resources.
- **ResourceClaim / ResourceClaimTemplate** — A DRA request for devices, either standalone and
  shareable (ResourceClaim) or created per pod from a template (ResourceClaimTemplate), like a PVC
  (PersistentVolumeClaim).
- **ResourceSlice** — A DRA object, published by a driver, that lists the devices on a node and
  their attributes and capacity.
- **Response cache** — An on-disk store of model replies keyed by model, prompt version and item, so
  a rerun only pays for items it hasn't seen.
- **Responsible (coordinated) disclosure** — Reporting a vulnerability privately to the vendor and
  giving them time to fix it before publishing details.
- **`RESTORE`** — A Delta command that rolls a table back to an earlier version by writing a new
  commit. History isn't erased.
- **Restore key** — In actions/cache, a prefix used to restore the most recent partially matching
  cache when there's no exact key match.
- **Retraining trigger** — A signal that proposes retraining, such as a schedule, data drift,
  prediction drift or measured performance decay.
- **Retrieval gate** — Refusing to answer when the best retrieval or rerank score is below a
  threshold, instead of trusting the generator to admit ignorance.
- **Retrieval practice** — Pulling information out of memory (answering, explaining, solving)
  instead of re-reading it. Effortful recall strengthens memory far more than review; every
  session's warm-up and check-your-understanding questions use it.
- **Reverse-mode and forward-mode autodiff** — Two ways to apply the chain rule automatically.
  Reverse mode (backpropagation) gets the gradient of one output with respect to millions of inputs
  in one backward pass; forward mode pushes derivatives forward from one input at a time. Training
  uses reverse mode because there's one loss and many parameters.
- **Review queue** — A list of flagged rows (suspected label errors) that a person checks and keeps
  or corrects. Nothing is relabelled automatically.
- **Revision (commit SHA, revision pinning)** — A specific Git commit of a Hugging Face Hub
  repository. Pinning `revision=` to a full commit hash, not a branch such as `main`, guarantees you
  load the same files every time, like pinning a container image by digest.
- **Reward hacking** — The policy finds outputs the reward model scores highly that aren't actually
  better, such as being longer or more flattering.
- **Reward model** — A model trained on human preference pairs to score responses; RLHF optimises
  the policy against it.
- **Ridge** — See *L2 regularization*.
- **Ridge point** — The arithmetic intensity at which a chip moves from being memory-bound to
  compute-bound: peak FLOP/s divided by memory bandwidth.
- **Right-skewed** — See *Skewness*.
- **Ring all-reduce** — An all-reduce algorithm in which GPUs pass chunks around a ring. Each GPU
  sends about twice the data size no matter how many GPUs there are, which makes it
  bandwidth-efficient.
- **Risk register** — A list of known risks for a system, each with likelihood, impact, owner and
  mitigation. Part of a model's governance record.
- **RLAIF (Reinforcement Learning from AI Feedback)** — RLHF where the preference labels come from a
  model (often guided by a written constitution or rubric) rather than people.
- **RLHF (Reinforcement Learning from Human Feedback)** — Tuning a model to produce answers humans
  prefer: train a reward model on human preference data, then optimize the LLM against it.
- **RLVR (reinforcement learning with verifiable rewards)** — Reinforcement learning where the
  reward comes from an automatic check (tests pass, the maths answer is correct) instead of a
  learned reward model.
- **RMSNorm** — A cheaper LayerNorm that only rescales by the root mean square and doesn't subtract
  the mean; standard in Llama-style models.
- **RNG state** — The internal state of each random number generator (Python, NumPy, PyTorch CPU and
  GPU). Saving it in a checkpoint lets dropout masks and data shuffling continue the same sequence
  after a resume.
- **RNN (recurrent neural network)** — A network that reads a sequence one step at a time, updating
  a hidden state that carries information forward. Sequential, so hard to parallelize; largely
  replaced by transformers.
- **Robustness probe** — A test that perturbs inputs in a controlled way (noise, missing features, a
  zeroed column, typos) and measures how much quality drops. The best probes mimic failures you
  actually expect in production.
- **ROC curve (Receiver Operating Characteristic curve)** — A plot of true positive rate vs false
  positive rate across all thresholds. Its area (ROC-AUC) is the probability that the model scores a
  random positive above a random negative. 0.5 is random; 1.0 is perfect.
- **ROC-AUC** — See *ROC curve*.
- **ROCm (Radeon Open Compute)** — AMD's open software platform for GPU computing, the counterpart
  to NVIDIA CUDA. PyTorch's ROCm builds reuse the `torch.cuda` API, so most code runs unchanged.
- **Rollout revision** — A numbered Deployment ReplicaSet history entry that `kubectl rollout undo
  --to-revision` can return to.
- **Rollout undo** — `kubectl rollout undo`, which rolls a Deployment back to its previous
  ReplicaSet. It creates a new revision rather than erasing history.
- **Roofline model** — A chart of achievable FLOP/s against arithmetic intensity, bounded by memory
  bandwidth on the left and peak compute on the right.
- **RoPE (Rotary Position Embedding)** — The common way modern LLMs encode token positions: it
  rotates query and key vectors by position-dependent angles.
- **Rotate-half layout** — One of two equivalent ways to pair dimensions when applying RoPE: the
  first half of the head dimension with the second half (Hugging Face's choice), rather than
  adjacent pairs. Weights for one layout don't work with the other.
- **Round-to-nearest (RTN)** — The simplest PTQ method: round each weight to the closest
  quantization level. It's the baseline that GPTQ and AWQ improve on.
- **Router (MoE)** — The small network in a mixture-of-experts layer that picks which experts
  process each token.
- **Router collapse** — A mixture-of-experts failure where the router sends most tokens to a few
  experts, leaving the rest undertrained and their parameters wasted.
- **Row-major (C order)** — Storing a 2-D array row by row, so elements of the same row are adjacent
  in memory. NumPy's default; Fortran order stores column by column.
- **RRF (reciprocal rank fusion)** — Merges ranked lists by summing 1/(k + rank) for each document
  across lists; it needs no score calibration (k is often 60).
- **rsLoRA (rank-stabilized LoRA)** — A LoRA variant that scales the update by α/√r instead of α/r,
  keeping update size stable as rank grows.
- **ruff** — A fast Python linter and formatter. The course's CI runs it on every pull request.
- **Run (MLflow)** — One execution of training or evaluation code, with its parameters, metrics,
  tags and artifacts recorded. Like a single CI job run with full logs and outputs.
- **Run cache (DVC)** — DVC's memory of stage outputs for every combination of inputs it has run
  before; rerunning a known combination restores the outputs instead of recomputing them.
- **Run comparison** — Querying many tracked runs (for example with mlflow.search_runs) to compare
  parameters and metrics side by side.
- **Run:ai Model Streamer** — An open-source loader that streams safetensors from object storage
  into GPU memory concurrently, cutting load time. vLLM supports it.
- **Running statistics** — Moving averages of each feature's mean and variance that batch
  normalization tracks during training and uses at evaluation time. They're buffers in the
  `state_dict`, so they must be saved in checkpoints.
- **R²** — See *Coefficient of determination*.

## S

- **Saddle point** — A flat point that goes up in some directions and down in others, like a horse
  saddle or a mountain pass. Gradient descent can slow down near one.
- **safetensors** — A simple, safe file format for storing tensors (model weights): no code
  execution on load, and fast memory-mapped reads. The modern default on Hugging Face.
- **Safetensors header** — The JSON header at the start of a safetensors file, giving each tensor's
  dtype, shape and byte offsets. It contains no code, so loading is safe.
- **Safety classifier (guard model)** — A model, such as Llama Guard or ShieldGemma, that labels
  prompts or responses as safe or unsafe by category, used as a filter around an LLM application.
- **Salient channels** — The small share of weight channels (about 1% in AWQ's analysis) whose
  inputs have large activations. Protecting them preserves most of the accuracy.
- **Sample** — (1) One row or example; axis 0 of a data matrix is the sample axis. (2) In
  statistics, the subset of a population you actually observe and compute statistics from. A test
  set is a sample, so its metrics carry uncertainty.
- **Sample (Inspect)** — One item in an Inspect dataset: input, target and optional metadata used
  for grouping.
- **Sample-ratio mismatch (SRM)** — When the arms of an A/B test get a significantly different share
  of units than planned. It means assignment or logging is broken, so the results can't be trusted.
- **Sampling (decoding)** — Choosing the next token from the model's probability distribution, often
  with temperature, top-k or top-p, instead of always taking the single most likely token.
- **Saturation** — When an activation function's output flattens out (sigmoid near 0 or 1, tanh near
  ±1), so its derivative is close to zero and almost no gradient flows back through it.
- **SBOM (software bill of materials)** — A machine-readable list of the components (libraries and
  versions) inside an artifact or environment, in a standard format such as SPDX or CycloneDX. It
  lets you answer "are we affected?" when a vulnerability is announced, and can be attached as an
  attestation.
- **Scalar** — A single number, as opposed to a vector or matrix.
- **Scale-to-zero** — Removing all replicas of an idle service and starting one when a request
  arrives. It saves money, especially on GPUs, at the cost of a cold start that for large models can
  take minutes.
- **Scaled dot-product attention** — Attention computed as softmax(Q·Kᵀ/√d)·V; the √d scaling keeps
  the softmax from saturating as the head dimension grows.
- **Scaled residual initialization (scaled residual initialisation)** — Initializing each block's
  output projections with a standard deviation scaled by 1/√(2 × layers), because each block adds
  two outputs to the residual stream and their variance would otherwise grow with depth. Used by
  GPT-2.
- **ScaledObject** — KEDA's custom resource that links a workload to triggers and scaling limits.
- **Scaling** — See *Feature scaling*.
- **Scaling laws** — Empirical relationships between model size, data size, compute and loss. They
  guide how big a model to train for a given budget (for example the "Chinchilla" ratio of roughly
  20 tokens per parameter).
- **Schema enforcement** — Rejecting writes whose columns or types don't match the table's schema,
  so bad data fails loudly instead of corrupting the table.
- **Schema validity (parse rate)** — The share of model outputs that parse and match the required
  schema; a separate metric from whether the values are correct.
- **Scorer** — A function that takes an eval item's inputs, outputs and expectations (and optionally
  a trace) and returns a score, with an optional rationale.
- **Scoring server** — A web service that loads a model and returns predictions. `mlflow models
  serve -m <uri>` starts one around any pyfunc model, with `/ping` and `/health` for liveness and
  `POST /invocations` for predictions.
- **Script injection (GitHub Actions)** — An attack where untrusted text such as an issue title is
  interpolated with ${{ }} into a run: script and executed as shell code; prevented by passing it
  through env: variables.
- **seaborn** — A statistical plotting library built on matplotlib that draws common plots
  (`histplot`, `countplot`, `barplot`, `heatmap`) from DataFrames in one call.
- **Search space** — The hyperparameters a search may vary and the range or choices for each. A
  badly chosen space (wrong scale, too narrow) wastes every trial.
- **Secret scanning** — Detecting credentials (API keys, tokens, passwords) in code, prompts or
  model outputs. GitHub secret scanning does this for repositories; LLM guards apply the same idea
  to outputs.
- **Seed** — See *Random seed*.
- **`seed_everything`** — A PyTorch Lightning helper that seeds Python, NumPy and PyTorch (and
  optionally data-loader workers) with one call.
- **Selection bias (model selection)** — Optimism that comes from picking the best of many
  candidates on the same eval set: the winner's score overstates its true performance, so confirm on
  untouched test data. The same word describes a biased sample, such as feedback that comes only
  from the users who chose to rate answers.
- **Selection rule (pre-registered)** — See "Decision rule (pre-registered)". Here it chooses which
  quantized variant to release.
- **Self-attention / cross-attention** — In self-attention, queries, keys and values come from the
  same sequence. In cross-attention, queries come from one sequence (such as the decoder) and keys
  and values from another (such as the encoder).
- **Self-confidence threshold** — In confident learning, the average predicted probability of a
  class among rows given that label. A row counts as confidently another class only above that
  class's threshold.
- **Self-enhancement bias** — An LLM judge's tendency to prefer outputs from its own model or model
  family.
- **Self-hosted runner** — A GitHub Actions runner you operate (for example GPU nodes on Kubernetes
  through Actions Runner Controller), used for long GPU training or data that must stay in your
  network. You own patching and isolation; never run untrusted fork pull requests on it.
- **Self-Instruct** — A synthetic-data method (Wang et al. 2023) where a model generates new
  instructions and answers from a small seed set, followed by filtering.
- **Self-supervised learning** — Learning from labels that come free with the data itself, such as
  predicting the next word. It's how LLMs are pretrained.
- **Semantic caching** — Returning a cached response when a new prompt is close in embedding space
  to an earlier one. It saves cost, but can return wrong answers.
- **Semantic conventions** — Agreed names and meanings for telemetry attributes (such as
  http.request.method), so tools can interpret data from any source.
- **Semantic search** — Search by meaning: embed the query and documents, then return the documents
  whose vectors are nearest to the query's. It finds matches that share no keywords.
- **Sensitivity** — See *Recall*.
- **Sentence embedding** — A single vector representing a whole sentence or passage, usually the
  mean of the token vectors (mean pooling), used for semantic search.
- **SentencePiece** — A tokenizer library that treats text as a raw character stream (spaces become
  `▁`), so it needs no language-specific pre-splitting; it supports BPE and unigram models.
- **Seq2seq (sequence-to-sequence)** — A model that maps an input sequence to an output sequence of
  a different length, such as a sentence to its translation, using an encoder and a decoder.
- **Sequential test** — A test designed for continuous monitoring, with always-valid p-values or
  boundaries, so you can stop early without inflating false positives.
- **Serialization (serialisation)** — Turning an in-memory object, such as a model's weights, into
  bytes that can be written to a file or sent over a network, and back again (deserialization). The
  format decides whether loading is safe, fast and portable.
- **Serialization method (model signing)** — How model-signing hashes a directory (per file or
  sharded), which is recorded in the signature so verification matches.
- **Series (pandas)** — A one-dimensional labelled array: values plus an index. Each DataFrame
  column is a Series.
- **Server-Sent Events (SSE)** — A one-way HTTP streaming format (`text/event-stream`, `data:`
  lines) used to stream tokens to the client as they're generated.
- **Server-side dry run** — `kubectl apply --dry-run=server`, which sends the object to the API
  server for validation and admission without saving it. It catches CRD schema errors that
  client-side dry runs miss.
- **Serverless compute** — Databricks-managed compute that starts in seconds and is billed per use;
  you don't choose VM types or manage clusters. The only option on Free Edition.
- **Service principal** — A non-human identity used by automation, such as a CI/CD pipeline, with
  its own permissions. Like a Microsoft Entra ID app registration or a Kubernetes service account.
- **Serving report** — A write-up comparing serving options on latency, throughput, memory and
  operational fit, with a recommendation.
- **Serving runtime (ClusterServingRuntime)** — A KServe resource that declares which model server
  image handles which model formats. `ServingRuntime` is namespaced; `ClusterServingRuntime` is
  cluster-wide.
- **SFTConfig / SFTTrainer** — TRL's configuration class and trainer for supervised fine-tuning;
  extends transformers TrainingArguments/Trainer with dataset formatting, packing and
  completion-only loss.
- **SGD (Stochastic Gradient Descent)** — Strictly, gradient descent using one random example per
  step: very noisy but cheap. In practice the name also covers mini-batch gradient descent.
- **SGLang** — An open-source serving engine known for RadixAttention, a fast structured-output
  engine and strong multi-turn and agent performance.
- **SHAP (SHapley Additive exPlanations)** — A method that attributes each prediction to its input
  features using game theory (Shapley values).
- **Shape (array)** — The size of an array along each axis, such as `(20000, 11)` for 20,000 runs ×
  11 features. Print and assert shapes: broadcasting turns many shape bugs into silent wrong
  answers.
- **Shape rule** — For matrix multiplication, the inner dimensions must match: (m × n) @ (n × p)
  gives (m × p).
- **Shapley value** — From game theory: each feature's average contribution to a prediction across
  all possible orders of adding features. SHAP estimates Shapley values for model explanations.
- **Shingle** — An overlapping word (or character) k-gram used to represent a document as a set for
  similarity search.
- **Shrinkage** — See *Learning rate*.
- **Shuffle (Spark)** — Redistributing data across executors over the network by key, as joins and
  group-bys require. Often the most expensive step in a Spark job. (Not the same as shuffling
  training data.)
- **Shuffling** — Randomly reordering training examples each epoch so mini-batches differ and the
  model doesn't learn from the order. Shuffle training data, but never across a time-based split.
  (Not the same as a Spark *shuffle*.)
- **Sigmoid** — The S-shaped function 1 / (1 + e^(−x)) that maps any number into (0, 1). It turns a
  score into a probability in logistic regression.
- **Signal-to-quantization-noise ratio (SQNR)** — The ratio of signal power to quantization-error
  power, in decibels. Each extra bit adds roughly 6 dB.
- **Signature vs attestation** — A signature proves who published exactly these bytes. An
  attestation is a signed statement about the artifact, such as how it was built (provenance) or
  what it contains (SBOM). Signatures answer "who"; attestations answer "how and what".
- **Sigstore** — An open-source signing system that uses short-lived certificates tied to an OpenID
  Connect identity (such as a GitHub Actions workflow) instead of long-lived keys, with optional
  public transparency logs. GitHub artifact attestations use it.
- **Sigstore bundle** — A JSON file holding a signature, the signing certificate and
  transparency-log proof, so you can verify it offline.
- **Silent broadcasting** — A shape bug where broadcasting quietly produces the wrong result instead
  of an error, for example comparing predictions of shape (N, 1) with labels of shape (N,) and
  getting an (N, N) matrix. Assert shapes explicitly.
- **Silent failure** — A bug that produces no error message, only a worse model: misaligned labels,
  a broadcasting mistake, a forgotten `zero_grad()`. Most deep learning bugs are silent, so you need
  deliberate checks.
- **SiLU (Swish)** — An activation function, x · sigmoid(x), similar in shape to GELU. Modern models
  use it inside SwiGLU feed-forward layers.
- **Silver labels** — Relevance or answer labels produced cheaply, by a model or heuristic, rather
  than by careful human review. Useful for scale, but less trustworthy than gold labels.
- **SIMD (Single Instruction, Multiple Data)** — CPU instructions that apply one operation to 4–16
  numbers at once. Vectorized NumPy code uses them; Python loops can't.
- **`simple_evaluate`** — The lm-evaluation-harness Python function that runs tasks against a model
  and returns the results dictionary, the programmatic version of the CLI.
- **Single-feature AUC screening** — A leakage check that scores every column on its own as if it
  were a model and flags any with a ROC-AUC near 1.0 (or 0.0). No honest single feature gets close
  on noisy labels, so a near-perfect one usually leaks the target.
- **Sinusoidal positional encoding** — The original transformer's fixed position signal: sine and
  cosine waves of different frequencies added to the embeddings. Nothing to learn.
- **Skewness (right-skewed)** — A measure of a distribution's asymmetry: about 0 for symmetric data,
  above about 1 for strongly right-skewed data. Right-skewed data has a long tail of large values
  and a mean well above the median; a log transform often fixes it.
- **skl2onnx** — The library that converts scikit-learn models and pipelines, including
  preprocessing such as one-hot encoding, to ONNX.
- **skops** — A safer serialization format for scikit-learn models that only loads object types you
  allow-list, unlike pickle. MLflow 3 uses it by default for scikit-learn and records the trusted
  types in the `MLmodel` file.
- **SLA (service level agreement)** — A contract with customers that promises a level of service and
  sets penalties if it's missed. Usually looser than the internal SLO.
- **SLERP (spherical linear interpolation)** — Interpolating two weight tensors along the arc
  between them rather than a straight line, which keeps their norm; a popular way to merge two
  models.
- **SLI (service level indicator)** — A measured number describing service quality, such as the
  fraction of requests served under 200 ms.
- **Slice (evaluation)** — A subset of the eval data, such as "Windows runners" or "Dependabot PRs".
  Aggregate metrics can hide terrible performance on important slices; reporting per slice is
  *disaggregated evaluation*.
- **Slice tag** — A label on an eval item (ambiguous, unseen template, short input, …) so results
  can be reported per slice instead of only overall.
- **Sliding-window attention** — Each token attends only to the last W tokens, which caps the KV
  cache per layer at W entries.
- **Sliding-window attention cache** — A KV cache for layers that only attend to the last W tokens,
  so it keeps just those W entries (like a ring buffer) and stops growing with context length.
- **SLO (service level objective)** — A target for an SLI over a time window, such as "99% of
  requests under 200 ms over 28 days".
- **SLO attainment** — The share of requests meeting their latency SLOs.
- **Slope** — The steepness of a line. The derivative is the slope of the tangent line at a point.
- **Slot (server)** — In llama-server, one concurrent sequence context (`--parallel N` gives N
  slots). A request occupies a slot while it runs, and extra requests wait.
- **SLSA (Supply-chain Levels for Software Artifacts)** — A framework of increasing supply-chain
  guarantees, centred on build provenance. GitHub artifact attestations produced on hosted runners
  meet SLSA v1.0 Build Level 2.
- **SLSA build provenance** — A standard predicate recording how and where an artifact was built
  (SLSA is Supply-chain Levels for Software Artifacts).
- **Smoke config** — A tiny configuration (small network, a few epochs) that runs the whole pipeline
  in seconds. Used in CI and before long runs to catch wiring bugs cheaply.
- **Smoke eval** — See *Smoke tier*.
- **Smoke test** — A quick, minimal run that proves the whole pipeline works end to end (a few
  training steps, one request to a deployed service), not that the result is good. Like a
  post-deploy health check.
- **Smoke tier** — The cheapest eval tier: a small, fixed sample that catches broken models (parsing
  bugs, wrong prompts) but can't see small regressions.
- **Smoke training** — A small, fast training run in CI (a data subset, few epochs, a small model)
  that proves the pipeline works end to end and catches big regressions. Full training runs
  elsewhere.
- **Smoothing (Laplace / add-one)** — Adding a small count (one, for Laplace smoothing) to every
  possible next token so unseen combinations get a small non-zero probability instead of zero, which
  would make the loss infinite.
- **SmoothQuant** — A W8A8 method that moves quantization difficulty from activations to weights
  with a per-channel equivalent transformation, so both can use INT8.
- **Soft labels** — A teacher's full probability distribution over classes or tokens, used as a
  richer training target than the single correct answer.
- **Softmax** — A function that turns a vector of scores (logits) into probabilities that sum to 1.
  Used for multi-class outputs and inside attention.
- **Softmax saturation** — When attention scores are large, softmax puts almost all weight on one
  position and its gradients become tiny. Dividing by √d (the head dimension) keeps scores in a
  sensible range.
- **Solver (Inspect)** — The part of an Inspect task that turns a sample into a model output:
  prompting, generation, tool use or a full agent loop.
- **Source format (Databricks notebook)** — Storing a Databricks notebook as a plain `.py` file: a
  `# Databricks notebook source` header, `# COMMAND ----------` lines between cells, and `# MAGIC`
  prefixes for non-Python cells. No outputs are stored, so diffs stay readable.
- **Spaced repetition** — Scheduling reviews at growing intervals (1 day, 3 days, a week, three
  weeks) to work with the forgetting curve. Flashcard apps such as Anki do the scheduling.
- **Span** — One step within a trace (a model call, a parser, a tool call), with start and end
  times, inputs, outputs, attributes and status.
- **Span corruption** — T5's pretraining objective: replace spans of text with sentinel tokens and
  have the decoder reproduce them.
- **Span type** — A label on a span saying what kind of step it is, such as LLM, CHAIN, PARSER or
  TOOL in MLflow Tracing.
- **Spark DataFrame** — Spark's distributed table API. It looks like pandas, but data is partitioned
  across machines and evaluation is lazy.
- **Sparse retrieval** — Retrieval with keyword-based sparse vectors (one dimension per vocabulary
  term), such as BM25. Strong on exact terms, names and error codes.
- **Sparse vs dense retrieval** — Sparse retrieval matches words (BM25); dense retrieval compares
  embedding vectors. Sparse is strong on exact identifiers; dense handles paraphrases.
- **Sparsity (n-gram counts)** — Most possible token combinations never appear in the training text,
  so count-based models assign them zero probability. Smoothing patches this; neural models
  generalize across similar contexts instead.
- **Special tokens** — Vocabulary entries reserved for control markers (start/end of turn, padding,
  end of sequence) that ordinary text cannot produce by accident.
- **Speculative decoding** — Speeding up LLM generation by letting a small draft model propose
  several tokens that the large model verifies in a single pass.
- **Speculative sampling (rejection rule)** — Accepting a draft token with probability min(1,
  p_target/p_draft) and resampling on rejection, which keeps the output distribution exactly equal
  to the target's.
- **Spot / preemptible instance** — A heavily discounted cloud VM that the provider can reclaim at
  short notice when it needs the capacity. Cheap for training if you checkpoint often and can
  resume; risky for serving without fallback capacity.
- **Spot VM eviction** — The cloud reclaiming a discounted spot VM at short notice. Serving on spot
  needs fallback capacity.
- **Spotlighting** — A prompt-level defence against indirect injection that delimits or marks
  untrusted text and tells the model to treat it as data, not instructions.
- **SQL warehouse** — Databricks compute dedicated to SQL queries and BI dashboards.
- **Standard deviation** — The square root of the variance: the typical distance from the mean, in
  the original units.
- **Standard error (SE)** — The standard deviation of an estimate (a mean, a rate, a metric) across
  repeated samples. It shrinks like 1/√n: halving your uncertainty takes four times as much data.
- **Standard mode (KServe)** — KServe's deployment mode that creates a plain Kubernetes Deployment,
  Service and HorizontalPodAutoscaler, formerly called RawDeployment. No Knative or service mesh,
  and no built-in canary field.
- **Standardization (z-scoring)** — See *Normalization / standardization*.
- **Startup probe (model load)** — A probe with a long failure budget that covers slow model
  loading, so the liveness probe doesn't kill a pod that's still loading.
- **`state_dict`** — An ordered dictionary mapping names to a model's parameter and buffer tensors
  (optimizers and schedulers have their own). It's what you save and load instead of pickling the
  whole object.
- **Static batching** — Grouping requests into a batch that runs until its longest member finishes.
  Short requests wait, and finished slots sit idle.
- **Static pickle scanning** — Inspecting a pickle's opcodes without loading it, to find dangerous
  imports.
- **Statistic** — A number computed from a sample (a mean, a failure rate, an accuracy), used to
  estimate the population value.
- **Statistical power (power)** — The probability that a test detects a real effect of a given size.
  Low power means real regressions slip through unnoticed.
- **Statistical reproducibility** — Getting results within the confidence interval on a rerun,
  rather than bit-identical numbers, which floating-point nondeterminism often prevents.
- **Step (iteration)** — One optimizer update, computed from one mini-batch. Training progress is
  usually counted in steps (or tokens) rather than epochs for large models.
- **Sticky PR comment** — One pull request comment that a workflow finds (by a hidden marker) and
  updates on every push, instead of posting a new comment each time. The course uses it to show the
  eval gate table.
- **Stop sequence** — A string, such as an end-of-turn marker, that ends generation as soon as it's
  produced.
- **Storage backend (Optuna)** — Where an Optuna study keeps its trials: in memory, or in a database
  such as SQLite or PostgreSQL. A database lets you resume a study and run workers on several
  machines against it.
- **Storage initializer** — KServe's init container that downloads the model from storage into a
  shared volume before the server starts.
- **`str` dtype (pandas)** — pandas 3's dedicated string dtype, which replaces the generic `object`
  dtype for text columns.
- **Straggler** — The slowest worker in synchronous distributed training. Every other GPU waits for
  it at each step, so one slow node slows the whole job.
- **Straight-through estimator** — A training trick that treats the non-differentiable rounding step
  as the identity when computing gradients, which makes QAT possible.
- **Stratified k-fold** — k-fold cross-validation that keeps the class ratio the same in every fold.
  The default for classification.
- **Stratified sample (stratified sampling)** — A sample that keeps the proportions of each group
  (such as labels or slices) the same as in the full set, so small but important groups are
  represented. Used for building evaluation sets.
- **Stratified split** — A train/test split that keeps the label proportions the same in each part.
  Important with imbalanced classes.
- **Streaming inference** — Making predictions continuously on events from a stream (such as Kafka),
  or returning a model's output incrementally as it's produced, as LLM servers do token by token.
- **Stride (convolution)** — How many positions a convolution filter moves at each step. A stride of
  2 roughly halves the output's width and height. (Different from array strides in memory.)
- **Strides** — How many bytes to jump in memory to move one step along each axis of an array. With
  the shape and dtype, they describe how to read the buffer; a transpose just swaps them.
- **Structure-aware chunking** — Splitting documents along their structure (headings, sections, code
  blocks) instead of at fixed lengths, so each chunk is a coherent unit.
- **Structured output** — Model output that must follow a machine-readable format such as JSON
  matching a schema, so software can consume it.
- **Sub-block scale and min** — The per-sub-block (16 or 32 weights) scale and offset inside a
  k-quant super-block, stored in 4–8 bits.
- **Sub-layer** — One of the two parts of a transformer block (attention or feed-forward), wrapped
  in a residual connection and normalization.
- **Subject claim** — The `sub` field of an OIDC token, which identifies the workload, such as
  `repo:ORG/REPO:environment:prod` for a GitHub Actions job. Trust policies match on it, so it
  decides which repository, branch or environment may deploy.
- **Subnormal number** — A float whose exponent field is all zeros. It gives up precision so that
  values can be even closer to zero, which fills the gap between zero and the smallest normal
  number.
- **Subword** — A unit between a character and a word; tokenizers use subwords to balance vocabulary
  size against sequence length.
- **Subword regularization** — Sampling different valid tokenizations of the same text during
  training (for example with SentencePiece's Unigram model), so the model becomes robust to
  segmentation.
- **Suffix decoding** — A model-free speculation method that drafts from suffix trees built over
  previous outputs. It's effective for repetitive agent workloads.
- **Super-block** — In k-quants, a group of 256 weights made of 8 or 16 sub-blocks. It stores a
  scale (and minimum) for the whole group, and the sub-block scales are themselves quantized against
  it.
- **Superficial alignment hypothesis** — The claim, from the LIMA paper (2023), that a model learns
  almost all its knowledge in pretraining and alignment mostly teaches format and style, so about
  1,000 carefully chosen examples can be enough.
- **Superiority test** — A test that requires the candidate to be significantly better than the
  baseline, not just not worse. Stricter than non-inferiority.
- **Supervised learning** — Learning from examples that come with correct answers (labels). Compare
  *unsupervised* and *self-supervised learning*.
- **Supply chain (software supply chain)** — Everything that goes into producing and delivering an
  artifact: source, dependencies, build system and distribution. For models it also covers training
  data and base models.
- **SwiGLU** — A gated feed-forward layer (SiLU(x·W₁) ⊙ x·W₃, then W₂) used by most modern LLMs
  instead of a plain multilayer perceptron (MLP) with GELU.
- **Symmetric quantization** — Quantization with zero-point fixed at 0 and the range set to
  ±max(|x|). It's simpler and faster, but wastes levels when values are skewed to one side.
- **Symmetry breaking** — Initializing weights randomly so units in the same layer start different.
  If they started identical, they'd receive identical gradients and stay identical forever.
- **Synthetic data** — Training or evaluation examples produced by a program or model rather than
  collected from real users; useful for coverage but prone to distribution shift and label errors.
- **System prompt** — The instruction message that frames a whole conversation; must match between
  training and serving.

## T

- **Tabular data** — Data in rows and columns with mixed numeric and categorical features, like a
  database table or spreadsheet. Gradient-boosted trees usually match or beat neural networks on it.
- **Tag (MLflow)** — A free-form key/value label on a run, registered model or version
  (`sweep=day16`). MLflow adds system tags such as the Git commit. Like labels on a Kubernetes
  object.
- **Tail latency (p50 / p95 / p99)** — The response time of the slowest requests: p99 is the time
  99% of requests beat. Averages hide tail latency, but users and SLOs feel it.
- **tanh (hyperbolic tangent)** — An S-shaped activation function with outputs between −1 and 1,
  centred on zero. Like sigmoid, it saturates for large inputs, so gradients vanish in deep stacks.
- **Target** — See *Label*.
- **Target (bundle)** — A named deployment environment in a bundle's `databricks.yml`, such as `dev`
  or `prod`, with its own workspace, mode, variables and identity. Like a per-environment values
  file. (Different from a prediction target; see *Label*.)
- **Target encoding** — Replacing a category with the average label for that category. Powerful, but
  it leaks the label unless computed inside cross-validation folds.
- **Target leakage** — A feature that is a consequence or proxy of the label, such as build duration
  (failed runs stop early). The most expensive form of data leakage. Catch it with single-feature
  AUC screening and fix it by dropping the feature.
- **Target model** — The large model whose output speculative decoding must reproduce. It checks the
  draft's tokens in one forward pass.
- **Target modules** — The named layers (e.g. q_proj, v_proj, or all linear layers) that receive
  LoRA adapters.
- **`target_delimiter`** — The lm-evaluation-harness task setting for the string between the
  question context and each answer choice (a space by default). A mismatch with how the model was
  trained can change scores.
- **Task arithmetic** — Merging models by adding scaled task vectors to a base model (θ_base + λ·Σ
  τ_i).
- **Task config (lm-eval)** — A YAML file defining an lm-evaluation-harness task: dataset, prompt
  template, answer choices or generation settings, filters and metrics.
- **Task vector** — The difference between fine-tuned and base weights; adding, scaling or combining
  task vectors edits what a model can do.
- **Task-calibrated importance matrix** — An imatrix computed from the task's own training prompts
  rather than generic text.
- **Teacher / student** — In distillation, the larger or better model whose outputs are imitated
  (teacher) and the smaller model being trained (student).
- **Teacher forcing** — Training a sequence model on the true previous tokens instead of its own
  predictions, so every position in a sequence trains in parallel.
- **Temperature** — A sampling setting that sharpens (low) or flattens (high) the next-token
  probability distribution. Low means more deterministic; high means more varied.
- **Temperature scaling** — A calibration fix that divides a trained model's logits by one number T,
  fitted on validation data. It changes confidence but not the ranking, so accuracy and AUC stay the
  same.
- **Templated generation** — Producing synthetic examples by filling slots in hand-written
  templates; cheap, controllable and low-diversity.
- **Temporal leakage** — Training on information from after the prediction time, for example a
  random split across a year or a 7-day failure count that includes the current day. Fix it with
  time-based splits and point-in-time-correct features.
- **Tensor** — A multi-dimensional array (scalar, vector, matrix, or higher). It's PyTorch's core
  data structure; same idea as a NumPy array, plus GPU support and autograd.
- **Tensor core** — Specialised matrix-multiply hardware on NVIDIA GPUs that runs low-precision
  formats (FP16, BF16, TF32, FP8, INT8) many times faster than the general-purpose cores. Mixed
  precision exists largely to use them.
- **Tensor info (descriptor)** — A GGUF header record giving a tensor's name, shape, data type and
  byte offset in the data section.
- **Tensor parallelism** — Splitting individual weight matrices across GPUs so each computes part of
  every layer; needs fast interconnect.
- **TensorRT** — NVIDIA's inference optimizer and runtime for its GPUs. It compiles a model into an
  engine with fused kernels and lower precision; it's available as an ONNX Runtime execution
  provider and inside serving stacks.
- **TensorRT-LLM** — NVIDIA's open-source LLM inference library. It provides optimized kernels,
  FP8/FP4 support, in-flight batching and a PyTorch-based runtime, for NVIDIA GPUs only.
- **Term saturation** — In BM25, the diminishing benefit of a word appearing many times in a
  document: the tenth occurrence adds much less than the first. Controlled by the k₁ parameter.
- **Test set** — Data held back until the very end to estimate real-world performance once. If you
  tune against it, it stops being a test set.
- **Test-once discipline** — Using the test split for a single final measurement per release
  decision, after all choices are made on the eval split, so the test score stays an unbiased
  estimate.
- **Text generation (tg)** — Producing output tokens one at a time, also called decode. Each step
  reads all the weights, so it's usually limited by memory bandwidth.
- **TF-IDF (term frequency–inverse document frequency)** — A classic text representation that
  weights each word by how often it occurs in a document and how rare it is across all documents.
  Fast, transparent and a strong baseline for search and classification.
- **TFLOP/s** — Trillions of floating-point operations per second. See *FLOP / FLOP/s*.
- **Thread pool** — A fixed set of worker threads that run tasks. FastAPI runs plain (non-async)
  endpoint functions in one, so blocking model calls don't freeze the event loop.
- **3D parallelism** — Combining data, tensor and pipeline parallelism to train the largest models
  across thousands of GPUs.
- **Three-level namespace** — Unity Catalog's `catalog.schema.object` naming for tables, volumes and
  registered models, for example `workspace.ml.ci_failure_model`.
- **Three-pass method (three-pass reading method)** — S. Keshav's way to read a paper: a 5–10 minute
  skim (title, abstract, headings, conclusion), a careful read of the body and figures, then a deep
  pass that virtually re-implements it. After the first pass, answer the "five Cs": category,
  context, correctness, contributions and clarity.
- **Threshold margin** — Setting gate thresholds a little below the reference run's scores, so
  normal run-to-run noise doesn't fail the gate but real regressions do.
- **`tie_word_embeddings`** — A configuration flag meaning the input embedding and the LM head share
  one weight matrix. It saves vocabulary × width parameters, which is a big share of a small model.
- **Tied embeddings** — Using the same matrix for input token embeddings and the output projection
  (LM head). It saves parameters, and it means quantizing that one tensor affects both ends of the
  model.
- **Tiered evals** — Running cheap, fast evals on every pull request and expensive, thorough ones on
  merge or nightly, so cost matches the risk of each change.
- **TIES-Merging** — A merge method that trims each task vector to its largest entries, elects a
  sign per parameter, and averages only the entries that agree, reducing interference.
- **Time travel** — Reading a Delta table as it was at an earlier version or timestamp (`VERSION AS
  OF`). It lets a training run record exactly which data it saw.
- **Time-based split** — Training on earlier data and testing on later data, mimicking how the model
  will actually be used. Random splits on time-ordered data are a form of leakage.
- **Time-slicing (GPU)** — Advertising one GPU as several schedulable replicas that take turns.
  There's no memory or fault isolation between them.
- **`TimeSeriesSplit`** — scikit-learn's cross-validation splitter for time-ordered data: each fold
  trains on earlier data and validates on the period that follows.
- **Token / tokenization** — LLMs read and write text as tokens (common words, word pieces or bytes).
  A tokenizer converts text to a sequence of token IDs and back.
- **Token budget (`max_num_batched_tokens`)** — vLLM's cap on the number of tokens processed per
  scheduler step, across prefill chunks and decodes.
- **Token ID** — The integer a tokenizer assigns to each token; it's the row index into the model's
  embedding table. The same text gets different IDs under different tokenizers.
- **Token rate limiting (`llm-token-limit`)** — Azure API Management's policy that limits tokens
  (not just requests) per key per minute.
- **Tokenizer** — The component that converts text into token IDs and back, using a fixed vocabulary
  and algorithm (BPE, WordPiece or Unigram). A model only works with the tokenizer it was trained
  with. See *Token / tokenization*.
- **Tokens per parameter** — Training tokens divided by parameters. Chinchilla found about 20 to be
  compute-optimal; modern small models are trained far beyond that.
- **Tokens per second per dollar** — Throughput divided by hourly cost, a hardware-comparison
  metric.
- **Tokens seen** — The total number of training tokens processed so far (steps × batch size ×
  sequence length). A more comparable measure of training progress than steps or epochs.
- **Tolerance** — How much worse a candidate may be on a metric before an eval gate or promotion
  rejects it. Size it from the noise (for example with a paired bootstrap), or the gate fails at
  random.
- **Tool calling (function calling)** — A model emitting a structured request to call a named
  function with arguments, which the application executes and feeds back.
- **Tool-aware chat template** — A chat template that knows how to render tool definitions (usually
  JSON Schemas) and tool calls and results into the prompt in the format the model was trained on.
- **Top-1 agreement** — The share of positions where a quantized model's most likely next token
  matches the original model's. It's a cheap measure of behaviour drift.
- **Top-k / top-p (nucleus) sampling** — Restricting next-token sampling to the k most likely tokens,
  or to the smallest set whose probabilities add up to p.
- **Top-k routing** — The MoE router choosing the k highest-scoring experts for each token and
  mixing their outputs by the router's weights.
- **Top-k sampling** — Sampling the next token from only the k most likely candidates, renormalized.
  It cuts off the unreliable long tail.
- **Top-layer LoRA** — Applying LoRA adapters only to the last few transformer layers. It's cheaper
  to train and suits CPU-scale fine-tuning.
- **Topological order** — An ordering of a graph's nodes in which every node comes after the nodes
  it depends on. The forward pass runs in this order and backpropagation in reverse. Like the order
  Terraform or a build system resolves dependencies.
- **`torch.autocast`** — A PyTorch context manager that runs eligible operations (such as matrix
  multiplies) in FP16 or BF16 automatically, while keeping precision-sensitive ones (such as
  reductions and losses) in FP32.
- **`torch.autograd.Function`** — The PyTorch class for defining a custom operation with your own
  `forward` and `backward` methods. Test any such function with `gradcheck`.
- **`TorchDistributor`** — A PySpark class (`pyspark.ml.torch.distributor`) that launches a PyTorch
  training function across a Spark cluster's workers. On Databricks it needs a classic GPU cluster.
- **`torchrun`** — PyTorch's launcher for distributed jobs. It starts one process per GPU, sets
  environment variables such as `RANK` and `WORLD_SIZE`, and can restart failed workers.
- **TorchScript exporter** — PyTorch's older, tracing-based ONNX exporter, now deprecated. It
  records the operations from one example run, so data-dependent control flow is silently frozen.
- **ToS (Terms of Service)** — The contractual terms of a model or data provider; several
  frontier-model ToS forbid using outputs to train competing models.
- **Total vs active parameters** — In MoE models, all experts must be in memory (total), but each
  token only uses a few (active); compute scales with active parameters, memory with total.
- **Toxicity classifier** — A model that scores text for insults, threats, harassment and similar
  harms; used to measure how often a model produces toxic output.
- **TPE (Tree-structured Parzen Estimator)** — Optuna's default Bayesian optimization sampler. It
  models which hyperparameter values appear in good trials versus bad ones and proposes values where
  the ratio is highest.
- **TPOT / TTFT (Time Per Output Token / Time To First Token)** — The two key LLM serving latencies:
  how long until the first token appears (dominated by queueing and prefill), and the average gap
  between later tokens (dominated by decode), computed as (end-to-end time − TTFT) ÷ (output tokens
  − 1).
- **Trace (LLM application)** — A record of one request's path through a system as a tree of spans
  with timings. In an LLM application the spans are model calls, retrieval and tool calls, with
  their inputs and outputs.
- **Trace context (`traceparent`)** — The W3C standard HTTP header that carries a trace ID and
  parent span ID between services, so their spans join into one end-to-end trace.
- **Tracking URI (MLflow)** — Where the MLflow client sends runs: a server URL or a local store such
  as `sqlite:///mlflow.db`. If it's unset, MLflow 3 writes to `mlflow.db` in the current directory,
  so set it explicitly.
- **`train()` / `eval()` mode** — A switch on an `nn.Module` that changes how layers such as dropout
  and batch normalization behave. `eval()` turns dropout off and uses running statistics; it doesn't
  turn off gradient tracking (use `no_grad` for that).
- **Train-test contamination** — The same or near-duplicate examples appear in both training and
  evaluation data, for example re-runs of the same commit. Fix it by de-duplicating and splitting by
  group.
- **Train/validation/test split** — Train: fit parameters. Validation: choose hyperparameters and
  models. Test: final, untouched estimate of real-world performance.
- **Trainer (Lightning)** — PyTorch Lightning's object that runs the training loop: epochs, devices,
  precision, checkpointing, logging and callbacks. (Hugging Face `transformers` has a similar
  `Trainer`.)
- **Training** — Fitting a model's parameters to data by minimizing a loss. It's the "build" of ML.
- **Training compute (C ≈ 6ND)** — Training a dense transformer takes roughly 6 FLOPs per parameter
  per token (2 for the forward pass, 4 for the backward pass), so C ≈ 6 × parameters × training
  tokens.
- **Training error** — A model's error on the data it was fitted to. Always optimistic; compare
  *generalization error*.
- **Training manifest** — A JSON record of everything needed to reproduce a training run: base model
  revision, data hashes, configuration, seed, loss curve and time.
- **Training set** — The data the model's parameters are fitted on.
- **Training-serving skew** — See *Training–serving skew*.
- **Training–serving skew** — When features are computed differently in training and production, so
  the model sees different inputs live than it learned from. A classic silent failure.
- **Trajectory** — The sequence of parameter values gradient descent visits. Plotting it shows
  convergence, zigzags or divergence.
- **Transaction log (Delta)** — The `_delta_log` folder of ordered commit files that records which
  Parquet files make up each version of a Delta table. It gives atomic commits and time travel, much
  like a database's write-ahead log or a Git history.
- **Transfer learning** — Starting from a model pretrained on a large dataset and adapting it to your
  task. Almost always beats training from scratch on small data.
- **Transformer (KServe)** — An optional KServe component that runs pre- and post-processing in
  front of the predictor. (Not the neural-network architecture or the scikit-learn class.)
- **Transformer (neural network architecture)** — The neural network architecture behind modern
  LLMs, built from stacked attention and MLP blocks with residual connections and normalization. Not
  the same as a scikit-learn *transformer*.
- **Transformer (scikit-learn)** — A preprocessing object (scaler, encoder, imputer) with `fit`
  (learn statistics from training data) and `transform` (apply them). Not the neural network
  architecture.
- **Transformer block** — The repeated unit of a transformer: an attention sub-layer and a
  feed-forward sub-layer, each with normalization and a residual connection. Models stack dozens of
  identical blocks.
- **Transformers flavour (MLflow)** — MLflow's flavour for Hugging Face `transformers` models and
  pipelines, including PEFT adapters, so they can be logged, versioned and served like any other
  MLflow model.
- **Translation equivariance** — Shifting the input shifts a convolution's output by the same
  amount, so a pattern is detected wherever it appears.
- **Transparency log** — An append-only, publicly auditable log of signatures (Sigstore's is called
  Rekor). Anyone can check that a signature was recorded and when; nobody can quietly remove an
  entry. Infra analogy: Certificate Transparency for TLS certificates.
- **Transpose** — Flipping a matrix over its diagonal so rows become columns: shape (m × n) becomes
  (n × m). `A.T` in NumPy.
- **Triton Inference Server** — NVIDIA's open-source multi-framework model server with dynamic
  batching, model ensembles and GPU optimization. (Not to be confused with OpenAI's Triton language
  for writing GPU kernels.)
- **TRL (Transformer Reinforcement Learning)** — Hugging Face library for post-training
  transformers: SFTTrainer, DPOTrainer, GRPOTrainer and related configs.
- **`trtllm-serve`** — TensorRT-LLM's command that starts an OpenAI-compatible server.
- **True positive (TP) / true negative (TN)** — Correctly flagged failures, and correctly cleared
  passing runs.
- **`trust_remote_code`** — A Hugging Face flag that allows running Python code shipped with a model
  repo. Treat it like running an untrusted script.
- **Trusted builder** — A build or signing workflow that callers can't influence, typically a shared
  reusable workflow, so an attestation's claims reflect vetted steps. GitHub's route to SLSA Build
  Level 3.
- **Two-stage retrieval** — A fast first stage (BM25 or dense retrieval) fetches candidates, then a
  slower reranker orders the top few dozen.

## U

- **Underfitting** — When a model is too simple, or trained too little, to capture the real pattern.
  Training and validation scores are both poor.
- **Unified KV cache** — llama-server's `--kv-unified` mode, where all slots share one KV-cache
  buffer instead of each getting a fixed share of the context.
- **Unified memory** — Apple Silicon's shared CPU/GPU memory pool. A Mac with 64 GB can hold models
  that would need a large discrete GPU elsewhere.
- **Unigram baseline** — A language-model baseline that predicts each token from its overall
  frequency, ignoring context. The loss a model must beat to show it's using context at all.
- **Unigram language model (tokenizer)** — A tokenizer that starts from a large vocabulary and
  prunes the pieces that matter least to the corpus likelihood; it can pick among several
  segmentations of the same text.
- **Unit vector** — A vector of length 1. Embedding models often normalize vectors to unit length so
  only direction matters.
- **Unity Catalog** — Databricks' governance layer for data and AI assets: tables, volumes, features
  and registered models, with permissions and lineage.
- **Universal approximation theorem** — The result that a network with one hidden layer and enough
  units can approximate any continuous function on a bounded range as closely as you like. It says
  such a network exists, not that training will find it or how big it must be.
- **Unjudged documents** — Retrieved documents that have no relevance label. Treating them as
  irrelevant penalizes a system for finding good results that nobody labelled.
- **Unrolling** — Viewing an RNN applied over T time steps as a T-layer network whose layers share
  weights. It shows why long sequences behave like very deep networks.
- **Unsupervised learning** — Finding structure in data without labels: clustering, dimensionality
  reduction, anomaly detection.
- **Update-to-weight ratio** — The size of one optimizer update relative to the size of the weights
  it changes. A rule of thumb is about 1e-3: much smaller means the layer isn't learning, much
  larger means instability.
- **Upstream gradient** — The gradient of the loss with respect to a node's output, arriving from
  later in the graph during the backward pass. Multiplying it by the node's local derivative gives
  the gradient to pass further back.
- **UTF-8** — The dominant text encoding, using one byte for ASCII and two to four for other
  characters. Byte-level tokenizers start from UTF-8 bytes, which is why non-English text often
  costs more tokens.
- **Utilization (utilisation)** — The fraction of time a resource, such as a server or GPU, is busy.
  As it approaches 100%, queues and tail latency grow sharply, so you plan capacity well below that.
- **uv** — A fast Python package and project manager (from Astral) that handles Python versions,
  virtual environments, dependencies and lockfiles.
- **`uv.lock`** — uv's lockfile. See *Lockfile*.

## V

- **`VACUUM`** — A Delta command that permanently deletes data files no longer referenced by the
  table and older than a retention period. It saves storage but limits how far back time travel can
  go.
- **Validation curve** — A plot of training and validation scores as one hyperparameter varies. It
  shows where a model moves from underfitting to overfitting.
- **Validation set** — Data held out from training and used to compare models and tune
  hyperparameters.
- **Vanishing activations / exploding activations** — Activations that shrink towards zero or grow
  without bound layer by layer because weights are initialized at the wrong scale. Xavier and He
  initialization prevent this.
- **Vanishing gradient / exploding gradient** — Gradients that shrink (vanish) or grow (explode)
  exponentially as they pass back through many layers or time steps. Vanishing stalls learning in
  early layers; exploding causes loss spikes or NaN. Fixes include good initialization, ReLU-family
  activations, normalization, residual connections and gradient clipping.
- **Variance (statistical)** — How spread out values are around their mean. In the bias–variance
  sense: how much a model's predictions change when trained on a different sample (overfitting).
- **Vector** — An ordered list of numbers. In ML, each example (a CI run, a word) becomes a vector of
  features or an embedding.
- **Vector database** — A database optimized for storing embeddings and finding the nearest
  neighbors of a query vector quickly. The retrieval half of RAG.
- **Vectorization** — Replacing Python loops with whole-array operations that run in optimized
  native code. It's often 10–100× faster, and essential on GPUs.
- **Verbosity bias** — An LLM judge's tendency to prefer longer responses regardless of quality.
- **Video Overview (Gemini Notebook)** — A narrated, slide-style video generated from a notebook's
  sources by Gemini Notebook.
- **View / copy (array)** — A view is a new array header (shape and strides) over the same memory
  buffer, so writing through it changes the original; a copy has its own buffer. Slicing and
  transposing give views; fancy indexing gives copies. PyTorch tensors behave the same way (`view`,
  `transpose`, `clone`).
- **Violation budget** — The fraction of behavioural test cases allowed to fail before the whole
  test fails (for example 5%), since models are statistical and a single counterexample isn't always
  a bug.
- **Virtual environment (venv)** — A directory (usually `.venv/`) with a link to a Python
  interpreter and its own installed packages, so each project gets its own versions. It isolates
  Python packages only, not OS libraries or GPU drivers; dev containers cover those.
- **vLLM** — A high-throughput open-source LLM inference and serving engine (PagedAttention,
  continuous batching, an OpenAI-compatible API). The de facto standard for GPU LLM serving.
- **`vllm bench serve`** — vLLM's built-in serving benchmark command (it replaced
  `benchmark_serving.py`).
- **`VLLM_CPU_KVCACHE_SPACE`** — The environment variable that sets the KV-cache size in GiB for
  vLLM's CPU backend.
- **VNNI (Vector Neural Network Instructions)** — Intel and AMD CPU instructions (part of AVX-512
  and AVX-VNNI) for fast 8-bit multiply-accumulate. Without them, INT8 inference may be slower or
  less accurate.
- **Vocabulary (vocab)** — The fixed set of tokens a tokenizer can produce, each with an ID. Its
  size (for example 49,152 for SmolLM2) sets the size of the embedding table and the output layer.
- **VRAM (Video Random-Access Memory)** — GPU memory. For LLMs, VRAM capacity (weights plus KV cache)
  and bandwidth usually set the limits.

## W

- **W8A16 (weight-only FP8)** — 8-bit weights with 16-bit activations. It halves weight memory with
  almost no accuracy loss.
- **W8A8 / W4A16** — Shorthand for weight and activation precision. W8A8 means 8-bit weights and
  8-bit activations; W4A16 means 4-bit weights and 16-bit activations.
- **Waiver** — A recorded exception to one failing release-gate check, with a reason, an owner and a
  follow-up. The harness refuses waivers for checks that aren't failing.
- **Warm-up (warmup, learning-rate warm-up, model warm-up)** — (1) In training: ramping the learning
  rate up from near zero over the first steps to avoid unstable early updates. (2) In serving:
  sending a few dummy requests after a model loads, so one-off costs such as kernel compilation,
  CUDA graph capture and cache filling happen before real traffic arrives; readiness should wait for
  it.
- **Warmup-stable-decay (WSD)** — A learning-rate schedule that ramps up, holds steady, then decays
  quickly at the end; it lets a run be extended without restarting the schedule.
- **Wasserstein distance (earth mover's distance)** — How much probability mass must move, and how
  far, to turn one distribution into another. Unlike a p-value, it's measured in the feature's own
  units, so its size is interpretable.
- **Weight decay** — A regularization term that pulls weights toward zero each update, closely
  related to L2 regularization. AdamW is Adam with properly decoupled weight decay.
- **Weight fingerprint** — A short hash of a model's weight files. It identifies the model by
  content rather than by name, so two versions with the same name can't be confused.
- **Weight sharing** — Using the same weights at every position (convolutions across space, RNNs
  across time). It cuts the parameter count dramatically and builds in the assumption that a pattern
  means the same thing anywhere.
- **Weight tying** — Using the same matrix for the input token embedding and the output projection
  to logits, which saves parameters.
- **Weight-only quantization** — Storing weights in low precision while doing the arithmetic in
  16-bit. It speeds up memory-bound decoding without the accuracy risk of quantizing activations.
- **Weighted rubric** — A scoring scheme where each criterion has levels with clear descriptions and
  a weight reflecting its importance, so a self-assessment has to cite evidence for each level
  claimed.
- **Weights** — The learned parameters of a model. Physically, the large arrays of numbers stored in
  files like `model.safetensors`, `model.onnx` or `model.gguf`.
- **Weights / KV cache / activations (serving memory)** — The three consumers of accelerator memory
  when serving. Weights are fixed, the KV cache grows with tokens × concurrent requests, and
  activations are temporary working memory.
- **`weights_only` (torch.load)** — A `torch.load` option, on by default since PyTorch 2.6, that
  loads only tensors and allow-listed types instead of running arbitrary pickle code.
- **Wheel** — A pre-built binary Python package (`.whl`) whose filename states the Python version,
  OS and CPU it was built for. The scientific Python stack arrives as wheels of compiled C, C++,
  Fortran or CUDA code.
- **Width and depth** — Width is the number of units in a layer; depth is the number of layers. Both
  raise capacity, but depth lets a network compose simple features into complex ones.
- **Wilson interval (Wilson confidence interval)** — A confidence interval for a proportion such as
  accuracy that stays sensible near 0 and 1, unlike the simple p ± 1.96·SE.
- **Window function** — A SQL or DataFrame function computed over a related set of rows, such as
  each repository's previous runs ordered by time, without collapsing them into one row. Used for
  rolling and lag features; the window must end before the prediction time to avoid leakage.
- **Winner's curse** — When you pick the best of many configurations by validation score, that score
  is biased upward because the winner was selected partly for luck. Defence: score only the final
  choice on an untouched test set.
- **WordPiece** — A subword tokenizer (used by BERT) that picks merges by how much they raise the
  training data's likelihood, not by raw pair frequency; non-initial pieces are marked `##`.
- **Workspace (Databricks)** — One Databricks environment, with its own URL, where you run
  notebooks, jobs and experiments. An account can have several, for example per region or per team.
- **World size** — The total number of processes (usually one per GPU) in a distributed training
  job.
- **Write-up** — The capstone's written report: problem, design, evidence, results, costs, risks and
  next steps.

## X–Z

- **Xavier (Glorot) initialization** — Drawing initial weights with variance about 2 / (fan_in +
  fan_out), which keeps activation variance roughly constant across layers for tanh or sigmoid
  networks.
- **XGBoost (eXtreme Gradient Boosting)** — A fast, widely used gradient-boosted trees library.
  Frequently the strongest model on tabular data.
- **z-score** — A value's distance from its column's mean in standard deviations, (x − μ) / σ. A
  z-score of +2 means two standard deviations above typical.
- **ZeRO (Zero Redundancy Optimizer)** — DeepSpeed's data-parallel memory optimisation: stage 1
  shards optimizer states, stage 2 also gradients, stage 3 also the parameters.
- **ZeRO-Offload** — Moving optimizer states (and optionally parameters) to CPU RAM or NVMe to fit
  larger models on fewer GPUs, at the cost of speed.
- **Zero-point / scale (quantization)** — The two numbers that map a range of real values onto a
  small integer range: real ≈ scale × (integer − zero_point). The scale is the step size between
  neighbouring integer levels; the zero-point is the integer that represents real 0.0, which lets an
  asymmetric range use every level.
- **Zero-shot / few-shot** — Asking a model to do a task with no examples (zero-shot) or a handful of
  examples in the prompt (few-shot), without any training.
- **Zigzag (gradient descent)** — The path gradient descent takes on an ill-conditioned loss
  surface: bouncing across a narrow valley while creeping along it.
- **ZipMap** — An `ai.onnx.ml` operator that skl2onnx adds by default to turn class probabilities
  into a list of dictionaries. Most serving code wants a plain array, so it's usually disabled
  (`zipmap=False`).
