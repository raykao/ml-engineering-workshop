# Day 1 — The ML landscape for an infrastructure engineer

> **Month 1 · Week 1 · Session 1 of 120** · ~2 hours
> **Prerequisites:** None. You need a laptop with Git, the GitHub command-line interface (CLI, `gh`) and an internet connection.
> **You will leave with:** a working copy of the course, a first trained model on the continuous integration (CI) runs dataset, and a mental map of the whole machine learning (ML) stack you will build over the next six months.

## Learning objectives

- **Explain** what machine learning is, and isn't, by contrasting learned rules with rules you write yourself.
- **Distinguish** supervised, unsupervised, self-supervised and reinforcement learning, and training from inference.
- **Map** the model lifecycle onto the software development lifecycle (SDLC) and onto infrastructure concepts you already use, and name three places where the analogy breaks.
- **Run** a ~10-line model on the course dataset and explain why its headline accuracy is misleading.
- **Describe** the stack this course covers, from data to serving, and where each month fits.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Baseline questions: what do you already believe about ML? |
| 0:10–0:50 | Learn | What ML is, the four learning paradigms, training vs inference, the lifecycle, the stack |
| 0:50–1:45 | Build | Course setup, first model in ~10 lines, why it's naive |
| 1:45–2:00 | Reflect | Check your understanding + start your journal + NotebookLM |

## Warm-up (10 min)

There's no previous session to recall, so start by writing down what you believe *today*. You'll
revisit these answers on Day 20 and Day 60. Spend two or three minutes on each, without searching.

1. In one sentence, what is the difference between a program and a model?
2. You've seen production ML systems from the platform side: graphics processing unit (GPU) node pools, inference endpoints,
   Azure Machine Learning workspaces. What was the hardest operational problem you saw, and was
   it an infrastructure problem or an ML problem?
3. If a model is 95% accurate, is it a good model? What else would you want to know?
4. Where do you think a model's "knowledge" physically lives once training has finished?

<details>
<summary>Reference answers (compare after today's session)</summary>

1. A program encodes rules a human wrote. A model encodes rules an algorithm *found* in data,
   stored as numbers. Both run as code at inference time.
2. There's no single right answer. Common ones: cold starts from multi-gigabyte model downloads,
   GPU memory limits, and "the model got worse and nobody noticed". The last one is an ML problem
   that looks like an infrastructure problem.
3. Not necessarily. If 95% of cases belong to one class, always guessing that class is 95%
   accurate and completely useless. You'd want the baseline, the cost of each kind of error and
   performance on the cases you care about. You'll see exactly this in today's lab.
4. In the **weights**: arrays of numbers saved to a file (a few kilobytes for today's model,
   hundreds of gigabytes for a large language model). The code that uses them (the architecture)
   is usually small and generic.

</details>

## Learn (40 min)

### Written rules vs learned rules

You already write classifiers. A branch-protection rule, an alert threshold in Prometheus or a
`ValidatingAdmissionPolicy` that rejects pods without resource limits all take an input and
decide something about it. In each case *you* wrote the rule:

```python
def will_fail(run):
    return run.lines_changed > 1000 and run.tests_changed == 0
```

**Machine learning (ML)** turns this around. You don't write the rule. You collect examples of
inputs together with the outcome you care about, pick a *family* of possible rules, and let an
algorithm search that family for the member that best fits the examples. The result of that
search is a **model**: a function from inputs to outputs whose behaviour was fitted to data.

```mermaid
flowchart LR
  subgraph Traditional software
    R[Rules you write] --> P1[Program]
    D1[Input data] --> P1
    P1 --> O1[Output]
  end
  subgraph Machine learning
    D2[Example inputs] --> T[Training algorithm]
    A[Known outputs] --> T
    T --> M[Model = learned rules]
    D3[New input] --> M
    M --> O2[Predicted output]
  end
```

That inversion has consequences you'll feel all course:

- **The rules are only as good as the examples.** If the training data never contains a
  Windows runner building Rust, the model has no basis for predicting that case.
- **The rules are statistical.** A model outputs "this run has a 73% chance of failing", not a
  verdict. Somebody still has to decide what to do at 73%. That's a product decision, not a
  modelling one (Day 12).
- **The rules are hard to read.** A tree ensemble with 49 trees or a neural network with 8
  billion numbers doesn't come with a design doc. You'll learn to inspect models from the
  outside: metrics, slices and explanations.

**When not to use ML.** If you can write the rule down and it holds, write it down. It's cheaper,
deterministic, testable and explainable. ML earns its keep when the rule is real but too
complex or too fuzzy to write: spam filtering, image recognition, predicting which of today's
20,000 CI runs is likely to fail. A useful test is "could a domain expert do this from the same
inputs, given enough time?" If yes, there's probably learnable signal. If even an expert would be
guessing, a model will be too.

ML is also not magic and not one thing. "Artificial intelligence (AI)" in marketing covers everything from a logistic
regression (a few dozen numbers, trains in milliseconds) to a frontier large language model
(LLM; hundreds of billions of numbers, trained for months on thousands of GPUs). The core ideas
in this course apply to both. The engineering scale is what changes.

### The four ways a model learns

Every learning setup answers one question: *where does the feedback come from?*

| Paradigm | Feedback signal | Example | In this course |
| --- | --- | --- | --- |
| **Supervised learning** | A known correct answer (a **label**) for every training example | Predict `failed` (0/1) from features of a CI run | Months 1–3 |
| **Unsupervised learning** | No labels; the algorithm finds structure on its own | Cluster CI runs into groups that behave alike; flag anomalous runs | Glimpses in Months 1–3 |
| **Self-supervised learning** | Labels manufactured from the data itself | Hide the next word of a sentence and predict it. This is how LLMs are pretrained | Month 4 |
| **Reinforcement learning (RL)** | A reward signal after taking actions | A policy that learns which actions earn reward; RL from human feedback tunes chat models | Month 5 (overview) |

Some vocabulary you'll use daily:

- A **feature** is one input variable: `lines_added`, `runner_os`, `hour_of_day`.
- The **label** (or **target**) is what you want to predict: `failed`.
- In supervised learning, predicting a category is **classification**. Our task is binary
  classification: fail or pass. Predicting a number (build duration, cost) is **regression**.

Self-supervised learning deserves a second look because it drives the LLM half of this course.
The trick is that the internet doesn't need human labelling to become training data. Every
sentence already contains its own "answer": the next word. That's why LLMs can train on trillions
of words. Supervised learning, by contrast, is bottlenecked on labels, which are often expensive.
In our case they're cheap and automatic: GitHub records whether every run failed.

### Training vs inference

There are two very different phases in a model's life:

- **Training** is the search. The algorithm repeatedly looks at examples, measures how wrong its
  current guesses are, and adjusts the model's numbers to be less wrong. It's compute-heavy,
  happens occasionally (hourly to yearly), and produces an artifact.
- **Inference** is using the artifact: feed in a new input, get a prediction. It's usually much
  cheaper per call, happens constantly, and has latency and availability requirements like any
  other service.

| | Training | Inference |
| --- | --- | --- |
| Infra analogy | `docker build` / a compile step | the running container |
| Frequency | occasional, batch | continuous, per request |
| Bottleneck | total compute (hours of GPU time) | latency, throughput, memory |
| Failure mode | bad model, wasted compute | slow or wrong responses in production |
| Who cares most | ML engineers, data scientists | platform and site reliability engineering (SRE) teams, users |

Most of your prior experience lives in the right-hand column, which is a real advantage for
Months 3 and 6. Most of the *new* material is in the left-hand column.

### A model is architecture + weights

A trained model has two parts:

- The **architecture** is the shape of the function: "a weighted sum of the inputs squashed into
  the range 0 to 1" (logistic regression), "a set of decision trees whose outputs are added up"
  (gradient boosting), or "32 transformer blocks stacked on top of each other" (an LLM). It's code,
  and it's usually generic and small.
- The **weights** (also called **parameters**) are the numbers inside that function that training
  chose. Logistic regression on three features has four of them. Llama-class LLMs have billions.

**In production:** this split is why model files look the way they do. A `.safetensors` or `.gguf`
file is mostly weights. An ONNX (Open Neural Network Exchange) file packages the architecture as a
graph *and* the weights. A `model.pkl` file from scikit-learn is a pickled Python object containing
both, which is convenient and a security risk (Day 41). When a platform team says "the model is 14
GB", they mean the weights.

The analogy you'll reach for is **weights ≈ compiled binary, training ≈ build**. It's a good one:
weights are an opaque artifact produced by a build-like process from source inputs, and you version,
sign, store and deploy them like binaries. Keep an eye on where it breaks (below).

A **hyperparameter** is a setting you choose *before* training that shapes the search: how many
trees, how fast to learn, how much to penalize complexity. Hyperparameters are like build flags.
Weights are like the output of the build.

### The model lifecycle, mapped to what you know

Here is the lifecycle of a production model. Every stage has an equivalent you've operated before.

```mermaid
flowchart LR
  F[1. Problem framing] --> D[2. Data]
  D --> T[3. Training]
  T --> E[4. Evaluation]
  E -->|good enough| P[5. Packaging]
  E -->|not yet| D
  P --> S[6. Serving]
  S --> M[7. Monitoring]
  M -->|drift / decay| R[8. Retraining]
  R --> D
```

| ML stage | What happens | SDLC / infra equivalent |
| --- | --- | --- |
| 1. Problem framing | Define the prediction, *when* it's made, what action it drives, what errors cost | Requirements, SLOs (service-level objectives) |
| 2. Data | Collect, clean, label, version, split | Source code + dependencies |
| 3. Training | Fit weights to data | Build / compile |
| 4. Evaluation | Measure quality on data the model never saw | Test suite, quality gate |
| 5. Packaging | Serialize weights + preprocessing + metadata; register a version | Build artifact, container image, registry push |
| 6. Serving | Expose predictions via batch job, application programming interface (API) or edge device | Deploy, rollout, scale |
| 7. Monitoring | Track inputs, outputs, latency, and quality over time | Observability: metrics, logs, traces |
| 8. Retraining | Rebuild on fresh data when quality decays | Rebuild on dependency updates; Dependabot for models |

You'll build each stage this month at small scale, then rebuild most of them at production scale
in Month 3 and again for LLMs in Months 5–6. The tools map nicely too: an **experiment tracker**
(MLflow) is your build log, a **model registry** is your container registry with movable tags,
and **evals** are your test suite.

### Where the analogy breaks

The mapping above will speed you up. These three differences will trip you up if you forget them.

**1. Data is code.** In software, the behaviour of a binary is determined by its source. In ML,
the behaviour of the model is determined mostly by its *training data*. The training script
might be 50 lines that never change. Change one column's meaning upstream and you've shipped a
different program with no code diff. So data needs everything code gets: versioning (Day 18),
review, tests (Day 52) and provenance. The famous Google paper *Hidden Technical Debt in Machine
Learning Systems* calls this "data dependencies cost more than code dependencies".

**2. Builds are nondeterministic by default.** Training involves randomness: random initial
weights, random shuffling, random train/test splits, nondeterministic GPU kernels. Two runs of
the same script on the same data can produce slightly different models with slightly different
scores. Reproducibility is achievable (seeds, pinned environments, versioned data) but you have to
engineer it, which is what Week 4 is about. It also means "the score went from 0.712 to 0.709"
might be noise rather than a regression. Day 51 covers how to tell.

**3. Models degrade silently.** A deployed binary does the same thing on day 300 as on day 1. A
deployed model does the same *computation*, but the world it models moves: new repos, new
languages, a new runner image. Its predictions get worse while every health check stays green: no
exceptions, no latency spike, 200 OK. This is **drift**, and it's the ML equivalent of
configuration drift with no reconciler watching. Catching it needs monitoring of *data and quality*,
not just of the service (Day 53).

There's a fourth, subtler one: **the test set is precious**. In software you can run your tests a
million times. In ML, every time you look at your held-out evaluation data and change something in
response, you leak a little information about it into your choices, and your measured score drifts
optimistic. Day 11 makes this concrete.

### The stack this course covers

This is the whole system you'll understand by Day 120. Don't try to memorize it today. Come back to
it at the end of each month and notice how much of it has turned from boxes into things you've built.

```mermaid
flowchart TB
  subgraph DATA["Data (M1, M2)"]
    SRC[Raw data: logs, events, text] --> PREP[pandas / Spark: clean, explore, featurize]
    PREP --> VER[DVC / Delta Lake: versioned datasets]
  end
  subgraph TRAIN["Training (M1, M2, M4, M5)"]
    CL[scikit-learn / XGBoost: classical ML]
    DL[PyTorch: deep learning]
    LLM[Transformers, LoRA, DPO: LLMs]
    GPU[CPUs, GPUs, Databricks, distributed training]
  end
  subgraph TRACK["Tracking and registry (M1, M2)"]
    MLF[MLflow: experiments, runs, metrics]
    REG[Model registry: versions, aliases]
  end
  subgraph EVAL["Evals (M1, M3, M5)"]
    OFF[Offline evals: metrics, slices, golden sets]
    GATE[CI eval gates in GitHub Actions]
    MON[Online monitoring: drift, quality]
  end
  subgraph FORMAT["Formats and optimization (M3, M6)"]
    ONNX[ONNX + ONNX Runtime]
    GGUF[GGUF + quantization]
  end
  subgraph SERVE["Serving engines (M3, M6)"]
    API[FastAPI, MLflow serving, Triton]
    LLMS[llama.cpp, Ollama, vLLM]
  end
  subgraph INFRA["Infrastructure (M3, M6)"]
    K8S[Kubernetes, KServe, autoscaling]
    GPUK[GPU node pools, model storage, supply-chain security]
  end
  VER --> CL & DL & LLM
  GPU -.-> CL & DL & LLM
  CL & DL & LLM --> MLF --> REG
  REG --> OFF --> GATE
  GATE --> ONNX & GGUF
  ONNX --> API
  GGUF --> LLMS
  API & LLMS --> K8S --> GPUK
  K8S --> MON
  MON -->|retrain| VER
```

How the six months walk through it:

| Month | Where you are on the diagram | What it feels like |
| --- | --- | --- |
| **1 — Foundations** | Data → classical training → MLflow → DVC (Data Version Control) → registry → CI eval gate | Small problems you can understand completely: one dataset, a laptop central processing unit (CPU) |
| **2 — Deep learning** | PyTorch training, GPUs, Databricks, distributed training | Opening the black box: neural nets, backprop, training dynamics |
| **3 — Shipping** | ONNX → serving → Kubernetes → monitoring → retraining | Your home turf. Focus on what's different about ML workloads |
| **4 — Transformers** | Self-supervised training of a tiny GPT (generative pre-trained transformer); RAG (retrieval-augmented generation) | How LLMs actually work, from tokens to attention |
| **5 — Fine-tuning and LLM evals** | LoRA (Low-Rank Adaptation), DPO (Direct Preference Optimization), eval suites gating releases | Adapting open-weight models and proving it worked |
| **6 — Efficient inference** | Quantization, GGUF (the llama.cpp model file format), llama.cpp, vLLM, GPU Kubernetes | Making models small, fast and cheap, then operating them |

### Your portfolio: `ml-lab`

This repository contains **reference solutions**. The real work happens in a repository you own,
`ml-lab`, which you'll create tomorrow (Day 2) with its own environment, dev container, CI and
learning journal. Every lab, you'll do the work in `ml-lab` first and compare against `labs/` here.
By Day 20 it holds a reproducible build-failure predictor with MLflow, DVC and an eval gate in
GitHub Actions. By Day 120 it's a portfolio of a dozen production-shaped ML projects.

Today you run the reference lab directly, because you don't have `ml-lab` yet.

## Build (55 min)

You'll set up the course, meet the dataset, train a model in about ten lines, and then find out why
you shouldn't trust it. Reference solution: [`labs/week_01/day_001_first_model.py`](../../../labs/week_01/day_001_first_model.py).

### Step 1 — Install uv and clone the course (10 min)

[uv](https://docs.astral.sh/uv/) manages Python versions, virtual environments and dependencies.
Day 2 explains it properly; today you only need it installed.

```bash
# macOS / Linux (Windows: see https://docs.astral.sh/uv/getting-started/installation/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone your copy of the course (replace OWNER with wherever it lives)
gh repo clone OWNER/ml-engineering-workshop
cd ml-engineering-workshop

uv sync                  # creates .venv and installs the locked dependencies
uv run pytest labs -q    # sanity check: all reference tests should pass
```

Expected: `uv sync` prints a list of installed packages (numpy, pandas, scikit-learn, mlflow and
about a hundred more) and `pytest` ends with a line like `NN passed`.

**What just happened?** `uv sync` read `pyproject.toml` (the dependency list) and `uv.lock` (the
exact pinned versions, like a `package-lock.json` or `go.sum`), downloaded a matching Python if
needed, and created a project-local virtual environment in `.venv/`. `uv run` runs a command
inside that environment without you activating anything.

### Step 2 — Explore the course map (5 min)

Open [SYLLABUS.md](../../../SYLLABUS.md) and skim the Month 1 tables. Then open
[GLOSSARY.md](../../../GLOSSARY.md) in a separate tab: every bold term in these sessions is defined
there. Finally, skim the docstring at the top of
[`labs/common/make_ci_dataset.py`](../../../labs/common/make_ci_dataset.py).

The running dataset for Months 1–3 is **synthetic GitHub Actions CI runs**. Each row is one
workflow run, and the label `failed` says whether it failed. It's synthetic so you can know the
ground truth, but it's built with the traps real telemetry has. Don't read the "true failure
process" in the generator yet. Discovering it from the data is the point of the next three weeks.

### Step 3 — Run the first model (10 min)

```bash
uv run python labs/week_01/day_001_first_model.py
```

Here is the core of the script, the ~10-line version:

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES, TARGET

df = load_ci_runs()                                   # 20,000 CI runs
X, y = df[NUMERIC_FEATURES], df[TARGET]               # features, label
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)  # hold out 20%
model = HistGradientBoostingClassifier(random_state=42).fit(X_train, y_train)  # training
print(f"accuracy on unseen runs: {model.score(X_test, y_test):.3f}")           # evaluation
```

Expected output (first lines):

```text
Python       3.12.x
scikit-learn 1.10.0
interpreter  /…/ml-engineering-workshop/.venv/bin/python
accuracy on unseen runs: 0.787
```

**What just happened?**

- `load_ci_runs()` generated the dataset on first use and cached it at `labs/data/ci_runs.csv`.
- `X` is a table of 11 numeric features; `y` is the 0/1 label.
- `train_test_split` held back 20% of rows (4,000 runs) that the model never sees during
  training, so you can measure how it does on *new* data. `stratify=y` keeps the same failure
  rate in both parts. `random_state=42` makes the shuffle reproducible.
- `HistGradientBoostingClassifier` is a fast, strong, general-purpose model built from many small
  decision trees (Day 14). `.fit()` is training.
- `.score()` is accuracy: the fraction of held-out runs it labelled correctly.

78.7% sounds respectable. Is it?

### Step 4 — Compare against doing nothing (10 min)

The next section of the script prints:

```text
rows in dataset        : 20,000
failure rate           : 22.2%
model accuracy         : 78.8%
always-'pass' accuracy : 77.8%
failures caught        : 93 of 886
```

About 78% of runs pass. A "model" that ignores its input and always answers *pass* is right
77.8% of the time. Ours beats that by about one percentage point. And of the 886 runs in the test
set that actually failed, it flagged only 93 (about 10%).

That's the first and most important lesson in evaluation: **a metric means nothing without a
baseline**. A **baseline** is the simplest reasonable approach (here, always predict the majority
class). When one class dominates, which is called **class imbalance**, accuracy rewards a model
for agreeing with the majority. You'll learn better metrics (precision, recall, and the area under the receiver operating characteristic curve, ROC-AUC) on Day 12.

The model isn't useless. It *has* learned something, as the next step shows. But "accuracy
78.8%" is the kind of number that gets a model shipped and then quietly ignored.

### Step 5 — Inference on new runs (5 min)

```text
small, safe change   P(fail) = 0.08
huge, risky change   P(fail) = 0.83
```

The script builds two hypothetical runs, a 16-line change with a test by a veteran author at
14:00, and a 3,300-line dependency update with no tests by a 20-day-old account at 02:00 on a
Friday, and calls `model.predict_proba()`. That's **inference**: no learning happens, the weights
are fixed, and you get a probability per class back.

So the model does rank risk sensibly. It just rarely gets *confident enough* to cross the default
50% threshold that `.predict()` and `.score()` use. Choosing a better threshold is a business
decision you'll make on Day 12 with a cost model.

### Step 6 — See the weights (5 min)

```text
weight for log1p(lines_added)    = +0.186
weight for log1p(files_changed)  = +0.583
weight for log1p(tests_changed)  = -0.578
bias (intercept)                 = -2.481
```

This fits a much simpler model, logistic regression, on three features so you can see *all* of
its learned numbers. The architecture is "multiply each input by a weight, add them up with a bias,
squash to 0–1". Training chose these four numbers. Read them as directions: bigger changes push
toward failure, touching tests pushes away from it. (`log1p` means $\log(1 + x)$. Day 4 shows why
it helps.) You'll derive and implement this model yourself on Day 10.

### Step 7 — The model is an artifact (5 min)

```text
saved day_001_first_model.joblib: 181 KiB, 49 trees, identical predictions after reload: True
```

The script serializes the trained model to `labs/week_01/output/` and reloads it. 181 KiB is the
whole thing: 49 trees' worth of split points and leaf values (your exact size may differ slightly
by platform). That file is what you'd version, register and deploy. Note that `joblib` uses Python
pickle under the hood, so loading a model file can run arbitrary code. Never load model files you
don't trust (Day 41 covers safer formats).

### Step 8 — Be honest about what's naive (5 min)

Write down, in your own words, what's wrong with this "first model". Then compare with this list:

1. **Wrong metric.** Accuracy hides that it misses ~90% of failures (Day 12).
2. **Ignored features.** It uses only the 11 numeric columns and throws away `repo`, `language`,
   `runner_os` and `branch_type`, which you'll see tomorrow matter a lot (Day 15).
3. **Random split on time-ordered data.** The test rows are interleaved in time with training rows,
   so the model gets to "see the future" a little. Real deployment predicts next week from last
   month (Day 15).
4. **One split, one number.** No idea how much 78.8% would wobble with a different random split
   (Days 9 and 13).
5. **No thought about what's known at prediction time.** It happens to exclude a dangerous column
   only because that column isn't in `NUMERIC_FEATURES`. You'll meet it on Day 4.
6. **Not reproducible beyond this laptop.** No tracking, no versioned data, no CI (Week 4).

Fixing these six things, properly, is most of Month 1.

## Reflect (15 min)

### Check your understanding

1. Your team wants to auto-label pull requests as "risky". Give one argument for a hand-written
   rule and one for a trained model.
2. Classify each as supervised, unsupervised, self-supervised or reinforcement learning:
   (a) grouping similar CI failures by their log text with no labels, (b) predicting build duration
   from past runs, (c) pretraining a code model by predicting masked-out tokens.
3. Which part of a model is like a compiled binary, and which is like the source? Where does the
   analogy break?
4. A model scores 96% accuracy on a dataset where 95% of examples are negative. What two numbers
   would you ask for next?
5. Name one reason a deployed model's quality can fall while all its infrastructure health checks
   stay green.

<details>
<summary>Answers</summary>

1. Rule: deterministic, explainable, no training data needed, easy to review. Model: can combine
   dozens of weak signals (OS, author history, time of day) in ways nobody would think to write,
   and can be retrained as patterns change.
2. (a) Unsupervised (clustering). (b) Supervised regression. (c) Self-supervised.
3. Weights ≈ binary (opaque artifact you version and ship); training code + data ≈ source.
   It breaks because data, not code, drives behaviour; training is nondeterministic by default;
   and the model degrades as the world drifts, even though the artifact never changes.
4. The baseline (95% for always-negative) and how many of the actual positives it finds (recall),
   ideally with the cost of each error type.
5. **Drift**: the input data distribution or the relationship between inputs and outcomes
   changes (new repos, new runner images), so predictions get worse with no errors or latency
   change.

</details>

### Journal prompt

You don't have a journal repo until tomorrow, so write this in any notes app and move it into
`ml-lab/journal/day-001.md` on Day 2: *"Which of the three places where the infrastructure analogy
breaks (data is code, nondeterminism, silent degradation) worries me most for systems I've
supported, and why?"*

### Study with NotebookLM

You'll set NotebookLM up properly on Day 5. If you want a head start, create a notebook called
**"ML Eng · Month 1 · Week 1"** at [notebook.google.com](https://notebook.google.com) and add:

- this session file (upload the `.md` file),
- the paper *Hidden Technical Debt in Machine Learning Systems* (link below),
- Google's *Rules of Machine Learning* (link below).

Prompts to run:

1. "Using only these sources, explain the difference between training and inference to a
   Kubernetes platform engineer, with an analogy to container builds and deployments. Then list
   where that analogy is misleading."
2. "What do the sources say about why data dependencies are more costly than code dependencies?
   Quote the relevant passages."
3. "Generate 8 flashcards from today's session on the model lifecycle and the four learning paradigms."

## Stretch goals (optional)

- Change `NUMERIC_FEATURES` in a copy of the script to include `build_duration_sec` and rerun.
  Write down what happens to accuracy and *why you shouldn't celebrate*. (You'll dissect this on
  Days 4 and 11.)
- Replace `HistGradientBoostingClassifier` with `sklearn.linear_model.LogisticRegression`. It will
  fail. Read the error message and work out which column causes it and why.
- Read the first four pages of *Hidden Technical Debt in Machine Learning Systems* and map each
  "debt" it names to a stage of the lifecycle diagram above.

## Further reading

- D. Sculley et al., [*Hidden Technical Debt in Machine Learning Systems*](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NeurIPS 2015). The classic paper on why ML systems are harder to maintain than the model code suggests.
- Martin Zinkevich, [*Rules of Machine Learning: Best Practices for ML Engineering*](https://developers.google.com/machine-learning/guides/rules-of-ml) (Google). 43 hard-won rules, written for engineers.
- Google Cloud, [*MLOps: Continuous delivery and automation pipelines in machine learning*](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). The lifecycle and MLOps maturity levels, from an infrastructure angle.
- Google, [*Machine Learning Crash Course*](https://developers.google.com/machine-learning/crash-course). A free, well-paced companion for Months 1–2.
- scikit-learn, [*Getting Started*](https://scikit-learn.org/stable/getting_started.html). The fit/predict API you used today.

## New terms

machine learning (ML), model, supervised learning, unsupervised learning, self-supervised learning, reinforcement learning (RL), label, target, feature, classification, regression, training, inference, architecture, weights, parameters, hyperparameter, model lifecycle, experiment tracker, model registry, evals, drift, baseline, class imbalance
