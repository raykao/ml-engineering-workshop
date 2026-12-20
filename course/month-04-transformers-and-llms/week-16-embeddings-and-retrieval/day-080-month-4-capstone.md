# Day 80 — Month 4 capstone: tiny GPT + RAG demo with evals

> **Month 4 · Week 16 · Session 80 of 120** · ~2 hours
> **Prerequisites:** Day 19 (eval gates in continuous integration, CI), Day 47 (a FastAPI inference application programming interface, API, with health checks), Day 67 (your trained tiny generative pre-trained transformer, GPT), Day 70 (tracking a release in MLflow), Days 76–79 (embeddings, retrieval-augmented generation (RAG), the decision framework and RAG evals)
> **You will leave with:** one service that answers questions about the Month 1 notes with sources, refuses what the notes don't cover, exposes semantic search and serves your own tiny GPT; an evaluation gate that turns Day 79's metrics into pass/fail thresholds; an MLflow run that records the release candidate; and a clear view of what you learned this month and what Month 5 builds on it.

## Learning objectives

- **Design** an LLM service around measured choices: which retriever, which gate, which model, and why.
- **Build** a FastAPI large language model (LLM) service that loads models once, validates inputs and reports timings for each stage.
- **Turn** retrieval and generation metrics into a release gate with explicit thresholds, and **explain** what the thresholds do and don't prove.
- **Record** a release candidate in MLflow with its configuration, metrics, gate report and sample answers.
- **Assess** your Week 16 and Month 4 skills against a checklist.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions across Week 16 |
| 0:10–0:25 | Learn | Month 4 in one picture; the system you're building; what a gate can and can't tell you |
| 0:25–1:35 | Build | The capstone: service, endpoints, evaluation gate, MLflow record, real server, CI wiring |
| 1:35–2:00 | Reflect | Rubric, self-assessments, check your understanding, retrospective, Month 5 preview |

## Warm-up (10 min)

1. Which retriever had the best MRR on Day 79's golden set, and why might hybrid win on a different golden set?
2. Why does the Day 77 RAG pipeline refuse based on the reranker's top score instead of asking SmolLM2 to decide?
3. From Day 73: in a RAG request, which stage dominates latency on a central processing unit (CPU), and why?
4. From Day 19: what is an eval gate, and where in a pipeline does it run?

<details>
<summary>Answers</summary>

1. Dense retrieval on Markdown chunks (mean reciprocal rank, MRR@10, of 0.791). The golden set was deliberately paraphrased, BM25's (Best Matching 25's) weak spot; with many exact-term queries (commands, error codes), BM25's contribution would help and hybrid could win.
2. The 360M model ignored the "reply exactly: I don't know" instruction and invented answers. The cross-encoder's score is measurable and comparable across questions, so the decision can be tested and tuned.
3. Generation: prefilling 700–900 prompt tokens and decoding up to 64–80 tokens took 10–19 s, against tens of milliseconds for dense retrieval and a few seconds for reranking.
4. A step that computes quality metrics for a candidate model and fails the pipeline if any metric is below its threshold. It runs in CI before a model is registered or promoted (Month 1's Day 19 gated a classifier the same way).

</details>

## Learn (15 min)

### 1. Month 4 in one picture

```mermaid
flowchart LR
    subgraph W13[Week 13: text as data]
        T[BPE tokenizer] --> B[Bigram language model, cross-entropy]
        B --> A[Attention, causal mask]
        A --> TB[Transformer block, RoPE]
    end
    subgraph W14[Week 14: build a GPT]
        G[nanoGPT-style GPT] --> TR[Train on Shakespeare]
        TR --> D[Decoding: greedy, top-k, top-p]
        TR --> S[Scaling laws, 6ND]
        TR --> P[MLflow + Hub package]
    end
    subgraph W15[Week 15: the ecosystem]
        HF[transformers, chat templates] --> AR[Architecture families]
        AR --> KV[KV cache, prefill vs decode]
        KV --> PL[Pretrain, SFT, RLHF/DPO]
    end
    subgraph W16[Week 16: retrieval]
        E[Embeddings, faiss] --> R[RAG: chunk, retrieve, rerank]
        R --> DF[Prompt vs RAG vs fine-tune]
        R --> EV[Retrieval and faithfulness evals]
    end
    TB --> G
    P --> CAP[Capstone service + eval gate]
    HF --> R
    EV --> CAP
```

BPE is byte-pair encoding, RoPE rotary position embedding, KV key–value, SFT supervised fine-tuning, RLHF reinforcement learning from human feedback and DPO direct preference optimization.

You started the month with bytes and finished it with a system. The capstone joins both ends: the GPT you trained from scratch on Day 67 runs in the same service as a retrieval pipeline built from open models, and both are checked by the same gate.

### 2. The system

```text
                       ┌──────────────── FastAPI service (port 18480) ────────────────┐
GET  /healthz  ───────▶│ status, loaded components, chunk count, model names         │
POST /search   ───────▶│ dense (default) | bm25 | hybrid | rerank  ──▶ ranked chunks │
POST /ask      ───────▶│ hybrid top 20 ─▶ cross-encoder ─▶ top score < -7? ─ yes ─▶ refuse
                       │                                     │ no                      │
                       │                     top 3 chunks ─▶ prompt ─▶ SmolLM2-360M  │
POST /generate ───────▶│ Day 67 tiny GPT (char-level Shakespeare)                     │
                       └──────────────────────────────────────────────────────────────┘
                       eval gate (golden set) ──▶ MLflow run: params, metrics, report, answers
```

Each choice traces back to a measurement:

| Choice | Evidence |
| --- | --- |
| `/search` defaults to dense on Markdown chunks | Best MRR and hit@1 on Day 79 (0.791, 0.708) and about 20 ms per query |
| `/ask` retrieves with hybrid (BM25 + dense, merged by reciprocal rank fusion, RRF) then reranks | The gate needs the cross-encoder's comparable scores (Day 77, Step 4); hit@5 is 0.917, as good as dense |
| Refusal threshold −7.0 | Separated this golden set's answerable and unanswerable questions (Days 77 and 79), with a thin margin |
| SmolLM2-360M-Instruct, 32-bit floats (fp32), greedy | Runs on a laptop CPU; fp32 was faster than bfloat16 (bf16) here; greedy for repeatable evals |
| Top 3 chunks of about 150 words each | Keeps prompts under about 900 tokens, so prefill stays a few seconds on CPU (Day 78) |

### 3. What a gate can and can't tell you

The gate runs the golden set through the real service and compares each metric with a threshold. The thresholds sit a margin below the reference run, so a code or data change that breaks retrieval, the refusal gate or the tiny GPT fails the pipeline, while ordinary run-to-run noise doesn't.

That makes the gate a **regression guard**, not proof of quality:

- The thresholds were **chosen by looking at the same golden set**. Passing means "no worse than the reference", not "good enough for users".
- **24 answerable questions and 6 generated answers** give wide intervals (Day 79). A threshold of 0.5 for keyword correctness wouldn't detect a drop from 0.67 to 0.55.
- **The checks are cheap proxies.** Natural language inference (NLI) faithfulness misjudged q02; keyword correctness passes any answer that mentions "alias".
- **Latency thresholds depend on the machine.** A CI runner and a laptop differ; set the latency check on the hardware that runs the gate.

The fixes are the ones Month 5 is about: a bigger golden set from real queries, an LLM judge validated against human labels (Day 93), and gates that handle nondeterminism and cost (Day 97).

## Build (70 min)

### The project

**Spec.** Ship a small, honest LLM application over the Month 1 course notes (the same 892-chunk corpus as Days 76–79):

1. One FastAPI service with four endpoints: `GET /healthz`, `POST /search`, `POST /ask` and `POST /generate`. Models load **once**, at start-up.
2. `/ask` returns the answer, its source files, whether it was refused by the retrieval gate, the prompt size and the retrieval and generation times.
3. `/generate` serves your Day 67 tiny GPT, seedable, and rejects characters outside its vocabulary.
4. An **evaluation gate** that runs the golden set through the real service, compares every metric with a threshold and exits non-zero on failure.
5. An **MLflow run** for the release candidate with configuration, metrics, the gate report and the generated answers.
6. Fast unit tests that exercise every endpoint with **fake** services, so CI doesn't need to download a gigabyte of models.

**Acceptance criteria.**

- [ ] `uv run uvicorn labs.week_16.app:app --port 18480` starts, and `/healthz` reports the retrievers, chunk count, generator name and tiny GPT parameter count.
- [ ] `/search` supports all four retrievers, defaulting to the best one from your Day 79 measurements, and returns rank, score, source, heading and snippet.
- [ ] `/ask` refuses both unanswerable golden questions without calling the generator, and refuses no more than one answerable question.
- [ ] Invalid requests (empty query, `k` above 20, unknown retriever, characters outside the GPT's vocabulary) return 422, not 500.
- [ ] The gate covers retrieval quality, refusals, keyword correctness, faithfulness, search latency and the tiny GPT's validation loss, and fails the process if any check fails.
- [ ] The MLflow run's parameters are enough to rebuild the service: model names, chunking, retriever pipeline, threshold, question IDs.
- [ ] `uv run pytest labs/week_16 -q` passes in seconds without downloading models.

The reference solution is [`labs/week_16/app.py`](../../../labs/week_16/app.py) (the service), [`labs/week_16/eval_gate.py`](../../../labs/week_16/eval_gate.py) (the gate) and [`labs/week_16/day_080_capstone.py`](../../../labs/week_16/day_080_capstone.py) (exercise, gate and record), with tests in [`labs/week_16/test_week16.py`](../../../labs/week_16/test_week16.py). Try building your own in `ml-lab` first, reusing your Days 76–79 code, then compare.

```bash
uv run python labs/week_16/day_080_capstone.py
```

It took about 5 minutes in the reference run, 4 of them in the gate. It reuses the Day 67 checkpoint (training it first if it's missing, which adds about 10 minutes) and the Day 76 embedding cache.

### Step 1 — Structure the service for testing (15 min)

The service has one seam that makes it testable: a `Services` dataclass that holds everything heavy.

```python
@dataclass
class Services:
    retrievers: dict[str, object]     # name -> object with .chunks and .search(q, k)
    rag: object | None = None
    gpt: object | None = None
    vocab: object | None = None
    info: dict = field(default_factory=dict)

def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.services is None:
            app.state.services = Services.load()      # real models, once, at start-up
        yield
    ...

app = create_app()                                     # what uvicorn serves
```

- **Production** calls `create_app()` with no services; the **lifespan** handler loads the real models before the first request (Day 47's pattern).
- **Tests** call `create_app(fake_services)` with a toy BM25 index over three chunks, a fake generator and a one-layer GPT. All endpoint tests run in about two seconds.
- **Validation lives in Pydantic models**: `query` must be 1–500 characters, `k` between 1 and 20, `retriever` one of four names, `max_new_tokens` capped. FastAPI turns violations into 422 responses with a list of errors.
- **Every response carries timings** (`latency_ms`, `retrieve_ms`, `generate_ms`). Day 73 taught you that prefill and decode behave differently; you can't tune what you don't measure.

### Step 2 — Exercise every endpoint (10 min)

Step 1 of the script loads the real services once and calls each endpoint through FastAPI's `TestClient`:

```text
services loaded in 8.0 s: {'chunks': 892, 'generator': 'HuggingFaceTB/SmolLM2-360M-Instruct', 'tiny_gpt_params': 809856}

GET /healthz -> 200 {'status': 'ok', 'retrievers': ['bm25', 'dense', 'hybrid', 'rerank'], 'rag': True, 'gpt': True, 'chunks': 892, 'generator': 'HuggingFaceTB/SmolLM2-360M-Instruct', 'tiny_gpt_params': 809856}

POST /search -> 200, 847.5 ms
  1. 0.680  day-018-data-versioning-with-dvc.md  Why Git isn't enough for data
  2. 0.596  day-018-data-versioning-with-dvc.md  Learning objectives
  3. 0.582  day-018-data-versioning-with-dvc.md  Why Git isn't enough for data

POST /ask -> 200  gated=False  prompt 878 tokens, retrieve 3207 ms, generate 10547 ms
  Q: How does DVC store data files so identical content is only kept once?
  A: DVC stores data files so identical content is only kept once by storing the hash of the file's bytes.
  sources: ['day-018-data-versioning-with-dvc.md', 'day-018-data-versioning-with-dvc.md', 'day-018-data-versioning-with-dvc.md']

POST /ask -> 200  gated=True  prompt 0 tokens, retrieve 3539 ms, generate 0 ms
  Q: How does speculative decoding speed up text generation?
  A: I don't know based on the course notes.
  sources: ['day-007-matrices-and-transformations.md', 'day-003-numpy-and-arrays.md', 'day-007-matrices-and-transformations.md']

POST /generate -> 200, 516 ms
ROMEO:
Good may come lord, letter you serves to him be my stame?

GLOUCESTER:
The may that cause the been gatest we made.

GLO

POST /generate with characters outside the vocabulary -> 422: characters not in the tiny GPT's vocabulary: ['{', '}']
POST /search with an empty query and k=50 -> 422 (2 validation errors)
```

**What just happened?**

- **Start-up took 8 seconds** with all models cached locally: chunking, BM25, the cached embeddings, the cross-encoder, SmolLM2-360M and the tiny GPT (809,856 parameters). A readiness probe on Kubernetes should wait for `/healthz`.
- **The first `/search` was slow (848 ms)** because it was the first call through the embedding model. Later calls take 10–20 ms; the gate's median is below. Warm models up before taking traffic.
- **`/ask` answered the DVC question correctly**, briefly and from Day 18's passages: DVC stores files by the hash of their bytes. Total time about 14 s: 3.2 s of reranking and 10.5 s of generation.
- **`/ask` refused speculative decoding in 3.5 s**, all of it retrieval and reranking. It still returns the (irrelevant) sources it looked at, which helps debugging.
- **The tiny GPT still writes Shakespeare-shaped nonsense**: speaker names, line breaks, near-words. It took about half a second for 120 characters. It's there to show the whole month in one service, not to answer questions.
- **Bad input fails cleanly with 422.** A prompt containing `{` and `}` would otherwise crash the character vocabulary's `encode`; it's caught explicitly. The empty query and `k = 50` each break one Pydantic rule.

### Step 3 — The evaluation gate (15 min)

`run_gate(services)` measures the service the way users meet it. It computes retrieval metrics for `/search` (dense) and for `/ask`'s retriever (hybrid + rerank) over all 24 answerable questions, runs eight questions through `/ask`'s RAG pipeline (six answerable and both unanswerable), scores them with Day 79's checks, and reads the tiny GPT's validation loss from its `training.json`. The thresholds are data, not code buried in `if` statements:

```python
THRESHOLDS = [
    ("search_dense_hit@5", ">=", 0.85),
    ("search_dense_mrr@10", ">=", 0.70),
    ("ask_retrieval_hit@5", ">=", 0.85),
    ("ask_unanswerable_refusal_rate", ">=", 1.0),
    ("ask_wrong_refusals", "<=", 1),
    ("ask_keyword_correctness", ">=", 0.5),
    ("ask_nli_faithfulness", ">=", 0.5),
    ("search_p50_ms", "<=", 250.0),
    ("tiny_gpt_val_loss", "<=", 1.80),
]
```

```text
evaluation gate (251 s):
| check | value | threshold | result |
| --- | --- | --- | --- |
| search_dense_hit@5 | 0.917 | >= 0.85 | PASS |
| search_dense_mrr@10 | 0.791 | >= 0.7 | PASS |
| ask_retrieval_hit@5 | 0.917 | >= 0.85 | PASS |
| ask_unanswerable_refusal_rate | 1.000 | >= 1.0 | PASS |
| ask_wrong_refusals | 0.000 | <= 1 | PASS |
| ask_keyword_correctness | 0.667 | >= 0.5 | PASS |
| ask_nli_faithfulness | 0.694 | >= 0.5 | PASS |
| search_p50_ms | 15.673 | <= 250.0 | PASS |
| tiny_gpt_val_loss | 1.679 | <= 1.8 | PASS |

GATE PASSED
  q02 refused=False nli=0.0  'The slicing a NumPy array shares memory with the original when it creates a new '
  q07 refused=False nli=0.5  'Based on the context passages, it seems that you should log parameters and metri'
  q08 refused=False nli=0.6666666666666666  'To point a deployment at whichever registered model version is currently the cha'
  q09 refused=False nli=1.0  'DVC stores data files so identical content is only kept once by storing the hash'
  q12 refused=False nli=1.0  'You can get a confidence interval for a metric by resampling your test set.'
  q16 refused=False nli=1.0  'The course uses the `uv` tool to manage Python versions, virtual environments, a'
  q25 refused=True  nli=None  "I don't know based on the course notes."
  q26 refused=True  nli=None  "I don't know based on the course notes."
```

**What just happened?**

- **Every check passed**, with the same values as Day 79 where they overlap (dense hit@5 0.917, MRR 0.791, NLI faithfulness 0.694). Greedy decoding and fixed indexes make the pipeline deterministic on one machine, which keeps the gate from being flaky. On different hardware, floating-point differences can still change a greedy token; Day 97 deals with that.
- **The gate covers the whole service**: retrieval for both endpoints, the refusal gate in both directions (unanswerables refused, answerables not), answer quality proxies, latency and the tiny GPT.
- **The margins tell you what's fragile.** Refusal rate has *no* margin (1.0 ≥ 1.0): one unanswerable question slipping past the −7.0 threshold fails the release, which is intended. Keyword correctness (0.667 against 0.5) can lose one answer out of six before failing.
- **q02's NLI score of 0.0 is a known false negative** (Day 79, Step 4). It pulls the faithfulness mean down but the gate still passes. A check you know is wrong on one item is still useful as a regression signal, as long as the report shows per-question results.
- **Four minutes is too slow for every pull request.** Most of it is generation and reranking on CPU. Step 6 splits fast tests from the slow gate.

### Step 4 — Record the release candidate in MLflow (5 min)

Step 3 of the script logs one run in the `month4-capstone-rag` experiment, reusing Week 4's `configure_tracking` and `get_or_create_experiment` helpers:

```python
with mlflow.start_run(run_name="capstone-reference") as run:
    mlflow.set_tags({"week": "16", "stage": "release-candidate",
                     "gate": "passed" if result.passed else "failed"})
    mlflow.log_params({"embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL,
                       "generator": GENERATOR, "chunking": "markdown(150 words, overlap 30)",
                       "ask_retriever": "hybrid(BM25+dense, RRF k=60) -> rerank top 20 -> top 3",
                       "min_rerank_score": MIN_RERANK_SCORE, ...})
    mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in result.metrics.items()})
    mlflow.log_text(result.report(), "eval_gate.md")
    mlflow.log_dict({"thresholds": THRESHOLDS, "checks": result.checks}, "eval_gate.json")
    mlflow.log_text(json.dumps(result.records, indent=2), "answers.json")
```

```text
MLflow run 266249bc0005471db24c6f301361ebe1 in experiment month4-capstone-rag (sqlite:///.../labs/week_16/output/mlflow.db)
browse: uv run mlflow ui --backend-store-uri sqlite:///.../labs/week_16/output/mlflow.db --port 18400
```

**What just happened?**

- **A RAG system is a configuration, not a model file.** There are no trained weights to log: the release is the combination of three model names, the chunker, the retriever pipeline and the threshold. Logging them as parameters makes two releases comparable in the MLflow user interface (UI).
- **Metric names can't contain `@`**, so `hit@5` becomes `hit_at_5`.
- **The answers are an artifact.** When a future release fails the gate, you can open both runs' `answers.json` and see *which* answers changed: Day 79's "read the failures" rule, made routine.
- **What's missing for production:** the model *revisions* (Hub commit hashes) and the corpus version (a Git commit or DVC hash of the notes). Without them, "the same configuration" can silently mean different weights or documents. That's a stretch goal.

### Step 5 — Serve it for real (10 min)

Start the server, then call it from another terminal:

```bash
uv run uvicorn labs.week_16.app:app --port 18480
```

```bash
curl -s localhost:18480/healthz
curl -s -X POST localhost:18480/search -H 'content-type: application/json' \
     -d '{"query": "keep large datasets out of git", "k": 2}'
curl -s -X POST localhost:18480/ask -H 'content-type: application/json' \
     -d '{"question": "How do I point a deployment at whichever registered model version is currently the champion?"}'
```

In the reference run, `/healthz` answered once the models had loaded, and the responses (shortened) were:

```text
{"status":"ok","retrievers":["bm25","dense","hybrid","rerank"],"rag":true,"gpt":true,"chunks":892,"generator":"HuggingFaceTB/SmolLM2-360M-Instruct","tiny_gpt_params":809856}

{"retriever": "dense", "hits": [{"rank": 1, "score": 0.6797, "source": "course/month-01-foundations/week-04-reproducible-ml/day-018-data-versioning-with-dvc.md", "heading": "Day 18 — Data and artifact versioning with DVC > Learn (40 min) > Why Git isn't enough for data", "snippet": "A model is a function of **code + data + configuration**. ..."}, ...], "latency_ms": 735.7}

{"answer": "To point a deployment at whichever registered model version is currently the champion, you need to set the `champion` alias. The script sets the `champion` alias by:\n\n```python\nc.set_registered_model_alias(\"champion\", \"champion\", 3", "sources": [".../day-017-mlflow-models-and-registry.md", ...], "gated": false, "prompt_tokens": 904, "retrieve_ms": 2376.8, "generate_ms": 13026.8}
```

A second `/search` call took 73.6 ms, and `/generate` with `{"prompt": "JULIET:", "max_new_tokens": 80, "seed": 1}` returned in 361 ms. FastAPI also serves interactive documentation at `http://localhost:18480/docs`.

**What just happened?**

- **The same code, a real server.** uvicorn imported `app`, the lifespan handler loaded the models, and the endpoints behaved as they did under `TestClient`.
- **The q08 answer is the one from Day 77, Step 4**: right idea (the alias), wrong code (the first argument should be the registered model name). It passed the gate's keyword check because it mentions "alias". This is the honest state of a 360M generator, and exactly the kind of answer an LLM judge or a human reviewer should catch.
- **Timings vary with load.** The server ran on the same busy machine; prompt size (904 tokens here) and CPU contention dominate.
- **Stop the server** with Ctrl+C when you're done.

### Step 6 — Wire it into CI (15 min)

Split the checks by cost, as on Day 19:

- On **every pull request**: `ruff` and `uv run pytest labs/week_16 -q` (fake services, seconds, no downloads).
- **Nightly, and on pull requests labelled `eval`**: the full gate, `uv run python labs/week_16/day_080_capstone.py`, which exits non-zero on failure. Cache the Hugging Face model directory between runs.

A minimal workflow for your `ml-lab` repository:

```yaml
name: rag-eval-gate
on:
  schedule: [{cron: "0 3 * * *"}]
  pull_request:
    types: [labeled, synchronize]
jobs:
  gate:
    if: github.event_name == 'schedule' || contains(github.event.pull_request.labels.*.name, 'eval')
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.4.2
      - uses: actions/cache@v6
        with:
          path: ~/.cache/huggingface
          key: hf-${{ hashFiles('labs/week_16/*.py') }}
      - run: uv sync --locked
      - run: uv run python labs/week_16/day_080_capstone.py
      - uses: actions/upload-artifact@v7
        if: always()
        with:
          name: eval-gate
          path: labs/week_16/output/day080_gate.md
```

> **Not executed in the reference run:** this workflow. It's a sketch for your own repository. `astral-sh/setup-uv` publishes no floating major tag, so it is pinned to an exact release (`v10.4.2`); the other actions use major tags, as on Day 19. The gate itself was run locally (Step 3), and the fast tests pass with `uv run pytest labs/week_16 -q`.

Two details matter on a hosted runner. The `search_p50_ms` threshold must suit the runner's CPU, not your laptop's. And the run needs the Day 67 checkpoint for `tiny_gpt_val_loss`: either train it in the job (about 10 minutes) or fetch it as an artifact.

## Reflect (25 min)

### Project rubric (self-assessment)

Score each row 0–2. **0** = missing. **1** = works, with manual steps or gaps. **2** = complete, automated and verified. Ten or more is a strong capstone.

| # | Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| 1 | Service design | Models load per request | Loads once; no input validation | Loads once in lifespan; Pydantic validation; 422 for bad input; timings in every response |
| 2 | Retrieval choice | Picked by intuition | Picked from Day 79 metrics | + per-question error analysis and a stated reason for the `/ask` pipeline |
| 3 | Refusals | Model decides | Retrieval gate, threshold guessed | Threshold chosen from measured scores, both error directions in the gate |
| 4 | Evaluation gate | None | Metrics printed | Thresholds as data, non-zero exit, per-question report |
| 5 | Tracking | None | Metrics logged | Full configuration, gate report and answers logged; release tagged |
| 6 | Tests and CI | None | Tests need real models | Fast tests with fakes on every pull request (PR); slow gate nightly or on demand |

### Week 16 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets.

**Embeddings and vector search (Day 76)**

- [ ] Explain how a bi-encoder is trained with in-batch negatives, and why it scales where a cross-encoder doesn't. (Day 76)
- [ ] Spot the limits of embedding similarity: negation, identifiers, word senses, truncation. (Day 76)
- [ ] Choose between flat, inverted file (IVF), hierarchical navigable small world (HNSW) and IVF with product quantization (IVF-PQ) indexes from recall, latency, build time and memory. (Day 76)
- [ ] List what a vector database adds over an index library, and the questions to ask before choosing one. (Day 76)

**RAG (Day 77)**

- [ ] Chunk documents by structure, with heading paths, and check chunk length in the embedder's tokens. (Day 77)
- [ ] Implement BM25, dense, hybrid (RRF) and reranked retrieval, and predict which wins for a query type. (Day 77)
- [ ] Write a grounded prompt with numbered sources and a detectable refusal. (Day 77)
- [ ] Explain why a small generator needs a retrieval gate. (Day 77)

**Choosing an approach (Day 78)**

- [ ] Classify a gap as knowledge or behaviour, and map it to prompting, RAG, fine-tuning or pretraining. (Day 78)
- [ ] Estimate prefill cost, KV-cache memory and training compute to support the choice. (Day 78)

**Evaluation (Day 79)**

- [ ] Compute hit rate@k, recall@k, MRR and nDCG by hand, and choose the right one for RAG. (Day 79)
- [ ] Compare systems with paired bootstrap intervals, and find label gaps in per-question results. (Day 79)
- [ ] Measure faithfulness with lexical and NLI checks, and name the blind spots of each. (Day 79)
- [ ] Explain what an LLM judge adds and how to validate it. (Day 79)

**Shipping (Day 80)**

- [ ] Build a FastAPI LLM service that loads once, validates input and is testable with fakes. (Day 80)
- [ ] Turn evals into a gate with thresholds, and explain why it's a regression guard rather than proof of quality. (Day 80)

### Month 4 self-assessment

One line per week; if you can't do it from memory, revisit that week's paper day or project.

- [ ] Train a byte-level BPE tokenizer, and explain why token counts differ between models. (Week 13, Day 61)
- [ ] Write causal scaled dot-product attention and a pre-LN transformer block with RoPE from scratch. (Week 13, Days 63–64)
- [ ] Train a small GPT on CPU, read its loss curve and sample from it with temperature, top-k and top-p. (Week 14, Days 66–68)
- [ ] Estimate training compute with C ≈ 6·N·D and size a model for a budget. (Week 14, Day 69)
- [ ] Load, chat with and read the licence of an open-weight model with `transformers`. (Week 15, Day 71)
- [ ] Calculate KV-cache memory for a real model config, and explain why decode is memory-bandwidth bound. (Week 15, Day 73)
- [ ] Describe pretraining → SFT → RLHF/DPO and what each stage changes. (Week 15, Day 74)
- [ ] Build, evaluate and gate a RAG system. (Week 16, Days 77–80)

### Check your understanding

1. Why does `create_app` take an optional `Services` argument, and what would testing look like without it?
2. The first `/search` call took 848 ms and later ones about 15 ms. What causes this, and what should a deployment do about it?
3. `ask_unanswerable_refusal_rate` has a threshold of exactly 1.0. What's the argument for zero tolerance here, and what's the risk?
4. The gate passed, yet the q08 answer contains wrong code. Which check should have caught it, and why didn't it?
5. Name two things you'd add to the MLflow run so that a release can be rebuilt exactly six months from now.
6. Your manager asks, "Is the assistant accurate?" Using today's numbers, what can you honestly say, and what can't you?

<details>
<summary>Answers</summary>

1. So tests can inject fake retrievers, a fake generator and a tiny GPT, and exercise every endpoint in seconds without downloading models. Without it, every test would load about a gigabyte of models (or need monkeypatching), making tests slow and CI expensive.
2. The first call runs the embedding model for the first time (lazy initialisation, memory allocation, warm caches). Warm up the models at start-up (a dummy query in the lifespan handler) and only report ready after that, so the readiness probe reflects real latency.
3. Answering an out-of-scope question with an invented explanation is the most damaging failure for a documentation assistant, so any regression should block a release. The risk: with only two unanswerable questions, the check is noisy in the other sense too: it will rarely catch a *partial* regression, and a threshold change that makes it pass might cause wrong refusals. Add more unanswerable questions.
4. A correctness check against a reference answer, ideally by an LLM judge or a human reviewer. The keyword check only tests for "alias", which the answer contains; NLI faithfulness checks support from the passages sentence by sentence and doesn't execute or compare code.
5. The exact model revisions (Hub commit hashes for the embedder, reranker and generator) and the corpus version (a Git commit or DVC hash of the notes). Also the library versions (`uv.lock`) and the golden set's version.
6. You can say: on 24 questions about Month 1, the right material is in the top 5 for 92% of questions; both out-of-scope test questions were refused; four of six generated answers contain the expected key term. You can't say how accurate it is for real users: the golden set is small and written by the course author, answer correctness was checked only by keywords, and at least one passing answer was wrong.

</details>

### Month 4 retrospective (journal)

In `ml-lab/journal/day-080.md`, write for 15 minutes, no editing:

- **The moment an LLM stopped being magic** for you this month. Which session did it?
- **One number you'll remember** (a loss, a floating-point operation (FLOP) count, a KV-cache size, a recall) and why it matters for infrastructure.
- **Your weakest rubric row** in this capstone, and what you'll practise in Week 17 to fix it.
- **Where you'd use RAG at work first**, and what your golden set would contain.
- **Confidence (1–5)** in: attention and transformer internals, training and sampling, `transformers` and model licences, inference memory maths, RAG, RAG evaluation. Re-rate these at the end of Month 5.

### Study with NotebookLM

Add this session file, [`labs/week_16/app.py`](../../../labs/week_16/app.py) and [`labs/week_16/eval_gate.py`](../../../labs/week_16/eval_gate.py) to your **Week 16** notebook.

Prompts:

- "Using all my Week 16 sources, give me a 20-question quiz that mixes embeddings, RAG, the decision framework and evaluation. Mark my answers."
- "Act as a sceptical reviewer of my capstone. What are the five weakest points of its evaluation, and how would I fix each?"
- "Make a one-page study guide for Month 4, linking each week's ideas to the capstone."

### What's next: Month 5 preview

Month 5 is **fine-tuning and evaluating LLMs**, and evaluation is its core discipline.

- **Week 17 — Data and parameter-efficient fine-tuning (Days 81–85).** Dataset design and chat formats, synthetic data, low-rank adaptation (LoRA) and quantized LoRA (QLoRA), and a hands-on LoRA fine-tune of a small open model on a cloud graphics processing unit (GPU), tracked in MLflow.
- **Week 18 — Advanced tuning (Days 86–90).** DPO hands-on, model merging and distillation, fine-tuning for structured output and tool calling, and multi-GPU training costs. The week project fine-tunes a model for a GitHub task.
- **Week 19 — LLM evaluation in depth (Days 91–95).** Benchmarks and contamination, `lm-evaluation-harness`, LLM-as-a-judge and its biases, MLflow GenAI evaluation, and safety evals.
- **Week 20 — Eval-driven development (Days 96–100).** An offline eval harness, regression testing in CI with nondeterminism and cost control, online evaluation and error-analysis loops.

Today's gate is the seed of Week 20. The Day 78 framework tells you when Month 5's fine-tuning is the right tool, and the weaknesses you found this week (a small generator that ignores instructions, keyword-level correctness checks) are exactly what Month 5 fixes. To prepare, re-read Day 74 and skim the [Transformer Reinforcement Learning (TRL) documentation](https://huggingface.co/docs/trl/index) introduction.

## Stretch goals (optional)

1. **Pin everything.** Log the Hub commit hash of each model (`huggingface_hub.model_info(name).sha`) and the Git commit of the corpus as MLflow parameters, and make `Services.load` accept revisions.
2. **Warm up at start-up.** Run one dummy `/search` and `/ask` inside the lifespan handler, and add a `/readyz` endpoint that returns 503 until warm-up finishes.
3. **Stream the answer.** Add a streaming `/ask` variant with `transformers`' `TextIteratorStreamer` and a server-sent events response. Measure time to first token against total time.
4. **Containerise it.** Write a Dockerfile, run it as `mlw-m04-capstone` on port 18480, and deploy it to a local kind cluster named `ml-m04` with readiness and liveness probes on `/healthz` (Month 3's pattern).

## Further reading

- FastAPI documentation on [lifespan events](https://fastapi.tiangolo.com/advanced/events/) and [testing](https://fastapi.tiangolo.com/tutorial/testing/).
- MLflow documentation on [GenAI evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/), which Day 94 uses.
- Shankar et al., [Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences](https://arxiv.org/abs/2404.12272) (2024): why evaluation criteria and judges need validating.
- Es et al., [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) (2023).
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and [nanochat](https://github.com/karpathy/nanochat), to see how far the Week 14 recipe scales.

## New terms

capstone service, lifespan handler, dependency seam (fake services), input validation, readiness probe, warm-up, release candidate, evaluation gate, regression guard, threshold margin, per-question report, configuration as release
