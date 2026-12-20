# %% [markdown]
# # Day 80 — Month 4 capstone: tiny GPT + RAG demo with evals
#
# The reference solution for the capstone: one FastAPI service that answers questions about the
# course notes with cited sources (RAG with a retrieval gate), exposes semantic search, and
# serves the Day 67 tiny GPT; an evaluation gate over the golden set; and an MLflow run that
# records the metrics, the gate result and the answers.
#
#     uv run python labs/week_16/day_080_capstone.py
#
# About 3-6 minutes on CPU. To serve it for real afterwards:
#
#     uv run uvicorn labs.week_16.app:app --port 18480

# %%
import json
import sys
import time
from pathlib import Path

import mlflow
from fastapi.testclient import TestClient

from labs.week_04.tracking import configure_tracking, get_or_create_experiment
from labs.week_16.app import MIN_RERANK_SCORE, Services, create_app
from labs.week_16.eval_gate import GEN_QIDS, THRESHOLDS, run_gate
from labs.week_16.rag import GENERATOR
from labs.week_16.retrieval import EMBED_MODEL, RERANK_MODEL

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Load the services once and exercise every endpoint

# %%
t0 = time.perf_counter()
services = Services.load()
print(f"services loaded in {time.perf_counter() - t0:.1f} s: {services.info}")
client = TestClient(create_app(services))

r = client.get("/healthz")
print(f"\nGET /healthz -> {r.status_code} {r.json()}")

r = client.post("/search", json={"query": "keep large datasets out of git", "k": 3})
print(f"\nPOST /search -> {r.status_code}, {r.json()['latency_ms']} ms")
for h in r.json()["hits"]:
    print(f"  {h['rank']}. {h['score']:.3f}  {h['source'].rsplit('/', 1)[-1]}  "
          f"{h['heading'].split(' > ')[-1]}")

for q in ("How does DVC store data files so identical content is only kept once?",
          "How does speculative decoding speed up text generation?"):
    r = client.post("/ask", json={"question": q, "max_new_tokens": 64})
    body = r.json()
    print(f"\nPOST /ask -> {r.status_code}  gated={body['gated']}  prompt {body['prompt_tokens']} "
          f"tokens, retrieve {body['retrieve_ms']:.0f} ms, generate {body['generate_ms']:.0f} ms")
    print(f"  Q: {q}\n  A: {body['answer']}")
    print(f"  sources: {[s.rsplit('/', 1)[-1] for s in body['sources']]}")

r = client.post("/generate", json={"prompt": "ROMEO:", "max_new_tokens": 120, "temperature": 0.8,
                                   "seed": 7})
print(f"\nPOST /generate -> {r.status_code}, {r.json()['latency_ms']:.0f} ms\n{r.json()['text']}")

r = client.post("/generate", json={"prompt": "Hello {world}", "max_new_tokens": 5})
print(f"\nPOST /generate with characters outside the vocabulary -> {r.status_code}: "
      f"{r.json()['detail']}")
r = client.post("/search", json={"query": "", "k": 50})
print(f"POST /search with an empty query and k=50 -> {r.status_code} "
      f"({len(r.json()['detail'])} validation errors)")

# %% [markdown]
# ## Step 2 — The evaluation gate

# %%
t0 = time.perf_counter()
result = run_gate(services)
gate_s = time.perf_counter() - t0
print(f"\nevaluation gate ({gate_s:.0f} s):\n{result.report()}")
print(f"\nGATE {'PASSED' if result.passed else 'FAILED'}")
for rec in result.records:
    print(f"  {rec['qid']} refused={rec['refused']!s:5s} nli={rec['nli']}  {rec['answer'][:80]!r}")

# %% [markdown]
# ## Step 3 — Record the release candidate in MLflow

# %%
uri = configure_tracking(OUT / "mlflow.db")
exp_id = get_or_create_experiment("month4-capstone-rag", artifact_dir=OUT / "mlartifacts")
with mlflow.start_run(run_name="capstone-reference") as run:
    mlflow.set_tags({"week": "16", "stage": "release-candidate",
                     "gate": "passed" if result.passed else "failed"})
    mlflow.log_params({"embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL,
                       "generator": GENERATOR, "chunking": "markdown(150 words, overlap 30)",
                       "ask_retriever": "hybrid(BM25+dense, RRF k=60) -> rerank top 20 -> top 3",
                       "min_rerank_score": MIN_RERANK_SCORE, "gen_questions": ",".join(GEN_QIDS),
                       "chunks": services.info["chunks"]})
    mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in result.metrics.items()})
    mlflow.log_text(result.report(), "eval_gate.md")
    mlflow.log_dict({"thresholds": THRESHOLDS, "checks": result.checks}, "eval_gate.json")
    mlflow.log_text(json.dumps(result.records, indent=2), "answers.json")
print(f"\nMLflow run {run.info.run_id} in experiment month4-capstone-rag ({uri})")
print(f"browse: uv run mlflow ui --backend-store-uri {uri} --port 18400")
(OUT / "day080_gate.md").write_text(result.report() + "\n")

if not result.passed:
    sys.exit(1)
