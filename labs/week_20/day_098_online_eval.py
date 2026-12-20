# %% [markdown]
# # Day 98 — Online evaluation: tracing, user feedback, A/B tests
#
#     uv run python labs/week_20/day_098_online_eval.py      # run from the repository root
#
# 1. Trace a triage service with MLflow Tracing: one trace per issue, child spans for redaction,
#    the model call and parsing, and OpenTelemetry GenAI attributes on the model span.
# 2. Capture maintainer feedback on the traces (`mlflow.log_feedback`, `mlflow.log_expectation`)
#    and see how biased feedback-based accuracy is.
# 3. Export the same spans over OTLP to a (tiny, local) OpenTelemetry receiver.
# 4. A/B-test arithmetic: sample sizes, sample-ratio mismatch and the cost of peeking.
#
# About 1 minute on our shared reference host. Uses port 18510 on 127.0.0.1.

# %%
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.entities import AssessmentSource, AssessmentSourceType, SpanType
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.issues import generate
from labs.week_17.triage import BASE_MODEL, build_prompts, load_model, parse_label, set_threads
from labs.week_17.triage import generate as lm_generate
from labs.week_19.evalstats import wilson_ci
from labs.week_19.safety import redact
from labs.week_20.abtest import (
    peeking_false_positive_rate,
    sample_size_per_arm,
    srm_p_value,
    two_proportion_test,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
exp = mlflow.set_experiment("week20-triage-online")
MODEL_VERSION, PROMPT_VERSION = "triage-v1", "triage-label-v1"

# %% [markdown]
# ## 1. A traced triage service
#
# "Production traffic" is a fresh batch from the issue generator with a new seed: issues the
# model has never seen, including some with PII in them. Each request becomes one trace.

# %%
traffic = generate(seed=2027)["test"].sample(n=80, random_state=0).reset_index(drop=True)
# Real reporters paste contact details and tokens; plant some so we can check the redaction span.
for i in range(0, 80, 8):
    traffic.loc[i, "body"] += f"\n\nPing me at dev{i}@example.com if you need logs."
tok, model = load_model(ensure_adapter("triage-v1", FinetuneConfig()))


@mlflow.trace(name="triage_issue", span_type=SpanType.CHAIN)
def triage_issue(issue_number: int, title: str, body: str, user: str) -> str:
    mlflow.update_current_trace(
        tags={"model_version": MODEL_VERSION, "prompt_version": PROMPT_VERSION},
        metadata={"mlflow.trace.user": user, "issue_number": str(issue_number)})
    with mlflow.start_span("redact", span_type=SpanType.PARSER) as span:
        clean_title, clean_body = redact(title), redact(body)
        span.set_attribute("redacted", clean_title != title or clean_body != body)
    with mlflow.start_span("generate", span_type=SpanType.LLM) as span:
        prompt = build_prompts(tok, [{"title": clean_title, "body": clean_body}])[0]
        reply = lm_generate(tok, model, [prompt], max_new_tokens=4, batch_size=1)[0]
        n_in = len(tok(prompt)["input_ids"])
        n_out = len(tok(reply, add_special_tokens=False)["input_ids"])
        span.set_inputs({"prompt": prompt})
        span.set_outputs({"reply": reply})
        span.set_attributes({                         # OpenTelemetry GenAI semantic conventions
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "huggingface",
            "gen_ai.request.model": BASE_MODEL,
            "gen_ai.prompt.name": "triage-label",
            "gen_ai.prompt.version": PROMPT_VERSION.rsplit("-", 1)[1],
            "gen_ai.request.temperature": 0.0,
            "gen_ai.request.max_tokens": 4,
            "gen_ai.usage.input_tokens": n_in,
            "gen_ai.usage.output_tokens": n_out,
        })
    with mlflow.start_span("parse", span_type=SpanType.PARSER) as span:
        label = parse_label(reply)
        span.set_outputs({"label": label})
    return label


t0 = time.time()
trace_ids, served = [], []
for i, row in traffic.iterrows():
    served.append(triage_issue(1000 + i, row["title"], row["body"], user=f"reporter-{i % 7}"))
    trace_ids.append(mlflow.get_last_active_trace_id())
mlflow.flush_trace_async_logging()
traffic["served"], traffic["trace_id"] = served, trace_ids
true_acc = (traffic["served"] == traffic["label"]).mean()
print(f"served {len(traffic)} issues in {time.time() - t0:.0f} s; true accuracy {true_acc:.3f}")

trace = mlflow.get_trace(trace_ids[0])
print("one trace:", [(s.name, s.span_type) for s in trace.data.spans])
print("token usage, aggregated from the gen_ai.usage.* attributes:", trace.info.token_usage)
def span_of(trace_id: str, name: str):
    return next(s for s in mlflow.get_trace(trace_id).data.spans if s.name == name)


redacted = sum(bool(span_of(t, "redact").attributes.get("redacted")) for t in trace_ids)
leaked = sum("@example.com" in json.dumps(span_of(t, "generate").inputs) for t in trace_ids)
print(f"issues with planted emails: 10; redaction spans that fired: {redacted}; "
      f"model inputs in traces that still contain an email: {leaked}")

# %% [markdown]
# ## 2. Feedback from maintainers, and why its accuracy is biased
#
# Maintainers relabel an issue when the bot is wrong (60% of the time they bother) and give a
# thumbs-up when it is right (10% of the time). Each piece of feedback is attached to the trace;
# a correction also records the right label as an expectation, ready to become training data.

# %%
rng = np.random.default_rng(0)
n_feedback = 0
for row in traffic.itertuples():
    correct = row.served == row.label
    if rng.random() < (0.10 if correct else 0.60):
        who = AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=f"maintainer-{row.Index % 3}")
        mlflow.log_feedback(trace_id=row.trace_id, name="label_correct", value=bool(correct), source=who,
                            rationale=None if correct else f"relabelled {row.served} -> {row.label}")
        if not correct:
            mlflow.log_expectation(trace_id=row.trace_id, name="expected_label", value=row.label, source=who)
        n_feedback += 1

traces = mlflow.search_traces(locations=[exp.experiment_id], filter_string="tags.model_version = 'triage-v1'",
                              return_type="list")
this_run = set(trace_ids)
fb, corrections = [], []
for tr in (t for t in traces if t.info.trace_id in this_run):
    for a in tr.info.assessments:
        if a.name == "label_correct":
            fb.append(a.value)
        elif a.name == "expected_label":
            corrections.append({"trace_id": tr.info.trace_id, "label": a.value})
print(f"{len(traces)} triage-v1 traces in the experiment, {len(this_run)} from this run; feedback on {n_feedback}")
print(f"accuracy according to feedback: {np.mean(fb):.3f}   true accuracy: {true_acc:.3f}")
print(f"corrections available as new labelled data: {len(corrections)}")

# The fix for the bias: review a *random* sample, not just what people chose to flag.
audit = traffic.sample(n=30, random_state=1)
audit_acc = (audit["served"] == audit["label"]).mean()
lo, hi = wilson_ci(int((audit["served"] == audit["label"]).sum()), len(audit))
print(f"random audit of 30 traces: accuracy {audit_acc:.3f}, 95% CI [{lo:.3f}, {hi:.3f}] (unbiased, but wide)")

# %% [markdown]
# ## 3. The same spans over OTLP
#
# Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and MLflow sends spans to any OpenTelemetry
# collector instead of its own store. A 20-line receiver stands in for the collector here.

# %%
received: list[ExportTraceServiceRequest] = []


class Receiver(BaseHTTPRequestHandler):
    def do_POST(self):
        req = ExportTraceServiceRequest()
        req.ParseFromString(self.rfile.read(int(self.headers["Content-Length"])))
        received.append(req)
        body = ExportTraceServiceResponse().SerializeToString()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 18510), Receiver)
threading.Thread(target=server.serve_forever, daemon=True).start()
child = """
import mlflow
from mlflow.entities import SpanType
@mlflow.trace(name="triage_issue", span_type=SpanType.CHAIN)
def triage_issue(title):
    with mlflow.start_span("generate", span_type=SpanType.LLM) as span:
        span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": "SmolLM2-135M",
                             "gen_ai.usage.input_tokens": 87, "gen_ai.usage.output_tokens": 2})
    return "bug"
triage_issue("Crash on start")
"""
env = dict(os.environ, OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="http://127.0.0.1:18510/v1/traces",
           OTEL_EXPORTER_OTLP_TRACES_PROTOCOL="http/protobuf", OTEL_SERVICE_NAME="triage-bot",
           MLFLOW_DISABLE_AGENT_HINT="1")
done = subprocess.run([sys.executable, "-c", child], check=True, env=env, capture_output=True, text=True, timeout=300)
server.shutdown()
print(f"child exit code {done.returncode}; OTLP requests received: {len(received)}")
for req in received:
    for rs in req.resource_spans:
        print("resource:", {a.key: a.value.string_value for a in rs.resource.attributes if a.key.startswith("service")})
        for ss in rs.scope_spans:
            for sp in ss.spans:
                attrs = {a.key: a.value.string_value or a.value.int_value for a in sp.attributes
                         if a.key.startswith("gen_ai")}
                print(f"  span {sp.name!r}: {attrs or '(no gen_ai.* attributes)'}")

# %% [markdown]
# ## 4. A/B tests: how many issues, and how not to read them
#
# Online metric: the share of bot labels maintainers *keep*. Suppose the release keeps 80%.

# %%
print("issues needed per arm (5% two-sided, 80% power):")
for target in (0.81, 0.82, 0.83, 0.85, 0.90):
    n = sample_size_per_arm(0.80, target)
    print(f"  0.80 -> {target:.2f}: {n:6d} per arm, {2 * n / 300:6.1f} days at 300 issues/day")

rng = np.random.default_rng(7)
n_a, n_b = 2700, 2629
k_a, k_b = rng.binomial(n_a, 0.80), rng.binomial(n_b, 0.83)
res = two_proportion_test(k_a, n_a, k_b, n_b)
print(f"\none experiment: A {k_a}/{n_a} = {k_a / n_a:.3f}, B {k_b}/{n_b} = {k_b / n_b:.3f}, diff {res['diff']:+.3f}, "
      f"95% CI [{res['ci95'][0]:+.3f}, {res['ci95'][1]:+.3f}], p = {res['p_value']:.3g}")
print(f"sample-ratio check for a 50/50 split: p = {srm_p_value(n_a, n_b):.3f}"
      f"   (5000 vs 5400 would give p = {srm_p_value(5000, 5400):.1e}: stop and debug the assignment)")

print("\nidentical arms, 1000 users each, keep rate 0.80; stop at the first p < 0.05:")
for looks in (1, 2, 5, 10, 20):
    print(f"  {looks:2d} looks: false-positive rate {peeking_false_positive_rate(0.80, 1000, looks, trials=1000):.3f}")

pd.DataFrame(corrections).to_json(OUT / "feedback_corrections.jsonl", orient="records", lines=True)
