# Day 98 — Online evaluation: tracing, user feedback, A/B tests

> **Month 5 · Week 20 · Session 98 of 120** · ~2 hours
> **Prerequisites:** Day 96 (the eval harness); Day 97 (gates and their error rates); Day 95 (PII redaction); Day 85 (MLflow tracking)
> **You will leave with:** a traced triage service with MLflow Tracing and OpenTelemetry GenAI attributes, maintainer feedback attached to traces, a measurement of how biased feedback-based accuracy is, spans exported over OTLP, and the arithmetic to plan an A/B test without fooling yourself

## Learning objectives

- **Explain** what offline evals can't tell you, and which online signals fill the gap.
- **Instrument** an LLM service with traces and spans, using MLflow Tracing and the OpenTelemetry GenAI semantic conventions, without logging personal data.
- **Capture** user feedback on traces and **explain** why accuracy computed from feedback is biased, and how a random audit fixes it.
- **Plan** an A/B test: randomisation unit, metric, sample size, duration; and **check** it for sample-ratio mismatch and peeking.
- **Choose** between shadow mode, canary, A/B test and interleaving for a model change.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 85, 95 and 97 |
| 0:10–0:45 | Learn | Offline vs online; tracing and semantic conventions; feedback and its biases; A/B tests and their traps |
| 0:45–1:35 | Build | Traced service → feedback on traces → OTLP export → A/B arithmetic |
| 1:35–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 85 you logged fine-tuning runs to MLflow: parameters, metrics, artifacts. What's the unit of logging there, and why is it the wrong unit for a model serving requests?
2. Day 95's `redact()` replaced emails and tokens with placeholders. Where else, besides the model's input, could personal data from an issue end up once the bot is in production?
3. Day 97 showed a 149-item eval can't reliably see a 5-point regression. Production sees hundreds of issues a day. Does that mean production data solves the problem?

<details>
<summary>Answers</summary>

1. A run: one training job with its settings and results. A service handles thousands of independent requests, each with its own input, output, latency and outcome. The unit there is the request: a trace.
2. Logs, traces, error reports, analytics events, caches, feedback records and any dataset built from them later (including the next fine-tuning set). Anything you record about a request is a copy of the request.
3. Partly. Production has volume, but usually no ground-truth labels: you only learn the right answer when someone corrects the bot, and who corrects it isn't random. Volume without labels, or with biased labels, can be confidently wrong.

</details>

## Learn (35 min)

### 1. What offline evals miss

Your offline eval set is a sample of the past, labelled carefully, frozen. Production differs in ways the eval set can't show:

- **Drift.** New products, new phrasing, a new class of issue after a release ("the v3 migration broke my config"). Today's lab sends the release 80 fresh issues from the generator with a new seed and gets 0.675 accuracy, against 0.765 offline. With 80 issues the 95% interval is [0.566, 0.768], so this could be chance. Telling chance from drift is the job.
- **The whole system.** Offline you evaluate the model. Online, users meet the redaction step, the prompt, timeouts, retries, the label-writing API and the UI. Any of them can fail.
- **Behaviour.** Do maintainers keep the bot's label, or change it? Do they stop reading its suggestions? An offline eval measures correctness; only production measures usefulness.
- **Cost and latency** under real load.

Online evaluation is three activities: **observe** every request (tracing), **collect judgements** on some of them (feedback, audits), and **compare** versions under real traffic (A/B tests and their cheaper cousins). Errors found online go back into the eval set and the training data (Day 99).

### 2. Tracing: one trace per request

A **trace** records one request end to end. It's a tree of **spans**, one per step, each with a name, start and end time, inputs, outputs, attributes and status. The triage bot's trace:

```text
triage_issue (CHAIN)           inputs: issue number, title, body (redacted)   output: "bug"
├── redact (PARSER)            attribute: redacted = true
├── generate (LLM)             inputs: prompt   outputs: reply   gen_ai.* attributes
└── parse (PARSER)             output: label
```

MLflow Tracing (built on OpenTelemetry) gives you this with a decorator and a context manager:

```python
@mlflow.trace(name="triage_issue", span_type=SpanType.CHAIN)
def triage_issue(issue_number, title, body, user):
    mlflow.update_current_trace(tags={"model_version": "triage-v1", "prompt_version": "triage-label-v1"},
                                metadata={"mlflow.trace.user": user})
    with mlflow.start_span("redact", span_type=SpanType.PARSER) as span:
        ...
```

What to put on a trace, and what not to:

| Record | Why |
| --- | --- |
| Model version and weight fingerprint, prompt version | To slice every online metric by version, and to reproduce a bad answer offline with the harness |
| Latency per span, token counts, errors | Cost and performance, and finding the slow step |
| The input *after* redaction | Debugging and building eval items, without copying personal data into a second system |
| User or session id (pseudonymous) | Joining feedback, counting affected users |
| **Not:** raw personal data, secrets, full documents from retrieval when an id would do | Traces are often kept longer and seen by more people than the source data |

Many frameworks are auto-instrumented: `mlflow.openai.autolog()`, `mlflow.langchain.autolog()` and others create spans for every call with no code. Our model is a local `transformers` model behind our own function, so we write the spans ourselves.

### 3. OpenTelemetry and the GenAI semantic conventions

Tracing is only portable if everyone names things the same way. **OpenTelemetry** (OTel) is the open standard for traces, metrics and logs, and its **semantic conventions** define attribute names. The **GenAI semantic conventions** define spans for model calls, embeddings, tool execution and agents, with attributes such as:

| Attribute | Example |
| --- | --- |
| `gen_ai.operation.name` | `chat`, `embeddings`, `execute_tool`, `invoke_agent` |
| `gen_ai.provider.name` | `openai`, `azure.ai.inference`, or your own (`huggingface` here) |
| `gen_ai.request.model`, `gen_ai.response.model` | The model you asked for, and the one that answered |
| `gen_ai.request.temperature`, `gen_ai.request.max_tokens`, `gen_ai.request.seed` | Decoding settings |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | Token counts, for cost |
| `gen_ai.prompt.name`, `gen_ai.prompt.version` | Which prompt template |

Two things to know about their status. In 2026 the GenAI conventions moved out of the main semantic-conventions repository into their own, [open-telemetry/semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai), whose first release, v0.1.0, came out in November 2026. And they're still at **Development** stability: names can change between releases. Pin the version you follow (the repository's README explains the schema URL to put in your telemetry) and expect to migrate. There's also a draft `gen_ai.evaluation.result` event for attaching evaluation scores to a span.

MLflow reads these attributes: in the lab, `trace.info.token_usage` is aggregated from the `gen_ai.usage.*` attributes on the LLM span. And MLflow can send its spans to any OTel collector instead of its own store: set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (and `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`), and spans go over **OTLP**, the OTel wire protocol, to Jaeger, Grafana Tempo, Azure Monitor, Datadog or whatever your platform team runs. Set `MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT=true` if you want them in MLflow as well. If you run infrastructure already, this is the important part: LLM traces belong in the same observability stack as everything else, joined to the HTTP and database spans around them.

### 4. Feedback, and why it lies

Production rarely gives you labels for free. What you get:

- **Explicit feedback:** thumbs up/down, a star rating, a "wrong label" button.
- **Corrections:** a maintainer changes the bot's label. That's feedback *and* a new labelled example.
- **Implicit signals:** the label was kept for 7 days; the issue was closed as "not planned"; the user rephrased their question.

MLflow attaches feedback to traces as **assessments**: `mlflow.log_feedback(trace_id=..., name="label_correct", value=False, source=AssessmentSource(source_type=HUMAN, source_id="maintainer-1"), rationale="relabelled feature -> question")`. A correction also gets `mlflow.log_expectation(..., name="expected_label", value="question")`: the ground truth, ready to export as eval or training data. The same API records feedback from an LLM judge (`source_type=LLM_JUDGE`) or a code check, so all judgements about a request live in one place. One practical detail the lab hit: traces are written asynchronously, so call `mlflow.flush_trace_async_logging()` before attaching feedback to a trace you just created, or you'll get "trace not found".

Feedback is **not a random sample**. People report problems more than they confirm successes. In the lab, maintainers give feedback on 60% of wrong labels and 10% of right ones. The result:

```text
accuracy according to feedback: 0.350   true accuracy: 0.675
```

Feedback-based accuracy is off by a factor of two. It's still useful: it finds errors cheaply, and its trend matters (if the share of negative feedback doubles after a release, something changed). It isn't an estimate of accuracy. Other biases to expect: a vocal minority of users produce most feedback; people stop giving feedback when nothing seems to happen; the UI's wording changes the rate.

The fix is a **random audit**: have someone label a random sample of traces each week. In the lab, 30 random traces give 0.633 with a 95% interval of [0.455, 0.781]. Unbiased, but wide. Audits are how you get a trustworthy online accuracy, and the audited traces become new eval items for the harness.

### 5. Comparing versions online

Ways to compare a candidate with the release under real traffic, from cheapest to most rigorous:

| Method | How | Measures | Risk to users |
| --- | --- | --- | --- |
| **Shadow mode** | Candidate runs on a copy of traffic; its answers are logged, not shown | Agreement with the release, latency, cost, crashes | None |
| **Canary** | A small share (1–5%) of traffic gets the candidate, watched for errors | Operational health | Small |
| **A/B test** | Users or units are randomly split; each arm sees one version | Causal effect on user behaviour | Half the traffic |
| **Interleaving** | (Ranking and search) Both versions' results are mixed in one list | Preference, with far fewer users | Small |

For the triage bot, shadow mode is the obvious first step: run v2 on every new issue, log its label next to v1's, and audit the disagreements. Disagreements are where the two versions differ, so a few dozen audited disagreements tell you more than hundreds of random issues.

### 6. A/B tests: the arithmetic and the traps

An A/B test randomly assigns **units** to arms and compares a metric. Decisions to make before starting:

- **The unit.** Issue, repository or maintainer? If maintainers see labels from both arms, what they learn from one affects the other (interference). Randomising by repository keeps each maintainer in one arm, at the cost of fewer, lumpier units.
- **The metric.** One primary metric decided in advance, such as the **keep rate** (share of bot labels still in place after 7 days). Plus **guardrail metrics** that must not get worse: latency, cost per issue, the rate of "bot was wrong" reports.
- **The sample size**, from the smallest effect you care about. For a keep rate of 0.80, 5% two-sided significance and 80% power:

| Detect 0.80 → | Issues per arm | Days at 300 issues/day |
| --- | --- | --- |
| 0.81 | 24,641 | 164 |
| 0.82 | 6,039 | 40 |
| 0.83 | 2,629 | 17.5 |
| 0.85 | 906 | 6 |
| 0.90 | 199 | 1.3 |

The required sample grows with 1/effect². Halving the effect you want to detect quadruples the traffic. A small project can't run A/B tests for small improvements; it should rely on offline evals and shadow mode, and use A/B tests for big changes.

Then the traps:

- **Sample-ratio mismatch (SRM).** You asked for 50/50 and got 5,000 vs 5,400. A chi-square test gives p = 8.8 × 10⁻⁵: something in the assignment or the logging is broken (one arm crashes more and loses its events, bots are filtered differently, a cache serves one arm). Don't analyse the metric; find the bug. Check SRM before looking at results, every time.
- **Peeking.** Checking the p-value every day and stopping when it dips below 0.05 inflates false positives. The lab simulates two identical arms: one look gives the advertised 5% false-winner rate; 10 looks give 18%; 20 looks give 23%. Either fix the sample size in advance and look once, or use a method designed for continuous monitoring: sequential tests or "always valid" p-values ([Johari et al.](https://arxiv.org/abs/1512.04922)), which most experimentation platforms now offer.
- **Novelty and learning effects.** Maintainers may check the new bot's labels more carefully at first. Run for at least a full week to cover weekly cycles.
- **Multiple metrics.** Twenty metrics at 5% will show one "significant" change by chance. Pre-register the primary metric.

## Build (50 min)

```bash
uv run python labs/week_20/day_098_online_eval.py
```

It took about a minute on our shared reference host. It uses port 18510 on 127.0.0.1 for a tiny OTLP receiver, and writes `labs/week_20/output/mlflow.db`. Start the MLflow UI against that file afterwards to browse the traces:

```bash
uv run mlflow ui --backend-store-uri sqlite:///labs/week_20/output/mlflow.db --port 18511
```

### Step 1 — A traced triage service (15 min)

The lab draws 80 "production" issues from the generator with a new seed, plants an email address in 10 of them, and serves them through `triage_issue()`:

```text
served 80 issues in 38 s; true accuracy 0.675
one trace: [('triage_issue', 'CHAIN'), ('redact', 'PARSER'), ('generate', 'LLM'), ('parse', 'PARSER')]
token usage, aggregated from the gen_ai.usage.* attributes: {'input_tokens': 107, 'output_tokens': 1, 'total_tokens': 108}
issues with planted emails: 10; redaction spans that fired: 10; model inputs in traces that still contain an email: 0
```

The last line is a test of the tracing itself: no trace stored an email address. Open the MLflow UI, select the `week20-triage-online` experiment and the **Traces** tab. Open a trace and click through its spans. Find the `generate` span's attributes, and filter traces by the `model_version` tag.

Try this: move the `redact` span *after* `generate` (so the raw body reaches the model and its span inputs), rerun, and watch the last number go to 10. That's the bug you want a test for.

### Step 2 — Feedback on traces (10 min)

Simulated maintainers relabel 60% of wrong labels and confirm 10% of right ones. Each gives `log_feedback`; each correction also gives `log_expectation`. Then the lab reads them back with `mlflow.search_traces(..., return_type="list")` and each trace's `info.assessments`:

```text
80 triage-v1 traces in the experiment, 80 from this run; feedback on 20
accuracy according to feedback: 0.350   true accuracy: 0.675
corrections available as new labelled data: 13
random audit of 30 traces: accuracy 0.633, 95% CI [0.455, 0.781] (unbiased, but wide)
```

The 13 corrections are written to `labs/week_20/output/feedback_corrections.jsonl`. They're the most valuable output of the whole lab: real failures with the right answer. Day 99 is about what to do with them.

In the UI, open a trace that got a correction and find the feedback and expectation in its assessments panel.

### Step 3 — The same spans over OTLP (10 min)

The lab starts a 20-line HTTP server that accepts OTLP/HTTP protobuf, then runs a small traced function in a subprocess with three environment variables set:

```bash
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:18510/v1/traces
OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
OTEL_SERVICE_NAME=triage-bot
```

```text
child exit code 0; OTLP requests received: 1
resource: {'service.instance.id': '01bc030c-…', 'service.name': 'triage-bot'}
  span 'generate': {'gen_ai.operation.name': '"chat"', 'gen_ai.request.model': '"SmolLM2-135M"', 'gen_ai.usage.input_tokens': '87', 'gen_ai.usage.output_tokens': '2'}
  span 'triage_issue': (no gen_ai.* attributes)
```

Notice the quotes inside the string values: MLflow serialises attribute values as JSON before handing them to OpenTelemetry, so a collector sees `"chat"` (with quotes) rather than `chat`. Check how your backend displays them before you build dashboards on exact matches. If you run a real collector, point the endpoint at it instead; the [MLflow OTel export docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/export/) list the variables, including the dual-export switch.

### Step 4 — A/B arithmetic (15 min)

```text
issues needed per arm (5% two-sided, 80% power):
  0.80 -> 0.81:  24641 per arm,  164.3 days at 300 issues/day
  0.80 -> 0.82:   6039 per arm,   40.3 days at 300 issues/day
  0.80 -> 0.83:   2629 per arm,   17.5 days at 300 issues/day
  0.80 -> 0.85:    906 per arm,    6.0 days at 300 issues/day
  0.80 -> 0.90:    199 per arm,    1.3 days at 300 issues/day

one experiment: A 2160/2700 = 0.800, B 2194/2629 = 0.835, diff +0.035, 95% CI [+0.014, +0.055], p = 0.00111
sample-ratio check for a 50/50 split: p = 0.331   (5000 vs 5400 would give p = 8.8e-05: stop and debug the assignment)

identical arms, 1000 users each, keep rate 0.80; stop at the first p < 0.05:
   1 looks: false-positive rate 0.050
   2 looks: false-positive rate 0.082
   5 looks: false-positive rate 0.142
  10 looks: false-positive rate 0.181
  20 looks: false-positive rate 0.232
```

The functions are in `labs/week_20/abtest.py`, with tests in `test_abtest.py` (the sample size matches the textbook formula, the SRM check flags a broken split, peeking inflates false positives). Read `sample_size_per_arm` and find the 1/(p₁ − p₂)² term.

Try this: the "one experiment" was simulated with a true effect of 3 points (0.80 → 0.83) and the planned sample of about 2,600 per arm. Change the seed in the lab a few times and count how often the interval excludes zero. You planned for 80% power: is that roughly what you see?

## Reflect (25 min)

### Check your understanding

1. Name three things a trace for an LLM request should record and one thing it shouldn't.
2. Why does the lab's feedback say the model is 35% accurate when it's really 67.5%? What would you use instead to estimate accuracy?
3. What does the OpenTelemetry GenAI convention's "Development" status mean for you as a platform owner?
4. An A/B test was planned at 50/50 and logged 5,000 vs 5,400 units. What do you do?
5. Your product manager checks the A/B dashboard every morning and wants to stop as soon as it's significant. What's the problem, and what are two ways to fix it?
6. For a change to the triage bot, why would you run shadow mode before an A/B test?

<details>
<summary>Answers</summary>

1. Any three of: model version and fingerprint, prompt version, decoding settings, latency per step, token counts, errors, the redacted input and the output, a pseudonymous user id. It shouldn't record raw personal data or secrets (or large retrieved documents when an id would do).
2. Maintainers mostly give feedback when the bot is wrong (60% of errors vs 10% of correct labels), so the feedback sample is mostly errors. Use a random audit: label a random sample of traces. It's unbiased, and you can put a confidence interval on it.
3. Attribute and span names may change between releases. Pin the version you emit (with its schema URL), keep instrumentation in one place so a rename is one change, and expect to migrate dashboards and queries.
4. Don't read the metric. A chi-square test says the split is very unlikely under 50/50 (p ≈ 9 × 10⁻⁵), so assignment or logging is broken. Find out why (crashes, filtering, caching, bots) and rerun.
5. Checking repeatedly and stopping at the first significant result inflates the false-positive rate (18% with 10 looks in the lab). Fix the sample size in advance and look once at the end, or use a sequential method with always-valid p-values built for continuous monitoring.
6. Shadow mode costs users nothing, catches crashes, latency and cost problems, and shows where the two versions disagree, so you can audit exactly those issues. An A/B test exposes half the traffic and needs thousands of issues to detect small effects.

</details>

### Journal prompt

Pick a service you run today. Sketch the trace for one request through it if an LLM call were added: spans, attributes, what's redacted. Where would the traces go in your current observability stack, and who'd be allowed to read them?

### Study with NotebookLM

Add this session, the [MLflow Tracing docs](https://mlflow.org/docs/latest/genai/tracing/), the [MLflow user-feedback guide](https://mlflow.org/docs/latest/genai/tracing/collect-user-feedback/) and [Always Valid Inference](https://arxiv.org/abs/1512.04922) to your **Week 20** notebook.

Prompts:

- "Design the trace schema for a retrieval-augmented chatbot using the OpenTelemetry GenAI conventions. Which attributes are required, recommended and opt-in, and why would some be opt-in?"
- "Give me four A/B test results with problems (SRM, peeking, novelty, multiple metrics) and ask me to spot each."
- "Explain selection bias in user feedback with three examples from products I'd know."

## Stretch goals (optional)

1. **A real collector.** Run the OpenTelemetry Collector or Jaeger in a container (prefix your container names `mlw-m05-`, ports 18500–18599), point the OTLP endpoint at it and look at the spans there.
2. **Shadow mode.** Serve the 80 issues with v1, run Day 86's DPO adapter in shadow (a second span under the same trace), log both labels and count disagreements. Which issues would you audit first?
3. **Sequential testing.** Implement a simple sequential probability ratio test for the keep rate and rerun the peeking simulation with it.

## Further reading

- MLflow, [Tracing](https://mlflow.org/docs/latest/genai/tracing/) and [Collect user feedback](https://mlflow.org/docs/latest/genai/tracing/collect-user-feedback/).
- OpenTelemetry, [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai) (Development status).
- Kohavi, Tang and Xu, [Trustworthy Online Controlled Experiments](https://experimentguide.com/) (Cambridge University Press, 2020): the standard book on A/B testing, including SRM and peeking.
- Johari, Pekelis and Walsh, [Always Valid Inference: Bringing Sequential Analysis to A/B Testing](https://arxiv.org/abs/1512.04922) (2015).

## New terms

online evaluation, trace, span, span type, assessment, OpenTelemetry (OTel), semantic conventions, GenAI semantic conventions, OTLP, collector, explicit feedback, implicit feedback, selection bias, random audit, randomisation unit, interference, keep rate, guardrail metric, sample-ratio mismatch (SRM), peeking, sequential test, interleaving
