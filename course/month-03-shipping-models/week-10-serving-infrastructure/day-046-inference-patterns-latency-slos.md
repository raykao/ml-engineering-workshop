# Day 46 — Inference patterns: batch, online, streaming, edge; latency, throughput, SLOs (service-level objectives)

> **Month 3 · Week 10 · Session 46 of 120** · ~2 hours
> **Prerequisites:** Day 43 (ONNX Runtime sessions), Day 45 (the model bundle layout)
> **You will leave with:** a way to choose between **batch**, **online**, **streaming** and **edge** inference for a given model, a measured cost curve for one ONNX Runtime call, a small queueing simulator that shows when **dynamic batching** helps and when it hurts, and the SLO arithmetic (error budgets and burn rates) that Day 50's alerts are built on.

## Learning objectives

- **Choose** an inference pattern (batch, online, streaming, edge) from the freshness, latency and volume requirements of a use case.
- **Distinguish** latency from throughput and **explain** why percentiles, not averages, go into an SLO.
- **Measure** how model-call latency scales with batch size and **fit** a fixed-plus-per-row cost model.
- **Predict**, with a simulation, how a server behaves as load approaches and passes its capacity, with and without dynamic batching.
- **Compute** an error budget and a burn rate, and say what a "14.4×" alert means.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | Four patterns, latency vs throughput, queueing, batching, SLOs |
| 0:50–1:45 | Build | Cost curve, batch scoring, queue simulation, SLO arithmetic |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Day 45's bundle has `model.onnx`, `manifest.json` and `SHA256SUMS`. Which of them would a serving container check before it reports ready, and why?
2. In Kubernetes terms, what is the difference between a liveness and a readiness probe?
3. A service's mean latency is 20 ms. Can you tell from that whether users are happy?

<details>
<summary>Answers</summary>

1. `SHA256SUMS` against the actual files, so a corrupted or swapped model never serves traffic. (The `manifest.json` records the version and decision threshold that the service reports.)
2. Liveness asks "should this container be restarted?"; readiness asks "should this pod receive traffic right now?". A pod that is still loading a model is alive but not ready.
3. No. A mean hides the shape: 20 ms could be every request at 20 ms, or 95% at 5 ms and 5% at 300 ms. You need percentiles.

</details>

## Learn (40 min)

You already know how to run a stateless service. What changes with a model is that the **unit of work is a tensor operation whose cost depends on how many rows you hand it at once**, and that the model's inputs must be computed *the same way* they were in training. This session is about the first half: how a request-shaped world meets a batch-shaped computation.

### Four inference patterns

| Pattern | Who calls the model, and when | Typical latency target | Typical infrastructure |
| --- | --- | --- | --- |
| **Batch** (offline) | A scheduled job scores a whole table: "every PR opened last night" | Minutes to hours for the *job*; no per-row latency | Spark, a Kubernetes `Job` or `CronJob`, a warehouse UDF; write results to a table |
| **Online** (real-time, request/response) | A user or service waits for the answer: "will this build fail?" at PR time | Tens to hundreds of milliseconds, p99 | An HTTP or gRPC service behind a load balancer (today's focus) |
| **Streaming** | Events arrive on a log; the model scores each as it passes and emits a result event | Sub-second, but *asynchronous*: the producer does not wait | Kafka plus a stream processor (Flink, Kafka Streams), or a consumer service; features often need windowed state |
| **Edge** (on-device) | The model runs where the data is: a phone, a browser, a camera, a gateway | Milliseconds, with no network | ONNX Runtime Mobile or Web, TensorFlow Lite, Core ML; the model *ships inside the app* |

Choose by asking four questions, in this order.

1. **How fresh must the answer be?** If a nightly refresh is fine, batch is the cheapest and simplest pattern by a wide margin. It needs no autoscaling, no p99, and a failed run can simply be rerun. Many "real-time" requirements dissolve here.
2. **Is a human or a caller blocked on the answer?** If so, online. If the answer triggers a downstream action but nobody waits, streaming is usually more robust than synchronous calls, because the broker absorbs bursts.
3. **Where are the *features*?** The model is the easy part. An online model needs its features at request time: either the caller sends them (our case) or the service looks them up in a store. This is the **training-serving skew** problem from Month 1, now in production: the feature code in the service must match the training code.
4. **Can the model reach the data, or must the data reach the model?** Privacy, bandwidth and offline operation push toward edge. The cost is that you now distribute *model updates* like app releases, and you cannot see what the model does without telemetry you design yourself.

**Our build-failure model** could honestly live in any of the first three. Scoring every PR *as it opens* is online (a bot comment within a second or two). Scoring the whole backlog for a dashboard is batch. Scoring the CI event stream so a runner can be pre-warmed is streaming. This workshop builds the online service because it exposes the most engineering.

> **In production:** the patterns are not exclusive. A common shape is *batch for the heavy features, online for the light ones*: a nightly job computes "author's failure rate over 90 days" into a store, and the online service joins it to the live request. Knowing which feature lives on which side is half of a serving design.

> **Where it breaks:** "we need real time" is often a want rather than a requirement. Real-time costs always-on replicas, a latency SLO, on-call, and a feature-freshness problem. Ask what the decision loses if the answer is an hour old.

### Latency and throughput are different currencies

- **Latency**: the time one request takes, measured by whoever is waiting.
- **Throughput**: how many requests (or rows) per second the system completes.

They trade against each other through **batching**. A model call has a **fixed cost** (dispatching the graph, allocating buffers, touching every weight) plus a **per-row cost**. When the fixed part dominates, handing the model 64 rows costs barely more than handing it 1, so throughput per row improves dramatically while latency for the *first* row in the batch is no better, and may be worse if it had to wait for company.

On CPU, for a small model like ours, the lab measures a single ONNX Runtime call at different batch sizes:

```text
 batch    p50 ms    p99 ms       rows/s    ms/row
     1     0.077     0.250       12,991    0.0770
     8     0.105     0.220       75,907    0.0132
    64     0.161     0.345      396,781    0.0025
   128     0.253     0.367      506,601    0.0020
   256     0.328     0.618      780,819    0.0013
   512     0.646     3.898      792,118    0.0013

fitted cost(b) = 0.093 ms + 0.0011 ms * b
```

Two things to notice. First, latency grows slowly at first (the fixed cost dominates: 64 rows take about twice as long as one) and then linearly, so cost per row falls by a factor of 60 between batch 1 and batch 512. Second, the numbers are *noisy*: the host was running a load average above 20 while this ran, and an earlier run of the same script had batch 1 at 0.111 ms and a different fitted line (0.072 ms + 0.0012 ms per row). Treat the shape as the lesson, not the third decimal. That is also why SLOs use percentiles and why you benchmark with many iterations.

### Why percentiles

A latency distribution has a long right tail (garbage collection pauses, a slow disk, a cold cache, queueing behind another request). The mean is dragged by the tail and describes nobody's experience; **p50** describes the typical request; **p99** is what one request in a hundred sees. A user session makes many requests, so the chance that *some* request in a page load hits the p99 is high. Alerts and SLOs therefore use a percentile (or, equivalently, "the fraction of requests faster than a threshold").

### Queues: the hockey stick

A server that handles one request at a time is a **queue**. If requests arrive faster than the server finishes them, the queue grows without bound. Below capacity, waiting time is modest; as utilisation approaches 100%, waiting time grows sharply (the "hockey stick"); above capacity, latency increases linearly with time, forever. Two relations help build intuition:

- **Utilisation** = arrival rate ÷ service rate. Keep it well below 1 (a common target is 50–70%) so bursts do not turn into queues.
- **Little's law**: the average number of requests in the system equals arrival rate × average time in the system, `L = λ·W`. It holds for any stable queue, and it is how you convert a latency SLO and a request rate into a concurrency (and so a thread, connection or replica count). The lab checks it on its own simulation at 0.8× load: λ = 8,531/s and a mean time in system W = 0.297 ms give λ·W = 2.54, and counting the requests in the system directly over time gives 2.55.

### Dynamic batching: trading a little latency for a lot of capacity

A model server can recover throughput by **batching** requests that arrive close together into one model call. **Dynamic batching** does it on the fly with two knobs: a maximum batch size and a maximum wait (how long the oldest queued request may be delayed to let others join). Day 48 shows Triton's and BentoML's versions. The lab simulates it:

- Requests arrive as a Poisson process (random, memoryless, the standard model of independent users).
- One worker serves one batch at a time; a batch of `b` rows costs `fixed + per_row·b` using the curve you just fitted.
- With batching on, the worker waits up to `max_wait` after the oldest queued request, or until `max_batch` are queued, then runs what it has.

On our cheap model the numbers are: capacity with batch size 1 is about 10,700 requests/s; with batches of 64, about 398,000.

```text
  load       rps | policy            p50       p99 mean batch within SLO
 0.30x     3,199 | no batching      0.09      0.27        1.0    100.0%
 0.30x     3,199 | batch<=64/2ms     1.25      2.10        7.4    100.0%
 0.95x    10,131 | no batching      0.75      2.89        1.0    100.0%
 0.95x    10,131 | batch<=64/2ms     1.16      2.12       21.3    100.0%
 1.20x    12,797 | no batching    239.16    470.12        1.0      4.4%
 1.20x    12,797 | batch<=64/2ms     1.16      2.12       26.6    100.0%
 3.00x    31,992 | no batching    939.48   1858.99        1.0      1.1%
 3.00x    31,992 | batch<=64/2ms     1.09      2.14       61.2    100.0%
```

(`load` is a multiple of the batch-1 capacity; the SLO column is the share of requests finishing within 20 ms.)

Read it row by row. At low load batching is a **net loss**: p50 goes from 0.09 ms to 1.25 ms, because every request waits up to 2 ms for companions that mostly do not come. Around capacity the two are comparable. Past capacity the unbatched server collapses (4.4% of requests meet the SLO at 1.2× load, 1.1% at 3×) while the batched one barely notices, because larger batches make it *faster per request* exactly when load is higher. That is the whole argument for dynamic batching, and the reason the wait must be short and tunable.

Our model is so cheap that batching only matters at tens of thousands of requests per second, which one Python process cannot reach (Day 47 measures this). The lab therefore also simulates an **assumed** heavy model (8 ms fixed + 0.25 ms per row, 100 ms SLO), labelled "assumed, not measured" in the output. It stands in for a deep network on a GPU, where the fixed cost (kernel launches, moving data over PCIe) is large:

```text
capacity, batch 1: 121 rps; batch 32: 2,000 rps

  load     rps | policy             p50       p99 mean batch  <=100ms
  0.5x      61 | no batching        8.2      36.3        1.0  100.0%
  0.5x      61 | batch<=32/5ms     13.2      16.5        1.3  100.0%
  2.0x     242 | no batching    41589.6   81884.5        1.0    0.1%
  2.0x     242 | batch<=32/5ms     13.5      17.6        2.5  100.0%
  8.0x     970 | no batching    72275.2  142983.7        1.0    0.1%
  8.0x     970 | batch<=32/5ms     16.1      22.8       10.3  100.0%
```

Here batching costs about 5 ms of p50 at low load, but it turns a service that falls over at 121 requests per second into one that serves 970 at p99 under 23 ms. Note what the *mean batch* column says: at 8× load the average batch is only 10 rows, well below the maximum of 32. The server does not need full batches to win.

> **In production:** this is the same shape as request coalescing or a write-ahead log's group commit. If you have tuned `batch.max.size` and `linger.ms` on a Kafka producer, you already know the tradeoff and the knobs.

> **Where it breaks:** the simulator assumes one worker, a perfectly linear cost, and Poisson arrivals. Real traffic is bursty, GPUs have a per-batch-size performance cliff, and tail latency in a real server adds contributions the simulation ignores (serialisation, the event loop, garbage collection). Use a simulation to choose experiments, then confirm with a load test (Day 47).

### From latency numbers to an SLO

A **service-level indicator (SLI)** is a measurement ("fraction of `/v1/predict` requests that return non-5xx within 100 ms"). A **service-level objective (SLO)** is a target for it over a window ("99.9% over 30 days"). A **service-level agreement (SLA)** is an SLO with contractual consequences; you will mostly deal with SLOs.

The **error budget** is `1 − SLO`: the share of events allowed to be bad. A 99.9% SLO over 30 days leaves 0.1%, which for a time-based interpretation is 43.2 minutes of full outage:

```text
SLO 99.00%: error budget   432.0 min per 30 days
SLO 99.90%: error budget    43.2 min per 30 days
SLO 99.99%: error budget     4.3 min per 30 days
```

The **burn rate** is how fast you are spending that budget relative to "exactly on budget". At burn rate 1 the budget is gone at the end of the window; at 14.4 it is gone in `720 h / 14.4 = 50 h`. The Google SRE Workbook (chapter 5, "Alerting on SLOs") recommends **multi-window, multi-burn-rate** alerts: fire only when both a long and a short window exceed the threshold, so you page on fast, ongoing burns but not on a spike that has already ended.

```text
long/short window  burn rate  budget used   drains in  action
1h/5m                   14.4        2.0%       50 h  page
6h/30m                   6.0        5.0%      120 h  page
1d/2h                    3.0       10.0%      240 h  ticket
3d/6h                    1.0       10.0%      720 h  ticket

observed 0.5% errors against a 99.9% SLO burns at 5.0x the sustainable rate
```

"Budget used" is how much of the 30-day budget a burn at that rate consumes during the *long window*: 14.4 × 1 h ÷ 720 h = 2%. You will turn exactly this table into a Prometheus rule on Day 50.

**What is different for a model?** Everything above is generic service engineering. The ML-specific part is that *availability and latency are necessary but not sufficient*: a service can be fast, up and completely wrong. A model has a **quality** SLI too (accuracy, calibration, the share of predictions that agree with labels that arrive later), but labels arrive late, sometimes weeks later, so you also need *proxy* signals (input drift, output distribution). Weeks 10 and 11 build both kinds.

## Build (55 min)

All code is in [`labs/week_10/`](../../../labs/week_10/). The model bundle comes from [`artifacts.py`](../../../labs/week_10/artifacts.py): the logistic-regression build-failure model as ONNX, with Day 45's manifest and checksums. (If you trained your own model on Month 2, substitute its ONNX file; nothing in this session depends on the model.)

### Step 1: run the lab

```bash
uv run python labs/week_10/day_046_inference_patterns.py
```

It prints the four sections shown above. Read [`queueing.py`](../../../labs/week_10/queueing.py) (about 90 lines) alongside the output: `fit_linear_cost` is an ordinary least-squares line through measured points; `simulate` is a discrete-event loop that decides when each batch starts; `capacity_rps` is `batch / cost(batch)`.

### Step 2: break the simulation on purpose

1. Change `max_wait_ms` for the batched policy from 2 to 0 and re-run the 0.3× row. What happens to p50? (With no wait, batching only happens when requests queue up behind a busy worker, which is the *free* kind of batching.)
2. Make the heavy model heavier (`fixed = 20 ms`). How does the maximum useful batch size change?
3. Replace Poisson arrivals with a bursty process (for example, 50 requests at the same instant every 500 ms). Which policy is more sensitive?

### Step 3: write down an SLO for your service

Fill in this table in `ml-lab/journal/day-046.md` for the build-failure predictor as an online service on pull requests:

| Item | Your answer |
| --- | --- |
| Pattern | online / batch / streaming / edge, and why |
| Availability SLI and SLO | |
| Latency SLI and SLO (percentile and threshold) | |
| Quality SLI (what, with what delay) | |
| Burn-rate alert pair for the fastest page | |

A reasonable first answer: online; 99.9% of `/v1/predict` calls non-5xx over 30 days; 99% of calls under 100 ms; "precision at the decision threshold, measured when CI outcomes arrive (minutes later), with a weekly roll-up"; 14.4× over 1 h and 5 m.

### Tests

[`test_queueing.py`](../../../labs/week_10/test_queueing.py) checks the simulator against properties that must hold: every request is served once and never faster than the work; an idle unbatched server has latency equal to the service time; overload blows up the unbatched policy but not the batched one; batching adds latency at low load; the cost fit recovers known parameters; and the error-budget arithmetic is right. (Little's law is checked in the lab script itself, which prints λ·W next to the measured average.) Run:

```bash
uv run pytest labs/week_10/test_queueing.py -q
```

## Reflect (15 min)

### Check your understanding

1. The nightly job scores 2 million rows in about 2.5 seconds on this model when scored in chunks of 4,096 (about 830,000 rows/s), but only a few hundred thousand rows a minute (about 6,000 rows/s) when each row is scored by a separate call. Explain the gap without mentioning the model.
2. At 0.3× load, dynamic batching raised p50 from 0.09 ms to 1.25 ms. Your product owner says "so turn it off". What would you ask before agreeing?
3. A service runs at 50% utilisation and p99 is 40 ms. Traffic doubles. Roughly what should you expect, and why is the answer not "p99 doubles"?
4. You see burn rate 6 for 20 minutes, then it drops to 0. Does the 6 h/30 m alert fire? Why was it designed that way?
5. Name one reason to prefer streaming over online for a model that blocks nothing, and one reason not to.

<details>
<summary>Answers</summary>

1. Each call pays the fixed cost (graph dispatch, input conversion, allocation); scoring 4,096 rows in one call pays it once. In the lab, one row per call gives roughly 6,000–13,000 rows/s; large batches give roughly 400,000–800,000.
2. Whether the SLO is about latency at low load or about survival at high load; what the real latency budget is (1.2 ms may be irrelevant against a 100 ms SLO); how bursty traffic is (peaks are where batching pays); and whether the wait can be reduced (for example, 0.5 ms) to keep most of the gain. The decision should use the p99 at peak, not the p50 at idle.
3. Utilisation goes to about 100%, which is the steep part of the hockey stick, so p99 can rise by far more than 2× or the queue can grow without bound. Scale replicas before that point (or enable batching).
4. No. The long-window (6 h) average does not exceed 6× after 20 minutes of burn, and the short window has recovered. Requiring both prevents paging for something that already ended, and also stops a long window from continuing to fire for hours after recovery.
5. For: the broker absorbs bursts, producers are decoupled, retries are natural. Against: more infrastructure, windowed features need state, results are asynchronous so a human cannot be waiting, and failure handling (poison messages, ordering) becomes your problem.

</details>

### Journal prompt

In `ml-lab/journal/day-046.md`: *"Which inference pattern would I choose for my Month 2 model, and what is the single requirement that decides it? If I am wrong about that requirement, which pattern would I regret?"*

### Study with NotebookLM

Add to your Week 10 notebook:

- this session file,
- [`queueing.py`](../../../labs/week_10/queueing.py), [`slo.py`](../../../labs/week_10/slo.py) and [`day_046_inference_patterns.py`](../../../labs/week_10/day_046_inference_patterns.py) (upload the files),
- the SRE Workbook chapter [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/) (as a URL).

Prompts to run:

1. "Derive Little's law from first principles with a coffee-shop example, then apply it to an inference service with 200 requests per second and 50 ms average latency."
2. "Explain why a multi-window, multi-burn-rate alert pages less often than a simple threshold alert but detects real incidents about as quickly."
3. "List the failure modes of dynamic batching in production (head-of-line blocking, timeouts, uneven request sizes) and how each is mitigated."

## Stretch goals (optional)

- Add a second worker to `simulate` (a multi-server queue) and find how many workers the 1.2× load needs for 99% under 20 ms.
- Replace the linear cost with a step function (a GPU-like cliff at batch 32) and re-run. Does the best `max_batch` change?
- Measure the cost curve with `intra_op_num_threads` set to 1, 2 and 4. Does the fixed cost move?
- Implement a **token-bucket** admission controller in front of the simulator that sheds load above capacity. What happens to the SLO attainment of admitted requests?

## Further reading

- Google, *Site Reliability Engineering Workbook*, chapter 5: [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/).
- Google, *Site Reliability Engineering*, chapter 4: [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/).
- J. Dean and L. A. Barroso, [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/) (CACM, 2013).
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), chapter 7 on batch versus online prediction.
- NVIDIA Triton, [Batchers](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md) (the production version of the simulator's policy).

## New terms

**Batch inference**, **online inference**, **streaming inference**, **edge inference**, latency, throughput, tail latency, **dynamic batching**, Little's law, utilisation, service-level indicator (SLI), **service-level objective (SLO)**, service-level agreement (SLA), **error budget**, **burn rate**, multi-window alert
