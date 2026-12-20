# %% [markdown]
# # Day 46 — Inference patterns: batch, online, streaming, edge; latency, throughput, SLOs
#
# 1. Measure what one ONNX Runtime call costs as a function of batch size, and fit a cost model.
# 2. Batch scoring: rows per second when you score a whole dataset at once.
# 3. Online serving: simulate Poisson traffic against one worker, with and without dynamic batching.
# 4. SLO arithmetic: error budgets and burn-rate alert thresholds.

# %%
import onnxruntime as ort

from labs.week_09.bench import latency_ms, make_session
from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.servable import get_splits
from labs.week_10.artifacts import ensure_bundle
from labs.week_10.queueing import (
    capacity_rps,
    fit_linear_cost,
    poisson_arrivals,
    simulate,
)
from labs.week_10.slo import (
    SRE_WORKBOOK_POLICY,
    budget_consumed,
    burn_rate,
    error_budget_minutes,
    hours_to_exhaustion,
)

bundle = ensure_bundle()
splits = get_splits()
session = make_session(bundle / "model.onnx")
print("onnxruntime", ort.__version__, "- model:", bundle / "model.onnx")

# %% [markdown]
# ## 1. Latency versus batch size
#
# One CPU thread, warmed up, 200 calls per batch size. The question: how much of a call is fixed
# overhead (kernel launch, memory allocation, Python-to-C++ crossing) and how much grows per row?

# %%
test_feed = frame_to_onnx_feed(splits.test_raw)
sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
p50s = []
print(f"{'batch':>6} {'p50 ms':>9} {'p99 ms':>9} {'rows/s':>12} {'ms/row':>9}")
for b in sizes:
    feed = {k: v[:b] for k, v in test_feed.items()}
    stats = latency_ms(session, feed, warmup=20, iters=200)
    p50s.append(stats["p50"])
    print(
        f"{b:>6} {stats['p50']:>9.3f} {stats['p99']:>9.3f} "
        f"{b / (stats['p50'] / 1000):>12,.0f} {stats['p50'] / b:>9.4f}"
    )
cost = fit_linear_cost(sizes, p50s)
print(f"\nfitted cost(b) = {cost.fixed:.3f} ms + {cost.per_row:.4f} ms * b")

# %% [markdown]
# ## 2. Batch scoring: the offline pattern
#
# No one is waiting on a single answer, so only throughput matters. Chunk size trades memory for
# per-call overhead.

# %%
import time

all_raw = splits.test_raw
feed_all = frame_to_onnx_feed(all_raw)
n = len(all_raw)
print(f"scoring {n} rows")
for chunk in (1, 16, 256, 4096):
    t0 = time.perf_counter()
    for start in range(0, min(n, 2000 if chunk == 1 else n), chunk):
        session.run(None, {k: v[start : start + chunk] for k, v in feed_all.items()})
    rows = min(n, 2000 if chunk == 1 else n)
    dt = time.perf_counter() - t0
    print(f"chunk={chunk:>5}: {rows / dt:>12,.0f} rows/s")

# %% [markdown]
# ## 3. Online serving: a queue in front of one worker
#
# Poisson arrivals at a multiple of the single-request capacity. Dynamic batching:
# `max_batch=64`, wait up to 2 ms for company. The SLO is "p99 below 20 ms".

# %%
SLO_MS = 20.0
base_capacity = capacity_rps(cost, 1)
print(f"capacity, batch size 1:  {base_capacity:>10,.0f} requests/s")
print(f"capacity, batch size 64: {capacity_rps(cost, 64):>10,.0f} requests/s\n")
print(
    f"{'load':>6} {'rps':>9} | {'policy':<12} {'p50':>8} {'p99':>9} {'mean batch':>10} "
    f"{'within SLO':>10}"
)
for load in (0.3, 0.8, 0.95, 1.2, 3.0):
    rate = load * base_capacity
    arrivals = poisson_arrivals(rate, 30_000, seed=1)
    for label, kwargs in (
        ("no batching", {"max_batch": 1, "max_wait_ms": 0.0}),
        ("batch<=64/2ms", {"max_batch": 64, "max_wait_ms": 2.0}),
    ):
        r = simulate(arrivals, cost, **kwargs)
        print(
            f"{load:>5.2f}x {rate:>9,.0f} | {label:<12} {r.percentile(50):>8.2f} "
            f"{r.percentile(99):>9.2f} {r.mean_batch:>10.1f} {r.slo_attainment(SLO_MS):>9.1%}"
        )

# %% [markdown]
# ### 3b. A model where the fixed cost dominates
#
# The logistic regression is so cheap that Python and HTTP overhead will dominate in a real service
# (Day 47). Large networks, and GPUs in particular, look different: a launch costs milliseconds
# whatever the batch size. The numbers below are **assumed, not measured**: 8 ms fixed plus 0.25 ms
# per row, SLO p99 below 100 ms.

# %%
from collections.abc import Callable


def heavy(b: int) -> float:
    return 8.0 + 0.25 * b


heavy_fn: Callable[[int], float] = heavy
cap1 = capacity_rps(heavy_fn, 1)
print(f"capacity, batch 1: {cap1:,.0f} rps; batch 32: {capacity_rps(heavy_fn, 32):,.0f} rps\n")
print(
    f"{'load':>6} {'rps':>7} | {'policy':<13} {'p50':>8} {'p99':>9} {'mean batch':>10} {'<=100ms':>8}"
)
for load in (0.5, 0.9, 2.0, 8.0):
    rate = load * cap1
    arrivals = poisson_arrivals(rate, 20_000, seed=3)
    for label, kwargs in (
        ("no batching", {"max_batch": 1, "max_wait_ms": 0.0}),
        ("batch<=32/5ms", {"max_batch": 32, "max_wait_ms": 5.0}),
    ):
        r = simulate(arrivals, heavy_fn, **kwargs)
        print(
            f"{load:>5.1f}x {rate:>7,.0f} | {label:<13} {r.percentile(50):>8.1f} "
            f"{r.percentile(99):>9.1f} {r.mean_batch:>10.1f} {r.slo_attainment(100):>7.1%}"
        )

# %% [markdown]
# Little's law, `L = lambda * W`, as a sanity check on the simulator: the average number of
# requests in the system equals arrival rate times average time in system.

# %%
rate = 0.8 * base_capacity
arrivals = poisson_arrivals(rate, 30_000, seed=2)
r = simulate(arrivals, cost, max_batch=1)
mean_w_s = r.latencies_ms.mean() / 1000
time_avg_in_system = r.latencies_ms.sum() / r.makespan_ms  # integral of N(t) dt / T
print(f"lambda={rate:,.0f}/s  W={mean_w_s * 1000:.3f} ms  =>  lambda*W = {rate * mean_w_s:.2f}")
print(f"time-averaged requests in the system, counted directly: {time_avg_in_system:.2f}")

# %% [markdown]
# ## 4. SLO arithmetic

# %%
for slo in (0.99, 0.999, 0.9999):
    print(f"SLO {slo:.2%}: error budget {error_budget_minutes(slo):>7.1f} min per 30 days")
print()
print(f"{'long/short window':<18} {'burn rate':>9} {'budget used':>12}  {'drains in':>10}  action")
for long, short, rate, action in SRE_WORKBOOK_POLICY:
    hours = {"1h": 1, "6h": 6, "1d": 24, "3d": 72}[long]
    print(
        f"{long + '/' + short:<18} {rate:>9.1f} {budget_consumed(rate, hours):>11.1%} "
        f"{hours_to_exhaustion(rate):>8.0f} h  {action}"
    )
print(
    "\nobserved 0.5% errors against a 99.9% SLO burns at "
    f"{burn_rate(0.005, 0.999):.1f}x the sustainable rate"
)
