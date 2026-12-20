"""A tiny discrete-event simulator for an inference server with optional dynamic batching.

Requests arrive as a Poisson process. One worker serves one batch at a time. A batch costs
``cost_ms(batch_size)``, which the lab fits from real ONNX Runtime measurements:
``cost = fixed + per_row * batch_size``. With ``max_batch > 1`` the worker behaves like Triton's
dynamic batcher: it waits up to ``max_wait_ms`` after the oldest queued request arrived (or until
``max_batch`` requests are queued) and then runs whatever it has.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimResult:
    latencies_ms: np.ndarray
    batch_sizes: np.ndarray
    makespan_ms: float

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.latencies_ms, q))

    @property
    def throughput_rps(self) -> float:
        return len(self.latencies_ms) / (self.makespan_ms / 1000.0)

    @property
    def mean_batch(self) -> float:
        return float(self.batch_sizes.mean())

    def slo_attainment(self, threshold_ms: float) -> float:
        return float((self.latencies_ms <= threshold_ms).mean())


def poisson_arrivals(rate_rps: float, n: int, seed: int = 0) -> np.ndarray:
    """Arrival timestamps in milliseconds for a Poisson process of ``rate_rps`` requests/s."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(1000.0 / rate_rps, size=n))


def fit_linear_cost(batch_sizes: list[int], latencies_ms: list[float]) -> Callable[[int], float]:
    """Least-squares ``fixed + per_row * b`` through measured (batch size, latency) points."""
    per_row, fixed = np.polyfit(batch_sizes, latencies_ms, 1)
    fixed, per_row = max(float(fixed), 0.0), max(float(per_row), 0.0)

    def cost(b: int) -> float:
        return fixed + per_row * b

    cost.fixed, cost.per_row = fixed, per_row  # type: ignore[attr-defined]
    return cost


def simulate(
    arrivals_ms: np.ndarray,
    cost_ms: Callable[[int], float],
    max_batch: int = 1,
    max_wait_ms: float = 0.0,
) -> SimResult:
    n = len(arrivals_ms)
    latencies = np.empty(n)
    sizes: list[int] = []
    server_free = 0.0
    i = 0
    while i < n:
        ready = max(server_free, arrivals_ms[i])
        deadline = max(ready, arrivals_ms[i] + max_wait_ms)
        arrived_by_deadline = int(np.searchsorted(arrivals_ms, deadline, side="right"))
        end = min(arrived_by_deadline, i + max_batch, n)
        size = end - i
        launch = max(ready, arrivals_ms[end - 1]) if size == max_batch else deadline
        finish = launch + cost_ms(size)
        latencies[i:end] = finish - arrivals_ms[i:end]
        sizes.append(size)
        server_free = finish
        i = end
    return SimResult(latencies, np.array(sizes), float(server_free - arrivals_ms[0]))


def capacity_rps(cost_ms: Callable[[int], float], batch: int) -> float:
    """Maximum sustainable request rate when every batch is full."""
    return batch / (cost_ms(batch) / 1000.0)
