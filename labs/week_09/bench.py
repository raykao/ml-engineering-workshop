"""Small, honest benchmarking helpers for ONNX Runtime sessions (Day 44 onward)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def make_session(
    path: Path | str,
    level: ort.GraphOptimizationLevel = ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    threads: int = 1,
    save_optimized_to: Path | str | None = None,
) -> ort.InferenceSession:
    """CPU session with explicit options. One intra-op thread keeps benchmarks comparable."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = level
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    if save_optimized_to is not None:
        opts.optimized_model_filepath = str(save_optimized_to)
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_ms(
    session: ort.InferenceSession, feed: dict[str, np.ndarray], warmup: int = 20, iters: int = 200
) -> dict[str, float]:
    """Wall-clock per-call latency percentiles after a warm-up (first calls allocate and cache)."""
    for _ in range(warmup):
        session.run(None, feed)
    times = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter()
        session.run(None, feed)
        times[i] = (time.perf_counter() - t0) * 1000
    return {
        "p50": float(np.percentile(times, 50)),
        "p95": float(np.percentile(times, 95)),
        "p99": float(np.percentile(times, 99)),
        "mean": float(times.mean()),
    }


def rows_per_second(batch_size: int, p50_ms: float) -> float:
    return batch_size / (p50_ms / 1000.0)
