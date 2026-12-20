import numpy as np
import pytest

from labs.week_10.queueing import capacity_rps, fit_linear_cost, poisson_arrivals, simulate
from labs.week_10.slo import (
    budget_consumed,
    burn_rate,
    error_budget_minutes,
    hours_to_exhaustion,
)


def cost(b: int) -> float:
    return 1.0 + 0.1 * b


def test_every_request_is_served_once_and_never_faster_than_the_work():
    arrivals = poisson_arrivals(500, 5_000, seed=0)
    r = simulate(arrivals, cost, max_batch=8, max_wait_ms=2.0)
    assert len(r.latencies_ms) == 5_000 and r.batch_sizes.sum() == 5_000
    assert (r.latencies_ms >= cost(1) - 1e-9).all() and r.batch_sizes.max() <= 8


def test_idle_server_without_batching_has_latency_equal_to_service_time():
    arrivals = np.arange(10) * 1000.0
    r = simulate(arrivals, cost)
    assert np.allclose(r.latencies_ms, cost(1))


def test_overload_blows_up_without_batching_but_not_with_it():
    arrivals = poisson_arrivals(2.0 * capacity_rps(cost, 1), 20_000, seed=1)
    plain = simulate(arrivals, cost)
    batched = simulate(arrivals, cost, max_batch=32, max_wait_ms=2.0)
    assert plain.percentile(99) > 100 * batched.percentile(99)


def test_batching_adds_latency_at_low_load():
    arrivals = poisson_arrivals(0.1 * capacity_rps(cost, 1), 5_000, seed=2)
    assert simulate(arrivals, cost, 32, 5.0).percentile(50) > simulate(arrivals, cost).percentile(
        50
    )


def test_linear_cost_fit_recovers_parameters():
    fitted = fit_linear_cost([1, 8, 64], [1.1, 1.8, 7.4])
    assert fitted.fixed == pytest.approx(1.0, abs=0.01) and fitted.per_row == pytest.approx(
        0.1, abs=0.01
    )


def test_error_budget_math():
    assert error_budget_minutes(0.999) == pytest.approx(43.2)
    assert burn_rate(0.005, 0.999) == pytest.approx(5.0)
    assert budget_consumed(14.4, 1) == pytest.approx(0.02)
    assert hours_to_exhaustion(1.0) == pytest.approx(720)
