"""Locust load test for the inference service.

Run headless against a running service::

    BATCH_SIZE=1 uv run locust -f labs/week_10/locustfile.py --headless \
        -u 16 -r 16 -t 10s --host http://127.0.0.1:18310

Payloads come from the real CI-run data, so feature values look like production traffic rather
than one repeated example.
"""

from __future__ import annotations

import os
import random

from locust import FastHttpUser, constant, task

from labs.week_10.payloads import payload_pool

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))
POOL = payload_pool()


class Predictor(FastHttpUser):
    wait_time = constant(0)  # closed loop: each user sends the next request as soon as one returns

    @task
    def predict(self) -> None:
        instances = random.sample(POOL, BATCH_SIZE)
        with self.client.post(
            "/v1/predict",
            json={"instances": instances},
            name=f"/v1/predict [{BATCH_SIZE}]",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
