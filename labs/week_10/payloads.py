"""Request payloads built from the CI-run data, shared by the load test and the demos.

Kept apart from ``locustfile.py`` because importing Locust monkey-patches the standard library
(gevent), which breaks anything else that uses threads or asyncio in the same process.
"""

from __future__ import annotations

import pandas as pd

from labs.common.data import load_ci_runs
from labs.week_10.service.schemas import CIRun

FIELDS = list(CIRun.model_fields)


def frame_to_payloads(df: pd.DataFrame) -> list[dict]:
    """CI-run rows as JSON-ready request dicts (NaN becomes null, numpy scalars become Python)."""
    pool = []
    for row in df[FIELDS].to_dict("records"):
        row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        row["dependency_update"] = bool(row["dependency_update"])
        pool.append({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()})
    return pool


def payload_pool(n: int = 2000, *, drifted: bool = False) -> list[dict]:
    return frame_to_payloads(load_ci_runs(drifted=drifted).tail(n))
