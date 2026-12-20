"""The evals spec as a typed object: one source of truth for the gate, CI and monitoring.

``evals.yaml`` is written first (Day 56) and read by everything that follows. Unknown keys are
rejected, so a typo in a threshold fails loudly instead of silently disabling a check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_SPEC = Path(__file__).parent / "evals.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quality(_Strict):
    roc_auc_min: float = Field(ge=0.5, le=1)
    roc_auc_ci_low_min: float = Field(ge=0.5, le=1)
    recall_at_threshold_min: float = Field(ge=0, le=1)
    baseline_auc_margin: float = Field(ge=0)
    champion_noninferiority_margin: float = Field(ge=0)


class Slices(_Strict):
    columns: list[str]
    min_n: int = Field(ge=1)
    max_auc_below_overall: float = Field(ge=0)


class Behaviour(_Strict):
    must_pass: Literal["all"]


class Parity(_Strict):
    max_abs_diff: float = Field(gt=0)
    min_label_agreement: float = Field(ge=0, le=1)


class Artifact(_Strict):
    max_size_mb: float = Field(gt=0)


class Latency(_Strict):
    single_row_p95_ms_max: float = Field(gt=0)


class ServiceSLO(_Strict):
    availability: float = Field(gt=0, lt=1)
    p95_latency_ms: float = Field(gt=0)
    window_days: int = Field(ge=1)


class Drift(_Strict):
    psi_watch: float = Field(gt=0)
    psi_alert: float = Field(gt=0)
    min_window_rows: int = Field(ge=1)
    max_flag_rate_change: float = Field(gt=0)


class EvalSpec(_Strict):
    spec_version: int
    name: str
    decision: str
    threshold: float = Field(gt=0, lt=1)
    quality: Quality
    slices: Slices
    behaviour: Behaviour
    parity: Parity
    artifact: Artifact
    latency: Latency
    service_slo: ServiceSLO
    drift: Drift


def load_spec(path: Path | str = DEFAULT_SPEC) -> EvalSpec:
    return EvalSpec.model_validate(yaml.safe_load(Path(path).read_text()))
