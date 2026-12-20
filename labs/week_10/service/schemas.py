"""Request and response contracts. These are the API's schema: clients and tests depend on them."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from labs.common.make_ci_dataset import BRANCH_TYPES, LANGUAGES, REPOS, RUNNER_OS

MAX_INSTANCES = 256

Repo = Literal[*REPOS]
Language = Literal[*LANGUAGES]
RunnerOS = Literal[*RUNNER_OS]
BranchType = Literal[*BRANCH_TYPES]


class CIRun(BaseModel):
    """One CI workflow run, described by what is known *before* it starts (no leaky features)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "repo": "svc-auth",
                    "language": "python",
                    "runner_os": "ubuntu",
                    "branch_type": "feature",
                    "lines_added": 120,
                    "lines_deleted": 30,
                    "files_changed": 6,
                    "tests_changed": 1,
                    "dependency_update": False,
                    "author_tenure_days": 400,
                    "author_recent_failures": 1,
                    "hour_of_day": 14,
                    "day_of_week": 2,
                    "repo_flaky_tests": 3,
                    "cache_hit": 1.0,
                }
            ]
        },
    )

    repo: Repo
    language: Language
    runner_os: RunnerOS
    branch_type: BranchType
    lines_added: int = Field(ge=0, le=10_000_000)
    lines_deleted: int = Field(ge=0, le=10_000_000)
    files_changed: int = Field(ge=0, le=100_000)
    tests_changed: int = Field(ge=0, le=100_000)
    dependency_update: bool
    author_tenure_days: int = Field(ge=0, le=20_000)
    author_recent_failures: int = Field(ge=0, le=10_000)
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6, description="Monday is 0")
    repo_flaky_tests: int = Field(ge=0, le=10_000)
    cache_hit: float | None = Field(
        default=None, ge=0, le=1, description="1 = cache hit, 0 = miss, null = unknown"
    )


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[CIRun] = Field(min_length=1, max_length=MAX_INSTANCES)


class Prediction(BaseModel):
    failure_probability: float = Field(ge=0, le=1)
    will_fail: bool = Field(description="failure_probability >= threshold")


class PredictResponse(BaseModel):
    request_id: str
    model_name: str
    model_version: str
    threshold: float
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    name: str
    version: str
    threshold: float
    sha256: str
    providers: list[str]
    onnx_inputs: list[str]
