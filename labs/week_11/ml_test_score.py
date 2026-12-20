"""The ML Test Score rubric (Breck, Cai, Nielsen, Salib, Sculley; Google, 2017) as data.

"What's your ML Test Score? A rubric for ML production systems" lists 28 tests in four sections
(7 each): Data, Model, Infrastructure and Monitoring.

Scoring, from the paper:
* 0.5 points: the test is run manually at least once and the result is documented.
* 1.0 point:  the test is automated and runs repeatedly.
* Sum each section, then take the **minimum** of the four section scores as the final score.

Score interpretation (paper's table):
    0        not production-ready (a research project)
    (0, 1]   might have serious holes in reliability
    (1, 2]   a first pass at basic productionisation, may need additional investment
    (2, 3]   reasonably tested, but more tests and monitoring may be warranted
    (3, 5]   a strong level of automated testing and monitoring
    > 5      exceptional levels of automated testing and monitoring

The test names below are the paper's wording. ``STATUS`` is our honest self-assessment of the
Month 1-3 build-failure predictor *as shipped in this workshop* - not of your capstone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

NONE, MANUAL, AUTO = 0.0, 0.5, 1.0
POINTS_LABEL = {NONE: "none", MANUAL: "manual", AUTO: "automated"}

SECTIONS = ("Data", "Model", "Infrastructure", "Monitoring")


@dataclass(frozen=True)
class Check:
    section: str
    number: int
    name: str
    points: float = NONE
    evidence: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""


def _c(section, number, name, points=NONE, evidence=(), note=""):
    return Check(section, number, name, points, tuple(evidence), note)


CHECKS: tuple[Check, ...] = (
    # --- Data tests ---
    _c(
        "Data",
        1,
        "Feature expectations are captured in a schema",
        AUTO,
        ["labs/week_04/ci/validate_data.py", "labs/week_11/validation.py"],
    ),
    _c("Data", 2, "All features are beneficial", note="No ablation or importance check in CI"),
    _c("Data", 3, "No feature's cost is too much", note="All features are free columns here"),
    _c("Data", 4, "Features adhere to meta-level requirements", note="No policy check exists"),
    _c("Data", 5, "The data pipeline has appropriate privacy controls", note="Synthetic data only"),
    _c("Data", 6, "New features can be added quickly", note="Not measured"),
    _c(
        "Data",
        7,
        "All input feature code is tested",
        AUTO,
        ["labs/week_04/test_pipeline.py", "labs/week_09/test_features_and_parity.py"],
    ),
    # --- Model tests ---
    _c(
        "Model",
        1,
        "Model specs are reviewed and submitted",
        MANUAL,
        ["labs/week_04/model_card_build_failure.md"],
    ),
    _c(
        "Model",
        2,
        "Offline and online metrics correlate",
        MANUAL,
        ["labs/week_11/day_051_evaluation_strategy.py"],
        "Only against a simulated drifted year - there is no real online signal",
    ),
    _c(
        "Model", 3, "All hyperparameters have been tuned", note="Defaults and one hand-picked alpha"
    ),
    _c("Model", 4, "The impact of model staleness is known", note="Not measured"),
    _c(
        "Model",
        5,
        "A simpler model is not better",
        MANUAL,
        ["labs/week_11/day_051_evaluation_strategy.py"],
        "Logistic regression vs gradient boosting, run by hand",
    ),
    _c(
        "Model",
        6,
        "Model quality is sufficient on important data slices",
        AUTO,
        ["labs/week_11/evalkit.py", "labs/week_11/test_evalkit.py"],
    ),
    _c("Model", 7, "The model is tested for considerations of inclusion", note="See Day 55"),
    # --- Infrastructure tests ---
    _c(
        "Infrastructure",
        1,
        "Training is reproducible",
        MANUAL,
        ["labs/week_04/dvc_project/dvc.yaml"],
        "Run twice by hand; not asserted in CI",
    ),
    _c(
        "Infrastructure",
        2,
        "Model specs are unit tested",
        AUTO,
        ["labs/week_04/test_pipeline.py"],
    ),
    _c(
        "Infrastructure",
        3,
        "The ML pipeline is integration tested",
        AUTO,
        ["labs/week_04/test_ci.py", "labs/week_10/test_service.py"],
    ),
    _c(
        "Infrastructure",
        4,
        "Model quality is validated before serving",
        AUTO,
        ["labs/week_04/gate.py", "labs/week_04/workflows/ml-ci.yml"],
    ),
    _c(
        "Infrastructure",
        5,
        "The model is debuggable",
        MANUAL,
        ["labs/week_10/service/observability.py"],
        "Prediction logging exists; replaying one prediction is a manual procedure",
    ),
    _c(
        "Infrastructure",
        6,
        "Models are canaried before serving",
        note="Canary manifest exists but was only dry-run validated",
    ),
    _c("Infrastructure", 7, "Serving models can be rolled back", note="Not rehearsed"),
    # --- Monitoring tests ---
    _c(
        "Monitoring",
        1,
        "Dependency changes result in notification",
        note="No Dependabot-style alert",
    ),
    _c(
        "Monitoring",
        2,
        "Data invariants hold for inputs",
        AUTO,
        ["labs/week_10/service/schemas.py", "labs/week_11/validation.py"],
    ),
    _c(
        "Monitoring",
        3,
        "Training and serving are not skewed",
        AUTO,
        ["labs/week_09/test_features_and_parity.py"],
    ),
    _c("Monitoring", 4, "Models are not too stale", note="No age alert"),
    _c("Monitoring", 5, "Models are numerically stable", note="No NaN/inf alert on outputs"),
    _c(
        "Monitoring",
        6,
        "Computing performance has not regressed",
        AUTO,
        ["labs/week_10/k8s/prometheusrule.yaml", "labs/week_10/test_observability_rules.py"],
    ),
    _c("Monitoring", 7, "Prediction quality has not regressed", note="No labels flow back yet"),
)


def section_scores(checks: tuple[Check, ...] = CHECKS) -> dict[str, float]:
    return {s: sum(c.points for c in checks if c.section == s) for s in SECTIONS}


def final_score(checks: tuple[Check, ...] = CHECKS) -> float:
    """The paper's rule: the minimum across sections, not the total."""
    return min(section_scores(checks).values())


def interpret(score: float) -> str:
    if score <= 0:
        return "not production-ready (a research project)"
    if score <= 1:
        return "might have serious holes in reliability"
    if score <= 2:
        return "a first pass at basic productionisation"
    if score <= 3:
        return "reasonably tested"
    if score <= 5:
        return "strong automated testing and monitoring"
    return "exceptional automated testing and monitoring"


def cheapest_gains(checks: tuple[Check, ...] = CHECKS) -> list[Check]:
    """Untested items in the weakest section(s): the only places a new test moves the score."""
    scores = section_scores(checks)
    floor = min(scores.values())
    weakest = {s for s, v in scores.items() if v == floor}
    return [c for c in checks if c.section in weakest and c.points < AUTO]


def missing_evidence(checks: tuple[Check, ...] = CHECKS) -> list[str]:
    return [p for c in checks for p in c.evidence if not (REPO_ROOT / p).exists()]
