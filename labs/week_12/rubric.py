"""The Phase 1 capstone rubric, as data, plus a scorer.

    python -m labs.week_12.rubric                    # print the rubric
    python -m labs.week_12.rubric my_scores.json     # score {"evals_first": 2, ...}

Each dimension is scored 0-3. Weights sum to 100. A capstone "passes" with >= 65 weighted points
*and* no dimension in the ``MUST_NOT_ZERO`` set at 0: an unmonitored, ungated model is not shipped,
however good the notebook was.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

LEVELS = {
    0: "absent",
    1: "present but manual or undocumented",
    2: "works, documented, and reproducible by someone else",
    3: "automated, tested, and you can show the evidence",
}


@dataclass(frozen=True)
class Dimension:
    key: str
    title: str
    weight: int
    level_3: str
    evidence: str  # what you would show on demo day


RUBRIC: tuple[Dimension, ...] = (
    Dimension(
        "evals_first",
        "Evals first",
        15,
        "evals.yaml (or equivalent) written before the model, with a reason for every threshold, a baseline, slices and behavioural tests.",
        "git history showing the spec before the model; the baseline's score",
    ),
    Dimension(
        "data",
        "Data pipeline",
        10,
        "Schema validation in CI, a fixed split, and a fingerprint of the data stored with every run.",
        "a failing validation on corrupted data",
    ),
    Dimension(
        "training",
        "Training and tracking",
        10,
        "One command reproduces the model; params, metrics, data fingerprint and git SHA are logged; the model is registered.",
        "two runs side by side in the MLflow UI",
    ),
    Dimension(
        "packaging",
        "Packaging",
        10,
        "ONNX export with parity test, checksums, model card, no pickle on the serving path.",
        "the parity report and the model card",
    ),
    Dimension(
        "serving",
        "Serving",
        10,
        "Typed API, health vs readiness, metrics, bounded request size, load-tested against an SLO.",
        "the load-test summary against the latency SLO",
    ),
    Dimension(
        "kubernetes",
        "Kubernetes deployment",
        10,
        "Probes, resource requests, non-root read-only container, HPA, PDB, rollout by digest and a tested rollback.",
        "kubectl rollout history and a rollback",
    ),
    Dimension(
        "cicd",
        "CI/CD and supply chain",
        15,
        "The eval gate blocks the build; image digest attested; deploy verifies the attestation; smoke test with auto-rollback.",
        "a PR that fails the gate, and `gh attestation verify` output",
    ),
    Dimension(
        "monitoring",
        "Monitoring",
        10,
        "Service SLO alerts and label-free model monitors (score PSI, flag rate) with thresholds from the spec, plus a retraining trigger.",
        "an alert firing on drifted data",
    ),
    Dimension(
        "communication",
        "Design doc and demo",
        10,
        "A design doc someone else could review, a model card, honest limits, and a 10-minute demo that shows failures as well as successes.",
        "the doc, the card and your demo recording",
    ),
)

MUST_NOT_ZERO = {"evals_first", "cicd", "monitoring"}
PASS_SCORE = 65


def score(levels: dict[str, int]) -> dict:
    keys = {d.key for d in RUBRIC}
    unknown = set(levels) - keys
    if unknown:
        raise ValueError(f"unknown dimensions: {sorted(unknown)}")
    missing = keys - set(levels)
    if missing:
        raise ValueError(f"missing dimensions: {sorted(missing)}")
    for key, level in levels.items():
        if level not in LEVELS:
            raise ValueError(f"{key}: level must be 0-3, got {level!r}")
    total = sum(d.weight * levels[d.key] / 3 for d in RUBRIC)
    blockers = sorted(k for k in MUST_NOT_ZERO if levels[k] == 0)
    return {
        "score": round(total, 1),
        "passed": total >= PASS_SCORE and not blockers,
        "blockers": blockers,
        "weakest": sorted(levels, key=lambda k: (levels[k], -_weight(k)))[:3],
    }


def _weight(key: str) -> int:
    return next(d.weight for d in RUBRIC if d.key == key)


def reference_artifacts(root: Path | None = None) -> dict[str, bool]:
    """Which of the reference implementation's files exist; a cheap, honest evidence check."""
    root = root or Path(__file__).parent
    wanted = {
        "evals_first": ["evals.yaml", "design_doc_template.md"],
        "data": ["pipeline.py"],
        "training": ["pipeline.py"],
        "packaging": ["eval_gate.py"],
        "serving": ["smoke.py"],
        "kubernetes": ["k8s/deployment.yaml", "k8s/service-hpa-pdb.yaml"],
        "cicd": ["workflows/ci-cd.yml"],
        "monitoring": ["monitor.py"],
        "communication": ["design_doc_template.md"],
    }
    return {k: all((root / f).exists() for f in files) for k, files in wanted.items()}


def render() -> str:
    lines = ["| Dimension | Weight | Level 3 looks like |", "| --- | --- | --- |"]
    lines += [f"| {d.title} | {d.weight} | {d.level_3} |" for d in RUBRIC]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(score(json.loads(Path(sys.argv[1]).read_text())), indent=2))
    else:
        print(render())
