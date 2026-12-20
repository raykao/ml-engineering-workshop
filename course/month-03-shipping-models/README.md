# Month 3 — Shipping models: packaging, serving, evals and MLOps

> Days 41–60 · ~40 hours · laptop CPU is enough · Docker and a local Kubernetes cluster recommended

## Why this month matters

This is where your infrastructure background pays off most. You already know how to package a
service, roll it out, scale it and watch it. Month 3 teaches what is **different** when the thing
you ship is a model: the artifact is a set of numbers rather than code, and it can be wrong while
every health check is green, so "is it correct?" needs its own tests, gates and monitors.

You ship two models that you have already met: the Month 1 **Build Failure Predictor** (a
scikit-learn pipeline) and a small PyTorch multilayer perceptron defined in the Month 3 labs. If you
built your own PyTorch model in Month 2, use it instead; every lab is written so the model can be
swapped. The month ends **Phase 1** with a capstone: a production-shaped ML service.

## Outcomes

By Day 60 you can:

1. Explain what is inside a model file, why unpickling an untrusted model is remote code execution,
   and how safetensors and ONNX remove that risk.
2. Export PyTorch and scikit-learn models to ONNX, run them with ONNX Runtime, and prove parity
   with explicit tolerances.
3. Optimise and INT8-quantise a model, and benchmark size, latency and accuracy together.
4. Package a model as a signed, attested container image with a model card.
5. Build an inference service (FastAPI + ONNX Runtime) with typed schemas, health and readiness
   probes, and a load test against a latency SLO; compare it with MLflow serving, BentoML and Triton.
6. Deploy it on Kubernetes (including KServe), and reason about autoscaling, GPU scheduling and
   canary rollouts.
7. Instrument a model service: Prometheus metrics, OpenTelemetry traces and prediction logs.
8. Evaluate with statistical care: golden sets, slices, bootstrap intervals, behavioural tests,
   data validation and the ML Test Score.
9. Detect drift (PSI, KS), automate retraining with champion/challenger promotion, and assess
   fairness and explainability.
10. Put it all together in a capstone whose **eval gate** blocks a bad model from being deployed.

## Sessions

| Week | Day | Session |
| --- | --- | --- |
| **9 — Model artifacts and formats** | 41 | [What is a model file? Weights, architecture, `state_dict`, pickle risks, safetensors](week-09-model-artifacts-and-formats/day-041-model-files-and-safetensors.md) |
| | 42 | [ONNX: the graph IR, opsets, exporting from PyTorch and scikit-learn](week-09-model-artifacts-and-formats/day-042-onnx-graph-opsets-export.md) |
| | 43 | [ONNX Runtime: execution providers, output-parity testing](week-09-model-artifacts-and-formats/day-043-onnx-runtime-providers-parity.md) |
| | 44 | [Graph optimization and INT8 quantization](week-09-model-artifacts-and-formats/day-044-graph-optimization-int8-quantization.md) |
| | 45 | [Packaging and supply chain: containers, model cards, signing, attestations + week review](week-09-model-artifacts-and-formats/day-045-packaging-signing-attestations.md) |
| **10 — Serving infrastructure** | 46 | [Inference patterns; latency, throughput, SLOs](week-10-serving-infrastructure/day-046-inference-patterns-latency-slos.md) |
| | 47 | [Building an inference API: FastAPI + ONNX Runtime](week-10-serving-infrastructure/day-047-fastapi-onnx-inference-api.md) |
| | 48 | [Model servers: MLflow serving, BentoML, NVIDIA Triton](week-10-serving-infrastructure/day-048-model-servers-mlflow-bentoml-triton.md) |
| | 49 | [Kubernetes for inference: KServe, autoscaling, GPU scheduling, canaries](week-10-serving-infrastructure/day-049-kubernetes-kserve-autoscaling.md) |
| | 50 | [Observability for models + week project](week-10-serving-infrastructure/day-050-observability-for-models.md) |
| **11 — Evals, testing and monitoring** | 51 | [Evaluation strategy: offline vs online, golden sets, significance](week-11-evals-testing-and-monitoring/day-051-evaluation-strategy.md) |
| | 52 | [Testing ML systems: data validation, behavioural tests, the ML Test Score](week-11-evals-testing-and-monitoring/day-052-testing-ml-systems.md) |
| | 53 | [Drift and monitoring: PSI, KS tests, Evidently](week-11-evals-testing-and-monitoring/day-053-drift-and-monitoring.md) |
| | 54 | [Continuous training pipelines](week-11-evals-testing-and-monitoring/day-054-continuous-training-pipelines.md) |
| | 55 | [Responsible ML: fairness, SHAP, governance + week review](week-11-evals-testing-and-monitoring/day-055-responsible-ml-governance.md) |
| **12 — Phase 1 capstone** | 56 | [Capstone design: define evals first](week-12-phase-1-capstone/day-056-capstone-design-evals-first.md) |
| | 57 | [Build: data pipeline, training, tracking](week-12-phase-1-capstone/day-057-build-data-pipeline-training.md) |
| | 58 | [Build: ONNX export, serving container, Kubernetes manifests](week-12-phase-1-capstone/day-058-build-onnx-serving-kubernetes.md) |
| | 59 | [Build: CI/CD with eval gates, attestations, deployment, monitoring](week-12-phase-1-capstone/day-059-build-cicd-eval-gates.md) |
| | 60 | [Demo day and Phase 1 self-assessment](week-12-phase-1-capstone/day-060-demo-day-self-assessment.md) |

## The month in one picture

```text
 Week 9                Week 10                 Week 11                  Week 12
 artifact  ───────►  serving  ───────────►  evals, tests,  ────────►  capstone: all of it,
 safetensors, ONNX,   FastAPI + ORT, KServe,  drift, retraining,       with an eval gate that
 ORT, INT8, signed    metrics, traces, logs   fairness                 blocks a bad model
 image
```

## What you need

| Need | For | Required? |
| --- | --- | --- |
| Python environment from earlier months (`uv sync --all-groups`) | Every lab | Yes |
| Docker | Day 45, 47, 48, 58 | Strongly recommended; the days say what to skip without it |
| `kind`, `kubectl`, `helm` | Day 49, 58 (a local Kubernetes cluster) | Recommended; manifests can be validated without a cluster |
| A GitHub account and a repository you can push to | Day 45, 54, 59 (Actions, GHCR, attestations) | Recommended; the workflows have never been run on your repository, so expect to debug the first run |
| An NVIDIA GPU | CUDA/TensorRT parts of Days 43, 44 and 49 | No. Everything is explained and the GPU-specific steps are labelled |

Everything executes on a CPU laptop. Where the reference run could **not** execute something (for
example a GPU path, or NVIDIA Triton's very large image), the session says so in a "Not executed in
the reference run" note and tells you what to expect from the documentation instead.

Costs: none required. GitHub Actions minutes and GHCR storage for a public repository are free; a
local `kind` cluster costs nothing but disk and memory (a few gigabytes of each; the Kubernetes
days pull several container images).

## Reference labs

Each session links to a reference solution under [labs/](../../labs/): `week_09`, `week_10`,
`week_11` and `week_12`. The code is importable and tested, and the Week 12 capstone is a complete
reference implementation. Do each lab yourself in your own `ml-lab` repository first, then compare.

```bash
uv sync --all-groups                                   # once
uv run python labs/week_09/day_042_export_onnx.py      # run any lab as a script
uv run pytest labs/week_09 labs/week_10 labs/week_11 labs/week_12   # run the Month 3 tests
```

A few tests need extras: the Prometheus-rule test calls `promtool` when it is on your `PATH`, and
skips otherwise. Evidently is described on Day 53 but is not installed in this repository: it did
not yet support pandas 3 when the course was written, so the lab implements the same statistics
with NumPy and SciPy.

## Month 3 milestone: the Phase 1 capstone

On Day 60 you demo a model service you built end to end: an eval spec written before the model, a
reproducible training run, an ONNX bundle with parity tests, a hardened container deployed to
Kubernetes by digest, a CI/CD pipeline whose gate blocks bad models and whose image is attested,
and a monitor that alerts on drift. You score it against the rubric on Day 60. A pass requires 65
points *and* a non-zero score on evals, CI/CD and monitoring.

## Suggested NotebookLM setup for this month

One notebook per week, as in Month 1. Add the five session files, the "Further reading" links you
read, the lab files you worked on and your journal entries. In Week 12, build one notebook for the
whole of Phase 1; Day 60's prompts use it for a review.
