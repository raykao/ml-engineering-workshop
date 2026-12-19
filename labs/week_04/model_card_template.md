# Model card: {{model_name}}

<!--
Template based on "Model Cards for Model Reporting" (Mitchell et al., 2019,
https://arxiv.org/abs/1810.03993), plus an operations section for MLOps.
{{placeholders}} are filled by labs/week_04/day_020_model_card.py from the registry and the
evaluation; every "TODO" is for a human to write. Delete these comments when you are done.
-->

> **Status:** {{alias}} · **Registered model:** `{{model_uri}}` · **Card generated:** {{date}}

## 1. Model details

- **Owner / contact:** TODO (team, on-call channel)
- **Model version:** {{model_version}} (MLflow run `{{run_id}}`)
- **Model type:** {{model_type}}
- **Inputs → output:** 15 pre-run features of a CI run (change size, tests touched, author
  history, runner OS, branch type, time, cache) → probability that the run fails.
- **Decision rule:** flag a run when p(fail) ≥ **{{threshold}}** (cost-based: a missed
  failure costs {{cost_fn}}× a false alarm).
- **Licence / citation:** TODO

## 2. Intended use

- **Primary use:** TODO (e.g. prioritise extra checks or reviewer attention on risky PRs).
- **Primary users:** TODO
- **Out-of-scope uses:** TODO (e.g. evaluating individual engineers; blocking merges with no
  human in the loop).

## 3. Factors

Groups across which performance may differ, and why they matter:
TODO (e.g. runner OS, branch type, repository, new vs experienced authors).

## 4. Metrics

- **Threshold-free:** ROC-AUC (ranking quality), PR-AUC (quality on the rare failing class),
  Brier score (calibration).
- **At the operating threshold:** precision, recall, F1, cost per run.
- **Why these:** TODO (tie them to the decision the model supports).

## 5. Evaluation data

- **Dataset:** {{eval_data}}
- **Why this split:** time-based; the model is always scored on runs newer than anything it
  was trained on, as it would be in production.

## 6. Training data

{{training_data}}

## 7. Quantitative analyses

### Overall (held-out test split)

{{metrics_table}}

### By slice (same split, same threshold)

{{slice_table}}

### Under distribution shift (next year's runs)

{{drift_table}}

## 8. Ethical considerations

TODO (who could be harmed by a wrong prediction? is any feature a proxy for a person?
how is the score shown to people?)

## 9. Caveats and recommendations

TODO (known weaknesses, when to retrain, what to monitor).

## 10. Operations and reproducibility

| Item | Value |
| --- | --- |
| Load | `mlflow.pyfunc.load_model("{{model_uri}}")` |
| Serve | `mlflow models serve -m "{{model_uri}}" --env-manager local` |
| Input schema | MLflow signature in the model's `MLmodel` file |
| Data version | `ci_runs.csv` md5 `{{data_md5}}` (DVC) |
| Code version | Git commit TODO |
| Eval gate | `labs/week_04/ci/check_gate.py` against `ci/baseline_metrics.json` |
| Rollback | move the `champion` alias back to the `previous` version |
