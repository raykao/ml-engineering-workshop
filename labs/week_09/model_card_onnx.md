# Model card: {{name}} {{version}}

> A short card that ships *inside* the release bundle. The long-form template is
> [`labs/week_04/model_card_template.md`](../week_04/model_card_template.md); this one holds only what a
> consumer of the artifact must know before loading it.

## Identity

| Item | Value |
| --- | --- |
| Format | ONNX (opsets: {{opset}}), raw columns in, probability out |
| SHA-256 of `model.onnx` | `{{model_sha256}}` |
| Trained on | {{training_data}} |
| Code version | {{git_sha}} |

## Intended use

Estimate the probability that a CI run fails *before* it starts, to prioritise extra checks.
**Out of scope:** evaluating people, or blocking a merge with no human in the loop.

## Inputs and output

20 named inputs, each `(N, 1)`: 4 categorical (`string`) and 16 numeric (`float`). See
`manifest.json` for the exact list. Output `probabilities` is `(N, 2)`; column 1 is p(fail).
Decision rule: flag when p(fail) ≥ **{{threshold}}**.

## Measured quality (held-out, newest 20% of runs)

{{metrics_table}}

## Known limitations

- Scores degrade under distribution shift (next year's runs); see Day 53 for monitoring.
- Calibrated on this synthetic dataset; re-evaluate on your own data before relying on the
  threshold.

## Provenance and verification

```text
sha256sum -c SHA256SUMS
gh attestation verify model.onnx --repo <owner>/<repo>
```
