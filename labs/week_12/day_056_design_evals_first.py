# %% [markdown]
# # Day 56 — Capstone design: choose a problem, define evals first, write the architecture doc
#
# Evals first means the gate exists, and has been shown to say "no", before the model does.
#
# 1. read the spec (`evals.yaml`): every threshold carries a reason
# 2. the baseline: how well does a one-line heuristic do? The model must beat it by a margin
# 3. test the gate: feed it models we *know* are bad and check each fails for the right reason
# 4. test the gate again: a tampered artifact must fail at the integrity check
#
# The design-doc template is `design_doc_template.md`.

# %%
import shutil
from pathlib import Path

import pandas as pd

from labs.week_09.servable import get_splits
from labs.week_12.candidates import build_candidate
from labs.week_12.eval_gate import evaluate_candidate
from labs.week_12.spec import load_spec

OUT = Path(__file__).parent / "output" / "day56"
shutil.rmtree(OUT, ignore_errors=True)
spec = load_spec()
splits = get_splits()

# %% [markdown]
# ## 1. The spec, as the code sees it

# %%
print(f"{spec.name}: decision threshold {spec.threshold}")
print(f"decision: {spec.decision.strip()}\n")
print(spec.quality.model_dump())
print(spec.slices.model_dump())
print(spec.parity.model_dump(), spec.latency.model_dump(), spec.drift.model_dump())

# %% [markdown]
# ## 2. Gate three candidates, written before any "real" training run

# %%
verdicts = {}
for kind in ("shuffled", "tiny", "good"):
    bundle, reference = build_candidate(kind, OUT / kind, splits, spec)
    report = evaluate_candidate(bundle, spec, splits=splits, reference_scores=reference)
    verdicts[kind] = report
    failed = [c.name for c in report.failures()]
    print(f"{kind:9s} -> {'PASS' if report.passed else 'FAIL'}   failed checks: {failed or '-'}")

# %%
print()
rows = [
    {"candidate": k, "check": c.name, "value": c.value, "ok": c.passed}
    for k, r in verdicts.items()
    for c in r.checks
    if k != "good" and not c.passed
]
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# ## 3. A tampered artifact fails before any metric is computed

# %%
tampered = OUT / "tampered"
shutil.copytree(OUT / "good", tampered)
with open(tampered / "model.onnx", "ab") as fh:
    fh.write(b"\x00")
report = evaluate_candidate(tampered, spec, splits=splits)
print(report.to_markdown())
