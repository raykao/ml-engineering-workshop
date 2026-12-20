# %% [markdown]
# # Day 43 — ONNX Runtime: execution providers and output-parity testing
#
# 1. Inspect what this build of ONNX Runtime (ORT) can run on, and what happens when you ask for
#    a provider that is not there.
# 2. Tune a session (threads, execution mode) and profile it.
# 3. Embed provenance in the model's metadata.
# 4. Parity-test three exported models against their originals, with an explicit tolerance policy.

# %%
import json
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import (
    export_sklearn,
    export_torch,
    merge_preprocessing_and_mlp,
    positive_probability,
)
from labs.week_09.parity import compare_probabilities
from labs.week_09.servable import (
    ProbabilityHead,
    get_splits,
    mlp_predict_proba,
    train_mlp,
    train_sklearn,
)

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "output" / "day43"
OUT.mkdir(parents=True, exist_ok=True)

splits = get_splits()
mlp, pre = train_mlp(splits)
example = torch.tensor(pre.transform(splits.X_test[:8]), dtype=torch.float32)
mlp_graph = export_torch(ProbabilityHead(mlp), example, OUT / "mlp_graph.onnx")
paths = {
    "logreg": export_sklearn(train_sklearn(splits, "logreg"), OUT / "logreg.onnx"),
    "hgb": export_sklearn(train_sklearn(splits, "hgb"), OUT / "hgb.onnx"),
    "mlp": merge_preprocessing_and_mlp(pre, mlp_graph, OUT / "mlp.onnx"),
}
feed = frame_to_onnx_feed(splits.test_raw)

# %% [markdown]
# ## 1. Providers: what is installed, what you asked for, what you got

# %%
print("device:", ort.get_device())
print("available providers:", ort.get_available_providers())
print("all providers this ORT knows about:", len(ort.get_all_providers()))

sess = ort.InferenceSession(
    str(paths["logreg"]), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
print("asked for [CUDA, CPU] -> session uses:", sess.get_providers())

# %% [markdown]
# A provider list is an ordered preference: ORT assigns each node to the first provider that can
# run it, and everything else falls back to the CPU provider. That includes a *missing* provider,
# so on a GPU box a wrong wheel (`onnxruntime` instead of `onnxruntime-gpu`) silently runs on CPU.
# The fix is a startup assertion:


# %%
def assert_providers(session: ort.InferenceSession, required_first: str) -> None:
    if session.get_providers()[0] != required_first:
        raise RuntimeError(f"expected {required_first}, got {session.get_providers()}")


try:
    assert_providers(sess, "CUDAExecutionProvider")
except RuntimeError as exc:
    print("startup check fired:", exc)

# %% [markdown]
# ## 2. Session options and profiling

# %%
opts = ort.SessionOptions()
print(
    "defaults: intra_op threads =",
    opts.intra_op_num_threads,
    "(0 = ORT chooses),",
    "execution_mode =",
    opts.execution_mode.name,
    ",",
    "graph_optimization_level =",
    opts.graph_optimization_level.name,
)
opts.intra_op_num_threads = 1
opts.enable_profiling = True
opts.profile_file_prefix = str(OUT / "profile")
profiled = ort.InferenceSession(str(paths["mlp"]), opts, providers=["CPUExecutionProvider"])
for _ in range(20):
    profiled.run(None, feed)
profile_path = profiled.end_profiling()
events = json.loads(Path(profile_path).read_text())
per_op: dict[str, float] = {}
for e in events:
    if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
        op = e["args"]["op_name"]
        per_op[op] = per_op.get(op, 0.0) + e["dur"] / 1000
print("profile: total kernel time per op across 20 runs of 4,000 rows (ms):")
for op, ms in sorted(per_op.items(), key=lambda kv: -kv[1]):
    print(f"  {op:<18}{ms:8.1f}")

# %% [markdown]
# ## 3. Provenance inside the file: `metadata_props`

# %%
model = onnx.load(str(paths["logreg"]))
for k, v in {
    "model_name": "build-failure-predictor",
    "model_version": "0.3.0",
    "training_data": "labs/data/ci_runs.csv (time split, first 80%)",
    "feature_contract": "labs.week_09.features.MODEL_INPUTS",
}.items():
    entry = model.metadata_props.add()
    entry.key, entry.value = k, v
stamped = OUT / "logreg_stamped.onnx"
onnx.save(model, str(stamped))
meta = ort.InferenceSession(str(stamped), providers=["CPUExecutionProvider"]).get_modelmeta()
print("read back through ORT:", dict(meta.custom_metadata_map))

# %% [markdown]
# ## 4. Parity: same model, different runtime

# %%
references = {
    "logreg": train_sklearn(splits, "logreg").predict_proba(splits.X_test)[:, 1],
    "hgb": train_sklearn(splits, "hgb").predict_proba(splits.X_test)[:, 1],
    "mlp": mlp_predict_proba(mlp, pre, splits.X_test),
}
print(
    f"{'model':<8}{'max|d|':>10}{'p99|d|':>10}{'rows>1e-5':>11}{'labels agree':>14}{'dAUC':>10}  verdict"
)
for name, path in paths.items():
    out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)
    r = compare_probabilities(
        references[name], positive_probability(out), atol=1e-5, y_true=splits.y_test
    )
    print(
        f"{name:<8}{r.max_abs:>10.2e}{r.p99_abs:>10.2e}{r.frac_over_atol:>11.2%}"
        f"{r.label_agreement:>14.4f}{r.auc_delta:>+10.1e}  {'PASS' if r.passed else 'FAIL'}"
    )

# %% [markdown]
# The gradient-boosted trees fail a strict element-wise policy. Look at *why* before loosening
# anything: a handful of rows flip a split because ORT works in float32.

# %%
hgb_out = positive_probability(
    ort.InferenceSession(str(paths["hgb"]), providers=["CPUExecutionProvider"]).run(None, feed)
)
strict = compare_probabilities(references["hgb"], hgb_out, atol=1e-5, y_true=splits.y_test)
policy = compare_probabilities(
    references["hgb"],
    hgb_out,
    atol=1e-5,
    max_frac_over_atol=0.20,
    min_label_agreement=0.995,
    y_true=splits.y_test,
    max_auc_drop=0.001,
)
print("strict policy :", strict.reason)
print("tree policy   :", policy.reason, "-> passed =", policy.passed)

# %% [markdown]
# Is the mismatch a runtime problem or a *data-type* problem? Feed the sklearn model the same
# float32-rounded features and see whether it disagrees with itself:

# %%
hgb_sk = train_sklearn(splits, "hgb")
Z = hgb_sk[0].transform(splits.X_test)
p64 = hgb_sk[1].predict_proba(Z)[:, 1]
p32 = hgb_sk[1].predict_proba(Z.astype(np.float32).astype(np.float64))[:, 1]
self_diff = compare_probabilities(p64, p32, atol=1e-5)
print(
    f"sklearn vs itself on float32-rounded features: max |d| = {self_diff.max_abs:.2e}, "
    f"rows > 1e-5 = {self_diff.frac_over_atol:.2%}"
)
