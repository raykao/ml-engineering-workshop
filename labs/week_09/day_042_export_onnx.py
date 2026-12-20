# %% [markdown]
# # Day 42 — ONNX: the graph IR, opsets, exporting from PyTorch and scikit-learn
#
# 1. Export the MLP with the dynamo exporter; see what a static batch dimension does.
# 2. Compare with the legacy TorchScript exporter.
# 3. Convert the scikit-learn pipeline with skl2onnx, and see two things the converter refuses.
# 4. Inspect each graph: opsets, operators, inputs/outputs.
# 5. Fuse preprocessing and the MLP into one graph and check parity with the original.

# %%
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import (
    export_sklearn,
    export_torch,
    merge_preprocessing_and_mlp,
    positive_probability,
    summarize,
)
from labs.week_09.servable import (
    ProbabilityHead,
    get_splits,
    mlp_predict_proba,
    train_mlp,
    train_sklearn,
)

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "output" / "day42"
OUT.mkdir(parents=True, exist_ok=True)

splits = get_splits()
mlp, pre = train_mlp(splits)
head = ProbabilityHead(mlp).eval()
example = torch.tensor(pre.transform(splits.X_test[:8]), dtype=torch.float32)
print("torch", torch.__version__, "| onnx", onnx.__version__, "| onnxruntime", ort.__version__)


def run(path, feed):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)


# %% [markdown]
# ## 1. PyTorch -> ONNX with the dynamo exporter (`dynamo=True` is the default)

# %%
static = export_torch(head, example, OUT / "mlp_static.onnx", dynamic_batch=False)
dynamic = export_torch(head, example, OUT / "mlp_dynamic.onnx", dynamic_batch=True)
for p in (static, dynamic):
    info = summarize(p)
    print(p.name, "->", info["inputs"], info["outputs"])

try:
    run(static, {"features": np.zeros((3, example.shape[1]), np.float32)})
except (ort.capi.onnxruntime_pybind11_state.InvalidArgument, RuntimeError) as exc:
    print("static graph, batch of 3:", str(exc).splitlines()[0][:90], "| Expected: 8")
out = run(dynamic, {"features": np.zeros((3, example.shape[1]), np.float32)})[0]
print("dynamic graph, batch of 3 ->", out.shape)

# %%
# torch's default is external_data=True: weights go in a sidecar file you must ship with the graph.
sidecar = export_torch(head, example, OUT / "mlp_sidecar.onnx", external_data=True)
print("external_data=True  ->", sorted(f.name for f in OUT.glob("mlp_sidecar*")))
print("external_data=False ->", sorted(f.name for f in OUT.glob("mlp_dynamic*")))

# %% [markdown]
# ## 2. The legacy TorchScript exporter (`dynamo=False`): deprecated, still works in torch 2.16

# %%
legacy = export_torch(head, example, OUT / "mlp_legacy.onnx", dynamo=False)
for p in (dynamic, legacy):
    info = summarize(p)
    print(
        f"{p.name:<18} IR {info['ir_version']} opset {info['opsets']} "
        f"producer {info['producer']!r} ops {info['ops']}"
    )

# %% [markdown]
# ## 3. scikit-learn -> ONNX with skl2onnx

# %%
logreg = train_sklearn(splits, "logreg")
hgb = train_sklearn(splits, "hgb")
logreg_path = export_sklearn(logreg, OUT / "logreg.onnx")
hgb_path = export_sklearn(hgb, OUT / "hgb.onnx")
for p in (logreg_path, hgb_path):
    info = summarize(p)
    print(f"\n{p.name}: {info['size_bytes']:,} bytes, opsets {info['opsets']}")
    print("  ops:", info["ops"])
    print("  outputs:", info["outputs"])
print(
    "\ninputs (first 4 of",
    len(summarize(logreg_path)["inputs"]),
    "):",
    summarize(logreg_path)["inputs"][:4],
)

# %% [markdown]
# ### What the converter refuses
# Anything that is arbitrary Python (a lambda in a `FunctionTransformer`) has no ONNX operator.

# %%
numeric_only = Pipeline(
    [
        ("fe", FunctionTransformer(lambda a: a * 2.0)),
        ("scale", StandardScaler()),
    ]
)
try:
    convert_sklearn(numeric_only, initial_types=[("x", FloatTensorType([None, 3]))])
except RuntimeError as exc:
    print("FunctionTransformer(lambda):", type(exc).__name__, "-", str(exc).splitlines()[0][:100])

# %%
# SimpleImputer(add_indicator=True) appends indicator columns the converter does not account for.
frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, np.nan]})
with_indicator = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("sc", StandardScaler()),
                ]
            ),
            ["a", "b"],
        )
    ]
).fit(frame)
try:
    convert_sklearn(
        with_indicator,
        initial_types=[("a", FloatTensorType([None, 1])), ("b", FloatTensorType([None, 1]))],
    )
except RuntimeError as exc:
    print(
        "SimpleImputer(add_indicator=True):",
        type(exc).__name__,
        "-",
        str(exc).splitlines()[0][:100],
    )

# %% [markdown]
# ## 4. Fuse preprocessing + MLP into one graph: raw columns in, probability out

# %%
mlp_full = merge_preprocessing_and_mlp(pre, dynamic, OUT / "mlp_full.onnx")
info = summarize(mlp_full)
print(f"{mlp_full.name}: {info['size_bytes']:,} bytes, opsets {info['opsets']}")
print("ops:", info["ops"])
print("first inputs:", info["inputs"][:3], "... outputs:", info["outputs"])

feed = frame_to_onnx_feed(splits.test_raw)
p_onnx = positive_probability(run(mlp_full, feed))
p_torch = mlp_predict_proba(mlp, pre, splits.X_test)
print(f"MLP   max |onnx - torch|     = {np.abs(p_onnx - p_torch).max():.2e}")
p_lr = positive_probability(run(logreg_path, feed))
p_lr_ref = logreg.predict_proba(splits.X_test)[:, 1]
print(f"logreg max |onnx - sklearn|  = {np.abs(p_lr - p_lr_ref).max():.2e}")

# %% [markdown]
# ## 5. Read the graph (it is just data)

# %%
graph = onnx.load(str(dynamic)).graph
for node in graph.node:
    print(f"{node.op_type:<8}({', '.join(node.input)}) -> {node.output[0]}")
