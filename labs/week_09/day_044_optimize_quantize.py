# %% [markdown]
# # Day 44 — Graph optimization and INT8 quantization with ONNX Runtime
#
# 1. Optimization levels: what ONNX Runtime (ORT) rewrites, measured in nodes and latency.
# 2. Dynamic and static INT8 quantization of a deliberately *wide* MLP.
# 3. Benchmark size, latency (batch 1 / 32 / 1024) and accuracy; gate the result.
# 4. Why the same recipe does nothing for the tiny model.

# %%
import logging
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime import GraphOptimizationLevel as Level
from sklearn.metrics import roc_auc_score

from labs.week_09.bench import latency_ms, make_session, rows_per_second
from labs.week_09.onnx_tools import export_torch
from labs.week_09.parity import compare_probabilities
from labs.week_09.quantize import quantize_dynamic_int8, quantize_static_int8
from labs.week_09.servable import ProbabilityHead, get_splits, train_mlp

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
OUT = Path(__file__).resolve().parent / "output" / "day44"
OUT.mkdir(parents=True, exist_ok=True)

splits = get_splits()
torch.set_num_threads(4)
wide, pre = train_mlp(splits, epochs=3, hidden=(512, 512))
tiny, _ = train_mlp(splits, epochs=12, hidden=(64, 32))
X_test = pre.transform(splits.X_test).astype(np.float32)
X_calib = pre.transform(splits.X_train).astype(np.float32)
paths = {
    "wide fp32": export_torch(ProbabilityHead(wide), torch.tensor(X_test[:8]), OUT / "wide.onnx"),
    "tiny fp32": export_torch(ProbabilityHead(tiny), torch.tensor(X_test[:8]), OUT / "tiny.onnx"),
}
print(
    "parameters  wide:",
    sum(p.numel() for p in wide.parameters()),
    " tiny:",
    sum(p.numel() for p in tiny.parameters()),
)

# %% [markdown]
# ## 1. Graph optimization levels
# Save what ORT's optimizer produces at each level, and compare the graphs.

# %%
print(f"{'level':<22}{'nodes':>6}  operators")
for level in (
    Level.ORT_DISABLE_ALL,
    Level.ORT_ENABLE_BASIC,
    Level.ORT_ENABLE_EXTENDED,
    Level.ORT_ENABLE_ALL,
):
    target = OUT / f"wide_{level.name.lower()}.onnx"
    make_session(paths["wide fp32"], level, save_optimized_to=target)
    graph = onnx.load(str(target)).graph
    ops = dict(Counter(n.op_type for n in graph.node))
    print(f"{level.name:<22}{len(graph.node):>6}  {ops}")

# %% [markdown]
# ## 2. Quantize

# %%
paths["wide dynamic"] = quantize_dynamic_int8(paths["wide fp32"], OUT / "wide_dynamic.onnx")
paths["wide static"] = quantize_static_int8(paths["wide fp32"], OUT / "wide_static.onnx", X_calib)
paths["tiny dynamic"] = quantize_dynamic_int8(paths["tiny fp32"], OUT / "tiny_dynamic.onnx")
for name in ("wide dynamic", "wide static"):
    ops = dict(Counter(n.op_type for n in onnx.load(str(paths[name])).graph.node))
    print(f"{name:<13}", ops)

# %% [markdown]
# ## 3. Benchmark: size, latency, accuracy

# %%
rows = []
reference = {}
for name, path in paths.items():
    sess = make_session(path)
    prob = sess.run(None, {"features": X_test})[0]
    family = name.split()[0]
    reference.setdefault(family, prob)
    parity = compare_probabilities(
        reference[family],
        prob,
        atol=0.05,
        min_label_agreement=0.0,
        threshold=0.2,
        y_true=splits.y_test,
    )
    lat = {
        b: latency_ms(sess, {"features": X_test[:b]}, iters=150 if b < 1024 else 40)
        for b in (1, 32, 1024)
    }
    rows.append((name, path.stat().st_size, lat, roc_auc_score(splits.y_test, prob), parity))

print(
    f"{'model':<14}{'size KB':>9}{'p50 b=1':>9}{'p50 b=32':>10}{'p50 b=1024':>12}"
    f"{'rows/s@1024':>13}{'AUC':>8}{'agree@0.2':>11}"
)
for name, size, lat, auc, parity in rows:
    print(
        f"{name:<14}{size / 1024:>9.0f}{lat[1]['p50']:>8.3f}ms{lat[32]['p50']:>8.3f}ms"
        f"{lat[1024]['p50']:>10.2f}ms{rows_per_second(1024, lat[1024]['p50']):>13,.0f}"
        f"{auc:>8.4f}{parity.label_agreement:>11.4f}"
    )

# %% [markdown]
# ## 4. An accuracy gate for quantized models
# Quantization is lossy, so treat it like any other release candidate: compare with the fp32
# model on the same evaluation data and fail if the loss is beyond a budget.

# %%
fp32_prob = make_session(paths["wide fp32"]).run(None, {"features": X_test})[0]
for name in ("wide dynamic", "wide static"):
    q_prob = make_session(paths[name]).run(None, {"features": X_test})[0]
    report = compare_probabilities(
        fp32_prob,
        q_prob,
        atol=0.05,
        max_frac_over_atol=0.05,
        min_label_agreement=0.97,
        threshold=0.2,
        y_true=splits.y_test,
        max_auc_drop=0.003,
    )
    print(
        f"{name}: dAUC {report.auc_delta:+.4f}, label agreement {report.label_agreement:.4f}, "
        f"p99 |d| {report.p99_abs:.4f} -> {'PASS' if report.passed else 'FAIL: ' + report.reason}"
    )
