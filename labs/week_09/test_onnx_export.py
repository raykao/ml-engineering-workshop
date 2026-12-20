"""Export, parity and quantization tests (Days 42-44). Trains tiny models, so ~10 s."""

import numpy as np
import onnxruntime as ort
import pytest
import torch

from labs.week_09.bench import latency_ms, make_session
from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import (
    export_sklearn,
    export_torch,
    merge_preprocessing_and_mlp,
    positive_probability,
    summarize,
)
from labs.week_09.parity import compare_probabilities
from labs.week_09.quantize import quantize_dynamic_int8, quantize_static_int8
from labs.week_09.servable import (
    ProbabilityHead,
    get_splits,
    mlp_predict_proba,
    train_mlp,
    train_sklearn,
)


@pytest.fixture(scope="module")
def splits():
    return get_splits()


@pytest.fixture(scope="module")
def mlp(splits):
    return train_mlp(splits, epochs=2, hidden=(256, 256))


def run(path, feed):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)


def test_logreg_onnx_matches_sklearn(splits, tmp_path):
    pipe = train_sklearn(splits, "logreg")
    path = export_sklearn(pipe, tmp_path / "logreg.onnx")
    p = positive_probability(run(path, frame_to_onnx_feed(splits.test_raw)))
    assert compare_probabilities(pipe.predict_proba(splits.X_test)[:, 1], p, atol=1e-5).passed


def test_tree_model_needs_a_policy_not_bitwise_equality(splits, tmp_path):
    pipe = train_sklearn(splits, "hgb")
    path = export_sklearn(pipe, tmp_path / "hgb.onnx")
    p = positive_probability(run(path, frame_to_onnx_feed(splits.test_raw)))
    ref = pipe.predict_proba(splits.X_test)[:, 1]
    assert not compare_probabilities(ref, p, atol=1e-5).passed  # float32 flips some splits...
    policy = compare_probabilities(
        ref,
        p,
        atol=1e-5,
        max_frac_over_atol=0.3,
        min_label_agreement=0.99,
        y_true=splits.y_test,
        max_auc_drop=0.002,
    )
    assert policy.passed, policy.reason  # ...but decisions and AUC are unchanged


def test_mlp_export_dynamic_vs_static_batch(mlp, splits, tmp_path):
    model, pre = mlp
    example = torch.tensor(pre.transform(splits.X_test[:8]), dtype=torch.float32)
    head = ProbabilityHead(model)
    dynamic = export_torch(head, example, tmp_path / "dyn.onnx")
    static = export_torch(head, example, tmp_path / "static.onnx", dynamic_batch=False)
    x = np.zeros((3, example.shape[1]), np.float32)
    assert run(dynamic, {"features": x})[0].shape == (3,)
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.InvalidArgument):
        run(static, {"features": x})
    assert not list(tmp_path.glob("*.data"))  # one self-contained file


def test_legacy_exporter_gives_same_numbers(mlp, splits, tmp_path):
    model, pre = mlp
    example = torch.tensor(pre.transform(splits.X_test[:8]), dtype=torch.float32)
    head = ProbabilityHead(model)
    a = export_torch(head, example, tmp_path / "a.onnx")
    b = export_torch(head, example, tmp_path / "b.onnx", dynamo=False)
    x = pre.transform(splits.X_test[:200]).astype(np.float32)
    assert compare_probabilities(run(a, {"features": x})[0], run(b, {"features": x})[0]).passed


def test_fused_graph_matches_torch(mlp, splits, tmp_path):
    model, pre = mlp
    example = torch.tensor(pre.transform(splits.X_test[:8]), dtype=torch.float32)
    graph = export_torch(ProbabilityHead(model), example, tmp_path / "g.onnx")
    full = merge_preprocessing_and_mlp(pre, graph, tmp_path / "full.onnx")
    p = positive_probability(run(full, frame_to_onnx_feed(splits.test_raw)))
    assert compare_probabilities(mlp_predict_proba(model, pre, splits.X_test), p, atol=1e-5).passed
    assert summarize(full)["inputs"][0].startswith("repo: STRING")


def test_quantization_shrinks_wide_model_and_keeps_auc(mlp, splits, tmp_path):
    model, pre = mlp
    X = pre.transform(splits.X_test).astype(np.float32)
    fp32 = export_torch(ProbabilityHead(model), torch.tensor(X[:8]), tmp_path / "w.onnx")
    dyn = quantize_dynamic_int8(fp32, tmp_path / "w_dyn.onnx")
    sta = quantize_static_int8(fp32, tmp_path / "w_sta.onnx", pre.transform(splits.X_train))
    ref = make_session(fp32).run(None, {"features": X})[0]
    for q in (dyn, sta):
        assert q.stat().st_size < fp32.stat().st_size / 2.5
        out = make_session(q).run(None, {"features": X})[0]
        r = compare_probabilities(
            ref,
            out,
            atol=0.05,
            max_frac_over_atol=0.1,
            min_label_agreement=0.0,
            y_true=splits.y_test,
            max_auc_drop=0.01,
        )
        assert r.passed, r.reason


def test_latency_helper_shape(mlp, splits, tmp_path):
    model, pre = mlp
    X = pre.transform(splits.X_test[:8]).astype(np.float32)
    path = export_torch(ProbabilityHead(model), torch.tensor(X), tmp_path / "l.onnx")
    stats = latency_ms(make_session(path), {"features": X}, warmup=2, iters=10)
    assert 0 < stats["p50"] <= stats["p95"] <= stats["p99"]
