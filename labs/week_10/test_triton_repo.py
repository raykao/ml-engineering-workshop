"""The generated Triton config must describe the ONNX model that sits next to it."""

from __future__ import annotations

import onnx

from labs.week_10.artifacts import ensure_bundle
from labs.week_10.triton_repo import MODEL_NAME, build_repo, config_pbtxt


def test_repo_layout_and_config_match_the_onnx_signature(tmp_path):
    model = ensure_bundle() / "model.onnx"
    repo = build_repo(tmp_path / "repo", model, max_batch_size=32, max_queue_delay_us=2000)
    assert (repo / MODEL_NAME / "1" / "model.onnx").is_file()
    text = (repo / MODEL_NAME / "config.pbtxt").read_text()
    graph = onnx.load(str(model)).graph
    for tensor in graph.input:
        assert f'name: "{tensor.name}"' in text
    assert text.count("TYPE_STRING") == 4 and text.count("TYPE_FP32") == len(graph.input) - 4 + 1
    assert "max_batch_size: 32" in text and "max_queue_delay_microseconds: 2000" in text
    assert "dims: [ 1 ]" in text  # the batch dimension is not repeated in dims
    assert "dims: [ 2 ]" in text  # probabilities: two classes


def test_config_is_deterministic():
    model = ensure_bundle() / "model.onnx"
    assert config_pbtxt(model) == config_pbtxt(model)
