"""Tests for the Day 45 release-bundle helpers."""

from __future__ import annotations

import json

import pytest

from labs.week_09.package import (
    render_model_card,
    sha256_file,
    stamp_onnx,
    verify_checksums,
    write_checksums,
    write_manifest,
)


def test_checksums_detect_tamper_and_missing(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"alpha")
    (tmp_path / "b.bin").write_bytes(b"beta")
    sums = write_checksums(tmp_path)
    assert f"{sha256_file(tmp_path / 'a.bin')}  a.bin" in sums.read_text()
    assert verify_checksums(tmp_path) == {"a.bin": "ok", "b.bin": "ok"}

    (tmp_path / "a.bin").write_bytes(b"alphA")
    (tmp_path / "b.bin").unlink()
    assert verify_checksums(tmp_path) == {"a.bin": "MISMATCH", "b.bin": "MISSING"}


def test_model_card_rejects_unfilled_placeholders():
    assert render_model_card("hi {{x}}", {"x": "there"}) == "hi there"
    with pytest.raises(KeyError, match="unfilled"):
        render_model_card("hi {{x}} {{y}}", {"x": "there"})


def test_stamp_and_manifest(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    src = tmp_path / "src.onnx"
    onnx.save(helper.make_model(graph), str(src))
    stamped = stamp_onnx(src, tmp_path / "out.onnx", {"model_version": "1.2.3"})
    props = {p.key: p.value for p in onnx.load(str(stamped)).metadata_props}
    assert props == {"model_version": "1.2.3"}

    manifest = write_manifest(tmp_path, name="m", version="1", metrics={"auc": 0.7}, extra={})
    body = json.loads(manifest.read_text())
    assert body["name"] == "m" and len(body["inputs"]) == 20
