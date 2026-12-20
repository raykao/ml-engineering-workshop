"""Build an NVIDIA Triton model repository for the bundle's ONNX model.

Layout Triton expects::

    <repository>/
        failure_predictor/          # model name
            config.pbtxt
            1/                      # numeric version directory
                model.onnx

The config is generated from the ONNX graph's own input/output signature, so it cannot drift from
the model. This repository was *not* served in the reference run (the Triton image is ~10 GB);
``config.pbtxt`` follows the documented schema. Run it yourself with the command in ``RUN_HINT``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import onnx

MODEL_NAME = "failure_predictor"
RUN_HINT = (
    "docker run --rm -p 127.0.0.1:18323:8000 -v $PWD/repo:/models:ro "
    "nvcr.io/nvidia/tritonserver:26.11-py3 tritonserver --model-repository=/models"
)
_TYPES = {
    onnx.TensorProto.FLOAT: "TYPE_FP32",
    onnx.TensorProto.STRING: "TYPE_STRING",
    onnx.TensorProto.INT64: "TYPE_INT64",
}


def _tensor_block(vi: onnx.ValueInfoProto, *, with_batch_dim: bool) -> str:
    tt = vi.type.tensor_type
    dims = [d.dim_value if d.HasField("dim_value") else -1 for d in tt.shape.dim]
    if with_batch_dim:
        dims = dims[1:]  # with max_batch_size > 0 Triton adds the leading batch dimension itself
    return (
        f'  {{ name: "{vi.name}" data_type: {_TYPES[tt.elem_type]} '
        f"dims: [ {', '.join(map(str, dims))} ] }}"
    )


def config_pbtxt(
    model_path: Path, *, max_batch_size: int = 64, max_queue_delay_us: int = 5000
) -> str:
    graph = onnx.load(str(model_path)).graph
    inputs = ",\n".join(_tensor_block(i, with_batch_dim=True) for i in graph.input)
    # Only `probabilities` is exposed: `label` is a rank-1 tensor, which needs a reshape to be
    # declared next to a batch dimension, and the service thresholds the probability anyway.
    probs = next(o for o in graph.output if o.name == "probabilities")
    return f"""name: "{MODEL_NAME}"
backend: "onnxruntime"
max_batch_size: {max_batch_size}
input [
{inputs}
]
output [
{_tensor_block(probs, with_batch_dim=True)}
]
dynamic_batching {{
  max_queue_delay_microseconds: {max_queue_delay_us}
}}
instance_group [ {{ count: 1 kind: KIND_CPU }} ]
"""


def build_repo(dest: Path, onnx_path: Path, **kwargs: int) -> Path:
    model_dir = dest / MODEL_NAME
    (model_dir / "1").mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, model_dir / "1" / "model.onnx")
    (model_dir / "config.pbtxt").write_text(config_pbtxt(onnx_path, **kwargs))
    return dest
