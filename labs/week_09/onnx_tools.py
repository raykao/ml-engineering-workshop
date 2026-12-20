"""Export helpers for Week 9: PyTorch -> ONNX, scikit-learn -> ONNX, and inspection.

Everything the labs, the service (Week 10) and the capstone (Week 12) need to turn a trained model
into a ``.onnx`` file lives here, so the sessions can focus on *why* rather than boilerplate.
"""

from __future__ import annotations

import inspect
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import compose, version_converter
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES
from labs.week_09.features import MODEL_INPUTS

DEFAULT_OPSET = (
    20  # what torch 2.16's dynamo exporter writes by default; ORT 1.32 supports far newer
)


def sklearn_initial_types() -> list[tuple[str, object]]:
    """One ``(N, 1)`` typed input per column: strings for categoricals, float32 for numerics."""
    return [
        (
            c,
            StringTensorType([None, 1])
            if c in CATEGORICAL_FEATURES
            else FloatTensorType([None, 1]),
        )
        for c in MODEL_INPUTS
    ]


def export_sklearn(pipe: Pipeline, path: Path | str, opset: int = DEFAULT_OPSET) -> Path:
    """Convert a fitted preprocessing+classifier Pipeline with skl2onnx (no ZipMap)."""
    estimator = pipe.steps[-1][1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = convert_sklearn(
            pipe,
            initial_types=sklearn_initial_types(),
            options={id(estimator): {"zipmap": False}},
            target_opset={"": opset, "ai.onnx.ml": 3},
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())
    return path


def export_torch(
    model: torch.nn.Module,
    example: torch.Tensor,
    path: Path | str,
    *,
    dynamic_batch: bool = True,
    dynamo: bool = True,
    external_data: bool = False,
    opset: int | None = None,
    input_name: str = "features",
    output_name: str = "probability",
) -> Path:
    """torch.onnx.export with the choices the session discusses made explicit.

    * ``dynamo=True`` (the default since PyTorch 2.9) uses ``torch.export``; ``dynamo=False`` is
      the legacy TorchScript exporter, deprecated and scheduled for removal.
    * ``external_data=True`` (torch's default) writes weights to a ``<name>.onnx.data`` sidecar that
      must be shipped next to the ``.onnx``; we default to a single self-contained file.
    * Without a dynamic batch dimension the exported graph is specialised to the example's batch size.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    first_arg = next(iter(inspect.signature(model.forward).parameters))
    kwargs: dict = {"input_names": [input_name], "output_names": [output_name]}
    if opset is not None:
        kwargs["opset_version"] = opset
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if dynamo:
            if dynamic_batch:
                kwargs["dynamic_shapes"] = {first_arg: {0: "batch"}}
            torch.onnx.export(
                model,
                (example,),
                path,
                dynamo=True,
                verbose=False,
                external_data=external_data,
                **kwargs,
            )
        else:
            if dynamic_batch:
                kwargs["dynamic_axes"] = {input_name: {0: "batch"}, output_name: {0: "batch"}}
            torch.onnx.export(model, (example,), str(path), dynamo=False, **kwargs)
    return path


def merge_preprocessing_and_mlp(
    preprocessor: ColumnTransformer, mlp_onnx: Path | str, out_path: Path | str
) -> Path:
    """Fuse skl2onnx(preprocessor) -> exported MLP into ONE graph: raw columns in, probability out."""
    mlp = onnx.load(str(mlp_onnx))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre = convert_sklearn(
            preprocessor,
            initial_types=sklearn_initial_types(),
            target_opset={"": DEFAULT_OPSET, "ai.onnx.ml": 3},
        )
    pre = version_converter.convert_version(pre, mlp.opset_import[0].version)
    pre.ir_version = mlp.ir_version  # merge_models requires identical IR versions
    feature_out = pre.graph.output[0].name
    merged = compose.merge_models(pre, mlp, io_map=[(feature_out, mlp.graph.input[0].name)])
    onnx.checker.check_model(merged)
    Path(out_path).write_bytes(merged.SerializeToString())
    return Path(out_path)


def summarize(path: Path | str) -> dict:
    """Opset(s), IR version, producer, inputs/outputs, and an operator histogram."""
    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    def describe(value_info) -> str:
        t = value_info.type.tensor_type
        dims = [
            d.dim_param or str(d.dim_value) if (d.dim_param or d.dim_value) else "?"
            for d in t.shape.dim
        ]
        return (
            f"{value_info.name}: {onnx.TensorProto.DataType.Name(t.elem_type)}[{', '.join(dims)}]"
        )

    return {
        "size_bytes": Path(path).stat().st_size,
        "ir_version": model.ir_version,
        "opsets": {(o.domain or "ai.onnx"): o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "inputs": [describe(i) for i in model.graph.input],
        "outputs": [describe(o) for o in model.graph.output],
        "ops": dict(Counter(n.op_type for n in model.graph.node)),
        "n_initializers": len(model.graph.initializer),
    }


def positive_probability(outputs: list[np.ndarray]) -> np.ndarray:
    """Pull P(failed=1) out of either a skl2onnx output list or the MLP's single output."""
    if len(outputs) == 2:  # skl2onnx classifier: [label, probabilities (N, 2)]
        return np.asarray(outputs[1])[:, 1]
    return np.asarray(outputs[0]).reshape(-1)
