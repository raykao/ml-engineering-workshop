"""INT8 quantization helpers around ``onnxruntime.quantization`` (Day 44)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)


class ArrayReader(CalibrationDataReader):
    """Feeds fixed-size batches of a float32 matrix to the calibrator, then returns None."""

    def __init__(
        self, data: np.ndarray, input_name: str = "features", batch: int = 256, max_rows: int = 2048
    ):
        data = np.asarray(data, dtype=np.float32)[:max_rows]
        self._batches = iter(
            [{input_name: data[i : i + batch]} for i in range(0, len(data), batch)]
        )

    def get_next(self):
        return next(self._batches, None)


def quantize_dynamic_int8(src: Path | str, dst: Path | str, per_channel: bool = False) -> Path:
    """Weights to INT8 offline; activations quantized on the fly at inference time."""
    logging.getLogger().setLevel(logging.ERROR)  # silences the "run pre-processing" nag
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=per_channel)
    return Path(dst)


def quantize_static_int8(
    src: Path | str,
    dst: Path | str,
    calibration: np.ndarray,
    method: CalibrationMethod = CalibrationMethod.MinMax,
    per_channel: bool = False,
) -> Path:
    """Weights AND activations to INT8 using QDQ nodes and scales measured on ``calibration``."""
    quantize_static(
        str(src),
        str(dst),
        ArrayReader(calibration),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=method,
        per_channel=per_channel,
    )
    return Path(dst)
