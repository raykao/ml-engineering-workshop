import math

import numpy as np
import pytest
import torch

from labs.week_21.numerics import (
    FORMATS,
    bits_per_weight,
    compute_qparams,
    decode_float,
    dequantize,
    fake_quantize,
    float_bits,
    format_summary,
    int_range,
    quant_error,
    quantize,
)


def test_known_bit_patterns():
    assert float_bits(1.0, "fp32")["bits"] == "0" + "01111111" + "0" * 23
    assert float_bits(-2.0, "fp16")["bits"] == "1" + "10000" + "0" * 10
    # BF16 is the top half of FP32: same exponent, mantissa truncated to 7 bits
    assert float_bits(1.0, "bf16")["bits"] == float_bits(1.0, "fp32")["bits"][:16]
    assert float_bits(448.0, "fp8_e4m3")["bits"] == "0" + "1111" + "110"
    assert float_bits(57344.0, "fp8_e5m2")["bits"] == "0" + "11110" + "11"


@pytest.mark.parametrize("fmt", ["fp8_e4m3", "fp8_e5m2"])
def test_hand_decoder_matches_torch_for_every_fp8_code(fmt):
    f = FORMATS[fmt]
    codes = torch.arange(256, dtype=torch.uint8)
    torch_values = codes.view(f.dtype).to(torch.float32).tolist()
    for raw, expected in zip(range(256), torch_values):
        got = decode_float(raw, fmt)
        if math.isnan(expected):
            assert math.isnan(got)
        else:
            assert got == expected


@pytest.mark.parametrize("fmt", ["fp16", "bf16"])
def test_hand_decoder_roundtrips_16_bit_values(fmt):
    for v in [0.1, -3.75, 1e-6, 65504.0, 3.0e38 if fmt == "bf16" else 1000.0]:
        b = float_bits(v, fmt)
        assert decode_float(b["raw"], fmt) == b["stored"]


def test_format_summary_ranges():
    assert format_summary("fp16")["max"] == 65504.0
    assert format_summary("fp8_e4m3")["max"] == 448.0
    assert format_summary("fp8_e5m2")["max"] == 57344.0
    assert format_summary("bf16")["max"] > 3e38  # same range as FP32, much less precision
    assert format_summary("bf16")["eps"] == 2**-7


def test_int_ranges():
    assert int_range(8, symmetric=True) == (-127, 127)
    assert int_range(8, symmetric=False) == (0, 255)
    assert int_range(4, symmetric=True) == (-7, 7)


def test_asymmetric_quantization_hand_example():
    x = np.array([-1.0, 0.0, 0.5, 3.0])
    scale, zp = compute_qparams(x, bits=8, symmetric=False)
    assert scale == pytest.approx(4.0 / 255)
    assert zp == 64  # round(0 - (-1) / (4/255)) = round(63.75)
    q = quantize(x, scale, zp, 8, symmetric=False)
    assert q.tolist() == [0, 64, 96, 255]
    assert dequantize(q, scale, zp)[1] == 0.0  # zero is exactly representable


def test_symmetric_error_bounded_by_half_a_step():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    scale, zp = compute_qparams(x, 8, symmetric=True)
    x_hat = dequantize(quantize(x, scale, zp, 8, True), scale, zp)
    assert np.max(np.abs(x - x_hat)) <= scale / 2 + 1e-6


def test_finer_granularity_reduces_error_with_outlier_rows():
    rng = np.random.default_rng(0)
    w = rng.normal(scale=0.02, size=(64, 256)).astype(np.float32)
    w[3] *= 50  # one output channel with a huge range, as in real LLM weights
    errs = {
        g: quant_error(w, fake_quantize(w, 4, True, g, group_size=32))["mse"]
        for g in ("tensor", "channel", "group")
    }
    assert errs["group"] < errs["channel"] < errs["tensor"]


def test_fake_quantize_shapes_and_validation():
    w = np.ones((4, 10), dtype=np.float32)
    assert fake_quantize(w, 8, granularity="channel").shape == (4, 10)
    with pytest.raises(ValueError):
        fake_quantize(w, 4, granularity="group", group_size=4)


def test_bits_per_weight():
    assert bits_per_weight(4, 32, symmetric=True, n_in=4096) == 4.5  # same as GGUF Q4_0
    assert bits_per_weight(8, 32, symmetric=True, n_in=4096) == 8.5  # same as GGUF Q8_0
