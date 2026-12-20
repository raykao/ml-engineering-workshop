from pathlib import Path

import gguf
import numpy as np
import pytest

from labs.week_21.gguf_tools import (
    bits_per_weight,
    dequantize_q4_k,
    dequantize_q8_0,
    quantize_q8_0,
    read_gguf,
    read_tensor_bytes,
)


@pytest.fixture
def tiny_gguf(output_dir: Path) -> Path:
    path = output_dir / "tiny.gguf"
    w = gguf.GGUFWriter(str(path), arch="llama")
    w.add_block_count(2)
    w.add_float32("test.pi", 3.25)
    w.add_bool("test.flag", True)
    w.add_string("test.name", "hello gguf")
    w.add_array("test.ints", [1, 2, 3])
    rng = np.random.default_rng(0)
    w.add_tensor("a.weight", rng.standard_normal((3, 5)).astype(np.float32))
    q8 = gguf.quants.quantize(
        rng.standard_normal((4, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0
    )
    w.add_tensor("b.weight", q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_hand_parser_matches_writer(tiny_gguf):
    g = read_gguf(tiny_gguf)
    assert g.version == 3
    assert g.metadata["general.architecture"] == "llama"
    assert g.metadata["llama.block_count"] == 2
    assert g.metadata["test.pi"] == 3.25
    assert g.metadata["test.flag"] is True
    assert g.metadata["test.name"] == "hello gguf"
    assert g.metadata["test.ints"] == [1, 2, 3]
    a, b = g.tensors
    assert (a.name, a.shape, a.type_name) == ("a.weight", (5, 3), "F32")  # ggml order: ne0 first
    assert (b.name, b.shape, b.type_name) == ("b.weight", (64, 4), "Q8_0")
    assert g.data_offset % 32 == 0 and b.offset % 32 == 0
    assert g.data_offset == gguf.GGUFReader(tiny_gguf).data_offset
    ref = gguf.GGUFReader(tiny_gguf).tensors[1].data.reshape(-1)
    assert np.array_equal(read_tensor_bytes(tiny_gguf, g, b), ref)
    assert bits_per_weight(g) == pytest.approx(8 * (15 * 4 + 8 * 34) / (15 + 256))


def test_q8_0_matches_reference_bytes_and_error_bound():
    x = np.random.default_rng(1).standard_normal((8, 96)).astype(np.float32)
    raw = quantize_q8_0(x)
    ref = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0).reshape(-1)
    assert np.array_equal(raw, ref)
    assert raw.size == x.size // 32 * 34
    x_hat = dequantize_q8_0(raw).reshape(x.shape)
    block_absmax = np.abs(x.reshape(-1, 32)).max(1).repeat(32).reshape(x.shape)
    assert np.all(np.abs(x - x_hat) <= block_absmax / 127 * 0.5 + 1e-3)


def _pack_q4_k_block(d, dmin, sc, mn, codes):
    """Build one block_q4_K from 8 6-bit scales/mins and 256 4-bit codes (inverse of the decoder)."""
    s = np.zeros(12, dtype=np.uint8)
    for j in range(4):
        s[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6)
        s[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6)
        s[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    qs = np.zeros(128, dtype=np.uint8)
    for c in range(4):
        lo, hi = codes[64 * c : 64 * c + 32], codes[64 * c + 32 : 64 * c + 64]
        qs[32 * c : 32 * c + 32] = lo | (hi << 4)
    head = np.array([d, dmin], dtype=np.float16).view(np.uint8)
    return np.concatenate([head, s, qs])


def test_q4_k_decoder_on_synthetic_block():
    rng = np.random.default_rng(2)
    sc, mn = rng.integers(0, 64, 8), rng.integers(0, 64, 8)
    codes = rng.integers(0, 16, 256).astype(np.uint8)
    d, dmin = np.float16(0.01), np.float16(0.002)
    block = _pack_q4_k_block(d, dmin, sc, mn, codes)
    assert block.size == 144
    expected = np.concatenate(
        [float(d) * sc[j] * codes[32 * j : 32 * j + 32] - float(dmin) * mn[j] for j in range(8)]
    )
    np.testing.assert_allclose(dequantize_q4_k(block), expected, rtol=1e-6, atol=1e-6)
    ref = gguf.quants.dequantize(block.reshape(1, -1), gguf.GGMLQuantizationType.Q4_K)
    np.testing.assert_allclose(dequantize_q4_k(block), ref.reshape(-1), rtol=1e-6, atol=1e-6)
