"""GGUF internals by hand (Day 103).

A GGUF file is: a fixed header, metadata key/value pairs, tensor descriptors, padding up to
``general.alignment`` (default 32), then the tensor data blob. This module parses that
layout with ``struct`` only, and implements the Q8_0 and Q4_K block formats in NumPy, so you can
check every byte against the reference ``gguf`` Python package from the llama.cpp repo.

Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types (gguf.md, "enum gguf_metadata_value_type")
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
STRING, ARRAY = 8, 9

# ggml tensor types we name explicitly; (block size in weights, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
}


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]  # ggml order: ne[0] is the fastest-varying (row length / columns)
    ggml_type: int
    offset: int  # relative to the start of the data section

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (f"type{self.ggml_type}", 0, 0))[0]

    @property
    def n_elements(self) -> int:
        return int(np.prod(self.shape))

    @property
    def n_bytes(self) -> int:
        _, block, size = GGML_TYPES[self.ggml_type]
        return self.n_elements // block * size


@dataclass
class GGUFFile:
    version: int
    metadata: dict = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    alignment: int = 32
    data_offset: int = 0  # absolute file offset of the tensor data section


def _read(f: BinaryIO, fmt: str):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _read_string(f: BinaryIO) -> str:
    n = _read(f, "<Q")  # strings are a uint64 length followed by UTF-8 bytes, no terminator
    return f.read(n).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, vtype: int):
    if vtype in _SCALARS:
        return _read(f, _SCALARS[vtype])
    if vtype == STRING:
        return _read_string(f)
    if vtype == ARRAY:
        item_type, n = _read(f, "<I"), _read(f, "<Q")
        return [_read_value(f, item_type) for _ in range(n)]
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_gguf(path: str | Path, skip_arrays_longer_than: int | None = None) -> GGUFFile:
    """Parse header, metadata and tensor infos. Tensor data is not read.

    ``skip_arrays_longer_than`` replaces big arrays (the 49,152-entry vocabulary) with a
    placeholder string after reading past them, to keep printing readable.
    """
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version = _read(f, "<I")
        n_tensors, n_kv = _read(f, "<Q"), _read(f, "<Q")
        g = GGUFFile(version=version)
        for _ in range(n_kv):
            key, vtype = _read_string(f), _read(f, "<I")
            value = _read_value(f, vtype)
            if (
                skip_arrays_longer_than is not None
                and isinstance(value, list)
                and len(value) > skip_arrays_longer_than
            ):
                value = f"<array of {len(value)}>"
            g.metadata[key] = value
        for _ in range(n_tensors):
            name = _read_string(f)
            n_dims = _read(f, "<I")
            shape = tuple(_read(f, "<Q") for _ in range(n_dims))
            ggml_type, offset = _read(f, "<I"), _read(f, "<Q")
            g.tensors.append(TensorInfo(name, shape, ggml_type, offset))
        g.alignment = int(g.metadata.get("general.alignment", 32))
        pos = f.tell()
        g.data_offset = pos + (-pos % g.alignment)  # pad to the next multiple of alignment
    return g


def read_tensor_bytes(path: str | Path, g: GGUFFile, t: TensorInfo) -> np.ndarray:
    with open(path, "rb") as f:
        f.seek(g.data_offset + t.offset)
        return np.frombuffer(f.read(t.n_bytes), dtype=np.uint8)


def type_summary(g: GGUFFile) -> list[tuple[str, int, int, float]]:
    """(type, tensor count, parameters, bytes) per ggml type, largest first."""
    counts, params, nbytes = Counter(), Counter(), Counter()
    for t in g.tensors:
        counts[t.type_name] += 1
        params[t.type_name] += t.n_elements
        nbytes[t.type_name] += t.n_bytes
    return sorted(((k, counts[k], params[k], nbytes[k]) for k in counts), key=lambda r: -r[3])


def bits_per_weight(g: GGUFFile) -> float:
    return 8 * sum(t.n_bytes for t in g.tensors) / sum(t.n_elements for t in g.tensors)


# ---------------------------------------------------------------- Q8_0: 32 weights per block
# struct block_q8_0 { ggml_half d; int8_t qs[32]; }  -> 2 + 32 = 34 bytes = 8.5 bits/weight


def quantize_q8_0(x: np.ndarray) -> np.ndarray:
    blocks = x.astype(np.float32).reshape(-1, 32)
    d = np.abs(blocks).max(axis=1, keepdims=True) / 127
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(d == 0, 0, blocks / d)
    # llama.cpp rounds half away from zero (roundf), NumPy's round is half-to-even
    q = (np.sign(q) * np.floor(np.abs(q) + 0.5)).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def dequantize_q8_0(raw: np.ndarray) -> np.ndarray:
    blocks = raw.reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)


# ---------------------------------------------------------------- Q4_K: 256-weight super-blocks
# struct block_q4_K {
#   ggml_half d;          // super-block scale for the 8 sub-block scales
#   ggml_half dmin;       // super-block scale for the 8 sub-block mins
#   uint8_t scales[12];   // 8 x (6-bit scale, 6-bit min), packed
#   uint8_t qs[128];      // 256 x 4-bit codes
# }  -> 2 + 2 + 12 + 128 = 144 bytes = 4.5 bits/weight
# weight = d * scale_j * q - dmin * min_j  for sub-block j (32 weights each)


def _unpack_scale_min(scales: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """6-bit scale and min of sub-block j (ggml-quants.c: get_scale_min_k4)."""
    if j < 4:
        return scales[:, j] & 63, scales[:, j + 4] & 63
    sc = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
    m = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc, m


def dequantize_q4_k(raw: np.ndarray) -> np.ndarray:
    blocks = raw.reshape(-1, 144)
    n = blocks.shape[0]
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales = blocks[:, 4:16].astype(np.uint16)
    qs = blocks[:, 16:144]
    out = np.empty((n, 256), dtype=np.float32)
    # 4 chunks of 32 bytes; low nibbles -> sub-block 2c, high nibbles -> sub-block 2c+1
    for c in range(4):
        chunk = qs[:, 32 * c : 32 * (c + 1)]
        for half, codes in ((0, chunk & 0x0F), (1, chunk >> 4)):
            j = 2 * c + half
            sc, m = _unpack_scale_min(scales, j)
            out[:, 32 * j : 32 * (j + 1)] = d * sc[:, None].astype(np.float32) * codes.astype(
                np.float32
            ) - dmin * m[:, None].astype(np.float32)
    return out.reshape(-1)
