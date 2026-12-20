"""Model supply-chain helpers for Day 114 (and the Week 24 capstone).

- scan_pickle: a small static pickle scanner. It walks the opcode stream with pickletools (it
  never unpickles), resolves every import the pickle would perform (GLOBAL, STACK_GLOBAL, INST)
  and flags the dangerous ones. This is the same idea picklescan, modelscan and fickling use.
- read_safetensors_header: parse and validate a .safetensors header (8-byte little-endian length,
  then a JSON header, then one flat byte buffer) without loading any tensor data.
- sha256_manifest / verify_manifest: content digests for a model directory.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import pickletools
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

# Imports a pickle has no legitimate reason to make in a model file.
DANGEROUS_MODULES = {
    "os",
    "posix",
    "nt",
    "subprocess",
    "socket",
    "shutil",
    "sys",
    "runpy",
    "pty",
    "webbrowser",
    "importlib",
    "ctypes",
    "multiprocessing",
    "asyncio",
    "code",
    "pdb",
    "commands",
    "platform",
    "requests",
    "httpx",
    "urllib",
}
DANGEROUS_GLOBALS = {
    ("builtins", n)
    for n in ("eval", "exec", "compile", "open", "getattr", "setattr", "__import__", "breakpoint")
} | {("__builtin__", n) for n in ("eval", "exec", "compile", "open", "getattr", "__import__")}
DANGEROUS_GLOBALS |= {("pickle", "loads"), ("pickle", "load"), ("_pickle", "loads")}

# Imports a PyTorch checkpoint or NumPy array legitimately needs.
SAFE_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"),
    ("torch", "device"),
    ("torch", "dtype"),
    ("torch", "bfloat16"),
    ("torch", "float16"),
    ("torch", "float32"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "slice"),
    ("builtins", "complex"),
}
SAFE_GLOBALS |= {
    ("torch", s)
    for s in (
        "FloatStorage",
        "HalfStorage",
        "BFloat16Storage",
        "DoubleStorage",
        "LongStorage",
        "IntStorage",
        "ShortStorage",
        "CharStorage",
        "ByteStorage",
        "BoolStorage",
    )
}

_STRING_OPS = {
    "SHORT_BINUNICODE",
    "BINUNICODE",
    "BINUNICODE8",
    "UNICODE",
    "STRING",
    "BINSTRING",
    "SHORT_BINSTRING",
}


@dataclass
class PickleReport:
    globals: list[tuple[str, str]] = field(default_factory=list)
    dangerous: list[tuple[str, str]] = field(default_factory=list)
    unknown: list[tuple[str, str]] = field(default_factory=list)
    calls: int = 0  # REDUCE / NEWOBJ / INST / OBJ opcodes: places where a callable is invoked
    error: str | None = None

    @property
    def verdict(self) -> str:
        if self.dangerous:
            return "dangerous"
        if self.error:
            return "error"
        if self.unknown:
            return "suspicious"
        return "clean"


def _classify(module: str, name: str) -> str:
    if (module, name) in SAFE_GLOBALS:
        return "safe"
    if (module, name) in DANGEROUS_GLOBALS or module.split(".")[0] in DANGEROUS_MODULES:
        return "dangerous"
    return "unknown"


def scan_pickle_bytes(data: bytes) -> PickleReport:
    """Statically list the imports a pickle would perform. Never calls pickle.load."""
    report = PickleReport()
    memo: dict[int, object] = {}
    recent: list[object] = []  # values pushed recently, enough to resolve STACK_GLOBAL
    stream = io.BytesIO(data)
    try:
        while stream.tell() < len(data):
            # A file can hold several pickles back to back (old torch.save did); scan them all.
            for op, arg, _pos in pickletools.genops(stream):
                name = op.name
                found: tuple[str, str] | None = None
                if name in ("GLOBAL", "INST"):
                    module, _, attr = str(arg).partition(" ")
                    found = (module, attr)
                elif name == "STACK_GLOBAL":
                    if len(recent) >= 2 and all(isinstance(v, str) for v in recent[-2:]):
                        found = (str(recent[-2]), str(recent[-1]))
                    else:
                        found = ("?", "?")
                if name in _STRING_OPS:
                    recent.append(arg)
                elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
                    memo[int(arg)] = recent[-1] if recent else None
                elif name == "MEMOIZE":
                    memo[len(memo)] = recent[-1] if recent else None
                elif name in ("BINGET", "LONG_BINGET", "GET"):
                    recent.append(memo.get(int(arg)))
                elif name not in ("FRAME", "PROTO"):
                    recent.append(None)
                if name in ("REDUCE", "NEWOBJ", "NEWOBJ_EX", "INST", "OBJ"):
                    report.calls += 1
                if found:
                    report.globals.append(found)
                    kind = "dangerous" if found == ("?", "?") else _classify(*found)
                    if kind == "dangerous":
                        report.dangerous.append(found)
                    elif kind == "unknown":
                        report.unknown.append(found)
    except (
        ValueError,
        EOFError,
        IndexError,
        TypeError,
        struct.error,
    ) as exc:  # malformed or truncated stream: report it, do not guess
        report.error = f"{type(exc).__name__}: {exc}"
    return report


def scan_file(path: str | Path) -> dict[str, PickleReport]:
    """Scan a raw pickle, or every .pkl member of a zip (the torch.save format since 1.6)."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            return {
                f"{path.name}:{m}": scan_pickle_bytes(zf.read(m))
                for m in zf.namelist()
                if m.endswith(".pkl")
            }
    return {path.name: scan_pickle_bytes(path.read_bytes())}


# --- safetensors ---------------------------------------------------------------------------

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
MAX_HEADER = 100 * 1024 * 1024  # the safetensors reference implementation's limit


class SafetensorsError(ValueError):
    pass


def read_safetensors_header(path: str | Path) -> dict:
    """Return {"metadata", "tensors", "header_bytes", "data_bytes"}; raise on any inconsistency."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SafetensorsError("file shorter than the 8-byte length prefix")
        (n,) = struct.unpack("<Q", raw)
        if n > MAX_HEADER or 8 + n > size:
            raise SafetensorsError(f"header length {n} is implausible for a {size}-byte file")
        header_bytes = f.read(n)
    if not header_bytes.startswith(b"{"):
        raise SafetensorsError("header is not a JSON object")
    header = json.loads(header_bytes)
    metadata = header.pop("__metadata__", {}) or {}
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
        raise SafetensorsError("__metadata__ must map strings to strings")
    data_bytes = size - 8 - n
    spans = []
    for name, info in header.items():
        dtype, shape, (begin, end) = info["dtype"], info["shape"], info["data_offsets"]
        if dtype not in DTYPE_BYTES:
            raise SafetensorsError(f"{name}: unknown dtype {dtype}")
        expected = math.prod(shape) * DTYPE_BYTES[dtype]
        if end - begin != expected:
            raise SafetensorsError(f"{name}: {end - begin} bytes but shape needs {expected}")
        spans.append((begin, end, name))
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            raise SafetensorsError(f"{name}: starts at {begin}, expected {cursor} (gap/overlap)")
        cursor = end
    if cursor != data_bytes:
        raise SafetensorsError(f"tensors cover {cursor} bytes but the buffer has {data_bytes}")
    return {"metadata": metadata, "tensors": header, "header_bytes": n, "data_bytes": data_bytes}


# --- digests -------------------------------------------------------------------------------


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_manifest(root: str | Path, ignore: tuple[str, ...] = ()) -> dict[str, str]:
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).as_posix() not in ignore
    }


def verify_manifest(
    root: str | Path, expected: dict[str, str], ignore: tuple[str, ...] = ()
) -> list[str]:
    """Problems found (empty list means the directory matches the manifest exactly)."""
    actual = sha256_manifest(root, ignore=ignore)
    problems = [f"missing: {k}" for k in expected if k not in actual]
    problems += [f"unexpected: {k}" for k in actual if k not in expected]
    problems += [f"modified: {k}" for k in expected if k in actual and actual[k] != expected[k]]
    return problems
