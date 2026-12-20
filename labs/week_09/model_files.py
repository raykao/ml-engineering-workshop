"""Helpers for Day 41: look inside model files without loading them.

* ``describe_state_dict``: name, shape, dtype, parameter count and bytes per tensor.
* ``pickle_imports``: list every ``module.name`` a pickle stream would import, *without*
  executing it (the idea behind scanners such as picklescan and Hugging Face's pickle scanning).
* ``read_safetensors_header``: parse the 8-byte length + JSON header of a ``.safetensors`` file by
  hand, to show there is no code in the format.
* ``HarmlessPayload``: a pickle "gadget" that proves code runs on load, by writing a marker file.
  It does nothing else. Never run a real payload; the point is that a real one could do anything
  the loading process is allowed to do.
"""

from __future__ import annotations

import json
import pickletools
import struct
from pathlib import Path

import torch


def describe_state_dict(state_dict: dict[str, torch.Tensor]) -> list[dict]:
    return [
        {
            "name": name,
            "shape": tuple(t.shape),
            "dtype": str(t.dtype).removeprefix("torch."),
            "params": t.numel(),
            "bytes": t.numel() * t.element_size(),
        }
        for name, t in state_dict.items()
    ]


def pickle_imports(data: bytes) -> list[str]:
    """Names a pickle stream would import (GLOBAL and STACK_GLOBAL opcodes), in order.

    ``pickletools.genops`` only *reads* opcodes; nothing is executed.
    """
    found: list[str] = []
    recent: list[str] = []  # the last values pushed that could be a module / qualified name
    memo: dict[int, str] = {}
    memo_index = 0
    for opcode, arg, _pos in pickletools.genops(data):
        name = opcode.name
        if name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"}:
            recent.append(str(arg))
        elif name in {"BINGET", "LONG_BINGET", "GET"}:
            recent.append(memo.get(int(arg), "?"))
        elif name == "MEMOIZE":
            memo[memo_index] = recent[-1] if recent else "?"
            memo_index += 1
        elif name == "GLOBAL":
            found.append(str(arg).replace(" ", "."))
            recent.append(found[-1])
        elif name == "STACK_GLOBAL" and len(recent) >= 2:
            found.append(f"{recent[-2]}.{recent[-1]}")
            recent.append(found[-1])
    return found


def read_safetensors_header(path: str | Path) -> tuple[int, dict]:
    """Return (header_length_in_bytes, parsed JSON header) for a .safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))  # little-endian unsigned 64-bit integer
        header = json.loads(f.read(n))
    return n, header


class HarmlessPayload:
    """Unpickling this object calls ``Path(marker).write_text(...)``: harmless, but code."""

    def __init__(self, marker: Path):
        self.marker = Path(marker)

    def __reduce__(self):
        return (Path.write_text, (self.marker, "this file was written while *loading* a pickle"))
