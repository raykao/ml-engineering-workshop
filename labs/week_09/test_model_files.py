"""Day 41 tests: the payload runs on pickle.loads, is refused by weights_only, and never
exists in a safetensors file."""

import pickle

import pytest
import torch
from safetensors.torch import load_file, save_file

from labs.week_09.model_files import (
    HarmlessPayload,
    describe_state_dict,
    pickle_imports,
    read_safetensors_header,
)


def test_unpickling_runs_code_but_scanning_does_not(tmp_path):
    marker = tmp_path / "marker.txt"
    blob = pickle.dumps(HarmlessPayload(marker))
    assert "pathlib.Path.write_text" in pickle_imports(blob)
    assert not marker.exists()  # scanning only reads opcodes
    pickle.loads(blob)
    assert marker.exists()


def test_torch_load_weights_only_refuses_payload(tmp_path):
    marker = tmp_path / "marker.txt"
    path = tmp_path / "poisoned.pt"
    torch.save({"w": torch.ones(2), "x": HarmlessPayload(marker)}, path)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)
    assert not marker.exists()


def test_safetensors_round_trip_header_and_no_objects(tmp_path):
    state = {
        "a.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "a.bias": torch.zeros(2),
    }
    path = tmp_path / "m.safetensors"
    save_file(state, path, metadata={"k": "v"})
    loaded = load_file(path)
    assert all(torch.equal(loaded[k], v) for k, v in state.items())

    n, header = read_safetensors_header(path)
    assert header["__metadata__"] == {"k": "v"}
    assert header["a.weight"]["dtype"] == "F32" and header["a.weight"]["shape"] == [2, 3]
    assert path.stat().st_size == 8 + n + (6 + 2) * 4  # length prefix + header + raw tensor bytes

    with pytest.raises(ValueError):
        save_file({"payload": HarmlessPayload(tmp_path / "m.txt")}, tmp_path / "bad.safetensors")


def test_describe_state_dict_counts_bytes():
    rows = describe_state_dict({"w": torch.zeros(3, 4), "b": torch.zeros(3, dtype=torch.float16)})
    assert rows[0] == {"name": "w", "shape": (3, 4), "dtype": "float32", "params": 12, "bytes": 48}
    assert rows[1]["bytes"] == 6
