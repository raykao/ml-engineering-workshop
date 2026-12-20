import os
import pickle
import zipfile

import pytest
import torch
from safetensors.torch import save_file

from labs.week_23 import supplychain as sc


class _Exploit:
    """Pickles to a call of os.system. Only ever dumped in these tests, never loaded."""

    def __reduce__(self):
        return (os.system, ("echo pwned",))


@pytest.mark.parametrize("protocol", [0, 2, 4, 5])
def test_exploit_is_dangerous_in_every_protocol(protocol):
    report = sc.scan_pickle_bytes(pickle.dumps(_Exploit(), protocol=protocol))
    assert report.verdict == "dangerous"
    assert report.dangerous[0] == (os.system.__module__, "system")  # "posix" on Linux
    assert report.calls >= 1


def test_memoized_stack_global_is_resolved():
    # Hand-built evasion: memoize "posix" and "system", pop them, then later fetch both from the
    # memo with BINGET and import via STACK_GLOBAL. A scanner that only looks at the string
    # opcodes immediately before STACK_GLOBAL would miss this.
    data = (
        b"\x80\x04"  # PROTO 4
        b"\x8c\x05posix\x94"  # SHORT_BINUNICODE 'posix', MEMOIZE -> memo[0]
        b"0"  # POP
        b"\x8c\x06system\x94"  # SHORT_BINUNICODE 'system', MEMOIZE -> memo[1]
        b"0"  # POP
        b"h\x00h\x01\x93"  # BINGET 0, BINGET 1, STACK_GLOBAL
        b"0N."  # POP, NONE, STOP
    )
    report = sc.scan_pickle_bytes(data)
    assert report.dangerous == [("posix", "system")]


def test_torch_state_dict_is_clean(output_dir):
    path = output_dir / "model.pt"
    torch.save({"w": torch.ones(2, 3), "b": torch.zeros(3, dtype=torch.float16)}, path)
    reports = sc.scan_file(path)
    assert reports and all(r.verdict == "clean" for r in reports.values())


def test_exploit_inside_torch_zip_is_found(output_dir):
    path = output_dir / "evil.pt"
    torch.save({"w": torch.ones(2)}, path)
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr("evil/payload.pkl", pickle.dumps(_Exploit(), protocol=2))
    verdicts = {k: r.verdict for k, r in sc.scan_file(path).items()}
    assert "dangerous" in verdicts.values() and "clean" in verdicts.values()


def test_unknown_global_is_suspicious():
    report = sc.scan_pickle_bytes(pickle.dumps(zipfile.ZipInfo("x"), protocol=2))
    assert report.verdict == "suspicious"


def test_truncated_pickle_is_an_error_not_clean():
    data = pickle.dumps({"a": 1}, protocol=2)[:-3]
    assert sc.scan_pickle_bytes(data).verdict == "error"


def test_safetensors_header_roundtrip(output_dir):
    path = output_dir / "m.safetensors"
    save_file({"a": torch.zeros(4, 8), "b": torch.ones(3, dtype=torch.bfloat16)}, path, {"k": "v"})
    info = sc.read_safetensors_header(path)
    assert info["metadata"] == {"k": "v"}
    assert info["tensors"]["a"]["shape"] == [4, 8]
    assert info["data_bytes"] == 4 * 8 * 4 + 3 * 2


def test_safetensors_tampered_shape_is_rejected(output_dir):
    path = output_dir / "m.safetensors"
    save_file({"a": torch.zeros(4, 8)}, path)
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"[4,8]", b"[4,9]"))
    with pytest.raises(sc.SafetensorsError, match="shape needs"):
        sc.read_safetensors_header(path)


def test_safetensors_trailing_bytes_are_rejected(output_dir):
    path = output_dir / "m.safetensors"
    save_file({"a": torch.zeros(2)}, path)
    with path.open("ab") as f:
        f.write(b"\0" * 16)
    with pytest.raises(sc.SafetensorsError, match="buffer has"):
        sc.read_safetensors_header(path)


def test_manifest_detects_every_kind_of_change(output_dir):
    (output_dir / "a.bin").write_bytes(b"a")
    (output_dir / "sub").mkdir()
    (output_dir / "sub" / "b.bin").write_bytes(b"b")
    manifest = sc.sha256_manifest(output_dir)
    assert sc.verify_manifest(output_dir, manifest) == []
    (output_dir / "a.bin").write_bytes(b"A")
    (output_dir / "sub" / "b.bin").unlink()
    (output_dir / "c.bin").write_bytes(b"c")
    problems = sc.verify_manifest(output_dir, manifest)
    assert sorted(problems) == ["missing: sub/b.bin", "modified: a.bin", "unexpected: c.bin"]
