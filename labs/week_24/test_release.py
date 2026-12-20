import pytest
import yaml

from labs.week_24 import release


def test_render_template_fills_and_refuses_missing():
    assert release.render_template("a {{x}} b {{y}}", {"x": 1, "y": "z"}) == "a 1 b z"
    with pytest.raises(KeyError, match="y"):
        release.render_template("{{x}} {{y}}", {"x": 1})


def test_card_template_placeholders_are_all_filled_by_day_118():
    text = release.CARD_TEMPLATE.read_text()
    found = set(release._PLACEHOLDER.findall(text))
    source = (release.HERE / "day_118_package.py").read_text()
    assert found and all(f'"{name}":' in source for name in found), found


def test_kitfile_shape():
    doc = yaml.safe_load(release.kitfile("m", "v1", "d", "me", "model.gguf", {"README.md": "r"}))
    assert doc["manifestVersion"] == "1.0.0"
    assert doc["model"]["path"] == "model.gguf"
    assert doc["package"]["version"] == "v1"
    assert doc["docs"] == [{"path": "README.md", "description": "r"}]


def test_sha256sums_round_trip_and_tamper(output_dir):
    (output_dir / "a.txt").write_text("alpha")
    (output_dir / "b.bin").write_bytes(b"\x00\x01")
    sums = release.write_sha256sums(output_dir)
    assert set(sums) == {"a.txt", "b.bin"}
    line = (output_dir / "SHA256SUMS").read_text().splitlines()[0]
    assert line.endswith("  a.txt") and len(line.split()[0]) == 64  # sha256sum -c format
    assert release.check_sha256sums(output_dir) == []
    (output_dir / "a.txt").write_text("alphA")
    (output_dir / "b.bin").unlink()
    assert release.check_sha256sums(output_dir) == ["a.txt", "b.bin"]


def test_place_links_or_copies(output_dir):
    src = output_dir / "src.bin"
    src.write_bytes(b"model")
    release.place(src, output_dir / "dst.bin")
    release.place(src, output_dir / "dst.bin")  # idempotent
    assert (output_dir / "dst.bin").read_bytes() == b"model"
