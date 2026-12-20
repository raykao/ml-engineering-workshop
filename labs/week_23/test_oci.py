import hashlib
import json
import tarfile
import time

from labs.week_23 import oci


def test_layer_tar_is_reproducible_and_uses_the_modelcar_layout(output_dir):
    model = output_dir / "model.gguf"
    model.write_bytes(b"GGUF" + bytes(1000))
    first = oci.deterministic_layer_tar({"models/model.gguf": model}, output_dir / "a.tar")
    time.sleep(1.1)
    model.touch()  # a new mtime must not change the digest
    second = oci.deterministic_layer_tar({"models/model.gguf": model}, output_dir / "b.tar")
    assert first == second
    assert first == "sha256:" + hashlib.sha256((output_dir / "a.tar").read_bytes()).hexdigest()
    with tarfile.open(output_dir / "a.tar") as tar:
        members = {m.name: m for m in tar.getmembers()}
    assert set(members) == {"models", "models/model.gguf"}
    assert members["models/model.gguf"].mtime == 0 and members["models/model.gguf"].uid == 0
    assert members["models"].isdir()


def test_layer_tar_changes_when_content_changes(output_dir):
    model = output_dir / "model.gguf"
    model.write_bytes(b"one")
    a = oci.deterministic_layer_tar({"models/m": model}, output_dir / "a.tar")
    model.write_bytes(b"two")
    b = oci.deterministic_layer_tar({"models/m": model}, output_dir / "b.tar")
    assert a != b


def test_image_config_lists_the_layer_diff_id():
    cfg = json.loads(oci.image_config(["sha256:abc"], {"org.example.model": "smollm2"}))
    assert cfg["rootfs"] == {"type": "layers", "diff_ids": ["sha256:abc"]}
    assert cfg["os"] == "linux" and cfg["config"]["Labels"]["org.example.model"] == "smollm2"
    assert oci.image_config(["sha256:abc"]) == oci.image_config(["sha256:abc"])  # stable bytes
