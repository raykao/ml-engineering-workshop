"""Thin, testable wrappers around the llama.cpp command-line tools (Days 104-110).

The course host has no C/C++ compiler, so by default we download the official prebuilt CPU
release (``llama-<tag>-bin-ubuntu-x64.tar.gz``) and a matching shallow source checkout for the
Python converter. If you built llama.cpp yourself with cmake, point ``LLAMA_CPP_BIN`` at your
``build/bin`` directory and ``LLAMA_CPP_SRC`` at your checkout.

Environment overrides:
    LLAMA_CPP_TAG  release tag, default below (pin it: llama.cpp releases several times a day)
    LLAMA_CPP_DIR  cache directory, default ~/.cache/ml-workshop/llama.cpp
    LLAMA_CPP_BIN  directory containing llama-server, llama-quantize, ...
    LLAMA_CPP_SRC  llama.cpp source checkout containing convert_hf_to_gguf.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

TAG = os.environ.get("LLAMA_CPP_TAG", "b13526")
CACHE = Path(os.environ.get("LLAMA_CPP_DIR", Path.home() / ".cache" / "ml-workshop" / "llama.cpp"))
REPO = "https://github.com/ggml-org/llama.cpp"


def bin_dir() -> Path:
    return Path(os.environ.get("LLAMA_CPP_BIN", CACHE / f"llama-{TAG}"))


def src_dir() -> Path:
    return Path(os.environ.get("LLAMA_CPP_SRC", CACHE / f"src-{TAG}"))


def tool(name: str) -> str:
    path = bin_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run ensure_llama_cpp() or set LLAMA_CPP_BIN")
    return str(path)


def ensure_llama_cpp() -> Path:
    """Download and unpack the prebuilt CPU release once (about 40 MB)."""
    if (bin_dir() / "llama-server").exists():
        return bin_dir()
    CACHE.mkdir(parents=True, exist_ok=True)
    asset = f"llama-{TAG}-bin-ubuntu-x64.tar.gz"
    archive = CACHE / asset
    if not archive.exists():
        print(f"downloading {REPO}/releases/download/{TAG}/{asset}")
        urllib.request.urlretrieve(f"{REPO}/releases/download/{TAG}/{asset}", archive)
    with tarfile.open(archive) as tar:
        tar.extractall(CACHE, filter="data")
    if not (bin_dir() / "llama-server").exists():
        raise RuntimeError(f"unexpected archive layout in {archive}")
    return bin_dir()


def ensure_source() -> Path:
    """Shallow-clone the llama.cpp source at the same tag (the converter must match the binary)."""
    if (src_dir() / "convert_hf_to_gguf.py").exists():
        return src_dir()
    subprocess.run(
        ["git", "clone", "--quiet", "--depth", "1", "--branch", TAG, REPO + ".git", str(src_dir())],
        check=True,
    )
    return src_dir()


def version() -> str:
    out = subprocess.run(
        [tool("llama-cli"), "--version"], check=False, capture_output=True, text=True
    )
    lines = (out.stdout + out.stderr).strip().splitlines()
    return next((line for line in lines if line.startswith("version")), lines[-1])


def _short(arg: str) -> str:
    try:
        return str(Path(arg).relative_to(Path.cwd())) if Path(arg).is_absolute() else arg
    except ValueError:
        return arg


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Run a command, echoing it with paths shortened; raise with its output if it fails."""
    shown = [Path(cmd[0]).name, *(_short(str(c)) for c in cmd[1:])]
    print("$ " + " ".join(shown))
    return subprocess.run(cmd, capture_output=True, text=True, check=True, **kw)


# ------------------------------------------------------------------------- convert & quantize


def python_for_converter() -> list[str]:
    """convert_hf_to_gguf.py imports sentencepiece even for BPE tokenizers like SmolLM2's.

    It is not in the course venv, so if it is missing we run the converter through
    ``uv run --with sentencepiece`` (a temporary overlay; pyproject.toml is not changed).
    """
    if importlib.util.find_spec("sentencepiece"):
        return [sys.executable]
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    return [uv, "run", "--quiet", "--with", "sentencepiece", "python"]


def convert_hf_to_gguf(hf_dir: str | Path, out: Path, outtype: str = "f16") -> Path:
    if out.exists():
        return out
    script = ensure_source() / "convert_hf_to_gguf.py"
    run(
        [
            *python_for_converter(),
            str(script),
            str(hf_dir),
            "--outfile",
            str(out),
            "--outtype",
            outtype,
        ]
    )
    return out


def quantize(
    src: Path, out: Path, qtype: str, imatrix: Path | None = None, threads: int = 8
) -> dict:
    """llama-quantize; returns the size summary it prints."""
    if not out.exists():
        cmd = [tool("llama-quantize")]
        if imatrix:
            cmd += ["--imatrix", str(imatrix)]
        res = run([*cmd, str(src), str(out), qtype, str(threads)])
        log = res.stdout + res.stderr
        (out.with_suffix(".quantize.log")).write_text(log)
    log = (
        out.with_suffix(".quantize.log").read_text()
        if out.with_suffix(".quantize.log").exists()
        else ""
    )
    return parse_quantize_log(log) | {"file_bytes": out.stat().st_size}


def parse_quantize_log(log: str) -> dict:
    """Pull 'model size = X MiB (Y BPW)' and 'quant size = ...' out of llama-quantize output."""
    out = {}
    for key in ("model size", "quant size"):
        m = re.search(rf"{key}\s*=\s*([\d.]+) MiB(?: \(\s*([\d.]+) BPW\))?", log)
        if m:
            out[key.replace(" ", "_") + "_mib"] = float(m.group(1))
            if m.group(2):
                out[key.replace(" ", "_") + "_bpw"] = float(m.group(2))
    m = re.search(r"(\d+) of (\d+) tensor\(s\) required fallback", log)
    out["fallback_tensors"] = int(m.group(1)) if m else 0
    return out


def imatrix(
    model: Path, text_file: Path, out: Path, chunks: int = 20, ctx: int = 512, threads: int = 8
) -> Path:
    """Importance matrix: per-input-channel mean of squared activations, from a calibration text."""
    if not out.exists():
        run(
            [
                tool("llama-imatrix"),
                "-m",
                str(model),
                "-f",
                str(text_file),
                "-o",
                str(out),
                "-c",
                str(ctx),
                "--chunks",
                str(chunks),
                "-t",
                str(threads),
            ]
        )
    return out


# ------------------------------------------------------------------------------- measure


def bench(
    model: Path, n_prompt: int = 256, n_gen: int = 64, threads: int = 8, reps: int = 3
) -> dict:
    """llama-bench in JSON mode -> {'pp_tps':..., 'tg_tps':...} (prompt processing, generation)."""
    res = run(
        [
            tool("llama-bench"),
            "-m",
            str(model),
            "-p",
            str(n_prompt),
            "-n",
            str(n_gen),
            "-t",
            str(threads),
            "-r",
            str(reps),
            "-o",
            "json",
        ]
    )
    return parse_bench_json(res.stdout)


def parse_bench_json(text: str) -> dict:
    out = {}
    for row in json.loads(text):
        kind = "pp" if row["n_prompt"] and not row["n_gen"] else "tg"
        out[f"{kind}_tps"] = round(row["avg_ts"], 1)
        out[f"{kind}_tps_std"] = round(row["stddev_ts"], 1)
        out["model_type"] = row.get("model_type")
    return out


_PPL_RE = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")
_HS_RE = re.compile(r"^(\d+)\t+([\d.]+)%\t+\[", re.MULTILINE)


def perplexity(
    model: Path, text_file: Path, ctx: int = 512, chunks: int = 16, threads: int = 8
) -> tuple[float, float]:
    res = run(
        [
            tool("llama-perplexity"),
            "-m",
            str(model),
            "-f",
            str(text_file),
            "-c",
            str(ctx),
            "--chunks",
            str(chunks),
            "-t",
            str(threads),
        ]
    )
    return parse_perplexity(res.stdout + res.stderr)


def parse_perplexity(log: str) -> tuple[float, float]:
    m = _PPL_RE.search(log)
    if not m:
        raise ValueError("no 'Final estimate' line in llama-perplexity output")
    return float(m.group(1)), float(m.group(2))


def write_hellaswag_file(rows: list[dict], path: Path) -> Path:
    """Multiple-choice items in the 6-lines-per-task format of ``llama-perplexity --hellaswag``.

    Line 1: context, line 2: index of the correct ending, lines 3-6: four endings.
    llama.cpp scores ``context + " " + ending`` by mean token log-likelihood (acc_norm).
    """
    lines = []
    for r in rows:
        if len(r["choices"]) != 4:
            raise ValueError("hellaswag format needs exactly 4 endings")
        lines += [r["prompt"].replace("\n", " "), str(r["answer"]), *r["choices"]]
    path.write_text("\n".join(lines) + "\n")
    return path


def mc_accuracy(model: Path, hellaswag_file: Path, n_tasks: int, threads: int = 8) -> float:
    res = run(
        [
            tool("llama-perplexity"),
            "-m",
            str(model),
            "-f",
            str(hellaswag_file),
            "--hellaswag",
            "--hellaswag-tasks",
            str(n_tasks),
            "-t",
            str(threads),
            "-c",
            "256",
        ]
    )
    return parse_hellaswag(res.stdout + res.stderr)


def parse_hellaswag(log: str) -> float:
    """Final running accuracy (percent) printed by ``--hellaswag`` -> fraction."""
    rows = _HS_RE.findall(log)
    if not rows:
        raise ValueError("no hellaswag progress lines found")
    return float(rows[-1][1]) / 100


# --------------------------------------------------------------------------- llama-server


def free_port(start: int = 18600, end: int = 18699) -> int:
    for port in range(start, end + 1):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port in {start}-{end}")


@contextmanager
def llama_server(
    model: Path,
    port: int | None = None,
    ctx: int = 4096,
    parallel: int = 4,
    threads: int = 8,
    extra: list[str] | None = None,
    log_path: Path | None = None,
):
    """Start llama-server on 127.0.0.1, wait for /health, yield the base URL, always stop it."""
    port = port or free_port()
    cmd = [
        tool("llama-server"),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-np",
        str(parallel),
        "-t",
        str(threads),
        "--metrics",
        *(extra or []),
    ]
    base = f"http://127.0.0.1:{port}"
    with ExitStack() as stack:
        log = stack.enter_context(open(log_path, "w")) if log_path else subprocess.DEVNULL
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait_healthy(proc, base)
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


def _wait_healthy(proc: subprocess.Popen, base: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            if httpx.get(base + "/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server at {base} did not become healthy in {timeout:.0f} s")
