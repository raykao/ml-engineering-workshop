"""Text corpora for Month 4.

``load_tiny_shakespeare()`` downloads Andrej Karpathy's ~1.1 MB "tiny Shakespeare" file from the
char-rnn repository once, checks its SHA-256 and caches it under ``~/.cache/ml-engineering-workshop``
(override with ``MLW_CACHE_DIR``). Nothing is written to the repository.

``load_course_markdown()`` reads this course's own Markdown files; Week 16 uses them as the
document collection for retrieval-augmented generation (RAG).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINY_SHAKESPEARE_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
REPO_ROOT = Path(__file__).resolve().parents[2]


def cache_dir() -> Path:
    path = Path(os.environ.get("MLW_CACHE_DIR", Path.home() / ".cache" / "ml-engineering-workshop"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_tiny_shakespeare() -> str:
    """Return the tiny Shakespeare corpus (1,115,394 characters), downloading it on first use."""
    path = cache_dir() / "tinyshakespeare.txt"
    if not path.exists():
        with urllib.request.urlopen(TINY_SHAKESPEARE_URL, timeout=30) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != TINY_SHAKESPEARE_SHA256:
            raise RuntimeError(f"unexpected checksum {digest} for {TINY_SHAKESPEARE_URL}")
        path.write_bytes(data)
    return path.read_text(encoding="utf-8")


def load_course_markdown(pattern: str = "course/month-01-foundations/**/*.md") -> dict[str, str]:
    """Map repository-relative path -> text for every Markdown file matching ``pattern``."""
    files = sorted(REPO_ROOT.glob(pattern))
    return {str(p.relative_to(REPO_ROOT)): p.read_text(encoding="utf-8") for p in files}
