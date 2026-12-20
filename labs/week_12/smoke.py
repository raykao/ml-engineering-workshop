"""Post-deploy smoke test: does the thing that just rolled out behave like the thing we gated?

    python -m labs.week_12.smoke --url http://127.0.0.1:8080 --expect-sha256 <digest>

Only the standard library is used, so it runs from a bare CI step. Exit code 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from labs.week_10.payloads import payload_pool


@dataclass
class Step:
    name: str
    ok: bool
    detail: str


def _call(url: str, body: dict | None = None, timeout: float = 5.0) -> tuple[int, bytes]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def wait_ready(base: str, seconds: float = 60.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if _call(f"{base}/readyz")[0] == 200:
                return True
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(1)
    return False


def run_smoke(
    base: str,
    *,
    expect_sha256: str | None = None,
    expect_name: str | None = None,
    threshold: float | None = None,
    wait_seconds: float = 60.0,
) -> list[Step]:
    base = base.rstrip("/")
    steps: list[Step] = []

    ready = wait_ready(base, wait_seconds)
    steps.append(Step("readyz becomes 200", ready, f"within {wait_seconds:.0f}s"))
    if not ready:
        return steps

    status, body = _call(f"{base}/healthz")
    steps.append(Step("healthz", status == 200, f"HTTP {status}"))

    status, body = _call(f"{base}/v1/model")
    info = json.loads(body) if status == 200 else {}
    steps.append(Step("model info", status == 200, f"HTTP {status} {info.get('name', '')}"))
    if expect_sha256:
        steps.append(
            Step(
                "serving the gated artifact",
                info.get("sha256") == expect_sha256,
                f"served {str(info.get('sha256'))[:12]}, expected {expect_sha256[:12]}",
            )
        )
    if expect_name:
        steps.append(Step("model name", info.get("name") == expect_name, str(info.get("name"))))
    if threshold is not None:
        steps.append(
            Step("threshold", info.get("threshold") == threshold, str(info.get("threshold")))
        )

    rows = payload_pool(20)
    status, body = _call(f"{base}/v1/predict", {"instances": rows})
    preds = json.loads(body).get("predictions", []) if status == 200 else []
    in_range = bool(preds) and all(0.0 <= p["failure_probability"] <= 1.0 for p in preds)
    steps.append(
        Step(
            "predict",
            status == 200 and len(preds) == len(rows) and in_range,
            f"HTTP {status}, {len(preds)} predictions",
        )
    )

    bad = dict(rows[0], runner_os="plan9")
    status, _ = _call(f"{base}/v1/predict", {"instances": [bad]})
    steps.append(Step("rejects invalid input", status == 422, f"HTTP {status} (want 422)"))

    status, body = _call(f"{base}/metrics")
    text = body.decode(errors="replace")
    steps.append(
        Step(
            "metrics exposed",
            status == 200 and "predictions_total" in text,
            f"HTTP {status}, {len(text)} bytes",
        )
    )
    return steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--expect-sha256")
    parser.add_argument("--expect-name")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--wait", type=float, default=60.0)
    args = parser.parse_args()
    steps = run_smoke(
        args.url,
        expect_sha256=args.expect_sha256,
        expect_name=args.expect_name,
        threshold=args.threshold,
        wait_seconds=args.wait,
    )
    for s in steps:
        print(f"{'PASS' if s.ok else 'FAIL'}  {s.name}: {s.detail}")
    return 0 if all(s.ok for s in steps) else 1


if __name__ == "__main__":
    sys.exit(main())
