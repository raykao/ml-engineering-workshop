import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from labs.week_21.llamacpp import free_port
from labs.week_24 import post_deploy_gate as pdg


def test_percentile_nearest_rank():
    xs = list(range(1, 101))
    assert pdg.percentile(xs, 50) == 50
    assert pdg.percentile(xs, 95) == 95
    assert pdg.percentile([7.0], 95) == 7.0


def test_serving_report_counts_errors_and_invalid():
    rep = pdg.serving_report(["bug", "docs"], ["bug", None], [0.1, 0.3], errors=1)["serving"]
    assert rep["accuracy"] == 0.5 and rep["format_compliance"] == 0.5
    assert rep["error_rate"] == 0.5 and rep["p95_latency_ms"] == pytest.approx(300)


def fake_server(answer_for):
    """A stand-in OpenAI-compatible endpoint that answers from the issue title."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = answer_for(body["messages"][-1]["content"])
            out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", free_port()), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope="module")
def truth():
    sets = pdg.load_test_sets()
    return {f"Title: {r['title']}\nBody: {r['body']}": r["label"] for rows in sets.values()
            for r in rows}  # fmt: skip


@pytest.mark.parametrize(("name", "expected_exit"), [("oracle", 0), ("chatty", 1)])
def test_cli_passes_good_model_and_fails_chatty_one(truth, output_dir, name, expected_exit):
    answer = (lambda m: truth[m]) if name == "oracle" else (lambda m: f"I think: {truth[m]}")
    server = fake_server(answer)
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        code = pdg.main(["--base-url", base, "--json", str(output_dir / "g.json")])
    finally:
        server.shutdown()
    result = json.loads((output_dir / "g.json").read_text())
    assert code == expected_exit and result["passed"] is (expected_exit == 0)
    assert result["serving"]["n"] == 80
