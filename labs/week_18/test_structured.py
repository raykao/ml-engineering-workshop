import numpy as np
import pytest
import torch

from labs.week_18.structured import choose, parse_tool_calls, parse_triage_json

TOOLS = {"add_labels": {"type": "function", "function": {"name": "add_labels", "parameters": {
    "type": "object", "required": ["issue_number", "labels"],
    "properties": {"issue_number": {"type": "integer"}, "labels": {"type": "array"}}}}}}


@pytest.mark.parametrize(("text", "status"), [
    ('{"label": "bug", "priority": "p1"}', "ok"),
    ('Sure! {"label": "docs", "priority": "p2"} hope that helps', "ok"),
    ('{"label": "bug", "priority": "urgent"}', "schema_error"),
    ('{"label": "bug", "priority": "p1", "team": "web"}', "schema_error"),
    ('{"label": "bug", "priority": "p1"', "invalid_json"),
    ("bug", "invalid_json"),
])
def test_parse_triage_json(text, status):
    obj, got = parse_triage_json(text)
    assert got == status
    assert (obj is not None) == (status == "ok")


def test_parse_tool_calls_validates_arguments():
    good = '<tool_call>\n{"name": "add_labels", "arguments": {"issue_number": 42, "labels": ["bug"]}}\n</tool_call>'
    assert parse_tool_calls(good, TOOLS) == [
        {"name": "add_labels", "arguments": {"issue_number": 42, "labels": ["bug"]}, "errors": []}]
    bad = ('<tool_call>{"name": "add_labels", "arguments": {"issue_number": "42"}}</tool_call>'
           '<tool_call>{"name": "close_issue", "arguments": {}}</tool_call><tool_call>{oops}</tool_call>')
    errors = [c["errors"] for c in parse_tool_calls(bad, TOOLS)]
    assert errors == [["missing argument 'labels'", "argument 'issue_number' should be integer"],
                      ["unknown tool 'close_issue'"], ["invalid JSON"]]
    assert parse_tool_calls("no calls here", TOOLS) == []


def test_choose_matches_next_token_argmax_for_single_token_options():
    transformers = pytest.importorskip("transformers")
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    try:
        tok = transformers.AutoTokenizer.from_pretrained(name)
        model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    except OSError:
        pytest.skip("SmolLM2-135M-Instruct not available offline")
    prefix = 'Classify: "The app crashes on start". Answer as JSON. {"label": "'
    options = ["bug", "feature", "docs", "question"]
    best, scores = choose(tok, model, prefix, options)
    ids = [tok(o, add_special_tokens=False)["input_ids"][0] for o in options]
    with torch.no_grad():
        logits = model(**tok(prefix, return_tensors="pt")).logits[0, -1]
    expected = torch.log_softmax(logits.float(), -1)[ids].numpy()
    np.testing.assert_allclose(scores, expected, atol=1e-4)
    assert best == options[int(expected.argmax())]
    _, pri = choose(tok, model, prefix + 'bug", "priority": "', ["p0", "p1", "p2"])
    assert pri.shape == (3,) and np.all(pri < 0)
