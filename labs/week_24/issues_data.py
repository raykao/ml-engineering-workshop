"""Capstone data: a synthetic training set, two hand-written test sets, a keyword baseline.

The training set is *generated* from templates (deterministic for a seed), so you can make as
much as you like and it carries no licence or privacy risk. The test sets are *hand-written*
(labs/week_21/data/issue_triage_eval.jsonl and labs/week_24/data/issue_triage_test_b.jsonl) and
never trained on. The gap between the two distributions is deliberate: it is the gap between
your training data and real users, and the test set is what tells you how big it is.

Substitute your Month 5 dataset if you built one; keep the hand-written test sets.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

from labs.week_21.llm_evals import LABELS, load_jsonl

HERE = Path(__file__).resolve().parent
TEST_A = HERE.parent / "week_21" / "data" / "issue_triage_eval.jsonl"
TEST_B = HERE / "data" / "issue_triage_test_b.jsonl"

COMPONENTS = [
    "CLI", "web UI", "REST API", "scheduler", "importer", "export job", "auth service",
    "search page", "notification service", "billing page", "admin console", "mobile app",
    "SDK", "sync worker", "backup tool", "plugin loader", "metrics exporter", "editor",
    "file uploader", "report builder", "webhook dispatcher", "operator", "installer",
]  # fmt: skip
VERSIONS = ["v1.8", "v2.0.3", "v2.4", "v3.1.0", "v4.2", "5.0-rc1", "6.3.2", "the latest release"]
ENVS = [
    "Ubuntu 24.04", "macOS 15", "Windows 11", "Alpine in Docker", "a Kubernetes pod",
    "Firefox 140", "Chrome 139", "Python 3.12", "Node 24", "an ARM64 runner",
]  # fmt: skip

BUG_SYMPTOMS = [
    ("{c} crashes when {trigger}", "The {c} exits with {error} every time {trigger}."),
    ("{c} hangs after {trigger}", "After {trigger} the {c} stops responding and has to be killed."),
    ("{error} in the {c} on {env}", "Since {ver} the {c} fails with {error} on {env}."),
    ("{c} shows the wrong {thing}", "The {c} displays an incorrect {thing}. Expected {a}, got {b}."),
    ("{c} silently drops {items}", "Some {items} disappear without any error when {trigger}."),
    ("Regression in {ver}: {c} ignores {setting}", "The {setting} setting has no effect anymore since {ver}. It worked before."),
    ("{c} leaks memory during {activity}", "Memory climbs steadily during {activity} until the process is OOM killed."),
    ("Duplicate {items} created by the {c}", "When {trigger}, the {c} creates every entry twice."),
    ("{c} returns 500 for {items} with unicode names", "Any request involving {items} with non-ASCII characters fails with an internal server error."),
    ("Race condition in the {c} when {trigger}", "Two concurrent requests corrupt the state when {trigger}. Reproducible with a simple script."),
]  # fmt: skip
FEATURE_ASKS = [
    ("Add {capability} to the {c}", "It would be useful if the {c} supported {capability}. Today we work around it manually."),
    ("Support {capability}", "Please consider adding {capability}. Several teams on our side have asked for it."),
    ("Feature: {capability} for {items}", "We would like {capability} for {items} so we can {goal}."),
    ("Allow configuring {setting} per project", "Right now {setting} is global. Making it per project would let us {goal}."),
    ("Proposal: {capability}", "A built-in way to get {capability} would let users {goal} without extra scripts."),
    ("Integration with {tool}", "An official {tool} integration would let us {goal}."),
    ("Option to {goal} from the {c}", "Could you add an option in the {c} to {goal}? It would save a lot of time."),
    ("Expose {thing} through the API", "We want to read the {thing} programmatically, so an API field for it would help."),
]  # fmt: skip
QUESTION_ASKS = [
    ("How do I {task}?", "I am trying to {task} but could not work out the right steps. Any pointers?"),
    ("Is it possible to {task}?", "We are evaluating the project and need to {task}. Is that supported?"),
    ("What is the recommended way to {task}?", "What is the best practice to {task} in production?"),
    ("Does the {c} support {capability}?", "Before we adopt it: does the {c} support {capability}, or is that planned?"),
    ("Why does the {c} need {requirement}?", "Just curious why the {c} requires {requirement}. What is it used for?"),
    ("Which {setting} value should I use for {env}?", "We run on {env}. What value of {setting} do you suggest?"),
    ("Can someone explain how {thing} is calculated?", "I am not sure how the {thing} is computed. Where does the number come from?"),
    ("Where can I find {artifact}?", "I am looking for {artifact} for {ver}. Where is it published?"),
]  # fmt: skip
DOCS_ASKS = [
    ("Docs for {c} are missing the {setting} option", "The {setting} option exists but the {c} documentation never mentions it."),
    ("Typo on the {page} page", "The {page} page says '{typo}' where it should say '{fixed}'."),
    ("Outdated example in the {page} guide", "The example on the {page} page uses syntax removed in {ver}. Please update the documentation."),
    ("Broken link on the {page} page", "The link to {artifact} on the {page} page returns 404."),
    ("Document how to {task}", "There is no documentation explaining how to {task}. A short guide would help."),
    ("The {page} page contradicts the {c} behaviour", "The documentation claims the {setting} default is {a}, but it is actually {b}."),
    ("Missing section on {thing} in the docs", "The documentation does not explain the {thing}. Please add a section to the {page} page."),
    ("Images on the {page} page do not load", "All screenshots on the {page} documentation page show a broken image icon."),
]  # fmt: skip
FILL = {
    "trigger": ["a request times out", "the network drops", "two users edit the same record",
                "a large file is imported", "the token expires", "the cache is cleared",
                "the job is cancelled", "the config file is empty"],
    "error": ["a KeyError", "an IndexError", "SIGSEGV", "a 502 Bad Gateway", "a deadlock",
              "'connection reset by peer'", "an assertion failure", "a stack overflow"],
    "thing": ["timestamp", "row count", "percentage", "currency symbol", "user name", "status badge",
              "quota usage", "build duration"],
    "items": ["attachments", "comments", "labels", "tags", "records", "events", "artifacts", "rows"],
    "setting": ["timeout", "retention period", "log level", "max workers", "proxy URL",
                "batch size", "region", "default branch"],
    "activity": ["long imports", "streaming uploads", "nightly syncs", "bulk edits"],
    "capability": ["dark mode", "bulk editing", "two-factor authentication", "CSV import",
                   "OpenTelemetry tracing", "webhooks", "custom fields", "role-based access",
                   "scheduled exports", "an offline mode", "audit logging", "IPv6"],
    "goal": ["automate releases", "save time on reviews", "meet compliance rules",
             "reduce manual steps", "share results with other teams", "monitor usage"],
    "tool": ["Slack", "Jira", "PagerDuty", "Grafana", "Microsoft Teams", "Datadog", "Vault"],
    "task": ["run it behind a reverse proxy", "upgrade without downtime", "restore from a backup",
             "rotate the signing key", "use it with SSO", "limit memory usage",
             "run it on Kubernetes", "migrate data from another tool"],
    "requirement": ["write access to the home directory", "a Redis instance", "root privileges",
                    "an internet connection at startup"],
    "artifact": ["the release notes", "the checksums", "the container images", "the API schema"],
    "page": ["installation", "quickstart", "configuration", "FAQ", "API reference",
             "troubleshooting", "upgrade", "security"],
    "typo": ["recieve", "seperate", "occured", "enviroment", "dependancy"],
}  # fmt: skip
# Expected/actual values must come from the same pair: drawing them independently once produced
# "Expected 100, got local time". Read a sample of generated rows every time you change this.
VALUE_PAIRS = [("30", "60"), ("true", "false"), ("100", "10"), ("enabled", "disabled"),
               ("UTC", "local time"), ("12", "21"), ("3", "0")]  # fmt: skip
_FIXED = {
    "recieve": "receive",
    "seperate": "separate",
    "occured": "occurred",
    "enviroment": "environment",
    "dependancy": "dependency",
}
TEMPLATES = {
    "bug": BUG_SYMPTOMS,
    "feature": FEATURE_ASKS,
    "question": QUESTION_ASKS,
    "docs": DOCS_ASKS,
}
_SLOT = re.compile(r"\{(\w+)\}")


def _fill(text: str, slots: dict[str, str]) -> str:
    return _SLOT.sub(lambda m: slots[m.group(1)], text)


def generate_issues(n_per_label: int, seed: int) -> list[dict]:
    """Balanced, shuffled, de-duplicated synthetic issues. Same seed, same rows."""
    rng = random.Random(seed)
    rows, seen = [], set()
    for label in LABELS:
        made = 0
        while made < n_per_label:
            title_t, body_t = rng.choice(TEMPLATES[label])
            slots = {k: rng.choice(v) for k, v in FILL.items()}
            slots.update(c=rng.choice(COMPONENTS), ver=rng.choice(VERSIONS), env=rng.choice(ENVS))
            slots["fixed"] = _FIXED[slots["typo"]]
            slots["a"], slots["b"] = rng.choice(VALUE_PAIRS)
            title, body = _fill(title_t, slots), _fill(body_t, slots)
            if label == "bug" and rng.random() < 0.4:
                body += f" Seen on {slots['env']} with {slots['ver']}."
            title = title[0].upper() + title[1:]
            if (title, body) in seen:
                continue
            seen.add((title, body))
            rows.append({"title": title, "body": body, "label": label})
            made += 1
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"syn-{seed}-{i}"
    return rows


def load_test_sets() -> dict[str, list[dict]]:
    return {"test_a": load_jsonl(TEST_A), "test_b": load_jsonl(TEST_B)}


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def max_overlap(row: dict, others: list[dict], n: int = 4) -> float:
    """Largest fraction of ``row``'s word n-grams found in any single row of ``others``."""
    mine = _ngrams(row["title"] + " " + row["body"], n)
    if not mine:
        return 0.0
    return max(
        (len(mine & _ngrams(o["title"] + " " + o["body"], n)) / len(mine) for o in others),
        default=0.0,
    )


def decontaminate(
    train: list[dict], tests: list[dict], n: int = 4, threshold: float = 0.5
) -> tuple[list[dict], list[dict]]:
    """Drop training rows that share more than ``threshold`` of their n-grams with a test row."""
    keep, dropped = [], []
    for r in train:
        (dropped if max_overlap(r, tests, n) > threshold else keep).append(r)
    return keep, dropped


KEYWORDS = {
    "docs": ["docs", "documentation", "readme", "typo", "tutorial", "guide"],
    "question": ["how", "what", "why", "which", "where", "can i", "is it", "is there"],
    "feature": ["add", "support", "allow", "feature", "request", "would like"],
    "bug": ["bug", "crash", "crashes", "error", "fails", "exception", "broken", "wrong"],
}


def keyword_baseline(title: str, body: str) -> str:
    """The rule-based system the LLM must beat: score keyword hits, title counts double.

    The keyword lists come from the label definitions alone, written *before* reading either
    test set. (Tuning them while looking at the test set is training on the test set.)

    Ties are broken in LABELS order of a fixed priority (docs > question > feature > bug),
    and no hits at all means "bug", the majority class of a typical tracker.
    """
    t, b = title.lower(), body.lower()
    scores = Counter()
    for label, words in KEYWORDS.items():
        for w in words:
            pat = r"\b" + re.escape(w) + r"\b"
            scores[label] += 2 * len(re.findall(pat, t)) + len(re.findall(pat, b))
    if not scores or max(scores.values()) == 0:
        return "bug"
    best = max(scores.values())
    return next(label for label in ("docs", "question", "feature", "bug") if scores[label] == best)
