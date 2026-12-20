"""Seeded synthetic GitHub-issues dataset: Month 5's running task (issue triage).

Each row is one GitHub issue with a ``title``, a ``body`` and a triage ``label`` from
``LABELS`` (bug, feature, docs, question), plus a ``priority`` (p0, p1, p2). The data is
generated from templates so it is reproducible offline, but it contains the traps real
issue data has:

* **exact and near-duplicates** inside the training split (re-filed issues, "+1 same here"
  copies, edited version numbers);
* a **contamination trap**: some test (and a few eval) issues are near-copies of training issues;
* **label noise**: about 6% of training labels are wrong (the true label is kept in the
  hidden ``_clean_label`` column so Day 99 can check your noise-finding; never train on it);
* **ambiguous phrasing** (bugs written as questions, feature requests that mention docs);
* **held-out templates**: some eval/test issues use phrasings never seen in training, so you
  can measure whether a fine-tune generalises or just memorised templates.

Usage::

    from labs.week_17.issues import load_issues
    splits = load_issues()           # {"train": df, "eval": df, "test": df}

    uv run python -m labs.week_17.issues --out labs/week_17/output/data   # write JSONL files
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LABELS = ["bug", "feature", "docs", "question"]
PRIORITIES = ["p0", "p1", "p2"]
REPOS = ["octo-cli", "octo-web", "octo-sdk-python", "octo-helm"]

COMPONENTS = [
    "CLI", "auth flow", "dashboard", "webhook handler", "Python SDK", "REST API", "search page",
    "export command", "config loader", "release workflow", "Docker image", "Helm chart",
    "rate limiter", "cache layer", "notifications service", "billing page",
]
ACTIONS = [
    "running `octo deploy`", "logging in with SSO", "uploading a file larger than 100 MB",
    "paginating past page 10", "calling `client.list_repos()`", "using an HTTP proxy",
    "running on Windows", "setting `retry=0`", "opening the settings page",
    "rotating an API token", "installing the chart with custom values", "exporting to CSV",
]
SEVERE_SYMPTOMS = [
    "it crashes with `{error}`", "all user data in the workspace is deleted",
    "memory grows until the pod is OOMKilled", "tokens are written to the log in plain text",
    "the service returns 500 for every request",
]
MILD_SYMPTOMS = [
    "the command hangs for about a minute before finishing", "the output is empty",
    "it returns 404 instead of 403", "timestamps are off by one hour",
    "the last item of the list is silently dropped", "the progress bar never reaches 100%",
    "the error message is misleading", "the page flickers when it loads",
]
ERRORS = [
    "TypeError: 'NoneType' object is not subscriptable", "panic: runtime error: index out of range",
    "KeyError: 'token'", "ECONNRESET", "SSL: CERTIFICATE_VERIFY_FAILED", "segmentation fault",
]
CAPABILITIES = [
    "export results as Parquet", "filter by label in the search page", "configure retries per endpoint",
    "use OIDC instead of long-lived tokens", "run on ARM64 runners", "set a custom user agent",
    "stream logs in real time", "pin a chart version", "batch webhook deliveries",
    "support dark mode", "accept a config file from stdin", "emit OpenTelemetry traces",
]
WORKAROUNDS = [
    "patch the package locally", "write a wrapper script", "run it in a container",
    "post-process the output with jq", "fork the chart",
]
DOC_PAGES = [
    "Getting started", "Authentication", "Configuration reference", "Helm values",
    "CLI reference", "Webhooks", "Troubleshooting", "Contributing guide",
]
TYPOS = [("recieve", "receive"), ("seperate", "separate"), ("enviroment", "environment"),
         ("occured", "occurred"), ("dependancy", "dependency")]
FLAGS = ["--token", "--org", "--insecure", "--region", "--output-dir"]
PLATFORMS = ["Python 3.13", "Windows Server 2025", "Alpine Linux", "Kubernetes 1.34", "an air-gapped network"]
GOALS = [
    "rotate credentials without downtime", "run the CLI in GitHub Actions", "page through all repos",
    "use the SDK behind a corporate proxy", "deploy the chart to multiple namespaces",
    "limit the API rate per user", "migrate settings from v1",
]
OSES = ["Ubuntu 24.04", "macOS 15", "Windows 11", "Debian 13"]
CONTEXT = [
    "We run {n} replicas behind a load balancer.", "Using the default configuration.",
    "It happens roughly 1 in {n} times.", "Tested on main as well, same result.",
    "Our team has {n} developers using this daily.", "Reported by @{user} in our internal chat.",
    "Request ID: {hexid}.", "We first noticed it on {weekday}.", "Running inside a {runtime} container.",
    "Thanks for the great project!", "Related to the discussion in #{n}.", "Workspace: {user}-sandbox.",
    "We pinned the version to v{vprev} for now.", "CPU usage looks normal.", "No proxy is involved.",
]
USERS = ["mona", "hubot", "octocat", "devops-dana", "sre-sam", "lee-k", "priya-r", "tom-b", "jules", "ana-m"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
RUNTIMES = ["Docker", "Podman", "containerd", "distroless"]
URGENT = ["This is blocking our release.", "Urgent: production is affected.", "This blocks our migration."]


@dataclass(frozen=True)
class Template:
    template_id: str
    label: str
    title: str
    body: str
    heldout: bool = False     # only used for eval/test: phrasing never seen in training
    ambiguous: bool = False   # surface cues point to a different label


TEMPLATES: list[Template] = [
    # --- bug -------------------------------------------------------------------------------
    Template("bug_crash", "bug", "{component} fails when {action}",
             "Steps to reproduce:\n1. Install v{v}\n2. Try {action}\n\nExpected: it works.\n"
             "Actual: {symptom}.\n\nEnvironment: {os}, v{v}"),
    Template("bug_error", "bug", "Error in {component} after upgrading to v{v}",
             "Since v{v}, {action} fails: {symptom}. This worked in v{vprev}. Logs attached."),
    Template("bug_regression", "bug", "Regression: {component} broken in v{v}",
             "After upgrading from v{vprev} to v{v}, {symptom} when {action}. Rolling back fixes it."),
    Template("bug_as_question", "bug", "Why does the {component} do this when {action}?",
             "Is this expected? When {action} on {os}, {symptom}. Docs say it should succeed.",
             ambiguous=True),
    Template("bug_heldout", "bug", "{component}: unexpected behaviour",
             "Hi team, whenever I try {action}, {symptom}. Minimal repro is in my fork. Version v{v} on {os}.",
             heldout=True),
    # --- feature ---------------------------------------------------------------------------
    Template("feat_add", "feature", "Add an option to {capability} in the {component}",
             "It would be great if the {component} could {capability}. Today I have to {workaround}."),
    Template("feat_request", "feature", "Feature request: {capability}",
             "Use case: our team wants to {capability}. Proposed API: a new option in the {component}. {urgent}"),
    Template("feat_docs_mention", "feature", "Allow the {component} to {capability}",
             "I read the {doc_page} docs and this is not possible yet. Please add a way to {capability}.",
             ambiguous=True),
    Template("feat_heldout", "feature", "Would love to {capability}",
             "Not a bug, just an idea: being able to {capability} in the {component} would save us a lot of time. "
             "Happy to send a PR.", heldout=True),
    # --- docs ------------------------------------------------------------------------------
    Template("docs_typo", "docs", "Typo in {doc_page} page",
             "In the {doc_page} page, \"{wrong}\" should be \"{right}\"."),
    Template("docs_outdated", "docs", "Docs: {doc_page} example is outdated",
             "The {component} example in {doc_page} still uses the `{flag}` flag, which was removed in v{v}."),
    Template("docs_missing", "docs", "Missing documentation for {component} settings",
             "The {doc_page} page does not explain how the {component} is configured. Please document the options."),
    Template("docs_heldout", "docs", "{doc_page} guide doesn't mention {component}",
             "Reading the {doc_page} guide, there is no section about the {component}. A short paragraph "
             "and an example would help newcomers.", heldout=True),
    # --- question --------------------------------------------------------------------------
    Template("q_howto", "question", "How do I {goal}?",
             "I'm trying to {goal} with the {component}. Is there a recommended way? {urgent}"),
    Template("q_compat", "question", "Is the {component} compatible with {platform}?",
             "We are evaluating the {component} for {platform}. Has anyone run it there?"),
    Template("q_error_mention", "question", "Question about {component} errors",
             "Our logs sometimes show `{error}` from the {component}, but everything works. "
             "Can we safely ignore it, or should we configure something?", ambiguous=True),
    Template("q_heldout", "question", "Best practice to {goal}?",
             "What's the recommended approach to {goal}? Looking for guidance before we roll this out.",
             heldout=True),
]


def _version(rng: random.Random) -> tuple[str, str]:
    major, minor = rng.randint(1, 4), rng.randint(0, 12)
    return f"{major}.{minor}.{rng.randint(0, 9)}", f"{major}.{max(minor - 1, 0)}.{rng.randint(0, 9)}"


def _render(t: Template, rng: random.Random) -> dict:
    v, vprev = _version(rng)
    severe = t.label == "bug" and rng.random() < 0.3
    symptom = rng.choice(SEVERE_SYMPTOMS if severe else MILD_SYMPTOMS)
    capability = rng.choice(CAPABILITIES)
    wrong, right = rng.choice(TYPOS)
    urgent = rng.choice(URGENT) if rng.random() < 0.25 else ""
    slots = {
        "component": rng.choice(COMPONENTS), "action": rng.choice(ACTIONS),
        "symptom": symptom.replace("{error}", rng.choice(ERRORS)), "error": rng.choice(ERRORS),
        "capability": capability,
        "workaround": rng.choice(WORKAROUNDS), "doc_page": rng.choice(DOC_PAGES), "wrong": wrong,
        "right": right, "flag": rng.choice(FLAGS), "platform": rng.choice(PLATFORMS),
        "goal": rng.choice(GOALS), "os": rng.choice(OSES), "v": v, "vprev": vprev, "urgent": urgent,
    }
    extra = " ".join(
        rng.choice(CONTEXT).format(n=rng.randint(2, 400), user=rng.choice(USERS),
                                   hexid=f"{rng.getrandbits(32):08x}", weekday=rng.choice(WEEKDAYS),
                                   runtime=rng.choice(RUNTIMES), vprev=vprev)
        for _ in range(rng.randint(1, 3))
    )
    title = t.title.format(**slots)
    body = (t.body.format(**slots).strip() + "\n\n" + extra).strip()
    if severe:
        priority = "p0"
    elif t.label == "bug" or urgent:
        priority = "p1"
    else:
        priority = "p2"
    return {"title": title, "body": body, "label": t.label, "priority": priority,
            "template_id": t.template_id, "heldout_template": t.heldout, "ambiguous": t.ambiguous}


def near_duplicate(row: dict, rng: random.Random) -> dict:
    """Return a lightly edited copy of an issue: the kind of re-filed issue dedup must catch."""
    title, body = row["title"], row["body"]
    edit = rng.randrange(4)
    if edit == 0:
        body = body + f"\n\n+1, same here on {rng.choice(OSES)}."
    elif edit == 1:
        title = title.lower().rstrip("?.!") + "!!"
    elif edit == 2:
        bumped = re.sub(r"v(\d+)\.(\d+)\.(\d+)", lambda m: f"v{m[1]}.{m[2]}.{int(m[3]) + 1}", body, count=1)
        body = bumped if bumped != body else body + " (edited)"
    else:
        body = "Re-filing because the old issue was closed. " + body
    return {**row, "title": title, "body": body}


def generate(seed: int = 17, n_train: int = 800, n_eval: int = 160, n_test: int = 240,
             noise_rate: float = 0.06) -> dict[str, pd.DataFrame]:
    """Generate the three splits. Deterministic for a given seed."""
    rng = random.Random(seed)
    train_templates = [t for t in TEMPLATES if not t.heldout]
    all_templates = TEMPLATES
    label_weights = {"bug": 0.40, "feature": 0.25, "docs": 0.15, "question": 0.20}

    def sample(templates: list[Template], n: int) -> list[dict]:
        out = []
        for _ in range(n):
            label = rng.choices(LABELS, weights=[label_weights[x] for x in LABELS])[0]
            t = rng.choice([x for x in templates if x.label == label])
            out.append(_render(t, rng))
        return out

    # Training split: fresh issues, then ~8% near-duplicates and ~3% exact duplicates of them.
    n_dups, n_exact = int(n_train * 0.08), int(n_train * 0.03)
    base = sample(train_templates, n_train - n_dups - n_exact)
    for i, r in enumerate(base):
        r["dup_of"] = None
        r["source_id"] = i          # duplicates share their original's source_id
    dups = []
    for _ in range(n_dups):
        i = rng.randrange(len(base))
        dups.append({**near_duplicate(base[i], rng), "dup_of": i})
    for _ in range(n_exact):
        i = rng.randrange(len(base))
        dups.append({**base[i], "dup_of": i})
    train = base + dups
    rng.shuffle(train)

    # Label noise on training only. The truth stays in _clean_label (hidden answer key).
    for r in train:
        r["_clean_label"] = r["label"]
        if rng.random() < noise_rate:
            r["label"] = rng.choice([x for x in LABELS if x != r["label"]])

    def held(n: int, n_leak: int) -> list[dict]:
        rows = sample(all_templates, n - n_leak)
        for r in rows:
            r["contaminated"] = False
        for _ in range(n_leak):
            src = rng.choice(base)
            leak = near_duplicate(src, rng) if rng.random() < 0.7 else dict(src)
            leak.pop("dup_of", None)
            leak.pop("source_id", None)
            rows.append({**leak, "label": src["_clean_label"] if "_clean_label" in src else src["label"],
                         "contaminated": True})
        rng.shuffle(rows)
        return rows

    eval_rows = held(n_eval, n_leak=4)
    test_rows = held(n_test, n_leak=16)

    out = {}
    for name, rows in (("train", train), ("eval", eval_rows), ("test", test_rows)):
        df = pd.DataFrame(rows)
        df.insert(0, "issue_id", [f"{name}-{i:04d}" for i in range(len(df))])
        df.insert(1, "repo", [REPOS[rng.randrange(len(REPOS))] for _ in range(len(df))])
        for col in ("dup_of", "_clean_label", "contaminated"):
            if col in df.columns and name != "train" and col != "contaminated":
                df = df.drop(columns=col)
        out[name] = df.reset_index(drop=True)
    return out


_CACHE: dict[tuple, dict[str, pd.DataFrame]] = {}


def load_issues(seed: int = 17) -> dict[str, pd.DataFrame]:
    """Return {"train", "eval", "test"} DataFrames (copies; cached in memory)."""
    if seed not in _CACHE:
        _CACHE[seed] = generate(seed=seed)
    return {k: v.copy() for k, v in _CACHE[seed].items()}


def write_jsonl(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec, default=str) + "\n")
    return path


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("labs/week_17/output/data"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    for name, df in generate(seed=args.seed).items():
        path = write_jsonl(df, args.out / f"{name}.jsonl")
        print(f"wrote {len(df):4d} rows -> {path}")


if __name__ == "__main__":
    main()
