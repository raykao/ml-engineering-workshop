"""Issue-triage bot for the Week 18 project: suggest or apply a label and priority to a GitHub issue.

Two subcommands:

    # Train the shipped model on the clean training split and save it as one joblib file.
    uv run python labs/week_18/triage_bot.py export --kind tfidf --out labs/week_18/output/triage-bot

    # Triage one issue. The title and body come from environment variables, never from the
    # command line, so a GitHub Actions workflow can pass untrusted issue text safely.
    ISSUE_NUMBER=7 ISSUE_TITLE="Crash on start" ISSUE_BODY="..." \
        uv run python labs/week_18/triage_bot.py triage --model-dir labs/week_18/output/triage-bot

``triage`` prints the result and the ``gh`` commands it would run; add ``--apply`` to run them.
High-confidence predictions are applied as labels; low-confidence ones become a comment that asks
a maintainer to confirm.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

BOT_FILE = "bot.joblib"


def issue_text(title: str, body: str) -> str:
    return f"Title: {title}\n\n{body}"


def train_bot(titles: list[str], bodies: list[str], labels: list[str], priorities: list[str],
              kind: str = "tfidf", threshold: float = 0.5) -> dict:
    """Fit one classifier for the label and one for the priority."""
    rows = [{"title": t, "body": b} for t, b in zip(titles, bodies, strict=True)]
    if kind == "tfidf":
        def make():
            return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                 LogisticRegression(max_iter=2000))
        x = [issue_text(r["title"], r["body"]) for r in rows]
    elif kind == "probe":
        def make():
            return LogisticRegression(max_iter=2000)
        x = _probe_features(rows)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return {"kind": kind, "threshold": threshold,
            "label": make().fit(x, labels), "priority": make().fit(x, priorities)}


_BASE = {}


def _probe_features(rows: list[dict]) -> np.ndarray:
    from labs.week_17.triage import build_prompts, load_model
    from labs.week_18.structured import last_token_features

    if not _BASE:
        _BASE["tok"], _BASE["model"] = load_model()
    tok, model = _BASE["tok"], _BASE["model"]
    return last_token_features(tok, model, build_prompts(tok, rows))


def save_bot(bot: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bot, out / BOT_FILE)
    return out / BOT_FILE


def load_bot(model_dir: str | Path) -> dict:
    return joblib.load(Path(model_dir) / BOT_FILE)


def triage(bot: dict, title: str, body: str) -> dict:
    """Label, priority and the probability of each."""
    if bot["kind"] == "tfidf":
        x = [issue_text(title, body)]
    else:
        x = _probe_features([{"title": title, "body": body}])
    out = {}
    for field in ("label", "priority"):
        probs = bot[field].predict_proba(x)[0]
        k = int(probs.argmax())
        out[field], out[f"{field}_confidence"] = str(bot[field].classes_[k]), round(float(probs[k]), 3)
    return out


def coverage_table(confidences, correct, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """For each threshold: share of issues auto-labelled, and accuracy on just those issues."""
    conf, ok = np.asarray(confidences), np.asarray(correct, dtype=bool)
    rows = []
    for t in thresholds:
        auto = conf >= t
        rows.append({"threshold": t, "coverage": round(float(auto.mean()), 3),
                     "auto_accuracy": round(float(ok[auto].mean()), 3) if auto.any() else None})
    return rows


def gh_commands(issue_number: int, result: dict, threshold: float) -> list[list[str]]:
    """Apply labels when the bot is confident about the label; otherwise ask a human."""
    if result["label_confidence"] >= threshold:
        return [["gh", "issue", "edit", str(issue_number),
                 "--add-label", result["label"], "--add-label", result["priority"]]]
    body = (f"Triage bot suggestion (low confidence, please confirm): label `{result['label']}` "
            f"({result['label_confidence']:.0%}), priority `{result['priority']}` "
            f"({result['priority_confidence']:.0%}).")
    return [["gh", "issue", "comment", str(issue_number), "--body", body],
            ["gh", "issue", "edit", str(issue_number), "--add-label", "needs-triage"]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export", help="train the shipped model and save it")
    exp.add_argument("--kind", choices=["tfidf", "probe"], default="tfidf")
    exp.add_argument("--threshold", type=float, default=0.5)
    exp.add_argument("--out", default=str(Path(__file__).resolve().parent / "output" / "triage-bot"))
    tri = sub.add_parser("triage", help="triage the issue in ISSUE_NUMBER / ISSUE_TITLE / ISSUE_BODY")
    tri.add_argument("--model-dir", required=True)
    tri.add_argument("--apply", action="store_true", help="run the gh commands (default: print)")
    args = parser.parse_args(argv)

    if args.cmd == "export":
        from labs.week_17.dataprep import load_clean_splits

        train = load_clean_splits()["train"]
        bot = train_bot(list(train["title"]), list(train["body"]), list(train["label"]),
                        list(train["priority"]), kind=args.kind, threshold=args.threshold)
        print(f"saved {args.kind} bot to {save_bot(bot, args.out)}")
        # Pick the threshold on the eval split (never on test): coverage vs accuracy when automated
        ev = load_clean_splits()["eval"]
        preds = [triage(bot, t, b) for t, b in zip(ev["title"], ev["body"], strict=True)]
        correct = [p["label"] == y for p, y in zip(preds, ev["label"], strict=True)]
        for row in coverage_table([p["label_confidence"] for p in preds], correct):
            print(f"threshold {row['threshold']:.1f}: auto-label {row['coverage']:.0%} of eval issues, "
                  f"accuracy on those {row['auto_accuracy']}")
        return

    bot = load_bot(args.model_dir)
    number = int(os.environ["ISSUE_NUMBER"])
    result = triage(bot, os.environ.get("ISSUE_TITLE", ""), os.environ.get("ISSUE_BODY", ""))
    commands = gh_commands(number, result, bot["threshold"])
    print(json.dumps({"issue": number, **result, "applied": args.apply}))
    for cmd in commands:
        print(("running: " if args.apply else "dry run: ") + shlex.join(cmd))
        if args.apply:
            subprocess.run(cmd, check=True)   # list form: issue text is never parsed by a shell


if __name__ == "__main__":
    main()
