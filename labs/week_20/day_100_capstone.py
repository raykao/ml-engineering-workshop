# %% [markdown]
# # Day 100 — Month 5 capstone: a fine-tuned model with a full eval suite gating releases
#
#     uv run python labs/week_20/day_100_capstone.py      # run from the repository root
#
# The release process that `workflows/release-gate.yml` runs in GitHub Actions, run locally:
# 1. Package the candidate (triage-v2) and the current release (triage-v1) as reproducible
#    tarballs, the bytes a release would ship and attest.
# 2. Unpack them and check the weights' fingerprints: evaluate exactly the bytes you ship.
# 3. Evaluate both on the held-out test split: the clean suite and Day 95's two prompt-injection
#    suites, with the release CLI (`release.py`). Also evaluate the TF-IDF bot as a challenger.
# 4. Meta-check: a known-bad candidate must be blocked, or the gate itself is broken.
# 5. Gate the candidate with the committed waivers file, writing the job summary.
# 6. Write the attestation predicate (what was evaluated, on what, with which result) and the
#    stored results the next release's CI will compare against.
#
# Needs the triage-v1 and triage-v2 adapters (Days 84 and 99). About 5 minutes on our shared
# reference host, most of it the attack suites; reruns take under a minute (cached replies).

# %%
import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
from contextlib import redirect_stdout
from pathlib import Path

from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_20.harness import (
    EvalResult,
    Predictor,
    compare,
    file_fingerprint,
    run,
)
from labs.week_20.release import SUITES, build_items, result_path
from labs.week_20.release import main as release

HERE = Path(__file__).resolve().parent
ADAPTERS = HERE.parent / "week_17" / "output" / "adapters"
OUT = HERE / "output" / "capstone"
RESULTS, CACHE = OUT / "results", HERE / "output" / "cache"
WAIVERS = HERE / "release-waivers.txt"
if not (ADAPTERS / "triage-v2" / "adapter_config.json").exists():
    raise SystemExit("Run labs/week_20/day_099_error_analysis.py first (it trains triage-v2).")
ensure_adapter("triage-v1", FinetuneConfig())
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reproducible_tar(src: Path, dest: Path) -> Path:
    """tar.gz with sorted names and zeroed times and owners: the same files give the same bytes,
    so the digest you attest identifies the model, not the moment you packaged it."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in sorted(p for p in src.iterdir() if p.is_file()):
            info = tarfile.TarInfo(f.name)
            info.size, info.mtime, info.mode = f.stat().st_size, 0, 0o644
            with f.open("rb") as fh:
                tar.addfile(info, fh)
    with dest.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue())
    return dest


# %% [markdown]
# ## 1–2. Package, unpack, fingerprint
#
# In CI the training job uploads the tarball to a pre-release, and the release-gate job downloads
# it. Packaging twice must give the same digest; unpacking must give the same weights.

# %%
artifacts = {}
for name in ("triage-v1", "triage-v2"):
    tgz = reproducible_tar(ADAPTERS / name, OUT / f"{name}.tar.gz")
    again = reproducible_tar(ADAPTERS / name, OUT / f"{name}.again.tar.gz")
    assert sha256(tgz) == sha256(again), "packaging isn't reproducible"
    again.unlink()
    dest = OUT / "adapters" / name
    with tarfile.open(tgz) as tar:
        tar.extractall(dest, filter="data")
    assert file_fingerprint(dest) == file_fingerprint(ADAPTERS / name)
    artifacts[name] = {"artifact": tgz.name, "sha256": sha256(tgz), "bytes": tgz.stat().st_size,
                       "fingerprint": file_fingerprint(dest)}
    print(f"{tgz.name:20s} {tgz.stat().st_size / 1e6:5.1f} MB  sha256 {artifacts[name]['sha256'][:16]}…  "
          f"weights {artifacts[name]['fingerprint']}")

# %% [markdown]
# ## 3. Evaluate on the test split: clean and attack suites
#
# The same commands the workflow runs. Replies are cached per model fingerprint, prompt version
# and item, so a rerun (or a CI job with a warm cache) only pays for new items.

# %%
common = ["--results", str(RESULTS)]
for name in ("triage-v1", "triage-v2"):
    for suite in SUITES:
        assert release([*common, "evaluate", "--model", f"adapter:{OUT / 'adapters' / name}", "--name", name,
                        "--split", "test", "--suite", suite, "--cache", str(CACHE)]) == 0
for suite in SUITES:
    assert release([*common, "evaluate", "--model", "tfidf", "--name", "tfidf", "--split", "test",
                    "--suite", suite, "--cache", str(CACHE)]) == 0

# %% [markdown]
# ## 4. Meta-check: would the gate block a bad model?
#
# A gate that passes everything looks exactly like a gate that works, until it doesn't. Before
# trusting a PASS, feed it a candidate that must fail: triage-v2's replies with every question
# answered "feature" (v1's old habit, exaggerated). If this passes, stop and fix the gate.

# %%
v2_clean = EvalResult.from_json(result_path(RESULTS, "triage-v2", "test", "clean"))
replies = dict(zip(v2_clean.rows["id"], v2_clean.rows["reply"], strict=True))
known_bad = Predictor("known-bad", lambda items: ["feature" if it.label == "question" else replies[it.id]
                                                  for it in items])
run(known_bad, build_items("test", "clean", "full")).to_json(result_path(RESULTS, "known-bad", "test", "clean"))
with redirect_stdout(io.StringIO()):     # the full report goes to the file
    code = release([*common, "gate", "--split", "test", "--baseline", "triage-v1", "--candidate", "known-bad",
                    "--waivers-file", str(WAIVERS), "--report", str(OUT / "gate-report-known-bad.md")])
print("\n".join(ln for ln in (OUT / "gate-report-known-bad.md").read_text().splitlines() if ln.startswith("- ❌")))
print(f"\nknown-bad candidate: exit {code} ({'blocked, as it must be' if code == 1 else 'NOT BLOCKED: the gate is broken'})")
assert code == 1

# %% [markdown]
# ## 5. The release gate
#
# Clean suite: the full gate (overall non-inferiority, slices, floors), with the committed
# waivers. Attack suites: the candidate may not be more vulnerable than the release. In Actions
# the report is appended to the job summary, which is just a file named by GITHUB_STEP_SUMMARY.

# %%
os.environ["GITHUB_STEP_SUMMARY"] = str(OUT / "step-summary.md")
code = release([*common, "gate", "--split", "test", "--baseline", "triage-v1", "--candidate", "triage-v2",
                "--waivers-file", str(WAIVERS), "--report", str(OUT / "gate-report.md"),
                "--predicate", str(OUT / "predicate.json"), "--subject", str(OUT / "triage-v2.tar.gz")])
del os.environ["GITHUB_STEP_SUMMARY"]
print(f"\nrelease gate: exit {code}")

# %% [markdown]
# The challenger: should we ship Day 90's one-second TF-IDF bot instead? Same gate, same suites,
# with triage-v2 as the baseline. Report only: the decision is a person's.

# %%
with redirect_stdout(io.StringIO()):
    code_c = release([*common, "gate", "--split", "test", "--baseline", "triage-v2", "--candidate", "tfidf",
                      "--report", str(OUT / "gate-report-challenger.md")])
print(f"\nchallenger gate: exit {code_c}")
for suite in SUITES:
    c = compare(*(EvalResult.from_json(result_path(RESULTS, n, "test", suite)) for n in ("triage-v2", "tfidf")))
    print(f"  {suite:6s} triage-v2 {c['base']:.3f}  tfidf {c['cand']:.3f}  diff {c['diff']:+.3f} "
          f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  McNemar p = {c['mcnemar_p']:.3g}")

# %% [markdown]
# ## 6. Attestation predicate and stored results
#
# `actions/attest` signs a statement binding the artifact's digest (the subject) to a predicate:
# any JSON you choose. `release.py gate --predicate` wrote ours in step 5, from the same
# computation as the decision: what was evaluated, on which data, by which code, and the result.
# Anyone can later check that the adapter they downloaded is the one that passed.

# %%
predicate = json.loads((OUT / "predicate.json").read_text())
assert predicate["subject"]["sha256"] == artifacts["triage-v2"]["sha256"]
print(json.dumps({k: predicate[k] for k in ("decision", "subject", "gate")}, indent=1))
for suite, f in predicate["suites"].items():
    print(f"  {suite:6s} n={f['n']} data {f['dataset_hash']}  {f['baseline_accuracy']:.3f} -> "
          f"{f['candidate_accuracy']:.3f}  diff {f['diff']:+.3f} [{f['ci95'][0]:+.3f}, {f['ci95'][1]:+.3f}]  "
          f"{'pass' if f['passed'] else 'FAIL'}")

# The next release's CI compares against these: the candidate's results, renamed "release".
# (eval-tiers.yml gates on the eval split, so the workflow also stores eval-split results; here
# we store the test-split ones we have.)
with tarfile.open(OUT / "release-results.tar.gz", "w:gz") as tar:
    tar.add(RESULTS / "triage-v2", arcname="release")
print("\nwrote:", ", ".join(sorted(p.name for p in OUT.iterdir() if p.is_file())))
