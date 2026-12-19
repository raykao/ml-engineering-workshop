# %% [markdown]
# # Day 5 — Week 1 review: NotebookLM source bundle + reference EDA report
#
# Reference solution for Day 5. It does two things:
#
# 1. Bundles this week's session Markdown into one file you can upload to NotebookLM as a single
#    source (handy when you want one notebook per month and need to stay under the source limit).
# 2. Writes a *reference* EDA report for the week challenge, following
#    `labs/week_01/eda_report_template.md`. Write your own report first, then compare.
#
#     uv run python labs/week_01/day_005_week_review.py

# %%
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pandas as pd

from labs.common.data import REPO_ROOT, load_ci_runs
from labs.common.make_ci_dataset import LEAKY_COLUMNS, NUMERIC_FEATURES, TARGET

# Importing a notebook-style script runs it top to bottom (Day 2: scripts vs modules!).
# We only want its functions, so silence its printed output.
with contextlib.redirect_stdout(io.StringIO()):
    from labs.week_01.day_004_eda import (
        failure_rate_by,
        missing_report,
        single_feature_separation,
        skew_report,
        target_correlations,
    )

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
WEEK_DIR = REPO_ROOT / "course" / "month-01-foundations" / "week-01-orientation-and-tooling"
TEMPLATE = Path(__file__).resolve().parent / "eda_report_template.md"


def bundle_markdown(paths: list[Path], title: str, root: Path = REPO_ROOT) -> str:
    """Concatenate Markdown files into one document, each under a 'Source:' banner."""
    parts = [f"# {title}\n"]
    for path in paths:
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        parts.append(f"\n---\n\n<!-- Source: {rel} -->\n\n{path.read_text(encoding='utf-8').strip()}\n")
    return "".join(parts)


def section_headings(markdown: str) -> list[str]:
    """Level-2 headings (`## ...`) in order, ignoring fenced code blocks."""
    headings, in_code = [], False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and line.startswith("## "):
            headings.append(line[3:].strip())
    return headings


def eda_facts(df: pd.DataFrame) -> dict[str, float | str | int]:
    """Every number the reference EDA report quotes, computed from the data."""
    os_rates = failure_rate_by(df, "runner_os")["failure_rate"]
    branch_rates = failure_rate_by(df, "branch_type")["failure_rate"]
    cache = failure_rate_by(
        df.assign(cache_hit=df["cache_hit"].map({1.0: "hit", 0.0: "miss"}).fillna("unknown")),
        "cache_hit",
    )["failure_rate"]
    skew = skew_report(df, ["lines_added"]).loc["lines_added"]
    corr = target_correlations(df, NUMERIC_FEATURES + LEAKY_COLUMNS)
    sep = single_feature_separation(df, NUMERIC_FEATURES + LEAKY_COLUMNS)
    honest_corr = corr.drop(LEAKY_COLUMNS)
    honest_sep = sep.drop(LEAKY_COLUMNS)
    night = df["hour_of_day"].isin([22, 23, 0, 1, 2, 3, 4, 5])
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "start": f"{df['timestamp'].min():%Y-%m-%d}",
        "end": f"{df['timestamp'].max():%Y-%m-%d}",
        "failure_rate": float(df[TARGET].mean()),
        "baseline_accuracy": float(1 - df[TARGET].mean()),
        "cache_missing_pct": float(missing_report(df).loc["cache_hit", "pct_missing"]),
        "cache_hit_rate": float(cache["hit"]),
        "cache_miss_rate": float(cache["miss"]),
        "cache_unknown_rate": float(cache["unknown"]),
        "lines_added_median": float(df["lines_added"].median()),
        "lines_added_max": int(df["lines_added"].max()),
        "lines_added_skew": float(skew["skew_raw"]),
        "lines_added_log_skew": float(skew["skew_log1p"]),
        "windows_rate": float(os_rates["windows"]),
        "ubuntu_rate": float(os_rates["ubuntu"]),
        "dependabot_rate": float(branch_rates["dependabot"]),
        "main_rate": float(branch_rates["main"]),
        "night_rate": float(df.loc[night, TARGET].mean()),
        "day_rate": float(df.loc[~night, TARGET].mean()),
        "hour_corr": float(corr["hour_of_day"]),
        "duration_corr": float(corr["build_duration_sec"]),
        "top_honest_feature": str(honest_corr.index[0]),
        "top_honest_corr": float(honest_corr.iloc[0]),
        "duration_threshold": float(sep.loc["build_duration_sec", "threshold"]),
        "duration_accuracy": float(sep.loc["build_duration_sec", "accuracy"]),
        "best_honest_accuracy": float(honest_sep["accuracy"].max()),
        "duration_median_failed": float(df.loc[df[TARGET] == 1, "build_duration_sec"].median()),
        "duration_median_passed": float(df.loc[df[TARGET] == 0, "build_duration_sec"].median()),
    }


def render_eda_report(f: dict) -> str:
    """Fill the template's sections with the computed facts (the reference answer)."""
    return f"""# EDA report: synthetic GitHub Actions CI runs (`ci_runs.csv`)

> **Author:** reference solution · **Data version:** `labs/data/ci_runs.csv`, {f['rows']:,} rows
> **Code:** `labs/week_01/day_004_eda.py` and `labs/week_01/day_005_week_review.py`

## 1. Question and context

Predict whether a CI workflow run will fail (`failed = 1`) **at the moment it is queued**, from
facts about the change, the author, the repository and the runner. A useful model would let us
prioritize flaky-test investigation, warn authors before they wait for a slow pipeline, or route
risky runs to bigger runners.

## 2. Data overview

{f['rows']:,} rows (one per workflow run) and {f['columns']} columns, from {f['start']} to
{f['end']}. Columns: identifiers (`run_id`, `timestamp`), 4 categorical features (`repo`,
`language`, `runner_os`, `branch_type`), 11 numeric features, 1 post-run measurement
(`build_duration_sec`) and the target. String columns were converted to `category` and
`timestamp` parsed as a datetime.

## 3. Target and class balance

{f['failure_rate']:.1%} of runs fail. Always predicting "pass" is {f['baseline_accuracy']:.1%}
accurate, so any model must be judged against that baseline. Accuracy alone will flatter a model
that never predicts a failure.

## 4. Data quality

Only `cache_hit` has missing values ({f['cache_missing_pct']:.1f}% of rows). Failure rate is
{f['cache_hit_rate']:.1%} on a cache hit, {f['cache_miss_rate']:.1%} on a miss and
{f['cache_unknown_rate']:.1%} when unknown, so the missing rows look like a mix of hits and misses
rather than a separate failure mode. Keep them (do not drop 7% of the data) and impute later.

## 5. Distributions and transformations

`lines_added` is heavily right-skewed: median {f['lines_added_median']:.0f}, maximum
{f['lines_added_max']:,}, skewness {f['lines_added_skew']:.1f}. After `log1p` the skewness is
{f['lines_added_log_skew']:.2f}, roughly symmetric. `lines_deleted` behaves the same way.

## 6. Relationships with the target

- Runner OS: Windows runs fail {f['windows_rate']:.1%} of the time vs {f['ubuntu_rate']:.1%} on
  Ubuntu.
- Branch type: Dependabot runs fail {f['dependabot_rate']:.1%} vs {f['main_rate']:.1%} on `main`.
- Time of day: runs started 22:00–05:59 fail {f['night_rate']:.1%} vs {f['day_rate']:.1%}
  during the day. Yet the Pearson correlation of `hour_of_day` with the target is only
  {f['hour_corr']:+.3f}: the effect is not linear in the hour number, so correlation misses it.
- The strongest honest numeric correlation is `{f['top_honest_feature']}`
  ({f['top_honest_corr']:+.3f}). Individual features are weak; a model will need to combine
  many of them.

## 7. Suspicious findings and risks

`build_duration_sec` correlates {f['duration_corr']:+.3f} with the target. A single rule
"fail if duration ≤ {f['duration_threshold']:.0f} s" is {f['duration_accuracy']:.1%} accurate,
versus at most {f['best_honest_accuracy']:.1%} for any other single feature. Failed runs have a
median duration of {f['duration_median_failed']:.0f} s vs {f['duration_median_passed']:.0f} s
for passing runs: failed runs stop early. **Duration is only known after the run finishes**, so
it cannot be an input to a model that predicts at queue time. Exclude it (see Day 11).

## 8. Hypotheses and next steps

1. Change size (log of lines changed, files changed) raises failure risk.
2. Dependency updates, Windows runners and night-time runs are risk factors.
3. Effects may combine (for example, runner OS × language); check with cross-tabs.
4. Author history (recent failures, tenure) carries signal.
5. Ask the data owner: how is `cache_hit` recorded, and why is it sometimes missing?

## Appendix: figures

- `day_004_class_balance.png`: class counts.
- `day_004_lines_added_skew.png`: raw vs log1p histogram of `lines_added`.
- `day_004_failure_rate_by_group.png`: failure rate by runner OS, branch type and language.
- `day_004_failure_rate_by_hour.png`: failure rate by hour of day.
- `day_004_correlation_heatmap.png`: correlation matrix of numeric columns.
- `day_004_build_duration_by_class.png`: duration distributions by outcome (the leak).
"""


# %% [markdown]
# ## 1. Bundle this week's sessions for NotebookLM

# %%
session_files = sorted(WEEK_DIR.glob("day-*.md"))
bundle = bundle_markdown(session_files, "Month 1 · Week 1 — Orientation and tooling")
bundle_path = OUTPUT_DIR / "notebooklm" / "week-01-sessions.md"
bundle_path.parent.mkdir(parents=True, exist_ok=True)
bundle_path.write_text(bundle, encoding="utf-8")
print(f"bundled {len(session_files)} session files, {len(bundle.split()):,} words "
      f"-> {bundle_path.relative_to(REPO_ROOT)}")

# %% [markdown]
# ## 2. Reference EDA report

# %%
df = load_ci_runs()
facts = eda_facts(df)
report = render_eda_report(facts)
same_sections = section_headings(report) == section_headings(TEMPLATE.read_text())
report_path = OUTPUT_DIR / "day_005_eda_report_reference.md"
report_path.write_text(report, encoding="utf-8")
print(f"wrote {report_path.relative_to(REPO_ROOT)} "
      f"({len(report.split())} words, follows template sections: {same_sections})")
for key in ["failure_rate", "cache_missing_pct", "lines_added_skew", "duration_accuracy",
            "best_honest_accuracy"]:
    value = facts[key]
    print(f"  {key:<22} {value:.3f}" if isinstance(value, float) else f"  {key:<22} {value}")
