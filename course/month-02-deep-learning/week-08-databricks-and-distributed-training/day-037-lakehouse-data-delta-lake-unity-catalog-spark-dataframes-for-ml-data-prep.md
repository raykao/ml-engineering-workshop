# Day 37 — Lakehouse data: Delta Lake, Unity Catalog, Spark DataFrames for ML data prep

> **Month 2 · Week 8 · Session 37 of 120** · ~2 hours
> **Prerequisites:** Day 11 (time splits and leakage), Day 15 (pipelines), Day 18 (data versioning), Day 36 (Databricks workspace)
> **You will leave with:** a clear picture of how Delta Lake tables and Unity Catalog fit together; a bronze → silver pipeline that runs on Databricks (Spark) and on a laptop (pandas + delta-rs) with the *same rules*; hands-on time travel, schema enforcement, `MERGE` and `RESTORE`; and the habit of testing a new feature before believing it helps

## Learning objectives

- **Explain** what a Delta table is (Parquet files plus a transaction log) and what that buys you: ACID commits, versions, time travel, schema enforcement.
- **Use** Unity Catalog's three-level names (`catalog.schema.table`) and describe managed vs external tables and the privileges needed.
- **Translate** a pandas transformation (cleaning, a leak-free rolling feature, a time split) into a Spark DataFrame version, and **say why** the window frame is the hard part.
- **Structure** data as bronze/silver/gold layers and **validate** each layer with explicit rules.
- **Test** whether a new feature helps and **report** the result honestly, including when it does not.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 36 |
| 0:10–0:45 | Learn | Delta Lake; Unity Catalog; medallion layers; Spark DataFrames vs pandas |
| 0:45–1:30 | Build | Run the local lakehouse lab; read the Spark twin |
| 1:30–1:45 | Build | Run the same notebook on Databricks (not executed here) |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Which three objects exist in a Databricks notebook before you type anything?
2. What is the difference between the control plane and the compute plane?
3. Why store a notebook in source format?
4. What does `on_databricks()` check, and why should you not use it for security decisions?

<details>
<summary>Answers</summary>

1. `spark` (a `SparkSession`), `dbutils` and `display()`.
2. The control plane is Databricks-managed backend services (web app, scheduler). The compute plane is where your data is processed: your cloud account for classic compute, a Databricks-managed serverless plane for serverless.
3. A plain `.py` file diffs by line, has no outputs or execution counts, and runs and lints like any Python file.
4. Whether `DATABRICKS_RUNTIME_VERSION` is set. It is a convention rather than a guaranteed API and is not set in every Databricks-hosted runtime.

</details>

## Learn (35 min)

### 1. Why not just Parquet files?

Columnar files such as **Parquet** are great for analytics but have no transactions. If two jobs write to the same folder, readers can see half a write; there is no history; nothing stops a writer appending a column of the wrong type. **Delta Lake** is an open table format that adds a **transaction log** to a folder of Parquet files.

```text
ci_runs_bronze/
├── _delta_log/
│   ├── 00000000000000000000.json    <- commit 0: "added files a, b"
│   └── 00000000000000000001.json    <- commit 1: "added file c"
├── part-00000-....parquet
└── part-00001-....parquet
```

A table is *whatever the log says it is*. Each commit is an atomic JSON file listing files added and removed. From that one idea you get:

- **ACID transactions.** A write is visible entirely or not at all; concurrent writers are reconciled by optimistic concurrency.
- **Versions and time travel.** Read the table as of a version or timestamp: `SELECT * FROM t VERSION AS OF 3` or `spark.read.option("versionAsOf", 3).table("t")`.
- **Schema enforcement.** A write that doesn't match the table schema is rejected, not silently stored.
- **`MERGE`, `UPDATE`, `DELETE`.** Row-level changes by rewriting the affected files and committing the swap.
- **`RESTORE`.** Roll the table back to an earlier version. It is itself a new commit, so the history is never rewritten.

> **Infra analogy.** The log is a git history for a table, or a write-ahead log for a database over object storage; the Parquet files are the immutable objects. Compare Terraform state: the folder of files is the real world, the log is the authoritative record of what belongs to the current version. Where it breaks: Git stores *diffs of content*; Delta stores *which files are in which version*, so "history" costs storage until you `VACUUM` the unreferenced files.

Two retention knobs matter ([Delta documentation](https://docs.databricks.com/aws/en/delta/history)): the log is kept for `delta.logRetentionDuration` (default 30 days) and files no longer referenced are kept for `delta.deletedFileRetentionDuration` (default 7 days) before `VACUUM` may delete them. Time travel only reaches back as far as both allow; do not treat it as a backup.

### 2. Unity Catalog: names, ownership, privileges

**Unity Catalog (UC)** is the governance layer over tables, files and models. Everything is addressed by a three-level name:

```text
catalog . schema . object        e.g. workspace.default.ci_runs_silver
   │         │        └─ table, view, volume, function, registered model
   │         └─ a database-like grouping inside a catalog
   └─ the top-level unit of isolation (often per environment or team)
```

- **Managed tables** (the default with `saveAsTable`) let UC own the storage location and lifecycle; dropping the table deletes the data. **External tables** point at storage you own; dropping them leaves the files. Prefer managed unless you must share files with something outside Databricks.
- **Privileges are explicit and hierarchical.** To read `workspace.default.ci_runs_silver` you need `USE CATALOG` on the catalog, `USE SCHEMA` on the schema and `SELECT` on the table. Writing needs `MODIFY`; creating needs `CREATE TABLE` on the schema. ML models live in the same namespace, which is why Day 38's registry is just more UC objects.
- **Lineage and audit** come with it: UC records which jobs read and wrote which tables, which answers "what was this model trained on?" without a spreadsheet.

On Free Edition a catalog named `workspace` exists, with a `default` schema ([limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)). That is why our notebook uses `CATALOG, SCHEMA = "workspace", "default"`.

> **In production.** Treat catalogs as the environment boundary: `dev`, `staging`, `prod` catalogs with different owners and grants, and let CI have write access only to the one it is deploying to. Identity is a **service principal**, never a person's token.

### 3. Bronze, silver, gold

The **medallion architecture** names the layers of a lakehouse pipeline:

| Layer | Contents | Rule |
| --- | --- | --- |
| **Bronze** | Raw data as ingested, append-only, with all its warts | Never fix it in place; it is your replay source |
| **Silver** | Validated, deduplicated, typed, joined; features that need only past data | Every quality rule is explicit and tested |
| **Gold** | Aggregates and feature tables shaped for a consumer (a dashboard, a model) | Owned by the consumer; rebuilt from silver |

For ML, the silver table is where *leakage prevention* lives. If a feature such as "this repo's recent failure rate" is computed in a notebook cell, it is silently different in training and in serving. Computing it once, from a documented rule, in a table (or feature table) is the fix for the Day 15 training/serving skew.

### 4. Spark DataFrames vs pandas

**Apache Spark** is a distributed data-processing engine. A **Spark DataFrame** looks like a pandas one, but it is a *lazy, partitioned* plan: operations such as `filter` and `withColumn` build a query plan; nothing executes until an *action* (`count`, `write`, `show`, `collect`). The planner optimizes the whole plan and runs it in parallel over partitions on executors.

| | pandas | Spark DataFrame |
| --- | --- | --- |
| Where | One machine's memory | Partitioned across a cluster (or serverless) |
| Execution | Eager | Lazy: builds a plan, runs on an action |
| Row order | Meaningful (an index) | **Not guaranteed** unless you `orderBy` |
| Mutation | In place or copy | Immutable: each step returns a new DataFrame |
| Cost model | Python loops are slow, vectorized is fast | Shuffles (data movement between machines) dominate |

Use pandas until the data does not fit in memory, or until the input is already a UC table that you want to process where it lives. For the CI-runs dataset (20,000 rows) Spark is overkill; we use it to learn the idiom and because real feature pipelines are often Spark.

The rolling feature is the best example of what changes. In pandas:

```python
previous = out.groupby("repo")["failed"].shift(1)   # drop the current row's own label
out["repo_recent_fail_rate"] = (
    previous.groupby(out["repo"]).rolling(50, min_periods=5).mean().reset_index(level=0, drop=True)
)
```

In Spark it is a **window function**: partition by repo, order by time, and look at a *frame* of previous rows:

```python
from pyspark.sql import Window
from pyspark.sql import functions as F

w = Window.partitionBy("repo").orderBy("timestamp", "run_id").rowsBetween(-50, -1)
df = df.withColumn(
    "repo_recent_fail_rate",
    F.when(F.count("failed").over(w) >= 5, F.avg("failed").over(w)),   # "NaN until 5 runs of history"
)
```

`rowsBetween(-50, -1)` is the spelling of "the 50 rows before this one, excluding this one"; the `-1` is the leakage guard, the same job `shift(1)` does in pandas. Get it wrong (`rowsBetween(-50, 0)`) and the model sees its own label. The full module is [`spark/data_prep_spark.py`](../../../labs/week_08/spark/data_prep_spark.py).

Two traps that bite pandas users:

1. **`orderBy` is part of the logic.** The pandas version breaks timestamp ties with `run_id`; the Spark window does too, because without a total order the window is non-deterministic.
2. **`dropDuplicates(["run_id"])` keeps an *arbitrary* row of each duplicate group**, while pandas' `drop_duplicates(keep="first")` keeps the first. If duplicates differ, the two implementations can disagree. For a real pipeline, de-duplicate with a window and `row_number()` over an explicit ordering, or fix the source.

> **Not executed in the reference run:** all Spark DataFrame code in this session. This host has no Java and no Spark. The file was syntax-checked in the tests and every `pyspark` name was checked against the pyspark 4.3.0 API; the *behaviour* is as documented in the [PySpark window functions reference](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/window.html). Verify on your workspace and compare counts with the pandas path, as the Build section describes.

### 5. Data quality: rules as code

A **data-quality rule** is a testable claim about a table. Ours: unique `run_id`, no null label or timestamp, non-negative line counts, `hour_of_day` in 0–23. On Databricks you express them as Delta `CHECK` constraints (`ALTER TABLE t ADD CONSTRAINT ... CHECK (...)`, which reject violating writes), or as expectations in a Lakeflow pipeline, which drop, warn or fail on violations. Locally, `validate()` counts violations of each rule.

The principle is the same as infrastructure policy: put the rule where it is *enforced*, and also keep a test that proves a violating row is caught.

## Build (45 min)

### Step 1 — Run the local lakehouse

[`labs/week_08/day_037_lakehouse.py`](../../../labs/week_08/day_037_lakehouse.py) uses `deltalake` (**delta-rs**, a Rust implementation of the Delta protocol with Python bindings, a new dependency in this month's group) so the tables below are *real* Delta tables with a real `_delta_log`, with no Spark or Java.

```bash
uv run python labs/week_08/day_037_lakehouse.py
```

Output from the reference run:

```text
== 1. bronze -> silver: validate, clean, add a leak-free feature ==
bronze rows: 20,030   violations: {'duplicate_run_id': 30, 'null_target': 0, 'negative_lines': 20, 'bad_hour': 15, 'null_timestamp': 0}
silver rows: 19,965   violations: {'duplicate_run_id': 0, 'null_target': 0, 'negative_lines': 0, 'bad_hour': 0, 'null_timestamp': 0}
repo_recent_fail_rate: 99.7% non-null (first runs of a repo have no history)

== 2. Delta table: every commit is a version ==
 version operation
       0     WRITE
       1     WRITE
_delta_log commits: ['00000000000000000000.json', '00000000000000000001.json']
data files in latest bronze version: 2

== 3. time travel ==
version 0: 10,000 rows
version 1: 20,030 rows

== 4. schema enforcement: an append with a wrong type is rejected ==
rejected: Cast error: Cannot cast string 'many' to value of Int64 type

== 5. MERGE (upsert): correct the label of three runs, add one new run ==
rows 19,965 -> 19,966; updated=3, inserted=1
 version operation
       0     WRITE
       1     MERGE

== 5b. RESTORE is itself a commit; VACUUM respects the retention window ==
after restore to v0: 19,965 rows; history has 3 versions
VACUUM (dry run, 7-day retention) would delete: []

== 6. does the rolling feature help? (logistic regression, test AUC) ==
without 0.7248   with 0.7251   delta +0.0003
```

**What just happened?**

1. The lab *injected* 30 duplicate rows, 20 negative line counts and 15 impossible hours into a copy of the data (a messy bronze feed), and `clean()` removed exactly 65 rows (20,030 → 19,965). The rules are checked by counting violations before and after, which is the habit to keep.
2. Two writes made two commits (`...0.json`, `...1.json`). The table's *history* is the log. Reading `version 0` returned 10,000 rows, the table before the second append. That is time travel, with no snapshot tooling.
3. A write with the string `'many'` in an integer column was rejected by the type check, which is **schema enforcement**. A mismatch like this in a pipeline is a loud failure, not a corrupted table. (delta-rs reports it as a generic cast error; Spark on Databricks gives an `AnalysisException`/"incompatible schema" message.)
4. `MERGE` updated three rows and inserted one in a *single* commit. `RESTORE` to version 0 produced a *third* version rather than deleting history.
5. The `VACUUM` dry run listed nothing: nothing was older than the 7-day retention. Vacuum is the operation that makes time travel to old versions impossible, and it is irreversible, so always look at a dry run first.
6. **The feature did not help.** Adding `repo_recent_fail_rate` moved test AUC from 0.7248 to 0.7251, +0.0003. That is far inside the noise (Day 12's bootstrap intervals were about ±0.02 wide).

### Step 2 — Why the rolling feature did not help (the honest version)

It is tempting to hide this result. Don't. In the data generator (see Day 24) every run's failure is an independent draw from a probability set by that run's own columns (plus the repo's fixed `repo_flaky_tests`), so a repo's *recent outcomes* carry almost no information beyond what those columns already give. In a real CI dataset recency features often *do* help, because a repo goes through bad patches (a flaky dependency, a broken runner) that the static columns cannot see. The lesson is not "rolling features are useless"; it is:

- **Build the feature correctly** (no leakage), so that a *negative* result is meaningful. A leaky version would have raised AUC and been wrong.
- **Measure it on a held-out period** (we used the time split from Day 11), with a baseline.
- **Report the null result** and the data you would need to believe otherwise.

You can check the no-leakage claim yourself: the test `test_rolling_failure_rate_never_sees_the_current_label` in [`test_day_036_040.py`](../../../labs/week_08/test_day_036_040.py) checks hand-computed window values, then flips the *last* run's label and asserts that no feature value changes (a feature that saw its own label would change).

### Step 3 — Run the same notebook on Databricks

> **Not executed in the reference run:** requires a Databricks workspace with Unity Catalog (Free Edition works). Expected behaviour per the [Unity Catalog documentation](https://docs.databricks.com/aws/en/data-governance/unity-catalog/) and [Delta Lake documentation](https://docs.databricks.com/aws/en/delta/).

[`notebooks/day_037_lakehouse.py`](../../../labs/week_08/notebooks/day_037_lakehouse.py) is the Day 36 style of dual-mode notebook. Locally, `python -m labs.week_08.run_notebook labs/week_08/notebooks/day_037_lakehouse.py` runs the pandas + delta-rs branch and wrote 20,000 rows to bronze and silver, with history showing version 0 as a `WRITE`. In a Git folder on serverless compute, it takes the Spark branch:

1. Open the notebook, attach **Serverless**, *Run all*.
2. `build_silver_tables(spark, raw, "workspace", "default")` creates two managed tables, `workspace.default.ci_runs_bronze` and `workspace.default.ci_runs_silver`, and returns their row counts. **Expected:** the silver count is smaller than the bronze count by the number of rows the rules reject. (The notebook uses the generated dataset, which is clean; to see rejects, apply `corrupt()` from the lab file first.)
3. The last cell runs `DESCRIBE HISTORY workspace.default.ci_runs_silver`. **Expected:** version 0 with operation `CREATE OR REPLACE TABLE AS SELECT` or `WRITE`, depending on runtime. Operation names are Databricks' to define; read what you get.
4. In *Catalog Explorer*, open the table and check **Lineage** and **Permissions**. **Expected:** you, as owner, hold all privileges.
5. **Compare.** Use `failure_rate_by(df, "language")` on the Spark table and `groupby` in pandas on the CSV. The two should agree to floating-point precision. If they do not, the first suspect is the deduplication trap above.

## Reflect (15 min)

### Check your understanding

1. What is a Delta table physically, and how does time travel work?
2. What privileges are needed to read `prod.ml.ci_runs_silver`?
3. Why does the Spark window use `rowsBetween(-50, -1)` rather than `(-50, 0)`?
4. A Spark `groupBy` returns rows in a different order from pandas. Is that a bug?
5. You run `VACUUM` with a retention of 0 hours to save storage. What have you lost?
6. A new feature moves AUC by +0.0003. What do you do?
7. Why is the silver layer the right place to compute a feature like "recent failure rate"?

<details>
<summary>Answers</summary>

1. Parquet data files plus a `_delta_log` of JSON commits (checkpointed periodically) that list the files in each version. Time travel reads the log up to a chosen version and returns the files that were part of it.
2. `USE CATALOG` on `prod`, `USE SCHEMA` on `prod.ml`, and `SELECT` on the table (or inherit them from a group grant at a higher level).
3. The frame `(-50, -1)` covers the 50 rows *before* the current row and excludes it; `(-50, 0)` would include the current row's own label, which is target leakage.
4. No. Spark does not guarantee row order without `orderBy`. Compare after sorting, or compare aggregates.
5. The ability to time travel (and to restore) to versions whose files were deleted, and any concurrent reader on those files may fail. It is irreversible. Keep the default retention unless you have a reason.
6. Report it as no detectable gain, keep it out of the model (it adds a pipeline to maintain), and note what evidence would change your mind. Check the bootstrap interval before deciding "no gain" or "small gain".
7. Computing it once from a documented rule gives training and serving the same value, a single place to test for leakage, and a table the whole team can reuse.

</details>

### Journal prompt

In `ml-lab/journal/day-037.md`: *"Describe the layers of a data platform you know (a data warehouse, a lake, a set of exports). Map each to bronze, silver and gold. Where would you put the rules that stop bad rows? Where do you currently find out about bad rows: at write time, or when a model misbehaves?"*

### Study with NotebookLM

Add to your Week 8 notebook: this session, the [Delta Lake documentation](https://docs.delta.io/latest/index.html), the [Unity Catalog documentation](https://docs.databricks.com/aws/en/data-governance/unity-catalog/) and the [delta-rs documentation](https://delta-io.github.io/delta-rs/).

Prompts to run:

1. "Explain the Delta transaction log with a worked example of three commits including a MERGE and a RESTORE."
2. "List the pandas operations that have no direct Spark equivalent or behave differently, and why."
3. "Quiz me on Unity Catalog: names, privileges, managed vs external tables. Ten questions."

## Stretch goals (optional)

- Add a Delta `CHECK` constraint on Databricks (`ALTER TABLE ... ADD CONSTRAINT non_negative CHECK (lines_added >= 0)`) and confirm a violating insert fails.
- Rewrite `failure_rate_by` in Spark SQL (`spark.sql("SELECT language, count(*), avg(failed) ... GROUP BY language")`) and compare the plan with `df.explain()`.
- Use delta-rs to `optimize.compact()` the bronze table and see what happens to `data_files()` and the log.
- Make the rolling window time-based (the last 7 days) instead of count-based. In Spark that is `rangeBetween` with a timestamp cast to seconds. What changes?

## Further reading

- Databricks, [What is Delta Lake?](https://docs.databricks.com/aws/en/delta/) and [Work with table history](https://docs.databricks.com/aws/en/delta/history).
- Databricks, [What is Unity Catalog?](https://docs.databricks.com/aws/en/data-governance/unity-catalog/).
- Delta Lake, [the protocol specification](https://github.com/delta-io/delta/blob/master/PROTOCOL.md).
- delta-rs, [Python usage](https://delta-io.github.io/delta-rs/latest/usage/installation/).
- Databricks, [the medallion architecture](https://docs.databricks.com/aws/en/lakehouse/medallion).
- Tomorrow: [Day 38](day-038-managed-mlflow-unity-catalog-registry-asset-bundles-github-actions.md), managed MLflow, the UC model registry and bundles.

## New terms

**Parquet**, **Delta Lake**, **transaction log**, **time travel**, **schema enforcement**, **`MERGE`**, **`RESTORE`**, **`VACUUM`**, **Unity Catalog (UC)**, **three-level namespace**, **managed table**, **external table**, **medallion architecture**, **bronze/silver/gold**, **Apache Spark**, **Spark DataFrame**, **lazy evaluation**, **window function**, **shuffle**, **data-quality rule**, **delta-rs**
