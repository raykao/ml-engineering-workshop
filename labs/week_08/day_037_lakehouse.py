"""Day 37: a local lakehouse. Real Delta tables (delta-rs), data-quality checks and a leak-free feature.

    uv run python labs/week_08/day_037_lakehouse.py

Everything here runs on a laptop. The Spark twin of the feature code is ``spark/data_prep_spark.py``
(not executed in the reference run: no Java/Spark on this host).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import TARGET
from labs.week_05.tabular import make_tabular_data
from labs.week_08 import lakehouse
from labs.week_08.data_prep import ROLLING, prepare, validate

OUT = Path(__file__).parent / "output" / "lakehouse"


def corrupt(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Simulate a messy bronze feed: duplicate rows, a negative count and an impossible hour."""
    rng = np.random.default_rng(seed)
    bad = df.copy()
    bad.loc[bad.index[rng.choice(len(bad), 20, replace=False)], "lines_added"] = -1
    bad.loc[bad.index[rng.choice(len(bad), 15, replace=False)], "hour_of_day"] = 99
    return pd.concat([bad, bad.sample(30, random_state=seed)], ignore_index=True)


def rolling_feature_auc(df: pd.DataFrame) -> dict[str, float]:
    """Does ``repo_recent_fail_rate`` help a logistic regression on the Day 24 features? (test AUC)"""
    data = make_tabular_data(df=df)
    cols = {"train": data.train_df, "val": data.val_df, "test": data.test_df}
    extra = {k: v[[ROLLING]].to_numpy(dtype=np.float32) for k, v in cols.items()}
    imp, sc = SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
    e_tr = sc.fit_transform(imp.fit_transform(extra["train"]))
    e_te = sc.transform(imp.transform(extra["test"]))
    base = LogisticRegression(max_iter=1000).fit(data.x_train, data.y_train)
    plus = LogisticRegression(max_iter=1000).fit(np.hstack([data.x_train, e_tr]), data.y_train)
    return {
        "without": float(roc_auc_score(data.y_test, base.predict_proba(data.x_test)[:, 1])),
        "with": float(roc_auc_score(data.y_test, plus.predict_proba(np.hstack([data.x_test, e_te]))[:, 1])),
    }


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    raw = load_ci_runs()

    print("== 1. bronze -> silver: validate, clean, add a leak-free feature ==")
    bronze = corrupt(raw)
    print(f"bronze rows: {len(bronze):,}   violations: {validate(bronze)}")
    silver = prepare(bronze)
    print(f"silver rows: {len(silver):,}   violations: {validate(silver)}")
    print(f"{ROLLING}: {silver[ROLLING].notna().mean():.1%} non-null (first runs of a repo have no history)")

    print("\n== 2. Delta table: every commit is a version ==")
    bronze_path, silver_path = OUT / "ci_runs_bronze", OUT / "ci_runs_silver"
    lakehouse.write_table(bronze.iloc[:10_000], bronze_path)
    lakehouse.write_table(bronze.iloc[10_000:], bronze_path, mode="append")
    lakehouse.write_table(silver, silver_path)
    print(lakehouse.history(bronze_path).drop(columns="timestamp").to_string(index=False))
    print(f"_delta_log commits: {lakehouse.log_files(bronze_path)}")
    print(f"data files in latest bronze version: {len(lakehouse.data_files(bronze_path))}")

    print("\n== 3. time travel ==")
    for v in (0, 1):
        print(f"version {v}: {len(lakehouse.read_table(bronze_path, version=v)):,} rows")

    print("\n== 4. schema enforcement: an append with a wrong type is rejected ==")
    wrong = silver.iloc[:5].assign(lines_added="many")
    try:
        lakehouse.write_table(wrong, silver_path, mode="append")
    except Exception as exc:  # noqa: BLE001 - we only want to show that it fails loudly
        print(f"rejected: {str(exc).splitlines()[0][:110]}")

    print("\n== 5. MERGE (upsert): correct the label of three runs, add one new run ==")
    fixes = silver.iloc[:3].copy()
    fixes[TARGET] = 1 - fixes[TARGET]
    new = silver.iloc[[3]].assign(run_id=int(silver["run_id"].max()) + 1)
    before = len(lakehouse.read_table(silver_path))
    metrics = lakehouse.upsert(silver_path, pd.concat([fixes, new]), key="run_id")
    after = lakehouse.read_table(silver_path)
    print(f"rows {before:,} -> {len(after):,}; updated={metrics['num_target_rows_updated']}, "
          f"inserted={metrics['num_target_rows_inserted']}")
    print(lakehouse.history(silver_path).drop(columns="timestamp").to_string(index=False))

    print("\n== 5b. RESTORE is itself a commit; VACUUM respects the retention window ==")
    lakehouse.restore(silver_path, 0)
    print(f"after restore to v0: {len(lakehouse.read_table(silver_path)):,} rows; "
          f"history has {len(lakehouse.history(silver_path))} versions")
    print(f"VACUUM (dry run, 7-day retention) would delete: {lakehouse.vacuum_dry_run(silver_path)}")

    print("\n== 6. does the rolling feature help? (logistic regression, test AUC) ==")
    auc = rolling_feature_auc(silver)
    print(f"without {auc['without']:.4f}   with {auc['with']:.4f}   delta {auc['with'] - auc['without']:+.4f}")


if __name__ == "__main__":
    main()
