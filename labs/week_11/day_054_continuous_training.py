# %% [markdown]
# # Day 54 — Continuous training pipelines: retraining triggers, champion/challenger, shadow and A/B
#
# 1. a retraining trigger policy, evaluated on four scenarios
# 2. the retrain job: challenger vs champion, gated, MLflow *aliases* moved (and rolled back)
# 3. a challenger the gate must reject
# 4. shadow mode: score the challenger on live-shaped traffic without serving it
# 5. A/B assignment: deterministic hashing, a sample-ratio check, and how big a test must be

# %%
import shutil
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from labs.week_09.servable import build_sklearn, get_splits
from labs.week_11 import retrain
from labs.week_11.continuous_training import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS,
    Policy,
    ShadowRunner,
    Signals,
    alias_version,
    assign_arm,
    decide,
    evaluate_gate,
    rollback,
    srm_check,
    two_proportion_ztest,
)
from labs.week_11.evalkit import required_n_two_proportions

OUT = Path("labs/week_11/output/day054")
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

# %% [markdown]
# ## 1. Trigger policy

# %%
healthy = Signals(10, 0.02, 0.01, 5000, 0.71, 0.71, 20)
scenarios = {
    "healthy": healthy,
    "stale (45 days)": Signals(**{**vars(healthy), "model_age_days": 45}),
    "input drift, plenty of labels": Signals(**{**vars(healthy), "max_feature_psi": 0.29}),
    "input drift, few labels": Signals(
        **{**vars(healthy), "max_feature_psi": 0.29, "labelled_rows_since_training": 300}
    ),
    "AUC fell 0.05, retrained yesterday": Signals(
        **{**vars(healthy), "recent_auc": 0.66, "days_since_last_retrain": 1}
    ),
    "drift + AUC fall + stale": Signals(45, 0.31, 0.27, 8000, 0.65, 0.71, 40),
}
policy = Policy()
for name, signals in scenarios.items():
    d = decide(signals, policy)
    print(f"{name:<36} retrain={d.retrain!s:<5} reasons={d.reasons} blocked_by={d.blocked_by}")

# %% [markdown]
# ## 2. The retrain job against a local MLflow registry (sqlite)

# %%
uri = f"sqlite:///{OUT.resolve()}/mlflow.db"
result = retrain.run(uri, OUT / "retrain", bootstrap=True, do_promote=False)
client = MlflowClient(tracking_uri=uri)
name = retrain.MODEL_NAME
mlflow.set_tracking_uri(uri)


def aliases() -> dict[str, str | None]:
    return {a: alias_version(client, name, a) for a in (CHAMPION, CHALLENGER, PREVIOUS)}


print("\ngate promote:", result["promote"], "|", result["reasons"])
print(
    f"AUC delta {result['auc_delta']['delta']:+.4f} "
    f"[{result['auc_delta']['ci_low']:+.4f}, {result['auc_delta']['ci_high']:+.4f}]"
)
print(
    f"-Brier delta {result['brier_improvement']['delta']:+.4f} "
    f"[{result['brier_improvement']['ci_low']:+.4f}, {result['brier_improvement']['ci_high']:+.4f}]"
)
print("aliases after the job (not promoted):", aliases())

retrain.promote(client, name, result["challenger_version"])
print("aliases after promote              :", aliases())
rollback(client, name)
print("aliases after rollback             :", aliases())
rollback(client, name)
print("aliases after rolling back again   :", aliases())
for v in client.search_model_versions(f"name='{name}'"):
    full = client.get_model_version(name, v.version)
    print(f"  v{v.version} aliases={full.aliases} trained_on={v.tags['trained_on']}")

# %% [markdown]
# ## 3. A challenger the gate must reject

# %%
original, fresh = get_splits(), get_splits(drifted=True)
champion_model = build_sklearn("logreg").fit(original.X_train, original.y_train)
mixed_X = pd.concat([original.X_train, fresh.X_train], ignore_index=True)
mixed_y = np.concatenate([original.y_train, fresh.y_train])
challenger_model = build_sklearn("logreg").fit(mixed_X, mixed_y)

tiny = fresh.X_train.sample(300, random_state=0)
rushed = build_sklearn("hgb").fit(tiny, fresh.y_train[tiny.index.to_numpy()])
y = fresh.y_test
p_champion = champion_model.predict_proba(fresh.X_test)[:, 1]
gate = evaluate_gate(y, p_champion, rushed.predict_proba(fresh.X_test)[:, 1], fresh.test_raw)
print("HGB trained on 300 fresh rows -> promote:", gate.promote)
for reason in gate.reasons:
    print("  -", reason)

# %% [markdown]
# ## 4. Shadow mode

# %%
raw = fresh.test_raw.reset_index(drop=True)
X = fresh.X_test.reset_index(drop=True)


def champion_fn(frame):
    return champion_model.predict_proba(frame)[:, 1]


def challenger_fn(frame):
    return challenger_model.predict_proba(frame)[:, 1]


shadow = ShadowRunner(champion_fn, challenger_fn)
for start in range(0, len(X), 100):
    shadow.predict(X.iloc[start : start + 100])
print("shadow summary @0.2:", {k: round(v, 4) for k, v in shadow.agreement(0.2).items()})
print(
    f"mean challenger latency per 100-row call: {np.mean([r.challenger_ms for r in shadow.log]):.2f} ms"
)


def exploding(frame):
    raise RuntimeError("challenger crashed")


safe = ShadowRunner(champion_fn, exploding)
served = safe.predict(X.iloc[:100])
print(
    "challenger crash -> response still served:",
    np.allclose(served, champion_fn(X.iloc[:100])),
    "|",
    safe.log[0].challenger_error,
)

# %% [markdown]
# ## 5. A/B assignment, SRM, and test size

# %%
ids = raw["run_id"].astype(str)
arms = ids.map(lambda i: assign_arm(i, "retrain-2027-01"))
print("arm counts:", arms.value_counts().to_dict())
print(
    "same id, same arm on re-assignment:",
    (arms == ids.map(lambda i: assign_arm(i, "retrain-2027-01"))).all(),
)
other = ids.map(lambda i: assign_arm(i, "another-experiment"))
print(
    f"overlap with another experiment's B arm: {((arms == 'B') & (other == 'B')).mean():.3f} (independent -> 0.25)"
)
print("SRM, healthy :", srm_check(arms.value_counts().to_dict(), {"A": 0.5, "B": 0.5}))

counts = arms.value_counts().to_dict()
counts["B"] = int(
    counts["B"] * 0.90
)  # logging drops 10% of arm B (e.g. the new model crashes on some inputs)
print("SRM, 10% of B rows lost:", srm_check(counts, {"A": 0.5, "B": 0.5}))

flagged_a = champion_fn(X) >= 0.2
flagged_b = challenger_fn(X) >= 0.2
served_flag = np.where(arms.to_numpy() == "B", flagged_b, flagged_a)
failed = y == 1
for arm in "AB":
    m = (arms.to_numpy() == arm) & failed
    in_arm = arms.to_numpy() == arm
    print(
        f"arm {arm}: {m.sum()} failing runs, share flagged {served_flag[m].mean():.3f}; "
        f"overall flag rate {served_flag[in_arm].mean():.3f}"
    )
mA, mB = (arms.to_numpy() == "A") & failed, (arms.to_numpy() == "B") & failed
test = two_proportion_ztest(
    int(served_flag[mA].sum()), int(mA.sum()), int(served_flag[mB].sum()), int(mB.sum())
)
print("recall difference B-A:", {k: round(v, 4) for k, v in test.items()})
base = float(served_flag[mA].mean())
for lift in (0.02, 0.05, 0.10):
    print(
        f"failing runs needed per arm to detect recall {base:.2f} -> {base + lift:.2f}: {required_n_two_proportions(base, base + lift):,}"
    )
