import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from labs.week_09.servable import build_sklearn, get_splits
from labs.week_11.continuous_training import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS,
    Policy,
    ShadowRunner,
    Signals,
    alias_version,
    assign_arm,
    bucket,
    decide,
    evaluate_gate,
    promote,
    register,
    rollback,
    srm_check,
    two_proportion_ztest,
)

HEALTHY = Signals(10, 0.02, 0.01, 5000, 0.71, 0.71, 20)


def _with(**changes) -> Signals:
    return Signals(**{**vars(HEALTHY), **changes})


def test_healthy_system_does_not_retrain():
    assert not decide(HEALTHY).retrain


@pytest.mark.parametrize(
    ("signals", "reason"),
    [
        (_with(model_age_days=31), "schedule"),
        (_with(max_feature_psi=0.3), "data drift"),
        (_with(score_psi=0.3), "prediction drift"),
        (_with(recent_auc=0.66), "performance"),
    ],
)
def test_each_trigger_fires_alone(signals, reason):
    decision = decide(signals)
    assert decision.retrain and decision.reasons[0].startswith(reason)


def test_guards_block_but_never_create_a_trigger():
    few_labels = decide(_with(max_feature_psi=0.3, labelled_rows_since_training=10))
    assert few_labels.reasons and not few_labels.retrain and few_labels.blocked_by
    cooling = decide(_with(model_age_days=90, days_since_last_retrain=1), Policy(cooldown_days=3))
    assert not cooling.retrain
    assert not decide(_with(labelled_rows_since_training=0)).blocked_by  # nothing to block


def test_unmeasurable_performance_is_not_a_trigger():
    assert not decide(_with(recent_auc=None)).retrain


@pytest.fixture(scope="module")
def fresh_and_models():
    original, fresh = get_splits(), get_splits(drifted=True)
    champion = build_sklearn("logreg").fit(original.X_train, original.y_train)
    X = pd.concat([original.X_train, fresh.X_train], ignore_index=True)
    y = np.concatenate([original.y_train, fresh.y_train])
    retrained = build_sklearn("logreg").fit(X, y)
    sample = fresh.X_train.sample(300, random_state=0)
    rushed = build_sklearn("hgb").fit(sample, fresh.y_train[sample.index.to_numpy()])
    return fresh, champion, retrained, rushed


def test_gate_accepts_a_recalibrating_retrain_and_rejects_a_rushed_model(fresh_and_models):
    fresh, champion, retrained, rushed = fresh_and_models
    p_old = champion.predict_proba(fresh.X_test)[:, 1]
    good = evaluate_gate(fresh.y_test, p_old, retrained.predict_proba(fresh.X_test)[:, 1])
    assert good.promote and good.brier_improvement.ci_low > 0
    bad = evaluate_gate(
        fresh.y_test, p_old, rushed.predict_proba(fresh.X_test)[:, 1], fresh.test_raw
    )
    assert not bad.promote and bad.slice_failures


def test_gate_rejects_an_identical_model_for_lack_of_improvement(fresh_and_models):
    fresh, champion, _, _ = fresh_and_models
    p = champion.predict_proba(fresh.X_test)[:, 1]
    verdict = evaluate_gate(fresh.y_test, p, p)
    assert not verdict.promote and "no significant improvement" in verdict.reasons[0]


def test_registry_alias_workflow_promote_and_rollback(tmp_path, fresh_and_models):
    fresh, champion, retrained, _ = fresh_and_models
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("test")
    client = MlflowClient()
    X = fresh.X_test.head(5)
    v1 = register("m", champion, "logreg", X, {"roc_auc": 0.7})
    v2 = register("m", retrained, "logreg", X, {"roc_auc": 0.7})
    with pytest.raises(RuntimeError):
        rollback(client, "m")
    promote(client, "m", v1)
    client.set_registered_model_alias("m", CHALLENGER, v2)
    promote(client, "m", v2)
    assert alias_version(client, "m", CHAMPION) == v2
    assert alias_version(client, "m", PREVIOUS) == v1
    assert alias_version(client, "m", CHALLENGER) is None
    assert rollback(client, "m") == v1
    assert alias_version(client, "m", CHAMPION) == v1
    loaded = mlflow.pyfunc.load_model("models:/m@champion")
    assert np.asarray(loaded.predict(X)).shape == (5, 2)


def test_buckets_are_deterministic_uniform_and_experiment_specific():
    assert bucket("run-1", "exp") == bucket("run-1", "exp")
    arms = [assign_arm(i, "exp") for i in range(20_000)]
    assert abs(arms.count("B") / len(arms) - 0.5) < 0.02
    other = [assign_arm(i, "other") for i in range(20_000)]
    both = np.mean([a == "B" and b == "B" for a, b in zip(arms, other, strict=True)])
    assert abs(both - 0.25) < 0.02
    assert assign_arm(7, "exp", treatment_share=0.0) == "A"


def test_srm_detects_lost_traffic_and_tolerates_chance():
    assert not srm_check({"A": 5040, "B": 4960}, {"A": 0.5, "B": 0.5})["mismatch"]
    assert srm_check({"A": 5000, "B": 4500}, {"A": 0.5, "B": 0.5})["mismatch"]


def test_two_proportion_ztest_known_values():
    result = two_proportion_ztest(500, 1000, 550, 1000)
    assert result["diff"] == pytest.approx(0.05)
    assert result["z"] == pytest.approx(2.236, abs=0.01)
    assert result["p_value"] == pytest.approx(0.0253, abs=0.001)


def test_shadow_never_changes_the_response_and_records_challenger_failures():
    frame = pd.DataFrame({"x": np.arange(10.0)})

    def champion(df):
        return df["x"].to_numpy() / 10

    def boom(df):
        raise ValueError("bad model")

    shadow = ShadowRunner(champion, boom)
    np.testing.assert_allclose(shadow.predict(frame), champion(frame))
    assert shadow.log[0].challenger is None and "bad model" in shadow.log[0].challenger_error

    ok = ShadowRunner(champion, lambda df: df["x"].to_numpy() / 10 + 0.15)
    ok.predict(frame)
    summary = ok.agreement(threshold=0.5)
    assert summary["decision_agreement"] == pytest.approx(0.9)  # only the row at 0.4 -> 0.55 flips
    assert summary["mean_abs_diff"] == pytest.approx(0.15)
