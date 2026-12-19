import numpy as np
import pandas as pd
import pytest

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, generate
from labs.week_03.leakage import (
    count_overlap,
    flag_suspicious_features,
    is_time_ordered,
    single_feature_auc,
)
from labs.week_03.workflow import make_logreg, three_way_split


@pytest.fixture(scope="module")
def small_df():
    return generate(rows=3_000, seed=1)


def _toy(n=2_000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({
        "leak": y + rng.normal(0, 0.05, n),              # almost the label itself
        "inverted_leak": -y + rng.normal(0, 0.05, n),    # same, flipped sign
        "noise": rng.normal(size=n),
        "unique_id": [f"id-{i}" for i in range(n)],      # high-cardinality categorical
        "with_nans": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
    }), pd.Series(y)


def test_single_feature_auc_ranks_leaks_first_and_handles_direction():
    X, y = _toy()
    scores = single_feature_auc(X, y)
    assert set(scores["feature"].head(2)) == {"leak", "inverted_leak"}
    by_name = scores.set_index("feature")
    assert by_name.loc["leak", "auc"] > 0.99
    assert by_name.loc["inverted_leak", "auc"] < 0.01
    assert by_name.loc["inverted_leak", "strength"] > 0.99


def test_unique_id_is_not_flagged_thanks_to_out_of_fold_encoding():
    X, y = _toy()
    by_name = single_feature_auc(X, y).set_index("feature")
    assert by_name.loc["unique_id", "kind"] == "categorical"
    assert by_name.loc["unique_id", "strength"] < 0.6
    assert by_name.loc["with_nans", "strength"] < 0.6


def test_flag_suspicious_features_on_ci_data(small_df):
    cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["build_duration_sec"]
    assert flag_suspicious_features(small_df[cols], small_df[TARGET]) == ["build_duration_sec"]


def test_single_feature_auc_rejects_non_binary_target():
    X, _ = _toy(n=50)
    with pytest.raises(ValueError):
        single_feature_auc(X, pd.Series(np.arange(50) % 3))


def test_count_overlap_and_time_order():
    t = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])
    a = pd.DataFrame({"id": [1, 2, 3], "t": t})
    b = pd.DataFrame({"id": [3, 4], "t": pd.to_datetime(["2026-01-04", "2026-01-05"])})
    assert count_overlap(a, b, ["id"]) == 1
    assert is_time_ordered(a["t"], b["t"])
    assert not is_time_ordered(b["t"], a["t"])


def test_three_way_split_sizes_stratification_and_disjointness(small_df):
    train, val, test = three_way_split(small_df, val_size=0.2, test_size=0.2, seed=0)
    assert (len(train), len(val), len(test)) == (1_800, 600, 600)
    assert count_overlap(train, test, ["run_id"]) == 0
    assert count_overlap(train, val, ["run_id"]) == 0
    rate = small_df[TARGET].mean()
    for part in (train, val, test):
        assert part[TARGET].mean() == pytest.approx(rate, abs=0.01)


def test_three_way_split_rejects_bad_sizes(small_df):
    with pytest.raises(ValueError):
        three_way_split(small_df, val_size=0.5, test_size=0.5)


def test_make_logreg_learns_from_train_only_and_handles_unseen_categories(small_df):
    train, val, _ = three_way_split(small_df, seed=0)
    model = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    model.fit(train[CATEGORICAL_FEATURES + NUMERIC_FEATURES], train[TARGET])
    imputer = model.named_steps["pre"].named_transformers_["num"][0]
    idx = NUMERIC_FEATURES.index("cache_hit")
    assert imputer.statistics_[idx] == train["cache_hit"].median()
    unseen = val.head(5).copy()
    unseen["repo"] = "svc-brand-new"
    proba = model.predict_proba(unseen[CATEGORICAL_FEATURES + NUMERIC_FEATURES])[:, 1]
    assert proba.shape == (5,) and np.all((proba > 0) & (proba < 1))
