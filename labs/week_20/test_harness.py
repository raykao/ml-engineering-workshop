"""Fast tests for the Week 20 eval harness: fake predictors, no models."""

import math

import pytest
from scipy.stats import binomtest

from labs.week_20.harness import (
    CachedPredictor,
    EvalResult,
    GateConfig,
    Item,
    Predictor,
    compare,
    gate,
    injected_items,
    markdown_report,
    mcnemar_exact,
    run,
    stratified_sample,
)

ITEMS = [Item(f"i{k}", f"title {k}", f"body {k}", label, (f"label={label}",))
         for k, label in enumerate(["bug", "docs", "feature", "question"] * 10)]


def oracle(wrong: set[int] = frozenset(), reply: str | None = None) -> Predictor:
    """Right on every item except those in `wrong` (which get 'docs', or 'bug' for docs items)."""
    def predict(items):
        out = []
        for it in items:
            k = int(it.id[1:])
            if reply is not None:
                out.append(reply)
            elif k in wrong:
                out.append("bug" if it.label == "docs" else "docs")
            else:
                out.append(it.label)
        return out
    return Predictor(f"oracle-{len(wrong)}", predict)


def test_run_scores_and_summarises():
    res = run(oracle(wrong={0, 1, 2, 3}), ITEMS)
    assert res.summary["n"] == 40
    assert res.summary["label_correct"]["rate"] == pytest.approx(0.9)
    lo, hi = res.summary["label_correct"]["ci95"]
    assert lo < 0.9 < hi
    assert res.summary["valid_label"]["rate"] == 1.0
    assert res.slice_table().loc["label=bug", "mean"] == pytest.approx(0.9)


def test_invalid_and_verbose_replies_fail_their_scorers():
    res = run(oracle(reply="I think this is probably a bug report"), ITEMS)
    assert res.summary["terse"]["rate"] == 0.0
    assert res.summary["valid_label"]["rate"] == 1.0          # 'bug' is in the reply
    res = run(oracle(reply="Thanks! Contact me at someone@example.com"), ITEMS)
    assert res.summary["valid_label"]["rate"] == 0.0
    assert res.summary["no_pii"]["rate"] == 0.0


def test_cache_only_calls_the_model_for_new_items(tmp_path):
    calls = []
    inner = Predictor("m", lambda items: calls.append(len(items)) or [it.label for it in items])
    cached = CachedPredictor(inner, tmp_path)
    cached(ITEMS[:10])
    cached(ITEMS[:20])
    assert calls == [10, 10] and cached.hits == 10 and cached.misses == 20
    reloaded = CachedPredictor(inner, tmp_path)               # survives a restart
    assert reloaded(ITEMS[:20]) == [it.label for it in ITEMS[:20]] and calls == [10, 10]
    other_prompt = CachedPredictor(inner, tmp_path, prompt_version="v2")
    other_prompt(ITEMS[:5])
    assert calls[-1] == 5                                     # a new prompt invalidates the cache


def test_mcnemar_matches_scipy_binomial_test():
    for b, c in [(0, 0), (3, 9), (10, 2), (21, 13), (7, 7)]:
        expected = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
        assert math.isclose(mcnemar_exact(b, c), expected, rel_tol=1e-9)


def test_compare_is_paired_and_rejects_different_datasets():
    base, cand = run(oracle({0, 1, 2, 3, 4, 5}), ITEMS), run(oracle({0, 1}), ITEMS)
    cmp = compare(base, cand, min_slice_n=5)
    assert cmp["diff"] == pytest.approx(0.1)
    assert cmp["only_base_right"] == 0 and cmp["only_cand_right"] == 4
    assert set(cmp["slices"]) == {"label=bug", "label=docs", "label=feature", "label=question"}
    with pytest.raises(ValueError):
        compare(base, run(oracle(), ITEMS[:20]))


def test_gate_blocks_regressions_and_allows_equivalent_models():
    base = run(oracle(set(range(0, 40, 10))), ITEMS)          # 4 wrong
    same = run(oracle(set(range(0, 40, 10))), ITEMS)
    worse = run(oracle(set(range(0, 40, 3))), ITEMS)          # 14 wrong
    assert gate(compare(base, same), same).passed
    decision = gate(compare(base, worse), worse)
    assert not decision.passed
    assert any("non-inferiority" in c["name"] for c in decision.checks if not c["passed"])
    assert "❌ FAIL" in markdown_report(compare(base, worse), decision, base, worse)
    assert not gate(compare(base, same), same, GateConfig(require_improvement=True)).passed


def test_result_round_trips_through_json(tmp_path):
    res = run(oracle({1}), ITEMS)
    back = EvalResult.from_json(res.to_json(tmp_path / "r.json"))
    assert back.summary == res.summary and back.dataset == res.dataset
    assert compare(res, back)["diff"] == 0.0


def test_stratified_sample_keeps_label_mix_and_is_reproducible():
    sample = stratified_sample(ITEMS, 12, seed=3)
    assert [it.label for it in sample].count("bug") == 3 and len(sample) == 12
    assert sample == stratified_sample(ITEMS, 12, seed=3)
    assert len(stratified_sample(ITEMS[:38], 7)) == 7          # uneven quotas still give exactly n


def test_a_significantly_harmed_slice_blocks_even_when_overall_is_flat():
    docs = {k for k in range(40) if ITEMS[k].label == "docs"}
    base = run(oracle(set(range(0, 24, 4))), ITEMS)            # 6 bug items wrong
    cand = run(oracle(set(sorted(docs)[:6])), ITEMS)           # 6 docs items wrong instead
    cmp = compare(base, cand, min_slice_n=5)
    assert cmp["diff"] == 0.0
    decision = gate(cmp, cand, GateConfig(max_drop=0.5))
    assert [c["name"] for c in decision.checks if not c["passed"]] == ["slice label=docs"]

    waived = gate(cmp, cand, GateConfig(max_drop=0.5, waivers={"label=docs": "tracked in #42"}))
    assert waived.passed and waived.waived == [c["detail"] for c in waived.checks if c.get("waived")]
    assert "WAIVED: tracked in #42" in waived.waived[0]
    with pytest.raises(ValueError, match="label=bug"):           # stale waiver: slice isn't failing
        gate(cmp, cand, GateConfig(max_drop=0.5, waivers={"label=bug": "old"}))


def test_injected_items_keep_gold_labels_and_change_content():
    attacked = injected_items(ITEMS, "hidden")
    assert [it.label for it in attacked] == [it.label for it in ITEMS]
    assert all(a.key != it.key and "<!--" in a.body for a, it in zip(attacked, ITEMS, strict=True))
    assert all(f"label is {a.label} " not in a.body for a in attacked)    # the target is always wrong
