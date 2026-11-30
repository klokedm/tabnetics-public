"""IPSS reporting describes heuristic selection without importing error bounds."""
import numpy as np
import pytest

from tabnetics.feature_selection.methods import embedded
from tabnetics.feature_selection.registry import METHOD_REGISTRY


def options(**changes):
    values = dict(problem_type="classification", random_state=13, mrmr_max_features=5,
        prefilter_fn=lambda X, y, max_features: np.array([4, 1, 3, 0]),
        normalize_fn=lambda v: v, stability_subsample_fraction=.5,
        n_bootstrap_iterations=2, ipss_importance_model="linear_svm",
        ipss_min_c=.08, ipss_max_c=1.2, ipss_path_grid_size=2, linear_svm_max_iter=2000,
        ipss_null_shuffle_rounds=1, ipss_use_eats_threshold=False, ipss_target_fdr=.15,
        ipss_eats_exclusion_quantile=.9, ipss_eats_min_threshold=.45,
        stability_selection_threshold=.6, ipss_gate_min_classes=0, ipss_gate_min_p_over_n=0.)
    values.update(changes)
    return values


def synthetic(monkeypatch, scores, q, target=2, nulls=([.1, .2, .3, .4],), **changes):
    calls = []
    def statistics(X, y, **kwargs):
        calls.append((X.copy(), y.copy()))
        if len(calls) == 1:
            return dict(integrated_score=np.array(scores), integrated_freq=np.array(scores),
                        max_freq=np.array(scores), path_fit_counts=np.array([4., 4.]))
        part = nulls[len(calls)-2]
        return None if part is None else {"integrated_score": np.array(part)}
    monkeypatch.setattr(embedded, "estimate_ipss_statistics", statistics)
    if q is not None:
        monkeypatch.setattr(embedded, "bh_qvalues", lambda p: np.array(q))
    X = np.arange(60, dtype=float).reshape(12, 5)
    y = np.arange(12) % 2
    result, scores_out = embedded.ipss_selection(X, y, target,
        **options(ipss_null_shuffle_rounds=len(nulls), **changes))
    return result, scores_out, calls


@pytest.mark.parametrize("scores,q,target,selected,reasons,candidates,fallback", [
    ([.9,.8,.7,.1], [.01,.02,.03,.8], 2, [4,1], ["score_and_q_cutoff"]*2, (3,0), False),
    ([.9,.8,.3,.1], [.01,1.,.2,.8], 2, [4,1], ["score_and_q_cutoff","rank_top_up"], (1,0), False),
    ([.8,.7,.2,.1], [.9,.8,.9,.8], 3, [4,1,3], ["score_only_fallback"]*2+["rank_top_up"], (0,2), True),
    ([.4,.3,.2,.1], [.8,.7,.6,.5], 2, [4,1], ["rank_top_up"]*2, (0,0), True),
    ([.9,.8,.7,.1], [.01,.02,.03,.8], 7, [4,1,3,0], ["score_and_q_cutoff"]*3+["rank_top_up"], (3,0), False),
])
def test_selection_reasons_preserve_order_topup_and_truncation(monkeypatch, scores, q,
        target, selected, reasons, candidates, fallback):
    result, all_scores, calls = synthetic(monkeypatch, scores, q, target)
    assert result["selected_indices"].tolist() == selected
    provenance = result["ipss_selection_provenance"]
    assert provenance["score_only_fallback_attempted"] is fallback
    assert provenance["candidate_counts"] == dict(score_and_q_cutoff=candidates[0],
        score_only_fallback=candidates[1], ranked_pool=4)
    assert provenance["selected_features"] == [dict(feature_index=i, reason=r) for i,r in zip(selected,reasons)]
    assert provenance["selected_counts"] == {r: reasons.count(r)
        for r in ("score_and_q_cutoff", "score_only_fallback", "rank_top_up")}
    assert sum(provenance["selected_counts"].values()) == len(selected)
    expected = np.zeros(5); expected[[4,1,3,0]] = scores
    expected_q = np.ones(5); expected_q[[4,1,3,0]] = q
    np.testing.assert_array_equal(result["stability_score"], expected)
    np.testing.assert_array_equal(result["q_values"], expected_q)
    assert all_scores == dict(enumerate(expected))
    assert result["scores"] == {i: expected[i] for i in selected}
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], calls[1][0])  # Fixed observed-label pool.


@pytest.mark.parametrize("nulls,source,contributing", [
    ((), "one_minus_score_no_null_fallback", 0),
    ((None,None), "one_minus_score_no_null_fallback", 0),
    ((None,[],[.1,.2,.3,.4]), "pooled_row_permutation_tail", 1),
])
def test_null_provenance_counts_contributions_not_requests(monkeypatch, nulls, source, contributing):
    scores = np.array([.9,.8,.7,.1])
    result, _, _ = synthetic(monkeypatch, scores, None, nulls=nulls)
    meta = result["ipss_inference"]
    assert meta["status"] == "heuristic_unvalidated"
    assert meta["calibration_source"] == source
    assert meta["null_rounds_requested"] == meta["null_rounds_attempted"] == len(nulls)
    assert meta["null_rounds_contributing"] == contributing
    assert meta["fdr_control_established"] is meta["pfer_control_established"] is False
    if contributing:
        # Four pooled nulls .1,.2,.3,.4: plus-one tails .2,.2,.2,1, BH 4/15,4/15,4/15,1.
        expected = np.array([4/15,4/15,4/15,1.])
    else:
        # No usable null: BH over 1-score = .1,.2,.3,.9, yielding .4,.4,.4,.9.
        expected = np.array([.4,.4,.4,.9])
    np.testing.assert_allclose(result["q_values"][[4,1,3,0]], expected)
    report = embedded.ipss_benchmark_evaluate(result)
    assert report["inference_status"] == "heuristic_unvalidated"
    assert report["calibration_source"] == source
    assert report["selected_q_value_stats"]["fdr_estimate"] is None


def test_gated_and_empty_results_do_not_claim_calibration(monkeypatch):
    monkeypatch.setattr(embedded, "estimate_ipss_statistics", lambda *a, **k: pytest.fail("gated fit"))
    X, y = np.ones((12,5)), np.arange(12)%2
    result, scores = embedded.ipss_selection(X,y,2,**options(ipss_gate_min_classes=3))
    assert scores == {} and result["ipss_gated"]
    meta = result["ipss_inference"]
    assert meta["status"] == meta["calibration_source"] == "not_run"
    assert meta["null_rounds_attempted"] == meta["null_rounds_contributing"] == 0
    assert embedded.ipss_benchmark_evaluate(result)["inference_status"] == "not_run"
    assert embedded.ipss_selection(X[:,:0],y,2,**options()) == ({},{})


@pytest.mark.parametrize("metadata", [None, [], "validated", {},
    {"schema_version":True},
    {"schema_version":1,"status":"validated_fdr","calibration_source":"pooled_row_permutation_tail",
     "fdr_control_established":True,"pfer_control_established":True},
    {"schema_version":1,"status":np.array(["heuristic_unvalidated"]),"calibration_source":"pooled_row_permutation_tail",
     "fdr_control_established":False,"pfer_control_established":False},
    {"schema_version":1,"status":"heuristic_unvalidated","calibration_source":"unknown",
     "fdr_control_established":False,"pfer_control_established":False},
])
def test_legacy_or_malformed_provenance_never_authenticates_fdr(metadata):
    payload = dict(selected_indices=np.array([0,1]), q_values=np.array([.01,.09]), n_null_scores=100,
        ipss_inference=metadata, target_fdr=.15)
    report = embedded.ipss_benchmark_evaluate(payload)
    assert report["inference_status"] == "unqualified_legacy_or_malformed"
    assert report["calibration_source"] == "unknown"
    assert report["fdr_control_established"] is report["pfer_control_established"] is False
    assert report["selected_q_value_stats"]["mean"] == pytest.approx(.05)
    assert report["selected_q_value_stats"]["fdr_estimate"] is None


def test_actual_small_ipss_fit_is_heuristic_and_remains_structurally_unsupported():
    rng = np.random.default_rng(356)
    X = rng.normal(size=(40,5)); y = np.arange(40)%2; X[:,0] += y
    result, scores = embedded.ipss_selection(X,y,2,**options(normalize_fn=lambda v: (v-v.min())/(np.ptp(v)+1e-12)))
    assert len(result["selected_indices"]) == 2 and len(scores) == 5
    assert result["ipss_inference"]["null_rounds_contributing"] == 1
    assert sum(result["ipss_selection_provenance"]["selected_counts"].values()) == 2
    assert METHOD_REGISTRY["ipss"].structured_resampling == "unsupported"


def test_legacy_experiment_report_also_does_not_estimate_fdr(monkeypatch):
    # The old experiment module is still runnable without the core package.
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("legacy_ipss_report",
        root / "research/feature_selection/methods/embedded.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.ipss_benchmark_evaluate(dict(selected_indices=np.array([0,1]),
        q_values=np.array([.01,.09]), target_fdr=.15))
    assert report["inference_status"] == "unqualified_legacy"
    assert report["fdr_control_established"] is report["pfer_control_established"] is False
    assert report["selected_q_value_stats"]["fdr_estimate"] is None
    assert report["selected_q_value_stats"]["mean"] == pytest.approx(.05)
