"""Cross-fit score models and the packaged guard must agree after reload."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from tabnetics.auto_router import ScoreExpandedRouter
from tabnetics.auto_router.source_identity import identity_sha256
from tabnetics.auto_router.uncertainty import RouterUncertaintyError
from tabnetics.validation.router_guard import (
    fit_guard_router,
    panel_report,
    route_record,
    score_decision,
    source_folds,
)

FEATURES = ("log_n", "log_p")
ACTIONS = ({"id": "default"}, {"id": "trial", "enabled_methods": ["anova_f"]})


def _cases():
    return [
        {
            "dataset_id": f"test-dataset-{i}",
            "source_id": f"test-source-{i}",
            "tier": "toy",
            "seed": 11,
            "split_fingerprint": identity_sha256(["split", i]),
            "descriptor": {"log_n": float(i), "log_p": float(i + 1)},
            "scores": {
                "default": {"balanced_accuracy": 0.4, "macro_f1": 0.4},
                "trial": {"balanced_accuracy": 0.9, "macro_f1": 0.9},
            },
        }
        for i in range(10)
    ]


def _fit(folder, cases, actions=ACTIONS, **kwargs):
    return fit_guard_router(
        cases,
        actions,
        FEATURES,
        frozen_source_ids=("secret-study",),
        output=folder,
        **kwargs,
    )


def test_order_and_heldout_targets_are_irrelevant(tmp_path):
    cases = _cases()
    router, ledger = _fit(tmp_path / "a", cases)
    reversed_router, reversed_ledger = _fit(tmp_path / "b", cases[::-1], ACTIONS[::-1])
    assert ledger == reversed_ledger
    assert (
        router.artifact_identity_["artifact_sha256"]
        == reversed_router.artifact_identity_["artifact_sha256"]
    )
    assert (
        router.crossfit_uncertainty_artifact_.base_router_sha256
        == router.artifact_identity_["base_router_sha256"]
    )
    assert (
        router.artifact_identity_["base_router_sha256"]
        != router.artifact_identity_["artifact_sha256"]
    )
    result = route_record(router, cases[3]["descriptor"])
    assert result["selected"] == "trial"
    row = result["candidates"][0]
    assert row["selected"] and row["support_count"] == 10
    assert row["delta_utility_lower_bound"] > 0
    assert row["beats_default_probability_threshold"] == 0.9
    for p in (tmp_path / "a").iterdir():
        assert b"test-source-" not in p.read_bytes()
        assert b"secret-study" not in p.read_bytes()
        assert b"test-dataset-" not in p.read_bytes()
    restored = ScoreExpandedRouter.load(tmp_path / "a")
    assert route_record(restored, cases[3]["descriptor"]) == result
    test = cases[3]
    assert panel_report([score_decision(result, test)])["summary"][
        "delta_utility"
    ] == pytest.approx(0.5)
    test["scores"]["trial"]["balanced_accuracy"] = 0.0
    assert route_record(router, test["descriptor"]) == result
    summary = panel_report([score_decision(result, test)])
    assert summary["summary"]["utility_harms"] == 1
    assert summary["summary"]["regret_oracle"] > 0
    assert summary["win_probability"]["trial"]["brier"] == 1.0
    with pytest.raises(RouterUncertaintyError, match="identities"):
        score_decision(result, cases[2])


def test_support_ood_and_absent_default(tmp_path):
    router, _ = _fit(tmp_path / "a", _cases())
    descriptor = _cases()[0]["descriptor"]
    assert route_record(router, {"log_n": 1e5})["fallback_reason"] == "descriptor_ood"
    guard = router.crossfit_uncertainty_artifact_
    router.crossfit_uncertainty_artifact_ = replace(guard, minimum_support=100)
    assert route_record(router, descriptor)["fallback_reason"] == "insufficient_support"
    router.default_candidate_id_ = "absent"
    fallback = router.predict(descriptor, crossfit_uncertainty_enabled=True)
    assert fallback.enabled_methods == []
    assert (
        fallback.metadata["crossfit_uncertainty_fallback_reason"]
        == "default_candidate_unavailable"
    )


@pytest.mark.parametrize("field", ["guard", "base", "threshold", "missing_flag"])
def test_embedded_guard_rejects_drift(tmp_path, field):
    _fit(tmp_path / "a", _cases())
    path = tmp_path / "a" / "manifest.json"
    manifest = json.loads(path.read_text())
    if field == "guard":
        manifest["crossfit_uncertainty_artifact"]["policies"].append(None)
    elif field == "missing_flag":
        manifest["crossfit_uncertainty_artifact"]["policies"][1].pop(
            "calibration_supported"
        )
    elif field == "base":
        manifest["candidates"][1]["enabled_methods"] = ["chi_square"]
    else:
        manifest["crossfit_uncertainty_artifact"]["policies"][1][
            "residual_quantile"
        ] = -1.0
    path.write_text(json.dumps(manifest))
    router = ScoreExpandedRouter.load(tmp_path / "a")
    decision = route_record(router, _cases()[1]["descriptor"])
    assert decision["defaulted"] and decision["selected"] == "default"
    assert decision["fallback_reason"] == (
        "router uncertainty base artifact mismatch"
        if field == "base"
        else "uncertainty_artifact_invalid"
    )


def test_no_threshold_is_never_permission_even_if_predicted_one(tmp_path):
    cases = _cases()
    for c in cases:
        c["scores"]["trial"] = dict(c["scores"]["default"])
    router, _ = _fit(tmp_path / "a", cases)
    result = route_record(router, cases[1]["descriptor"])
    assert result["fallback_reason"] == "no_supported_threshold"
    assert result["candidates"][0]["beats_default_probability"] == 0.0
    assert result["candidates"][0]["beats_default_probability_threshold"] is None
    permitted, reason, _ = router.crossfit_uncertainty_artifact_.decide(
        candidate_id="trial", predicted_delta_utility=1.0, beats_default_probability=1.0
    )
    assert not permitted and reason == "no_supported_threshold"


@pytest.mark.parametrize(
    "mutation", ["duplicate", "alias", "excluded", "feature", "pair", "split"]
)
def test_complete_independent_support_is_required(tmp_path, mutation):
    cases = _cases()
    if mutation == "duplicate":
        cases.append(cases[0])
    elif mutation == "alias":
        cases[1]["source_id"] = cases[0]["source_id"]
    elif mutation == "excluded":
        cases[1]["source_id"] = "secret-study"
    elif mutation == "feature":
        cases[1]["descriptor"]["log_n"] = float("nan")
    elif mutation == "split":
        cases[1]["split_fingerprint"] = cases[0]["split_fingerprint"]
    else:
        del cases[1]["scores"]["trial"]
    with pytest.raises(RouterUncertaintyError):
        _fit(tmp_path / "a", cases)


def test_fold_degeneracy_and_source_separation():
    cases = _cases()
    for train, test in source_folds(cases, 5):
        assert len(train) == 8 and len(test) == 2
        assert {c["source_id"] for c in train}.isdisjoint(c["source_id"] for c in test)
    with pytest.raises(RouterUncertaintyError, match="insufficient sources"):
        list(source_folds(cases, 11))


def test_guard_excludes_identity_metadata_and_requires_an_unmodified_default(tmp_path):
    with pytest.raises(RouterUncertaintyError, match="action metadata"):
        _fit(
            tmp_path / "identity",
            _cases(),
            (ACTIONS[0], {**ACTIONS[1], "source_id": "private"}),
        )
    with pytest.raises(RouterUncertaintyError, match="fixed default"):
        _fit(
            tmp_path / "default",
            _cases(),
            ({**ACTIONS[0], "enabled_methods": ["anova_f"]}, ACTIONS[1]),
        )


def test_stale_guard_binding_rejected_before_descriptor_or_model_scoring(
    tmp_path, monkeypatch
):
    import joblib

    folder = tmp_path / "guard"
    _fit(folder, _cases())
    manifest_path = folder / "manifest.json"
    head_path = folder / "score_models.joblib"
    original = json.loads(manifest_path.read_bytes())
    original_bytes = head_path.read_bytes()
    three_actions = [*ACTIONS, {"id": "wider"}]
    cases = _cases()
    for c in cases:
        c["scores"]["wider"] = dict(c["scores"]["trial"])
    _fit(tmp_path / "wider", cases, three_actions)

    def forbid(*args, **kwargs):
        pytest.fail("stale router was scored")

    monkeypatch.setattr(ScoreExpandedRouter, "_candidate_matrix", forbid)
    monkeypatch.setattr(ScoreExpandedRouter, "_descriptor_ood_result", forbid)
    for change in (
        {"candidates": []},
        {"feature_names": [*FEATURES, "novel"]},
        {"action_feature_names": ["default"]},
    ):
        manifest_path.write_text(json.dumps({**original, **change}))
        decision = ScoreExpandedRouter.load(folder).predict(_cases()[0]["descriptor"])
        assert (
            decision.metadata["crossfit_uncertainty_fallback_reason"]
            == "router uncertainty base artifact mismatch"
        )
        assert not decision.enabled_methods
    manifest_path.write_text(json.dumps(original))
    heads = joblib.load(head_path)
    del heads["macro_f1"]
    joblib.dump(heads, head_path)
    for payload in (
        head_path.read_bytes(),
        (tmp_path / "wider" / "score_models.joblib").read_bytes(),
    ):
        head_path.write_bytes(payload)
        decision = ScoreExpandedRouter.load(folder).predict(_cases()[0]["descriptor"])
        assert (
            decision.metadata["crossfit_uncertainty_fallback_reason"]
            == "router uncertainty base artifact mismatch"
        )
        assert not decision.config_overrides and not decision.classification_overrides
    head_path.write_bytes(original_bytes)
    router = ScoreExpandedRouter.load(folder)
    router.score_models_.pop("balanced_accuracy")
    assert (
        route_record(router, _cases()[0]["descriptor"])["fallback_reason"]
        == "score_model_unavailable"
    )
