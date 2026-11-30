"""T-AUDIT-SOURCE-01: transitive source closure and actual trainer consumers."""

import argparse
from copy import deepcopy
import json
import sys

import numpy as np
import pandas as pd
import pytest

from tabnetics.auto_router.source_identity import SCHEMA, SCOPE, SourceIdentityError, SourceLineage
from meta import train_score_expanded_router as trainer


def manifest(assignments=None, aliases=None):
    return {"schema": SCHEMA, "attestation": {"authority": "synthetic-test-fixture",
            "evidence_refs": ["synthetic unit fixture, not biological attestation"], "scope": SCOPE},
            "dataset_sources": assignments or {"a": "study-a", "b": "study-b", "c": "study-c"},
            "aliases": aliases or [["a", "a_alias"], ["a_alias", "a_derivative"]]}


def test_transitive_registry_alias_closure_resolves_all_six_audit_holdouts():
    declared = manifest({"nci60_ross": "NCI60", "colon_alon": "Alon", "leukemia_golub": "Golub"})
    declared["aliases"] = []
    lineage = SourceLineage.from_manifest(declared)
    holdouts = ["nci60_strict_holdout", "int_cdf_nci60", "int_distribution_stability_confidence",
                "int_cdf_colon", "int_low_gof_downweighting", "int_cdf_leukemia"]
    assert lineage.sources(holdouts) == {"NCI60", "Alon", "Golub"}
    assert {"nci60_ross", "colon_alon", "leukemia_golub"}.issubset(lineage.excluded_ids(holdouts))
    with pytest.raises(SourceIdentityError, match="Holdout source"):
        lineage.evidence(training_ids=["nci60_ross"], holdout_ids=["nci60_strict_holdout"])
    # Panel similarity is not silently certified as sample identity.
    with pytest.raises(SourceIdentityError, match="Unrecognized"):
        lineage.sources(["nci9_60_9class"])


def test_manifest_permutation_is_semantically_stable_but_bytes_bound(tmp_path):
    one = manifest()
    two = deepcopy(one)
    two["dataset_sources"] = dict(reversed(list(one["dataset_sources"].items())))
    two["aliases"] = [list(reversed(pair)) for pair in reversed(one["aliases"])]
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(one))
    a = SourceLineage.load(path)
    path.write_text(json.dumps(two, indent=2))
    b = SourceLineage.load(path)
    assert a.closure_sha256 == b.closure_sha256
    assert a.manifest_sha256 != b.manifest_sha256
    with pytest.raises(TypeError):
        a.source_by_dataset["a"] = "mutated"
    assert a.excluded_ids(["a_derivative"]) == ("a", "a_alias", "a_derivative")


@pytest.mark.parametrize("kind", ["unknown", "conflict", "unanchored", "self", "duplicate", "attestation", "scope", "schema"])
def test_invalid_provenance_rejected(kind):
    data = manifest()
    if kind == "unknown":
        with pytest.raises(SourceIdentityError):
            SourceLineage.from_manifest(data).sources(["not-declared"])
        return
    if kind == "conflict":
        data["dataset_sources"]["a_derivative"] = "conflicting-study"
    elif kind == "unanchored":
        data["aliases"].append(["unanchored-a", "unanchored-b"])
    elif kind == "self":
        data["aliases"].append(["a", "a"])
    elif kind == "duplicate":
        data["aliases"].append(["a_alias", "a"])
    elif kind == "attestation":
        data["attestation"]["evidence_refs"] = []
    elif kind == "scope":
        data["attestation"]["scope"] = "certified_sample_disjointness"
    else:
        data["schema"] = "unknown"
    with pytest.raises(SourceIdentityError):
        SourceLineage.from_manifest(data)


def test_duplicate_json_assignments_and_conflicting_known_lineage_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema":"a","schema":"b"}')
    with pytest.raises(SourceIdentityError, match="Duplicate"):
        SourceLineage.load(path)
    data = manifest({"nci60_ross": "NCI60", "nci60_strict_holdout": "independent"})
    data["aliases"] = []
    with pytest.raises(SourceIdentityError, match="conflicting"):
        SourceLineage.from_manifest(data)


def test_actual_trainer_exclusion_precedes_candidate_construction(tmp_path, monkeypatch):
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(manifest()))
    rows = pd.DataFrame({"dataset_id": ["a", "a_alias", "a_derivative", "b", "c"]})
    monkeypatch.setattr(trainer, "load_runs", lambda **kw: rows)
    monkeypatch.setattr(trainer, "_filter_campaigns", lambda rows, **kw: rows)
    monkeypatch.setattr(trainer, "_collect_holdout_ids", lambda *args, **kw: ("a_derivative",))
    class ReachedCandidateInput(Exception):
        pass
    def winner_frame(frame):
        assert set(frame.dataset_id) == {"b", "c"}
        raise ReachedCandidateInput
    monkeypatch.setattr(trainer, "winner_frame", winner_frame)
    monkeypatch.setattr(sys, "argv", ["router-trainer", "--source-manifest", str(path), "--report-dir", str(tmp_path / "report")])
    with pytest.raises(ReachedCandidateInput):
        trainer.main()


def test_source_folds_stable_under_rows_and_aliases_and_fail_on_too_few_sources():
    lineage = SourceLineage.from_manifest(manifest())
    args = argparse.Namespace(_source_lineage=lineage, n_splits=3, random_state=33)
    frame = pd.DataFrame({"dataset_id": ["a", "a_alias", "a_derivative", "b", "c"]})
    plan = trainer._router_fold_plan(frame, args)
    assert plan == trainer._router_fold_plan(frame.iloc[::-1], args)
    for fold in plan:
        assert not lineage.sources(fold["train_ids"]) & lineage.sources(fold["test_ids"])
    assert len([fold for fold in plan if "a" in fold["test_ids"] and "a_derivative" in fold["test_ids"]]) == 1
    with pytest.raises(SourceIdentityError):
        trainer._router_fold_plan(frame.iloc[:3], args)
    with pytest.raises(SourceIdentityError):
        trainer._apply_source_holdout_exclusion(frame, ["a", "b"], lineage)


def _tiny_training_frame():
    return pd.DataFrame([
        dict(dataset_id=dataset, source_id=source, seed=1, candidate_id=candidate,
             log_n=float(n), balanced_accuracy=0.5 + n * 0.01 + j * 0.1,
             macro_f1=0.4 + n * 0.01 + j * 0.1, beats_default=j)
        for n, (dataset, source) in enumerate([("a", "study-a"), ("a_alias", "study-a"), ("b", "study-b"), ("c", "study-c")])
        for j, candidate in enumerate(["default", "wide"])
    ])


def test_real_oof_fit_and_descriptor_ood_hold_out_whole_source(tmp_path, monkeypatch):
    lineage = SourceLineage.from_manifest(manifest())
    args = argparse.Namespace(_source_lineage=lineage, n_splits=3, random_state=33,
        n_estimators=3, min_samples_leaf=1, n_jobs=1, balanced_accuracy_weight=0.7,
        macro_f1_weight=0.3, lcb_residual_quantile=0.6, decision_threshold_grid="0",
        beats_default_probability_grid="0", support_penalty_grid="0", max_harm_gt_0_01=10,
        max_severe_harm_gt_0_03=10, min_non_default_selected=0, report_dir=str(tmp_path), report_prefix="TEST",
        descriptor_ood_z_threshold=4.0, descriptor_ood_low_quantile=0.01,
        descriptor_ood_high_quantile=0.99, descriptor_ood_max_outside_features=0)
    candidates = {name: {"support_dataset_seed_groups": 4, "action_features": {"width": float(j)}}
                  for j, name in enumerate(["default", "wide"])}
    frame = _tiny_training_frame()
    fits = []
    original_fit = trainer._fit_score_models
    def fit(family, train, **kw):
        fits.append(set(train.dataset_id))
        return original_fit(family, train, **kw)
    monkeypatch.setattr(trainer, "_fit_score_models", fit)
    summary, predictions = trainer._evaluate_family("extra_trees", frame,
        candidates_by_id=candidates, feature_names=("log_n",), action_feature_names=("width",),
        args=args, default_candidate_id="default")
    for train_ids, fold in zip(fits, summary["fold_plan"]):
        assert train_ids == set(fold["train_ids"])
        assert not lineage.sources(train_ids) & lineage.sources(fold["test_ids"])
    assert predictions.groupby("source_id").fold.nunique().max() == 1
    assert summary["evaluation_claim"].endswith("not_nested_or_frozen_confirmation")
    ood_fits = []
    original_ood = trainer._fit_descriptor_ood_gate_manifest
    def ood(fit, *args, **kwargs):
        ood_fits.append(set(fit.dataset_id))
        return original_ood(fit, *args, **kwargs)
    monkeypatch.setattr(trainer, "_fit_descriptor_ood_gate_manifest", ood)
    ood_summary, _ = trainer._descriptor_ood_lodo_report(frame, predictions, feature_names=("log_n",),
        default_candidate_id="default", candidates_by_id=candidates, selected_policy={}, args=args)
    assert ood_fits[:2] == [{"b", "c"}, {"b", "c"}]
    assert ood_summary["descriptor_fit_split_unit"] == "declared_source"
    assert np.isfinite(predictions.pred_balanced_accuracy).all()


def test_full_trainer_emits_manifest_bound_source_development_artifact(tmp_path, monkeypatch):
    rows = _tiny_training_frame()
    # Add a source-aliased holdout pair; neither may survive input exclusion.
    holdout = rows.iloc[:2].copy()
    holdout["dataset_id"] = "held_base"
    rows = pd.concat([rows, holdout], ignore_index=True)
    rows["effective_enabled_methods"] = rows.candidate_id.map({"default": ("anova_f",), "wide": ("mutual_information",)})
    rows["dataset_name"] = rows.dataset_id
    rows["domain"] = "synthetic"
    rows["effective_tier"] = "easy"
    for feature in trainer.DESCRIPTOR_NUMERIC_KEYS:
        if feature not in rows:
            rows[feature] = 0.0
    data = manifest()
    data["dataset_sources"]["held_base"] = "held-study"
    data["aliases"].append(["held_base", "held_alias"])
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(trainer, "load_runs", lambda **kw: rows)
    monkeypatch.setattr(trainer, "_filter_campaigns", lambda rows, **kw: rows)
    monkeypatch.setattr(trainer, "_collect_holdout_ids", lambda *a, **kw: ("held_alias",))
    monkeypatch.setattr(trainer, "winner_frame", lambda rows: rows)
    monkeypatch.setattr(trainer, "build_profile_overrides", lambda rows: {"V21_CURRENT_DEFAULT": {"enabled_methods": ["anova_f"]}})
    monkeypatch.setattr(trainer, "build_meta_feature_cache", lambda *a: {})
    monkeypatch.setattr(trainer, "attach_descriptors", lambda rows, descriptors: rows)
    monkeypatch.setattr(sys, "argv", ["trainer", "--source-manifest", str(path),
        "--artifact-dir", str(tmp_path / "artifact"), "--report-dir", str(tmp_path / "report"),
        "--report-prefix", "TEST", "--model-families", "extra_trees", "--n-estimators", "3",
        "--n-jobs", "1", "--n-splits", "3", "--min-candidate-group-support", "1",
        "--min-enabled-methods", "1", "--min-non-default-selected", "0",
        "--decision-threshold-grid", "0", "--beats-default-probability-grid", "0", "--support-penalty-grid", "0"])
    trainer.main()
    artifact = json.loads((tmp_path / "artifact" / "manifest.json").read_text())
    evidence = artifact["training_metadata"]["source_lineage"]
    assert evidence["manifest_sha256"] == SourceLineage.load(path).manifest_sha256
    assert "held_base" in evidence["excluded_source_closure_ids"]
    assert "held_base" not in evidence["training_dataset_sources"]
    assert evidence["n_training_sources"] == 3
    report = json.loads((tmp_path / "report" / "TEST_SUMMARY.json").read_text())
    assert report["source_lineage"] == evidence
    assert report["selected_family_summary"]["fold_plan_sha256"] == evidence["fold_plan_sha256"]
    assert "source_id" not in artifact["feature_names"]
