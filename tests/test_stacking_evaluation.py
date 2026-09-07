"""Outer-level leakage, coverage, control, and complete-DFFS regression tests."""

import copy
import json
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from joblib import hash as content_hash
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline
from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ResamplingPolicy,
    SplitAssignment,
)
from tabnetics.pipeline.stacking import (
    DFFSStackingClassifier,
    StackingConfig,
    _digest,
    _effective_rows,
    _observe_method_execution,
    _probability_diversity,
)
from tabnetics.pipeline.stacking_evaluation import (
    StackingEvaluationError,
    _fit_contract,
    _metrics,
    evaluate_stacking_outer_cv,
    make_stacking_outer_fold_failure_receipt,
    prepare_stacking_outer_cv,
    reduce_stacking_outer_cv,
    run_stacking_outer_fold,
    validate_stacking_outer_fold_failure_receipt,
    validate_stacking_outer_fold_receipt,
)


def _config(features=3):
    return DFFSConfig(
        random_seed=17,
        fs_fraction=1.0,
        n_final_features=features,
        enabled_methods=("anova_f",),
        selection_strategy="legacy_voting",
        use_rank_prefilter=False,
        apply_cdf_transform=False,
        folding_method="none",
        model_candidates=("lr",),
        include_elastic_net_model=False,
        include_rf_model=False,
        include_knn_model=False,
        include_svm_linear_model=False,
        include_dlda_model=False,
        include_nb_model=False,
    )


def _stack(grouped=False, **kwargs):
    baseline, alternate = _config(3), _config(2)
    if grouped:
        baseline.fs_correlation_mode = alternate.fs_correlation_mode = "grouped"
    return DFFSStackingClassifier(
        estimators=(
            ("baseline", DFFSClassifier(config=baseline)),
            ("alternate", DFFSClassifier(config=alternate)),
        ),
        config=StackingConfig(
            n_splits=2,
            min_oof_rows=12,
            min_effective_rows=8,
            min_class_rows=2,
            **kwargs,
        ),
        random_state=17,
    )


def _data(rows=36):
    rng = np.random.default_rng(17)
    y = np.tile([0, 1], rows // 2)
    X = pd.DataFrame(
        {
            "row": np.arange(rows),
            "signal": rng.normal(size=rows) + 1.5 * y,
            "noise": rng.normal(size=rows),
            "other": rng.normal(size=rows),
        }
    )
    return X, y


def _context(rows, **kwargs):
    return FitResamplingContext(
        n_rows=rows, row_ids=tuple(f"subject-{j:03d}" for j in range(rows)), **kwargs
    )


def _inner_assignments(assignments):
    result = list(assignments)
    for outer in assignments:
        train = outer.train_indices
        half = len(train) // 2
        for j, (left, right) in enumerate(
            ((train[:half], train[half:]), (train[half:], train[:half]))
        ):
            result.append(
                SplitAssignment(
                    "stacking_oof",
                    f"{outer.split_id}-inner-{j}",
                    tuple(left),
                    tuple(right),
                    allow_unassigned=True,
                )
            )
    return tuple(result)


def _supplied(rows=36, assignments=None, inner=True, **kwargs):
    if assignments is None:
        half = rows // 2
        assignments = (
            SplitAssignment(
                "stacking_outer",
                "outer-a",
                tuple(range(half, rows)),
                tuple(range(half)),
            ),
            SplitAssignment(
                "stacking_outer",
                "outer-b",
                tuple(range(half)),
                tuple(range(half, rows)),
            ),
        )
    return _context(
        rows,
        policy=ResamplingPolicy(kind="supplied", **kwargs),
        supplied_splits=_inner_assignments(assignments) if inner else assignments,
    )


def _mock_rich_evidence(estimator, X, y, context, sample_weight, batches, feature_ids):
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
    contract = _fit_contract(estimator, context, y, weights)
    fallback = contract["fallback"]
    ids = ["baseline"] if fallback else ["baseline", "alternate"]
    fits = []
    for name in sorted(ids):
        for expected in contract["expected"][name]:
            ledger = _observe_method_execution(
                SimpleNamespace(), expected["fit_config"]
            )
            ledger["fit_identity_sha256"] = expected["fit_identity_sha256"]
            fits.append(
                {
                    **{
                        key: expected[key]
                        for key in (
                            "member_id",
                            "scope",
                            "split_fingerprint",
                            "configuration_sha256",
                            "seed",
                        )
                    },
                    "fit_status": "completed",
                    "fit_seconds": 0.0,
                    "method_execution": ledger,
                }
            )
    estimator.weights_ = (1.0,) if fallback else (0.75, 0.25)
    estimator._mock_ids = tuple(ids)
    plan, eligible = contract["plan"], contract["eligible"]
    return {
        "complete_fits": len(fits),
        "member_ids": ids,
        "weights": list(estimator.weights_),
        "fallback_reason": fallback,
        "config_sha256": _digest(estimator.config),
        "input_content_identity": {
            "algorithm": "joblib-sha1",
            "meaning": "content_consistency_not_source_authentication",
            "X": content_hash(X, hash_name="sha1"),
            "y": content_hash(y, hash_name="sha1"),
            "batch_labels": content_hash(batches, hash_name="sha1"),
            "feature_ids_sha256": _digest(feature_ids),
        },
        "oof_plan": None if plan is None else plan.to_metadata(),
        "oof_eligible_rows": int(eligible.sum()),
        "oof_excluded_rows": int((~eligible).sum()),
        "oof_effective_rows": _effective_rows(weights[eligible]),
        "oof_completed": fallback is None,
        "oof_training_probability_diversity": None
        if fallback
        else _probability_diversity(
            ids,
            np.full(
                (int(eligible.sum()), len(ids), len(np.unique(y))),
                1 / len(np.unique(y)),
            ),
            weights[eligible],
        ),
        "fits": fits,
        "exclusions": [],
        "member_lineage": {},
        "solver": None,
    }


@pytest.fixture
def recorded_stack(monkeypatch):
    records = []

    def fit(
        self,
        X,
        y,
        sample_weight=None,
        *,
        resampling_context=None,
        batch_labels=None,
        feature_ids=None,
    ):
        self.classes_ = np.unique(y)
        self.weights_ = (0.75, 0.25)
        self._test_context = resampling_context
        self._test_evidence = _mock_rich_evidence(
            self, X, y, resampling_context, sample_weight, batch_labels, feature_ids
        )
        records.append(
            {
                "instance": self,
                "rows": X["row"].to_numpy().copy(),
                "y": y.copy(),
                "weights": copy.deepcopy(sample_weight),
                "context": resampling_context,
                "batch": copy.deepcopy(batch_labels),
                "feature_ids": feature_ids,
                "seed": self.random_state,
            }
        )
        return self

    def probabilities(self, X, *, batch_labels=None):
        record = next(r for r in records if r["instance"] is self)
        assert not set(X["row"]) & set(record["rows"])
        record.setdefault("prediction_rows", []).append(tuple(X["row"]))
        record["prediction_batch"] = copy.deepcopy(batch_labels)
        positive = 0.1 + 0.8 / (1 + np.exp(-X["signal"].to_numpy()))
        other = 0.2 + 0.6 / (1 + np.exp(X["signal"].to_numpy() + 0.1))
        cube = np.stack(
            [
                np.column_stack([1 - positive, positive]),
                np.column_stack([1 - other, other]),
            ],
            axis=1,
        )
        return self._mock_ids, cube[:, : len(self._mock_ids)]

    monkeypatch.setattr(DFFSStackingClassifier, "fit", fit)
    monkeypatch.setattr(
        DFFSStackingClassifier, "_aligned_member_probabilities", probabilities
    )
    monkeypatch.setattr(
        DFFSStackingClassifier,
        "evidence_",
        property(lambda self: copy.deepcopy(self._test_evidence)),
    )
    return records


def test_entire_stack_refit_controls_share_one_universe_and_defensive_evidence(
    recorded_stack,
):
    X, y = _data()
    prototype = _stack()
    result = evaluate_stacking_outer_cv(
        prototype, X, y, n_splits=3, resampling_context=_context(len(y))
    )
    evidence = result.to_dict()
    assert len(recorded_stack) == 3
    assert len({id(r["instance"]) for r in recorded_stack}) == 3
    assert all(
        r["instance"] is not prototype and len(r["rows"]) == 24 for r in recorded_stack
    )
    assert all(len(r["prediction_rows"]) == 1 for r in recorded_stack)
    assert not hasattr(prototype, "classes_")
    assert evidence["completed_folds"] == evidence["expected_folds"] == 3
    assert evidence["complete_fits"] == 18
    assert evidence["coverage"]["eligible_rows"] == 36
    assert evidence["metrics"]["learned_stack"] != evidence["metrics"]["uniform"]
    assert evidence["metrics"]["uniform"] != evidence["metrics"]["fixed_baseline"]
    for fold in evidence["folds"]:
        diversity = fold["untouched_outer_probability_diversity"]
        assert diversity["eligible_rows"] == fold["test_rows"]
        assert diversity["pair_count"] == 1
        assert 0 <= diversity["mean_pair_total_variation"] <= 1
    assert all(
        f["control_training_universe"] == "same_outer_training_full_refit_members"
        for f in evidence["folds"]
    )
    evidence["folds"][0]["stack_evidence"]["training_rows"] = -999
    assert result.evidence_["folds"][0]["stack_evidence"]["training_rows"] == 24
    with pytest.raises(FrozenInstanceError):
        result._payload_json = "changed"
    serialized = json.dumps(result.to_dict())
    assert "subject-" not in serialized
    assert all(
        key not in serialized
        for key in ['"train_indices"', '"test_indices"', '"probabilities"', '"row_ids"']
    )


def test_outer_heldout_label_mutation_cannot_change_ancestor_fit(recorded_stack):
    X, y = _data()
    context = _supplied()
    first = evaluate_stacking_outer_cv(
        _stack(), X, y, resampling_context=context, n_splits=2
    )
    original = recorded_stack[0]
    changed = y.copy()
    changed[:18] = 1 - changed[:18]
    second = evaluate_stacking_outer_cv(
        _stack(), X, changed, resampling_context=context, n_splits=2
    )
    after = recorded_stack[2]
    np.testing.assert_array_equal(original["rows"], after["rows"])
    np.testing.assert_array_equal(original["y"], after["y"])
    assert original["context"].fingerprint == after["context"].fingerprint
    assert original["seed"] == after["seed"]
    assert (
        first.to_dict()["folds"][0]["stack_evidence"]
        == second.to_dict()["folds"][0]["stack_evidence"]
    )
    assert (
        first.to_dict()["folds"][0]["metrics"]
        != second.to_dict()["folds"][0]["metrics"]
    )


@pytest.mark.parametrize("supplied", [False, True])
def test_caller_row_identity_permutation_preserves_fits_and_metrics(
    recorded_stack, supplied
):
    X, y = _data()
    context = _supplied() if supplied else _context(len(y))
    before = evaluate_stacking_outer_cv(
        _stack(), X, y, n_splits=2, resampling_context=context
    ).to_dict()
    order = np.random.default_rng(29).permutation(len(y))
    after = evaluate_stacking_outer_cv(
        _stack(),
        X.iloc[order],
        y[order],
        n_splits=2,
        resampling_context=context.take(order),
    ).to_dict()
    assert before["metrics"] == after["metrics"]
    assert before["coverage"] == after["coverage"]
    for left, right in zip(recorded_stack[:2], recorded_stack[2:]):
        np.testing.assert_array_equal(left["rows"], right["rows"])
        np.testing.assert_array_equal(left["y"], right["y"])
        assert left["seed"] == right["seed"]


@pytest.mark.parametrize("explicit", [False, True])
def test_context_weights_batch_labels_and_feature_ids_preserved(
    recorded_stack, explicit
):
    X, y = _data()
    weights = np.linspace(0, 2, len(y))
    batches = np.array([f"batch-{j % 3}" for j in range(len(y))])
    context = _context(len(y), sample_weights=weights, batch_ids=batches)
    result = evaluate_stacking_outer_cv(
        _stack(grouped=True),
        X,
        y,
        n_splits=3,
        resampling_context=context,
        sample_weight=weights if explicit else None,
        batch_labels=batches,
        feature_ids=tuple(X.columns),
    )
    for record in recorded_stack:
        rows = record["rows"].astype(int)
        np.testing.assert_array_equal(record["weights"], weights[rows])
        np.testing.assert_array_equal(record["batch"], batches[rows])
        assert tuple(record["context"].sample_weights) == tuple(weights[rows])
        assert record["feature_ids"] == tuple(X.columns)
        test_rows = np.array(record["prediction_rows"][0], dtype=int)
        np.testing.assert_array_equal(record["prediction_batch"], batches[test_rows])
    assert result.to_dict()["context"]["sample_weights_consumed"]


def test_group_and_patient_boundaries_not_downgraded(recorded_stack):
    X, y = _data(48)
    groups = np.repeat(np.arange(12), 4)
    context = _context(
        len(y),
        groups=groups,
        patient_ids=groups,
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups", "patient_ids")
        ),
    )
    evidence = evaluate_stacking_outer_cv(
        _stack(), X, y, n_splits=3, resampling_context=context
    ).to_dict()
    for record in recorded_stack:
        train = record["rows"].astype(int)
        test = np.array(record["prediction_rows"][0], dtype=int)
        assert not set(groups[train]) & set(groups[test])
        assert record["context"].policy.kind == "stratified_group"
        assert record["context"].parent_split_fingerprint
    assert all(
        f["split"]["audit"]["identity_overlap_counts"]
        == {"groups": 0, "patient_ids": 0}
        for f in evidence["folds"]
    )


def test_temporal_prefix_is_explicit_and_same_across_controls(recorded_stack):
    X, y = _data(48)
    context = _context(
        len(y),
        timestamps=tuple(np.repeat(np.arange(24), 2)),
        policy=ResamplingPolicy(kind="blocked_temporal", temporal_gap=1),
    )
    with pytest.raises(StackingEvaluationError):
        evaluate_stacking_outer_cv(_stack(), X, y, resampling_context=context)
    assert not recorded_stack
    evidence = evaluate_stacking_outer_cv(
        _stack(temporal_coverage="forward_prefix"),
        X,
        y,
        resampling_context=context,
        temporal_coverage="forward_prefix",
    ).to_dict()
    assert evidence["coverage"]["eligible_rows"] == 36
    assert evidence["coverage"]["excluded_rows"] == 12
    for record in recorded_stack:
        train = record["rows"].astype(int)
        test = np.array(record["prediction_rows"][0], dtype=int)
        assert max(np.asarray(context.timestamps)[train]) + 1 < min(
            np.asarray(context.timestamps)[test]
        )


@pytest.mark.parametrize("kind", ["missing", "duplicate", "overlap", "wrong_scope"])
def test_invalid_outer_assignments_fail_before_any_fit(recorded_stack, kind):
    half = 18
    first = SplitAssignment(
        "stacking_outer", "a", tuple(range(half, 36)), tuple(range(half))
    )
    if kind == "missing":
        assignments = (first,)
    elif kind == "duplicate":
        assignments = (
            first,
            SplitAssignment(
                "stacking_outer", "b", first.train_indices, first.test_indices
            ),
        )
    elif kind == "overlap":
        assignments = (
            SplitAssignment(
                "stacking_outer", "a", tuple(range(half + 1)), tuple(range(half, 36))
            ),
        )
    else:
        assignments = (
            SplitAssignment("other", "a", first.train_indices, first.test_indices),
        )
    X, y = _data()
    with pytest.raises(StackingEvaluationError) as error:
        evaluate_stacking_outer_cv(
            _stack(), X, y, resampling_context=_supplied(assignments=assignments)
        )
    assert not recorded_stack
    assert error.value.evidence_["status"] == "failed"
    assert "metrics" not in error.value.evidence_


@pytest.mark.parametrize(
    "failure", ["test_mass", "train_class_mass", "missing_train_class"]
)
def test_weight_and_class_preflight_is_global_before_any_fit(recorded_stack, failure):
    X, y = _data()
    weights = np.ones(len(y))
    if failure == "test_mass":
        weights[:18] = 0
    elif failure == "train_class_mass":
        weights[18:][y[18:] == 1] = 0
    else:
        y[18:] = 0
    context = _supplied()
    context = FitResamplingContext(
        n_rows=36,
        row_ids=context.row_ids,
        policy=context.policy,
        supplied_splits=context.supplied_splits,
        sample_weights=weights,
    )
    with pytest.raises(StackingEvaluationError):
        evaluate_stacking_outer_cv(_stack(), X, y, resampling_context=context)
    assert not recorded_stack


@pytest.mark.parametrize("cap", [0, True, 1.5, 63])
def test_outer_budget_fails_before_fit(recorded_stack, cap):
    X, y = _data()
    with pytest.raises(StackingEvaluationError):
        evaluate_stacking_outer_cv(_stack(), X, y, n_splits=2, max_complete_fits=cap)
    assert not recorded_stack


@pytest.mark.parametrize(
    "failure",
    [
        "baseline",
        "nan",
        "negative",
        "normalization",
        "shape",
        "classes",
        "weights",
        "actual_budget",
    ],
)
def test_invalid_member_outputs_fail_whole_operation(
    recorded_stack, monkeypatch, failure
):
    original = DFFSStackingClassifier._aligned_member_probabilities

    def bad(self, X, **kwargs):
        ids, cube = original(self, X, **kwargs)
        if failure == "baseline":
            ids = ("not_baseline", "alternate")
        if failure == "nan":
            cube[0, 0, 0] = np.nan
        if failure == "negative":
            cube[0, 0] = [-0.1, 1.1]
        if failure == "normalization":
            cube *= 2
        if failure == "shape":
            cube = cube[:-1]
        if failure == "classes":
            self.classes_ = np.array([0, 2])
        if failure == "weights":
            self.weights_ = (2.0, -1.0)
        return ids, cube

    if failure == "actual_budget":
        monkeypatch.setattr(
            DFFSStackingClassifier,
            "evidence_",
            property(lambda self: {"complete_fits": 33}),
        )
    else:
        monkeypatch.setattr(
            DFFSStackingClassifier, "_aligned_member_probabilities", bad
        )
    X, y = _data()
    with pytest.raises(StackingEvaluationError) as raised:
        evaluate_stacking_outer_cv(_stack(), X, y)
    assert raised.value.evidence_["completed_folds"] == 0
    assert "metrics" not in raised.value.evidence_
    evidence = raised.value.evidence_
    evidence["status"] = "completed"
    assert raised.value.evidence_["status"] == "failed"


def test_unexpected_later_fit_failure_does_not_emit_partial_scorecard(
    recorded_stack, monkeypatch
):
    original = DFFSStackingClassifier.fit

    def sometimes(self, *args, **kwargs):
        if len(recorded_stack) == 1:
            raise RuntimeError("sensitive-row-identifier")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DFFSStackingClassifier, "fit", sometimes)
    X, y = _data()
    with pytest.raises(StackingEvaluationError) as raised:
        evaluate_stacking_outer_cv(_stack(), X, y)
    evidence = raised.value.evidence_
    assert evidence["completed_folds"] == 1
    assert evidence["complete_fits_is_lower_bound"] is True
    assert evidence["unreported_failed_stack_fit_work_possible"] is True
    assert "metrics" not in evidence and "folds" not in evidence
    assert "sensitive-row-identifier" not in json.dumps(evidence)


def test_weighted_metrics_and_missing_class_are_explicit():
    encoded = np.array([0, 0, 1, 1])
    probabilities = np.array([[0.9, 0.1], [0.1, 0.9], [0.6, 0.4], [0.2, 0.8]])
    metrics = _metrics(encoded, probabilities, np.array([3.0, 1, 2, 2]), 1e-12)
    assert metrics["balanced_accuracy"] == pytest.approx((0.75 + 0.5) / 2)
    assert metrics["worst_class_recall"] == 0.5
    assert metrics["log_loss"] == pytest.approx(
        -np.dot([3, 1, 2, 2], np.log([0.9, 0.1, 0.4, 0.8])) / 8
    )
    missing = _metrics(encoded, probabilities, np.array([3.0, 1, 0, 0]), 1e-12)
    assert missing["per_class_recall"] == [0.75, None]
    assert missing["scored_class_count"] == 1


def test_real_supplied_outer_without_inner_scopes_rejects(monkeypatch):
    X, y = _data(48)
    calls = []
    monkeypatch.setattr(DFFSClassifier, "fit", lambda *args, **kwargs: calls.append(1))
    with pytest.raises(StackingEvaluationError):
        evaluate_stacking_outer_cv(
            _stack(), X, y, n_splits=2, resampling_context=_supplied(48, inner=False)
        )
    assert not calls


@pytest.mark.parametrize("grouped", [False, True])
def test_real_complete_dffs_outer_refits_use_named_raw_inputs(monkeypatch, grouped):
    X, y = _data(96)
    context = _context(len(y))
    if grouped:
        context = _context(
            len(y),
            groups=tuple(np.repeat(np.arange(24), 4)),
            policy=ResamplingPolicy(
                kind="stratified_group", enforced_boundaries=("groups",)
            ),
        )
    fit_rows = []
    outer_universes = []
    original = DFFSClassifier.fit
    original_stack = DFFSStackingClassifier.fit

    def observed_stack(self, raw, labels, **kwargs):
        outer_universes.append(set(raw["row"]))
        return original_stack(self, raw, labels, **kwargs)

    def observed(self, raw, labels, **kwargs):
        assert isinstance(raw, pd.DataFrame)
        assert tuple(raw.columns) == tuple(X.columns)
        assert set(raw["row"]).issubset(outer_universes[-1])
        np.testing.assert_array_equal(labels, y[raw["row"].to_numpy(dtype=int)])
        fit_rows.append((tuple(raw["row"]), kwargs["resampling_context"]))
        return original(self, raw, labels, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "evaluation-oriented pipeline entry called during train-only fit"
        )

    monkeypatch.setattr(DFFSClassifier, "fit", observed)
    monkeypatch.setattr(DFFSStackingClassifier, "fit", observed_stack)
    monkeypatch.setattr(DistributionFeatureSelectionPipeline, "run", forbidden)
    monkeypatch.setattr(
        DistributionFeatureSelectionPipeline, "run_pre_split", forbidden
    )
    evidence = evaluate_stacking_outer_cv(
        _stack(), X, y, n_splits=3, resampling_context=context
    ).to_dict()
    assert evidence["status"] == "completed" and evidence["complete_fits"] == len(
        fit_rows
    )
    assert len(fit_rows) == 18
    for fold in evidence["folds"]:
        final_rows = [
            rows
            for rows, ctx in fit_rows
            if ctx.parent_split_fingerprint == fold["split"]["fingerprint"]
        ]
        assert len(final_rows) == 2 and len(final_rows[0]) == 64
        assert set(final_rows[0]) == set(final_rows[1])
    assert all(
        0 <= values["balanced_accuracy"] <= 1 for values in evidence["metrics"].values()
    )


def test_reversed_actual_class_columns_are_explicitly_aligned(
    recorded_stack, monkeypatch
):
    X, y = _data()
    expected = evaluate_stacking_outer_cv(_stack(), X, y).to_dict()["metrics"]
    original = DFFSStackingClassifier._aligned_member_probabilities

    def reversed_columns(self, X, **kwargs):
        ids, cube = original(self, X, **kwargs)
        self.classes_ = self.classes_[::-1]
        return ids, cube[:, :, ::-1]

    monkeypatch.setattr(
        DFFSStackingClassifier, "_aligned_member_probabilities", reversed_columns
    )
    actual = evaluate_stacking_outer_cv(_stack(), X, y).to_dict()["metrics"]
    assert actual == expected


@pytest.mark.parametrize("failure", ["hole", "gap", "partial_block"])
def test_supplied_temporal_metadata_does_not_excuse_holes_or_gap(
    recorded_stack, failure
):
    X, y = _data(24)
    timestamps = np.repeat(np.arange(12), 2)
    if failure == "hole":
        assignments = (
            SplitAssignment(
                "stacking_outer",
                "a",
                tuple(range(6)),
                tuple(range(8, 14)),
                allow_unassigned=True,
            ),
            SplitAssignment(
                "stacking_outer",
                "b",
                tuple(range(14)),
                tuple(range(16, 24)),
                allow_unassigned=True,
            ),
        )
    elif failure == "gap":
        assignments = (
            SplitAssignment(
                "stacking_outer",
                "a",
                tuple(range(8)),
                tuple(range(8, 24)),
                allow_unassigned=True,
            ),
        )
    else:
        assignments = (
            SplitAssignment(
                "stacking_outer",
                "a",
                tuple(range(6)),
                tuple(range(9, 24)),
                allow_unassigned=True,
            ),
        )
    context = _context(
        24,
        timestamps=timestamps,
        policy=ResamplingPolicy(
            kind="supplied", enforce_temporal_order=True, temporal_gap=1
        ),
        supplied_splits=assignments,
    )
    with pytest.raises(StackingEvaluationError):
        evaluate_stacking_outer_cv(
            _stack(),
            X,
            y,
            resampling_context=context,
            temporal_coverage="forward_prefix",
        )
    assert not recorded_stack


@pytest.mark.parametrize("location", ["probabilities", "weights"])
def test_extended_precision_negative_is_rejected_before_float_conversion(
    recorded_stack, monkeypatch, location
):
    negative = -np.nextafter(np.longdouble(0), np.longdouble(1))
    original = DFFSStackingClassifier._aligned_member_probabilities

    def invalid(self, X, **kwargs):
        ids, cube = original(self, X, **kwargs)
        if location == "probabilities":
            cube = cube.astype(np.longdouble)
            cube[0, 0] = [negative, 1]
        else:
            self.weights_ = np.array([negative, 1], dtype=np.longdouble)
        return ids, cube

    monkeypatch.setattr(
        DFFSStackingClassifier, "_aligned_member_probabilities", invalid
    )
    X, y = _data()
    with pytest.raises(StackingEvaluationError):
        evaluate_stacking_outer_cv(_stack(), X, y)


def test_source_mutation_fails_without_partial_scorecard(recorded_stack, monkeypatch):
    from tabnetics.pipeline import stacking_evaluation

    calls = []

    def identity():
        calls.append(1)
        return {"source": "initial" if len(calls) == 1 else "changed"}

    monkeypatch.setattr(stacking_evaluation, "_source_identity", identity)
    X, y = _data()
    with pytest.raises(StackingEvaluationError, match="outer_source_changed") as raised:
        evaluate_stacking_outer_cv(_stack(), X, y)
    assert raised.value.evidence_["completed_folds"] == 0
    assert not recorded_stack  # Resumable worker checks stale source before fitting.
    assert "metrics" not in raised.value.evidence_


def test_real_explicit_array_feature_ids_share_grouped_outer_schema():
    X, y = _data(96)
    context = _context(len(y))
    named = evaluate_stacking_outer_cv(
        _stack(grouped=True), X, y, n_splits=2, resampling_context=context
    ).to_dict()
    array = evaluate_stacking_outer_cv(
        _stack(grouped=True),
        X.to_numpy(),
        y,
        n_splits=2,
        resampling_context=context,
        feature_ids=tuple(X.columns),
    ).to_dict()
    assert array["metrics"] == named["metrics"]
    assert array["coverage"] == named["coverage"]
    assert array["complete_fits"] == 12


def test_explicit_feature_ids_reject_mixed_legacy_members_before_fit(recorded_stack):
    X, y = _data()
    with pytest.raises(StackingEvaluationError, match="outer_explicit_feature_ids"):
        evaluate_stacking_outer_cv(
            _stack(), X.to_numpy(), y, feature_ids=tuple(X.columns)
        )
    assert not recorded_stack


def test_reported_failed_stack_work_is_counted_exactly(recorded_stack, monkeypatch):
    original = DFFSStackingClassifier.fit

    def sometimes(self, *args, **kwargs):
        if len(recorded_stack) == 1:
            self._failure_json_ = json.dumps(
                {"complete_fits_started": 2, "status": "failed"}
            )
            raise RuntimeError("base fit failed")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DFFSStackingClassifier, "fit", sometimes)
    X, y = _data()
    with pytest.raises(StackingEvaluationError) as raised:
        evaluate_stacking_outer_cv(_stack(), X, y)
    evidence = raised.value.evidence_
    assert evidence["complete_fits"] == 8
    assert evidence["failed_stack_complete_fits_started"] == 2
    assert evidence["complete_fits_is_lower_bound"] is False
    assert evidence["unreported_failed_stack_fit_work_possible"] is False


def _worker_receipts(X, y, **kwargs):
    prepared = prepare_stacking_outer_cv(_stack(), X, y, **kwargs)
    return prepared, [
        run_stacking_outer_fold(prepared, job["fold_ordinal"])
        for job in prepared.evidence_["expected_jobs"]
    ]


def _resign(receipt):
    receipt["checksum_sha256"] = _digest(
        {key: value for key, value in receipt.items() if key != "checksum_sha256"}
    )


def test_worker_reducer_matches_sequential_and_pooled_unequal_multiclass(
    recorded_stack, monkeypatch
):
    X, _ = _data()
    y = np.tile([0, 1, 2], 12)
    weights = np.linspace(0.1, 200, len(y))
    weights[0] = 0
    tests = (tuple(range(6)), tuple(range(6, 18)), tuple(range(18, 36)))
    assignments = tuple(
        SplitAssignment(
            "stacking_outer",
            f"fold-{j}",
            tuple(i for i in range(36) if i not in test),
            test,
        )
        for j, test in enumerate(tests)
    )
    context = _context(
        len(y),
        sample_weights=weights,
        policy=ResamplingPolicy(kind="supplied"),
        supplied_splits=_inner_assignments(assignments),
    )

    def cube_for(frame):
        rows = frame["row"].to_numpy(dtype=int)
        first = np.array([[0.6, 0.3, 0.1], [0.1, 0.7, 0.2], [0.3, 0.5, 0.2]])[rows % 3]
        second = np.roll(first, 1, axis=1)
        return np.stack((first, second), axis=1)

    def predictions(self, frame, **kwargs):
        assert not set(frame["row"]) & set(
            next(
                record["rows"]
                for record in recorded_stack
                if record["instance"] is self
            )
        )
        return ("baseline", "alternate"), cube_for(frame)

    monkeypatch.setattr(
        DFFSStackingClassifier, "_aligned_member_probabilities", predictions
    )
    sequential = evaluate_stacking_outer_cv(
        _stack(), X, y, resampling_context=context
    ).to_dict()
    prepared, receipts = _worker_receipts(X, y, resampling_context=context)
    reduced = reduce_stacking_outer_cv(prepared, receipts[::-1]).to_dict()
    assert sequential["metrics"] == reduced["metrics"]
    assert sequential["coverage"] == reduced["coverage"]
    assert sequential["complete_fits"] == reduced["complete_fits"] == 18
    cube = cube_for(X)
    controls = {
        "learned_stack": np.einsum("nmc,m->nc", cube, [0.75, 0.25]),
        "uniform": cube.mean(axis=1),
        "fixed_baseline": cube[:, 0],
    }
    for arm, probability in controls.items():
        expected = _metrics(y, probability, weights, 1e-12)
        for metric in (
            "balanced_accuracy",
            "macro_f1",
            "worst_class_recall",
            "log_loss",
        ):
            assert reduced["metrics"][arm][metric] == pytest.approx(
                expected[metric], rel=1e-12, abs=1e-12
            )
    for before, after in zip(recorded_stack[:3], recorded_stack[3:]):
        assert before["seed"] == after["seed"]
        assert before["context"].fingerprint == after["context"].fingerprint
        np.testing.assert_array_equal(before["rows"], after["rows"])
        np.testing.assert_array_equal(before["weights"], after["weights"])
    assert prepared.evidence_["global_weight_scale"] == 200
    # Large fold-mass differences cannot be erased by equal fold averaging.
    assert reduced["metrics"]["fixed_baseline"]["log_loss"] != pytest.approx(
        np.mean(
            [
                receipt["fold"]["metrics"]["fixed_baseline"]["log_loss"]
                for receipt in receipts
            ]
        )
    )


@pytest.mark.parametrize("kind", ["missing", "duplicate", "extra", "failed"])
def test_reducer_requires_exact_successful_job_set(recorded_stack, kind):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    if kind == "missing":
        receipts.pop()
    elif kind == "duplicate":
        receipts.append(copy.deepcopy(receipts[0]))
    elif kind == "extra":
        receipts[-1]["fold_ordinal"] = 3
        _resign(receipts[-1])
    else:
        receipts[-1]["status"] = "failed"
        _resign(receipts[-1])
    with pytest.raises(StackingEvaluationError) as raised:
        reduce_stacking_outer_cv(prepared, receipts)
    assert "metrics" not in raised.value.evidence_


@pytest.mark.parametrize(
    "kind",
    [
        "checksum",
        "source",
        "evaluation",
        "job",
        "classes",
        "split",
        "rows",
        "mass",
        "support",
        "negative",
        "shape",
        "loss",
        "arm",
        "payload",
        "unknown",
        "member",
    ],
)
def test_receipt_tampering_rejected_even_with_recomputed_checksum(recorded_stack, kind):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    receipt = receipts[0]
    if kind == "checksum":
        receipt["checksum_sha256"] = "0" * 64
    elif kind in {"evaluation", "job"}:
        receipt[f"{kind}_identity_sha256"] = "0" * 64
    elif kind == "source":
        receipt["source_sha256"] = {}
    elif kind == "classes":
        receipt["class_order_sha256"] = "0" * 64
    elif kind == "split":
        receipt["fold"]["split"]["fingerprint"] = "changed"
    elif kind == "rows":
        receipt["fold"]["test_rows"] += 1
    elif kind == "mass":
        receipt["additive"]["uniform"]["weight_mass"] *= 2
    elif kind == "support":
        receipt["additive"]["uniform"]["confusion"][0][0] += 1
    elif kind == "negative":
        receipt["additive"]["uniform"]["confusion"][0][0] = -1
    elif kind == "shape":
        receipt["additive"]["uniform"]["confusion"] = [[1]]
    elif kind == "loss":
        receipt["additive"]["uniform"]["loss_numerator"] = -1
    elif kind == "arm":
        del receipt["additive"]["uniform"]
    elif kind == "payload":
        receipt["fold"]["stack_evidence"]["row_ids"] = ["private-subject"]
    elif kind == "unknown":
        receipt["fold"]["unexpected"] = 42
    elif kind == "member":
        receipt["fold"]["member_ids"] = ["invented"]
    if kind != "checksum":
        _resign(receipt)
    with pytest.raises(StackingEvaluationError):
        reduce_stacking_outer_cv(prepared, receipts)


@pytest.mark.parametrize(
    "kind", ["X", "y", "config", "manifest", "weights", "environment"]
)
def test_receipts_bind_actual_inputs_and_config_without_external_manifest(
    recorded_stack, kind, monkeypatch
):
    X, y = _data()
    _, receipts = _worker_receipts(X, y)
    estimator, kwargs = _stack(), {}
    if kind == "X":
        X.loc[0, "noise"] += 1
    elif kind == "y":
        y[0] = 1 - y[0]
    elif kind == "config":
        estimator.random_state = 83
    elif kind == "manifest":
        kwargs["identity_manifest"] = {"environment_sha256": "another"}
    elif kind == "environment":
        from tabnetics.pipeline import stacking_evaluation

        monkeypatch.setattr(stacking_evaluation, "version", lambda name: "changed")
    else:
        kwargs["sample_weight"] = np.linspace(1, 2, len(y))
    changed = prepare_stacking_outer_cv(estimator, X, y, **kwargs)
    with pytest.raises(StackingEvaluationError, match="identity"):
        reduce_stacking_outer_cv(changed, receipts)


def test_prepared_and_receipt_are_aggregate_and_defensive(recorded_stack):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y, resampling_context=_context(len(y)))
    public = prepared.evidence_
    public["expected_jobs"].clear()
    assert len(prepared.evidence_["expected_jobs"]) == 3
    text = json.dumps([prepared.evidence_, receipts])
    assert "subject-" not in text
    for field in (
        '"row_ids"',
        '"labels"',
        '"probabilities"',
        '"predictions"',
        '"train_indices"',
        '"test_indices"',
    ):
        assert field not in text
    assert all(
        set(receipt["additive"]) == {"learned_stack", "uniform", "fixed_baseline"}
        for receipt in receipts
    )


def test_worker_failure_keeps_exact_work_and_sanitizes_static_looking_error(
    recorded_stack, monkeypatch
):
    def failure(self, *args, **kwargs):
        self._failure_json_ = json.dumps(
            {
                "status": "failed",
                "complete_fits_started": 2,
                "fits": [{"fit_status": "failed"}],
            }
        )
        raise ValueError("outer_private_patient_secret")

    monkeypatch.setattr(DFFSStackingClassifier, "fit", failure)
    X, y = _data()
    prepared = prepare_stacking_outer_cv(_stack(), X, y)
    with pytest.raises(StackingEvaluationError) as raised:
        run_stacking_outer_fold(prepared, 1)
    evidence = raised.value.evidence_
    assert evidence["complete_fits"] == 2
    assert evidence["complete_fits_is_lower_bound"] is False
    assert (
        evidence["job_identity_sha256"]
        == prepared.evidence_["expected_jobs"][1]["job_identity_sha256"]
    )
    assert evidence["failed_stack_evidence"]["fits"] == []
    assert evidence["failed_stack_evidence"]["missing_or_invalid_fit_ledgers"] == 2
    assert "private_patient" not in json.dumps(evidence) + str(raised.value)


def test_worker_failure_receipt_preserves_only_validated_aggregate_work(
    recorded_stack, monkeypatch
):
    def failure(self, *args, **kwargs):
        self._failure_json_ = json.dumps(
            {
                "status": "failed",
                "complete_fits_started": 2,
                "fits": [{"fit_status": "failed"}],
            }
        )
        raise ValueError("private_patient_secret")

    monkeypatch.setattr(DFFSStackingClassifier, "fit", failure)
    X, y = _data()
    prepared = prepare_stacking_outer_cv(_stack(), X, y)
    with pytest.raises(StackingEvaluationError) as raised:
        run_stacking_outer_fold(prepared, 1)
    receipt = make_stacking_outer_fold_failure_receipt(
        prepared, 1, raised.value
    )
    validated = validate_stacking_outer_fold_failure_receipt(prepared, receipt)
    assert validated == receipt
    assert validated["status"] == "failed"
    assert validated["evidence"]["complete_fits"] == 2
    projection = validated["evidence"]["failed_stack_evidence"]
    assert projection["fits"] == []
    assert projection["missing_or_invalid_fit_ledgers"] == 2
    assert "private_patient" not in json.dumps(validated)

    for mutation in (
        lambda value: value["evidence"].__setitem__("labels", [0, 1]),
        lambda value: value["evidence"].__setitem__("complete_fits", 0),
        lambda value: value["evidence"]["failed_stack_evidence"].__setitem__(
            "missing_or_invalid_fit_ledgers", 0
        ),
    ):
        tampered = copy.deepcopy(receipt)
        mutation(tampered)
        tampered["checksum_sha256"] = _digest(
            {key: item for key, item in tampered.items() if key != "checksum_sha256"}
        )
        with pytest.raises(ValueError):
            validate_stacking_outer_fold_failure_receipt(prepared, tampered)


def test_worker_preserves_aggregate_method_observer_ledger(recorded_stack):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    result = reduce_stacking_outer_cv(prepared, receipts).to_dict()
    for fold in result["folds"]:
        fits = fold["stack_evidence"]["fits"]
        assert len(fits) == 6
        for fit in fits:
            ledger = fit["method_execution"]
            assert ledger["requested_methods"] == ["anova_f"]
            assert ledger["observed_terminal_count"] == 0
            assert ledger["unobserved_result_count"] == 1
            assert ledger["outcomes"][0]["scientific_interpretation"] == "unobserved"


@pytest.mark.parametrize("kind", ["diversity", "duration", "weight_summary"])
def test_receipt_secondary_evidence_semantics_checked(recorded_stack, kind):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    fold = receipts[0]["fold"]
    if kind == "diversity":
        fold["untouched_outer_probability_diversity"]["pairs"][0][
            "weighted_mean_total_variation"
        ] = -1
    elif kind == "duration":
        fold["fit_and_predict_seconds"] = -1
    else:
        fold["test_weight_summary"]["positive_weight_rows"] = 0
    _resign(receipts[0])
    with pytest.raises(StackingEvaluationError):
        reduce_stacking_outer_cv(prepared, receipts)


def test_missing_receipt_work_is_explicit_lower_bound(recorded_stack):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    with pytest.raises(StackingEvaluationError) as raised:
        reduce_stacking_outer_cv(prepared, receipts[:1])
    evidence = raised.value.evidence_
    assert evidence["missing_fold_ordinals"] == [1, 2]
    assert evidence["complete_fits"] == 6
    assert evidence["complete_fits_is_lower_bound"] is True


def test_worker_rejects_mutated_in_memory_prepared_inputs_before_fit(recorded_stack):
    X, y = _data()
    prepared = prepare_stacking_outer_cv(_stack(), X, y)
    prepared._state["prepared"].X.loc[0, "signal"] += 1
    with pytest.raises(StackingEvaluationError, match="input_or_config_changed"):
        run_stacking_outer_fold(prepared, 0)
    assert not recorded_stack


@pytest.mark.parametrize(
    "kind",
    [
        "numeric_payload",
        "nested_meaning",
        "algorithm",
        "missing_ledger",
        "empty_fits",
        "missing_fit",
        "reordered_fits",
        "duplicated_fit",
        "requested_methods",
        "outcomes",
        "fit_identity",
        "ledger_extra",
        "outcome_extra",
        "metric_arm",
        "metric_field",
        "metric_bool",
    ],
)
def test_strict_projection_and_metrics_reject_rehashed_tampering(recorded_stack, kind):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    receipt = receipts[0]
    projection = receipt["fold"]["stack_evidence"]
    ledger = projection["fits"][0]["method_execution"]
    if kind == "numeric_payload":
        projection["innocent_name"] = [0.2, 0.8] * len(y)
    elif kind == "nested_meaning":
        projection["input_content_identity"]["meaning"] = {"arbitrary": [1, 2, 3]}
    elif kind == "algorithm":
        projection["input_content_identity"]["algorithm"] = "anything"
    elif kind == "missing_ledger":
        for fit in projection["fits"]:
            del fit["method_execution"]
    elif kind == "empty_fits":
        projection["fits"] = []
    elif kind == "missing_fit":
        projection["fits"].pop()
        projection["complete_fits"] -= 1
    elif kind == "reordered_fits":
        projection["fits"].reverse()
    elif kind == "duplicated_fit":
        projection["fits"].insert(0, copy.deepcopy(projection["fits"][0]))
        projection["complete_fits"] += 1
    elif kind == "requested_methods":
        ledger["requested_methods"] = []
    elif kind == "outcomes":
        ledger["outcomes"] = []
        ledger["unobserved_result_count"] = 0
    elif kind == "fit_identity":
        ledger["fit_identity_sha256"] = "0" * 64
    elif kind == "ledger_extra":
        ledger["innocent_name"] = [1, 2, 3]
    elif kind == "outcome_extra":
        ledger["outcomes"][0]["innocent_name"] = [1, 2, 3]
    elif kind == "metric_arm":
        receipt["fold"]["metrics"]["secret"] = [1, 2, 3]
    elif kind == "metric_field":
        receipt["fold"]["metrics"]["uniform"]["secret"] = [1, 2, 3]
    else:
        receipt["fold"]["metrics"]["uniform"]["scored_class_count"] = True
    projection["projection_sha256"] = _digest(
        {key: value for key, value in projection.items() if key != "projection_sha256"}
    )
    _resign(receipt)
    with pytest.raises((ValueError, TypeError)):
        validate_stacking_outer_fold_receipt(prepared, receipt)
    with pytest.raises(StackingEvaluationError):
        reduce_stacking_outer_cv(prepared, receipts)


def test_public_single_receipt_validation_is_defensive_and_rechecks_source(
    recorded_stack, monkeypatch
):
    from tabnetics.pipeline import stacking_evaluation

    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    view = validate_stacking_outer_fold_receipt(prepared, receipts[0])
    view["fold"]["stack_evidence"]["fits"].clear()
    assert len(receipts[0]["fold"]["stack_evidence"]["fits"]) == 6
    monkeypatch.setattr(stacking_evaluation, "_source_identity", dict)
    with pytest.raises(ValueError, match="source_changed"):
        validate_stacking_outer_fold_receipt(prepared, receipts[0])


def test_projection_binding_rejects_ledger_downgrade_with_outer_rehash_only(
    recorded_stack,
):
    X, y = _data()
    prepared, receipts = _worker_receipts(X, y)
    fit = receipts[0]["fold"]["stack_evidence"]["fits"][0]
    fit["method_execution"] = {
        "schema_version": "stacking_method_execution_v1",
        "observer_failed": True,
        "unobserved_work_accounting": "unknown_observer_failure",
        "fit_identity_sha256": fit["method_execution"]["fit_identity_sha256"],
    }
    _resign(receipts[0])
    with pytest.raises(StackingEvaluationError):
        reduce_stacking_outer_cv(prepared, receipts)
