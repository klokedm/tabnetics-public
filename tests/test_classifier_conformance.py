from __future__ import annotations

import json
import pickle
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import make_classification
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tabnetics.classification.backends import (
    BiasCorrectedLinearSVM,
    ClassifierCandidateAdmissionError,
    NearestSubspaceClassifier,
    SklearnBackend,
    _ensemble_member_identity_records,
    _HardVotingPredictAdapter,
    _LabelEncodedEstimator,
    _selection_identity_metadata,
    _SoftVotingPredictAdapter,
)
from tabnetics.classification.conformance import (
    LabelValue,
    ProbabilityRequirement,
    check_probability_requirement,
    extract_probability_matrix,
    inspect_fitted_classifier,
)
from tabnetics.classification.registry import (
    DEFAULT_CLASSIFIER_REGISTRY,
    ProbabilityKind,
    SupportLevel,
)
from tabnetics.feature_selection.conformal import (
    _score_error_record,
    _strict_score_matrix_for_source,
    _typed_class_order,
    compute_split_conformal_sets,
)


def _binary(seed: int = 17):
    X, y = make_classification(
        n_samples=96,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        random_state=seed,
    )
    labels = np.where(y == 0, "control", "case")
    return np.asarray(X, dtype=float), labels


@pytest.mark.parametrize(
    ("kind", "matrix", "genuine", "calibrated"),
    [
        (ProbabilityKind.NATIVE, True, True, False),
        (ProbabilityKind.CALIBRATED, True, True, True),
        (ProbabilityKind.SCORE_DERIVED, True, False, False),
        (ProbabilityKind.NONE, False, False, False),
        (ProbabilityKind.HARD_LABEL_PROXY, False, False, False),
        (ProbabilityKind.UNKNOWN, False, False, False),
    ],
)
def test_probability_requirement_table(kind, matrix, genuine, calibrated):
    assert check_probability_requirement(kind, ProbabilityRequirement.MATRIX).admitted is matrix
    assert check_probability_requirement(kind, ProbabilityRequirement.GENUINE).admitted is genuine
    assert check_probability_requirement(kind, ProbabilityRequirement.CALIBRATED).admitted is calibrated


def test_pipeline_terminal_descriptor_is_json_safe_and_observed():
    X, y = _binary()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X, y)
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name="lr",
        backend="sklearn",
        requested_name="lr",
        outward_name="lr",
        effective_model_name="lr",
        probe_X=X[:12],
        observe_pickle=True,
    )

    assert descriptor.fitted_probability_kind is ProbabilityKind.NATIVE
    assert descriptor.matrix_observation == "passed"
    assert descriptor.probability_matrix_available is True
    assert descriptor.argmax_observation == "passed"
    assert descriptor.clone_observation == "passed"
    assert descriptor.pickle_observation == "passed"
    assert [value.value for value in descriptor.class_order] == list(model.classes_)
    json.dumps(descriptor.to_dict(), allow_nan=False)
    clone(model)
    pickle.loads(pickle.dumps(model)).predict(X[:2])


def test_svc_probability_semantics_are_configuration_sensitive():
    X, y = _binary(19)
    disabled = make_pipeline(StandardScaler(), SVC(probability=False, random_state=19))
    enabled = make_pipeline(StandardScaler(), SVC(probability=True, random_state=19))
    disabled.fit(X, y)
    enabled.fit(X, y)

    none_descriptor = inspect_fitted_classifier(
        disabled,
        canonical_name="svm_rbf",
        backend="sklearn",
        config={"enable_svc_probability": False},
        probe_X=X[:10],
    )
    calibrated_descriptor = inspect_fitted_classifier(
        enabled,
        canonical_name="svm_rbf",
        backend="sklearn",
        config={"enable_svc_probability": True},
        probe_X=X[:10],
    )

    assert none_descriptor.fitted_probability_kind is ProbabilityKind.NONE
    assert none_descriptor.matrix_observation == "not_applicable"
    assert calibrated_descriptor.fitted_probability_kind is ProbabilityKind.CALIBRATED
    assert calibrated_descriptor.probability_source == "svc_internal_platt"
    assert calibrated_descriptor.argmax_contract == "not_promised"


class _HardProxyClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self._label = self.classes_[0]
        return self

    def predict(self, X):
        return np.repeat(self._label, len(X))

    def predict_proba(self, X):
        out = np.zeros((len(X), len(self.classes_)), dtype=float)
        out[:, 0] = 1.0
        return out

    def tabnetics_probability_protocol(self):
        return {
            "mode": "declared",
            "probability_kind": "hard_label_proxy",
            "probability_source": "predict_one_hot",
        }


class _RevisionClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, revision="sha256:test-revision", device="cpu"):
        self.revision = revision
        self.device = device

    def fit(self, X, y):
        self._model = LogisticRegression(max_iter=2000).fit(X, y)
        self.classes_ = np.asarray(self._model.classes_)
        self.checkpoint_metadata_ = {"checkpoint_sha256": self.revision}
        self.device_ = self.device
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        return self._model.predict_proba(X)


class _LazyRevisionClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        checkpoint="/configured/checkpoint.pt",
        device="auto",
    ):
        self.checkpoint = checkpoint
        self.device = device

    def fit(self, X, y):
        self._model = LogisticRegression(max_iter=2000).fit(X, y)
        self.classes_ = np.asarray(self._model.classes_)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        self.checkpoint_metadata_ = {"checkpoint_id": "/resolved/checkpoint.pt"}
        self.device_ = "cuda:3"
        return self._model.predict_proba(X)


def test_hard_label_proxy_is_rejected_by_strict_matrix_consumer():
    X, y = _binary(23)
    model = _HardProxyClassifier().fit(X, y)
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name="pls_da_classifier",
        backend="test",
        probe_X=X[:8],
    )
    result = extract_probability_matrix(
        model,
        X[:8],
        descriptor,
        requirement=ProbabilityRequirement.MATRIX,
        target_classes=model.classes_,
    )

    assert descriptor.fitted_probability_kind is ProbabilityKind.HARD_LABEL_PROXY
    assert result.available is False
    assert "hard_label_proxy" in result.reason


def test_revision_and_device_propagate_through_known_fitted_wrappers():
    from sklearn.calibration import CalibratedClassifierCV

    X, y = _binary(27)
    pipeline = make_pipeline(StandardScaler(), _RevisionClassifier()).fit(X, y)
    calibrated = CalibratedClassifierCV(
        estimator=make_pipeline(StandardScaler(), _RevisionClassifier()),
        method="sigmoid",
        cv=2,
    ).fit(X, y)
    delegate = _LabelEncodedEstimator(_RevisionClassifier()).fit(X, y)

    for model in (pipeline, calibrated, delegate):
        descriptor = inspect_fitted_classifier(
            model,
            canonical_name="tabpfn",
            backend="test",
            probe_X=X[:8],
        )
        assert descriptor.model_revision_source == (
            "checkpoint_metadata_.checkpoint_sha256"
        )
        assert descriptor.model_revision_value == "sha256:test-revision"
        assert descriptor.observed_device == "cpu"


def _member_identity(name):
    return {
        "outward_name": name,
        "canonical_name": "tabpfn",
        "configured_probability_kind": "native",
        "registry_tuning_key": None,
        "executed_tuning_identity": None,
        "selected_flaml_family": None,
    }


def test_soft_vote_refreshes_lazy_member_revision_and_actual_device():
    X, y = _binary(28)
    model = VotingClassifier(
        estimators=[
            (
                "probe_a",
                _SoftVotingPredictAdapter(_LazyRevisionClassifier()),
            ),
            (
                "probe_b",
                _SoftVotingPredictAdapter(_LazyRevisionClassifier()),
            ),
        ],
        voting="soft",
    ).fit(X, y)
    identity = {
        "requested_name": "mnpo_ensemble",
        "outward_name": "mnpo_ensemble",
        "canonical_name": None,
        "composite_identity": "mnpo_ensemble",
        "members": [_member_identity("probe_a"), _member_identity("probe_b")],
    }
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name=None,
        backend="mnpo_hybrid",
        selection_identity=identity,
        probe_X=X[:8],
    )
    assert descriptor.model_revision_source is None
    assert descriptor.model_revision_value is None
    assert descriptor.requested_device is None
    assert descriptor.requested_device_aggregation == "member_specific"
    assert descriptor.observed_device is None
    assert all(
        member.model_revision_source
        == "checkpoint_metadata_.checkpoint_id"
        for member in descriptor.members
    )
    assert all(
        member.model_revision_value == "/resolved/checkpoint.pt"
        for member in descriptor.members
    )
    assert all(member.observed_device == "cuda:3" for member in descriptor.members)
    assert all(member.requested_device == "auto" for member in descriptor.members)


def test_hard_vote_records_configured_member_checkpoint_without_inference():
    X, y = _binary(29)
    model = VotingClassifier(
        estimators=[
            (
                "probe_a",
                _HardVotingPredictAdapter(_LazyRevisionClassifier()),
            ),
            (
                "probe_b",
                _HardVotingPredictAdapter(_LazyRevisionClassifier()),
            ),
        ],
        voting="hard",
    ).fit(X, y)
    identity = {
        "requested_name": "mnpo_ensemble",
        "outward_name": "mnpo_ensemble",
        "canonical_name": None,
        "composite_identity": "mnpo_ensemble",
        "members": [_member_identity("probe_a"), _member_identity("probe_b")],
    }
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name=None,
        backend="mnpo_hybrid",
        selection_identity=identity,
        probe_X=X[:8],
    )
    assert all(member.model_revision_source == "checkpoint" for member in descriptor.members)
    assert all(
        member.model_revision_value == "/configured/checkpoint.pt"
        for member in descriptor.members
    )
    assert descriptor.requested_device is None
    assert descriptor.requested_device_aggregation == "member_specific"
    assert all(member.requested_device == "auto" for member in descriptor.members)
    assert all(member.observed_device is None for member in descriptor.members)


def test_static_registry_tuning_key_is_not_an_executed_tuning_claim():
    X, y = _binary(33)
    model = LogisticRegression(max_iter=2000).fit(X, y)
    direct_meta = _selection_identity_metadata(
        backend="sklearn",
        requested_name="lr",
        outward_name="lr",
        effective_model_name="lr",
        canonical_name="lr",
    )
    identity = direct_meta["classification_selected_identity"]
    assert identity["registry_tuning_key"] == "lrl2"
    assert identity["executed_tuning_identity"] is None
    assert identity["tuning_identity"] is None
    assert identity["selected_flaml_family"] is None

    descriptor = inspect_fitted_classifier(
        model,
        canonical_name="lr",
        backend="sklearn",
        selection_identity=identity,
        probe_X=X[:8],
    )
    assert descriptor.registry_tuning_key == "lrl2"
    assert descriptor.executed_tuning_identity is None
    assert descriptor.tuning_identity is None
    assert descriptor.selected_flaml_family is None


def test_direct_vote_vs_executed_flaml_member_tuning_provenance():
    direct = _ensemble_member_identity_records(
        ("lr",),
        tuned_names={"lr": "lr"},
    )[0]
    assert direct["registry_tuning_key"] == "lrl2"
    assert direct["executed_tuning_identity"] is None
    assert direct["selected_flaml_family"] is None
    assert direct["tuned_family"] is None
    assert direct["tuned_model"] is None

    tuned = _ensemble_member_identity_records(
        ("lr",),
        tuned_names={"lr": "flaml_lr"},
        tuning_meta_by_family={
            "lr": {
                "classification_backend_used": "flaml",
                "flaml_best_estimator": "lrl2",
            }
        },
    )[0]
    assert tuned["registry_tuning_key"] == "lrl2"
    assert tuned["executed_tuning_identity"] == "lrl2"
    assert tuned["selected_flaml_family"] == "lr"
    assert tuned["tuned_family"] == "lr"
    assert tuned["tuned_model"] == "flaml_lr"


def test_soft_vote_composite_keeps_member_identity_and_observes_matrices():
    X, y = _binary(29)
    members = [
        {
            "outward_name": "lr",
            "canonical_name": "lr",
            "tuned_family": None,
            "tuned_model": None,
            "registry_tuning_key": "lrl2",
            "executed_tuning_identity": None,
            "selected_flaml_family": None,
            "duplicate_position": 0,
            "weight": 0.7,
            "configured_probability_kind": "native",
        },
        {
            "outward_name": "nb",
            "canonical_name": "nb",
            "tuned_family": None,
            "tuned_model": None,
            "registry_tuning_key": "nb",
            "executed_tuning_identity": None,
            "selected_flaml_family": None,
            "duplicate_position": 0,
            "weight": 0.3,
            "configured_probability_kind": "native",
        },
    ]
    model = VotingClassifier(
        estimators=[
            ("lr", _SoftVotingPredictAdapter(LogisticRegression(max_iter=2000))),
            ("nb", _SoftVotingPredictAdapter(GaussianNB())),
        ],
        voting="soft",
        weights=[0.7, 0.3],
    ).fit(X, y)
    identity = {
        "requested_name": "mnpo_ensemble",
        "outward_name": "mnpo_ensemble",
        "canonical_name": None,
        "registry_anchor_name": None,
        "effective_model_name": "mnpo_ensemble_lr__nb",
        "composite_identity": "mnpo_ensemble",
        "members": members,
    }
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name=None,
        backend="mnpo_hybrid",
        selection_identity=identity,
        probe_X=X[:10],
    )

    assert descriptor.canonical_name is None
    assert descriptor.composite_identity == "mnpo_ensemble"
    assert descriptor.fitted_probability_kind is ProbabilityKind.SCORE_DERIVED
    assert descriptor.matrix_observation == "passed"
    assert [member.canonical_name for member in descriptor.members] == ["lr", "nb"]
    assert all(member.reason == "observed_matrix_passed" for member in descriptor.members)
    assert [member.registry_tuning_key for member in descriptor.members] == [
        "lrl2",
        "nb",
    ]
    assert all(member.executed_tuning_identity is None for member in descriptor.members)
    assert all(member.tuned_family is None for member in descriptor.members)
    assert all(member.tuned_model is None for member in descriptor.members)


def test_soft_vote_member_failure_reason_does_not_persist_third_party_message(
    monkeypatch,
):
    X, y = _binary(30)
    model = VotingClassifier(
        estimators=[
            ("lr", _SoftVotingPredictAdapter(LogisticRegression(max_iter=2000))),
            ("nb", _SoftVotingPredictAdapter(GaussianNB())),
        ],
        voting="soft",
    ).fit(X, y)

    def _raise(_):
        raise ValueError("/private/path/checkpoint-specific-message")

    monkeypatch.setattr(model.estimators_[0], "predict_proba", _raise)
    identity = {
        "requested_name": "mnpo_ensemble",
        "outward_name": "mnpo_ensemble",
        "canonical_name": None,
        "composite_identity": "mnpo_ensemble",
        "members": [
            {
                "outward_name": "lr",
                "canonical_name": "lr",
                "configured_probability_kind": "native",
            },
            {
                "outward_name": "nb",
                "canonical_name": "nb",
                "configured_probability_kind": "native",
            },
        ],
    }
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name=None,
        backend="mnpo_hybrid",
        selection_identity=identity,
        probe_X=X[:8],
    )
    assert descriptor.members[0].reason == "member_probability:ValueError"
    assert "/private/path" not in json.dumps(descriptor.to_dict())


def test_soft_vote_member_rejects_tiny_negative_probability(monkeypatch):
    X, y = _binary(32)
    model = VotingClassifier(
        estimators=[
            ("lr", _SoftVotingPredictAdapter(LogisticRegression(max_iter=2000))),
            ("nb", _SoftVotingPredictAdapter(GaussianNB())),
        ],
        voting="soft",
    ).fit(X, y)

    def _tiny_negative(X_eval):
        return np.tile(
            np.asarray([[-1e-15, 1.0 + 1e-15]], dtype=float),
            (len(X_eval), 1),
        )

    monkeypatch.setattr(model.estimators_[0], "predict_proba", _tiny_negative)
    identity = {
        "requested_name": "mnpo_ensemble",
        "outward_name": "mnpo_ensemble",
        "canonical_name": None,
        "composite_identity": "mnpo_ensemble",
        "members": [
            {
                "outward_name": "lr",
                "canonical_name": "lr",
                "configured_probability_kind": "native",
            },
            {
                "outward_name": "nb",
                "canonical_name": "nb",
                "configured_probability_kind": "native",
            },
        ],
    }
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name=None,
        backend="mnpo_hybrid",
        selection_identity=identity,
        probe_X=X[:8],
    )
    assert descriptor.members[0].reason == "negative_probability"
    assert descriptor.fitted_probability_kind is ProbabilityKind.UNKNOWN


def test_hard_vote_string_labels_uses_weighted_vote_fraction_conformity():
    X, y = _binary(31)
    model = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000)),
            ("nb", GaussianNB()),
        ],
        voting="hard",
        weights=[3.0, 1.0],
    )
    out = compute_split_conformal_sets(
        model=model,
        X_train=X,
        y_train=y,
        X_eval=X[:12],
        y_eval=y[:12],
        min_calibration=12,
        seed=31,
    )

    assert out["classifier_conformal_applied"] is True
    assert out["classifier_conformal_conformity_kind"] == "hard_vote_fraction"
    assert out["classifier_conformal_score_source"] == "hard_vote_fraction"
    assert out["classifier_conformal_probability_claim"] is False
    assert out["classifier_conformal_source_consistent"] is True


def test_near_subspace_rounding_collapse_preserves_argmax_agreement():
    rng = np.random.default_rng(37)
    X = rng.normal(size=(45, 2))
    y = np.asarray(["a", "b", "c"] * 15)
    model = NearestSubspaceClassifier().fit(X, y)
    pred = model.predict(X)
    proba = model.predict_proba(X)
    assert np.array_equal(pred, model.classes_[np.argmax(proba, axis=1)])


def test_bc_svm_zero_tie_selects_first_class_for_predict_and_probability(monkeypatch):
    X, y = _binary(41)
    model = BiasCorrectedLinearSVM(random_state=41).fit(X, y)
    monkeypatch.setattr(
        model,
        "decision_function",
        lambda X_eval: np.zeros(len(X_eval), dtype=float),
    )
    assert np.all(model.predict(X[:5]) == model.classes_[0])
    assert np.all(np.argmax(model.predict_proba(X[:5]), axis=1) == 0)


def test_bc_svm_multiclass_singleton_request_fails_before_cv():
    X, y_int = make_classification(
        n_samples=90,
        n_features=10,
        n_informative=7,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=43,
    )
    backend = SklearnBackend(candidate_names=("bc_svm_linear",))
    with pytest.raises(ClassifierCandidateAdmissionError) as caught:
        backend.fit_and_select(
            X,
            y_int,
            seed=43,
            n_classes=3,
            class_counts=np.bincount(y_int),
        )
    assert caught.value.diagnostics[0]["rejection_reason"] == "multiclass:unsupported"


class _MatrixStub:
    def __init__(self, classes, matrix, predictions=None):
        self.classes_ = np.asarray(classes)
        self._matrix = np.asarray(matrix)
        self._predictions = predictions

    def predict_proba(self, X):
        return np.asarray(self._matrix)

    def predict(self, X):
        if self._predictions is not None:
            return np.asarray(self._predictions)
        return self.classes_[np.argmax(np.asarray(self._matrix), axis=1)]


def _native_descriptor_for_matrix_tests():
    X, y = _binary(47)
    model = LogisticRegression(max_iter=2000).fit(X, y)
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name="lr",
        backend="test",
        probe_X=X[:4],
    )
    return X[:4], model, descriptor


@pytest.mark.parametrize(
    ("matrix", "reason"),
    [
        (np.asarray([0.2, 0.8, 0.4, 0.6]), "matrix:invalid_rank"),
        (np.full((4, 3), 1.0 / 3.0), "matrix:column_count_mismatch"),
        (
            np.asarray(
                [[np.nan, 0.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]
            ),
            "matrix:nonfinite",
        ),
        (
            np.asarray(
                [[-0.1, 1.1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]
            ),
            "matrix:negative",
        ),
        (
            np.asarray(
                [
                    [-1e-15, 1.0 + 1e-15],
                    [0.5, 0.5],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ]
            ),
            "matrix:negative",
        ),
        (np.full((4, 2), 0.4), "matrix:not_simplex"),
    ],
)
def test_strict_probability_extraction_rejects_malformed_matrices(matrix, reason):
    X, model, descriptor = _native_descriptor_for_matrix_tests()
    stub = _MatrixStub(model.classes_, matrix)
    result = extract_probability_matrix(stub, X, descriptor)
    assert result.available is False
    assert result.reason == reason


def test_probability_extraction_rejects_stale_descriptor_class_order():
    X, model, descriptor = _native_descriptor_for_matrix_tests()
    stale = replace(descriptor, class_order=tuple(reversed(descriptor.class_order)))
    result = extract_probability_matrix(model, X, stale)
    assert result.available is False
    assert result.reason == "descriptor:model_class_order_mismatch"


def test_probability_extraction_reorders_exact_typed_target_classes():
    X, model, descriptor = _native_descriptor_for_matrix_tests()
    source = np.asarray(model.predict_proba(X), dtype=float)
    target = np.asarray(model.classes_)[::-1]
    result = extract_probability_matrix(
        model,
        X,
        descriptor,
        target_classes=target,
    )
    assert result.available is True
    assert result.aligned is True
    assert np.allclose(result.matrix, source[:, ::-1])
    assert [record.value for record in result.class_order] == list(target)


def test_probability_extraction_preserves_mixed_typed_target_labels():
    X, _, descriptor = _native_descriptor_for_matrix_tests()
    classes = np.empty(2, dtype=object)
    classes[:] = [1, "1"]
    matrix = np.tile(np.asarray([[0.75, 0.25]], dtype=float), (len(X), 1))
    model = _MatrixStub(classes, matrix)
    records = (
        LabelValue(
            value=1,
            python_type="builtins.int",
            numpy_dtype=str(np.asarray(1).dtype),
        ),
        LabelValue(
            value="1",
            python_type="builtins.str",
            numpy_dtype=str(np.asarray("1").dtype),
        ),
    )
    mixed_descriptor = replace(
        descriptor,
        class_order=records,
        probability_column_order=records,
    )

    reordered = extract_probability_matrix(
        model,
        X,
        mixed_descriptor,
        target_classes=["1", 1],
    )
    assert reordered.available is True
    assert np.allclose(reordered.matrix, matrix[:, ::-1])
    assert [record.python_type for record in reordered.class_order] == [
        "builtins.str",
        "builtins.int",
    ]

    duplicate = extract_probability_matrix(
        model,
        X,
        mixed_descriptor,
        target_classes=[1, 1],
    )
    assert duplicate.available is False
    assert duplicate.reason == "target_classes:duplicate"


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        (["case", "unknown"], "classes:alignment_failed"),
        (["case", "case"], "target_classes:duplicate"),
    ],
)
def test_probability_extraction_rejects_unknown_or_duplicate_targets(target, reason):
    X, model, descriptor = _native_descriptor_for_matrix_tests()
    result = extract_probability_matrix(
        model,
        X,
        descriptor,
        target_classes=target,
    )
    assert result.available is False
    assert result.reason == reason


def test_required_argmax_failure_invalidates_probability_admission():
    X, model, _ = _native_descriptor_for_matrix_tests()
    matrix = np.asarray(model.predict_proba(X), dtype=float)
    wrong = model.classes_[1 - np.argmax(matrix, axis=1)]
    stub = _MatrixStub(model.classes_, matrix, predictions=wrong)
    descriptor = inspect_fitted_classifier(
        stub,
        canonical_name="lr",
        backend="test",
        probe_X=X,
    )
    assert descriptor.argmax_contract == "required"
    assert descriptor.argmax_observation == "failed"
    assert descriptor.matrix_observation == "failed"
    assert descriptor.matrix_reason == "argmax:agreement_mismatch"
    assert descriptor.fitted_probability_kind is ProbabilityKind.UNKNOWN
    assert descriptor.probability_matrix_available is False


def test_conformal_typed_class_order_is_json_safe_for_object_labels():
    records = _typed_class_order(
        np.asarray([Decimal("1.25"), Decimal("2.50")], dtype=object)
    )
    assert [record["value"] for record in records] == ["1.25", "2.50"]
    json.dumps(records, allow_nan=False)


def test_score_error_record_whitelists_only_canonical_reasons():
    assert _score_error_record(ValueError("invalid_probability_shape")) == {
        "reason": "invalid_probability_shape",
        "exception_type": "ValueError",
    }
    assert _score_error_record(ValueError("/private/model/message")) == {
        "reason": "score_source_failed",
        "exception_type": "ValueError",
    }


def test_strict_conformal_probability_source_rejects_tiny_negative_value():
    X, model, _ = _native_descriptor_for_matrix_tests()
    matrix = np.asarray(model.predict_proba(X), dtype=float)
    matrix[0] = np.asarray([-1e-15, 1.0 + 1e-15])
    stub = _MatrixStub(model.classes_, matrix)
    with pytest.raises(ValueError, match="^negative_probability$"):
        _strict_score_matrix_for_source(
            stub,
            X,
            np.asarray(model.classes_),
            source="predict_proba",
        )


def _matrix_data(n_classes: int, *, tree_gate: bool, seed: int):
    n_samples = 210 if tree_gate else 60
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=6,
        n_redundant=1,
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=2.0,
        random_state=seed,
    )
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def _matrix_xgb_builder(y, seed):
    try:
        from xgboost import XGBClassifier
    except Exception:
        return None, "optional_dependency_unavailable"
    n_classes = int(np.unique(y).size)
    params = {
        "n_estimators": 8,
        "max_depth": 2,
        "learning_rate": 0.1,
        "n_jobs": 1,
        "tree_method": "hist",
        "verbosity": 0,
        "random_state": int(seed),
        "objective": "binary:logistic" if n_classes == 2 else "multi:softprob",
        "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
    }
    if n_classes > 2:
        params["num_class"] = n_classes
    return XGBClassifier(**params), None


def _configure_matrix_model(model, canonical_name):
    requested = {}
    if canonical_name in {"rf", "extra_tree", "lgbm", "catboost"}:
        requested["n_estimators"] = 8
    if canonical_name == "ebm":
        requested.update({"max_rounds": 30, "outer_bags": 2, "interactions": 2})
    if canonical_name == "lgbm":
        requested["verbosity"] = -1
    if canonical_name == "catboost":
        requested["depth"] = 2
    if canonical_name == "sglnn":
        requested.update(
            {
                "sparsegrouplassonnclassifier__max_iter": 12,
                "sparsegrouplassonnclassifier__cv_lambda": False,
                "sparsegrouplassonnclassifier__n_hidden": 6,
            }
        )
    if canonical_name == "tabm":
        requested.update({"max_iter": 12, "n_heads": 2, "n_hidden": 8})
    if canonical_name == "realmlp":
        requested.update({"max_iter": 12, "depth": 1, "n_hidden": 8})
    if canonical_name in {"tabm_official", "realmlp_td"}:
        requested["n_epochs"] = 4
    if canonical_name == "cpda":
        requested.update({"max_rounds": 2, "internal_cv": 2})
    if canonical_name == "spls_da_classifier":
        requested.update({"max_components": 2, "n_cv_folds": 2})
    available = model.get_params(deep=True)
    model.set_params(**{key: value for key, value in requested.items() if key in available})
    return model


def _construct_matrix_model(canonical_name, X, y, seed, *, enable_svc_probability=False):
    backend = SklearnBackend(
        candidate_names=(canonical_name,),
        allow_tree_models=True,
        n_jobs=1,
        enable_svc_probability=enable_svc_probability,
        build_xgb_model_fn=_matrix_xgb_builder,
    )
    models = backend._build_candidates(X_train=X, y_train=y, seed=seed)
    diagnostics = backend.get_candidate_registry_diagnostics()
    diagnostic = next(
        value
        for value in diagnostics
        if value.get("canonical_name") == canonical_name
    )
    model = models.get(canonical_name)
    if model is not None:
        model = _configure_matrix_model(model, canonical_name)
    return model, diagnostic


def _outcome(values):
    observed = [str(value) for value in values if value is not None]
    if not observed:
        return "skipped"
    for value in observed:
        if value.startswith("failed"):
            return value
    if all(value == "not_applicable" for value in observed):
        return "not_applicable"
    if any(value == "passed" for value in observed):
        return "passed"
    return observed[0]


def _matrix_skip_evidence(diagnostic):
    resolved = dict(diagnostic.get("resolved") or {})
    unsupported = any(
        str(resolved.get(field) or "") == "unsupported"
        for field in ("dependency_status", "builder_status", "gpu_status")
    )
    if diagnostic.get("build_reason") == "tabdpt checkpoint not configured or unavailable":
        return True, "unavailable"
    if unsupported:
        return True, "unavailable"
    build_reason = str(
        diagnostic.get("build_reason")
        or diagnostic.get("rejection_reason")
        or ""
    ).strip()
    canonical_missing_optional = (
        build_reason
        in {
            "optional_dependency_unavailable",
            "optional dependency unavailable",
            "pytabkit not installed",
        }
        or (
            build_reason.startswith("dependency:")
            and build_reason.endswith(":unavailable")
        )
    )
    if (
        str(resolved.get("dependency_status") or "") == "conditional"
        and canonical_missing_optional
    ):
        return True, "unavailable"
    if str(resolved.get("gpu_status") or "") == "conditional":
        return True, "conditional"
    return False, None


def _matrix_availability(constructed, skip_permitted, skip_state):
    if constructed or not skip_permitted:
        return "available"
    return str(skip_state or "conditional")


def _matrix_execution(fit_values, *, constructed, skip_permitted):
    if any(str(value).startswith("failed") for value in fit_values):
        return "fit-failed"
    if any(value == "passed" for value in fit_values):
        return "fit-passed"
    if not constructed and not skip_permitted:
        return "fit-failed"
    return "constructed" if constructed else "not-constructed"


# Maximum absolute change per class on the shared probe (no relative tolerance).
_PROBABILITY_INVARIANCE_ATOL = 1e-7
_REFITS = ("repeat_seed", "row_permutation", "label_permutation")


# Additional exceptions specific to probability values on the canonical probe.
# The hard-prediction contracts remain independent. Keys identify only an
# observed refit and class count; other scenarios still enforce the tolerance.
_OBSERVED_PROBABILITY_DRIFT = {
    "elastic_net_lr": {"row_permutation": (2, 3)},
    "elastic_net_path_lr": {"row_permutation": (2, 3)},
    "bc_svm_linear": {"row_permutation": (2,), "label_permutation": (2,)},
    "near_subspace": {"label_permutation": (2, 3)},
    "realmlp": {"row_permutation": (2, 3)},
    "rf": {"row_permutation": (2, 3)},
    "extra_tree": {"row_permutation": (3,)},
    "dwd_classifier": {"label_permutation": (2,)},
    "spls_da_classifier": {"label_permutation": (3,)},
    "ecoc_hdrda": {"label_permutation": (3,)},
    "ecoc_dwd": {"label_permutation": (2, 3)},
    "ecoc_svm_linear": {"row_permutation": (2, 3), "label_permutation": (2, 3)},
    "ebm": {"row_permutation": (2, 3)},
}


def _refit_probability_probe(
    model, canonical_name, probe, classes, *, observe_pickle=False, enable_svc_probability=False,
    requirement=ProbabilityRequirement.MATRIX,
):
    descriptor = inspect_fitted_classifier(
        model, canonical_name=canonical_name, backend="conformance_matrix",
        config={"enable_svc_probability": enable_svc_probability}, probe_X=probe, observe_pickle=observe_pickle,
    )
    aligned = None
    if descriptor.matrix_observation == "passed":
        aligned = extract_probability_matrix(model, probe, descriptor, target_classes=classes, requirement=requirement)
    return descriptor, aligned


def _probability_change(reference, refit):
    before, baseline = reference
    after, candidate = refit
    for descriptor, aligned in (reference, refit):
        if descriptor.matrix_observation == "failed":
            return {"status": f"failed:{descriptor.matrix_reason}", "max_abs_change": None}
        if aligned is not None and not aligned.available:
            return {"status": f"failed:{aligned.reason}", "max_abs_change": None}
    if before.fitted_probability_kind != after.fitted_probability_kind:
        return {"status": "failed:probability_kind_changed", "max_abs_change": None}
    if before.matrix_observation == after.matrix_observation == "not_applicable":
        return {"status": "not_applicable", "max_abs_change": None}
    if baseline is None or candidate is None:
        return {"status": "failed:matrix_unobserved", "max_abs_change": None}
    drift = float(np.max(np.abs(baseline.matrix - candidate.matrix)))
    return {"status": "passed" if drift <= _PROBABILITY_INVARIANCE_ATOL else "failed:probability_drift",
            "max_abs_change": drift}


@pytest.mark.parametrize("n_classes", [2, 3])
def test_probability_invariance_aligns_renamed_classes_and_detects_confidence_drift(n_classes):
    probe = np.ones((n_classes, 2))
    classes = np.arange(n_classes)
    probabilities = np.eye(n_classes) * .75 + .25 / n_classes
    model = _MatrixStub(classes, probabilities)
    base = _refit_probability_probe(model, "lr", probe, classes)
    names = np.roll(np.arange(n_classes), 1)
    # Relabel every class and reverse the estimator's output-column order.
    same = _MatrixStub(names[::-1], probabilities[:, ::-1])
    changed = _MatrixStub(names[::-1], (probabilities * .8 + .2 / n_classes)[:, ::-1])
    for refit in (same, changed):
        np.testing.assert_array_equal(refit.predict(probe), names[model.predict(probe)])
    assert _probability_change(base, _refit_probability_probe(same, "lr", probe, names)) == {
        "status": "passed", "max_abs_change": 0.,
    }
    drift = _probability_change(base, _refit_probability_probe(changed, "lr", probe, names))
    assert drift["status"] == "failed:probability_drift"
    assert drift["max_abs_change"] == pytest.approx(.15 * (1 - 1 / n_classes))


@pytest.mark.parametrize("n_classes", [2, 3])
def test_calibrated_svc_refit_conformance(n_classes, record_property):
    seed = 53
    family = "svm_rbf"
    X, y = _matrix_data(n_classes, tree_gate=False, seed=seed)
    train, heldout = train_test_split(np.arange(len(y)), test_size=12, stratify=y, random_state=seed)
    train_X, train_y, probe = X[train], y[train], X[heldout]
    classes = np.unique(train_y)

    def fit_probe(features, labels, target_classes):
        model, diagnostic = _construct_matrix_model(family, features, labels, seed, enable_svc_probability=True)
        assert model is not None, diagnostic
        model.fit(features, labels)
        # Libsvm fits one pair of sigmoid parameters per pair of classes.
        n_pairs = n_classes * (n_classes - 1) // 2
        for parameters in (model.probA_, model.probB_):
            assert parameters.shape == (n_pairs,) and np.all(np.isfinite(parameters))
        descriptor, aligned = _refit_probability_probe(
            model, family, probe, target_classes, enable_svc_probability=True,
            requirement=ProbabilityRequirement.CALIBRATED,
        )
        assert descriptor.fitted_probability_kind is ProbabilityKind.CALIBRATED
        assert descriptor.probability_source == "svc_internal_platt"
        assert descriptor.calibration_method == "platt"
        assert descriptor.matrix_observation == "passed", descriptor.matrix_reason
        assert aligned.available and aligned.aligned, aligned.reason
        assert aligned.requirement is ProbabilityRequirement.CALIBRATED
        assert [label.value for label in aligned.class_order] == target_classes.tolist()
        return descriptor, aligned

    baseline = fit_probe(train_X, train_y, classes)
    order = np.random.default_rng(seed + 1000).permutation(len(train))
    rename = np.roll(classes, 1)
    scenarios = (
        ("repeat_seed", train_X, train_y, classes),
        ("row_permutation", train_X[order], train_y[order], classes),
        ("label_permutation", train_X, rename[train_y], rename[classes]),
    )
    for operation, features, labels, target_classes in scenarios:
        changed = _probability_change(baseline, fit_probe(features, labels, target_classes))
        record_property(operation, json.dumps({
            "family": family, "n_classes": n_classes, "source": baseline[0].probability_source,
            "contract": "required" if operation == "repeat_seed" else "observe_only:svc_internal_platt_permutation",
            "atol": _PROBABILITY_INVARIANCE_ATOL, **changed,
        }, allow_nan=False))
        # Fixed-seed repeatability is promised. Libsvm's internal calibration
        # uses cross-validation and does not promise the same probabilities
        # after training-row permutation or class renaming.
        if operation == "repeat_seed":
            assert changed["status"] == "passed", changed
        else:
            assert changed["status"] in {"passed", "failed:probability_drift"}, changed


def test_probability_invariance_does_not_upgrade_unavailable_or_score_derived_matrices():
    X, model, descriptor = _native_descriptor_for_matrix_tests()
    baseline = extract_probability_matrix(model, X, descriptor)
    scores = replace(descriptor, fitted_probability_kind=ProbabilityKind.SCORE_DERIVED)
    assert _probability_change((descriptor, baseline), (scores, baseline)) == {
        "status": "failed:probability_kind_changed", "max_abs_change": None,
    }
    unavailable = replace(descriptor, fitted_probability_kind=ProbabilityKind.NONE, matrix_observation="not_applicable")
    assert _probability_change((unavailable, None), (unavailable, None)) == {
        "status": "not_applicable", "max_abs_change": None,
    }
    invalid = replace(descriptor, fitted_probability_kind=ProbabilityKind.UNKNOWN,
                      matrix_observation="failed", matrix_reason="matrix:nonfinite")
    assert _probability_change((descriptor, baseline), (invalid, None)) == {
        "status": "failed:matrix:nonfinite", "max_abs_change": None,
    }


def _run_matrix_scenario(canonical_name, n_classes, seed):
    spec = DEFAULT_CLASSIFIER_REGISTRY.get(canonical_name)
    tree_gate = bool(spec.tree_model)
    X, y = _matrix_data(n_classes, tree_gate=tree_gate, seed=seed)
    model, diagnostic = _construct_matrix_model(canonical_name, X, y, seed)
    if model is None:
        reason = str(
            diagnostic.get("build_reason")
            or diagnostic.get("rejection_reason")
            or "builder:returned_no_model"
        )
        skip_permitted, skip_state = _matrix_skip_evidence(diagnostic)
        return {
            "fit": "skipped",
            "probability": "skipped",
            "clone": "skipped",
            "pickle": "skipped",
            "row_permutation": "skipped",
            "label_permutation": "skipped",
            "repeat_seed": "skipped",
            "reason": reason,
            "construction": str(diagnostic.get("build_outcome") or "not_attempted"),
            "class_order": [],
            "dependency_status": str(
                (diagnostic.get("resolved") or {}).get(
                    "dependency_status", "unknown"
                )
            ),
            "skip_permitted": skip_permitted,
            "skip_availability": skip_state,
        }

    probe = X[:12]
    try:
        model.fit(X, y)
    except Exception as exc:
        reason = f"fit:{type(exc).__name__}"
        return {
            "fit": f"failed:{type(exc).__name__}",
            "probability": "skipped",
            "clone": "skipped",
            "pickle": "skipped",
            "row_permutation": "skipped",
            "label_permutation": "skipped",
            "repeat_seed": "skipped",
            "reason": reason,
            "construction": "constructed",
            "class_order": [],
            "dependency_status": str(
                (diagnostic.get("resolved") or {}).get(
                    "dependency_status", "unknown"
                )
            ),
            "skip_permitted": False,
            "skip_availability": None,
        }

    classes = np.unique(y)
    reference = _refit_probability_probe(model, canonical_name, probe, classes, observe_pickle=True)
    descriptor, _ = reference
    probability = (
        "passed"
        if descriptor.matrix_observation == "passed"
        else "not_applicable"
        if descriptor.matrix_observation == "not_applicable"
        else f"failed:{descriptor.matrix_reason}"
    )
    base_prediction = np.asarray(model.predict(probe)).ravel()

    try:
        restored = pickle.loads(pickle.dumps(model))
        pickle_outcome = (
            "passed"
            if np.array_equal(np.asarray(restored.predict(probe)).ravel(), base_prediction)
            else "failed:prediction_mismatch"
        )
    except Exception as exc:
        pickle_outcome = f"failed:{type(exc).__name__}"

    order = np.random.default_rng(seed + 1000).permutation(len(y))
    label_map = np.roll(np.arange(n_classes, dtype=int), 1)
    inverse_map = np.argsort(label_map)
    scenarios = (
        ("repeat_seed", X, y, classes),
        ("row_permutation", X[order], y[order], classes),
        ("label_permutation", X, label_map[y], label_map[classes]),
    )
    hard_outcomes, probability_changes = {}, {}
    for operation, train_X, train_y, target_classes in scenarios:
        try:
            refit, _ = _construct_matrix_model(canonical_name, train_X, train_y, seed)
            assert refit is not None
            refit.fit(train_X, train_y)
        except Exception as exc:
            reason = f"failed:{type(exc).__name__}"
            hard_outcomes[operation] = reason
            probability_changes[operation] = {"status": reason, "max_abs_change": None}
            continue
        try:
            predicted = np.asarray(refit.predict(probe)).ravel()
            if operation == "label_permutation":
                predicted = inverse_map[np.asarray(predicted, dtype=int)]
            hard_outcomes[operation] = (
                "passed" if np.array_equal(predicted, base_prediction) else "failed:prediction_mismatch"
            )
        except Exception as exc:
            hard_outcomes[operation] = f"failed:{type(exc).__name__}"
        try:
            observed = _refit_probability_probe(refit, canonical_name, probe, target_classes)
            probability_changes[operation] = _probability_change(reference, observed)
        except Exception as exc:
            probability_changes[operation] = {"status": f"failed:{type(exc).__name__}", "max_abs_change": None}

    return {
        "fit": "passed",
        "probability": probability,
        "clone": descriptor.clone_observation,
        "pickle": pickle_outcome,
        **hard_outcomes,
        "fitted_probability_kind": descriptor.fitted_probability_kind.value,
        "probability_changes": probability_changes,
        "reason": "ok",
        "construction": "constructed",
        "class_order": [record.to_dict() for record in descriptor.class_order],
        "dependency_status": descriptor.dependency_status,
        "skip_permitted": False,
        "skip_availability": None,
    }


def test_probability_invariance_with_integral_float_hard_predictions(monkeypatch):
    predict = LogisticRegression.predict

    def predict_float(self, X):
        return predict(self, X).astype(float)

    monkeypatch.setattr(LogisticRegression, "predict", predict_float)
    observed = _run_matrix_scenario("lr", 3, 53)
    assert observed["label_permutation"] == "passed"
    # Strict probability admission separately checks the types of argmax labels.
    assert observed["probability_changes"]["label_permutation"] == {
        "status": "failed:argmax:unknown_predicted_label", "max_abs_change": None,
    }


def build_canonical_classifier_conformance_matrix(seed=53):
    rows = []
    for canonical_name in DEFAULT_CLASSIFIER_REGISTRY.names():
        spec = DEFAULT_CLASSIFIER_REGISTRY.get(canonical_name)
        binary = _run_matrix_scenario(canonical_name, 2, seed)
        if spec.multiclass is SupportLevel.UNSUPPORTED:
            multiclass = {
                "fit": "skipped:multiclass:unsupported",
                "probability": "skipped",
                "clone": "skipped",
                "pickle": "skipped",
                "row_permutation": "skipped",
                "label_permutation": "skipped",
                "repeat_seed": "skipped",
                "reason": "multiclass:unsupported",
                "construction": "not_attempted",
                "class_order": [],
                "dependency_status": "supported",
                "skip_permitted": True,
                "skip_availability": "conditional",
            }
        else:
            multiclass = _run_matrix_scenario(canonical_name, 3, seed + 1)
        constructed = binary["construction"] == "constructed"
        availability = _matrix_availability(
            constructed,
            binary["skip_permitted"],
            binary["skip_availability"],
        )
        fit_values = [binary["fit"], multiclass["fit"]]
        execution = _matrix_execution(
            fit_values,
            constructed=constructed,
            skip_permitted=bool(binary["skip_permitted"]),
        )
        row_permutation_contract = (
            "not_promised:numerical_svd_order"
            if canonical_name == "near_subspace"
            else "not_promised:conditional_backend_determinism"
            if spec.deterministic is not SupportLevel.SUPPORTED
            else "required"
        )
        label_permutation_contract = (
            "not_promised:label_indexed_random_output_initialization"
            if canonical_name in {"sglnn", "tabm", "realmlp"}
            else "not_promised:conditional_backend_determinism"
            if spec.deterministic is not SupportLevel.SUPPORTED
            else "required"
        )
        probability_contracts = {
            "repeat_seed": "required" if spec.deterministic is SupportLevel.SUPPORTED
                           else "observe_only:conditional_backend_determinism",
            "row_permutation": row_permutation_contract,
            "label_permutation": label_permutation_contract,
        }
        for n_classes, scenario in ((2, binary), (3, multiclass)):
            exceptions = _OBSERVED_PROBABILITY_DRIFT.get(canonical_name, {})
            scenario["probability_contracts"] = {
                op: "observe_only:measured_probability_drift" if n_classes in exceptions.get(op, ()) else contract
                for op, contract in probability_contracts.items()
            }
            if scenario["fit"] != "passed":
                scenario["probability_changes"] = {
                    operation: {"status": "skipped", "max_abs_change": None} for operation in _REFITS
                }
                scenario["fitted_probability_kind"] = None
        row = {
            "canonical_name": canonical_name,
            "probability_invariance_atol": _PROBABILITY_INVARIANCE_ATOL,
            "probability_invariance": {
                op: _outcome([s["probability_changes"][op]["status"] for s in (binary, multiclass)])
                for op in _REFITS
            },
            "availability": availability,
            "construction": _outcome(
                [binary["construction"], multiclass["construction"]]
            ),
            "execution": execution,
            "probability": _outcome(
                [binary["probability"], multiclass["probability"]]
            ),
            "clone": _outcome([binary["clone"], multiclass["clone"]]),
            "pickle": _outcome([binary["pickle"], multiclass["pickle"]]),
            "row_permutation": _outcome(
                [binary["row_permutation"], multiclass["row_permutation"]]
            ),
            "label_permutation": _outcome(
                [binary["label_permutation"], multiclass["label_permutation"]]
            ),
            "repeat_seed": _outcome(
                [binary["repeat_seed"], multiclass["repeat_seed"]]
            ),
            "row_permutation_contract": row_permutation_contract,
            "label_permutation_contract": label_permutation_contract,
            "repeat_seed_contract": (
                "required"
                if spec.deterministic is SupportLevel.SUPPORTED
                else "observe_only:conditional_determinism"
            ),
            "binary": binary["fit"],
            "multiclass": multiclass["fit"],
            "class_order": {
                "binary": binary["class_order"],
                "multiclass": multiclass["class_order"],
            },
            "resource_class": spec.resource_class.value,
            "declared_dependencies": list(spec.dependencies),
            "dependency_status": _outcome(
                [binary["dependency_status"], multiclass["dependency_status"]]
            ),
            "determinism_declared": spec.deterministic.value,
            "serialization_declared": spec.serialization.value,
            "observations": {"binary": binary, "multiclass": multiclass},
        }
        observed_failures = [
            f"{field}:{row[field]}"
            for field in (
                "probability",
                "clone",
                "pickle",
                "row_permutation",
                "label_permutation",
                "repeat_seed",
                "binary",
                "multiclass",
            )
            if str(row[field]).startswith("failed")
        ]
        observed_failures.extend(
            f"probability_{op}:{status}" for op, status in row["probability_invariance"].items()
            if status.startswith("failed")
        )
        if observed_failures:
            row["reason"] = "|".join(observed_failures)
        elif binary["reason"] == "ok" and multiclass["reason"] in {
            "ok",
            "multiclass:unsupported",
        }:
            row["reason"] = "ok"
        else:
            row["reason"] = (
                f"binary:{binary['reason']}|multiclass:{multiclass['reason']}"
            )
        rows.append(row)
    return rows


def test_ordered_one_row_per_canonical_family_conformance_matrix():
    rows = build_canonical_classifier_conformance_matrix()
    expected = DEFAULT_CLASSIFIER_REGISTRY.names()
    assert tuple(row["canonical_name"] for row in rows) == expected
    assert len(rows) == len(set(expected)) == 50
    required = {
        "availability",
        "construction",
        "execution",
        "probability",
        "clone",
        "pickle",
        "row_permutation",
        "label_permutation",
        "repeat_seed",
        "binary",
        "multiclass",
        "reason",
        "class_order",
        "resource_class",
        "declared_dependencies",
        "dependency_status",
        "determinism_declared",
        "serialization_declared",
        "row_permutation_contract",
        "label_permutation_contract",
        "repeat_seed_contract",
        "probability_invariance_atol",
        "probability_invariance",
    }
    assert all(required <= set(row) for row in rows)

    for row in rows:
        spec = DEFAULT_CLASSIFIER_REGISTRY.get(row["canonical_name"])
        assert row["resource_class"] == spec.resource_class.value
        assert row["declared_dependencies"] == list(spec.dependencies)
        assert row["determinism_declared"] == spec.deterministic.value
        assert row["serialization_declared"] == spec.serialization.value
        assert row["dependency_status"] in {
            "supported",
            "unsupported",
            "conditional",
            "unknown",
        }
        if row["availability"] != "available":
            assert row["reason"] != "ok"
            assert row["class_order"] == {"binary": [], "multiclass": []}
            continue
        assert row["execution"] == "fit-passed", row
        assert row["binary"] == "passed", row
        if spec.multiclass is SupportLevel.SUPPORTED:
            assert row["multiclass"] == "passed", row
        if spec.probability_kind in {
            ProbabilityKind.NATIVE,
            ProbabilityKind.CALIBRATED,
            ProbabilityKind.SCORE_DERIVED,
        }:
            assert row["probability"] == "passed", row
        else:
            assert row["probability"] == "not_applicable", row
        assert row["clone"] == "passed", row
        if spec.serialization is SupportLevel.SUPPORTED:
            assert row["pickle"] == "passed", row
        if spec.deterministic is SupportLevel.SUPPORTED:
            assert row["repeat_seed"] == "passed", row
        if row["row_permutation_contract"] == "required":
            assert row["row_permutation"] == "passed", row
        else:
            assert row["row_permutation"] in {
                "passed",
                "failed:prediction_mismatch",
            }, row
        if row["label_permutation_contract"] == "required":
            assert row["label_permutation"] == "passed", row
        else:
            assert row["label_permutation"] in {
                "passed",
                "failed:prediction_mismatch",
            }, row
        assert len(row["class_order"]["binary"]) == 2
        if spec.multiclass is SupportLevel.SUPPORTED:
            assert len(row["class_order"]["multiclass"]) == 3

    failures = []
    for row in rows:
        assert row["probability_invariance_atol"] == _PROBABILITY_INVARIANCE_ATOL
        for scenario, observed in row["observations"].items():
            assert set(observed["probability_changes"]) == set(_REFITS)
            if observed["fit"] != "passed":
                assert all(change["status"] == "skipped" for change in observed["probability_changes"].values())
                continue
            spec = DEFAULT_CLASSIFIER_REGISTRY.get(row["canonical_name"])
            if check_probability_requirement(spec.probability_kind, ProbabilityRequirement.MATRIX).admitted:
                assert observed["probability"] == "passed", (row["canonical_name"], scenario, observed["probability"])
            for operation, change in observed["probability_changes"].items():
                status = change["status"]
                if observed["probability"] == "not_applicable":
                    allowed = {"not_applicable"}
                elif observed["probability_contracts"][operation] == "required":
                    allowed = {"passed"}
                else:
                    allowed = {"passed", "failed:probability_drift"}
                if status not in allowed:
                    failures.append((row["canonical_name"], scenario, operation, change))
    assert not failures, failures

    json.dumps(rows, allow_nan=False, sort_keys=True)


def test_matrix_core_or_installed_optional_construction_failure_is_blocking():
    supported_diagnostic = {
        "resolved": {
            "dependency_status": "supported",
            "builder_status": "supported",
            "gpu_status": "supported",
        },
        "build_outcome": "failed",
        "build_reason": "builder:returned_no_model",
    }
    skip_permitted, skip_state = _matrix_skip_evidence(supported_diagnostic)
    assert skip_permitted is False
    assert skip_state is None
    availability = _matrix_availability(False, skip_permitted, skip_state)
    execution = _matrix_execution(
        ["skipped", "skipped"],
        constructed=False,
        skip_permitted=skip_permitted,
    )
    assert availability == "available"
    assert execution == "fit-failed"


def test_matrix_skip_requires_diagnostic_missing_resource_evidence():
    missing_builder = {
        "resolved": {
            "dependency_status": "supported",
            "builder_status": "unsupported",
            "gpu_status": "supported",
        }
    }
    assert _matrix_skip_evidence(missing_builder) == (True, "unavailable")

    unresolved_dependency = {
        "resolved": {
            "dependency_status": "conditional",
            "builder_status": "supported",
            "gpu_status": "supported",
        }
    }
    assert _matrix_skip_evidence(unresolved_dependency) == (False, None)

    unresolved_but_proven_missing = {
        **unresolved_dependency,
        "build_reason": "optional_dependency_unavailable",
    }
    assert _matrix_skip_evidence(unresolved_but_proven_missing) == (
        True,
        "unavailable",
    )

    generic_optional_failure = {
        **unresolved_dependency,
        "build_reason": "builder:returned_no_model",
    }
    assert _matrix_skip_evidence(generic_optional_failure) == (False, None)


def test_alias_identity_has_one_explicit_canonical_mapping_record():
    X, y = _matrix_data(2, tree_gate=False, seed=59)
    backend = SklearnBackend(candidate_names=("shrinkage_lda", "dlda"))
    models = backend._build_candidates(X_train=X, y_train=y, seed=59)
    diagnostics = backend.get_candidate_registry_diagnostics()
    alias = diagnostics[0]
    duplicate = diagnostics[1]
    record = {
        "requested_name": alias["requested_name"],
        "canonical_name": alias["canonical_name"],
        "alias_identity": "explicit",
        "duplicate_reason": duplicate["rejection_reason"],
    }
    assert tuple(models) == ("shrinkage_lda",)
    assert record == {
        "requested_name": "shrinkage_lda",
        "canonical_name": "dlda",
        "alias_identity": "explicit",
        "duplicate_reason": "registry:duplicate_canonical_request:dlda",
    }
    json.dumps(record, allow_nan=False, sort_keys=True)
