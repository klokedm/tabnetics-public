"""EBM integration: optional installation, real labels/probabilities, resampling."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

import tabnetics.classification.backends as backends
from tabnetics.classification.registry import ProbabilityKind, SupportLevel, get_classifier_spec


def _data(n_classes=2):
    X, encoded = make_classification(
        n_samples=90, n_features=6, n_informative=4, n_redundant=0,
        n_classes=n_classes, n_clusters_per_class=1, random_state=17,
    )
    return X, np.asarray([f"class_{i}" for i in encoded])


@pytest.mark.parametrize("n_classes", [2, 3])
def test_real_ebm_fit_probability_labels_clone_and_pickle(n_classes):
    pytest.importorskip("interpret.glassbox")
    X, y = _data(n_classes)
    backend = backends.SklearnBackend(candidate_names=("ebm",), n_jobs=1)
    model = backend._build_candidates(X_train=X, y_train=y, seed=11)["ebm"]
    # Fit the actual upstream implementation; shorter training for contract tests.
    model.set_params(max_rounds=40, outer_bags=2, interactions=2)
    weights = np.linspace(0.5, 1.5, len(y))
    model.fit(X, y, sample_weight=weights)
    probabilities = model.predict_proba(X[:12])
    assert probabilities.shape == (12, n_classes)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(model.classes_, np.unique(y))
    np.testing.assert_array_equal(model.predict(X[:12]), model.classes_[probabilities.argmax(axis=1)])
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict_proba(X[:12]), probabilities)
    np.testing.assert_allclose(clone(model).fit(X, y, sample_weight=weights).predict_proba(X[:12]), probabilities)
    assert model.n_jobs == 1


def test_missing_optional_ebm_is_visible_and_does_not_change_other_candidates(monkeypatch):
    monkeypatch.setattr(backends, "ExplainableBoostingClassifier", None)
    X, y = _data()
    backend = backends.SklearnBackend(candidate_names=("ebm", "ridge"))
    candidates = backend._build_candidates(X_train=X, y_train=y, seed=1)
    assert set(candidates) == {"ridge"}
    diagnostic = backend.get_candidate_registry_diagnostics()[0]
    assert diagnostic["admission_outcome"] == "rejected"
    assert diagnostic["rejection_reason"] == "dependency:interpret_core:unavailable"


def test_ebm_rejects_structured_resampling_instead_of_using_hidden_iid_split():
    pytest.importorskip("interpret.glassbox")
    X, y = _data()
    backend = backends.SklearnBackend(candidate_names=("ebm",))
    assert backend._build_candidates(
        X_train=X, y_train=y, seed=1, structured_resampling_requested=True,
    ) == {}
    assert "structured_resampling" in backend.get_candidate_registry_diagnostics()[0]["rejection_reason"]
    spec = get_classifier_spec("ebm")
    assert spec.probability_kind is ProbabilityKind.NATIVE
    assert spec.structured_resampling is SupportLevel.UNSUPPORTED


def test_explicit_ebm_allowed_in_hdlss_without_changing_default_candidates():
    backend = backends.MNPOClassifierBackend(candidate_names=("ebm",))
    _, candidates, dropped = backend._filtered_candidates_by_regime(
        n_samples=60, n_features=3000, n_classes=2,
    )
    assert candidates == ["ebm"]
    assert not dropped
    from tabnetics.pipeline.config import ClassificationConfig
    assert "ebm" not in ClassificationConfig().model_candidates
    from tabnetics.benchmarks.runner import build_arg_parser
    assert build_arg_parser().parse_args(["--model-candidates", "ebm"]).model_candidates == ["ebm"]
