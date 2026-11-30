"""Golub voting is opt-in, binary, and selected through the actual backend."""
import pickle

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold

from tabnetics.classification.backends import MNPOClassifierBackend, SklearnBackend
from tabnetics.classification.registry import ProbabilityKind, SupportLevel, get_classifier_spec
from tabnetics.pipeline.pipeline import ClassificationConfig


NAME = "golub_weighted_vote"


def test_golub_backend_cv_refit_and_serialization():
    X, encoded = make_classification(n_samples=72, n_features=12, n_informative=7,
                                    n_redundant=1, random_state=253)
    y = np.where(encoded, "case", "control")
    folds = list(StratifiedKFold(3, shuffle=True, random_state=253).split(X, y))
    model, name, score, _, n, meta = SklearnBackend(
        candidate_names=(NAME,), max_train_test_gap=0,
    ).fit_and_select(X, y, seed=253, n_classes=2,
                     class_counts=np.unique(y, return_counts=True)[1], cv_plan=folds)
    assert name == NAME and n == 3 and np.isfinite(score)
    assert tuple(meta["model_cv_evaluated_candidates"]) == (NAME,)
    assert not meta["model_cv_failed_candidates"]
    model.fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    np.testing.assert_allclose(restored.decision_function(X), model.decision_function(X))
    assert not hasattr(model, "predict_proba")


@pytest.mark.parametrize("n_classes,weighted", [(3, False), (2, True)])
def test_golub_rejects_unsupported_backend_requests(n_classes, weighted):
    X = np.arange(180, dtype=float).reshape(30, 6)
    y = np.arange(30) % n_classes
    models = SklearnBackend(candidate_names=(NAME,))._build_candidates(
        X_train=X, y_train=y, seed=253, sample_weight_requested=weighted,
    )
    assert NAME not in models


def test_golub_registry_defaults_and_benchmark_cli():
    spec = get_classifier_spec(NAME)
    assert spec.multiclass is SupportLevel.UNSUPPORTED
    assert spec.effective_sample_weight is SupportLevel.UNSUPPORTED
    assert spec.probability_kind is ProbabilityKind.NONE
    assert NAME not in ClassificationConfig().model_candidates
    from tabnetics.benchmarks.runner import build_arg_parser
    assert build_arg_parser().parse_args(["--model-candidates", NAME]).model_candidates == [NAME]


@pytest.mark.parametrize("width", [300, 3000])
def test_golub_explicit_request_survives_hdlss_filter(width):
    _, candidates, dropped = MNPOClassifierBackend(candidate_names=(NAME,))._filtered_candidates_by_regime(
        n_samples=60, n_features=width, n_classes=2,
    )
    assert candidates == [NAME] and not dropped
