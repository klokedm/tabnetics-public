"""Regression tests for public Stage-2 objectives and candidate qualification."""
import time

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

from tabnetics.classification.backends import SklearnBackend
from tabnetics.pipeline.pipeline import ClassificationConfig, DFFSConfig, DistributionFeatureSelectionPipeline


class ProbabilityFixture(ClassifierMixin, BaseEstimator):
    """Fixed predictions with deliberately reversed probability columns."""

    def __init__(self, confident=False, delay=0.0):
        self.confident = confident
        self.delay = delay

    def fit(self, X, y, sample_weight=None):
        time.sleep(self.delay)
        self.classes_ = np.unique(y)[::-1]
        return self

    def predict(self, X):
        index = X[:, 0].astype(int)
        wrong = self.confident & (index % 8 == 0)
        return self.classes_[::-1][(index + wrong) % len(self.classes_)]

    def predict_proba(self, X):
        p = .97 if self.confident else .51
        other = (1 - p) / (len(self.classes_) - 1)
        return np.where(self.predict(X)[:, None] == self.classes_, p, other)


def _backend(monkeypatch, models, **options):
    backend = SklearnBackend(candidate_names=tuple(models), **options)
    monkeypatch.setattr(backend, "_build_candidates", lambda **kw: models)
    return backend


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("scoring", ["roc_auc", "neg_brier_score", "neg_log_loss", "balanced_accuracy"])
def test_scores_match_independent_fold_metrics(monkeypatch, n_classes, weighted, scoring):
    X = np.arange(60).reshape(-1, 1)
    y = np.asarray(["first", "middle", "third"])[X[:, 0] % n_classes]
    classes, counts = np.unique(y, return_counts=True)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=4).split(X, y))
    weights = 1 + X[:, 0] % 7 if weighted else None
    backend = _backend(monkeypatch, {"lr": ProbabilityFixture(True)}, max_train_test_gap=1.0)
    _, name, score, std, n, meta = backend.fit_and_select(
        X, y, seed=15, n_classes=n_classes, class_counts=counts, scoring=scoring,
        cv_plan=splits, sample_weight=weights,
    )

    expected = []
    gaps = []
    for train, test in splits:
        model = ProbabilityFixture(True).fit(X[train], y[train])
        p = model.predict_proba(X[test])[:, ::-1]
        w = weights[test] if weighted else None
        test_ba = balanced_accuracy_score(y[test], model.predict(X[test]), sample_weight=w)
        train_w = weights[train] if weighted else None
        train_ba = balanced_accuracy_score(y[train], model.predict(X[train]), sample_weight=train_w)
        gaps.append(train_ba - test_ba)
        if scoring == "roc_auc":
            value = roc_auc_score(y[test], p[:, 1] if n_classes == 2 else p,
                                  multi_class="ovr", average="macro", sample_weight=w)
        elif scoring == "neg_log_loss":
            value = -log_loss(y[test], p, labels=classes, sample_weight=w)
        elif scoring == "neg_brier_score":
            if n_classes == 2:
                losses = ((y[test] == classes[1]) - p[:, 1]) ** 2
            else:
                losses = sum(((y[test] == label) - p[:, i]) ** 2 for i, label in enumerate(classes))
            value = -np.average(losses, weights=w)
        else:
            value = test_ba
        expected.append(value)
    assert name == "lr" and n == 3
    assert meta["model_cv_scoring"] == scoring
    assert meta["model_cv_train_test_gaps"]["lr"] == pytest.approx(np.mean(gaps))
    assert score == pytest.approx(np.mean(expected))
    assert std == pytest.approx(np.std(expected, ddof=1))


@pytest.mark.parametrize("workers", [1, 2])
def test_configured_order_breaks_ties_and_objective_changes_winner(monkeypatch, workers):
    X = np.arange(48).reshape(-1, 1)
    y = X[:, 0] % 2
    options = dict(seed=7, n_classes=2, class_counts=[24, 24], cv_splits=3)
    models = {"lr": ProbabilityFixture(delay=.01), "nb": ProbabilityFixture(True)}
    backend = _backend(monkeypatch, models, n_jobs=workers)
    assert backend.fit_and_select(X, y, **options)[1] == "lr"
    assert backend.fit_and_select(X, y, scoring="neg_brier_score", **options)[1] == "nb"
    models["nb"] = ProbabilityFixture()
    outcome = backend.fit_and_select(X, y, scoring="neg_log_loss", **options)
    assert outcome[1] == "lr"
    assert outcome[-1]["model_cv_evaluated_candidates"] == ("lr", "nb")


def test_stage2_probability_response_failures_are_explicit():
    X = np.arange(48).reshape(-1, 1)
    y = X[:, 0] % 2
    options = dict(seed=7, n_classes=2, class_counts=[24, 24], cv_splits=3)
    backend = SklearnBackend(candidate_names=("svm_linear", "lr"))
    outcome = backend.fit_and_select(X, y, scoring="neg_log_loss", **options)
    assert outcome[1] == "lr"
    assert "probability_kind" in outcome[-1]["model_cv_candidate_failure_reasons"]["svm_linear"]
    with pytest.raises(ValueError, match="No candidate could be scored with neg_log_loss"):
        SklearnBackend(candidate_names=("svm_linear",)).fit_and_select(X, y, scoring="neg_log_loss", **options)
    with pytest.raises(ValueError, match="at least two rows per class"):
        backend.fit_and_select(X[:3], y[:3], seed=7, n_classes=2, class_counts=[2, 1], scoring="roc_auc")
    with pytest.raises(ValueError, match="Unsupported sklearn Stage-2 scorer"):
        backend.fit_and_select(X, y, scoring="accuracy", **options)


def test_probability_gap_fallback_has_measurements_and_explicit_reason(monkeypatch):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(48, 6))
    y = np.arange(48) % 2
    backend = _backend(monkeypatch, {"svm_linear": SVC(kernel="linear"),
                                     "rf": DecisionTreeClassifier(random_state=42)}, max_train_test_gap=.01)
    outcome = backend.fit_and_select(
        X, y, seed=42, n_classes=2, class_counts=[24, 24], scoring="neg_log_loss", cv_splits=3,
    )
    _, name, score, _, n, meta = outcome
    assert name == "rf" and np.isnan(score) and n == 0
    assert meta["model_cv_gap_rejected"] == ("rf",)
    assert set(meta["model_cv_candidate_raw_scores"]) == {"rf"}
    assert meta["classification_selected_identity"]["fallback_reason"] == "no_finite_cv_score"


@pytest.mark.parametrize("scoring", ["neg_brier_score", "roc_auc"])
def test_pipeline_dispatches_public_scorer(scoring):
    cfg = DFFSConfig(classification=ClassificationConfig(stage2_scoring=scoring))
    assert cfg.model_cv_scoring == scoring
    assert DFFSConfig(model_cv_scoring=scoring).classification.stage2_scoring == scoring
    X = np.arange(48).reshape(-1, 1)
    pipeline = DistributionFeatureSelectionPipeline(cfg)
    out = pipeline._select_model_via_cv_scored(X, X[:, 0] % 2, seed=4)
    assert out[-1]["model_cv_scoring"] == scoring
    assert np.isfinite(out[2])


@pytest.mark.parametrize("kwargs", [
    {"backend": "optuna"}, {"selection_mode": "mnpo_hybrid"},
    {"native_categorical_stage2_enabled": True}, {"use_hybrid_score": True},
])
def test_unsupported_dispatch_rejected(kwargs):
    with pytest.raises(ValueError, match="requires ordinary sklearn selection"):
        ClassificationConfig(stage2_scoring="roc_auc", **kwargs)


def test_benchmark_cli_scorer_survives_clone_and_public_pipeline_run():
    from sklearn.datasets import make_classification
    from tabnetics.benchmarks import runner

    args = runner.build_arg_parser().parse_args([
        "--datasets", "synthetic_easy_dfshift", "--stage2-scoring", "neg_log_loss",
    ])
    cfg = runner.clone_config(runner._build_base_config(args, runner.BENCHMARK_DATASETS["synthetic_easy_dfshift"], seed=11))
    assert cfg.classification.stage2_scoring == cfg.model_cv_scoring == "neg_log_loss"
    smoke = DFFSConfig(
        classification=ClassificationConfig(stage2_scoring=cfg.model_cv_scoring, stage2_max_train_test_gap=0.0),
        enabled_methods=("anova_f",), selection_strategy="legacy_voting", n_final_features=4,
        apply_cdf_transform=False, stage2_ratio_augmentation_enabled=False, model_candidates=("lr",),
        include_elastic_net_model=False, include_rf_model=False, include_knn_model=False,
        include_svm_linear_model=False, include_dlda_model=False, include_nb_model=False,
    )
    X, y = make_classification(n_samples=60, n_features=12, random_state=17)
    result = DistributionFeatureSelectionPipeline(smoke).run(X, y, dataset_name="stage2_smoke", seed=11)
    snapshot = result.config_snapshot
    assert snapshot["model_cv_scoring"] == "neg_log_loss"
    assert np.isfinite(snapshot["model_cv_candidate_raw_scores"]["lr"])
    assert snapshot["model_cv_candidate_raw_scores"]["lr"] < 0
    assert 0 <= result.balanced_accuracy <= 1
