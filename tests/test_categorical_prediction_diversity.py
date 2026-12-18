"""T-AUDIT-INV-01: nominal-label geometry, failure contracts and full consumers."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
from sklearn.datasets import make_classification

from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.config import FeatureSelectorConfig, MNPOConfig, OracleConfig
from tabnetics.feature_selection.cv import fit_and_score_fold, fit_and_score_fold_multimodel
from tabnetics.feature_selection.prediction_diversity import (
    PredictionSignalError,
    aligned_class_signal,
    categorical_prediction_similarity,
    legacy_prediction_similarity,
)


PERFORMANCE = dict(
    performance_balanced_weight=0.6, performance_macro_f1_weight=0.4,
    performance_use_adaptive_imbalance=False, performance_imbalance_ratio_trigger=1.75,
    performance_min_classes_for_adaptive=3,
)


def entry(signal, selected=0, classes=None):
    values = np.asarray(signal, dtype=float)
    return dict(
        prediction_signal=values, prediction_signal_kind="categorical",
        prediction_classes=np.arange(values.shape[1]) if classes is None else np.asarray(classes),
        prediction_row_ids=np.column_stack([np.zeros(len(values), dtype=int), np.arange(len(values))]),
        selected_indices=np.array([selected]), score_vector=np.eye(3)[selected],
        performance_scores=np.array([0.7, 0.7]), performance_mean=0.7,
        stability=0.5, complexity=0.5, robustness=0.7, n_samples=len(values), n_features=3,
    )


def test_audit_witness_all_class_bijections_and_both_consumers():
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([0, 0, 1, 2, 2, 2])
    rename = np.array([0, 2, 1])
    assert legacy_prediction_similarity(a, b) > 0.90
    assert legacy_prediction_similarity(rename[a], rename[b]) < 0.90
    selector = FeatureSelector(diversity_oracle_mode="categorical", portfolio_size=2)
    reference_scores = None
    for permutation in permutations(range(3)):
        mapping = np.asarray(permutation)
        evaluation = {
            "a": entry(np.eye(3)[mapping[a]], 0),
            "b": entry(np.eye(3)[mapping[b]], 1),
            "duplicate": entry(np.eye(3)[mapping[a]], 2),
        }
        similarity, count = categorical_prediction_similarity(evaluation["a"], evaluation["b"])
        assert similarity == pytest.approx(5 / 6)
        assert count == 6
        names = list(evaluation)
        # Duplicate ranked second is excluded; b is admitted before backfill.
        assert selector._extract_portfolio(names, np.array([0.6, 0.1, 0.3]), evaluation) == [0, 1]
        _, scores, _, meta = selector._estimate_oracle_preferences(names, evaluation)
        if reference_scores is None:
            reference_scores = scores["diversity"]
        np.testing.assert_allclose(scores["diversity"], reference_scores)
        assert meta["diversity"]["unavailable_pairs"] == 0


@pytest.mark.parametrize("n_classes", [2, 3, 12])
def test_probability_geometry_class_and_row_permutations(n_classes):
    rng = np.random.default_rng(19)
    a, b = [rng.dirichlet(np.ones(n_classes), size=30) for _ in range(2)]
    expected = categorical_prediction_similarity(entry(a), entry(b))[0]
    for _ in range(12):
        cols = rng.permutation(n_classes)
        rows = rng.permutation(len(a))
        got = categorical_prediction_similarity(entry(a[rows][:, cols]), entry(b[rows][:, cols]))[0]
        assert got == pytest.approx(expected, abs=1e-14)


def test_missing_fold_class_zero_column_and_non_probability_fallback():
    probs = aligned_class_signal(
        ["c", "a"], ["a", "b", "c"],
        probabilities=[[0.7, 0.3], [0.2, 0.8]], model_classes=["c", "a"],
    )
    np.testing.assert_allclose(probs, [[0.3, 0.0, 0.7], [0.8, 0.0, 0.2]])
    np.testing.assert_array_equal(aligned_class_signal(["c", "a"], ["a", "b", "c"]),
                                  [[0, 0, 1], [1, 0, 0]])
    with pytest.raises(PredictionSignalError):
        aligned_class_signal(["unknown"], ["a", "b"])


def test_constant_and_failed_rows_have_explicit_conservative_geometry():
    a = entry(np.tile([1.0, 0.0, 0.0], (5, 1)))
    b = entry(np.tile([0.0, 1.0, 0.0], (5, 1)))
    assert categorical_prediction_similarity(a, a) == (1.0, 5)
    assert categorical_prediction_similarity(a, b) == (0.0, 5)
    b["prediction_signal"][0] = np.nan
    assert categorical_prediction_similarity(a, b) == (0.0, 4)
    b["prediction_signal"][:] = np.nan
    assert categorical_prediction_similarity(a, b) == (1.0, 0)
    selector = FeatureSelector(diversity_oracle_mode="categorical")
    _, _, _, meta = selector._estimate_oracle_preferences(["a", "b"], {"a": a, "b": b})
    assert meta["diversity"]["unavailable_pairs"] == 1
    assert meta["diversity"]["common_valid_rows"] == [[-1, 0], [0, -1]]


@pytest.mark.parametrize("defect", ["flat", "short", "partial_nan", "infinite", "negative", "unnormalized",
                                  "class_order", "row_order", "duplicate_rows", "missing_kind"])
def test_malformed_signals_fail_closed_in_both_consumers(defect):
    a = entry(np.tile([0.2, 0.3, 0.5], (6, 1)))
    b = deepcopy(a)
    if defect == "flat":
        b["prediction_signal"] = b["prediction_signal"].ravel()
    elif defect == "short":
        b["prediction_signal"] = b["prediction_signal"][:-1]
    elif defect in {"partial_nan", "infinite", "negative", "unnormalized"}:
        b["prediction_signal"][0, 0] = {"partial_nan": np.nan, "infinite": np.inf,
                                        "negative": -0.2, "unnormalized": 0.4}[defect]
    elif defect == "class_order":
        b["prediction_classes"] = np.array([1, 0, 2])
    elif defect == "row_order":
        b["prediction_row_ids"] = b["prediction_row_ids"][::-1]
    elif defect == "duplicate_rows":
        b["prediction_row_ids"][1] = b["prediction_row_ids"][0]
    else:
        b.pop("prediction_signal_kind")
    selector = FeatureSelector(diversity_oracle_mode="categorical", portfolio_size=2)
    with pytest.raises(PredictionSignalError):
        selector._extract_portfolio(["a", "b"], np.array([0.7, 0.3]), {"a": a, "b": b})
    with pytest.raises(PredictionSignalError):
        selector._estimate_oracle_preferences(["a", "b"], {"a": a, "b": b})


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_real_cv_label_renaming_and_class_axis(multi, n_classes):
    X, y = make_classification(n_samples=100, n_features=8, n_informative=6,
                               n_redundant=0, n_classes=n_classes, random_state=12)
    fn = fit_and_score_fold_multimodel if multi else fit_and_score_fold
    extra = dict(eval_models=("lr_l2", "linear_svc"), eval_aggregate="mean", eval_cvar_alpha=0.33) if multi else {}
    original = fn(X[:70], y[:70], X[70:], y[70:], "classification", 12,
                  prediction_classes=np.arange(n_classes), **PERFORMANCE, **extra)
    labels = np.array(["zebra", "ant", "horse"])[:n_classes]
    renamed = fn(X[:70], labels[y[:70]], X[70:], labels[y[70:]], "classification", 12,
                 prediction_classes=labels, **PERFORMANCE, **extra)
    assert original[0] == pytest.approx(renamed[0])
    np.testing.assert_allclose(original[1], renamed[1], atol=1e-8)
    assert original[1].shape == (30, n_classes)


@pytest.mark.parametrize("multi", [False, True])
def test_single_class_fold_with_global_vocabulary(multi):
    fn = fit_and_score_fold_multimodel if multi else fit_and_score_fold
    extra = dict(eval_models=("lr_l2",), eval_aggregate="mean", eval_cvar_alpha=0.33) if multi else {}
    result = fn(np.ones((4, 2)), np.array(["b"] * 4), np.ones((2, 2)), np.array(["a", "b"]),
                "classification", 12, prediction_classes=["a", "b", "c"], **PERFORMANCE, **extra)
    np.testing.assert_array_equal(result[1], [[0, 1, 0], [0, 1, 0]])


def test_multimodel_hard_fallback_and_failed_primary(monkeypatch):
    import tabnetics.feature_selection.cv as cv
    X, y = make_classification(n_samples=60, n_features=5, random_state=0)
    extra = dict(eval_aggregate="mean", eval_cvar_alpha=0.33, prediction_classes=[0, 1], **PERFORMANCE)
    _, hard, _ = fit_and_score_fold_multimodel(X[:40], y[:40], X[40:], y[40:], "classification", 0,
                                              eval_models=("linear_svc",), **extra)
    assert np.isin(hard, [0, 1]).all()
    np.testing.assert_array_equal(hard.sum(axis=1), 1)
    class Broken:
        def fit(self, X, y):
            raise RuntimeError("intentional model failure")
    monkeypatch.setattr(cv, "_get_eval_model", lambda *args: Broken())
    _, failed, meta = fit_and_score_fold_multimodel(X[:40], y[:40], X[40:], y[40:], "classification", 0,
                                                  eval_models=("lr_l2",), **extra)
    assert failed.shape == (20, 2) and np.isnan(failed).all()
    assert meta["_evaluation_failures_total"] == 1

    class Malformed:
        classes_ = np.array([0, 1])
        def fit(self, X, y):
            return self
        def predict(self, X):
            return np.zeros(len(X), dtype=int)
        def predict_proba(self, X):
            return np.full((len(X), 2), "not-a-number", dtype=object)
    monkeypatch.setattr(cv, "_get_eval_model", lambda *args: Malformed())
    with pytest.raises(PredictionSignalError):
        fit_and_score_fold_multimodel(X[:40], y[:40], X[40:], y[40:], "classification", 0,
                                     eval_models=("lr_l2",), **extra)


def test_candidate_library_preserves_global_axis_fold_rows_and_failures(monkeypatch):
    selector = FeatureSelector(diversity_oracle_mode="categorical")
    X = np.arange(18).reshape(6, 3)
    y = np.array([0, 1, 2, 0, 1, 2])
    splits = [(np.array([2, 3, 4, 5]), np.array([0, 1])), (np.arange(4), np.array([4, 5]))]
    monkeypatch.setattr(selector, "_get_inner_cv_splits", lambda *args: iter(splits))
    def score(X_train, y_train, X_val, y_val, *, prediction_classes):
        np.testing.assert_array_equal(prediction_classes, [0, 1, 2])
        if X_val[0, 0] == 12:
            raise RuntimeError("intentional failed fold")
        return 0.75, aligned_class_signal(y_val, prediction_classes)
    monkeypatch.setattr(selector, "_fit_and_score_fold", score)
    candidates = {"one": dict(selected_indices=np.array([0]), score_vector=np.ones(3))}
    evidence = selector._evaluate_candidate_library(X, y, candidates)["one"]
    assert evidence["prediction_signal"].shape == (4, 3)
    assert evidence["prediction_valid_rows"] == 2
    np.testing.assert_array_equal(evidence["prediction_row_ids"], [[0, 0], [0, 1], [1, 4], [1, 5]])
    assert np.isnan(evidence["prediction_signal"][2:]).all()
    monkeypatch.setattr(selector, "_fit_and_score_fold", lambda *args, **kwargs: (0.7, np.zeros(2)))
    with pytest.raises(PredictionSignalError):
        selector._evaluate_candidate_library(X, y, candidates)
    monkeypatch.setattr(selector, "_fit_and_score_fold", lambda X_train, y_train, X_val, y_val: (0.7, np.ones((2, 3)) / 3))
    with pytest.raises(PredictionSignalError, match="callback must accept"):
        selector._evaluate_candidate_library(X, y, candidates)


def test_config_roundtrip_and_full_selector_bijection():
    cfg = FeatureSelectorConfig(mnpo=MNPOConfig(diversity_oracle_mode="categorical"))
    assert FeatureSelector.from_config(cfg).diversity_oracle_mode == "categorical"
    assert OracleConfig(diversity_mode="categorical").diversity_mode == "categorical"
    assert FeatureSelector().diversity_oracle_mode == "legacy_jaccard"
    X, y = make_classification(n_samples=72, n_features=24, n_informative=10,
                               n_classes=3, n_clusters_per_class=1, random_state=14)
    outputs = []
    for target in [y, np.array([0, 2, 1])[y]]:
        selector = FeatureSelector(
            n_bootstrap_iterations=1, random_state=14, problem_type="classification",
            enabled_methods=["mutual_information", "anova_f", "linear_svm"],
            selection_strategy="mnpo_portfolio", diversity_oracle_mode="categorical",
            inner_cv_splits=3, inner_cv_repeats=1, mirror_descent_steps=30, portfolio_size=2,
        )
        _, result = selector.fit_transform(X, target, n_final_features=6, return_result_object=True)
        assert result.config["diversity_oracle_mode"] == "categorical"
        assert selector.mnpo_diagnostics_["oracle_pairwise_meta"]["diversity"]["unavailable_pairs"] == 0
        outputs.append((result.selected_feature_indices, selector.mnpo_diagnostics_["portfolio_candidates"]))
    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
    assert outputs[0][1] == outputs[1][1]


def test_regression_keeps_continuous_signal_and_legacy_geometry():
    selector = FeatureSelector(problem_type="regression", diversity_oracle_mode="categorical")
    rng = np.random.default_rng(33)
    X = rng.normal(size=(30, 3))
    y = X[:, 0] + rng.normal(size=30)
    candidates = {str(k): dict(selected_indices=np.array([k]), score_vector=np.eye(3)[k]) for k in range(3)}
    evidence = selector._evaluate_candidate_library(X, y, candidates)
    assert evidence["0"]["prediction_signal"].ndim == 1
    assert categorical_prediction_similarity(evidence["0"], evidence["1"])[0] == pytest.approx(
        legacy_prediction_similarity(evidence["0"]["prediction_signal"], evidence["1"]["prediction_signal"]))


def test_pipeline_and_cli_propagate_categorical_mode():
    from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline
    from tabnetics.benchmarks.runner import build_arg_parser
    config = DFFSConfig(fs_diversity_oracle_mode="categorical")
    selector = DistributionFeatureSelectionPipeline(config)._build_feature_selector(
        12, ("anova_f", "mutual_information"),
    )
    assert selector.diversity_oracle_mode == selector.oracle.diversity_mode == "categorical"
    args = build_arg_parser().parse_args(["--fs-diversity-oracle-mode", "categorical"])
    assert args.fs_diversity_oracle_mode == "categorical"
