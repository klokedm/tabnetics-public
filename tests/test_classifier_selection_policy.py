"""Public and backend checks for classifier allocation and paired fold choice."""

import pickle

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from tabnetics.classification.backends import (
    ClassifierCandidateAdmissionError,
    SklearnBackend,
)
from tabnetics.classification.selection import allocate_candidates, paired_fold_choice
from tabnetics.pipeline import (
    ClassificationConfig,
    DFFSClassifier,
    DFFSConfig,
    DistributionFeatureSelectionPipeline,
    FitResamplingContext,
    ResamplingPolicy,
)


def config(names, **kwargs):
    return DFFSConfig(
        random_seed=17,
        enabled_methods=("anova_f",),
        n_final_features=4,
        selection_strategy="legacy_voting",
        fs_augmentation_ranker="",
        apply_cdf_transform=False,
        stage2_ratio_augmentation_enabled=False,
        model_candidates=names,
        include_elastic_net_model=False,
        include_rf_model=False,
        include_knn_model=False,
        include_svm_linear_model=False,
        include_dlda_model=False,
        include_nb_model=False,
        model_cv_allocation="eligible",
        **kwargs,
    )


def dataset():
    return make_classification(n_samples=80, n_features=10, random_state=21)


def test_allocate_round_robin_respects_aliases_and_first_choice():
    requested = (
        "lr",
        "ridge",
        "elastic_net_lr",
        "dlda",
        "shrinkage_lda",
        "svm_rbf",
        "nb",
    )
    assert allocate_candidates(requested, 1) == ["lr"]
    assert allocate_candidates(requested, 4) == ["lr", "dlda", "svm_rbf", "nb"]
    assert allocate_candidates(requested, 5)[-1] == "ridge"
    assert allocate_candidates(requested, 0) == [
        s for s in requested if s != "shrinkage_lda"
    ]
    with pytest.raises(ValueError):
        allocate_candidates(requested, -1)


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_one_paired_se_is_invariant_to_common_fold_difficulty(scale):
    leader = np.array([0.60, 0.72, 0.94, 0.86]) * scale
    name, details = paired_fold_choice({"a": leader, "b": leader - 0.02})
    assert name == "a"
    assert details["contenders"] == ["a"]
    assert details["candidates"]["b"]["paired_se"] < 1e-12


def test_band_prefers_stability_then_cost_independent_of_order():
    scores = {"peak": [1.0, 0.5, 0.95], "steady": [0.8] * 3, "cheap": [0.8] * 3}
    costs = {"peak": 2.0, "steady": 1.0, "cheap": 0.1}
    name, details = paired_fold_choice(scores, costs=costs)
    assert name == "cheap" and details["leader"] == "peak"
    assert details == paired_fold_choice(dict(reversed(scores.items())), costs=costs)[1]
    assert (
        paired_fold_choice(
            {"a": [0.8] * 3, "b": [0.79] * 3}, costs={"a": 2, "b": 1}, margin=0.02
        )[0]
        == "b"
    )


@pytest.mark.parametrize(
    "bad", [{}, {"a": [0.9]}, {"a": [0, np.nan]}, {"a": [1, 0], "b": [1, 0, 0]}]
)
def test_incomplete_comparison_rejected(bad):
    with pytest.raises(ValueError):
        paired_fold_choice(bad)


def test_tree_and_missing_dependency_do_not_consume_slot(monkeypatch):
    monkeypatch.delenv("TABNETICS_TABDPT_CHECKPOINT", raising=False)
    X, y = dataset()
    cfg = config(
        ("rf", "tabdpt", "lr", "ridge", "nb", "dlda"), model_cv_runtime_max_candidates=2
    )
    pipe = DistributionFeatureSelectionPipeline(cfg)
    _, winner, _, _, _, info = pipe._select_model_via_cv_scored(X, y, seed=3)
    assert info["model_cv_effective_candidates"] == ("lr", "nb")
    assert winner in ("lr", "nb")
    assert info["model_cv_budget_excluded"] == ("ridge", "dlda")
    assert info["model_cv_dropped_candidates"] == ("rf", "tabdpt", "ridge", "dlda")
    rows = {
        r["requested_name"]: r for r in info["model_cv_candidate_registry_diagnostics"]
    }
    assert "tree_gate" in rows["rf"]["build_reason"]
    assert rows["ridge"]["evaluation_reason"] == "budget:eligible_cap"


def test_probability_eligibility_one_slot_and_no_excluded_lr_fallback():
    X, y = dataset()
    cfg = config(
        ("ridge", "svm_rbf", "lr", "nb"),
        exclude_model_candidates=("lr",),
        model_cv_runtime_max_candidates=1,
        model_cv_scoring="roc_auc",
    )
    pipe = DistributionFeatureSelectionPipeline(cfg)
    _, winner, _, _, _, info = pipe._select_model_via_cv_scored(X, y, seed=11)
    assert info["model_cv_effective_candidates"] == ("nb",)
    assert winner == "nb" and "lr" not in info["model_cv_requested_candidates"]
    with pytest.raises(ClassifierCandidateAdmissionError):
        SklearnBackend(candidate_names=("ridge",)).fit_and_select(
            X,
            y,
            seed=1,
            n_classes=2,
            class_counts=np.bincount(y),
            scoring="roc_auc",
            eligible_limit=1,
        )
    with pytest.raises(ValueError, match="exclusions"):
        DistributionFeatureSelectionPipeline(
            config(("lr",), exclude_model_candidates=("lr",))
        )._select_model_via_cv_scored(X, y, seed=11)


def test_weighted_group_selection_completes_identical_folds_and_enforces_cap():
    X, y = dataset()
    cfg = config(
        ("knn", "lr", "svm_rbf"),
        model_cv_runtime_max_candidates=1,
        model_cv_selection_rule="paired",
    )
    pipe = DistributionFeatureSelectionPipeline(cfg)
    pipe._active_fit_resampling_context = FitResamplingContext(
        n_rows=len(y),
        groups=tuple(np.arange(len(y)) // 2),
        sample_weights=tuple(np.linspace(0.5, 1.1, len(y))),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups",)
        ),
    )
    _, winner, _, _, n, info = pipe._select_model_via_cv_scored(X, y, seed=1)
    assert winner == "lr" and n == 5
    assert info["model_cv_effective_candidates"] == ("lr",)
    assert info["model_cv_paired_choice"]["folds"] == n
    assert info["model_cv_resampling_source"] == "resolved_plan"
    assert info["model_cv_sample_weight_cv_routed"]
    assert "knn" in info["model_cv_sample_weight_excluded_candidates"]


@pytest.mark.parametrize("order", [("nb", "lr", "dlda"), ("dlda", "lr", "nb")])
def test_paired_folds_repeatable_and_used_for_final_refit(order):
    X, y = dataset()
    info = []
    for threads in (1, 2):
        cfg = config(
            order,
            model_cv_selection_rule="paired",
            n_jobs=threads,
            model_cv_representation_scope="fold_local",
        )
        model = DFFSClassifier(config=cfg).fit(X, y)
        details = model.fit_provenance_["classifier_selection"]
        assert details["model_cv_paired_choice"]["selected"] == model.model_name_
        assert len(details["model_cv_fold_representations"]) == 5
        assert all(len(v) == 5 for v in details["model_cv_fold_scores"].values())
        assert model.config_snapshot_["model_cv_selection_rule"] == "paired"
        np.testing.assert_array_equal(
            pickle.loads(pickle.dumps(model)).predict(X), model.predict(X)
        )
        info.append(details["model_cv_paired_choice"])
    assert info[0] == info[1]


class FailedFit(BaseEstimator):
    def fit(self, X, y):
        if 0 not in X[:, 0]:
            raise RuntimeError("one missing fold")
        return self

    def predict(self, X):
        return X[:, 1].astype(int)


def test_perfect_partial_fit_never_beats_complete_candidate(monkeypatch):
    X, y = dataset()
    X[:, 0] = np.arange(len(y))
    X[:, 1] = y
    backend = SklearnBackend(candidate_names=("nb", "lr"), selection_rule="paired")
    monkeypatch.setattr(
        backend,
        "_build_candidates",
        lambda **kw: {"nb": FailedFit(), "lr": LogisticRegression()},
    )
    _, winner, _, _, folds, info = backend.fit_and_select(
        X,
        y,
        seed=3,
        n_classes=2,
        class_counts=np.bincount(y),
    )
    assert winner == "lr" and folds == 5
    assert info["model_cv_failed_candidates"] == ("nb",)
    assert list(info["model_cv_fold_scores"]) == ["lr"]


def test_malformed_folds_are_not_silently_admitted():
    X, y = dataset()
    backend = SklearnBackend(candidate_names=("lr",), selection_rule="paired")
    pairs = list(StratifiedKFold(3).split(X, y))
    for tr in (np.array([0, 0]), np.array([0.0, 2.7]), pairs[0][1]):
        with pytest.raises(ValueError, match="duplicate|overlap"):
            backend.fit_and_select(
                X,
                y,
                seed=3,
                n_classes=2,
                class_counts=np.bincount(y),
                cv_plan=[(tr, pairs[0][1]), *pairs[1:]],
            )


def test_config_cli_and_clone():
    from tabnetics.benchmarks import runner

    args = runner.build_arg_parser().parse_args(
        [
            "--datasets",
            "synthetic_easy_dfshift",
            "--stage2-allocation",
            "eligible",
            "--stage2-selection-rule",
            "paired",
            "--stage2-paired-margin",
            "0.01",
        ]
    )
    cfg = runner.clone_config(
        runner._build_base_config(
            args, runner.BENCHMARK_DATASETS["synthetic_easy_dfshift"], seed=11
        )
    )
    assert cfg.model_cv_selection_rule == "paired"
    assert cfg.classification.stage2_allocation == "eligible"
    assert cfg.model_cv_paired_margin == 0.01
    assert DFFSConfig().model_cv_allocation == "legacy"
    assert ClassificationConfig().stage2_selection_rule == "mean"


@pytest.mark.parametrize(
    "bad",
    [
        {"stage2_allocation": "bad"},
        {"stage2_paired_margin": -1},
        {"stage2_paired_margin": float("nan")},
        {"stage2_paired_margin": 1},
        {"stage2_selection_rule": "bad"},
        {"stage2_selection_rule": "paired", "backend": "optuna"},
        {"stage2_allocation": "eligible", "selection_mode": "mnpo_hybrid"},
    ],
)
def test_unsupported_policy_combinations_raise(bad):
    with pytest.raises(ValueError):
        ClassificationConfig(**bad)


def test_undersized_inner_folds_backfill_neighbors_and_calibrated_svc():
    X = np.arange(32.0).reshape(8, 4)
    y = np.tile([0, 1], 4)
    cv = [([0, 1], [2, 3, 4, 5, 6, 7]), ([2, 3, 4, 5, 6, 7], [0, 1])]
    backend = SklearnBackend(candidate_names=("knn", "lr"))
    _, name, _, _, _, meta = backend.fit_and_select(
        X,
        y,
        seed=3,
        n_classes=2,
        class_counts=np.bincount(y),
        eligible_limit=1,
        cv_plan=cv,
    )
    assert name == "lr" and meta["model_cv_eligible_candidates"] == ("lr",)
    svc = SklearnBackend(candidate_names=("svm_rbf", "lr"), enable_svc_probability=True)
    _, name, _, _, _, meta = svc.fit_and_select(
        X[:4],
        y[:4],
        seed=3,
        n_classes=2,
        class_counts=[2, 2],
        eligible_limit=1,
    )
    assert name == "lr" and meta["model_cv_eligible_candidates"] == ("lr",)


def test_paired_model_failure_cannot_resurrect_through_gap_fallback(monkeypatch):
    from sklearn.tree import DecisionTreeClassifier

    X, y = dataset()
    X[:, 0] = np.arange(len(y))
    backend = SklearnBackend(
        candidate_names=("lr", "rf"), selection_rule="paired", max_train_test_gap=1e-10
    )
    monkeypatch.setattr(
        backend,
        "_build_candidates",
        lambda **kw: {"lr": FailedFit(), "rf": DecisionTreeClassifier(random_state=7)},
    )
    _, winner, score, _, n, meta = backend.fit_and_select(
        X,
        y,
        seed=3,
        n_classes=2,
        class_counts=np.bincount(y),
        eligible_limit=2,
    )
    assert winner == "rf" and np.isnan(score) and n == 0
    assert meta["model_cv_gap_rejected"] == ("rf",)
    assert len(meta["model_cv_rejected_fold_scores"]["rf"]) == 5
    assert not meta["model_cv_fold_scores"]
    assert meta["classification_selected_fallback_reason"] == "no_finite_cv_score"
    monkeypatch.setattr(backend, "_build_candidates", lambda **kw: {"lr": FailedFit()})
    with pytest.raises(ValueError, match="No candidate"):
        backend.fit_and_select(X, y, seed=3, n_classes=2, class_counts=np.bincount(y))


def test_paired_folds_require_distinct_assignments_and_effective_classes():
    X, y = dataset()
    backend = SklearnBackend(candidate_names=("lr",), selection_rule="paired")
    splits = list(StratifiedKFold(3).split(X, y))

    def fit(plan, weights=None):
        return backend.fit_and_select(
            X,
            y,
            seed=5,
            n_classes=2,
            class_counts=np.bincount(y),
            cv_plan=plan,
            sample_weight=weights,
        )

    train, valid = splits[0]
    with pytest.raises(ValueError, match="Repeated classifier fold"):
        fit([*splits, (train[::-1], valid[::-1])])
    with pytest.raises(ValueError, match="zero_train_class_mass"):
        fit(splits, (y == 0).astype(float))
    weights = np.ones(len(y))
    weights[valid[y[valid] == 1]] = 0.0
    with pytest.raises(ValueError, match="zero_validation_class_mass"):
        fit(splits, weights)
    for malformed in (np.ma.array(weights, mask=y == 1), weights[:, None]):
        with pytest.raises(ValueError, match="unmasked_vector"):
            fit(splits, malformed)
    weights = np.ones(len(y))
    weights[0] = 0
    assert fit(splits, weights)[1] == "lr"
