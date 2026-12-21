import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from tabnetics.classification import backends
from tabnetics.pipeline import FitResamplingContext, ResamplingPolicy
from tabnetics.pipeline import pipeline as stages
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline


def configuration(scope="fold_local", **extras):
    return DFFSConfig(
        random_seed=17, model_cv_representation_scope=scope, fs_fraction=0.7,
        enabled_methods=("anova_f",), selection_strategy="legacy_voting",
        n_final_features=8, use_rank_prefilter=True, prefilter_top_k=15,
        fs_augmentation_ranker="", df_stage_position="after_fs", apply_cdf_transform=False,
        folding_method="pls_da", folding_pls_components=3, folding_pls_min_classes=3,
        stage2_ratio_augmentation_enabled=True, stage2_ratio_selection_method="ktsp",
        stage2_ratio_max_features=3, regime_gating_enabled=False,
        model_candidates=("lr", "nb"), include_elastic_net_model=False,
        include_rf_model=False, include_knn_model=False, include_svm_linear_model=False,
        include_dlda_model=False, include_nb_model=False, n_jobs=1, **extras,
    )


def dataset():
    X, y = make_classification(n_samples=100, n_features=28, n_classes=5, n_informative=10,
                               n_clusters_per_class=1, random_state=42)
    X[::7, 3] = np.nan
    return X, y


@pytest.mark.parametrize("pair_ranking", [False, True])
def test_classifier_fold_label_isolation_and_full_refit(monkeypatch, pair_ranking):
    X, y = dataset()
    options = {
        "rank_prefilter_method": "pair_coverage", "fs_cap_ranking": "pair_coverage",
        "fs_max_selected_features_cap": 5,
    } if pair_ranking else {}
    splits = list(StratifiedKFold(5, shuffle=True, random_state=31).split(X, y))
    tr, va = splits[0]

    # Keep assignments fixed when perturbing only the first validation partition.
    class FixedSplits(StratifiedKFold):
        def split(self, X, y=None, groups=None):
            yield from splits

    monkeypatch.setattr(backends, "StratifiedKFold", FixedSplits)
    suffixes, responses, final_refits = [], [], []
    fit_suffix = stages.fit_numeric_candidate_suffix
    predict_lr = LogisticRegression.predict
    fit_final = stages.fit_estimator_with_sample_weight

    def capture_final(estimator, matrix, labels, **kwargs):
        final_refits.append((matrix.copy(), labels.copy()))
        return fit_final(estimator, matrix, labels, **kwargs)

    def capture_suffix(*args, **kwargs):
        out = fit_suffix(*args, **kwargs)
        if len(out.apply) == len(va):
            suffixes.append(out)
        return out

    def capture_prediction(self, X):
        pred = predict_lr(self, X)
        if len(X) == len(va):
            responses.append((X.copy(), pred.copy()))
        return pred

    monkeypatch.setattr(stages, "fit_numeric_candidate_suffix", capture_suffix)
    monkeypatch.setattr(stages, "fit_estimator_with_sample_weight", capture_final)
    monkeypatch.setattr(LogisticRegression, "predict", capture_prediction)

    def run(labels):
        suffixes.clear()
        responses.clear()
        final_refits.clear()
        model = DFFSClassifier(config=configuration(**options)).fit(X, labels)
        if pair_ranking:
            assert model.config_snapshot_["fs_cap_meta"]["ranking"] == "pair_coverage"
            assert len(model.components_.runtime_model.prefilter_indices) == 15
        info = model.fit_provenance_["classifier_selection"]
        folds = info["model_cv_fold_representations"]
        assert info["model_cv_representation_scope"] == "fold_local"
        assert set(info["model_cv_candidate_raw_scores"]) >= {"lr", "nb"}
        assert len(suffixes) == len(folds) == 5  # Reuse each representation across candidates.
        fold = folds[0]
        assert fold["train_positions"] == tr.tolist() and fold["validation_positions"] == va.tolist()
        assert set(fold["fs_train_positions"]) <= set(tr)
        assert 0 < len(fold["fs_train_positions"]) < len(tr)
        assert len(final_refits) == 1
        np.testing.assert_array_equal(final_refits[0][1], labels)
        np.testing.assert_allclose(final_refits[0][0], model.transform(X))
        assert model.fit_provenance_["n_fit_rows"] == len(X)
        assert model.components_.runtime_model.classifier_model.n_features_in_ == model.transform(X).shape[1]
        assert model.predict(X[:3]).shape == (3,)
        first = suffixes[0]
        assert fold["stage2_ratio_pairs"] and first.folding_metadata["folding_applied"]
        preds = [pred for values, pred in responses if np.array_equal(values, first.apply)]
        assert preds  # Predictions actually passed to the scorer, before it saw validation labels.
        return (fold["selected_feature_indices"], fold["stage2_ratio_pairs"],
                first.folding_state["transformer"].x_rotations_, first.train, first.apply, preds[0])

    baseline = run(y)
    mutated = y.copy()
    mutated[va] = (mutated[va] + 1) % 5
    perturbed = run(mutated)
    assert baseline[:2] == perturbed[:2]
    for before, after in zip(baseline[2:], perturbed[2:]):
        np.testing.assert_array_equal(before, after)


def test_run_pre_split_records_learning_scope_and_same_final_features(monkeypatch):
    conditional_splits = []
    cross_validate = backends.cross_validate

    def capture_splits(model, X, y, **kwargs):
        if not conditional_splits:
            conditional_splits.extend((tr.tolist(), val.tolist()) for tr, val in kwargs["cv"].split(X, y))
        return cross_validate(model, X, y, **kwargs)

    monkeypatch.setattr(backends, "cross_validate", capture_splits)
    X, y = dataset()
    outputs = []
    for scope in ("conditional", "fold_local"):
        result = DistributionFeatureSelectionPipeline(configuration(scope)).run_pre_split(
            X[:80], y[:80], X[80:], y[80:], seed=17, dataset_name="matched",
        )
        assert result.config_snapshot["model_cv_representation_scope"] == scope
        assert len(result.config_snapshot.get("model_cv_fold_representations", [])) == (
            5 if scope == "fold_local" else 0
        )
        outputs.append(result)
    assert outputs[0].selected_feature_indices_original == outputs[1].selected_feature_indices_original
    assert outputs[0].n_train == outputs[1].n_train == 80
    views = outputs[1].config_snapshot["model_cv_fold_representations"]
    assert conditional_splits == [(v["train_positions"], v["validation_positions"]) for v in views]


def test_fold_local_refuses_structured_context_and_other_selection_modes():
    X, y = dataset()
    context = FitResamplingContext(
        n_rows=len(y), groups=tuple(f"group_{i // 4}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("groups",)),
    )
    with pytest.raises(ValueError, match="structured_resampling=stratified_group"):
        DFFSClassifier(config=configuration()).fit(X, y, resampling_context=context)
    with pytest.raises(ValueError, match="ordinary numeric sklearn"):
        configuration(classification_selection_mode="tune_first")


def test_benchmark_cli_and_clone_preserve_classifier_representation_scope():
    from tabnetics.benchmarks.runner import _build_base_config, build_arg_parser, clone_config
    from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS

    parser = build_arg_parser()
    assert parser.parse_args([]).stage2_representation_scope == "conditional"
    args = parser.parse_args(["--stage2-representation-scope", "fold_local"])
    cfg = _build_base_config(args, BENCHMARK_DATASETS["synthetic_easy_dfshift"], seed=17)
    for resolved in (cfg, clone_config(cfg)):
        assert resolved.classification.stage2_representation_scope == "fold_local"
        assert resolved.model_cv_representation_scope == "fold_local"
