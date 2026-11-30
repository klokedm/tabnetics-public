import numpy as np
import pytest

from tabnetics.feature_selection.base import FeatureSelector
from tabnetics.feature_selection.methods.screening import screen_features
from tabnetics.feature_selection.prefilter import ebh_support, pvalues_to_evalues


def test_pvalues_to_evalues_basic_monotone():
    pvals = np.array([0.5, 0.25, 0.1], dtype=float)
    evals = pvalues_to_evalues(pvals)
    assert np.all(np.isfinite(evals))
    assert float(evals[2]) > float(evals[1]) > float(evals[0])


def test_pvalues_to_evalues_handles_nan_and_bounds():
    pvals = np.array([np.nan, -1.0, 2.0, 1e-20], dtype=float)
    evals = pvalues_to_evalues(pvals)
    assert evals.shape == (4,)
    assert np.all(np.isfinite(evals))
    assert float(np.max(evals)) >= 1.0


def test_ebh_support_empty_input():
    out = ebh_support(np.array([], dtype=float), alpha=0.2)
    assert out.size == 0


def test_ebh_support_selects_large_evalues():
    e_vals = np.array([30.0, 14.0, 1.0, 0.5, 0.2], dtype=float)
    out = ebh_support(e_vals, alpha=0.2)
    assert np.array_equal(out, np.array([0, 1], dtype=int))


def test_screen_features_evalue_disabled_returns_none():
    X = np.random.RandomState(0).normal(size=(40, 10))
    y = np.random.RandomState(1).randint(0, 2, size=40)
    out = screen_features(X, y, enabled=False, method="evalue")
    assert out is None


def test_screen_features_evalue_selects_signal_feature():
    rng = np.random.RandomState(3)
    y = rng.randint(0, 2, size=80)
    X = rng.normal(size=(80, 16))
    X[:, 0] = y.astype(float) + 0.05 * rng.normal(size=80)
    out = screen_features(
        X,
        y,
        enabled=True,
        method="evalue",
        evalue_alpha=0.2,
        evalue_min_features=1,
    )
    assert out is not None
    out = np.asarray(out, dtype=int)
    assert 0 in set(out.tolist())


def test_screen_features_evalue_respects_min_features_fallback():
    rng = np.random.RandomState(7)
    X = rng.normal(size=(60, 20))
    y = rng.randint(0, 2, size=60)
    out = screen_features(
        X,
        y,
        enabled=True,
        method="evalue",
        evalue_alpha=1e-6,
        evalue_min_features=5,
    )
    assert out is not None
    assert int(np.asarray(out, dtype=int).size) == 5


def test_feature_selector_with_evalue_screening_runs():
    rng = np.random.RandomState(11)
    y = rng.randint(0, 2, size=90)
    X = rng.normal(size=(90, 30))
    X[:, 0] = y.astype(float) + 0.1 * rng.normal(size=90)
    fs = FeatureSelector(
        problem_type="classification",
        random_state=11,
        enabled_methods={"mutual_information", "anova_f", "mrmr_jmi"},
        screening_enabled=True,
        screening_method="evalue",
        screening_evalue_alpha=0.2,
        screening_evalue_min_features=10,
    )
    X_sel, result = fs.fit_transform(X, y, n_final_features=8, return_result_object=True)
    assert X_sel.shape[1] == 8
    assert result.config["screening_method"] == "evalue"
    assert result.config["screening_role"] == "legacy_reciprocal_p_predictive_ranking"
    assert "full_family_ebh" not in result.config

    fs.screening_ebh_alpha = 0.05
    X_with_report, reported = fs.fit_transform(X, y, n_final_features=8, return_result_object=True)
    np.testing.assert_array_equal(X_sel, X_with_report)
    report = reported.config["full_family_ebh"]
    assert report["original_family_size"] == 30
    assert 0 in report["discovery_indices"]
    assert report["predictive_only_indices"] == sorted(
        set(reported.selected_feature_indices) - set(report["discovery_indices"])
    )


def test_calibrator_null_expectation_and_invalid_inputs():
    # Right Riemann sums for 0.5/sqrt(p) increase towards its integral of one.
    previous_mean = 0.0
    for n in (100, 10_000, 100_000):
        uniform = np.arange(1, n + 1) / n
        mean = pvalues_to_evalues(uniform).mean()
        assert previous_mean < mean <= 1.0
        previous_mean = mean
    assert previous_mean > 0.99
    values = pvalues_to_evalues([0.0, 0.25, 1.0, -1.0, 2.0, np.nan, -np.inf])
    assert np.isfinite(values[0]) and values[0] > 1e10
    np.testing.assert_array_equal(values[1:], [1.0, 0.5, 0.0, 0.0, 0.0, 0.0])


def test_historical_reciprocal_screen_and_full_family_ebh_have_distinct_support():
    from tabnetics.feature_selection.evalues import legacy_reciprocal_screen

    p = np.array([0.002, 0.90, 0.92, 0.80, 0.95])
    assert legacy_reciprocal_screen(p, 0.05, min_features=2).tolist() == [0, 3]
    assert ebh_support(pvalues_to_evalues(p), 0.05).size == 0
    # Screening only the apparent winner would change the hypothesis denominator.
    assert ebh_support(pvalues_to_evalues([0.0005]), 0.05).tolist() == [0]
    assert ebh_support(pvalues_to_evalues([0.0005, 0.99]), 0.05).size == 0


def test_full_family_report_has_no_padding_and_keeps_unusable_columns():
    from tabnetics.feature_selection.evalues import full_family_discoveries

    rng = np.random.default_rng(4)
    x = rng.normal(size=(12, 4))
    x = np.vstack([x, x])
    y = np.repeat([0, 1], 12)
    x[:, 3] = np.nan
    result = full_family_discoveries(x, y, alpha=0.05).to_record([0, 2])
    assert result["original_family_size"] == 4
    assert result["discovery_indices"] == []
    assert result["untestable_indices"] == [3]
    assert result["predictive_only_indices"] == [0, 2]


def test_dffs_inference_uses_original_training_family_before_supervised_prefilter():
    from tabnetics.pipeline.estimator import DFFSClassifier
    from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline

    rng = np.random.default_rng(5)
    half = rng.normal(size=(36, 12))
    X = np.vstack([half, half])
    y = np.repeat([0, 1], len(half))
    X[:, 10] += y * 12.0
    config = DFFSConfig(
        screening_ebh_alpha=0.05,
        use_rank_prefilter=True, prefilter_top_k=4, n_final_features=2,
        fs_fraction=0.75, enabled_methods=("anova_f",), selection_strategy="legacy_voting",
        fs_augmentation_ranker="", folding_method="none", apply_cdf_transform=False,
        model_candidates=("lr",), include_elastic_net_model=False, include_svm_linear_model=False,
        include_rf_model=False, include_knn_model=False, include_nb_model=False, n_jobs=1,
    )
    fitted = DFFSClassifier(config=config).fit(X, y)
    run = DistributionFeatureSelectionPipeline(config).run_pre_split(
        X, y, half, np.tile([0, 1], len(half) // 2),
    )
    for report in (fitted.fit_provenance_["full_family_ebh"], run.config_snapshot["full_family_ebh"]):
        assert report["original_family_size"] == X.shape[1]
        assert report["n_training_rows"] == len(y)
        assert report["discovery_indices"] == [10]
        assert report["predictive_only_indices"] is not None
        assert 10 not in report["predictive_only_indices"]


def test_ebh_validates_target_level_and_sampling_assumptions():
    from tabnetics.feature_selection.evalues import full_family_discoveries
    from tabnetics.pipeline import FitResamplingContext

    with pytest.raises(ValueError, match="alpha"):
        ebh_support([0.5], np.nan)
    with pytest.raises(ValueError, match="e-values"):
        ebh_support([-1.0], 0.05)
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="independent, unweighted"):
        full_family_discoveries(X, y, alpha=0.05, batch_labels=["a"] * 6)
    with pytest.raises(ValueError, match="independent, unweighted"):
        full_family_discoveries(
            X, y, alpha=0.05, context=FitResamplingContext.iid(6, sample_weights=[1.0] * 6),
        )


def test_ebh_benchmark_option_and_config_copy():
    from tabnetics.benchmarks import runner
    from tabnetics.pipeline.pipeline import DFFSConfig

    parser = runner.build_arg_parser()
    assert parser.parse_args([]).screening_ebh_alpha is None
    alpha = parser.parse_args(["--screening-ebh-alpha", "0.1"]).screening_ebh_alpha
    assert runner.clone_config(DFFSConfig(screening_ebh_alpha=alpha)).screening_ebh_alpha == 0.1


def test_standalone_screening_import_reuses_the_same_historical_rule():
    import importlib.util

    from tabnetics.feature_selection.evalues import legacy_reciprocal_screen
    from tabnetics.feature_selection.methods import screening

    spec = importlib.util.spec_from_file_location("standalone_screening", screening.__file__)
    standalone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone)
    assert standalone.legacy_reciprocal_screen is legacy_reciprocal_screen
