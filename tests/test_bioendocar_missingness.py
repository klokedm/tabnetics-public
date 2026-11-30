"""Behavioral checks for fixed indicators and fold-fitted value preprocessing."""
import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_missingness.py"
_spec = importlib.util.spec_from_file_location("bio_missingness", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_missingness_only_has_fixed_all_column_semantics_independent_of_labels():
    X = np.array([[1., np.nan, 8.], [np.nan, 4., 9.], [3., 6., 10.], [5., 8., 11.]])
    y = np.array([0, 0, 1, 1])
    a = pilot.MissingnessFeatures().fit(X, y)
    b = pilot.MissingnessFeatures().fit(X, 1-y)
    np.testing.assert_array_equal(a.transform(X), np.isnan(X).astype(float))
    np.testing.assert_array_equal(a.transform(X), b.transform(X))
    # The third indicator stays present even though it was constant in training.
    validation = np.array([[2., 3., np.nan]])
    np.testing.assert_array_equal(a.transform(validation), [[0., 0., 1.]])


def test_value_selection_does_not_screen_indicators_and_validation_cannot_refit():
    X = np.array([[1., 2., 10.], [2., np.nan, 11.], [3., 4., 12.],
                  [8., 8., 13.], [16., 10., 14.], [32., 12., 15.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    features = pilot.MissingnessFeatures(k=1, log_columns=(0,)).fit(X, y)
    floor = features.values_.named_steps["assay"].floor_.copy()
    median = features.values_.named_steps["median"].statistics_.copy()
    selected = features.values_.named_steps["anova"].get_support().copy()
    validation = np.array([[0., np.nan, np.nan], [10000., 10000., 10000.]])
    transformed = features.transform(validation)
    assert transformed.shape == (2, 4)  # One selected value plus all three indicators.
    np.testing.assert_array_equal(transformed[:, -3:], np.isnan(validation).astype(float))
    np.testing.assert_array_equal(features.values_.named_steps["assay"].floor_, floor)
    np.testing.assert_array_equal(features.values_.named_steps["median"].statistics_, median)
    np.testing.assert_array_equal(features.values_.named_steps["anova"].get_support(), selected)


def test_scaling_occurs_after_combination_and_registry_logistic_has_fixed_params():
    X = np.array([[1., 2.], [2., np.nan], [3., 4.], [8., 8.], [16., 10.], [32., 12.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = pilot.make_model(dict(k=1, log_columns=[0]), X, y).fit(X, y)
    assert list(model.named_steps) == ["features", "scale", "classifier"]
    combined = model.named_steps["features"].transform(X)
    np.testing.assert_allclose(model.named_steps["scale"].mean_, combined.mean(axis=0))
    params = model.named_steps["classifier"].get_params()
    assert params["C"] == .1 and params["class_weight"] == "balanced" and params["max_iter"] == 10000


def test_six_profiles_have_no_site_predictor_and_log_only_metabolites():
    names = np.array(["PROT_ab1", "META_TG_a", "META_UT_a"])
    configs = pilot.configurations(names)
    assert len(configs) == 6
    assert sorted(c["k"] or 0 for c in configs) == [0, 0, 20, 20, 100, 100]
    assert all(set(c["columns"]) <= {0, 1, 2} for c in configs)
    assert all(c["log_columns"] == [1, 2] for c in configs if c["block"] == "allomics")
    assert all(c["columns"] == [2] for c in configs if c["block"] == "untargeted")
