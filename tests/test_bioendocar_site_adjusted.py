"""Meaningful synthetic checks of within-training-site screening/intercepts."""
import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_site_adjusted.py"
_spec = importlib.util.spec_from_file_location("bio_site_adjusted", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_site_only_nuisance_has_zero_association_and_within_site_signal_survives():
    groups = np.repeat(["a", "b"], 4)
    y = np.tile([0, 0, 1, 1], 2)
    X = np.column_stack([np.repeat([0., 100.], 4), y.astype(float)])
    score, _, _, _ = pilot.within_site_association(X, y, groups)
    assert score[0] == 0
    np.testing.assert_allclose(score[1], 1.)
    model = pilot.SiteAdjustedLogistic(k=1).fit(X, y, groups)
    np.testing.assert_array_equal(model.selected_, [1])


def test_heldout_measurements_do_not_update_training_means_or_receive_site_intercept():
    groups = np.repeat(["a", "b"], 4)
    y = np.tile([0, 0, 1, 1], 2)
    X = np.column_stack([np.repeat([0., 100.], 4), y.astype(float)])
    model = pilot.SiteAdjustedLogistic(k=1, nuisance=True).fit(X, y, groups)
    means_X, means_y = model.site_means_X_.copy(), model.site_means_y_.copy()
    np.testing.assert_array_equal(model.site_indicators(["a", "unseen"]), [[10., 0.], [0., 0.]])
    heldout = np.array([[1000., .25], [-1000., .75]])
    batch = model.predict_proba(heldout, ["unseen", "unseen"])
    np.testing.assert_allclose(batch[0], model.predict_proba(heldout[:1], ["unseen"])[0])
    np.testing.assert_array_equal(model.site_means_X_, means_X)
    np.testing.assert_array_equal(model.site_means_y_, means_y)
    design = model._design(model.preprocess_.transform(heldout), ["unseen", "unseen"])
    np.testing.assert_array_equal(design[:, -2:], np.zeros((2, 2)))


def test_screening_does_not_replace_prediction_inputs_with_site_residuals():
    groups = np.repeat(["a", "b"], 4)
    y = np.tile([0, 0, 1, 1], 2)
    X = np.column_stack([y + np.repeat([0., 20.], 4), np.arange(8)])
    model = pilot.SiteAdjustedLogistic(k=1).fit(X, y, groups)
    standardized = model.preprocess_.transform(X)
    np.testing.assert_array_equal(model._design(standardized, groups), standardized[:, model.selected_])
    assert abs(model._design(standardized, groups)[:4].mean()) > .5


def test_fixed_configurations_exclude_clinical_columns_and_preserve_protein_signs():
    names = np.array(["PROT_ab1", "META_TG_a", "META_UT_a", "AGE", "BMI"])
    configs = pilot.configurations(names)
    assert len(configs) == 15
    assert sum(c["screen"] == "anova" for c in configs) == 3
    assert all(not set(c["columns"]) & {3, 4} for c in configs)
    allomics = next(c for c in configs if c["view"] == "allomics")
    assert allomics["log_columns"] == [1, 2]
    assert all(c["log_columns"] == [] for c in configs if c["view"] == "proteins")
