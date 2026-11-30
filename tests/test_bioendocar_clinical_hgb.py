"""The bounded HGB pilot changes only the three declared capacity parameters."""
import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_clinical_hgb.py"
_spec = importlib.util.spec_from_file_location("bio_clinical_hgb_pilot", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_eight_actual_hgb_variants_preserve_original_estimator_and_preprocessing():
    names = ("PROT_ab1", "META_TG_a", "META_UT_a")
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X, y = np.zeros((98, len(names)+len(clinical_names))), np.tile([0, 1], 49)
    original = pilot.clinical.make_model(pilot.VIEW, X, y, names, clinical_names)
    baseline = original.named_steps["classifier"].get_params()
    assert (baseline["min_samples_leaf"], baseline["max_depth"], baseline["l2_regularization"]) == (20, None, 1.)
    assert (baseline["max_iter"], baseline["learning_rate"], baseline["max_leaf_nodes"]) == (200, .05, 15)
    assert baseline["class_weight"] == "balanced" and baseline["early_stopping"] is False
    configs = pilot.configurations()
    assert len(configs) == len({c["id"] for c in configs}) == 8
    assert {(c["min_samples_leaf"], c["max_depth"], c["l2_regularization"]) for c in configs} == {
        (leaf, depth, l2) for leaf in (5, 10) for depth in (2, 3) for l2 in (1, 10)}
    for config in configs:
        model = pilot.make_model(config, X, y, names, clinical_names)
        actual = model.named_steps["classifier"].get_params()
        assert actual == dict(baseline, **{k: config[k] for k in pilot.PARAMETERS})
        assert model.named_steps["features"].get_params() == original.named_steps["features"].get_params()
        assert model.named_steps["scale"].get_params() == original.named_steps["scale"].get_params()
    assert original.named_steps["classifier"].get_params() == baseline
