import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_chemical_ipf as pilot


def test_five_block_partition_and_raw_input_summary_consistency():
    rng = np.random.default_rng(7)
    names = tuple(
        f"{prefix}{i}"
        for prefix in ("PROT_ab", "META_TG_", "META_UT_")
        for i in range(4)
    )
    fields = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = rng.uniform(1, 5, size=(60, len(names) + len(fields)))
    groups = {"A": [4, 6], "B": [5, 7]}
    model = pilot.ChemicalIPFClassifier(
        names, fields, groups, C=0.1, class_factor=0.5
    ).fit(X, np.tile([0, 1], 30))
    blocks = model.classifier_.blocks_
    assert model.block_widths_[:3] == [4, 4, 4]
    assert model.block_widths_[-1] == 2
    np.testing.assert_array_equal(
        np.concatenate(blocks), np.arange(model.classifier_.n_features_in_)
    )
    np.testing.assert_array_equal(
        model._transform(X)[:, -2:], model.means_.transform(X)
    )
    # Summary inputs are raw assay measurements, not already logged twice.
    direct = pilot.chemical.ChemicalClassMeans(groups).fit(X)
    np.testing.assert_allclose(model._transform(X)[:, -2:], direct.transform(X))
    probe = X[:3].copy()
    probe[0, 4] = 0
    probe[1, 6] = np.nan
    probe[2, 7] = 1e6
    before = model.means_.pipeline_.named_steps["scale"].mean_.copy()
    np.testing.assert_allclose(
        model.predict_proba(probe)[:1], model.predict_proba(probe[:1])
    )
    np.testing.assert_array_equal(
        before, model.means_.pipeline_.named_steps["scale"].mean_
    )
    assert np.isfinite(model.predict_proba(probe)).all()
    assert model.classifier_.converged_


def test_fixed_profiles_retain_one_exact_control():
    configs = pilot.configurations()
    assert len(configs) == 7
    assert [c for c in configs if c["control"]] == [
        {"id": "control", "control": True, "C": 0.1}
    ]
    assert {(c["C"], c["class_factor"]) for c in configs if not c["control"]} == {
        (C, factor) for C in (0.03, 0.1, 0.3) for factor in (1.0, 0.5)
    }
