"""No model fits: patient-disjoint split and source-value preservation checks."""
import importlib.util
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/prepare_bioendocar_internal_split.py"
_spec = importlib.util.spec_from_file_location("bio_internal_split", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_prescribed_split_is_reproducible_disjoint_and_jointly_stratified():
    y = np.tile([0, 0, 0, 0, 1, 1, 1, 1], 3)
    sites = np.repeat(["a", "b", "c"], 8)
    train, test = pilot.frozen_split(y, sites)
    again = pilot.frozen_split(y, sites)
    assert len(train) == 18 and len(test) == 6
    assert not set(train) & set(test)
    assert set(train) | set(test) == set(range(24))
    np.testing.assert_array_equal(train, again[0])
    np.testing.assert_array_equal(test, again[1])
    assert len(set(zip(sites[test], y[test]))) == 6


def test_infeasible_joint_stratum_fails_without_fallback():
    with pytest.raises(ValueError, match="infeasible"):
        pilot.frozen_split(np.array([0, 0, 0, 1, 1]), np.array(["a"] * 4 + ["b"]))


def test_keyed_assembly_preserves_originals_and_discards_failed_protein_values():
    merged = pd.DataFrame(dict(PATIENT_KEY=["S003", "S001", "S002"],
        PROT_EcRiskNew=[np.nan, 0., 1.], CASE_CONTROL=[1, 1, 1], HAS_PROTEOMICS=[0, 1, 1],
        PROT_ab1=[999., -2., 3.], META_TG_a=[30., 10., 20.],
        **{"TRIAL SITE": ["lubl", "ljubl", "ljubl"]})).set_index("PATIENT_KEY")
    labels = pd.DataFrame(dict(PATIENT_KEY=["S002", "S001", "S003"], PROT_EcRiskNew=[1, 0, 0],
        label_origin=["existing_bundle", "existing_bundle", "dedicated_source_protein_qc_failed"])).set_index("PATIENT_KEY")
    original = dict(X=np.array([[-2., 10.], [3., 20.]]), y=np.array([0, 1]),
        patient_keys=np.array(["S001", "S002"]), feature_names=np.array(["PROT_ab1", "META_TG_a"]),
        batch_labels=np.array(["ljubljana", "ljubljana"]))
    data, _, _, audit = pilot.assemble(merged, labels, original)
    np.testing.assert_array_equal(data["X"][:2], [[3., 20.], [-2., 10.]])
    assert np.isnan(data["X"][2, 0]) and data["X"][2, 1] == 30.
    assert merged.loc["S003", "PROT_ab1"] == 999.
    assert audit["discarded_recovered_protein_values"] == 1
    blob = pilot.npz_bytes(data, np.array([0, 2]))
    with np.load(io.BytesIO(blob), allow_pickle=False) as bundle:
        assert set(bundle.files) == {"X", "y", "groups", "feature_names"}
        assert bundle["feature_names"].dtype.kind == "U"
        assert bundle["groups"].dtype.kind == "i"
    labels.loc["S001", "PROT_EcRiskNew"] = 1
    with pytest.raises(ValueError, match="changes an original target"):
        pilot.assemble(merged, labels, original)


def test_frozen_files_allow_identical_reuse_but_reject_changes(tmp_path):
    payloads = {"train.npz": b"train", "test.npz": b"test", "manifest.json": b"source-A"}
    pilot.freeze_files(tmp_path, payloads)
    pilot.freeze_files(tmp_path, payloads)
    with pytest.raises(ValueError, match="refusing overwrite"):
        pilot.freeze_files(tmp_path, {**payloads, "manifest.json": b"source-B"})
    assert (tmp_path / "manifest.json").read_bytes() == b"source-A"
