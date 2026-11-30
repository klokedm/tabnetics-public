"""Behavioral checks for explicit label recovery, without private patient data."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/recover_bioendocar_risk_labels.py"
_spec = importlib.util.spec_from_file_location("bio_risk_recovery", _path)
recovery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(recovery)


def inputs():
    merged = pd.DataFrame({"PATIENT_KEY": ["S001", "S002", "S003", "S004"],
        "PROT_EcRiskNew": [1., np.nan, np.nan, np.nan], "CASE_CONTROL": [1, 1, 1, 1],
        "HAS_METAB_TARGETED": [1, 1, 1, 1], "HAS_METAB_UNTARGETED": [0, 1, 1, 1],
        "META_TG_a": [2., 3., 4., 5.], "META_UT_a": [np.nan, 6., 7., 8.],
        "TRIAL SITE": ["ljubl"] * 4}).set_index("PATIENT_KEY")
    source = pd.DataFrame({"SampleId": ["MINIDECS1", "MDECS2", "MDECS3"],
        "EcRiskNew": [1, 0, 0], "Case": [1, 1, 1],
        "MainCategory": ["high_risk", "low_risk", "control"]})
    qc = pd.DataFrame({"sampleID_Customer": ["MINIDECS1", "MDECS2", "MDECS3"],
                       "drop_flag": [True, False, True]})
    original = pd.Series([1], index=["S001"])
    return merged, source, qc, original


def test_recovers_explicit_qc_failed_case_but_excludes_conflict_and_missing_label():
    labels, audit = recovery.recover_labels(*inputs())
    assert labels.PROT_EcRiskNew.to_dict() == {"S001": 1, "S002": 0}
    assert audit["excluded_source_keys"]["case_control_disagreement"] == 1
    assert audit["clinical_cases_without_dedicated_source"] == 1
    assert audit["original_labels_unchanged"]
    assert not audit["protein_measurements_restored"]


def test_agreeing_duplicate_arrays_do_not_add_patients_and_conflicts_fail():
    merged, source, qc, original = inputs()
    duplicate = pd.concat([source, source.iloc[[1]]], ignore_index=True)
    duplicate_qc = pd.concat([qc, qc.iloc[[1]]], ignore_index=True)
    labels, _ = recovery.recover_labels(merged, duplicate, duplicate_qc, original)
    assert len(labels) == 2
    duplicate.loc[3, "EcRiskNew"] = 1
    with pytest.raises(ValueError, match="Inconsistent source"):
        recovery.recover_labels(merged, duplicate, duplicate_qc, original)
    duplicate.loc[3, "EcRiskNew"] = 0
    duplicate.loc[3, "Case"] = 0
    with pytest.raises(ValueError, match="Inconsistent source"):
        recovery.recover_labels(merged, duplicate, duplicate_qc, original)


def test_original_labels_and_explicit_binary_source_are_enforced():
    merged, source, qc, original = inputs()
    with pytest.raises(ValueError, match="authoritative merged"):
        recovery.recover_labels(merged, source, qc, 1 - original)
    source.loc[1, "EcRiskNew"] = 2
    with pytest.raises(ValueError, match="explicit binary"):
        recovery.recover_labels(merged, source, qc, original)


def test_only_failed_proteins_with_usable_metabolites_allow_recovery():
    merged, source, qc, original = inputs()
    qc.loc[1, "drop_flag"] = True
    labels, audit = recovery.recover_labels(merged, source, qc, original)
    assert len(labels) == 1
    assert audit["excluded_source_keys"]["protein_qc_not_failed"] == 1
    qc.loc[1, "drop_flag"] = False
    merged.loc["S002", ["META_TG_a", "META_UT_a"]] = np.nan
    labels, audit = recovery.recover_labels(merged, source, qc, original)
    assert len(labels) == 1
    assert audit["excluded_source_keys"]["no_usable_metabolomics"] == 1


def test_modality_export_is_keyed_preserves_old_rows_and_never_adds_proteins():
    merged, source, qc, original = inputs()
    labels, _ = recovery.recover_labels(merged, source, qc, original)
    bundle = dict(X=np.array([[2.]]), y=np.array([1]), feature_names=np.array(["META_TG_a"]),
                  patient_keys=np.array(["S001"]), batch_labels=np.array(["ljubljana"]))
    out = recovery.modality_bundle(merged.iloc[::-1], labels, bundle, "targeted_only")
    assert out["patient_keys"].tolist() == ["S001", "S002"]
    np.testing.assert_array_equal(out["X"], [[2.], [3.]])
    np.testing.assert_array_equal(out["y"], [1, 0])
    assert out["batch_labels"].tolist() == ["ljubljana", "ljubljana"]
    assert out["feature_names"].tolist() == ["META_TG_a"]


def test_existing_canonical_key_rules():
    assert recovery.canonical_key("MINIDECC(CR)7") == "C007"
    assert recovery.canonical_key("MINIDECSM3") == "SM003"
    assert recovery.canonical_key("MDECS146") == "P146"


def test_qc_reference_rows_without_keys_cannot_supply_patient_pass_flags():
    merged, source, qc, original = inputs()
    qc = pd.concat([qc, pd.DataFrame({"sampleID_Customer": [None, "reference"],
                                    "drop_flag": [True, True]})], ignore_index=True)
    labels, audit = recovery.recover_labels(merged, source, qc, original)
    assert len(labels) == 2
    assert audit["qc_rows_without_parseable_patient_key"] == 2
