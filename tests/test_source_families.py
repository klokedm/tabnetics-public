import copy

import pytest

from tabnetics.datasets.source_families import (
    load_source_family_map, source_family_coverage, validate_source_family_map,
)


def test_study_versions_and_transforms_share_family_without_merging_unknowns():
    result = source_family_coverage([
        "mll_microarray", "leukemia_1_72_3class", "leukemia_golub", "int_cdf_leukemia", "new_dataset",
    ])
    assert result["groups"]["armstrong_2002_mll"] == ["mll_microarray", "leukemia_1_72_3class"]
    assert result["groups"]["golub_1999_leukemia"] == ["leukemia_golub", "int_cdf_leukemia"]
    assert result["records"][-1] == {"dataset_id": "new_dataset", "family_id": None, "status": "unmapped"}
    assert not result["complete_catalog_mapping"]
    assert not result["actual_source_verified"]
    assert len(result["map_sha256"]) == 64


def test_known_aliases_and_uncertain_cohort_overlap_are_distinct():
    result = source_family_coverage(["hf_breast_ge", "hf_breast_ge_mubashir1837"])
    assert len(result["groups"]) == 1
    assert all(row["status"] == "unresolved_overlap" for row in result["records"])
    with pytest.raises(ValueError, match="Unresolved"):
        source_family_coverage(["tumor9_openml"], require_resolved=True)
    complete = source_family_coverage(["brain_tumor_2", "brain_tumor_2_50_4class"], require_resolved=True)
    assert complete["complete_catalog_mapping"]
    assert not complete["actual_source_verified"]


def test_nci_assays_share_panel_with_unresolved_row_crosswalk():
    dataset_ids = [
        "nci60_ross", "nci_61_8class", "nci60_strict_holdout", "int_cdf_nci60",
        "int_distribution_stability_confidence", "nci9_60_9class", "tumor9_openml",
    ]
    result = source_family_coverage(dataset_ids)
    assert result["groups"] == {"islr_nci60": dataset_ids}
    assert all(row["status"] == "unresolved_overlap" for row in result["records"])


def test_lymphoma_label_variants_share_one_source_family():
    dataset_ids = ["lymphoma_3", "lymphoma_9", "lymphoma_11"]
    result = source_family_coverage(dataset_ids, require_resolved=True)
    assert result["groups"] == {"alizadeh_2000_lymphoma": dataset_ids}
    assert all(row["status"] == "known_catalog_relation" for row in result["records"])
    assert not result["actual_source_verified"]


def test_su_carcinoma_feature_versions_share_one_source_family():
    dataset_ids = ["carcinom_11class", "tumor11_su"]
    result = source_family_coverage(dataset_ids, require_resolved=True)
    assert result["groups"] == {"su_2001_carcinoma": dataset_ids}
    assert all(row["status"] == "known_catalog_relation" for row in result["records"])


def test_pinned_olivetti_proxies_share_one_source_family():
    dataset_ids = ["orlraws10p", "warp_pie10p", "pixraw10p"]
    result = source_family_coverage(dataset_ids, require_resolved=True)
    assert result["groups"] == {"olivetti_faces_proxies": dataset_ids}
    assert not result["actual_source_verified"]


def test_sparse_catalog_groups_verified_sources_and_reports_unresolved_overlap():
    result = source_family_coverage([
        "carcinom_11class", "gcm_ramaswamy", "nci_61_8class", "orlraws10p", "pixraw10p",
        "rv_lung_discrete", "rv_warpar10p", "rv_yale", "tumor11_su",
    ])
    assert result["groups"] == {
        "su_2001_carcinoma": ["carcinom_11class", "tumor11_su"],
        "ramaswamy_2001_gcm": ["gcm_ramaswamy"],
        "islr_nci60": ["nci_61_8class"],
        "olivetti_faces_proxies": ["orlraws10p", "pixraw10p"],
        "garber_2001_lung": ["rv_lung_discrete"],
        "ar_face_database": ["rv_warpar10p"],
        "yale_face_database": ["rv_yale"],
    }
    unresolved = {
        row["dataset_id"]: row["status"]
        for row in result["records"]
        if row["status"] != "known_catalog_relation"
    }
    assert unresolved == {"nci_61_8class": "unresolved_overlap"}


@pytest.mark.parametrize("mutation", ["duplicate_member", "duplicate_family", "missing_evidence", "bad_identifier"])
def test_ambiguous_or_unsupported_maps_rejected(mutation):
    payload = copy.deepcopy(load_source_family_map())
    if mutation == "duplicate_member":
        payload["families"][1]["dataset_ids"].append(payload["families"][0]["dataset_ids"][0])
    elif mutation == "duplicate_family":
        payload["families"][1]["family_id"] = payload["families"][0]["family_id"]
    elif mutation == "missing_evidence":
        payload["families"][0]["evidence"] = []
    else:
        payload["families"][0]["dataset_ids"] = ["../invalid"]
    with pytest.raises(ValueError):
        validate_source_family_map(payload)


def test_duplicate_campaign_rows_cannot_inflate_dataset_denominator():
    with pytest.raises(ValueError, match="duplicate"):
        source_family_coverage(["mll_microarray", "mll_microarray"])


def test_map_identifiers_are_catalog_entries_or_documented_historical_aliases():
    from tabnetics.datasets.validation_catalog import CATALOG
    mapping = load_source_family_map()
    ids = {name for section in ("families", "unresolved_relations")
           for row in mapping[section] for name in row["dataset_ids"]}
    assert ids - set(CATALOG) == {"brain_tumor_2", "hf_breast_ge"}
