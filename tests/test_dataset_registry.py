from __future__ import annotations

import math

import numpy as np

from tabnetics.sota_protocols import sota_comparison_exclusion


def test_dataset_registry_keys_match_dataset_id() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY

    mismatched = []
    for key, spec in DATASET_REGISTRY.items():
        if str(getattr(spec, "dataset_id", "")) != str(key):
            mismatched.append((str(key), str(getattr(spec, "dataset_id", ""))))
    assert not mismatched, f"DatasetSpec.dataset_id mismatch (showing up to 5): {mismatched[:5]}"


def test_registry_fs_and_integrated_entries_have_sota_and_provenance() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY

    missing = []
    for ds_id, spec in DATASET_REGISTRY.items():
        pipeline = str(getattr(spec, "pipeline", "")).strip().lower()
        if pipeline not in {"fs", "integrated"}:
            continue
        source_kind = str(getattr(spec, "source_kind", "")).strip().lower()
        if source_kind not in {"validation_catalog", "synthetic"}:
            continue

        prov = str(getattr(spec, "provenance", "") or "").strip()
        if not prov:
            missing.append((str(ds_id), "provenance"))

        excluded = sota_comparison_exclusion(ds_id, spec.params.get("base_dataset"))
        for attr in ("sota_holdout_bal_acc", "sota_inflated_bal_acc"):
            band = getattr(spec, attr)
            if band is None:
                missing.append((ds_id, attr))
                continue
            lo, hi = band
            if excluded:
                assert math.isnan(lo) and math.isnan(hi), (ds_id, attr)
            else:
                assert 0.0 <= lo <= hi <= 1.0, (ds_id, attr)

    assert not missing, f"Missing required registry fields (showing up to 10): {missing[:10]}"


def test_validation_suite_catalog_is_view_of_registry() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY
    from tabnetics.datasets.validation_catalog import CATALOG

    # Synthetic benchmark datasets must not appear in the validation suite catalog.
    assert "synthetic_easy_dfshift" not in CATALOG
    assert "synthetic_medium_mixed" not in CATALOG
    assert "synthetic_very_hard_sparse" not in CATALOG

    for ds_id, spec in CATALOG.items():
        assert ds_id in DATASET_REGISTRY
        # Catalog entries should reference the exact same objects from the registry.
        assert spec is DATASET_REGISTRY[ds_id]

    for ds_id, spec in DATASET_REGISTRY.items():
        if str(getattr(spec, "source_kind", "")).strip().lower() == "synthetic":
            continue
        assert ds_id in CATALOG


def test_benchmark_registry_matches_dataset_registry_core_fields() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY
    from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS

    for ds_id, bench in BENCHMARK_DATASETS.items():
        reg = DATASET_REGISTRY[ds_id]
        assert str(bench.tier) == str(getattr(reg, "tier", ""))
        assert str(bench.source_kind) == str(getattr(reg, "source_kind", ""))
        assert str(bench.domain) == str(getattr(reg, "domain", ""))
        assert str(bench.platform) == str(getattr(reg, "platform", ""))
        np.testing.assert_equal(bench.sota_holdout_bal_acc, reg.sota_holdout_bal_acc)
        np.testing.assert_equal(bench.sota_inflated_bal_acc, reg.sota_inflated_bal_acc)

        if str(bench.source_kind) == "validation_catalog":
            assert bench.validation_dataset_id == ds_id
            assert bench.validation_pipeline == str(getattr(reg, "pipeline", ""))
        else:
            assert bench.validation_dataset_id is None
            assert bench.validation_pipeline is None


def test_domain_relabel_nips03_and_face_to_non_genomic() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY

    for ds_id in ("arcene_nips03", "madelon_nips03", "gisette_nips03", "dexter_nips03", "dorothea_nips03"):
        assert str(DATASET_REGISTRY[ds_id].domain) == "non_genomic"

    for ds_id in ("orlraws10p", "warp_pie10p", "pixraw10p"):
        assert str(DATASET_REGISTRY[ds_id].domain) == "non_genomic"


def test_platform_metadata_mapping() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY

    assert str(DATASET_REGISTRY["ovarian_petricoin"].platform) == "mass-spec"
    assert str(DATASET_REGISTRY["leukemia_golub"].platform) == "Affy HG-U95"
    assert str(DATASET_REGISTRY["colon_alon"].platform) == "Affy HG-U133A"
    assert str(DATASET_REGISTRY["synthetic_easy_dfshift"].platform) == "synthetic"


def test_source_builders_preserve_catalog_order_and_own_their_parameters() -> None:
    from tabnetics.datasets.registry import DATASET_REGISTRY, DatasetSpec, _build_registry
    from tabnetics.datasets.specs import cumida, genomics, holdout, non_genomic, synthetic, validation, xena
    from tabnetics.datasets.validation_catalog import DATASET_SETS

    sections = (
        genomics.openml_and_microarrays(),
        non_genomic.faces(),
        genomics.breast_and_lymphoma(),
        non_genomic.nips03(),
        genomics.classic_studies(),
        cumida.datasets(),
        xena.datasets(),
        holdout.datasets(),
        validation.distribution_cases(),
        validation.integrated(),
    )
    ordered_ids = [dataset_id for section in sections for dataset_id in section]
    assert ordered_ids == DATASET_SETS["all"]
    assert [*ordered_ids, *synthetic.datasets()] == list(DATASET_REGISTRY)

    rebuilt = _build_registry()
    for dataset_id, original in DATASET_REGISTRY.items():
        spec = rebuilt[dataset_id]
        assert isinstance(spec, DatasetSpec)
        assert spec.loader_kind == original.loader_kind
        assert spec.params == original.params
        assert spec.params is not original.params
