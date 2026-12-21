---
title: Datasets
nav_order: 6
parent: Reference
---

Validation catalogs, dataset containers, loaders, registry metadata, and dataset meta-feature helpers.

Package source: [`tabnetics.datasets`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/datasets)

## Package overview

Dataset registry, catalogs, loaders, and meta-features for validation-catalog and benchmark runs; when the HuggingFace bundle is configured, it acts as the authoritative operational mirror of the public upstream validation data sources.

## Documented symbols

- `class DatasetSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/specs/__init__.py#L10).
- `REPO_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/loaders.py#L35). Module-level constant exported by the package surface.
- `def load_feature_selection_dataset(spec: ValidationDatasetSpec, seed: int, allow_synthetic_fallback: bool, sample_cap: int, feature_cap: int, source_policy: Optional[str] = None, class_integrity_policy: str = 'error', class_min_classes: int = 2, class_min_class_count: int = 1, require_hf_source: bool = False) -> LoadedTabularDataset` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/loaders.py#L400).
- `class LoadedTabularDataset` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/validation_sources.py#L26).
- `class DistributionCase` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/distribution_cases.py#L15).

## Related modules

- `tabnetics.datasets.synthetic_fs` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/synthetic_fs.py). Seeded fallback datasets for non-authoritative feature-selection runs.
- `tabnetics.datasets.meta_features` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/meta_features.py). Dataset meta-feature extraction helpers.
- `tabnetics.datasets.registry` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/registry.py). Compose and finalize the ordered dataset catalog used by validation and benchmarks.
- `tabnetics.datasets.validation_catalog` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/validation_catalog.py). Validation catalog and dataset-set definitions.

## Module details

### `tabnetics.datasets.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/__init__.py)

Dataset registry, catalogs, loaders, and meta-features for validation-catalog and benchmark runs; when the HuggingFace bundle is configured, it acts as the authoritative operational mirror of the public upstream validation data sources.

No top-level public symbols are exported directly from this module.

### `tabnetics.datasets.specs.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/specs/__init__.py)

Dataset specification shared by source-specific catalog builders.

- `class DatasetSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/specs/__init__.py#L10).

### `tabnetics.datasets.loaders`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/loaders.py)

Feature-selection dataset resolution, source policy and class-integrity checks.

- `REPO_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/loaders.py#L35). Module-level constant exported by the package surface.
- `def load_feature_selection_dataset(spec: ValidationDatasetSpec, seed: int, allow_synthetic_fallback: bool, sample_cap: int, feature_cap: int, source_policy: Optional[str] = None, class_integrity_policy: str = 'error', class_min_classes: int = 2, class_min_class_count: int = 1, require_hf_source: bool = False) -> LoadedTabularDataset` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/loaders.py#L400).

### `tabnetics.datasets.validation_sources`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/validation_sources.py)

Readers for validation tabular files, the configured bundle and public data sources.

- `class LoadedTabularDataset` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/validation_sources.py#L26).

### `tabnetics.datasets.distribution_cases`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/distribution_cases.py)

Seeded samples and expected outcomes for distribution-fitting validation.

- `class DistributionCase` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/datasets/distribution_cases.py#L15).

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
