---
title: Validation Code Map
nav_order: 16
---

# Validation and benchmark code map

Use these module commands in any installation. The names in the second column
are shortcuts in source installations that provide console scripts.

| Python invocation | Console command |
| --- | --- |
| `python -m tabnetics.benchmarks.cli --help` | `tabnetics-benchmark` |
| `python -m tabnetics.validation.suite --help` | `tabnetics-validation-suite` |
| `python -m tabnetics.validation.generate_plan --help` | `tabnetics-validation-plan` |

Imports through `validation.suite`, `validation.generate_plan`, `datasets.registry`
and `benchmarks.runner` remain available to existing callers. The sections
below show where each operation runs.

## Dataset definitions and loading

The `tabnetics.datasets.specs` package defines `DatasetSpec` and builds the source-specific sections. `datasets.registry` composes those sections in the order used by dataset sets, applies provenance and SOTA metadata, and exposes `DATASET_REGISTRY`. The validation catalog excludes synthetic benchmark-only entries. The benchmark catalog derives its own view with the benchmark fields.

| Module in `tabnetics.datasets` | Responsibility |
| --- | --- |
| `validation_sources` | Source readers and the shared `LoadedTabularDataset` record |
| `loaders` | Source choice, authoritative bundle requirements, integrated parents and class-integrity policy |
| `synthetic_fs` | Seeded feature-selection fallback for callers that explicitly allow it |
| `distribution_cases` | Seeded distribution samples and expected outcomes |

For real validation datasets, the validation suite and benchmark CLI require
the configured Hugging Face bundle and disable synthetic fallback. A missing
or unreadable dataset therefore fails the load.

The lower-level loader can also run independently. With
`source_policy="standard"`, `require_hf_source=False` and
`allow_synthetic_fallback=True`, a load failure can produce a synthetic
dataset. Check the returned source and notes for the reason. To reproduce
the validation policy, set `source_policy="real_only"`,
`require_hf_source=True` and `allow_synthetic_fallback=False`.

## Validation commands

`tabnetics-validation-plan` supports historical replay. The recorded host names describe archived campaigns. Generating a plan contacts no compute hosts.

| Module in `tabnetics.validation` | Responsibility |
| --- | --- |
| `generate_plan` | CLI, numbered campaign definitions, job construction and choice of placement policy |
| `plan_models` | Immutable jobs and profile records |
| `plan_balancing` | Dataset partitions, pairs, profile bundles and weighted lane placement |
| `plan_hosts` | Recorded capacity, worker targets, calibration and host recommendations |
| `plan_serialization` | Version 1 plan and shard JSON and the Markdown work split |
| `suite_cli` | Argument definitions and dataset listing for `tabnetics-validation-suite` |
| `suite` | Dataset selection, ablations and evaluation of each requested pipeline |
| `suite_summary` and `suite_reports` | Aggregates, CSVs, dataset manifest, failures and metadata |

The plan and shard documents share one generation timestamp. A family without a host policy retains its empty assignment field. The plan stores full job records, while the shard document references job IDs and uses string shard keys.

## Benchmark command

`tabnetics-benchmark` enters through `tabnetics.benchmarks.cli`. The runner checks the canonical execution bindings before dispatch, verifies the materialized inputs and worker records after dispatch, then hands the results to the report writer.

| Module in `tabnetics.benchmarks` | Responsibility |
| --- | --- |
| `profiles` | Shared feature-selection sets, candidate profiles and matched classifier protocols |
| `arguments` and `profile_resolution` | Flag definitions, presets, method selection and base configuration |
| `dataset_resolution` and `ablations` | Benchmark input selection and configuration variants |
| `task_dispatch` and `task_progress` | Ordered dataset/seed scheduling, collected worker records, progress and watchdogs |
| `dataset_task` and `matched_protocols` | Per-seed execution, per-configuration records and matched-classifier constraints |
| `pipeline_workers` and `nested_cv` | Pipeline execution, hard timeouts, worker evidence and nested evaluation |
| `run_metadata`, `run_summary` and `run_reports` | Recorded settings, comparison tables, opt-in summaries and output files |

For an option that changes pipeline configuration, check the parser, base configuration, clone and metadata paths together. The standard runner records failure diagnostics even when no successful rows were produced.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
