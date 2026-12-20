---
title: Benchmarks
nav_order: 9
parent: Reference
---

Benchmark profiles, CLI entrypoints, gaming detectors, and the benchmark runner surface.

Package source: [`tabnetics.benchmarks`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/benchmarks)

## Package overview

Benchmark runner and profile surface backing ``tabnetics-benchmark`` / ``python -m tabnetics.benchmarks.cli``, exposing the profile registry for systematic paired comparisons and the runner that enforces the validation-catalog data policy: evidence-bearing runs use the HuggingFace mirror of public upstream sources and do not silently fall back to synthetic proxies.

## Documented symbols

- `def build_arg_parser() -> argparse.ArgumentParser` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/arguments.py#L13).
- `def clone_config(cfg: DFFSConfig) -> DFFSConfig` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/ablations.py#L289).
- `def apply_config_override(cfg: DFFSConfig, key: str, value: Any) -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/ablations.py#L930).
- `PROFILES` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/joint_views.py#L11). Module-level constant exported by the package surface.
- `def fit_joint_profiles(estimator: JointViewClassifier, X, y, *, groups = None, resampling_context = None, plan = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/joint_views.py#L19). Fit four training-only policies with one common OOF pass.

## Related modules

- `tabnetics.benchmarks.cli` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/cli.py). Installed benchmark CLI entrypoint backing ``tabnetics-benchmark`` / ``python -m tabnetics.benchmarks.cli``; the packaged surface defaults to ``df_stage_position="after_fs"`` and enforces the validation-catalog data policy: the HuggingFace bundle is the operational mirror of public upstream sources for evidence-bearing runs, and synthetic fallback is forbidden there.
- `tabnetics.benchmarks.profile_resolution` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/profile_resolution.py). Resolve benchmark profiles, feature-selection choices and pipeline options.
- `tabnetics.benchmarks.dataset_task` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/dataset_task.py). Execution of one dataset/seed pair and its configured ablations.
- `tabnetics.benchmarks.pipeline_workers` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/pipeline_workers.py). Pipeline execution, hard-timeout child processes and closure transport.
- `tabnetics.benchmarks.gaming_detectors` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/gaming_detectors.py). Read-only anti-gaming diagnostics for benchmark result analysis.
- `tabnetics.benchmarks.profiles` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/profiles.py). Benchmark method-set profiles.
- `tabnetics.benchmarks.runner` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/runner.py). Coordinate the benchmark CLI and validate execution provenance before and after tasks.

## Module details

### `tabnetics.benchmarks.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/__init__.py)

Benchmark runner and profile surface backing ``tabnetics-benchmark`` / ``python -m tabnetics.benchmarks.cli``, exposing the profile registry for systematic paired comparisons and the runner that enforces the validation-catalog data policy: evidence-bearing runs use the HuggingFace mirror of public upstream sources and do not silently fall back to synthetic proxies.

No top-level public symbols are exported directly from this module.

### `tabnetics.benchmarks.arguments`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/arguments.py)

Argument definitions for the packaged benchmark command.

- `def build_arg_parser() -> argparse.ArgumentParser` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/arguments.py#L13).

### `tabnetics.benchmarks.ablations`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/ablations.py)

Configuration cloning and the opt-in benchmark ablation sets.

- `def clone_config(cfg: DFFSConfig) -> DFFSConfig` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/ablations.py#L289).
- `def apply_config_override(cfg: DFFSConfig, key: str, value: Any) -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/ablations.py#L930).

### `tabnetics.benchmarks.joint_views`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/joint_views.py)

Reproducible factorial comparison of classifier views and blending.

- `PROFILES` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/joint_views.py#L11). Module-level constant exported by the package surface.
- `def fit_joint_profiles(estimator: JointViewClassifier, X, y, *, groups = None, resampling_context = None, plan = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/benchmarks/joint_views.py#L19). Fit four training-only policies with one common OOF pass.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
