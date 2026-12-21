---
title: Feature Selection
nav_order: 4
parent: Reference
---

Feature-selector orchestration, MNPO-facing config, method contracts, and stable result surfaces.

Package source: [`tabnetics.feature_selection`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/feature_selection)

## Package overview

Feature selection sub-package (Phase 2+3+6).

## Stable exports

- `class FeatureSelector` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/base.py#L154). Advanced Feature Selector with two strategies: 1. `mnpo_portfolio` (default): MNPO (Nash Multi-Portfolio Optimization) selection. 2. `legacy_voting`: legacy weighted ensemble voting.
- `class PairCoverageSelector(SelectorMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/pair_coverage.py#L18). Select up to n_features columns by diminishing class-pair gains.
- `class BoundedScreen(_ColumnSelector)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/bounded_screen.py#L124). Screen a binary endpoint on one training partition.
- `def parity_contrasts(X, y, *, pairs, sample_weight = None, rebalance: bool = False) -> list[ParityContrast]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/bounded_screen.py#L250). Compute signed main and parity coefficients on a fixed binary graph.
- `def load_feature_selection(bundle: dict) -> _Support` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/column_support.py#L96). Load an inference-only, JSON-compatible column mask, without any fitting.
- `class ComplementarySelector(_ColumnSelector)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/complementary.py#L102). Select original columns by a train-only complementary score.
- `def attenuated_cover(fractions, n_features: int, *, mass = None, costs = None) -> Coverage` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/complementary.py#L24). Greedily attenuate unmet mass from a cell-by-feature table.
- `def family_rank_fusion(rankings: Mapping[str, Sequence[int] | Mapping[int, int] | None], families: Mapping[str, str], *, n_features: int, weights: Mapping[str, Real] | None = None, offset: Real = 1) -> RankFusion` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py#L59). Sum the best reciprocal rank in each declared family.
- `def selection_consensus(schedule: Sequence[str], outcomes: Mapping[str, Sequence[int] | None], *, n_features: int, threshold: Real) -> SelectionConsensus` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py#L135). Bound inclusion frequency over every completion of failed runs.
- `class FeatureSelectionResult` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/result.py#L15). Comprehensive result object for feature selection process.
- `class FeatureSelectorConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L607). Top-level configuration for ``FeatureSelector``.
- `class OracleConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L37). MNPO oracle controls (Phase 6A, T-R-180).
- `METHOD_REGISTRY` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L434). Module-level constant exported by the package surface.
- `class MethodSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L11). Specification for a single feature selection method.
- `def get_method_weights() -> dict[str, float]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L447). Return {key: legacy_weight} for all registered methods.
- `def get_experimental_keys() -> set[str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L452). Return the set of keys whose maturity is 'experimental'.
- `class MethodContract(ABC)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py#L18). Execution contract for one feature-selection method.
- `class FeatureSelectorMethodContract(MethodContract)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py#L46). Thin adapter that routes the contract to an existing selector method.
- `def build_default_method_contracts(selector) -> Dict[str, MethodContract]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py#L88). Build contracts for all registry-backed methods with callable handlers.

## Related modules

- `tabnetics.feature_selection.selector` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/selector.py). Fit and transform sequencing for the public FeatureSelector.
- `tabnetics.feature_selection.dispatch` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/dispatch.py). Method contracts, deterministic seeding and isolated selector execution.
- `tabnetics.feature_selection.selector_diagnostics` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/selector_diagnostics.py). Selector method provenance, uncertainty reports and result presentation.

## Module details

### `tabnetics.feature_selection.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/__init__.py)

Feature selection sub-package (Phase 2+3+6).

No top-level public symbols are exported directly from this module.

### `tabnetics.feature_selection.base`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/base.py)

Public selector, configuration translation and registered method adapters.

- `class FeatureSelector` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/base.py#L154). Advanced Feature Selector with two strategies: 1. `mnpo_portfolio` (default): MNPO (Nash Multi-Portfolio Optimization) selection. 2. `legacy_voting`: legacy weighted ensemble voting.

### `tabnetics.feature_selection.config`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py)

Configuration dataclasses for FeatureSelector.

- `DEFAULT_SELECTOR_PENALTY_MAP` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L29). Module-level constant exported by the package surface.
- `class OracleConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L37). MNPO oracle controls (Phase 6A, T-R-180).
- `class MNPOConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L179). Mirror-descent Nash portfolio optimisation parameters.
- `class StabilityConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L325). Stability selection, cluster-stability, decorrelated-stability, and IPSS parameters.
- `class WrapperConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L361). Wrapper refinement and iterative-pruning parameters.
- `class MulticlassConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L387). One-vs-All, ECOC, NSC, and class-Pareto multiclass parameters.
- `class CopulaConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L411). D-vine copula knockoff (DTDCKe) parameters.
- `class PrefilterConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L437). Prefilter blend configuration for feature pool reduction.
- `class ScreeningConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L475). Tier 2 interaction-aware screening configuration.
- `class EvaluationConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L507). Multi-classifier evaluation proxy configuration.
- `class MethodConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L529). Per-method hyper-parameters for mRMR, k-TSP, and HSIC Lasso.
- `class FeatureSelectorConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/config.py#L607). Top-level configuration for ``FeatureSelector``.

### `tabnetics.feature_selection.result`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/result.py)

FeatureSelectionResult dataclass — comprehensive output of the feature selection pipeline.

- `class FeatureSelectionResult` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/result.py#L15). Comprehensive result object for feature selection process.

### `tabnetics.feature_selection.registry`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py)

Canonical registry of all feature selection methods.

- `class MethodSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L11). Specification for a single feature selection method.
- `METHOD_REGISTRY` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L434). Module-level constant exported by the package surface.
- `def get_method_weights() -> dict[str, float]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L447). Return {key: legacy_weight} for all registered methods.
- `def get_experimental_keys() -> set[str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L452). Return the set of keys whose maturity is 'experimental'.
- `def require_registered_methods(methods: Iterable[str] | None) -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L457). Reject unsupported allow-list entries before routing or fitting.
- `def method_excluded_by_default(spec: 'MethodSpec', enabled_methods) -> bool` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/registry.py#L466). Hard opt-in gate for ``default_enabled=False`` methods.

### `tabnetics.feature_selection.contracts`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py)

Method execution contracts for feature-selection methods.

- `class MethodContract(ABC)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py#L18). Execution contract for one feature-selection method.
- `class FeatureSelectorMethodContract(MethodContract)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py#L46). Thin adapter that routes the contract to an existing selector method.
- `def build_default_method_contracts(selector) -> Dict[str, MethodContract]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/contracts.py#L88). Build contracts for all registry-backed methods with callable handlers.

### `tabnetics.feature_selection.pair_coverage`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/pair_coverage.py)

Greedy feature selection for capped class-pair separation.

- `class PairCoverageSelector(SelectorMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/pair_coverage.py#L18). Select up to n_features columns by diminishing class-pair gains.

### `tabnetics.feature_selection.column_support`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/column_support.py)

Input validation and portable column projection for fitted feature controls.

- `def load_feature_selection(bundle: dict) -> _Support` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/column_support.py#L96). Load an inference-only, JSON-compatible column mask, without any fitting.

### `tabnetics.feature_selection.bounded_screen`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/bounded_screen.py)

Training-only exclusion tests for named marginal statistics.

- `class BoundedScreen(_ColumnSelector)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/bounded_screen.py#L124). Screen a binary endpoint on one training partition.
- `class ParityContrast` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/bounded_screen.py#L243).
- `def parity_contrasts(X, y, *, pairs, sample_weight = None, rebalance: bool = False) -> list[ParityContrast]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/bounded_screen.py#L250). Compute signed main and parity coefficients on a fixed binary graph.

### `tabnetics.feature_selection.complementary`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/complementary.py)

Training-only feature selectors for redundancy and class-pair coverage.

- `class Coverage` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/complementary.py#L18).
- `def attenuated_cover(fractions, n_features: int, *, mass = None, costs = None) -> Coverage` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/complementary.py#L24). Greedily attenuate unmet mass from a cell-by-feature table.
- `class ComplementarySelector(_ColumnSelector)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/complementary.py#L102). Select original columns by a train-only complementary score.

### `tabnetics.feature_selection.rank_fusion`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py)

Aggregate completed, training-only rankings and incomplete selection schedules.

- `class RankFusion` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py#L51). Positive-score columns in decision order and their full-width scores.
- `def family_rank_fusion(rankings: Mapping[str, Sequence[int] | Mapping[int, int] | None], families: Mapping[str, str], *, n_features: int, weights: Mapping[str, Real] | None = None, offset: Real = 1) -> RankFusion` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py#L59). Sum the best reciprocal rank in each declared family.
- `class SelectionConsensus` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py#L125). Column counts and three disjoint masks for an explicit schedule.
- `def selection_consensus(schedule: Sequence[str], outcomes: Mapping[str, Sequence[int] | None], *, n_features: int, threshold: Real) -> SelectionConsensus` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/feature_selection/rank_fusion.py#L135). Bound inclusion frequency over every completion of failed runs.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
