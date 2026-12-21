---
title: Pipeline
nav_order: 2
parent: Reference
---

Training, evaluation, resampling, risk control and inference for classification, regression and survival.

Package source: [`tabnetics.pipeline`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/pipeline)

## Package overview

Stable DF+FS pipeline surface with the promoted leakage-safe FS->DF workflow (``df_stage_position="after_fs"``), so distribution fitting operates on the feature space that survives selection rather than the full raw matrix.

## Stable exports

- `JOINT_CALIBRATION_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L27). Module-level constant exported by the package surface.
- `JOINT_CROSS_CALIBRATION_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L28). Module-level constant exported by the package surface.
- `JOINT_VIEW_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_views.py#L53). Module-level constant exported by the package surface.
- `SAFE_DFFS_BUNDLE_ARTIFACT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L40). Module-level constant exported by the package surface.
- `SAFE_DFFS_BUNDLE_SCHEMA_VERSION` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L41). Module-level constant exported by the package surface.
- `SAFE_DFFS_BUNDLE_TRUST_MODE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L42). Module-level constant exported by the package surface.
- `SAFE_DFFS_ROUTE_ID` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L43). Module-level constant exported by the package surface.
- `TASKS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L76). Module-level constant exported by the package surface.
- `TRAINING_BALANCE_METHODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L26). Module-level constant exported by the package surface.
- `TRAINING_BALANCE_SCHEMA_VERSION` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L25). Module-level constant exported by the package surface.
- `class CalibratedJointViewClassifier(_CalibratedOutput)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L131). Fit a joint classifier on proper training rows and shrink its probabilities.
- `class CalibratedJointViewPredictor` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L33). A fixed numerical joint predictor and a class-preserving probability map.
- `class ClassificationConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L302). Stage-2 classifier backend configuration.
- `class CrossFittedJointViewClassifier(_CalibratedOutput)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L246). Calibrate a joint search out of fold and fit its final clone on all rows.
- `class DFFSClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/estimator.py#L18). A sklearn-compatible, full-data fitted DF+FS classifier.
- `class DFFSConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L552).
- `class DFFSSafeBundleError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L61). Base error for the restricted non-executable DFFS bundle codec.
- `class DensityRatioProvenance` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/conformal_risk.py#L76). Fixed calibration-only density ratios for an external estimator.
- `class DistributionFeatureSelectionPipeline` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L2571). Integrated DF+FS pipeline with strict leakage-safe protocol.
- `class DistributionFitterConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L234).
- `class FitResamplingContext` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L626). Immutable row metadata and supplied assignments for one row universe.
- `class FittedPipelineComponents` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L1903). Train-only fitted state consumed by the public sklearn estimator.
- `class IncompleteFeatureSelectionError(RuntimeError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/stages/selection.py#L47). Fail-closed selector outcome that must not enter Stage 2.
- `class JointViewClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_views.py#L568). Compare numeric views and genuine-probability classifiers on the same folds.
- `class JointViewPredictor` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L103). Inference-only object with one or two numerical refits and no row data.
- `class LeakageAudit` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L520). PII-free result of validating one split against its row contract.
- `class MetricSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L39).
- `class MultiOmicsClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/multiomics.py#L21). Fit supervised per-assay selection followed by IPF or OOF-weighted late fusion.
- `class ResamplingContractError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L45). Raised when a declared resampling contract cannot be honored.
- `class ResamplingPolicy` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L375). Declared policy governing every score-bearing split in one fit.
- `class ResolvedSplit` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L563). A validated assignment with immutable provenance.
- `class ResolvedSplitPlan` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L589). One or more resolver-produced splits for a named purpose.
- `class RiskControlledDFFSClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk.py#L152). Fit a DFFS child on proper training rows and a policy on untouched rows.
- `class RiskPolicy` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py#L25). Predeclared calibration and serving options.
- `class RiskPrediction` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py#L84). An ordinary prediction is returned on fallback. Only abstentions have no label.
- `class RiskSplit` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk.py#L86). Raw positional split for fitting a separate, label-free ratio source.
- `class SafeBundleIntegrityError(DFFSSafeBundleError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L69). Raised when a bundle digest or its bound content hashes do not verify.
- `class SafeBundleSchemaError(DFFSSafeBundleError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L73). Raised when a bundle or inference input violates the safe schema contract.
- `class SafeDFFSInferenceModel` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L1011). Numeric inference from allowlisted v2/v3 or named-input grouped v4 state.
- `class SafeRiskInferenceModel` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk_bundle.py#L357). Immutable JSON snapshot. The calibration evidence is returned by value.
- `class SplitAssignment` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L459). One immutable, positional train/test assignment.
- `class SurvivalTarget` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L134). Positive observed times with explicit 1=event and 0=right censored.
- `class TabneticsRegressor(RegressorMixin, OutcomeEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression.py#L31). Explicit Ridge, elastic net or bounded-depth regression tree.
- `class TabneticsSurvival(OutcomeEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/survival.py#L28). Elastic-net Cox model on linear or per-feature quadratic terms.
- `class TaskError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L26). Machine-readable reason suitable for recording failed task attempts.
- `class TaskEvaluation` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L51).
- `class TaskSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L45).
- `class TrainingBalanceConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L126). Immutable, default-off training balance configuration.
- `class TrainingBalanceContractError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L37). Fail-closed error for an unsupported training-balance composition.
- `class TrainingBalanceProvenance` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L199). Aggregate, non-sensitive provenance for one training-only application.
- `class TrainingBalanceResult` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L254). Balanced fitting arrays plus aligned original-row context when available.
- `class UnsupportedSafeBundleStateError(DFFSSafeBundleError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L65). Raised when a fitted route cannot be represented without executable state.
- `def apply_training_balance(X: Any, y: Sequence[Any], *, config: TrainingBalanceConfig | Mapping[str, Any] | None = None, pipeline_seed: int = 42, context: FitResamplingContext | None = None, sample_weight: Sequence[float] | None = None) -> TrainingBalanceResult` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py#L980). Apply one deterministic adapter to one already-transformed train partition.
- `def assess_batch_shift(X_reference, X_query, *, reference_proba = None, query_proba = None, alpha: float = 0.05, min_samples: int = 10, collapse_fraction: float = 0.95) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/shift.py#L196). Compare two independent unlabeled batches, without changing predictions.
- `def create_safe_dffs_bundle(fitted: Any) -> dict[str, Any]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L1123). Encode an allowlisted LR, Golub or k-TSP numeric route as safe JSON.
- `def evaluate_task(estimator, X, y, *, resampling_context = None, sample_weight = None, n_splits = 5, seed = 42, refit = True, horizon = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L70). Score one fixed recipe, optionally adding survival IPCW Brier at horizon.
- `def get_task(name: str) -> TaskSpec` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L113).
- `def load_calibrated_joint_view_bundle(bundle) -> CalibratedJointViewPredictor` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L66). Verify both envelopes and load only a numeric joint model and one weight.
- `def load_joint_view_bundle(bundle) -> JointViewPredictor` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L253). Validate bounded literal JSON and reconstruct only allowlisted operations.
- `def load_outcome_bundle(bundle)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_bundle.py#L92). Check integrity, schema lineage and allowlisted numerical inference state.
- `def load_safe_dffs_bundle(payload: Mapping[str, Any] | str | bytes | bytearray) -> SafeDFFSInferenceModel | SafeGolubInferenceModel | SafeKTSPInferenceModel` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py#L1403). Load LR v2/v3/v4, Golub v5 or k-TSP v6 without executable deserialization.
- `def load_safe_risk_bundle(payload, *, expected_sha256 = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk_bundle.py#L469). Check all bindings and load a JSON risk envelope without deserializing code.
- `def paired_comparison(candidate, reference, metric)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L169). Per-split improvements. Positive always favors the candidate.
- `def regression_metrics(y, prediction, *, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L24). Weighted errors. R2 is undefined for a constant validation outcome.
- `def resolve_assignment(context: FitResamplingContext, assignment: SplitAssignment, *, y: Optional[Sequence[Any]] = None, purpose: Optional[str] = None) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1490). Validate one caller-materialized assignment without changing its policy.
- `def resolve_cv(context: FitResamplingContext, y: Sequence[Any], *, n_splits: int, seed: int, purpose: str, n_repeats: int = 1, stratified: Optional[bool] = None, shuffle: bool = True) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L2473). Resolve every fold for one score-bearing inner-CV purpose.
- `def resolve_holdout(context: FitResamplingContext, y: Sequence[Any], *, seed: int, test_size: float = 0.2, train_size: Optional[int] = None, purpose: str = 'outer', supplied_split_id: Optional[str] = None) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L2073). Resolve and validate one outer/holdout assignment.
- `def resolve_leave_one_source_out(context: FitResamplingContext, y: Sequence[Any], *, source_ids: Sequence[Any], axis: str, purpose: str = 'outer_external', preserve_group_boundaries: bool = False) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1736). Hold out each named source in turn.

## Related modules

- `tabnetics.pipeline.balancing` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/balancing.py). Deterministic, fold-local training balance adapters.
- `tabnetics.pipeline.bundle` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/bundle.py). Restricted non-executable inference bundles for allowlisted DFFS routes.
- `tabnetics.pipeline.multiomics` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/multiomics.py). Opt-in multi-omics classification with explicit assay blocks and feature budgets.
- `tabnetics.pipeline.stages.audit` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/stages/audit.py). Univariate training-data audits and distribution support inference.
- `tabnetics.pipeline.stages.fitting` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/stages/fitting.py). Per-feature family selection, confidence sets and goodness-of-fit decisions.
- `tabnetics.pipeline.stages.selection` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/stages/selection.py). Coordinate feature selection, bypass paths and fitted candidate choice.
- `tabnetics.pipeline.stages.training` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/stages/training.py). Fit the selected policy on training rows without computing test metrics.
- `tabnetics.pipeline.stages.evaluation` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/stages/evaluation.py). Run an explicit outer partition and collect its evaluation result.
- `tabnetics.classification.risk_policy` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py). Fit and apply conditional policies to probabilities from a frozen scorer.
- `tabnetics.classification.conformal_risk` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/conformal_risk.py). Default-off, provenance-bound conformal risk-control primitives.

## Module details

### `tabnetics.pipeline.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/__init__.py)

Stable DF+FS pipeline surface with the promoted leakage-safe FS->DF workflow (``df_stage_position="after_fs"``), so distribution fitting operates on the feature space that survives selection rather than the full raw matrix.

No top-level public symbols are exported directly from this module.

### `tabnetics.pipeline.config`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/config.py)

Pipeline configuration dataclasses for the stable DF+FS runtime, including the promoted ``df_stage_position="after_fs"`` ordering used by the benchmark and validation entrypoints.

No top-level public symbols are exported directly from this module.

### `tabnetics.pipeline.pipeline`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py)

Public configuration, fitted-state codecs and orchestration of the DF+FS pipeline.

- `class DistributionFitterConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L234).
- `class ClassificationConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L302). Stage-2 classifier backend configuration.
- `class DFFSConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L552).
- `class PipelineRunResult` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L1837).
- `class FittedPipelineComponents` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L1903). Train-only fitted state consumed by the public sklearn estimator.
- `class UnsafeLegacyBundleError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L2020). Raised before any legacy arbitrary-pickle payload is decoded.
- `class DFFSReproducibleModel` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L2024). Legacy trusted-runtime inference helper backed by arbitrary pickle.
- `def load_df_fs_model_bundle(path: str, *, trusted_legacy_pickle: bool = False) -> DFFSReproducibleModel` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L2486).
- `class DistributionFitter(FamilySelection)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L2516). Wrapper around UnifiedDistributionSelectorV6 with auditing and diagnostics.
- `class DistributionFeatureSelectionPipeline` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/pipeline.py#L2571). Integrated DF+FS pipeline with strict leakage-safe protocol.

### `tabnetics.pipeline.estimator`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/estimator.py)

Sklearn-facing train-only estimator for the DF+FS pipeline.

- `class DFFSClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/estimator.py#L18). A sklearn-compatible, full-data fitted DF+FS classifier.

### `tabnetics.pipeline.resampling`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py)

Immutable row and resampling contracts for leakage-safe pipeline fitting.

- `RESAMPLING_SCHEMA_VERSION` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L31). Module-level constant exported by the package surface.
- `SCORING_PLAN_SCHEMA_VERSION` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L32). Module-level constant exported by the package surface.
- `class ResamplingContractError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L45). Raised when a declared resampling contract cannot be honored.
- `def coerce_sample_weights(values: Optional[Sequence[Any]], *, n_rows: int, field_name: str = 'sample_weights', require_positive_mass: bool = False) -> tuple[float, ...]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L146). Freeze an aligned non-negative finite sample-weight vector.
- `def typed_scalar_key(value: Any) -> tuple[str, str, str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L276). Return a stable key that never collapses differently typed scalar values.
- `class ResamplingPolicy` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L375). Declared policy governing every score-bearing split in one fit.
- `class SplitAssignment` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L459). One immutable, positional train/test assignment.
- `class LeakageAudit` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L520). PII-free result of validating one split against its row contract.
- `class ResolvedSplit` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L563). A validated assignment with immutable provenance.
- `class ResolvedSplitPlan` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L589). One or more resolver-produced splits for a named purpose.
- `class FitResamplingContext` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L626). Immutable row metadata and supplied assignments for one row universe.
- `def ensure_fit_resampling_context(context: Optional[FitResamplingContext], *, n_rows: int) -> FitResamplingContext` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1127).
- `def validate_supplied_assignments(context: FitResamplingContext, *, y: Optional[Sequence[Any]] = None, scope: Optional[str] = None) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1464).
- `def resolve_assignment(context: FitResamplingContext, assignment: SplitAssignment, *, y: Optional[Sequence[Any]] = None, purpose: Optional[str] = None) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1490). Validate one caller-materialized assignment without changing its policy.
- `class ScoringSplitPlan` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1509). Materialized scoring partitions bound to ordered rows and typed labels.
- `def materialize_scoring_plan(context, *, y, purpose, index_pairs, expected_n_splits)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1619). Materialize a CV plan with at least two immutable assignments.
- `def validate_scoring_plan(plan, *, context, y, purpose)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1625). Revalidate a CV plan; one holdout is not CV.
- `def materialize_scoring_holdout(context, *, y, purpose, index_pairs)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1630). Bind exactly one protected holdout using the shared assignment validator.
- `def validate_scoring_holdout(plan, *, context, y, purpose)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1636). Revalidate exactly one holdout; never accept multiple CV assignments.
- `def resolve_leave_one_source_out(context: FitResamplingContext, y: Sequence[Any], *, source_ids: Sequence[Any], axis: str, purpose: str = 'outer_external', preserve_group_boundaries: bool = False) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L1736). Hold out each named source in turn.
- `def resolve_holdout(context: FitResamplingContext, y: Sequence[Any], *, seed: int, test_size: float = 0.2, train_size: Optional[int] = None, purpose: str = 'outer', supplied_split_id: Optional[str] = None) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L2073). Resolve and validate one outer/holdout assignment.
- `def resolve_cv(context: FitResamplingContext, y: Sequence[Any], *, n_splits: int, seed: int, purpose: str, n_repeats: int = 1, stratified: Optional[bool] = None, shuffle: bool = True) -> ResolvedSplitPlan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L2473). Resolve every fold for one score-bearing inner-CV purpose.
- `def resolve_fit_subsample(context: FitResamplingContext, y: Sequence[Any], *, fraction: float, seed: int, balanced: bool = True, min_per_class: int = 2) -> tuple[int, ...]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L2651). Resolve a fit-only row subset while preserving declared atomic boundaries.
- `def require_supported_resampling(context: Optional[FitResamplingContext], *, callsite: str, supported_policies: Sequence[str] = ('iid', 'stratified')) -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/resampling.py#L2762). Fail closed when a private/opaque splitter cannot honor the row policy.

### `tabnetics.pipeline.joint_views`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_views.py)

Opt-in joint classifier and feature search on dense numeric inputs.

- `JOINT_VIEW_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_views.py#L53). Module-level constant exported by the package surface.
- `class JointViewClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_views.py#L568). Compare numeric views and genuine-probability classifiers on the same folds.

### `tabnetics.pipeline.joint_bundle`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py)

Portable numerical inference for the fitted joint view search.

- `LINEAR` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L20). Module-level constant exported by the package surface.
- `GAUSSIAN` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L21). Module-level constant exported by the package surface.
- `SCHEMA` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L22). Module-level constant exported by the package surface.
- `def numeric_input(X)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L25). Use positional arrays or strictly ordered, unique string columns.
- `class ViewParameters` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L41). One linear or diagonal Gaussian refit on original input coordinates.
- `class JointViewPredictor` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L103). Inference-only object with one or two numerical refits and no row data.
- `def load_joint_view_bundle(bundle) -> JointViewPredictor` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_bundle.py#L253). Validate bounded literal JSON and reconstruct only allowlisted operations.

### `tabnetics.pipeline.joint_calibration`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py)

Independent and cross-fitted calibration with portable replay for numeric joint classifiers.

- `JOINT_CALIBRATION_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L27). Module-level constant exported by the package surface.
- `JOINT_CROSS_CALIBRATION_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L28). Module-level constant exported by the package surface.
- `class CalibratedJointViewPredictor` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L33). A fixed numerical joint predictor and a class-preserving probability map.
- `def load_calibrated_joint_view_bundle(bundle) -> CalibratedJointViewPredictor` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L66). Verify both envelopes and load only a numeric joint model and one weight.
- `class CalibratedJointViewClassifier(_CalibratedOutput)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L131). Fit a joint classifier on proper training rows and shrink its probabilities.
- `class CrossFittedJointViewClassifier(_CalibratedOutput)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/joint_calibration.py#L246). Calibrate a joint search out of fold and fit its final clone on all rows.

### `tabnetics.pipeline.shift`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/shift.py)

Aggregate diagnostics for two independent batches from a frozen workflow.

- `def assess_batch_shift(X_reference, X_query, *, reference_proba = None, query_proba = None, alpha: float = 0.05, min_samples: int = 10, collapse_fraction: float = 0.95) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/shift.py#L196). Compare two independent unlabeled batches, without changing predictions.

### `tabnetics.pipeline.tasks`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py)

Explicit task and metric contracts. Classification stays on DFFSClassifier.

- `class TaskError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L26). Machine-readable reason suitable for recording failed task attempts.
- `class MetricSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L39).
- `class TaskSpec` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L45).
- `TASKS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L76). Module-level constant exported by the package surface.
- `def get_task(name: str) -> TaskSpec` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L113).
- `def numeric_target(y)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L119).
- `class SurvivalTarget` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L134). Positive observed times with explicit 1=event and 0=right censored.
- `def metric_weights(y, sample_weight, prediction = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L192). Bind labeled predictions and weights to target rows before stripping labels.
- `def task_context(X, y, context, sample_weight)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L213). Bind labeled rows, resolve one weight vector, preserve protected split metadata.
- `def take_rows(x, index)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L255).
- `def weights_for(context)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L267).
- `def require_numeric_schema(schema)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L275).
- `class OutcomeEstimator(BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L304). Shared training-only numeric transform and schema lineage.

### `tabnetics.pipeline.regression`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression.py)

Opt-in dense numeric regression and split-conformal prediction intervals.

- `class TabneticsRegressor(RegressorMixin, OutcomeEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression.py#L31). Explicit Ridge, elastic net or bounded-depth regression tree.

### `tabnetics.pipeline.survival`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/survival.py)

Opt-in proportional hazards for an explicit right-censored endpoint.

- `class TabneticsSurvival(OutcomeEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/survival.py#L28). Elastic-net Cox model on linear or per-feature quadratic terms.

### `tabnetics.pipeline.outcome_evaluation`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py)

Fold-local outcome evaluation. No implicit model selection or split fallback.

- `def regression_metrics(y, prediction, *, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L24). Weighted errors. R2 is undefined for a constant validation outcome.
- `class TaskEvaluation` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L51).
- `def evaluate_task(estimator, X, y, *, resampling_context = None, sample_weight = None, n_splits = 5, seed = 42, refit = True, horizon = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L70). Score one fixed recipe, optionally adding survival IPCW Brier at horizon.
- `def paired_comparison(candidate, reference, metric)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_evaluation.py#L169). Per-split improvements. Positive always favors the candidate.

### `tabnetics.pipeline.outcome_bundle`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_bundle.py)

Finite JSON inference state. No deserialization of code or estimator objects.

- `def create_outcome_bundle(estimator)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_bundle.py#L72).
- `def load_outcome_bundle(bundle)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/outcome_bundle.py#L92). Check integrity, schema lineage and allowlisted numerical inference state.

### `tabnetics.pipeline.risk`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk.py)

Opt-in raw-row calibration of one portable numeric DFFS classifier.

- `class RiskSplit` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk.py#L86). Raw positional split for fitting a separate, label-free ratio source.
- `class RiskControlledDFFSClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk.py#L152). Fit a DFFS child on proper training rows and a policy on untouched rows.

### `tabnetics.pipeline.risk_bundle`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk_bundle.py)

Non-executable JSON for a calibrated policy and its single numeric scorer.

- `class SafeRiskInferenceModel` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk_bundle.py#L357). Immutable JSON snapshot. The calibration evidence is returned by value.
- `def load_safe_risk_bundle(payload, *, expected_sha256 = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/risk_bundle.py#L469). Check all bindings and load a JSON risk envelope without deserializing code.

### `tabnetics.pipeline.input_audit`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/input_audit.py)

Opt-in diagnostics on training measurements. No rows or columns are removed.

- `def resolution_components(readings, *, radius)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/input_audit.py#L12). Count components of closed intervals, retaining overlap chains.
- `def missing_direction(missing_a: int, total_a: int, missing_b: int, total_b: int, *, errors_a: int, errors_b: int) -> int` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/input_audit.py#L32). Return +1 for higher missingness in A, -1 for B, 0 if unresolved.
- `def alias_check(X, *, confirm, noise_variance: float, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/input_audit.py#L53). Check a two-column affine alias on two caller-separated training subsets.
- `def source_support(sources, *, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/input_audit.py#L93). Report grouped effective counts and the minimum after one source deletion.
- `def zero_variance_range(values, *, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/input_audit.py#L125). Bound variance when any fraction of the recorded zero mass is genuine.

### `tabnetics.pipeline.training_allocation`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_allocation.py)

Inner-training allocation on existing resampling components.

- `def midpoint_sample(context: FitResamplingContext, fraction: float, *, costs = None, strata = None, seed: int = 0, cap: float | None = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_allocation.py#L37). Select nested prefixes by component cost. A global cap may truncate the plan.
- `def repair_folds(context: FitResamplingContext, assignment, axes, *, labels = None, allowed = None, penalties = None, max_sweeps: int = 4)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_allocation.py#L85). Improve within-training fold mass balance without splitting components.
- `def embargo_mask(context: FitResamplingContext, latest, *, forward_error, horizon, first_evaluation: float, backward_error: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_allocation.py#L179). Keep whole training components whose latest release is strictly earlier.
- `def pattern_folds(context: FitResamplingContext, descriptors, n_splits: int, *, allowed = None, seed: int = 0)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_allocation.py#L213). Use a regularized determinant to break ties in whole-component fold sizes.
- `def sample_unit_pairs(context: FitResamplingContext, edges, probabilities, *, seed: int = 0)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_allocation.py#L268). Return retained edge positions and inverse inclusion weights under independent unit draws.

### `tabnetics.pipeline.training_weights`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_weights.py)

Opt-in mass controls on original training units, views and proposed edges.

- `def exchange_mass(axes, labels, edges, *, target, penalty: float, sample_weight = None, floor: float = 0.0, ceiling: float | None = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_weights.py#L12). Sweep within-class transfers minimizing squared total imbalance plus move cost.
- `def view_mass(units, views, *, reliability = None, unit_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_weights.py#L67). Divide a unit's declared mass across views, then across copies of each view.
- `def limit_concentration(target, *, squared_cap: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_weights.py#L96). Move one class toward equal mass just enough to meet its sum-of-squares cap.
- `def match_mass(advantage, uncertainty, *, penalty: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_weights.py#L115). Adverse utility maximizer for each proposed match before donor conflicts.
- `def repair_association(labels, sources, *, sample_weight = None, floor_fraction: float = 0)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_weights.py#L126). Reduce one binary class by source association while preserving both margins.

### `tabnetics.pipeline.training_augmentation`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py)

Constrained augmentations on an already isolated training partition.

- `class AugmentedTraining` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py#L15). Ancestors index original rows. Each output weight is the sum of its two debits.
- `def contract_pairs(X, y, edges, *, units, shrink: float, fraction: float, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py#L92). Redistribute matched mass to a same-class contracted pair without collapsing a direction.
- `def quadratic_mix(X, y, edges, *, units, quadratic, t: float, max_error: float, fraction: float, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py#L113). Mix class distributions under a fixed scalar quadratic logit on the supplied coordinates.
- `def prototype_mix(X, y, edges, *, units, margin: float, t: float, fraction: float, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py#L156). Keep segments whose endpoints clear every fixed rival class prototype.
- `def protected_jitter(X, y, *, units, columns, contrast, step: float, lower, upper, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py#L199). Use opposite perturbations in the null direction, shortening both at a shared box limit.
- `def residual_orbit(X, y, *, units, columns, residuals, isotropic: bool, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/training_augmentation.py#L234). Rotate a caller-identified paired nuisance residual around the retained signal.

### `tabnetics.pipeline.imputation`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/imputation.py)

Training-fold numeric imputers. NaN denotes an unknown value.

- `class TotalImputer(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/imputation.py#L49). Complete a pair under a known sum, reliability weights and box bounds.
- `class IntervalImputer(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/imputation.py#L117). Intersect declared Lipschitz envelopes using Euclidean context distances.
- `class ContractiveImputer(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/imputation.py#L177). Clipped sparse ridge iteration in observed-standardized coordinates.
- `class SharedErrorImputer(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/imputation.py#L303). Cross-fit a mixture of a conditional bin mean and an overall mean.
- `class PhaseImputer(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/imputation.py#L383). Impute one target using two context coordinates in the closed unit disk.

### `tabnetics.pipeline.normalization`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/normalization.py)

Opt-in dense numeric controls. Fit each transformer on one training fold.

- `class SlopeScaler(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/normalization.py#L22). Median/IQR scaling followed by odd rational compression with a slope floor.
- `class MissingVarianceScaler(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/normalization.py#L53). Center observed values, fill with zero, scale and append missing indicators.
- `class QuantileBendScaler(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/normalization.py#L84). Interpolate fitted quantiles with a monotone within-cell rank correction.
- `class ChordScaler(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/normalization.py#L142). Circular map with signed residuals retained for unresolved opposite tails.
- `class ContrastScaler(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/normalization.py#L221). Scale a declared pair along one contrast axis, leaving other columns intact.

### `tabnetics.pipeline.numeric_stages`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/numeric_stages.py)

Private numeric fit/replay primitives shared by training and serving.

- `class MedianStage` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/numeric_stages.py#L18).
- `class BaseScaleStage` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/numeric_stages.py#L45).
- `def replay_folding(X, *, metadata: Mapping, transformer, mean, scale)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/numeric_stages.py#L68).
- `def replay_stage2_ratios(X, *, metadata: Mapping)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/numeric_stages.py#L87).
- `def make_numeric_controls(*, imputer: TransformerMixin | None = None, normalizer: TransformerMixin | None = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/numeric_stages.py#L113). Build a fresh sklearn pipeline for fold-local dense numeric preprocessing.

### `tabnetics.pipeline.encoding_controls`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py)

Explicit category controls for a single field or a fixed token dictionary.

- `class BudgetTargetEncoder(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py#L58). Cross-fit bounded scalar targets with one contribution per level and unit.
- `class SiblingEncoder(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py#L115). Encode declared binary taxonomy forks with parent and child coordinates.
- `class SignedTokenBuckets(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py#L161). Two sparse banks over a fixed token-count vocabulary.
- `def match_or_unknown(similarities, radii, *, threshold: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py#L247). Return one-hot matches and a final unmatched coordinate.
- `class OrdinalCalibration` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py#L270).
- `def calibrate_ordinal(levels, means, masses, *, budget: float) -> OrdinalCalibration` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/encoding_controls.py#L290). Budget weighted isotonic distortion on independent calibration summaries.

### `tabnetics.pipeline.interactions`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/interactions.py)

Explicit geometry for ordered histories and related numeric columns.

- `def ordered_history(increments, times)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/interactions.py#L12). Return two totals and twice signed area after merging equal timestamps.
- `class InteractionExpansion(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/interactions.py#L24). Append interactions for explicitly declared column groups.

### `tabnetics.pipeline.compression`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py)

Opt-in pair folds, protected sketches and finite linear-read diagnostics.

- `class PairFold(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py#L15). Greedily match candidate pairs by training squared reconstruction cost.
- `class ProtectedSketch(TransformerMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py#L121). Keep one specified linear score, then sketch its orthogonal complement.
- `class MarginRead` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py#L163).
- `def margin_read(X, direction, kept, *, intercept: float = 0.0) -> MarginRead` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py#L172). Bound a binary score after scanning a dropped block for its norm.
- `class TailRead` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py#L205).
- `def sum_ordered_terms(terms, *, tolerance: float = 0.0, declared_decay: tuple[float, float] | None = None) -> TailRead` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/compression.py#L211). Sum a finite ordered expansion. Only an external envelope permits stopping.

### `tabnetics.pipeline.guarded_blend`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py)

Opt-in blends fitted on complete out-of-fold (OOF) probabilities.

- `def protect_margin(reference, proposed, *, min_margin: float, reference_weight: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L30). Keep the reference winner above a declared gap. Else use the proposal.
- `def availability_risk(backup_error, corrections, availability, *, dependence: Literal['worst', 'independent', 'fixed'] = 'worst', joint = None) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L141). Squared risk of a shared mask for two or three weighted specialist corrections.
- `class SpecialistBlend` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L170). Replay a fitted blend. Only listed specialists can declare an outage.
- `def fit_specialist_blend(oof: Mapping[str, object], y_indices, *, backup: str, availability: Mapping[str, float], dependence = 'worst', joint = None, steps: int = 8, sample_weight = None) -> SpecialistBlend` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L215). Minimize stressed OOF Brier loss over a grid, including the backup alone.
- `class FamilyBlend` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L267). Within-family budgets followed by fitted or equal family mass.
- `def fit_family_blend(oof, y_indices, *, families, member_mass = None, sample_weight = None, loss_band = 0.0) -> FamilyBlend` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L293). Compare equal-family and simplex fits by Brier loss and dispersion.
- `class PairCorrection` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L351). Conditional probabilities keyed by ordered, disjoint class-index pairs.
- `def fit_pair_correction(reference, y_indices, conditional, *, sample_weight = None) -> PairCorrection` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/guarded_blend.py#L397). Fit bounded Brier corrections on training-only confusion pairs.

### `tabnetics.pipeline.regression_controls`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py)

Opt-in controls for numeric outcomes and protected training residuals.

- `class QuantileRepair` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L20).
- `def swap_loss(predictions, levels) -> QuantileRepair` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L36). Rearrange one outcome's quantiles and charge every adjacent inversion.
- `class LeverageRegressor(RegressorMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L81). Weighted robust standardization, ridge start and a capped correction.
- `class RiskCorrection` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L165).
- `def risk_floor(residuals, sources, *, sample_weight = None) -> RiskCorrection` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L172). Minimize the worst squared risk for two sources on protected residuals.
- `class TailTable` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L212). Linear interpolation between training knots with two finite tail budgets.
- `class LeafCorrections` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L265).
- `def leaf_mass(x, residuals, *, cuts_by_fold, strength: float, sample_weight = None) -> LeafCorrections` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/regression_controls.py#L283). Pool adjacent disjoint leaf pairs in a fixed ordered partition.

### `tabnetics.pipeline.replay_checks`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py)

Opt-in numerical checks for trusted, already decoded scores and transforms.

- `class Coordinates` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L25). Feature order and the identity of the complete pre-scaling input contract.
- `def transport_affine(coef, intercept, *, old: Coordinates, new: Coordinates)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L48). Express a fixed affine head in new centered/scaled coordinates.
- `class LinearHead` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L63). Trusted binary sigmoid (one row) or multiclass softmax parameters.
- `def linear_ensemble(X, heads, weights, *, features, classes, output = 'probabilities')` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L72). Run a complete roster or stop strictly decided labels on individual rows.
- `def reachable_leaves(lower, upper, *, feature, left, right, threshold_lower, threshold_upper)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L134). Reachable leaf indices in a binary tree with interval splits.
- `def affine_swap(a, b, c, d, *, gain)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L189). Signed score difference A(B(x)) minus B(A(x)) after a linear suffix.
- `def stored_correction(delta, *, stored_full, stored_reference, full_error, reference_error)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/replay_checks.py#L201). Check a stored additive correction against absolute rounding budgets.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
