---
title: Classification
nav_order: 5
parent: Reference
---

Regime-aware classifier backends, classifier-oracle logic, and the MNPO final-model selector.

Package source: [`tabnetics.classification`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/classification)

## Package overview

Stage-2 classifier backend surface.

## Documented symbols

- `class ClassifierCandidateAdmissionError(RuntimeError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L145). Raised when an explicit candidate request leaves no constructible model.
- `class SampleWeightRoutingError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L158). Raised when requested weights cannot be safely routed to an estimator.
- `class NativeCategoricalStage2Error(RuntimeError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L162). Fail-closed error for the narrow native categorical Stage-2 adapter.
- `class NativeCategoricalStage2Adapter` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L178). Concrete DataFrame adapter for one admitted native categorical family.
- `def resolve_native_categorical_stage2_adapter(classifier_name: str) -> NativeCategoricalStage2Adapter` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L344). Resolve an actually importable singleton native categorical adapter.
- `def fit_native_categorical_stage2_singleton(*, adapter: NativeCategoricalStage2Adapter, X_train: Any, y_train: Sequence[Any], categorical_columns: Sequence[str], seed: int, fold_view_factory: Callable[[np.ndarray, np.ndarray], tuple[Any, Any, Sequence[str], Mapping[str, Any]]], cv_splits: int = 5, max_train_test_gap: float = 0.0, n_jobs: int = 1) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L394). Cross-validate one explicit native categorical estimator without fallback.
- `def fit_estimator_with_sample_weight(model: BaseEstimator, X: np.ndarray, y: np.ndarray, sample_weight: Optional[Sequence[float]] = None) -> str` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L616). Fit an estimator with an explicit, fail-closed weight route.
- `REGIME_POOLS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L657). Module-level constant exported by the package surface.
- `CLASSIFIER_COMPLEXITY_PRIOR` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L658). Module-level constant exported by the package surface.
- `FLAML_NATIVE_BY_FAMILY` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L763). Module-level constant exported by the package surface.
- `def classify_regime(n_samples: int, n_features: int) -> str` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1284). Classify dataset regime used for classifier-family gating.
- `class OracleCandidateStats` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1851).
- `class PLSDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1871). Minimal PLS-DA classifier wrapper using one-vs-rest targets.
- `class DistanceBasedDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1905). DBDA — Aoshima & Yata (2014). Bias-corrected distance classifier for HDLSS.
- `class GeometricalQuadraticDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1950). GQDA — Aoshima & Yata (2015). Bias-corrected geometric QDA for HDLSS.
- `class HDRDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1998). High-Dimensional Regularized DA via CDM eigendecomposition.
- `class DWDClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2145). Distance-Weighted Discrimination — generalized mean distance formulation.
- `class SparsePLSDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2302). Sparse PLS-DA with L1-penalized loadings and BER-driven component selection.
- `class ECOCClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2488). Error-Correcting Output Codes wrapper with soft Hamming decoding.
- `class BiasCorrectedLinearSVM(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2603). BC-SVM (linear kernel) — Nakayama, Yata & Aoshima (2017).
- `class RandomProjectionEnsembleClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2667). Random-projection soft-voting ensemble for HDLSS stabilization.
- `class SparseGroupLassoNNClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2773). Sparse Group Lasso Neural Network (SGLNN) — Yang (2020).
- `class RandomFourierFeaturesClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3025). Approximate kernel classifier via Random Fourier Features (RFF) + LR.
- `class NearestSubspaceClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3129). Classify by minimal reconstruction error from per-class principal subspaces.
- `class SpatialMedianDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3245). Robust distance classifier using spatial medians instead of sample means.
- `class CopulaDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3333). Discriminant analysis exploiting Gaussian-copula-style structure.
- `class AblatableCADAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3440). Narrowed, ablatable CADA v1.
- `class TabMClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3602). Lightweight multi-head MLP inspired by TabM.
- `class RealMLPClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3751). Lightweight regularised deep MLP inspired by RealMLP.
- `class CPDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3944). Confusion-Pursuit Discriminant Analysis.
- `class ClassifierBackend(ABC)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4199).
- `STAGE2_SCORERS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4235). Module-level constant exported by the package surface.
- `class NumericClassifierFold` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4281).
- `class SklearnBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4287). Backwards-compatible sklearn classifier search backend.
- `class FLAMLBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L5558). FLAML-powered AutoML backend for the final classifier stage.
- `class OptunaBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L5866). Optuna-powered HPO backend for Stage-2 classifier selection (T-R-211).
- `class ClassifierOracle` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L6521). Compute MNPO classifier oracles and Nash-selection weights.
- `class MNPOClassifierBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L7577). MNPO-hybrid backend: regime gating + oracle selection + per-family HPO.
- `class RankPrototypeClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/rank_prototype.py#L14). Fit class midranks with one pooled-midpoint pseudo-observation.
- `BLEND_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L19). Module-level constant exported by the package surface.
- `class BlendScore` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L25). Integer objectives, all using the same denominator per fit.
- `def fit_blend_score(y, full, selected, *, deletion_groups = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L59). Choose a grid weight from class-aligned out-of-fold predictions.
- `class FittedPairBlend` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L126). The two refits and a weight trained only on out-of-fold predictions.
- `def fit_pair_blend(X, y, *, context, plan, n_features = 500, seed = 0, guard = 'fold')` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L173). Fit on raw numeric features with a Tabnetics scoring split plan.
- `class HodgeRankClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/hodge_rank.py#L52). Learn a binary ranking by comparing each query with fixed training rows.
- `class DiagonalShrinkageClassifier(_ScoreClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/regularized.py#L98). Gaussian diagonal discriminant with equal priors and pooled shrinkage.
- `class RBFKernelRidgeClassifier(_ScoreClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/regularized.py#L151). Class-balanced kernel ridge fit to one-hot target columns.
- `def allocate_candidates(eligible: Sequence[str], limit: int) -> list[str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/selection.py#L49). Visit families round-robin in request order, retaining the first alias.
- `def paired_fold_choice(fold_scores: Mapping[str, Sequence[float]], *, costs: Mapping[str, float] | None = None, margin: float = 0.0) -> tuple[str, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/selection.py#L73). Pick a stable candidate within one paired standard error of the leader.
- `VIEW_RULES` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L14). Module-level constant exported by the package surface.
- `def check_view_options(rule, blend, protect_recall = True)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L17). Reserve equal mixing with the reference for the stable gain comparison.
- `def check_threshold(value, name)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L34).
- `def choose_views(probabilities: Mapping[str, np.ndarray], codes: np.ndarray, fold_ids: np.ndarray, *, costs: Mapping[str, float], rule: str | ComparisonRule, blend: bool | Literal['equal_reference'], min_gain: float, min_disagreement: float, protect_recall: bool = True, source_ids = None, widths = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L115). Choose from complete OOF matrices, using equal class mass for the pooled loss.
- `class ClassifierControl(str, Enum)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/controls.py#L19).
- `def make_classifier_control(method: ClassifierControl | str, *, planes: tuple[tuple[int, int], ...] | None = None, box_radius: Literal['deletion', 'pooled'] | float | tuple[float, ...] = 'deletion', max_iter: int = 20) -> DecisionClassifier` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/controls.py#L43). Construct an unfitted opt-in, leaving the pipeline's candidate list untouched.
- `class BoxPrototypeClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L56). Class prototypes with fixed tolerances or leave-one-source-out radii.
- `class AxisPrototypeClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L138). Class means on declared unoriented coordinate planes.
- `class OffsetMargins` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L183). Minimum class gap over rivals for three offset assumptions.
- `def offset_margins(observations, shift, coefficients, *, intercept: float = 0.0) -> OffsetMargins` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L212). Bound a pair-product contrast on one shared interval.
- `class CorrelationSignClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L261). Signed interactions with common scales and deletion-stable class signs.
- `class VoteBounds` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L389). Pairwise lower margins and unobserved fractions, indexed by row and class pair.
- `class IntervalVoteClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L405). Learn weighted stumps on ordered differences and retain all unknown mass.
- `class SourceVotes` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L511). Original votes, lower envelopes and class-wise deletion witnesses.
- `class SourceVoteClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L520). Kernel votes from class prototypes grouped by training source.
- `class Repair` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L26). Agreement is evaluated on the proposed descent vector after scaling.
- `def repair_direction(main, attempted, *, floor: float = 0.0, max_repair_norm: float = 1.0, min_gradient_norm: float = 1e-12) -> Repair` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L37). Project onto g·d >= floor or return an explicit rejected zero step.
- `def adaptive_repair(main, auxiliary, *, clip_norm: float = 1.0, epsilon: float = 1e-08, floor: float = 0.0, max_repair_norm: float = 1.0) -> Repair` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L81). Clip the sum, apply a first-step adaptive gain, then check agreement.
- `def protected_step(agreements, curvatures, *, limit: float) -> float` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L104). Bound a common descent step under positive quadratic upper models.
- `class PlaneAdam` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L118). Bias-corrected Adam gains shared only on specified, disjoint planes.
- `class ProbeStep` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L167).
- `def symmetric_probe(loss: Callable[[float], float], *, h: float, tolerance: float = 0.001, baseline: float | None = None) -> ProbeStep` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L178). Suggest a bounded quadratic step, check a third point and the true loss.
- `def pair_square_loss(scores, y, *, sources = None, sample_weight = None, within_mass: float | None = 0.5, margin: float = 1.0) -> tuple[float, np.ndarray]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L287). Return a binary squared ranking loss and its gradient w.r.t. scores.
- `class ControlledLinearClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L319). Fit a score-only linear head with an explicit training objective.
- `def transported_gain(gains, *, moved_mass, weights = None) -> float` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L18). Lower bound on mean gain after moving mass *among the observed sources*.
- `def triangle_choice(scores: Mapping[str, object], *, reference: str, max_cycle_fraction: float) -> tuple[str, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L27). Compare three finalists by signed wins on the same training units.
- `def plateau_choice(parameters, losses) -> tuple[int, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L62). Choose a center by the worst neighbor on a symmetric log grid.
- `def outage_gain(gain: float, *, fallback_penalty: float, outage_rate: float) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L90). Stress a qualified fallback with a fixed, nonnegative additional penalty.
- `def switching_gap(loss_a, loss_b, *, gate_cost: float = 0.0) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L103). Training-only headroom for investigating a gate on another split.
- `class ComparisonRule` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L199). A single explicit, training-only decision in JointViewClassifier.
- `def priced_view(losses: Mapping[str, float], costs: Mapping[str, float], *, price: float, maximum_price: float | None = None) -> tuple[str, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L13). Minimize training loss plus price times cost, reporting the lower envelope.
- `def view_interaction(loss, *, radii) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L54). Contrast two classifiers' full-minus-reduced losses with a 2×2 error box.
- `def omission_margin(gains, *, margin: float = 0.0) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L70). Require the cut to beat full input after each single-source omission.
- `class BudgetLottery` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L82). Randomize once per independent serving unit, only where the contract permits.
- `def minimax_budget(loss) -> BudgetLottery` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L93). Fit narrow/wide allocation to two training regimes with opposite preferences.
- `def compensate_channel(retained, dropped, *, coefficient: float) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L104). Absorb one omitted linear term, adjusting a retained slope and the intercept.
- `class BrierShrinkage` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L25). Mix each probability vector with the uniform distribution at one fixed weight.
- `def fit_brier_shrinkage(p, y, *, units = None, max_weight = 0.5, method = 'conservative', fold_ids = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L89). Fit on isolated calibration probabilities and integer class positions.
- `class QuadraticCalibration` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L206). A monotone one-parameter adjustment preserving probabilities zero and one.
- `class PriorOdds` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L234). An externally specified multiplier range under a prior-shift assumption.
- `class ConfusionTransport` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L260). Column-stochastic true-given-predicted map for a fixed class order.
- `class ContextCorrection` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L296). Learn opposite residual corrections for one fixed binary context and bin.
- `class BinCalibration` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L336). Robust Brier-optimal constants in fixed bins with a label error budget.
- `class RankEnvelope` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L22). Sorted endpoints of calibration nonconformity scores. Small scores are included.
- `def ambiguous_quantile(scores, weight_lower, weight_upper, *, query_upper: float, alpha: float) -> float` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L44). Worst weighted threshold over a box, including a query atom at infinity.
- `def tied_set(scores, candidates, *, rank: int, uniforms = None) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L72). Include all ties or use one externally recorded uniform per query.
- `def consensus_sets(masks, *, misses: int) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L91). Select labels whose absence would require at least r producer misses.
- `def replay_interval(center, scale, *, quantile: float, center_error: float, scale_error: float, quantile_error: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L106). Enclose perturbed center ± scale × quantile using all cross terms.
- `def common_action(lower, upper, *, costs)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L11). Action minimizing expected cost at both endpoints, or -1 to defer.
- `def rejection_region(*, false_positive: float, false_negative: float, width: float | None = None, cost: float | None = None) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L31). Return a strictly preferred open rejection interval or None on ties.
- `def allocate_reviews(ordinary_cost, review_cost, *, slots: int) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L57). Select a finite batch with equal slot cost. Costs include review error.
- `def measurement_value(probability, low_difference, high_difference, *, price: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L75). Return expected value and strict purchase decisions for two actions.
- `def switching_actions(advantage, *, timestamps, units, initial: int, threshold: float, maximum_gap: float | None = None) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L95). Hysteresis in observation order. Reset after a gap or change of unit.
- `class RiskPolicy` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py#L25). Predeclared calibration and serving options.
- `class RiskPrediction` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py#L84). An ordinary prediction is returned on fallback. Only abstentions have no label.

## Module details

### `tabnetics.classification.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/__init__.py)

Stage-2 classifier backend surface.

No top-level public symbols are exported directly from this module.

### `tabnetics.classification.backends`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py)

Classifier backend abstraction for Stage-2 final model selection.

- `class ClassifierCandidateAdmissionError(RuntimeError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L145). Raised when an explicit candidate request leaves no constructible model.
- `class SampleWeightRoutingError(ValueError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L158). Raised when requested weights cannot be safely routed to an estimator.
- `class NativeCategoricalStage2Error(RuntimeError)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L162). Fail-closed error for the narrow native categorical Stage-2 adapter.
- `class NativeCategoricalStage2Adapter` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L178). Concrete DataFrame adapter for one admitted native categorical family.
- `def resolve_native_categorical_stage2_adapter(classifier_name: str) -> NativeCategoricalStage2Adapter` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L344). Resolve an actually importable singleton native categorical adapter.
- `def fit_native_categorical_stage2_singleton(*, adapter: NativeCategoricalStage2Adapter, X_train: Any, y_train: Sequence[Any], categorical_columns: Sequence[str], seed: int, fold_view_factory: Callable[[np.ndarray, np.ndarray], tuple[Any, Any, Sequence[str], Mapping[str, Any]]], cv_splits: int = 5, max_train_test_gap: float = 0.0, n_jobs: int = 1) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L394). Cross-validate one explicit native categorical estimator without fallback.
- `def fit_estimator_with_sample_weight(model: BaseEstimator, X: np.ndarray, y: np.ndarray, sample_weight: Optional[Sequence[float]] = None) -> str` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L616). Fit an estimator with an explicit, fail-closed weight route.
- `REGIME_POOLS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L657). Module-level constant exported by the package surface.
- `CLASSIFIER_COMPLEXITY_PRIOR` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L658). Module-level constant exported by the package surface.
- `FLAML_NATIVE_BY_FAMILY` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L763). Module-level constant exported by the package surface.
- `def classify_regime(n_samples: int, n_features: int) -> str` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1284). Classify dataset regime used for classifier-family gating.
- `class OracleCandidateStats` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1851).
- `class PLSDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1871). Minimal PLS-DA classifier wrapper using one-vs-rest targets.
- `class DistanceBasedDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1905). DBDA — Aoshima & Yata (2014). Bias-corrected distance classifier for HDLSS.
- `class GeometricalQuadraticDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1950). GQDA — Aoshima & Yata (2015). Bias-corrected geometric QDA for HDLSS.
- `class HDRDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L1998). High-Dimensional Regularized DA via CDM eigendecomposition.
- `class DWDClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2145). Distance-Weighted Discrimination — generalized mean distance formulation.
- `class SparsePLSDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2302). Sparse PLS-DA with L1-penalized loadings and BER-driven component selection.
- `class ECOCClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2488). Error-Correcting Output Codes wrapper with soft Hamming decoding.
- `class BiasCorrectedLinearSVM(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2603). BC-SVM (linear kernel) — Nakayama, Yata & Aoshima (2017).
- `class RandomProjectionEnsembleClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2667). Random-projection soft-voting ensemble for HDLSS stabilization.
- `class SparseGroupLassoNNClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L2773). Sparse Group Lasso Neural Network (SGLNN) — Yang (2020).
- `class RandomFourierFeaturesClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3025). Approximate kernel classifier via Random Fourier Features (RFF) + LR.
- `class NearestSubspaceClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3129). Classify by minimal reconstruction error from per-class principal subspaces.
- `class SpatialMedianDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3245). Robust distance classifier using spatial medians instead of sample means.
- `class CopulaDiscriminantAnalysis(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3333). Discriminant analysis exploiting Gaussian-copula-style structure.
- `class AblatableCADAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3440). Narrowed, ablatable CADA v1.
- `class TabMClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3602). Lightweight multi-head MLP inspired by TabM.
- `class RealMLPClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3751). Lightweight regularised deep MLP inspired by RealMLP.
- `class CPDAClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L3944). Confusion-Pursuit Discriminant Analysis.
- `class ClassifierBackend(ABC)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4199).
- `STAGE2_SCORERS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4235). Module-level constant exported by the package surface.
- `class NumericClassifierFold` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4281).
- `class SklearnBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L4287). Backwards-compatible sklearn classifier search backend.
- `class FLAMLBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L5558). FLAML-powered AutoML backend for the final classifier stage.
- `class OptunaBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L5866). Optuna-powered HPO backend for Stage-2 classifier selection (T-R-211).
- `class ClassifierOracle` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L6521). Compute MNPO classifier oracles and Nash-selection weights.
- `class MNPOClassifierBackend(ClassifierBackend)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/backends.py#L7577). MNPO-hybrid backend: regime gating + oracle selection + per-family HPO.

### `tabnetics.classification.rank_prototype`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/rank_prototype.py)

Nearest class prototypes on a fixed training empirical rank scale.

- `class RankPrototypeClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/rank_prototype.py#L14). Fit class midranks with one pooled-midpoint pseudo-observation.

### `tabnetics.classification.pair_blend`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py)

Opt-in cross-fitted full and capped views with an integer Brier loss guard.

- `BLEND_PURPOSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L19). Module-level constant exported by the package surface.
- `class BlendScore` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L25). Integer objectives, all using the same denominator per fit.
- `def fit_blend_score(y, full, selected, *, deletion_groups = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L59). Choose a grid weight from class-aligned out-of-fold predictions.
- `class FittedPairBlend` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L126). The two refits and a weight trained only on out-of-fold predictions.
- `def fit_pair_blend(X, y, *, context, plan, n_features = 500, seed = 0, guard = 'fold')` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/pair_blend.py#L173). Fit on raw numeric features with a Tabnetics scoring split plan.

### `tabnetics.classification.hodge_rank`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/hodge_rank.py)

Binary ranking by projecting antisymmetric comparisons onto training anchors.

- `class HodgeRankClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/hodge_rank.py#L52). Learn a binary ranking by comparing each query with fixed training rows.

### `tabnetics.classification.regularized`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/regularized.py)

Small-sample CPU classifiers with explicit, training-only regularization.

- `class DiagonalShrinkageClassifier(_ScoreClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/regularized.py#L98). Gaussian diagonal discriminant with equal priors and pooled shrinkage.
- `class RBFKernelRidgeClassifier(_ScoreClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/regularized.py#L151). Class-balanced kernel ridge fit to one-hot target columns.

### `tabnetics.classification.selection`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/selection.py)

Budget and paired-fold policies for the numeric classifier search.

- `def allocate_candidates(eligible: Sequence[str], limit: int) -> list[str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/selection.py#L49). Visit families round-robin in request order, retaining the first alias.
- `def paired_fold_choice(fold_scores: Mapping[str, Sequence[float]], *, costs: Mapping[str, float] | None = None, margin: float = 0.0) -> tuple[str, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/selection.py#L73). Pick a stable candidate within one paired standard error of the leader.

### `tabnetics.classification.view_selection`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py)

Conservative one- or two-member decisions on aligned training predictions.

- `VIEW_RULES` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L14). Module-level constant exported by the package surface.
- `def check_view_options(rule, blend, protect_recall = True)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L17). Reserve equal mixing with the reference for the stable gain comparison.
- `def check_threshold(value, name)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L34).
- `def choose_views(probabilities: Mapping[str, np.ndarray], codes: np.ndarray, fold_ids: np.ndarray, *, costs: Mapping[str, float], rule: str | ComparisonRule, blend: bool | Literal['equal_reference'], min_gain: float, min_disagreement: float, protect_recall: bool = True, source_ids = None, widths = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_selection.py#L115). Choose from complete OOF matrices, using equal class mass for the pooled loss.

### `tabnetics.classification.controls`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/controls.py)

Explicit factory for decision-only controllers outside the default roster.

- `class ClassifierControl(str, Enum)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/controls.py#L19).
- `def make_classifier_control(method: ClassifierControl | str, *, planes: tuple[tuple[int, int], ...] | None = None, box_radius: Literal['deletion', 'pooled'] | float | tuple[float, ...] = 'deletion', max_iter: int = 20) -> DecisionClassifier` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/controls.py#L43). Construct an unfitted opt-in, leaving the pipeline's candidate list untouched.

### `tabnetics.classification.geometric`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py)

Decision-only geometric estimators for explicitly chosen measurement models.

- `class BoxPrototypeClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L56). Class prototypes with fixed tolerances or leave-one-source-out radii.
- `class AxisPrototypeClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L138). Class means on declared unoriented coordinate planes.
- `class OffsetMargins` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L183). Minimum class gap over rivals for three offset assumptions.
- `def offset_margins(observations, shift, coefficients, *, intercept: float = 0.0) -> OffsetMargins` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L212). Bound a pair-product contrast on one shared interval.
- `class CorrelationSignClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L261). Signed interactions with common scales and deletion-stable class signs.
- `class VoteBounds` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L389). Pairwise lower margins and unobserved fractions, indexed by row and class pair.
- `class IntervalVoteClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L405). Learn weighted stumps on ordered differences and retain all unknown mass.
- `class SourceVotes` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L511). Original votes, lower envelopes and class-wise deletion witnesses.
- `class SourceVoteClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/geometric.py#L520). Kernel votes from class prototypes grouped by training source.

### `tabnetics.classification.optimization`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py)

Training-only direction, step and ranking controls for linear models.

- `class Repair` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L26). Agreement is evaluated on the proposed descent vector after scaling.
- `def repair_direction(main, attempted, *, floor: float = 0.0, max_repair_norm: float = 1.0, min_gradient_norm: float = 1e-12) -> Repair` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L37). Project onto g·d >= floor or return an explicit rejected zero step.
- `def adaptive_repair(main, auxiliary, *, clip_norm: float = 1.0, epsilon: float = 1e-08, floor: float = 0.0, max_repair_norm: float = 1.0) -> Repair` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L81). Clip the sum, apply a first-step adaptive gain, then check agreement.
- `def protected_step(agreements, curvatures, *, limit: float) -> float` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L104). Bound a common descent step under positive quadratic upper models.
- `class PlaneAdam` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L118). Bias-corrected Adam gains shared only on specified, disjoint planes.
- `class ProbeStep` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L167).
- `def symmetric_probe(loss: Callable[[float], float], *, h: float, tolerance: float = 0.001, baseline: float | None = None) -> ProbeStep` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L178). Suggest a bounded quadratic step, check a third point and the true loss.
- `def pair_square_loss(scores, y, *, sources = None, sample_weight = None, within_mass: float | None = 0.5, margin: float = 1.0) -> tuple[float, np.ndarray]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L287). Return a binary squared ranking loss and its gradient w.r.t. scores.
- `class ControlledLinearClassifier(DecisionClassifier)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/optimization.py#L319). Fit a score-only linear head with an explicit training objective.

### `tabnetics.classification.comparison`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py)

Selection rules on aligned, complete training scores and their limitations.

- `def transported_gain(gains, *, moved_mass, weights = None) -> float` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L18). Lower bound on mean gain after moving mass *among the observed sources*.
- `def triangle_choice(scores: Mapping[str, object], *, reference: str, max_cycle_fraction: float) -> tuple[str, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L27). Compare three finalists by signed wins on the same training units.
- `def plateau_choice(parameters, losses) -> tuple[int, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L62). Choose a center by the worst neighbor on a symmetric log grid.
- `def outage_gain(gain: float, *, fallback_penalty: float, outage_rate: float) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L90). Stress a qualified fallback with a fixed, nonnegative additional penalty.
- `def switching_gap(loss_a, loss_b, *, gate_cost: float = 0.0) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L103). Training-only headroom for investigating a gate on another split.
- `class ComparisonRule` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/comparison.py#L199). A single explicit, training-only decision in JointViewClassifier.

### `tabnetics.classification.view_budget`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py)

Opt-in feature-budget rules for matched training views.

- `def priced_view(losses: Mapping[str, float], costs: Mapping[str, float], *, price: float, maximum_price: float | None = None) -> tuple[str, dict]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L13). Minimize training loss plus price times cost, reporting the lower envelope.
- `def view_interaction(loss, *, radii) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L54). Contrast two classifiers' full-minus-reduced losses with a 2×2 error box.
- `def omission_margin(gains, *, margin: float = 0.0) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L70). Require the cut to beat full input after each single-source omission.
- `class BudgetLottery` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L82). Randomize once per independent serving unit, only where the contract permits.
- `def minimax_budget(loss) -> BudgetLottery` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L93). Fit narrow/wide allocation to two training regimes with opposite preferences.
- `def compensate_channel(retained, dropped, *, coefficient: float) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/view_budget.py#L104). Absorb one omitted linear term, adjusting a retained slope and the intercept.

### `tabnetics.classification.calibration`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py)

Calibration maps on held-out or cross-fitted predictions.

- `class BrierShrinkage` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L25). Mix each probability vector with the uniform distribution at one fixed weight.
- `def fit_brier_shrinkage(p, y, *, units = None, max_weight = 0.5, method = 'conservative', fold_ids = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L89). Fit on isolated calibration probabilities and integer class positions.
- `class QuadraticCalibration` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L206). A monotone one-parameter adjustment preserving probabilities zero and one.
- `class PriorOdds` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L234). An externally specified multiplier range under a prior-shift assumption.
- `class ConfusionTransport` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L260). Column-stochastic true-given-predicted map for a fixed class order.
- `class ContextCorrection` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L296). Learn opposite residual corrections for one fixed binary context and bin.
- `class BinCalibration` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/calibration.py#L336). Robust Brier-optimal constants in fixed bins with a label error budget.

### `tabnetics.classification.uncertainty`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py)

Opt-in rank, consensus and replay bounds on frozen prediction scores.

- `class RankEnvelope` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L22). Sorted endpoints of calibration nonconformity scores. Small scores are included.
- `def ambiguous_quantile(scores, weight_lower, weight_upper, *, query_upper: float, alpha: float) -> float` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L44). Worst weighted threshold over a box, including a query atom at infinity.
- `def tied_set(scores, candidates, *, rank: int, uniforms = None) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L72). Include all ties or use one externally recorded uniform per query.
- `def consensus_sets(masks, *, misses: int) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L91). Select labels whose absence would require at least r producer misses.
- `def replay_interval(center, scale, *, quantile: float, center_error: float, scale_error: float, quantile_error: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/uncertainty.py#L106). Enclose perturbed center ± scale × quantile using all cross terms.

### `tabnetics.classification.actions`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py)

Explicit decision costs, review budgets and ordered binary actions.

- `def common_action(lower, upper, *, costs)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L11). Action minimizing expected cost at both endpoints, or -1 to defer.
- `def rejection_region(*, false_positive: float, false_negative: float, width: float | None = None, cost: float | None = None) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L31). Return a strictly preferred open rejection interval or None on ties.
- `def allocate_reviews(ordinary_cost, review_cost, *, slots: int) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L57). Select a finite batch with equal slot cost. Costs include review error.
- `def measurement_value(probability, low_difference, high_difference, *, price: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L75). Return expected value and strict purchase decisions for two actions.
- `def switching_actions(advantage, *, timestamps, units, initial: int, threshold: float, maximum_gap: float | None = None) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/actions.py#L95). Hysteresis in observation order. Reset after a gap or change of unit.

### `tabnetics.classification.risk_policy`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py)

Fit and apply conditional policies to probabilities from a frozen scorer.

- `class RiskPolicy` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py#L25). Predeclared calibration and serving options.
- `class RiskPrediction` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/classification/risk_policy.py#L84). An ordinary prediction is returned on fallback. Only abstentions have no label.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
