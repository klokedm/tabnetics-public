"""Public configuration, fitted-state codecs and orchestration of the DF+FS pipeline.

The stage modules own per-stage behavior. Training-only refitting and held-out
evaluation use separate paths with shared numeric transforms and selectors.
The three config classes, estimator hooks and fitted runtime types remain here
for compatibility with saved models and the benchmark provenance contract.
"""

from __future__ import annotations

import base64
import copy
import datetime as _dt
import logging
import math
import pickle
import warnings
import zlib
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from tabnetics.core.runtime import (
    configure_runtime_environment,
    has_nvidia_gpu,
    resolve_sklearn_n_jobs,
    sklearn_n_jobs_scope,
)

configure_runtime_environment()
_HAS_NVIDIA_GPU = has_nvidia_gpu()

import numpy as np
import scipy.stats as sps
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from tabnetics.classification.backends import (
    STAGE2_SCORERS,
    ClassifierBackend as ClassifierBackend,
    FLAMLBackend as FLAMLBackend,
    MNPOClassifierBackend as MNPOClassifierBackend,
    NumericClassifierFold,
    OptunaBackend as OptunaBackend,
    SklearnBackend as SklearnBackend,
    fit_estimator_with_sample_weight,
)
from tabnetics.classification.conformance import FittedClassifierDescriptor
from tabnetics.datasets.schema import (
    DatasetSchema,
    SchemaContractError,
    infer_dataset_schema,
)
from tabnetics.distribution.selector import UnifiedDistributionSelectorV6
from tabnetics.feature_selection import FeatureSelector as _CANONICAL_FEATURE_SELECTOR
from tabnetics.feature_selection.prefilter import apply_batch_correction_model

from .balancing import TrainingBalanceConfig
from .grouped_identity import (
    GroupedIdentity,
    checked_indices,
    grouped_options,
    validate_grouped_input,
    validate_grouped_runtime,
)
from .numeric_stage_graph import fit_numeric_candidate_suffix
from .numeric_stages import (
    BaseScaleStage,
    MedianStage,
    replay_folding,
    replay_stage2_ratios,
)
from .preprocessing import (
    FoldLocalPreprocessor,
    guarded_sparse_to_dense,
    is_sparse_input,
)
from .resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResamplingPolicy,
    ResolvedSplitPlan,
    coerce_sample_weights,
    ensure_fit_resampling_context,
    typed_scalar_key,
)
from .stages.audit import _POSITIVE_ONLY_FAMILIES as _POSITIVE_ONLY_FAMILIES
from .stages.audit import _UNIT_INTERVAL_ONLY_FAMILIES as _UNIT_INTERVAL_ONLY_FAMILIES
from .stages.audit import DataAuditReport, SupportProfile
from .stages.classification import ClassificationStage
from .stages.distribution import DistributionStage
from .stages.evaluation import evaluate_partition
from .stages.fitting import (
    DistributionFitSummary,
    FamilySelection,
    _gaussian_expected_abs,
    decompose_gaussian_ensemble,
)
from .stages.inputs import InputPreparation
from .stages.inputs import (
    _NativeCategoricalStage2Context as _NativeCategoricalStage2Context,
)
from .stages.metrics import ClassifierMetrics
from .stages.native import NativeClassification
from .stages.options import _SPARSE_SCREENING_MODE_ALIAS as _SPARSE_SCREENING_MODE_ALIAS
from .stages.options import _SPARSE_SCREENING_MODE_VALID as _SPARSE_SCREENING_MODE_VALID
from .stages.options import (
    _canonicalize_sparse_screening_mode,
)
from .stages.pairing import NestedPairingEvaluationError as NestedPairingEvaluationError
from .stages.pairing import _NestedPairingFoldCapture, _NestedPairingRawContext
from .stages.reporting import (
    ArtifactReporting,
    _batch_resampling_metadata,
    _dist_summary_to_dict,
    _json_safe,
)
from .stages.representation import RepresentationStage
from .stages.routing import RoutingStage
from .stages.selection import (
    IncompleteFeatureSelectionError as IncompleteFeatureSelectionError,
)
from .stages.selection import SelectionStage
from .stages.splits import SplitPreparation, sample_fs_indices
from .stages.training import fit_training_rows

try:
    from xgboost import XGBClassifier as _XGBClassifier
except Exception:
    _XGBClassifier = None


def _load_feature_selector_cls(
    _sealed_feature_selector: type = _CANONICAL_FEATURE_SELECTOR,
):
    """Return the import-time selector reference used by benchmark execution."""

    return _sealed_feature_selector


# Set up logger for this module (T-AUDIT-001-FIX-004)
logger = logging.getLogger(__name__)

_DEPRECATED_TOGGLE_WARNED: Set[str] = set()
__tabnetics_execution_isolated_state__ = {
    "_HAS_NVIDIA_GPU": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}
__tabnetics_execution_ephemeral_globals__ = ("_DEPRECATED_TOGGLE_WARNED",)


def _warn_deprecated_toggle_once(key: str, message: str) -> None:
    if key in _DEPRECATED_TOGGLE_WARNED:
        return
    _DEPRECATED_TOGGLE_WARNED.add(str(key))
    warnings.warn(message, DeprecationWarning)


def _warn_deprecated_df_fastpath_config(config: Any) -> None:
    """Emit one-time warnings for legacy no-op DF fast-path toggles."""
    if bool(getattr(config, "df_fastpath_enabled", False)):
        _warn_deprecated_toggle_once(
            "df_fastpath_enabled",
            "DFFSConfig.df_fastpath_enabled is deprecated and ignored; the DF fast-path was removed.",
        )
    if str(getattr(config, "df_fastpath_trigger", "small_n_or_low_unique") or "small_n_or_low_unique") != "small_n_or_low_unique":
        _warn_deprecated_toggle_once(
            "df_fastpath_trigger",
            "DFFSConfig.df_fastpath_trigger is deprecated and ignored; the DF fast-path was removed.",
        )
    if int(getattr(config, "df_fastpath_small_n_threshold", 250) or 250) != 250:
        _warn_deprecated_toggle_once(
            "df_fastpath_small_n_threshold",
            "DFFSConfig.df_fastpath_small_n_threshold is deprecated and ignored; the DF fast-path was removed.",
        )
    if float(getattr(config, "df_fastpath_unique_ratio_threshold", 0.05) or 0.05) != 0.05:
        _warn_deprecated_toggle_once(
            "df_fastpath_unique_ratio_threshold",
            "DFFSConfig.df_fastpath_unique_ratio_threshold is deprecated and ignored; the DF fast-path was removed.",
        )
    if int(getattr(config, "df_fastpath_n_unique_threshold", 12) or 12) != 12:
        _warn_deprecated_toggle_once(
            "df_fastpath_n_unique_threshold",
            "DFFSConfig.df_fastpath_n_unique_threshold is deprecated and ignored; the DF fast-path was removed.",
        )


class _IdentityFeatureSelector:
    """Minimal selector used by low p/n FS-bypass mode."""

    def __init__(self, n_features: int):
        n = int(max(0, n_features))
        self._selected = np.arange(n, dtype=int)
        self.mnpo_diagnostics_ = {}

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)

    def get_selected_features_indices(self) -> np.ndarray:
        return np.asarray(self._selected, dtype=int)


class _FixedIndexFeatureSelector:
    """Replay a finalized feature set while retaining selector diagnostics."""

    def __init__(self, selected_indices: Sequence[int], base_selector: Optional[Any] = None):
        if getattr(base_selector, "_fit_correlation_mode", None) == "grouped":
            checked_indices(selected_indices, len(base_selector._grouped_input_feature_ids_), name="cap")
        self._selected = np.asarray(list(selected_indices), dtype=int).ravel()
        self.base_selector = base_selector
        self.mnpo_diagnostics_ = dict(getattr(base_selector, "mnpo_diagnostics_", {}) or {})

    def transform(self, X: np.ndarray, *, feature_ids=None) -> np.ndarray:
        base = self.base_selector
        if base is not None and (
            getattr(base, "correlation_mode", "legacy") == "grouped"
            or getattr(base, "_fit_correlation_mode", None) == "grouped"
        ):
            base.transform(X, feature_ids=feature_ids)
            frame = validate_grouped_input(X, feature_ids, allow_missing=False)
            fitted_ids = base._grouped_input_feature_ids_
            indices = checked_indices(self._selected, len(fitted_ids), name="cap")
            if not set(indices).issubset(base.get_selected_features_indices()):
                raise ValueError("grouped_cap_not_subset_of_fitted_selection")
            return frame.loc[:, [fitted_ids[i] for i in indices]].to_numpy()
        return np.asarray(X, dtype=float)[:, self._selected]

    def get_selected_features_indices(self) -> np.ndarray:
        return np.asarray(self._selected).copy()


@dataclass
class DistributionFitterConfig:
    robust_mode: bool = True
    use_adaptive_strategy: bool = True
    use_lrt: bool = True
    use_cv: bool = False
    compute_budget: str = "standard"  # fast | standard | thorough
    use_support_filtering: bool = True
    rejection_gate: bool = True
    rejection_p_threshold: float = 0.01
    confidence_margin: float = 0.05
    # Candidate-family library selection (opt-in to preserve baseline behavior).
    family_set: str = "v6"  # v6 | extended | flex
    # Diagnostics / additional GOF metrics.
    # Val-10 Promotion (Review 12): both profiles used these; promoted to default.
    compute_ad: bool = True
    ad_bootstrap_samples: int = 0
    compute_qq_pp: bool = True
    compute_dip: bool = True
    dip_hist_bins: int = 40
    # Advanced DF: interval likelihood for heaped/rounded features.
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    interval_likelihood: bool = True
    interval_delta_override: float = 0.0
    # Optional prescreen: limit fitted candidate count using L-moment ratios.
    # Val-10 Promotion (Review 12): both profiles used this with max_candidates=12; promoted to default.
    use_lmoment_prescreen: bool = True
    lmoment_prescreen_max_candidates: int = 12
    # Opt-in tiny/heaped-data guard: skip scipy families with shape params
    # unless there are enough distinct values to identify them.
    flex_family_distinct_gate_enabled: bool = False
    flex_family_min_distinct: int = 15
    # Opt-in simple-score retention: a >=3-param selected family must beat the
    # best simple family by more than this V6 simple_score margin.
    flex_family_retention_margin: float = 0.0
    # Estimator (opt-in): default preserves MLE baseline.
    estimator: str = "mle"  # mle | mps
    mps_maxiter: int = 250
    mps_tol: float = 1e-6
    # Proper scoring rule diagnostics.
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    compute_crps: bool = True
    crps_mc_samples: int = 96
    crps_data_subsample: int = 256
    # Diagnostics: decompose CRPS-based uncertainty into aleatoric vs epistemic
    # components using the Gaussian-ensemble surrogate from arXiv:2509.26610.
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    compute_crps_uq_decomposition: bool = True
    # MNPO: TriTrust weighting (enabled by default when criterion=mnpo_oracle; still opt-in overall).
    mnpo_use_tritrust: bool = True
    # MNPO: include CRPS as an additional oracle when criterion=mnpo_oracle (opt-in).
    mnpo_include_crps: bool = False
    # MNPO: include a cheap prequential/holdout predictive oracle (opt-in).
    mnpo_include_preq: bool = False
    # MNPO: additional oracle extensions (all opt-in; defaults preserve baseline behavior).
    mnpo_use_tail_risk_oracle: bool = False
    mnpo_tail_risk_alpha: float = 0.33
    mnpo_use_qre_smoothing: bool = False
    mnpo_qre_temperature_gamma: float = 1.0
    mnpo_use_oracle_redundancy_penalty: bool = False
    mnpo_compute_tremble_sensitivity: bool = False
    preq_holdout_fraction: float = 0.20
    preq_min_train: int = 20
    preq_max_test_points: int = 128
    random_state: Optional[int] = None
    n_jobs: int = 1


@dataclass
class ClassificationConfig:
    """Stage-2 classifier backend configuration."""

    selection_mode: str = "legacy"  # legacy | mnpo_hybrid | tune_first
    backend: str = "sklearn"  # sklearn | flaml | optuna
    flaml_time_budget: int = 60
    optuna_time_budget: int = 120
    optuna_n_trials: int = 25
    flaml_estimator_list: Tuple[str, ...] = ("lgbm", "xgboost", "rf", "extra_tree", "lrl2")
    flaml_metric: str = "macro_f1"
    # Val-11 Promotion (Profile D): expanded 8-model candidate set with runtime cap.
    model_candidates: Tuple[str, ...] = (
        "lr", "svm_rbf", "svm_linear", "dlda", "knn", "rf", "nb", "elastic_net_lr",
    )
    exclude_model_candidates: Tuple[str, ...] = tuple()
    regime_candidate_exclusions: Tuple[str, ...] = tuple()
    oracle_complexity_prior_overrides: Tuple[str, ...] = tuple()
    include_elastic_net_model: bool = True
    include_rf_model: bool = True
    include_knn_model: bool = True
    include_svm_linear_model: bool = True
    include_dlda_model: bool = True
    include_nsc_model: bool = False
    include_pls_da_model: bool = False
    include_gpc_model: bool = False
    include_nb_model: bool = True
    include_vote_ensemble_model: bool = False
    include_rp_ensemble_model: bool = False
    include_dbda_model: bool = False
    include_gqda_model: bool = False
    include_bc_svm_linear_model: bool = False
    include_sglnn_model: bool = False
    include_xgb_model: bool = False
    include_lgbm_model: bool = False
    include_extra_tree_model: bool = False
    include_catboost_model: bool = False
    include_tabpfn_model: bool = False
    # T-DATA-NATIVE-STAGE2-01: narrow, explicitly requested native categorical
    # route.  The default remains the numeric Stage-2 path.
    native_categorical_stage2_enabled: bool = False
    native_categorical_stage2_estimator: str = ""
    use_hybrid_score: bool = False
    hybrid_balanced_weight: float = 0.6
    hybrid_macro_f1_weight: float = 0.4
    # Val-11 Promotion (Profile D): runtime containment + explicit 8-candidate cap.
    runtime_containment_enabled: bool = True
    runtime_max_candidates: int = 8
    runtime_high_p_over_n_threshold: float = 40.0
    runtime_high_class_threshold: int = 6
    runtime_min_class_count_threshold: int = 12
    enable_svc_probability: bool = False
    # T-R-246: train-test gap overfitting guard for tree-based models.
    # Val-11 Promotion (Profile D): enabled with threshold 0.15.
    stage2_max_train_test_gap: float = 0.15
    stage2_tree_complexity_penalty_enabled: bool = True
    stage2_tree_complexity_penalty_strength: float = 0.1
    lr_max_iter: int = 10000
    # T-R-206: safety guards.
    min_n_for_automl: int = 50
    min_n_per_class_for_cv: int = 5
    min_n_per_class_for_automl: int = 10
    max_p_over_n_for_automl: int = 200
    # MNPO hybrid classifier-oracle controls (used when selection_mode=mnpo_hybrid).
    oracle_k: int = 1
    oracle_weighting_mode: str = "tritrust"  # tritrust | uniform | shapley | banzhaf
    oracle_include_robustness: bool = True
    oracle_include_complexity: bool = True
    oracle_include_calibration: bool = True
    oracle_include_worst_class_recall: bool = True
    oracle_include_james_stein: bool = True
    oracle_complexity_shrinkage: bool = False
    oracle_include_cvar: bool = False
    oracle_cvar_alpha: float = 0.33
    oracle_use_dynamic_complexity: bool = False
    oracle_portfolio_diversity: bool = False
    oracle_portfolio_overlap_threshold: float = 0.75
    oracle_portfolio_corr_threshold: float = 0.85
    oracle_enable_hoeffding_racing: bool = True
    oracle_hoeffding_delta: float = 0.10
    oracle_enable_bbc: bool = True
    oracle_bbc_bootstrap_rounds: int = 200
    oracle_bbc_ci_level: float = 0.90
    oracle_enable_ensemble: bool = False
    oracle_multiclass_ensemble_threshold: int = 4  # auto-enable ensemble for K >= this
    oracle_ensemble_voting_mode: str = "hard"  # hard | soft (B2: soft voting with Nash weights)
    oracle_greedy_ensemble: bool = False  # B1: Caruana-style greedy forward selection with replacement
    oracle_greedy_ensemble_rounds: int = 10  # B1: max rounds for greedy forward selection
    oracle_candidate_pruning: bool = False  # B3: pre-game Banzhaf pruning of negative-contribution candidates
    oracle_candidate_pruning_threshold: float = 0.0  # B3: prune candidates with Banzhaf value <= this
    oracle_incumbent_early_stopping: bool = False  # B8: incumbent-relative Hoeffding racing
    oracle_behavior_profile: str = "current"  # current | val18_compat
    oracle_use_per_family_flaml: bool = True
    # T-R-380: opt-in post-hoc probability calibration stage.
    posthoc_calibration_enabled: bool = False
    posthoc_calibration_method: str = "sigmoid"  # sigmoid | isotonic
    posthoc_calibration_fraction: float = 0.20
    posthoc_calibration_min_calibration: int = 20
    posthoc_calibration_refinement_stopping: bool = True
    # T-CS-030: post-FS ratio augmentation at Stage-2 classifier training.
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    stage2_ratio_augmentation_enabled: bool = True
    stage2_ratio_max_features: int = 16
    stage2_ratio_selection_method: str = "correlation"  # correlation | ktsp
    stage2_ratio_epsilon: float = 1e-6
    # T-R-214: split-conformal prediction-set diagnostics.
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    conformal_enabled: bool = True
    conformal_alpha: float = 0.10
    conformal_calibration_fraction: float = 0.25
    conformal_min_calibration: int = 20
    conformal_output_sets: bool = False
    # VAL12_Suggestions §2.3: conformal method selection (split, aps, raps, cross).
    conformal_method: str = "split"
    n_jobs: int = 1

    # Ordinary sklearn Stage-2 model selection objective. Gap guards always use BA.
    stage2_scoring: str = "balanced_accuracy"
    # Classifier CV uses the outer-training representation by default. Fold-local CV refits it per split.
    stage2_representation_scope: str = "conditional"
    stage2_allocation: str = "legacy"
    stage2_selection_rule: str = "mean"
    stage2_paired_margin: float = 0.0

    def __post_init__(self) -> None:
        self.n_jobs = resolve_sklearn_n_jobs(getattr(self, "n_jobs", 1))
        selection_mode = str(self.selection_mode or "legacy").strip().lower()
        if selection_mode not in {"legacy", "mnpo_hybrid", "tune_first"}:
            raise ValueError("classification.selection_mode must be one of: legacy, mnpo_hybrid, tune_first")
        self.selection_mode = selection_mode
        mode = str(self.backend or "sklearn").strip().lower()
        if mode not in {"sklearn", "flaml", "optuna"}:
            raise ValueError("classification.backend must be one of: sklearn, flaml, optuna")
        self.backend = mode
        if self.stage2_allocation not in {"legacy", "eligible"}:
            raise ValueError("stage2_allocation must be legacy or eligible")
        if self.stage2_selection_rule not in {"mean", "paired"}:
            raise ValueError("stage2_selection_rule must be mean or paired")
        if not np.isfinite(self.stage2_paired_margin) or self.stage2_paired_margin < 0:
            raise ValueError("stage2_paired_margin must be finite and nonnegative")
        if self.stage2_paired_margin and self.stage2_selection_rule != "paired":
            raise ValueError("stage2_paired_margin requires paired selection")
        if self.stage2_allocation == "eligible" or self.stage2_selection_rule == "paired":
            if self.backend != "sklearn" or self.selection_mode != "legacy" or self.native_categorical_stage2_enabled:
                raise ValueError("Eligible allocation and paired selection require ordinary numeric sklearn CV")
        if self.stage2_representation_scope not in {"conditional", "fold_local"}:
            raise ValueError("stage2_representation_scope must be conditional or fold_local")
        if self.stage2_representation_scope == "fold_local" and (
            self.backend != "sklearn" or self.selection_mode != "legacy" or self.native_categorical_stage2_enabled
        ):
            raise ValueError("Fold-local classifier selection requires the ordinary numeric sklearn backend.")
        self.stage2_scoring = str(self.stage2_scoring).strip().lower()
        if self.stage2_scoring not in STAGE2_SCORERS:
            raise ValueError(f"classification.stage2_scoring must be one of {STAGE2_SCORERS}")
        if self.stage2_scoring != "balanced_accuracy" and (
            self.backend != "sklearn" or self.selection_mode != "legacy"
            or self.native_categorical_stage2_enabled or self.use_hybrid_score
        ):
            raise ValueError("Probability-based stage2_scoring requires ordinary sklearn selection "
                             "with BA/macro-F1 hybrid scoring disabled.")
        self.flaml_time_budget = int(max(1, self.flaml_time_budget))
        self.optuna_time_budget = int(max(1, self.optuna_time_budget))
        self.optuna_n_trials = int(max(1, self.optuna_n_trials))
        self.flaml_estimator_list = tuple(str(e).strip() for e in self.flaml_estimator_list if str(e).strip())
        self.flaml_metric = str(self.flaml_metric or "macro_f1").strip().lower()
        self.model_candidates = tuple(str(c).strip() for c in self.model_candidates if str(c).strip())
        self.native_categorical_stage2_enabled = bool(
            getattr(self, "native_categorical_stage2_enabled", False)
        )
        self.native_categorical_stage2_estimator = str(
            getattr(self, "native_categorical_stage2_estimator", "") or ""
        ).strip()
        self.exclude_model_candidates = tuple(
            str(c).strip() for c in getattr(self, "exclude_model_candidates", tuple()) if str(c).strip()
        )
        self.regime_candidate_exclusions = tuple(
            str(c).strip() for c in getattr(self, "regime_candidate_exclusions", tuple()) if str(c).strip()
        )
        self.oracle_complexity_prior_overrides = tuple(
            str(c).strip()
            for c in getattr(self, "oracle_complexity_prior_overrides", tuple())
            if str(c).strip()
        )
        self.hybrid_balanced_weight = float(max(0.0, self.hybrid_balanced_weight))
        self.hybrid_macro_f1_weight = float(max(0.0, self.hybrid_macro_f1_weight))
        self.runtime_max_candidates = int(max(0, self.runtime_max_candidates))
        self.runtime_high_p_over_n_threshold = float(max(0.0, self.runtime_high_p_over_n_threshold))
        self.runtime_high_class_threshold = int(max(2, self.runtime_high_class_threshold))
        self.runtime_min_class_count_threshold = int(max(1, self.runtime_min_class_count_threshold))
        self.lr_max_iter = int(max(500, self.lr_max_iter))
        self.min_n_for_automl = int(max(2, self.min_n_for_automl))
        self.min_n_per_class_for_cv = int(max(2, self.min_n_per_class_for_cv))
        self.min_n_per_class_for_automl = int(max(2, self.min_n_per_class_for_automl))
        self.max_p_over_n_for_automl = int(max(1, self.max_p_over_n_for_automl))
        self.oracle_k = int(max(1, self.oracle_k))
        oracle_mode = str(self.oracle_weighting_mode or "tritrust").strip().lower()
        if oracle_mode not in {"tritrust", "uniform", "shapley", "banzhaf"}:
            oracle_mode = "tritrust"
        self.oracle_weighting_mode = oracle_mode
        oracle_behavior_profile = str(self.oracle_behavior_profile or "current").strip().lower()
        if oracle_behavior_profile not in {"current", "val18_compat"}:
            oracle_behavior_profile = "current"
        self.oracle_behavior_profile = oracle_behavior_profile
        method = str(self.posthoc_calibration_method or "sigmoid").strip().lower()
        if method not in {"sigmoid", "isotonic"}:
            method = "sigmoid"
        self.posthoc_calibration_method = method
        self.posthoc_calibration_fraction = float(
            np.clip(float(self.posthoc_calibration_fraction), 0.05, 0.50)
        )
        self.posthoc_calibration_min_calibration = int(
            max(2, int(self.posthoc_calibration_min_calibration))
        )
        self.posthoc_calibration_refinement_stopping = bool(
            self.posthoc_calibration_refinement_stopping
        )
        self.oracle_cvar_alpha = float(np.clip(self.oracle_cvar_alpha, 1e-3, 0.95))
        self.oracle_hoeffding_delta = float(np.clip(self.oracle_hoeffding_delta, 1e-6, 0.99))
        self.oracle_bbc_bootstrap_rounds = int(max(0, self.oracle_bbc_bootstrap_rounds))
        self.oracle_bbc_ci_level = float(np.clip(self.oracle_bbc_ci_level, 0.50, 0.999))
        self.oracle_multiclass_ensemble_threshold = int(max(0, self.oracle_multiclass_ensemble_threshold))
        ensemble_voting_mode = str(getattr(self, "oracle_ensemble_voting_mode", "hard") or "hard").strip().lower()
        if ensemble_voting_mode not in {"hard", "soft"}:
            ensemble_voting_mode = "hard"
        self.oracle_ensemble_voting_mode = ensemble_voting_mode
        self.oracle_greedy_ensemble_rounds = int(max(1, getattr(self, "oracle_greedy_ensemble_rounds", 10) or 10))
        self.oracle_candidate_pruning_threshold = float(
            getattr(self, "oracle_candidate_pruning_threshold", 0.0) or 0.0
        )
        self.oracle_portfolio_overlap_threshold = float(
            np.clip(self.oracle_portfolio_overlap_threshold, 0.0, 1.0)
        )
        self.oracle_portfolio_corr_threshold = float(
            np.clip(self.oracle_portfolio_corr_threshold, 0.0, 1.0)
        )
        self.stage2_ratio_max_features = int(max(0, self.stage2_ratio_max_features))
        stage2_ratio_method = str(self.stage2_ratio_selection_method or "correlation").strip().lower()
        if stage2_ratio_method not in {"correlation", "ktsp"}:
            stage2_ratio_method = "correlation"
        self.stage2_ratio_selection_method = stage2_ratio_method
        self.stage2_ratio_epsilon = float(max(1e-12, self.stage2_ratio_epsilon))
        self.conformal_alpha = float(np.clip(self.conformal_alpha, 1e-4, 0.49))
        self.conformal_calibration_fraction = float(np.clip(self.conformal_calibration_fraction, 0.05, 0.95))
        self.conformal_min_calibration = int(max(2, self.conformal_min_calibration))
        conformal_method = str(getattr(self, "conformal_method", "split") or "split").strip().lower()
        if conformal_method not in {"split", "aps", "raps", "cross"}:
            conformal_method = "split"
        self.conformal_method = str(conformal_method)


@dataclass
class DFFSConfig:
    random_seed: int = 42
    test_size: float = 0.20
    # Optional: Cap training set size to enforce HDLSS conditions on large datasets.
    # If set, this overrides test_size (effectively maximizing test_size).
    max_train_samples: Optional[int] = None
    fs_fraction: float = 0.40
    n_final_features: int = 50
    n_jobs: int = 1

    # T-CORE-BALANCE-01: opt-in training-fold balancing.  This state is never
    # replayed at inference and the default preserves the existing fit path.
    training_balance: TrainingBalanceConfig = field(
        default_factory=TrainingBalanceConfig
    )

    # T-DATA-TYPED-01: opt-in typed input boundary.  Legacy dense numeric
    # ndarrays retain the historical direct coercion path while this is false.
    typed_input_enabled: bool = False
    typed_text_encoding: str = "tfidf_hash"  # tfidf_hash | length_hash | drop
    typed_text_hash_buckets: int = 16  # TF-IDF hash buckets
    typed_sparse_dense_max_elements: int = 2_000_000

    # RP-1: Ratio / log-ratio feature construction (opt-in).
    #
    # When enabled, append up to `max_ratio_features` new log-ratio columns
    # computed from pre-screened feature pairs using a cheap supervised signal
    # (k-TSP-style reversal gap or correlation heuristics).
    #
    # Disabled by default to preserve baseline behavior.
    enable_ratio_features: bool = False
    ratio_pool_size: int = 80
    ratio_selection_method: str = "ktsp"  # ktsp | correlation
    ratio_max_pairs: int = 12000
    max_ratio_features: int = 30
    ratio_epsilon: float = 1e-6
    ratio_include_originals: bool = True
    ratio_abs_value: bool = False
    ratio_require_positive: bool = True

    # Distribution fitting controls
    dist_config: DistributionFitterConfig = field(default_factory=DistributionFitterConfig)
    dist_criterion: str = "simple"
    apply_cdf_transform: bool = True
    df_stage_position: str = "after_fs"  # before_fs | after_fs
    # Deprecated (T-DS2): legacy DF fast-path controls are retained as no-op
    # compatibility fields so old configs/CLI flags do not crash.
    # The heuristic path has been fully removed.
    df_fastpath_enabled: bool = False
    df_fastpath_trigger: str = "small_n_or_low_unique"  # small_n | low_unique | small_n_or_low_unique | small_n_and_low_unique
    df_fastpath_small_n_threshold: int = 250
    df_fastpath_unique_ratio_threshold: float = 0.05
    df_fastpath_n_unique_threshold: int = 12
    cdf_reliability_gate: bool = True
    cdf_min_gof_p: float = 0.005
    cdf_max_confidence_set: int = 8
    cdf_skip_heaped_features: bool = False
    cdf_block_gating_cv: bool = False
    cdf_block_gating_n_blocks: int = 4
    cdf_block_gating_min_block_size: int = 8
    cdf_block_gating_cv_splits: int = 2
    cdf_block_gating_max_blocks: int = 6
    cdf_block_gating_time_budget_sec: float = 12.0
    cdf_block_gating_min_improvement: float = 0.0
    max_dist_features: Optional[int] = 256
    low_gof_downweighting: bool = True
    low_gof_threshold: float = 0.01
    low_gof_weight: float = 0.50
    multimodal_fallback: str = "gmm"  # none | gmm | rank_transform

    # Additional reliability signal from distribution stability
    use_distribution_stability_weight: bool = False
    stability_bootstrap: int = 3


    # Feature prefilter inspired by stability/rank integration literature
    use_rank_prefilter: bool = True
    rank_prefilter_method: str = field(default="mi_f_svm", kw_only=True)
    prefilter_top_k: Optional[int] = 600
    prefilter_adaptive_top_k: bool = False
    prefilter_adaptive_top_k_scaling: float = 0.5
    # T-003: Configurable MI/F-test blend weights for Tier 1 prefilter scoring.
    # Defaults reproduce the historical hard-coded 60/40 blend.
    prefilter_mi_weight: float = 0.60
    prefilter_f_weight: float = 0.40
    # T-R-127: optional multi-strategy prefilter union.
    # Val-11 Promotion (Profile D): multi-strategy prefilter enabled by default.
    prefilter_union_enabled: bool = True
    # Val-13 Promotion (T-R-265): added bh_fdr strategy to prefilter union.
    prefilter_strategies: Tuple[str, ...] = ("mi_ftest_blend", "rf_importance", "wsnr", "bh_fdr")
    prefilter_nondefault_budget_fraction: float = 0.10
    # T-R-265: BH-adjusted FDR prefilter toggle (controls whether bh_fdr is in strategies).
    prefilter_bh_ttest_enabled: bool = True
    prefilter_bh_ttest_alpha: float = 0.05
    # T-R-272: variance floor — remove near-constant features before main FS.
    prefilter_variance_floor_enabled: bool = True
    prefilter_variance_floor_threshold: float = 1e-6
    prefilter_variance_floor_mode_freq: float = 0.99
    # T-R-172: binary WSNR prefilter strategy (union strategy).
    # Val-11 Promotion (Profile D): WSNR enabled by default.
    prefilter_wsnr_enabled: bool = True
    prefilter_data_domain: str = "auto"  # auto | rnaseq | generic
    prefilter_rnaseq_transform_enabled: bool = True
    prefilter_rnaseq_transform_force: bool = False
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    prefilter_rnaseq_nb_lrt_enabled: bool = True
    prefilter_rnaseq_nb_lrt_alpha: float = 0.10
    # T-R-145/T-R-149: optional train-fold-only batch correction (opt-in).
    batch_correction: str = "none"  # none | combat | combat_seq | cdf_center | center_scale
    batch_correction_combat_prior_strength: float = 8.0
    batch_correction_cdf_n_quantiles: int = 33
    batch_correction_cdf_clip_low: float = 0.01
    batch_correction_cdf_clip_high: float = 0.99

    # Base scaler applied before distribution transform & classification.
    scaler_mode: str = "standard"  # standard | robust | quantile

    # Tier 2 interaction-aware screening (T-004).
    #
    # This runs *after* Tier 1 prefilter and before method-level selection.
    # Val-11 Promotion (Profile D): e-value screening enabled by default.
    screening_enabled: bool = True
    screening_method: str = "evalue"  # "stir" | "evalue" | "none"
    screening_pool_cap: int = 2000
    screening_stir_n_neighbors: int = 10
    screening_stir_n_iter: int = 50
    screening_stir_keep_fraction: float = 0.5
    screening_stir_min_features: int = 20
    screening_evalue_alpha: float = 0.20
    screening_evalue_min_features: int = 20
    # Full-family ANOVA e-BH report on original, independent training rows.
    # Separate from the historical predictive screening method and its floor.
    screening_ebh_alpha: Optional[float] = field(default=None, kw_only=True)
    # A24/A23 controls: optional folding stage applied after rank prefilter.
    # T-R-171: production default promotes PLS-DA folding with class-count gate.
    folding_method: str = "pls_da"  # none | rff | tensor_sketch | pls_da
    folding_n_components: int = 512
    # When None, gamma is auto-computed as 1/n_features (sklearn "scale" default
    # for unit-variance standardized features).
    folding_rff_gamma: Optional[float] = None
    # A23: supervised PLS-DA folding controls (opt-in via folding_method=pls_da).
    folding_pls_components: int = 32
    folding_pls_scale: bool = True
    # Val-3 Guardrail: PLS-DA regressions observed on datasets with <5 classes
    # (e.g. -0.08 TOX at C=4). Gains only reliable at C>=5 (r=+0.378).
    folding_pls_min_classes: int = 5
    # T-R-177: continuous PLS-DA gating controls.
    folding_pls_min_n_per_class: int = 3
    folding_pls_max_imbalance_ratio: float = 6.0
    folding_prefilter_k: Optional[int] = None
    # A21 controls: opt-in face-domain projection (Fisherfaces-style PCA->LDA).
    enable_face_domain_projection: bool = False
    use_balanced_fs_subsample: bool = False
    fs_min_per_class: int = 2
    # Post-selection classical augmentation (owner decision 2026-10-03, default on):
    # mRMR-JMI-ranked extras admitted through shadow/label-null gates + JMI on top
    # of the selected core. Set fs_augmentation_ranker="" to disable.
    fs_augmentation_ranker: str = "mrmr_jmi"
    fs_augmentation_budget: int = 10
    fs_augmentation_positive_only: bool = False
    # OP1 operational controls:
    # - per-method timeout to prevent single selector blow-ups
    # - higher liblinear iteration cap for LinearSVC-based selectors
    fs_method_timeout_seconds: float = 0.0
    fs_method_max_rss_mb: float = 0.0
    fs_linear_svm_max_iter: int = 10000
    # OP1.2 runtime-aware FS candidate racing (opt-in).
    fs_runtime_racing_enabled: bool = False
    fs_runtime_racing_proxy_splits: int = 1
    fs_runtime_racing_keep_fraction: float = 0.60
    fs_runtime_racing_min_candidates: int = 4
    fs_runtime_racing_runtime_weight: float = 0.15
    # OP1.3: confidence-aware successive-halving racing redesign (opt-in).
    fs_runtime_racing_mode: str = "single_stage"  # single_stage | successive_halving
    fs_runtime_racing_stages: int = 2
    fs_runtime_racing_confidence_bound: str = "none"  # none | hoeffding | bernstein
    fs_runtime_racing_delta: float = 0.10

    # Feature selector controls (FeatureExtractorImplementation defaults)
    selection_strategy: str = "mnpo_portfolio"  # mnpo_portfolio | legacy_voting
    enabled_methods: Tuple[str, ...] = (
        "gradient_boosting",
        "linear_svm",
        "mutual_information",
        "anova_f",
        "mrmr_jmi",
        # Opt-in multiclass-only refinement (guarded by fs_ova_min_classes).
        "ova_ensemble",
        # Val-3 Promotion: A28 class-specific Pareto selector (guarded by min_classes).
        "class_pareto_front",
    )
    # Optional composed FeatureSelectorConfig (T-A3-010). When provided, pipeline
    # builds the selector via FeatureSelector.from_config(fs_config) and applies
    # run-specific overrides (seed/enabled methods) before execution.
    fs_config: Optional[Any] = None
    # T-P3-002: easy-tier lockout ("do no harm") controls.
    tier_lockout_enabled: bool = False
    tier_classifier_mode: str = "heuristic"  # heuristic | learned
    tier_classifier_model_path: str = ""
    tier_lockout_tier: str = "easy"
    tier_lockout_difficulty_source: str = "historical"  # historical | meta_features
    # Fallback stack used when lockout triggers (production default profile).
    tier_lockout_fallback_methods: Tuple[str, ...] = (
        "gradient_boosting",
        "linear_svm",
        "mutual_information",
        "anova_f",
        "mrmr_jmi",
        "ova_ensemble",
        "joint_multiclass_support",
    )
    # T-P3-005: tier-conditional method routing controls.
    tier_routing_enabled: bool = False
    tier_routing_difficulty_classifier: str = "meta_features"  # historical | meta_features
    tier_routing_table: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    # T-R-257/T-R-258/T-R-259: regime-conditional FS gating (Val-12, opt-in).
    # Routes Profile-D defaults to safer/simple behavior on known failure regimes.
    regime_gating_enabled: bool = False
    regime_gating_difficulty_source: str = "historical"  # historical | meta_features
    regime_gating_target_tier: str = "very_hard"
    regime_gating_min_samples_per_class: float = 7.0
    regime_gating_use_expanded_features: bool = False
    regime_gating_min_fisher_f1: float = 0.10
    regime_gating_max_n1_borderline: float = 0.40
    # CC-1 (Val-15): disable low-p/n bypass by default; set >0 to re-enable.
    regime_gating_low_p_over_n_threshold: float = 0.0
    # Simple fallback stack (Profile-A-like) used when very-hard gate triggers.
    regime_gating_simple_methods: Tuple[str, ...] = (
        "gradient_boosting",
        "linear_svm",
        "mutual_information",
        "anova_f",
        "mrmr_jmi",
    )
    # Very-hard safeguard overrides (T-R-258).
    regime_gating_very_hard_portfolio_max_methods: int = 4
    regime_gating_very_hard_copula_derandomize_runs: int = 5
    # Low p/n safeguard behavior (T-R-259/T-R-269): fast univariate filter replaces all_features.
    # Val-13 Fix (T-R-269): 'all_features' caused catastrophic regression (madelon -0.118,
    # dorothea -0.186). 'fast_univariate_filter' applies ANOVA F-test/Welch t-test and keeps
    # top min(200, p/2) features instead of bypassing FS entirely.
    regime_gating_low_p_over_n_mode: str = "fast_univariate_filter"  # fast_univariate_filter | all_features
    # T-R-269: max features to keep when fast_univariate_filter is active.
    regime_gating_low_p_over_n_filter_max_k: int = 200
    # T-R-270: Gate 1 class-count qualifier — only trigger very-hard fallback when c >= this.
    # Prevents over-triggering on low-class datasets like glioma_50 (c=4, lost -0.050).
    regime_gating_very_hard_min_classes: int = 5
    # T-R-268: extreme multiclass gate (Gate 3) — when c >= threshold AND n/c >= guard,
    # keep MNPO FS but switch classifier to OVA ensemble mode.
    regime_gating_extreme_multiclass_enabled: bool = True
    regime_gating_extreme_multiclass_threshold: int = 8
    regime_gating_extreme_multiclass_min_samples_per_class: float = 11.0
    # MNPO portfolio sizing controls.
    #
    # Note: `portfolio_size` is the maximum number of selector candidates that
    # participate in the MNPO portfolio weighting step (not the final number of
    # selected features). Defaults preserve the current production baseline.
    fs_portfolio_size: int = 5
    # Val-11 Promotion (Profile D): adaptive portfolio sizing with warn guard.
    fs_portfolio_size_guard: str = "warn"  # none | warn | raise
    fs_adaptive_portfolio_sizing_enabled: bool = True
    fs_adaptive_size_min: Optional[int] = 4
    fs_adaptive_size_max: Optional[int] = 8
    fs_adaptive_sizing_variance_penalty: bool = False
    fs_adaptive_sizing_variance_penalty_strength: float = 0.5
    # T-R-266: Pareto-front adaptive portfolio sizing (opt-in, replaces fixed min/max bounds).
    fs_pareto_portfolio_sizing_enabled: bool = False
    # T-R-271: stability-weighted portfolio aggregation (opt-in).
    fs_stability_weighted_aggregation_enabled: bool = False
    fs_mnpo_paradigm_aware_prior_enabled: bool = False
    fs_mnpo_interaction_floor: float = 0.12
    fs_rashomon_enabled: bool = False
    fs_rashomon_max_models: int = 12
    fs_rashomon_score_tolerance: float = 0.01
    # Optional: exclude selected methods from the MNPO candidate library when
    # synthetic consensus candidates are present (helps avoid double-counting
    # in portfolio-sizing experiments).
    #
    # Disabled by default (empty tuple) to preserve baseline behavior.
    fs_mnpo_consensus_exclude_methods: Tuple[str, ...] = tuple()
    # When >0, protect the top-k candidates (by MNPO equilibrium weight) from
    # consensus-exclusion filtering.
    fs_mnpo_consensus_exclude_protect_top_k: int = 0
    # Optional: disable synthetic consensus candidates when experimenting with
    # larger MNPO portfolios (A8.1 diagnostic). Enabled by default to preserve
    # baseline behavior.
    fs_mnpo_include_legacy_consensus: bool = True
    fs_mnpo_include_majority_consensus: bool = True
    # Validation/benchmark runtime defaults use a smaller inner CV than the
    # library defaults; expose it so Val-18 fold-resolution profiles can
    # request 5x5 explicitly without changing baseline behavior.
    fs_inner_cv_splits: int = 3
    fs_inner_cv_repeats: int = 1
    use_tritrust: bool = True
    use_stability_oracle: bool = True
    fs_oracle_enable_stability: bool = True
    use_complexity_oracle: bool = True
    use_robust_oracle: bool = True
    # Val-11 Promotion (Profile D): diversity oracle enabled by default.
    use_diversity_oracle: bool = True
    # T-R-181/T-R-184/T-R-186: new oracle controls.
    fs_use_cvar_oracle: bool = False
    fs_cvar_alpha: float = 0.33
    # Val-11 Promotion (Profile D): Banzhaf oracle weighting (lower variance than
    # tritrust/Shapley under noisy evaluations; Wang & Jia 2022).
    fs_oracle_weighting_mode: str = "banzhaf"  # tritrust | uniform | shapley | banzhaf
    fs_shapley_n_coalitions_max: int = 2048
    fs_shapley_bayesian_shrinkage: bool = False
    fs_shapley_bayesian_prior_strength: float = 8.0
    fs_use_interaction_oracle: bool = False
    fs_interaction_oracle_min_n_train: int = 150
    fs_interaction_oracle_pool_size_cap: int = 64
    fs_interaction_oracle_pair_cap: int = 20000
    fs_use_ubayfs_oracle: bool = False
    fs_ubayfs_n_bootstrap: int = 32
    fs_ubayfs_min_n: int = 100
    fs_ubayfs_prior_weight: float = 0.0
    fs_use_conformal_uq: bool = False
    fs_conformal_uq_alpha: float = 0.10
    fs_conformal_uq_min_folds: int = 5
    fs_fold_preference_mode: str = "logistic"  # Val-17 CC-V17-4: CLP promotion (p=0.173 trending, included in full-stack p=0.033)
    fs_use_conformal_efficiency: bool = True  # Val-17 CC-V17-3: full-stack promotion
    fs_conformal_efficiency_method: str = "aps"  # Val-17 CC-V17-3: full-stack promotion
    fs_oracle_weight_js_shrinkage: bool = True  # Val-17 CC-V17-3: full-stack promotion
    fs_oracle_complexity_conditioning: bool = False
    fs_payoff_shrinkage_kappa: float = 0.15  # Val-17 CC-V17-3: full-stack promotion (p=0.033)
    # Additional MNPO oracle extensions (opt-in; defaults preserve baseline behavior).
    use_tail_risk_oracle: bool = False
    tail_risk_alpha: float = 0.33
    use_regret_oracle: bool = False
    use_qre_smoothing: bool = False
    qre_temperature_gamma: float = 1.0
    use_oracle_redundancy_penalty: bool = False
    compute_tremble_sensitivity: bool = False
    # T-002: construct per-model performance oracles when multi-classifier fold
    # scoring is enabled (see eval_models_enabled below).
    # Val-11 Promotion (Profile D): multi-model oracle mode for richer FS signal.
    mnpo_performance_oracle_mode: str = "multi_model_oracles"  # "single" | "multi_model_oracles"
    fs_diversity_oracle_mode: str = "legacy_jaccard"
    fs_oracle_fit_mode: str = "fixed_subset"
    fs_grouped_lasso_policy: str = field(default="strict", kw_only=True)
    fs_skip_infeasible_grouped_copula: bool = field(default=False, kw_only=True)
    fs_correlation_mode: str = "legacy"
    fs_correlation_threshold: float = 0.90
    fs_correlation_block_size: int = 256
    fs_correlation_min_representatives: int = 2
    fs_correlation_min_class_count: int = 2
    fs_correlation_protected_feature_ids: Tuple[str, ...] = tuple()
    fs_diversity_redundancy_weight: float = 0.6
    fs_diversity_complementarity_weight: float = 0.35
    fs_performance_balanced_weight: float = 0.6
    fs_performance_macro_f1_weight: float = 0.4
    fs_performance_use_adaptive_imbalance: bool = False
    fs_performance_imbalance_ratio_trigger: float = 1.75
    fs_performance_min_classes_for_adaptive: int = 3
    # T-001: Multi-classifier evaluation proxy.
    # Val-11 Promotion (Profile D): multi-classifier eval enabled by default.
    eval_models_enabled: bool = True
    eval_models: Tuple[str, ...] = ("lr_l2", "linear_svc", "rf_small")
    eval_aggregate: str = "mean"  # "mean" | "min" | "cvar"
    eval_cvar_alpha: float = 0.33
    fs_rank_aggregation_mode: str = "none"
    fs_wrapper_refine_enabled: bool = False
    fs_wrapper_refine_top_k: int = 24
    fs_wrapper_refine_max_add: int = 12
    fs_wrapper_refine_min_gain: float = 1e-4
    fs_ova_negative_ratio: float = 2.0
    # Empirically, OVA can help on hard-tier multiclass datasets but can be harmful
    # (cap-violating) on easier/medium datasets with few classes. Keep it gated by
    # default (>=5 classes) and only run it when explicitly appropriate.
    fs_ova_min_classes: int = 5
    # Optional OVA stabilization controls for rare-class multiclass settings.
    # Defaults preserve legacy behavior (min_pos_samples=2, uniform weighting).
    fs_ova_min_pos_samples: int = 2
    fs_ova_class_weight_mode: str = "uniform"  # uniform | sqrt_pos | pos | log_pos | inv_pos | inv_sqrt_pos | inv_log_pos
    fs_ova_aggregation_mode: str = "mean"  # mean | p_norm
    fs_ova_aggregation_p: float = 4.0
    fs_ova_linear_backend: str = "linear_svm_l1"
    # A29 extension: optional probability-calibration weighting in OVA scoring.
    fs_ova_enable_calibration: bool = False
    fs_ova_calibration_cv: int = 3
    # A12 pilot controls: ECOC class-aware multiclass decomposition selector (opt-in).
    fs_ecoc_min_classes: int = 4
    fs_ecoc_max_ovo_pairs: int = 8
    fs_ecoc_random_code_bits: int = 4
    fs_ecoc_class_complexity_weight: float = 1.0
    fs_ecoc_include_ova_tasks: bool = True
    fs_ecoc_negative_ratio: float = 2.0
    # A14 pilot controls: joint multinomial shared-support multiclass selector (opt-in).
    fs_joint_multiclass_min_classes: int = 3
    fs_joint_multiclass_max_features: int = 256
    fs_joint_multiclass_path_grid_size: int = 6
    fs_joint_multiclass_min_c: float = 0.05
    fs_joint_multiclass_max_c: float = 1.6
    fs_joint_multiclass_l1_ratio: float = 0.55
    fs_joint_multiclass_univariate_blend: float = 0.20
    # A19 pilot controls: class-specific relevance matrix + DOvE-style multiclass path (opt-in).
    fs_dove_min_classes: int = 3
    fs_dove_max_pairs_per_class: int = 4
    fs_dove_path_grid_size: int = 5
    fs_dove_specificity_weight: float = 0.35
    fs_dove_minority_boost: float = 0.50
    # A20 pilot controls: sparse multinomial multiclass backend (opt-in).
    fs_sparse_multinomial_min_classes: int = 3
    fs_sparse_multinomial_max_features: int = 320
    fs_sparse_multinomial_path_grid_size: int = 6
    fs_sparse_multinomial_min_c: float = 0.05
    fs_sparse_multinomial_max_c: float = 1.6
    fs_sparse_multinomial_backend: str = "mixed"  # l1 | elasticnet | mixed
    fs_sparse_multinomial_l1_ratio: float = 0.70
    fs_sparse_multinomial_univariate_blend: float = 0.20
    fs_sparse_multinomial_max_iter: int = 5000
    # A20-R1 runtime containment: screening-first sparse multinomial controls.
    fs_sparse_multinomial_screening_mode: str = "none"  # none | prefilter_aggressive | prefilter_balanced | prefilter_conservative
    fs_sparse_multinomial_screening_keep_fraction: float = 1.0
    fs_sparse_multinomial_screening_min_features: int = 64
    fs_sparse_multinomial_screening_fallback_on_failure: bool = True
    # A22 controls: nearest shrunken centroids selector (PAM/NSC-style).
    fs_nsc_shrinkage_grid_size: int = 6
    fs_nsc_min_classes: int = 3
    fs_nsc_thresholding_mode: str = "soft"  # soft | hard | order | auto
    fs_nsc_order_quantile: float = 0.75
    fs_nsc_deep_shrinkage_search: bool = False
    # A28 controls: class-specific Pareto-front multiclass selector (opt-in).
    fs_class_pareto_min_classes: int = 3
    fs_class_pareto_top_per_class: int = 64
    fs_class_pareto_global_fraction: float = 0.40
    fs_class_pareto_minority_boost: float = 0.50
    fs_class_pareto_kw_weight: float = 0.25
    # T-R-166 controls: classical SDR selectors (SIR/SAVE/PFC).
    fs_sdr_min_classes: int = 3
    fs_sdr_prefilter_max_features: int = 512
    fs_sdr_n_components: int = 3
    fs_sdr_covariance_ridge: float = 1e-3
    # A26: per-class quota allocation overlay for class-specific selectors.
    # Val-3 Promotion: enabled by default.
    fs_per_class_quota_enabled: bool = True
    fs_per_class_quota_min_per_class: int = 1
    fs_per_class_quota_max_fraction: float = 0.60
    # A25 controls: HSIC Lasso kernelized selector pilot (opt-in).
    fs_hsic_lasso_alpha: float = 0.01
    fs_hsic_lasso_prefilter_max_features: int = 128
    fs_hsic_lasso_feature_sigma: float = 0.0
    fs_hsic_lasso_target_sigma: float = 0.0
    fs_hsic_lasso_relevance_blend: float = 0.20
    fs_hsic_lasso_max_iter: int = 4000
    # Val-11 Promotion (Profile D): MI redundancy in mRMR enabled by default.
    fs_mrmr_mi_redundancy_enabled: bool = True
    fs_mrmr_mi_n_bins: int = 8
    # T-CORE-HARDEN-MRMR-RUNTIME-01: zero means unlimited and preserves the
    # historical selector behavior. Any nonzero cap is explicitly opt-in.
    fs_mrmr_max_unique_pair_evaluations: int = 0
    fs_mrmr_max_runtime_seconds: float = 0.0
    fs_mrmr_budget_fallback_mode: str = "empty"
    fs_cmim_min_samples: int = 60
    fs_cmim_n_bins: int = 8
    fs_fcbf_n_bins: int = 8
    fs_ipss_path_grid_size: int = 7
    fs_ipss_min_c: float = 0.08
    fs_ipss_max_c: float = 1.20
    fs_ipss_target_fdr: float = 0.15
    fs_ipss_null_shuffle_rounds: int = 1
    fs_ipss_use_eats_threshold: bool = False
    fs_ipss_eats_exclusion_quantile: float = 0.90
    fs_ipss_eats_min_threshold: float = 0.45
    fs_ipss_importance_model: str = "linear_svm"
    # Optional IPSS gating: skip IPSS on regimes where it tends to displace
    # strong simple rankers (e.g. small-n binary/few-class problems).
    #
    # Disabled by default (0/0.0) to preserve baseline behavior.
    fs_ipss_gate_min_classes: int = 0
    fs_ipss_gate_min_p_over_n: float = 0.0
    fs_cluster_stability_corr_threshold: float = 0.85
    fs_cluster_stability_max_per_cluster: int = 2
    fs_cluster_stability_min_cluster_freq: float = 0.55
    fs_stability_use_loss_guided_validation: bool = False
    fs_stability_validation_fraction: float = 0.25
    fs_stability_validation_quantile: float = 0.40
    fs_stability_validation_min_samples: int = 6
    fs_copula_knockoff_draws: int = 30
    fs_copula_vine_num_threads: Optional[int] = None
    fs_copula_alpha_kn: float = 0.10
    fs_copula_alpha_ebh: float = 0.20
    fs_copula_truncation_level: Optional[int] = None
    fs_copula_generator: str = "copula"  # copula | deepdrk
    fs_copula_deepdrk_latent_fraction: float = 0.35
    fs_copula_deepdrk_noise_scale: float = 1.0
    # Val-13 Promotion (T-R-267): 5 derandomization runs for copula knockoffs.
    fs_copula_derandomize_runs: int = 5
    fs_copula_stabilizer_runs: int = 1
    fs_copula_stabilizer_use_ebh: bool = False
    fs_copula_stabilizer_seed_stride: int = 997
    fs_copula_reuse_fitted_vine: bool = False
    # T-P3-006: importance uncertainty reporting (diagnostic only).
    fs_importance_uq_enabled: bool = False
    fs_importance_uq_min_cv_folds: int = 3
    fs_decorrelated_stability_eps: float = 1e-3
    # VAL12_Suggestions §3.3: Group-aware feature selection (opt-in, experimental).
    fs_group_sparse_lasso_alpha: float = 0.1
    fs_group_sparse_lasso_distance_threshold: float = 0.7
    fs_pathway_group_sparse_lasso_n_groups: int = 50
    fs_pathway_group_sparse_lasso_max_group_size: int = 50
    # VAL12_Suggestions §4.2: TabPFN benchmark lane (opt-in, benchmark only).
    benchmark_tabpfn_enabled: bool = False
    # VAL12_Suggestions §5.1: EATS threshold calibration (opt-in).
    fs_stability_threshold_method: str = "fixed"  # fixed | eats | cpss
    fs_stability_target_pfer: float = 1.0
    # VAL12_Suggestions §5.2: knockpy/GRIP2 benchmark lane (opt-in).
    benchmark_knockoff_enabled: bool = False
    # VAL12_Suggestions §5.3: IPSS benchmark mode (opt-in).
    benchmark_ipss_enabled: bool = False
    # A13 pilot controls: ieGENES-style iterative redundancy pruning wrapper (opt-in).
    fs_iterative_pruning_pool_factor: float = 2.5
    fs_iterative_pruning_max_rounds: int = 32
    fs_iterative_pruning_min_improvement: float = -0.002
    # Maximum accepted cumulative loss (sum of per-round deltas) before pruning stops.
    fs_iterative_pruning_max_cumulative_loss: float = 0.02
    fs_iterative_pruning_redundancy_weight: float = 0.65
    fs_iterative_pruning_bounded_prefilter_cap: int = 220
    fs_iterative_pruning_bounded_candidate_fraction: float = 0.35
    fs_iterative_pruning_bounded_min_candidates: int = 4
    fs_iterative_pruning_bounded_max_evaluations: int = 48
    fs_iterative_pruning_bounded_max_runtime_seconds: float = 30.0
    fs_iterative_pruning_bounded_enable_class_gating: bool = True
    fs_iterative_pruning_bounded_multiclass_scale: float = 0.70
    fs_iterative_pruning_bounded_imbalance_trigger: float = 2.5
    fs_iterative_pruning_bounded_imbalance_scale: float = 0.75
    # A16 pilot controls: CPSS-style stability overlay for bounded iterative pruning (opt-in).
    fs_iterative_pruning_bounded_use_cpss_overlay: bool = False
    fs_iterative_pruning_bounded_cpss_pairs: int = 4
    fs_iterative_pruning_bounded_cpss_stability_threshold: float = 0.60
    fs_iterative_pruning_bounded_cpss_min_stable_features: int = 2
    fs_iterative_pruning_bounded_cpss_min_jaccard: float = 0.35
    fs_iterative_pruning_bounded_cpss_max_score_drop: float = 0.005
    # A17 pilot controls: class-dominance-aware Pareto prefilter for iterative wrappers (opt-in).
    fs_iterative_pruning_class_pareto_prefilter_enabled: bool = False
    fs_iterative_pruning_class_pareto_min_classes: int = 3
    fs_iterative_pruning_class_pareto_top_per_class: int = 64
    fs_iterative_pruning_class_pareto_global_fraction: float = 0.40
    fs_iterative_pruning_class_pareto_minority_boost: float = 0.50
    # A18 pilot controls: stability-gated class-Pareto follow-up (opt-in).
    fs_iterative_pruning_class_pareto_stability_gate_enabled: bool = False
    fs_iterative_pruning_class_pareto_stability_subsamples: int = 6
    fs_iterative_pruning_class_pareto_stability_fraction: float = 0.70
    fs_iterative_pruning_class_pareto_stability_threshold: float = 0.55
    fs_iterative_pruning_class_pareto_stability_min_overlap: float = 0.50
    fs_iterative_pruning_class_pareto_stability_min_stable_features: int = 4
    fs_iterative_pruning_class_pareto_stability_fallback_on_failure: bool = True
    # Optional decorrelated-stability gating: skip decorrelation when the
    # prefiltered feature pool is already near-orthogonal.
    #
    # Disabled by default (0.0) to preserve baseline behavior.
    fs_decorrelated_stability_min_max_abs_corr: float = 0.0

    # Post-FS feature count safety cap (VAL12_Suggestions / Independent Review E.1).
    # Prevents feature explosion when MNPO FS retains too many features
    # (e.g., dorothea 612 features → overfitting).  Hard architectural guard.
    fs_max_selected_features_ratio: float = 0.5   # max = n_train * ratio
    fs_max_selected_features_cap: int = 500        # absolute cap
    fs_cap_ranking: str = field(default="importance", kw_only=True)

    # Final model selection controls
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    # Legacy flat fields (read into `classification` in __post_init__ for
    # backward compatibility with existing configs/tests/scripts).
    classification_selection_mode: str = "legacy"  # legacy | mnpo_hybrid | tune_first
    # Val-11 Promotion (Profile D): 8-model candidate set.
    model_candidates: Tuple[str, ...] = (
        "lr", "svm_rbf", "svm_linear", "dlda", "knn", "rf", "nb", "elastic_net_lr",
    )
    exclude_model_candidates: Tuple[str, ...] = tuple()
    classifier_regime_candidate_exclusions: Tuple[str, ...] = tuple()
    classifier_oracle_complexity_prior_overrides: Tuple[str, ...] = tuple()
    include_elastic_net_model: bool = True
    include_rf_model: bool = True
    include_knn_model: bool = True
    include_svm_linear_model: bool = True
    include_dlda_model: bool = True
    include_nsc_model: bool = False
    include_pls_da_model: bool = False
    include_gpc_model: bool = False
    include_nb_model: bool = True
    include_vote_ensemble_model: bool = False
    include_rp_ensemble_model: bool = False
    include_dbda_model: bool = False
    include_gqda_model: bool = False
    include_bc_svm_linear_model: bool = False
    include_sglnn_model: bool = False
    include_xgb_model: bool = False
    include_lgbm_model: bool = False
    include_extra_tree_model: bool = False
    include_catboost_model: bool = False
    include_tabpfn_model: bool = False
    native_categorical_stage2_enabled: bool = False
    native_categorical_stage2_estimator: str = ""
    model_cv_lr_max_iter: int = 10000
    model_cv_use_hybrid_score: bool = False
    model_cv_balanced_weight: float = 0.6
    model_cv_macro_f1_weight: float = 0.4
    # OP1.1 runtime containment: reduce model-CV candidate breadth on
    # regimes that repeatedly trigger long-tail checkpoint tasks.
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    model_cv_runtime_containment_enabled: bool = True
    # If >0, hard-cap candidate count after containment prioritization.
    # Val-11 Promotion (Profile D): explicit 8-candidate cap.
    model_cv_runtime_max_candidates: int = 8
    # Auto-containment triggers (used when max_candidates <= 0).
    model_cv_runtime_high_p_over_n_threshold: float = 40.0
    model_cv_runtime_high_class_threshold: int = 6
    model_cv_runtime_min_class_count_threshold: int = 12
    model_cv_enable_svc_probability: bool = False
    classifier_oracle_k: int = 1
    classifier_oracle_weighting_mode: str = "tritrust"
    classifier_oracle_include_robustness: bool = True
    classifier_oracle_include_complexity: bool = True
    classifier_oracle_include_calibration: bool = True
    classifier_oracle_enable_worst_class: bool = True
    classifier_oracle_include_james_stein: bool = True
    classifier_oracle_complexity_shrinkage: bool = False
    classifier_oracle_include_cvar: bool = False
    classifier_oracle_cvar_alpha: float = 0.33
    classifier_oracle_use_dynamic_complexity: bool = False
    classifier_oracle_portfolio_diversity: bool = False
    classifier_oracle_portfolio_overlap_threshold: float = 0.75
    classifier_oracle_portfolio_corr_threshold: float = 0.85
    classifier_oracle_enable_hoeffding_racing: bool = True
    classifier_oracle_hoeffding_delta: float = 0.10
    classifier_oracle_enable_bbc: bool = True
    classifier_oracle_bbc_bootstrap_rounds: int = 200
    classifier_oracle_bbc_ci_level: float = 0.90
    classifier_oracle_enable_ensemble: bool = False
    classifier_oracle_ensemble_voting_mode: str = "hard"
    classifier_oracle_greedy_ensemble: bool = False
    classifier_oracle_greedy_ensemble_rounds: int = 10
    classifier_oracle_candidate_pruning: bool = False
    classifier_oracle_candidate_pruning_threshold: float = 0.0
    classifier_oracle_incumbent_early_stopping: bool = False
    classifier_oracle_behavior_profile: str = "current"
    classifier_oracle_use_per_family_flaml: bool = True
    # VAL12_Suggestions §2.1-2.2: opt-in calibration reporting (ECE alongside Brier).
    calibration_reporting_enabled: bool = False
    classifier_posthoc_calibration_enabled: bool = False
    classifier_posthoc_calibration_method: str = "sigmoid"
    classifier_posthoc_calibration_fraction: float = 0.20
    classifier_posthoc_calibration_min_calibration: int = 20
    classifier_posthoc_calibration_refinement_stopping: bool = True
    # Val-10 Promotion (Review 12): both profiles used this; promoted to default.
    stage2_ratio_augmentation_enabled: bool = True
    stage2_ratio_max_features: int = 16
    stage2_ratio_selection_method: str = "correlation"
    stage2_ratio_epsilon: float = 1e-6

    # Optional MAQC-II style selector/classifier pairing (opt-in).
    #
    # When enabled, the pipeline evaluates multiple feature-selector method
    # stacks ("selectors") and chooses the selector+classifier pair with the
    # best downstream model-CV score on the strict-holdout training split.
    #
    # This is intentionally *not* the default because it adds compute and can
    # complicate ablations; it is primarily meant for targeted multiclass/HDLSS
    # settings where pairing dominates simple metric reweighting.
    enable_maqc_pairing: bool = False
    maqc_pairing_method_sets: Tuple[Tuple[str, ...], ...] = tuple()
    maqc_pairing_method_set_names: Tuple[str, ...] = tuple()
    maqc_pairing_min_improvement: float = 0.0
    maqc_pairing_min_improvement_se_mult: float = 0.0
    maqc_pairing_score_mode: str = "raw_cv"  # raw_cv | nested_cv | nested_bbc
    maqc_pairing_outer_splits: int = 3
    maqc_pairing_outer_repeats: int = 1
    maqc_pairing_min_train_per_class: int = 2
    maqc_pairing_seed_stride: int = 997
    maqc_pairing_bbc_bootstrap_rounds: int = 200
    maqc_pairing_bbc_ci_level: float = 0.90
    # Nested pairing is intentionally bounded only when an explicit limit is
    # supplied. A partial nested evaluation is never promoted to raw-CV.
    maqc_pairing_max_outer_evaluations: int = 0
    maqc_pairing_max_runtime_seconds: float = 0.0
    multiomics_adapter: str = "none"
    multiomics_integrator: str = "mb_plsda"
    multiomics_study_key: str = "batch_ids"
    multiomics_n_components: int = 2
    multiomics_feature_blocks: Optional[Dict[str, Tuple[int, ...]]] = None
    # V25 packaged score router. Keep opt-in until its frozen registered-holdout
    # campaign passes the portfolio promotion gate.
    auto_router_enabled: bool = False
    auto_router_artifact_path: str = ""
    auto_router_fail_open: bool = True
    auto_router_descriptor_ood_gate_enabled: bool = False
    # Requires a validated cross-fit uncertainty artifact embedded in the router.
    # Disabled by default; legacy router behavior is unchanged unless enabled.
    auto_router_crossfit_uncertainty_enabled: bool = False
    meta_learning_selector_mode: str = "none"
    meta_learning_confidence_threshold: float = 0.55
    meta_learning_records_path: str = ""

    model_cv_scoring: str = "balanced_accuracy"
    model_cv_representation_scope: str = "conditional"
    model_cv_allocation: str = field(default="legacy", kw_only=True)
    model_cv_selection_rule: str = field(default="mean", kw_only=True)
    model_cv_paired_margin: float = field(default=0.0, kw_only=True)
    fs_hsic_lasso_preallocate_design: bool = False

    def __post_init__(self) -> None:
        self.n_jobs = resolve_sklearn_n_jobs(getattr(self, "n_jobs", 1))
        grouped_options(self)
        self.typed_input_enabled = bool(getattr(self, "typed_input_enabled", False))
        typed_text_encoding = str(
            getattr(self, "typed_text_encoding", "tfidf_hash") or "tfidf_hash"
        ).strip().lower()
        if typed_text_encoding not in {"tfidf_hash", "length_hash", "drop"}:
            typed_text_encoding = "tfidf_hash"
        self.typed_text_encoding = str(typed_text_encoding)
        self.typed_text_hash_buckets = int(
            max(1, int(getattr(self, "typed_text_hash_buckets", 16) or 16))
        )
        self.typed_sparse_dense_max_elements = int(
            max(0, int(getattr(self, "typed_sparse_dense_max_elements", 2_000_000) or 0))
        )
        try:
            self.fs_method_max_rss_mb = float(self.fs_method_max_rss_mb)
        except (TypeError, ValueError) as exc:
            raise ValueError("fs_method_max_rss_mb must be a finite float >= 0") from exc
        if (
            not math.isfinite(self.fs_method_max_rss_mb)
            or self.fs_method_max_rss_mb < 0.0
        ):
            raise ValueError("fs_method_max_rss_mb must be a finite float >= 0")
        try:
            self.fs_mrmr_max_unique_pair_evaluations = int(
                self.fs_mrmr_max_unique_pair_evaluations
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "fs_mrmr_max_unique_pair_evaluations must be an integer >= 0"
            ) from exc
        if self.fs_mrmr_max_unique_pair_evaluations < 0:
            raise ValueError(
                "fs_mrmr_max_unique_pair_evaluations must be >= 0 (0 means unlimited)"
            )
        try:
            self.fs_mrmr_max_runtime_seconds = float(
                self.fs_mrmr_max_runtime_seconds
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "fs_mrmr_max_runtime_seconds must be a finite float >= 0"
            ) from exc
        if (
            not math.isfinite(self.fs_mrmr_max_runtime_seconds)
            or self.fs_mrmr_max_runtime_seconds < 0.0
        ):
            raise ValueError(
                "fs_mrmr_max_runtime_seconds must be a finite float >= 0 (0 means unlimited)"
            )
        self.fs_mrmr_budget_fallback_mode = str(
            self.fs_mrmr_budget_fallback_mode or "empty"
        ).strip().lower()
        if self.fs_mrmr_budget_fallback_mode not in {"empty", "relevance_only"}:
            raise ValueError(
                "fs_mrmr_budget_fallback_mode must be 'empty' or 'relevance_only'"
            )
        self.folding_pls_min_classes = int(max(2, self.folding_pls_min_classes))
        self.folding_pls_min_n_per_class = int(max(1, self.folding_pls_min_n_per_class))
        self.folding_pls_max_imbalance_ratio = float(max(1.0, self.folding_pls_max_imbalance_ratio))
        fallback_mode = str(getattr(self, "multimodal_fallback", "none") or "none").strip().lower()
        if fallback_mode in {"rank", "rank_gaussian", "quantile"}:
            fallback_mode = "rank_transform"
        if fallback_mode not in {"none", "gmm", "rank_transform"}:
            fallback_mode = "none"
        self.multimodal_fallback = str(fallback_mode)
        df_stage_position = str(getattr(self, "df_stage_position", "after_fs") or "after_fs").strip().lower()
        if df_stage_position in {"before", "pre_fs", "pre"}:
            df_stage_position = "before_fs"
        elif df_stage_position in {"after", "post_fs", "post"}:
            df_stage_position = "after_fs"
        if df_stage_position not in {"before_fs", "after_fs"}:
            df_stage_position = "after_fs"
        self.df_stage_position = str(df_stage_position)
        self.prefilter_data_domain = str(self.prefilter_data_domain or "auto").strip().lower()
        if self.prefilter_data_domain not in {"auto", "rnaseq", "generic"}:
            self.prefilter_data_domain = "auto"
        self.prefilter_bh_ttest_alpha = float(
            np.clip(float(getattr(self, "prefilter_bh_ttest_alpha", 0.05) or 0.05), 1e-6, 0.5)
        )
        self.prefilter_rnaseq_nb_lrt_alpha = float(np.clip(self.prefilter_rnaseq_nb_lrt_alpha, 1e-6, 0.5))
        batch_mode = str(getattr(self, "batch_correction", "none") or "none").strip().lower()
        batch_aliases = {
            "cdf": "cdf_center",
            "cdf-center": "cdf_center",
            "cdfcenter": "cdf_center",
            "center_cdf": "cdf_center",
            "combat-seq": "combat_seq",
            "combatseq": "combat_seq",
            "center-scale": "center_scale",
            "centerscale": "center_scale",
        }
        batch_mode = batch_aliases.get(batch_mode, batch_mode)
        if batch_mode not in {"none", "combat", "combat_seq", "cdf_center", "center_scale"}:
            batch_mode = "none"
        self.batch_correction = str(batch_mode)
        self.batch_correction_combat_prior_strength = float(
            max(0.0, float(getattr(self, "batch_correction_combat_prior_strength", 8.0) or 0.0))
        )
        self.batch_correction_cdf_n_quantiles = int(
            max(7, int(getattr(self, "batch_correction_cdf_n_quantiles", 33) or 33))
        )
        low = float(np.clip(getattr(self, "batch_correction_cdf_clip_low", 0.01), 0.0, 0.49))
        high = float(np.clip(getattr(self, "batch_correction_cdf_clip_high", 0.99), 0.51, 1.0))
        if high <= low + 1e-3:
            low, high = 0.01, 0.99
        self.batch_correction_cdf_clip_low = float(low)
        self.batch_correction_cdf_clip_high = float(high)

        # Validate scaler_mode.
        _sm = str(getattr(self, "scaler_mode", "standard") or "standard").strip().lower()
        if _sm not in {"standard", "robust", "quantile"}:
            _sm = "standard"
        self.scaler_mode = _sm

        self.fs_sdr_min_classes = int(max(2, int(getattr(self, "fs_sdr_min_classes", 3) or 3)))
        self.fs_sdr_prefilter_max_features = int(
            max(16, int(getattr(self, "fs_sdr_prefilter_max_features", 512) or 512))
        )
        self.fs_sdr_n_components = int(max(1, int(getattr(self, "fs_sdr_n_components", 3) or 3)))
        self.fs_sdr_covariance_ridge = float(
            max(1e-8, float(getattr(self, "fs_sdr_covariance_ridge", 1e-3) or 1e-3))
        )
        self.fs_interaction_oracle_min_n_train = int(max(2, self.fs_interaction_oracle_min_n_train))
        self.fs_interaction_oracle_pool_size_cap = int(max(4, self.fs_interaction_oracle_pool_size_cap))
        self.fs_interaction_oracle_pair_cap = int(max(1, self.fs_interaction_oracle_pair_cap))
        fs_fold_pref = str(getattr(self, "fs_fold_preference_mode", "vote") or "vote").strip().lower()
        if fs_fold_pref not in {"vote", "logistic"}:
            fs_fold_pref = "vote"
        self.fs_fold_preference_mode = str(fs_fold_pref)
        fs_conf_eff_method = str(
            getattr(self, "fs_conformal_efficiency_method", "split") or "split"
        ).strip().lower()
        if fs_conf_eff_method not in {"split", "aps"}:
            fs_conf_eff_method = "split"
        self.fs_conformal_efficiency_method = str(fs_conf_eff_method)
        self.fs_payoff_shrinkage_kappa = float(
            max(0.0, float(getattr(self, "fs_payoff_shrinkage_kappa", 0.0) or 0.0))
        )
        selection_strategy = str(
            getattr(self, "selection_strategy", "mnpo_portfolio") or "mnpo_portfolio"
        ).strip().lower()
        if selection_strategy not in {"mnpo_portfolio", "legacy_voting"}:
            selection_strategy = "mnpo_portfolio"
        self.selection_strategy = str(selection_strategy)
        maqc_score_mode = str(
            getattr(self, "maqc_pairing_score_mode", "raw_cv") or "raw_cv"
        ).strip().lower()
        if maqc_score_mode not in {"raw_cv", "nested_cv", "nested_bbc"}:
            raise ValueError(
                "maqc_pairing_score_mode must be 'raw_cv', 'nested_cv', or "
                "'nested_bbc'."
            )
        self.maqc_pairing_score_mode = str(maqc_score_mode)
        # ``raw_cv`` is the established path.  Preserve its formerly inert
        # nested-only fields exactly; strict coercion begins only when a nested
        # evaluator is explicitly requested.
        if self.maqc_pairing_score_mode != "raw_cv":
            self.maqc_pairing_outer_splits = int(
                getattr(self, "maqc_pairing_outer_splits", 3) or 0
            )
            if self.maqc_pairing_outer_splits < 2:
                raise ValueError("maqc_pairing_outer_splits must be >= 2.")
            self.maqc_pairing_outer_repeats = int(
                getattr(self, "maqc_pairing_outer_repeats", 1) or 0
            )
            if self.maqc_pairing_outer_repeats < 1:
                raise ValueError("maqc_pairing_outer_repeats must be >= 1.")
            self.maqc_pairing_min_train_per_class = int(
                getattr(self, "maqc_pairing_min_train_per_class", 2) or 0
            )
            if self.maqc_pairing_min_train_per_class < 1:
                raise ValueError("maqc_pairing_min_train_per_class must be >= 1.")
            self.maqc_pairing_seed_stride = int(
                getattr(self, "maqc_pairing_seed_stride", 997) or 0
            )
            if self.maqc_pairing_seed_stride < 1:
                raise ValueError("maqc_pairing_seed_stride must be >= 1.")
            self.maqc_pairing_bbc_bootstrap_rounds = int(
                getattr(self, "maqc_pairing_bbc_bootstrap_rounds", 200) or 0
            )
            if (
                self.maqc_pairing_score_mode == "nested_bbc"
                and self.maqc_pairing_bbc_bootstrap_rounds < 10
            ):
                raise ValueError(
                    "maqc_pairing_bbc_bootstrap_rounds must be >= 10."
                )
            self.maqc_pairing_bbc_ci_level = float(
                getattr(self, "maqc_pairing_bbc_ci_level", 0.90) or 0.0
            )
            if (
                self.maqc_pairing_score_mode == "nested_bbc"
                and not 0.0 < self.maqc_pairing_bbc_ci_level < 1.0
            ):
                raise ValueError(
                    "maqc_pairing_bbc_ci_level must be strictly between 0 and 1."
                )
            self.maqc_pairing_max_outer_evaluations = int(
                getattr(self, "maqc_pairing_max_outer_evaluations", 0) or 0
            )
            if self.maqc_pairing_max_outer_evaluations < 0:
                raise ValueError("maqc_pairing_max_outer_evaluations must be >= 0.")
            self.maqc_pairing_max_runtime_seconds = float(
                getattr(self, "maqc_pairing_max_runtime_seconds", 0.0) or 0.0
            )
            if (
                not math.isfinite(self.maqc_pairing_max_runtime_seconds)
                or self.maqc_pairing_max_runtime_seconds < 0.0
            ):
                raise ValueError(
                    "maqc_pairing_max_runtime_seconds must be a finite float >= 0."
                )
        multiomics_adapter = str(getattr(self, "multiomics_adapter", "none") or "none").strip().lower()
        if multiomics_adapter in {"metadata", "metadata_block", "feature_metadata", "diablo_blocks"}:
            multiomics_adapter = "metadata_blocks"
        if multiomics_adapter not in {"none", "split_halves", "metadata_blocks"}:
            multiomics_adapter = "none"
        self.multiomics_adapter = str(multiomics_adapter)
        multiomics_integrator = str(
            getattr(self, "multiomics_integrator", "mb_plsda") or "mb_plsda"
        ).strip().lower()
        if multiomics_integrator not in {"mb_plsda", "mint", "mint_inductive"}:
            multiomics_integrator = "mb_plsda"
        self.multiomics_integrator = str(multiomics_integrator)
        if self.multiomics_study_key not in {"batch_ids", "site_ids", "groups"}:
            raise ValueError("multiomics_study_key must be 'batch_ids', 'site_ids' or 'groups'.")
        self.multiomics_n_components = int(
            max(1, int(getattr(self, "multiomics_n_components", 2) or 2))
        )
        raw_multiomics_blocks = getattr(self, "multiomics_feature_blocks", None)
        normalized_multiomics_blocks: Optional[Dict[str, Tuple[int, ...]]] = None
        if isinstance(raw_multiomics_blocks, dict):
            block_map: Dict[str, Tuple[int, ...]] = {}
            for raw_name, raw_indices in raw_multiomics_blocks.items():
                name = str(raw_name).strip()
                if not name:
                    continue
                try:
                    idx_arr = np.asarray(list(raw_indices), dtype=int).ravel()
                except Exception:
                    continue
                cleaned = tuple(
                    sorted({int(idx) for idx in idx_arr.tolist() if int(idx) >= 0})
                )
                if cleaned:
                    block_map[name] = cleaned
            if len(block_map) >= 2:
                normalized_multiomics_blocks = dict(block_map)
        self.multiomics_feature_blocks = normalized_multiomics_blocks
        self.auto_router_enabled = bool(getattr(self, "auto_router_enabled", False))
        self.auto_router_artifact_path = str(
            getattr(self, "auto_router_artifact_path", "") or ""
        ).strip()
        self.auto_router_fail_open = bool(getattr(self, "auto_router_fail_open", True))
        self.auto_router_descriptor_ood_gate_enabled = bool(
            getattr(self, "auto_router_descriptor_ood_gate_enabled", False)
        )
        self.auto_router_crossfit_uncertainty_enabled = bool(
            getattr(self, "auto_router_crossfit_uncertainty_enabled", False)
        )
        meta_learning_mode = str(
            getattr(self, "meta_learning_selector_mode", "none") or "none"
        ).strip().lower()
        if meta_learning_mode not in {"none", "decision_tree", "logistic", "flag_selector_v1"}:
            meta_learning_mode = "none"
        self.meta_learning_selector_mode = str(meta_learning_mode)
        self.meta_learning_confidence_threshold = float(
            np.clip(
                float(getattr(self, "meta_learning_confidence_threshold", 0.55) or 0.55),
                0.0,
                1.0,
            )
        )
        self.meta_learning_records_path = str(
            getattr(self, "meta_learning_records_path", "") or ""
        ).strip()
        tier_classifier_mode = str(
            getattr(self, "tier_classifier_mode", "heuristic") or "heuristic"
        ).strip().lower()
        if tier_classifier_mode not in {"heuristic", "learned"}:
            tier_classifier_mode = "heuristic"
        self.tier_classifier_mode = str(tier_classifier_mode)
        self.tier_classifier_model_path = str(
            getattr(self, "tier_classifier_model_path", "") or ""
        ).strip()
        regime_source = str(
            getattr(self, "regime_gating_difficulty_source", "historical") or "historical"
        ).strip().lower()
        if regime_source not in {"historical", "meta_features"}:
            regime_source = "historical"
        self.regime_gating_difficulty_source = str(regime_source)
        regime_tier = str(
            getattr(self, "regime_gating_target_tier", "very_hard") or "very_hard"
        ).strip().lower()
        if regime_tier not in {"easy", "medium", "hard", "very_hard"}:
            regime_tier = "very_hard"
        self.regime_gating_target_tier = str(regime_tier)
        self.regime_gating_min_samples_per_class = float(
            max(1.0, float(getattr(self, "regime_gating_min_samples_per_class", 7.0) or 7.0))
        )
        self.regime_gating_use_expanded_features = bool(
            getattr(self, "regime_gating_use_expanded_features", False)
        )
        self.regime_gating_min_fisher_f1 = float(
            max(0.0, float(getattr(self, "regime_gating_min_fisher_f1", 0.10) or 0.10))
        )
        self.regime_gating_max_n1_borderline = float(
            np.clip(
                float(getattr(self, "regime_gating_max_n1_borderline", 0.40) or 0.40),
                0.0,
                1.0,
            )
        )
        self.regime_gating_low_p_over_n_threshold = float(
            max(0.0, float(getattr(self, "regime_gating_low_p_over_n_threshold", 0.0) or 0.0))
        )
        self.prefilter_adaptive_top_k = bool(getattr(self, "prefilter_adaptive_top_k", False))
        self.prefilter_adaptive_top_k_scaling = float(
            max(0.0, float(getattr(self, "prefilter_adaptive_top_k_scaling", 0.5) or 0.5))
        )
        self.fs_oracle_complexity_conditioning = bool(
            getattr(self, "fs_oracle_complexity_conditioning", False)
        )
        self.classifier_oracle_complexity_shrinkage = bool(
            getattr(self, "classifier_oracle_complexity_shrinkage", False)
        )
        raw_simple_methods = getattr(self, "regime_gating_simple_methods", tuple()) or tuple()
        simple_methods_list: List[str] = []
        simple_seen: Set[str] = set()
        for method in raw_simple_methods:
            key = str(method).strip()
            if not key or key in simple_seen:
                continue
            simple_methods_list.append(key)
            simple_seen.add(key)
        simple_methods = tuple(simple_methods_list)
        if not simple_methods:
            simple_methods = (
                "gradient_boosting",
                "linear_svm",
                "mutual_information",
                "anova_f",
                "mrmr_jmi",
            )
        self.regime_gating_simple_methods = tuple(simple_methods)
        self.regime_gating_very_hard_portfolio_max_methods = int(
            max(1, int(getattr(self, "regime_gating_very_hard_portfolio_max_methods", 4) or 4))
        )
        self.regime_gating_very_hard_copula_derandomize_runs = int(
            max(1, int(getattr(self, "regime_gating_very_hard_copula_derandomize_runs", 5) or 5))
        )
        low_p_mode = str(
            getattr(self, "regime_gating_low_p_over_n_mode", "fast_univariate_filter")
            or "fast_univariate_filter"
        ).strip().lower()
        if low_p_mode not in {"all_features", "fast_univariate_filter"}:
            low_p_mode = "fast_univariate_filter"
        self.regime_gating_low_p_over_n_mode = str(low_p_mode)
        stability_threshold_method = str(
            getattr(self, "fs_stability_threshold_method", "fixed") or "fixed"
        ).strip().lower()
        if stability_threshold_method not in {"fixed", "eats", "cpss"}:
            stability_threshold_method = "fixed"
        self.fs_stability_threshold_method = str(stability_threshold_method)
        self.fs_stability_target_pfer = float(
            max(1e-6, float(getattr(self, "fs_stability_target_pfer", 1.0) or 1.0))
        )
        if self.rank_prefilter_method not in ("mi_f_svm", "pair_coverage"):
            raise ValueError("rank_prefilter_method must be mi_f_svm or pair_coverage")
        if self.fs_cap_ranking not in ("importance", "pair_coverage"):
            raise ValueError("fs_cap_ranking must be importance or pair_coverage")
        fs_cap_ratio = float(getattr(self, "fs_max_selected_features_ratio", 0.5) or 0.5)
        if not np.isfinite(fs_cap_ratio):
            fs_cap_ratio = 0.5
        self.fs_max_selected_features_ratio = float(np.clip(fs_cap_ratio, 1e-3, 10.0))
        self.fs_max_selected_features_cap = int(
            max(1, int(getattr(self, "fs_max_selected_features_cap", 500)))
        )
        stability_oracle_enabled = bool(getattr(self, "use_stability_oracle", True)) and bool(
            getattr(self, "fs_oracle_enable_stability", True)
        )
        self.use_stability_oracle = bool(stability_oracle_enabled)
        self.fs_oracle_enable_stability = bool(stability_oracle_enabled)

        if self.training_balance is None:
            self.training_balance = TrainingBalanceConfig()
        elif not isinstance(self.training_balance, TrainingBalanceConfig):
            self.training_balance = TrainingBalanceConfig.from_mapping(
                self.training_balance
            )

        if self.classification is None:
            self.classification = ClassificationConfig()
        elif not isinstance(self.classification, ClassificationConfig):
            self.classification = ClassificationConfig(**dict(self.classification))

        defaults = ClassificationConfig()
        c = self.classification

        # One-time legacy read migration into nested config.
        mappings = (
            ("classification_selection_mode", "selection_mode"),
            ("model_candidates", "model_candidates"),
            ("exclude_model_candidates", "exclude_model_candidates"),
            ("classifier_regime_candidate_exclusions", "regime_candidate_exclusions"),
            ("classifier_oracle_complexity_prior_overrides", "oracle_complexity_prior_overrides"),
            ("include_elastic_net_model", "include_elastic_net_model"),
            ("include_rf_model", "include_rf_model"),
            ("include_knn_model", "include_knn_model"),
            ("include_svm_linear_model", "include_svm_linear_model"),
            ("include_dlda_model", "include_dlda_model"),
            ("include_nsc_model", "include_nsc_model"),
            ("include_pls_da_model", "include_pls_da_model"),
            ("include_gpc_model", "include_gpc_model"),
            ("include_nb_model", "include_nb_model"),
            ("include_vote_ensemble_model", "include_vote_ensemble_model"),
            ("include_rp_ensemble_model", "include_rp_ensemble_model"),
            ("include_xgb_model", "include_xgb_model"),
            ("include_lgbm_model", "include_lgbm_model"),
            ("include_extra_tree_model", "include_extra_tree_model"),
            ("include_catboost_model", "include_catboost_model"),
            ("include_tabpfn_model", "include_tabpfn_model"),
            (
                "native_categorical_stage2_enabled",
                "native_categorical_stage2_enabled",
            ),
            (
                "native_categorical_stage2_estimator",
                "native_categorical_stage2_estimator",
            ),
            ("model_cv_lr_max_iter", "lr_max_iter"),
            ("model_cv_scoring", "stage2_scoring"),
            ("model_cv_representation_scope", "stage2_representation_scope"),
            ("model_cv_allocation", "stage2_allocation"),
            ("model_cv_selection_rule", "stage2_selection_rule"),
            ("model_cv_paired_margin", "stage2_paired_margin"),
            ("model_cv_use_hybrid_score", "use_hybrid_score"),
            ("model_cv_balanced_weight", "hybrid_balanced_weight"),
            ("model_cv_macro_f1_weight", "hybrid_macro_f1_weight"),
            ("model_cv_runtime_containment_enabled", "runtime_containment_enabled"),
            ("model_cv_runtime_max_candidates", "runtime_max_candidates"),
            ("model_cv_runtime_high_p_over_n_threshold", "runtime_high_p_over_n_threshold"),
            ("model_cv_runtime_high_class_threshold", "runtime_high_class_threshold"),
            ("model_cv_runtime_min_class_count_threshold", "runtime_min_class_count_threshold"),
            ("model_cv_enable_svc_probability", "enable_svc_probability"),
            ("classifier_oracle_k", "oracle_k"),
            ("classifier_oracle_weighting_mode", "oracle_weighting_mode"),
            ("classifier_oracle_include_robustness", "oracle_include_robustness"),
            ("classifier_oracle_include_complexity", "oracle_include_complexity"),
            ("classifier_oracle_include_calibration", "oracle_include_calibration"),
            ("classifier_oracle_enable_worst_class", "oracle_include_worst_class_recall"),
            ("classifier_oracle_include_james_stein", "oracle_include_james_stein"),
            ("classifier_oracle_complexity_shrinkage", "oracle_complexity_shrinkage"),
            ("classifier_oracle_include_cvar", "oracle_include_cvar"),
            ("classifier_oracle_cvar_alpha", "oracle_cvar_alpha"),
            ("classifier_oracle_use_dynamic_complexity", "oracle_use_dynamic_complexity"),
            ("classifier_oracle_portfolio_diversity", "oracle_portfolio_diversity"),
            ("classifier_oracle_portfolio_overlap_threshold", "oracle_portfolio_overlap_threshold"),
            ("classifier_oracle_portfolio_corr_threshold", "oracle_portfolio_corr_threshold"),
            ("classifier_oracle_enable_hoeffding_racing", "oracle_enable_hoeffding_racing"),
            ("classifier_oracle_hoeffding_delta", "oracle_hoeffding_delta"),
            ("classifier_oracle_enable_bbc", "oracle_enable_bbc"),
            ("classifier_oracle_bbc_bootstrap_rounds", "oracle_bbc_bootstrap_rounds"),
            ("classifier_oracle_bbc_ci_level", "oracle_bbc_ci_level"),
            ("classifier_oracle_enable_ensemble", "oracle_enable_ensemble"),
            ("classifier_oracle_ensemble_voting_mode", "oracle_ensemble_voting_mode"),
            ("classifier_oracle_greedy_ensemble", "oracle_greedy_ensemble"),
            ("classifier_oracle_greedy_ensemble_rounds", "oracle_greedy_ensemble_rounds"),
            ("classifier_oracle_candidate_pruning", "oracle_candidate_pruning"),
            ("classifier_oracle_candidate_pruning_threshold", "oracle_candidate_pruning_threshold"),
            ("classifier_oracle_incumbent_early_stopping", "oracle_incumbent_early_stopping"),
            ("classifier_oracle_behavior_profile", "oracle_behavior_profile"),
            ("classifier_oracle_use_per_family_flaml", "oracle_use_per_family_flaml"),
            ("classifier_posthoc_calibration_enabled", "posthoc_calibration_enabled"),
            ("classifier_posthoc_calibration_method", "posthoc_calibration_method"),
            ("classifier_posthoc_calibration_fraction", "posthoc_calibration_fraction"),
            ("classifier_posthoc_calibration_min_calibration", "posthoc_calibration_min_calibration"),
            (
                "classifier_posthoc_calibration_refinement_stopping",
                "posthoc_calibration_refinement_stopping",
            ),
            ("stage2_ratio_augmentation_enabled", "stage2_ratio_augmentation_enabled"),
            ("stage2_ratio_max_features", "stage2_ratio_max_features"),
            ("stage2_ratio_selection_method", "stage2_ratio_selection_method"),
            ("stage2_ratio_epsilon", "stage2_ratio_epsilon"),
        )
        for old_name, new_name in mappings:
            legacy_val = getattr(self, old_name)
            if legacy_val != getattr(defaults, new_name):
                setattr(c, new_name, legacy_val)

        # Normalize nested config and mirror back for existing accessors.
        c.__post_init__()
        c.n_jobs = int(self.n_jobs)
        self.classification_selection_mode = str(c.selection_mode)
        self.model_candidates = tuple(c.model_candidates)
        self.exclude_model_candidates = tuple(c.exclude_model_candidates)
        self.classifier_regime_candidate_exclusions = tuple(c.regime_candidate_exclusions)
        self.classifier_oracle_complexity_prior_overrides = tuple(c.oracle_complexity_prior_overrides)
        self.include_elastic_net_model = bool(c.include_elastic_net_model)
        self.include_rf_model = bool(c.include_rf_model)
        self.include_knn_model = bool(c.include_knn_model)
        self.include_svm_linear_model = bool(c.include_svm_linear_model)
        self.include_dlda_model = bool(c.include_dlda_model)
        self.include_nsc_model = bool(c.include_nsc_model)
        self.include_pls_da_model = bool(c.include_pls_da_model)
        self.include_gpc_model = bool(c.include_gpc_model)
        self.include_nb_model = bool(c.include_nb_model)
        self.include_vote_ensemble_model = bool(c.include_vote_ensemble_model)
        self.include_rp_ensemble_model = bool(getattr(c, "include_rp_ensemble_model", False))
        self.include_xgb_model = bool(c.include_xgb_model)
        self.include_lgbm_model = bool(c.include_lgbm_model)
        self.include_extra_tree_model = bool(c.include_extra_tree_model)
        self.include_catboost_model = bool(c.include_catboost_model)
        self.include_tabpfn_model = bool(c.include_tabpfn_model)
        self.native_categorical_stage2_enabled = bool(
            getattr(c, "native_categorical_stage2_enabled", False)
        )
        self.native_categorical_stage2_estimator = str(
            getattr(c, "native_categorical_stage2_estimator", "") or ""
        )
        self.model_cv_lr_max_iter = int(c.lr_max_iter)
        self.model_cv_scoring = c.stage2_scoring
        self.model_cv_representation_scope = c.stage2_representation_scope
        self.model_cv_allocation = c.stage2_allocation
        self.model_cv_selection_rule = c.stage2_selection_rule
        self.model_cv_paired_margin = c.stage2_paired_margin
        self.model_cv_use_hybrid_score = bool(c.use_hybrid_score)
        self.model_cv_balanced_weight = float(c.hybrid_balanced_weight)
        self.model_cv_macro_f1_weight = float(c.hybrid_macro_f1_weight)
        self.model_cv_runtime_containment_enabled = bool(c.runtime_containment_enabled)
        self.model_cv_runtime_max_candidates = int(c.runtime_max_candidates)
        self.model_cv_runtime_high_p_over_n_threshold = float(c.runtime_high_p_over_n_threshold)
        self.model_cv_runtime_high_class_threshold = int(c.runtime_high_class_threshold)
        self.model_cv_runtime_min_class_count_threshold = int(c.runtime_min_class_count_threshold)
        self.model_cv_enable_svc_probability = bool(c.enable_svc_probability)
        self.classifier_oracle_k = int(c.oracle_k)
        self.classifier_oracle_weighting_mode = str(c.oracle_weighting_mode)
        self.classifier_oracle_include_robustness = bool(c.oracle_include_robustness)
        self.classifier_oracle_include_complexity = bool(c.oracle_include_complexity)
        self.classifier_oracle_include_calibration = bool(c.oracle_include_calibration)
        self.classifier_oracle_enable_worst_class = bool(c.oracle_include_worst_class_recall)
        self.classifier_oracle_include_james_stein = bool(c.oracle_include_james_stein)
        self.classifier_oracle_complexity_shrinkage = bool(
            getattr(c, "oracle_complexity_shrinkage", False)
        )
        self.classifier_oracle_include_cvar = bool(c.oracle_include_cvar)
        self.classifier_oracle_cvar_alpha = float(c.oracle_cvar_alpha)
        self.classifier_oracle_use_dynamic_complexity = bool(c.oracle_use_dynamic_complexity)
        self.classifier_oracle_portfolio_diversity = bool(c.oracle_portfolio_diversity)
        self.classifier_oracle_portfolio_overlap_threshold = float(c.oracle_portfolio_overlap_threshold)
        self.classifier_oracle_portfolio_corr_threshold = float(c.oracle_portfolio_corr_threshold)
        self.classifier_oracle_enable_hoeffding_racing = bool(c.oracle_enable_hoeffding_racing)
        self.classifier_oracle_hoeffding_delta = float(c.oracle_hoeffding_delta)
        self.classifier_oracle_enable_bbc = bool(c.oracle_enable_bbc)
        self.classifier_oracle_bbc_bootstrap_rounds = int(c.oracle_bbc_bootstrap_rounds)
        self.classifier_oracle_bbc_ci_level = float(c.oracle_bbc_ci_level)
        self.classifier_oracle_enable_ensemble = bool(c.oracle_enable_ensemble)
        self.classifier_oracle_ensemble_voting_mode = str(c.oracle_ensemble_voting_mode)
        self.classifier_oracle_greedy_ensemble = bool(c.oracle_greedy_ensemble)
        self.classifier_oracle_greedy_ensemble_rounds = int(c.oracle_greedy_ensemble_rounds)
        self.classifier_oracle_candidate_pruning = bool(c.oracle_candidate_pruning)
        self.classifier_oracle_candidate_pruning_threshold = float(c.oracle_candidate_pruning_threshold)
        self.classifier_oracle_incumbent_early_stopping = bool(c.oracle_incumbent_early_stopping)
        self.classifier_oracle_behavior_profile = str(c.oracle_behavior_profile)
        self.classifier_oracle_use_per_family_flaml = bool(c.oracle_use_per_family_flaml)
        self.classifier_posthoc_calibration_enabled = bool(c.posthoc_calibration_enabled)
        self.classifier_posthoc_calibration_method = str(c.posthoc_calibration_method)
        self.classifier_posthoc_calibration_fraction = float(c.posthoc_calibration_fraction)
        self.classifier_posthoc_calibration_min_calibration = int(c.posthoc_calibration_min_calibration)
        self.classifier_posthoc_calibration_refinement_stopping = bool(
            c.posthoc_calibration_refinement_stopping
        )
        self.stage2_ratio_augmentation_enabled = bool(c.stage2_ratio_augmentation_enabled)
        self.stage2_ratio_max_features = int(c.stage2_ratio_max_features)
        self.stage2_ratio_selection_method = str(c.stage2_ratio_selection_method)
        self.stage2_ratio_epsilon = float(c.stage2_ratio_epsilon)


@dataclass
class PipelineRunResult:
    dataset_name: str
    seed: int
    n_samples_total: int
    n_features_total: int
    n_train: int
    n_test: int
    n_fs_subset: int

    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    hybrid_score: float
    roc_auc: float
    log_loss: float
    roc_curve_type: str
    roc_auc_source: str
    roc_curve_points: Tuple[Tuple[float, float], ...]
    roc_curves_by_method: Dict[str, Dict[str, Any]]

    selected_features_count: int
    selected_feature_indices_original: Tuple[int, ...]
    model_name: str

    fs_time_sec: float
    dist_time_sec: float
    transform_time_sec: float

    n_dist_features_fitted: int
    n_dist_features_transformed: int
    n_dist_rejected: int
    n_dist_skipped_unreliable: int
    n_dist_skipped_block_cv: int
    n_low_gof_downweighted: int
    mean_dist_stability_weight: float
    cdf_block_gating_time_sec: float
    cdf_block_gating_budget_hit: bool
    cdf_block_gating_blocks_evaluated: int
    cdf_block_gating_blocks_applied: int

    split_indices_train: Tuple[int, ...]
    split_indices_test: Tuple[int, ...]

    distribution_summaries: List[DistributionFitSummary] = field(default_factory=list)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    model_bundle: Dict[str, Any] = field(default_factory=dict)
    run_diagnostics: Dict[str, Any] = field(default_factory=dict)
    classification_fitted_probability_kind: str = "unknown"
    classification_fitted_probability_source: str = "unavailable"
    classification_final_fitted_descriptor: Dict[str, Any] = field(
        default_factory=dict
    )
    resampling_context_fingerprint: str = ""
    fit_context_fingerprint: str = ""
    outer_split_fingerprint: str = ""
    resampling_policy: Dict[str, Any] = field(default_factory=dict)
    leakage_audit: Dict[str, Any] = field(default_factory=dict)
    resampling_trace: Dict[str, Any] = field(default_factory=dict)
    input_schema: Dict[str, Any] = field(default_factory=dict)
    model_input_schema: Dict[str, Any] = field(default_factory=dict)
    selected_feature_schema: Dict[str, Any] = field(default_factory=dict)
    typed_preprocessing: Dict[str, Any] = field(default_factory=dict)
    selector_time_sec: Optional[float] = None


@dataclass
class FittedPipelineComponents:
    """Train-only fitted state consumed by the public sklearn estimator.

    This deliberately contains no held-out metrics, assignments, or prediction
    artifacts.  Model/selector policy is resolved through the configured
    training-only CV path, then the selected model is refit on every supplied
    training row.
    """

    runtime_model: Any
    classes: np.ndarray
    fit_resampling_context: FitResamplingContext | None
    config_snapshot: Dict[str, Any]
    model_name: str
    source_schema: DatasetSchema | None = None
    model_input_schema: DatasetSchema | None = None
    selected_feature_schema: Dict[str, Any] = field(default_factory=dict)
    typed_preprocessor: FoldLocalPreprocessor | None = None
    typed_sparse_dense_max_elements: int = 0
    variance_keep_indices: Tuple[int, ...] = tuple()
    selected_model_input_indices: Tuple[int, ...] = tuple()
    fit_provenance: Dict[str, Any] = field(default_factory=dict)
    last_inference_schema_report: Dict[str, Any] = field(default_factory=dict)
    grouped_identity: GroupedIdentity | None = None

    def __getstate__(self) -> Dict[str, Any]:
        """Preserve the fit fingerprint without serializing row metadata."""
        return {**vars(self), "fit_resampling_context": None}

    def _prepare_input(
        self,
        X: Any,
        *,
        alignment: str = "strict",
    ) -> np.ndarray:
        """Validate and transform one inference matrix without refitting state."""

        checked_X = X
        grouped = validate_grouped_runtime(self.runtime_model, self.source_schema, self.model_input_schema)
        if grouped is not None:
            if self.grouped_identity != grouped:
                raise ValueError("grouped_components_runtime_identity_mismatch")
            if self.source_schema is None or self.model_input_schema is None:
                raise ValueError("grouped_components_missing_schema")
            if not hasattr(X, "columns"):
                raise ValueError("grouped_inference_requires_named_numeric_frame")
            validate_grouped_input(X)
        if self.source_schema is not None:
            aligner = getattr(self.source_schema, "align_inference_input", None)
            if callable(aligner):
                checked_X, report = aligner(X, alignment_mode=alignment)
                self.last_inference_schema_report = dict(report.to_record())
            else:  # Compatibility with bundles produced before the estimator API.
                if str(alignment).strip().lower() != "strict":
                    raise SchemaContractError(
                        "Inference alignment is unavailable for this fitted schema contract."
                    )
                self.source_schema.validate_input(X)
        elif self.typed_preprocessor is not None:
            raise RuntimeError("Typed fitted components are missing their input schema.")

        if self.typed_preprocessor is None:
            return np.asarray(checked_X, dtype=float)

        transformed = self.typed_preprocessor.transform_with_schema(
            checked_X,
            schema=self.source_schema,
            output_mode="numeric",
        )
        if is_sparse_input(transformed.X):
            return guarded_sparse_to_dense(
                transformed.X,
                max_elements=int(self.typed_sparse_dense_max_elements),
                callsite="fitted_estimator_inference",
            ).astype(float, copy=False)
        return np.asarray(transformed.X, dtype=float)

    def transform(self, X: Any, *, batch_labels: Optional[Sequence[Any]] = None, alignment: str = "strict") -> np.ndarray:
        matrix = self._prepare_input(X, alignment=alignment)
        return np.asarray(
            self.runtime_model.transform(matrix, batch_labels=batch_labels, **self._runtime_identity_kwargs()), dtype=float
        )

    def predict(self, X: Any, *, batch_labels: Optional[Sequence[Any]] = None, alignment: str = "strict") -> np.ndarray:
        matrix = self._prepare_input(X, alignment=alignment)
        return np.asarray(
            self.runtime_model.predict(matrix, batch_labels=batch_labels, **self._runtime_identity_kwargs())
        )

    def predict_proba(self, X: Any, *, batch_labels: Optional[Sequence[Any]] = None, alignment: str = "strict") -> np.ndarray:
        matrix = self._prepare_input(X, alignment=alignment)
        return np.asarray(
            self.runtime_model.predict_proba(matrix, batch_labels=batch_labels, **self._runtime_identity_kwargs()),
            dtype=float,
        )

    def _runtime_identity_kwargs(self):
        if self.grouped_identity is None:
            return {}
        return {"feature_ids": self.grouped_identity.model_input_feature_ids}


def _encode_pickle_payload(obj: Any) -> str:
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    packed = zlib.compress(raw, level=6)
    return base64.b64encode(packed).decode("ascii")


def _decode_pickle_payload(payload: str) -> Any:
    text = str(payload or "").strip()
    if not text:
        return None
    packed = base64.b64decode(text.encode("ascii"))
    raw = zlib.decompress(packed)
    return pickle.loads(raw)


class UnsafeLegacyBundleError(ValueError):
    """Raised before any legacy arbitrary-pickle payload is decoded."""


class DFFSReproducibleModel:
    """Legacy trusted-runtime inference helper backed by arbitrary pickle.

    This v1 format is retained only for explicitly trusted local artifacts.  It
    is not a safe interchange format; use the versioned safe bundle codec for
    a supported non-executable inference route.
    """

    schema_version = "1.0"

    def __init__(
        self,
        *,
        n_input_features: int,
        imputer: Any,
        batch_model: Optional[Dict[str, Any]],
        face_meta: Dict[str, Any],
        face_pca: Optional[Any],
        face_lda: Optional[Any],
        ratio_meta: Dict[str, Any],
        scaler_base: Any,
        distribution_plan: Dict[str, Any],
        prefilter_indices: Sequence[int],
        folding_meta: Dict[str, Any],
        folding_transformer: Optional[Any],
        folding_standardize_mean: Optional[np.ndarray],
        folding_standardize_scale: Optional[np.ndarray],
        selector: Any,
        stage2_ratio_meta: Dict[str, Any],
        classifier_model: Any,
        variance_keep_indices: Optional[Sequence[int]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        grouped_identity: GroupedIdentity | None = None,
    ):
        self.n_input_features = int(max(0, n_input_features))
        self.imputer = imputer
        self.batch_model = dict(batch_model or {}) if isinstance(batch_model, dict) else None
        self.face_meta = dict(face_meta or {})
        self.face_pca = face_pca
        self.face_lda = face_lda
        self.ratio_meta = dict(ratio_meta or {})
        self.scaler_base = scaler_base
        self.distribution_plan = dict(distribution_plan or {})
        if grouped_identity is not None:
            checked_indices(prefilter_indices, len(grouped_identity.model_input_feature_ids), name="P")
            checked_indices(variance_keep_indices, len(prefilter_indices), name="V")
        self.prefilter_indices = np.asarray(list(prefilter_indices), dtype=int).ravel()
        self.variance_keep_indices = np.asarray(
            list(variance_keep_indices or tuple()), dtype=int
        ).ravel()
        self.folding_meta = dict(folding_meta or {})
        self.folding_transformer = folding_transformer
        self.folding_standardize_mean = (
            None if folding_standardize_mean is None else np.asarray(folding_standardize_mean, dtype=float).ravel()
        )
        self.folding_standardize_scale = (
            None if folding_standardize_scale is None else np.asarray(folding_standardize_scale, dtype=float).ravel()
        )
        self.selector = selector
        self.stage2_ratio_meta = dict(stage2_ratio_meta or {})
        self.classifier_model = classifier_model
        self.metadata = dict(metadata or {})
        self.grouped_identity = grouped_identity
        # Distribution objects are looked up by family for deterministic CDF transforms.
        self._dist_fitter = DistributionFitter(DistributionFitterConfig())

    @staticmethod
    def _ensure_2d_numeric(X: np.ndarray, *, expected_features: int) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D X, got shape {arr.shape}")
        if int(arr.shape[1]) != int(expected_features):
            raise ValueError(
                f"Expected {int(expected_features)} input features, got {int(arr.shape[1])}."
            )
        return arr

    def _apply_stage1_ratio_features(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        if not bool(self.ratio_meta.get("ratio_features_applied", False)):
            return x
        pairs = list(self.ratio_meta.get("ratio_pairs", []) or [])
        if not pairs:
            return x
        eps = float(self.ratio_meta.get("ratio_epsilon", 1e-6) or 1e-6)
        eps = float(max(1e-12, eps))
        abs_value = bool(self.ratio_meta.get("ratio_abs_value", False))
        include_originals = bool(self.ratio_meta.get("ratio_include_originals", True))

        cols: List[np.ndarray] = []
        for entry in pairs:
            a = int(entry.get("numerator", -1))
            b = int(entry.get("denominator", -1))
            if a < 0 or b < 0 or a >= x.shape[1] or b >= x.shape[1]:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.log((x[:, a] + eps) / (x[:, b] + eps))
            ratio = np.asarray(np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)
            if abs_value:
                ratio = np.abs(ratio)
            cols.append(ratio.reshape(-1, 1))
        if not cols:
            return x
        x_ratio = np.hstack(cols)
        if include_originals:
            return np.hstack([x, x_ratio])
        return x_ratio

    def _apply_distribution_transforms(self, X_model_input: np.ndarray, X_base: np.ndarray) -> np.ndarray:
        x_raw = np.asarray(X_model_input, dtype=float)
        x_out = np.asarray(X_base, dtype=float).copy()
        plan = dict(self.distribution_plan or {})
        features = list(plan.get("feature_plans", []) or [])
        for entry in features:
            if not bool(entry.get("applied", False)):
                continue
            feat_idx = int(entry.get("feature_index", -1))
            if feat_idx < 0 or feat_idx >= x_out.shape[1] or feat_idx >= x_raw.shape[1]:
                continue
            family = str(entry.get("family", "") or "").strip()

            # ── GMM / rank_transform multimodal fallback path ──
            fallback_meta = dict(entry.get("fallback_meta") or {})
            fallback_mode = str(fallback_meta.get("fallback_mode", "") or "").strip().lower()
            if family.startswith("multimodal_fallback_") and fallback_mode:
                mu = float(entry.get("train_mean", 0.0) or 0.0)
                sigma = float(entry.get("train_std", 1.0) or 1.0)
                if not np.isfinite(sigma) or sigma <= 1e-12:
                    sigma = 1.0
                weight = float(entry.get("weight", 1.0) or 1.0)
                data = np.asarray(x_raw[:, feat_idx], dtype=float)

                if fallback_mode == "gmm":
                    components = list(fallback_meta.get("components") or [])
                    if not components:
                        continue
                    means = np.array([float(c["mean"]) for c in components], dtype=float)
                    stds = np.array([float(c["std"]) for c in components], dtype=float)
                    weights_gmm = np.array([float(c["weight"]) for c in components], dtype=float)
                    # Reuse the static mixture CDF → norm.ppf transform
                    cdf_vals = DistributionFeatureSelectionPipeline._mixture_cdf_1d(
                        data, means=means, stds=stds, weights=weights_gmm,
                    )
                    gauss = sps.norm.ppf(cdf_vals)
                elif fallback_mode == "rank_transform":
                    train_sorted_raw = fallback_meta.get("train_sorted")
                    train_sorted = None
                    if train_sorted_raw is not None:
                        try:
                            train_sorted = np.asarray(list(train_sorted_raw), dtype=float).ravel()
                            train_sorted = train_sorted[np.isfinite(train_sorted)]
                        except Exception:
                            train_sorted = None
                    if train_sorted is not None and train_sorted.size > 1:
                        train_sorted = np.sort(train_sorted)
                        n = float(train_sorted.size)
                        left = np.searchsorted(train_sorted, data, side="left")
                        right = np.searchsorted(train_sorted, data, side="right")
                        mid = (np.asarray(left, dtype=float) + np.asarray(right, dtype=float)) / 2.0
                        eps = float(max(1e-8, 0.5 / n))
                        u = np.clip(mid / n, eps, 1.0 - eps)
                    else:
                        ranks = np.argsort(np.argsort(data)).astype(float)
                        n = float(max(1, data.shape[0]))
                        u = np.clip((ranks + 0.5) / n, 1e-8, 1.0 - 1e-8)
                    gauss = sps.norm.ppf(u)
                else:
                    continue

                gauss = np.nan_to_num(np.asarray(gauss, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
                z = ((gauss - mu) / sigma) * weight
                x_out[:, feat_idx] = np.asarray(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)
                continue

            # ── Standard parametric CDF path ──
            params = list(entry.get("params", []) or [])
            if not family or not params:
                continue
            dist_obj = self._dist_fitter._base_distributions.get(family)
            if dist_obj is None:
                continue
            mu = float(entry.get("train_mean", 0.0) or 0.0)
            sigma = float(entry.get("train_std", 1.0) or 1.0)
            if not np.isfinite(sigma) or sigma <= 1e-12:
                sigma = 1.0
            weight = float(entry.get("weight", 1.0) or 1.0)
            data = np.asarray(x_raw[:, feat_idx], dtype=float)
            cdf_vals = dist_obj.cdf(data, *params)
            cdf_vals = np.clip(cdf_vals, 1e-8, 1.0 - 1e-8)
            gauss = sps.norm.ppf(cdf_vals)
            z = ((gauss - mu) / sigma) * weight
            x_out[:, feat_idx] = np.asarray(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)
        return x_out

    def _apply_folding(self, X: np.ndarray) -> np.ndarray:
        return replay_folding(
            X, metadata=self.folding_meta, transformer=self.folding_transformer,
            mean=self.folding_standardize_mean, scale=self.folding_standardize_scale,
        )

    def _apply_variance_keep(self, X: np.ndarray) -> np.ndarray:
        """Replay the train-only variance-floor routing map before selection."""

        x = np.asarray(X, dtype=float)
        keep = np.asarray(self.variance_keep_indices, dtype=int).ravel()
        if keep.size == 0:
            return x
        if np.any(keep < 0) or np.any(keep >= x.shape[1]):
            raise RuntimeError(
                "Variance-floor routing indices are incompatible with the inference matrix."
            )
        if len(set(int(value) for value in keep.tolist())) != int(keep.size):
            raise RuntimeError("Variance-floor routing indices must be unique.")
        return np.asarray(x[:, keep], dtype=float)

    def _apply_stage2_ratio_features(self, X_selected: np.ndarray) -> np.ndarray:
        return replay_stage2_ratios(X_selected, metadata=self.stage2_ratio_meta)

    def transform(self, X: np.ndarray, *, batch_labels: Optional[Sequence[Any]] = None, feature_ids=None) -> np.ndarray:
        grouped = validate_grouped_runtime(self)
        selector_identity_kwargs = {}
        if grouped is not None:
            frame = validate_grouped_input(X, feature_ids)
            if tuple(frame.columns) != grouped.input_feature_ids:
                raise ValueError("grouped_runtime_input_order_mismatch")
            X = frame.to_numpy()
            selector_identity_kwargs = {"feature_ids": grouped.selector_input_feature_ids}
        x = self._ensure_2d_numeric(X, expected_features=self.n_input_features)
        x_imp = np.asarray(MedianStage.from_fitted(self.imputer).transform(x), dtype=float)

        mode = str((self.batch_model or {}).get("mode", "none") or "none").strip().lower()
        if mode != "none":
            if batch_labels is None:
                raise ValueError(
                    "This model bundle uses batch correction; provide `batch_labels` to transform/predict."
                )
            batch_arr = np.asarray(list(batch_labels), dtype=object).ravel()
            if int(batch_arr.size) != int(x_imp.shape[0]):
                raise ValueError(
                    f"batch_labels has {batch_arr.size} rows but X has {x_imp.shape[0]} rows."
                )
            x_imp, _, _ = apply_batch_correction_model(
                x_imp,
                x_imp,
                model=self.batch_model,
                batch_labels_train=batch_arr,
                batch_labels_test=batch_arr,
            )

        x_model_input = x_imp
        if bool(self.face_meta.get("face_projection_applied", False)):
            if self.face_pca is None:
                raise RuntimeError("Face-domain projection was applied during training, but PCA state is missing.")
            x_model_input = np.asarray(self.face_pca.transform(x_model_input), dtype=float)
            mode = str(self.face_meta.get("face_projection_mode", "pca_only") or "pca_only").strip().lower()
            if mode == "pca_lda" and self.face_lda is not None:
                x_model_input = np.asarray(self.face_lda.transform(x_model_input), dtype=float)
            if x_model_input.ndim == 1:
                x_model_input = x_model_input.reshape(-1, 1)

        x_model_input = self._apply_stage1_ratio_features(x_model_input)
        x_base = np.asarray(BaseScaleStage(self.scaler_base).transform(x_model_input), dtype=float)
        dist_plan = dict(self.distribution_plan or {})
        stage_position = str(dist_plan.get("df_stage_position", "before_fs") or "before_fs").strip().lower()
        pre_idx = np.asarray(self.prefilter_indices, dtype=int).ravel()
        if stage_position == "after_fs":
            if pre_idx.size <= 0:
                pre_idx = np.arange(x_base.shape[1], dtype=int)
            x_pref_raw = np.asarray(x_model_input[:, pre_idx], dtype=float)
            x_pref_base = np.asarray(x_base[:, pre_idx], dtype=float)
            source_space = str(dist_plan.get("df_stage_source_space", "prefilter_raw") or "prefilter_raw").strip().lower()
            if source_space == "folded_selector_input":
                # Backward compatibility: older bundles stored the latent-space
                # DF order and therefore require folding before selector replay.
                x_fold = self._apply_folding(x_pref_base)
                x_fold = self._apply_variance_keep(x_fold)
                x_sel = np.asarray(self.selector.transform(x_fold, **selector_identity_kwargs), dtype=float)
                x_sel_raw = np.asarray(x_sel, dtype=float)
                x_sel_base = np.asarray(x_sel, dtype=float)
                x_sel = self._apply_distribution_transforms(x_sel_raw, x_sel_base)
            else:
                x_pref_raw = self._apply_variance_keep(x_pref_raw)
                x_pref_base = self._apply_variance_keep(x_pref_base)
                x_sel = np.asarray(self.selector.transform(x_pref_base, **selector_identity_kwargs), dtype=float)
                selected_idx = None
                if hasattr(self.selector, "get_selected_features_indices"):
                    try:
                        selected_idx = np.asarray(self.selector.get_selected_features_indices(), dtype=int).ravel()
                    except Exception:
                        selected_idx = None
                if selected_idx is None or selected_idx.size != x_sel.shape[1]:
                    x_sel_raw = np.asarray(x_sel, dtype=float)
                    x_sel_base = np.asarray(x_sel, dtype=float)
                else:
                    x_sel_raw = np.asarray(x_pref_raw[:, selected_idx], dtype=float)
                    x_sel_base = np.asarray(x_pref_base[:, selected_idx], dtype=float)
                x_sel = self._apply_distribution_transforms(x_sel_raw, x_sel_base)
                x_sel = self._apply_folding(x_sel)
        else:
            x_trans = self._apply_distribution_transforms(x_model_input, x_base)
            if pre_idx.size <= 0:
                pre_idx = np.arange(x_trans.shape[1], dtype=int)
            x_pref = np.asarray(x_trans[:, pre_idx], dtype=float)
            x_fold = self._apply_folding(x_pref)
            x_fold = self._apply_variance_keep(x_fold)
            x_sel = np.asarray(self.selector.transform(x_fold, **selector_identity_kwargs), dtype=float)
        x_stage2 = self._apply_stage2_ratio_features(x_sel)
        return np.asarray(np.nan_to_num(x_stage2, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)

    def predict(self, X: np.ndarray, *, batch_labels: Optional[Sequence[Any]] = None, feature_ids=None) -> np.ndarray:
        x_t = self.transform(X, batch_labels=batch_labels, feature_ids=feature_ids)
        return np.asarray(self.classifier_model.predict(x_t))

    def predict_proba(self, X: np.ndarray, *, batch_labels: Optional[Sequence[Any]] = None, feature_ids=None) -> np.ndarray:
        x_t = self.transform(X, batch_labels=batch_labels, feature_ids=feature_ids)
        fitted = dict(
            (self.metadata or {}).get("classification_final_fitted_descriptor")
            or {}
        )
        if fitted and (
            str(fitted.get("fitted_probability_kind", "unknown"))
            not in {"native", "calibrated", "score_derived"}
            or str(fitted.get("matrix_observation", "unobserved")) != "passed"
        ):
            raise AttributeError("Model has no admitted fitted probability matrix.")
        if not callable(getattr(self.classifier_model, "predict_proba", None)):
            raise AttributeError("Model does not expose predict_proba.")
        return np.asarray(self.classifier_model.predict_proba(x_t), dtype=float)

    def _inference_selector(self):
        """Detach fit-only split state without changing the live selector.

        Grouping the rows and grouping correlated columns are independent.
        Either a plain selector or one behind a post-selection cap can hold
        a local split provider. Inference uses only its fitted feature maps.
        """
        selector = self.selector
        base = getattr(selector, "base_selector", None)
        fitted = selector if base is None else base
        if isinstance(fitted, _CANONICAL_FEATURE_SELECTOR):
            detached = copy.copy(fitted)
            detached._reset_scoring_context()
            # Even ordinary IID fits cache the transformed rows and targets.
            # These are only used to score candidate features during fit.
            detached._score_cache = None
        elif getattr(fitted, "_resampling_plan_provider", None) is not None:
            detached = copy.copy(fitted)
            detached._resampling_plan_provider = None
        else:
            return selector
        if base is None:
            return detached
        wrapper = copy.copy(selector)
        wrapper.base_selector = detached
        return wrapper

    def __getstate__(self) -> Dict[str, Any]:
        """Use the same inference state when a trusted caller saves the estimator."""
        state = vars(self).copy()
        state["selector"] = self._inference_selector()
        return state

    def to_json_dict(self) -> Dict[str, Any]:
        grouped = validate_grouped_runtime(self)
        selector_payload = self._inference_selector()
        return {
            "schema_version": self.schema_version,
            "artifact_type": "df_fs_model_bundle",
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "metadata": _json_safe(dict(self.metadata or {})),
            "n_input_features": int(self.n_input_features),
            "grouped_identity": None if grouped is None else grouped.to_record(),
            "inference_contract": {
                "same_column_order_required": True,
                "column_identifier_mode": "index" if grouped is None else "supplied_named",
                "named_input_required": grouped is not None,
                "batch_labels_required": bool(
                    str((self.batch_model or {}).get("mode", "none") or "none").strip().lower() != "none"
                ),
            },
            "stages": {
                "face_projection": _json_safe(self.face_meta),
                "ratio_stage1": _json_safe(self.ratio_meta),
                "distribution_stage": _json_safe(self.distribution_plan),
                "folding_stage": _json_safe(self.folding_meta),
                "stage2_ratio": _json_safe(self.stage2_ratio_meta),
                "prefilter_indices": [int(i) for i in np.asarray(self.prefilter_indices, dtype=int).ravel().tolist()],
                "variance_keep_indices": [
                    int(i)
                    for i in np.asarray(
                        self.variance_keep_indices, dtype=int
                    ).ravel().tolist()
                ],
            },
            "serialization": {
                "format": "pickle+zlib+base64",
                "trust_mode": "legacy_unsafe_pickle",
                "trusted_legacy_pickle_required": True,
                "imputer": _encode_pickle_payload(self.imputer),
                "batch_model": _encode_pickle_payload(self.batch_model),
                "face_pca": _encode_pickle_payload(self.face_pca),
                "face_lda": _encode_pickle_payload(self.face_lda),
                "scaler_base": _encode_pickle_payload(self.scaler_base),
                "folding_transformer": _encode_pickle_payload(self.folding_transformer),
                "folding_standardize_mean": _encode_pickle_payload(self.folding_standardize_mean),
                "folding_standardize_scale": _encode_pickle_payload(self.folding_standardize_scale),
                "selector": _encode_pickle_payload(selector_payload),
                "classifier_model": _encode_pickle_payload(self.classifier_model),
            },
        }

    @classmethod
    def from_json_dict(
        cls,
        payload: Dict[str, Any],
        *,
        trusted_legacy_pickle: bool = False,
    ) -> "DFFSReproducibleModel":
        """Load v1 state only after an explicit local-trust decision."""

        # This is a security boundary before any pickle payload is decoded.
        # Do not coerce values here: strings such as "false" and integers such
        # as 1 are truthy but are not an explicit caller trust decision.
        if trusted_legacy_pickle is not True:
            raise UnsafeLegacyBundleError(
                "Legacy DFFS bundles embed arbitrary pickle and are unsafe to load by "
                "default. Re-run with trusted_legacy_pickle=True only for an artifact "
                "you explicitly trust."
            )
        ser = dict(payload.get("serialization") or {})
        meta = dict(payload.get("metadata") or {})
        stages = dict(payload.get("stages") or {})
        model = cls(
            n_input_features=int(payload.get("n_input_features", 0) or 0),
            imputer=_decode_pickle_payload(str(ser.get("imputer", ""))),
            batch_model=_decode_pickle_payload(str(ser.get("batch_model", ""))),
            face_meta=dict(stages.get("face_projection") or {}),
            face_pca=_decode_pickle_payload(str(ser.get("face_pca", ""))),
            face_lda=_decode_pickle_payload(str(ser.get("face_lda", ""))),
            ratio_meta=dict(stages.get("ratio_stage1") or {}),
            scaler_base=_decode_pickle_payload(str(ser.get("scaler_base", ""))),
            distribution_plan=dict(stages.get("distribution_stage") or {}),
            prefilter_indices=list(stages.get("prefilter_indices") or []),
            variance_keep_indices=list(stages.get("variance_keep_indices") or []),
            folding_meta=dict(stages.get("folding_stage") or {}),
            folding_transformer=_decode_pickle_payload(str(ser.get("folding_transformer", ""))),
            folding_standardize_mean=_decode_pickle_payload(str(ser.get("folding_standardize_mean", ""))),
            folding_standardize_scale=_decode_pickle_payload(str(ser.get("folding_standardize_scale", ""))),
            selector=_decode_pickle_payload(str(ser.get("selector", ""))),
            stage2_ratio_meta=dict(stages.get("stage2_ratio") or {}),
            classifier_model=_decode_pickle_payload(str(ser.get("classifier_model", ""))),
            metadata=meta,
            grouped_identity=(None if payload.get("grouped_identity") is None else GroupedIdentity.from_record(payload["grouped_identity"])),
        )
        validate_grouped_runtime(model)
        model.metadata["legacy_load_trust"] = {
            "trusted_legacy_pickle": True,
            "serialization_format": str(ser.get("format", "pickle+zlib+base64")),
        }
        return model


def load_df_fs_model_bundle(
    path: str,
    *,
    trusted_legacy_pickle: bool = False,
) -> DFFSReproducibleModel:
    import json

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return DFFSReproducibleModel.from_json_dict(
        payload,
        trusted_legacy_pickle=trusted_legacy_pickle,
    )


def _serialize_distribution_summary(summary: DistributionFitSummary) -> Dict[str, Any]:
    return _dist_summary_to_dict(summary)


def _crps_uq_decompose_gaussian_ensemble(
    means: Sequence[float],
    stds: Sequence[float],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[float, float, float]:
    """Decompose a Gaussian mixture using the configured absolute-moment helper."""
    return decompose_gaussian_ensemble(
        means, stds, weights, expected_abs=_gaussian_expected_abs
    )


class DistributionFitter(FamilySelection):
    """Wrapper around UnifiedDistributionSelectorV6 with auditing and diagnostics."""

    # Resolve public constructors at call time, including on an existing fitter.
    @staticmethod
    def _support_profile(**values):
        return SupportProfile(**values)

    @staticmethod
    def _audit_report(**values):
        return DataAuditReport(**values)

    @staticmethod
    def _distribution_selector(**options):
        return UnifiedDistributionSelectorV6(**options)

    @staticmethod
    def _distribution_summary(**values):
        return DistributionFitSummary(**values)

    @staticmethod
    def _decompose_uncertainty(means, stds, weights):
        return _crps_uq_decompose_gaussian_ensemble(means, stds, weights=weights)

    def __init__(self, config: Optional[DistributionFitterConfig] = None):
        self.config = config or DistributionFitterConfig()
        family_set = str(getattr(self.config, "family_set", "v6") or "v6").strip().lower()
        if family_set in {"flex", "flexible", "v6_flex"}:
            self._base_distributions = UnifiedDistributionSelectorV6._get_flex_distributions()
        elif family_set in {"extended", "v6_extended", "ext"}:
            self._base_distributions = UnifiedDistributionSelectorV6._get_extended_distributions()
        else:
            self._base_distributions = UnifiedDistributionSelectorV6._get_default_distributions()

        # Budget-dependent defaults.
        if self.config.compute_budget == "fast":
            self.config.use_cv = False
            self.config.use_lrt = False
        elif self.config.compute_budget == "thorough":
            self.config.use_cv = True
            self.config.use_lrt = True


def _scope_pipeline_sklearn_n_jobs(method):
    """Bind the configured worker cap for one pipeline call only."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        n_jobs = resolve_sklearn_n_jobs(getattr(self.config, "n_jobs", 1))
        with sklearn_n_jobs_scope(n_jobs):
            return method(self, *args, **kwargs)

    return wrapped


class DistributionFeatureSelectionPipeline(
    InputPreparation,
    SplitPreparation,
    RoutingStage,
    RepresentationStage,
    DistributionStage,
    SelectionStage,
    ClassificationStage,
    NativeClassification,
    ClassifierMetrics,
    ArtifactReporting,
):
    """Integrated DF+FS pipeline with strict leakage-safe protocol."""

    def __init__(self, config: Optional[DFFSConfig] = None):
        self.config = config or DFFSConfig()
        _warn_deprecated_df_fastpath_config(self.config)
        self.dist_fitter = DistributionFitter(self.config.dist_config)
        self._warned_missing_model_backends: Set[str] = set()
        self._last_distribution_plan: Dict[str, Any] = {}
        self._last_face_projection_state: Dict[str, Any] = {}
        self._last_folding_state: Dict[str, Any] = {}

    # Keep constructor lookups on this facade so subclasses and existing
    # callers can replace a factory without changing a stage's dependencies.
    @staticmethod
    def _new_pipeline(config):
        return DistributionFeatureSelectionPipeline(config)

    @staticmethod
    def _selector_class():
        return _load_feature_selector_cls()

    @staticmethod
    def _fixed_selector(selected_indices, base_selector=None):
        return _FixedIndexFeatureSelector(selected_indices, base_selector=base_selector)

    @staticmethod
    def _identity_selector(width):
        return _IdentityFeatureSelector(width)

    def _fit_numeric_suffix(self, **kwargs):
        return fit_numeric_candidate_suffix(self, **kwargs)

    @staticmethod
    def _fit_estimator(model, X, y, sample_weight=None):
        return fit_estimator_with_sample_weight(model, X, y, sample_weight=sample_weight)

    @staticmethod
    def _stratified_folds(**options):
        return StratifiedKFold(**options)

    @staticmethod
    def _stratified_shuffle(**options):
        return StratifiedShuffleSplit(**options)

    @staticmethod
    def _sample_fs_indices(
        y_train: np.ndarray,
        fs_fraction: float,
        seed: int,
        use_balanced: bool = True,
        min_per_class: int = 2,
    ) -> np.ndarray:
        return sample_fs_indices(
            y_train, fs_fraction, seed, use_balanced, min_per_class,
            splitter_type=StratifiedShuffleSplit,
        )

    @staticmethod
    def _batch_metadata(context, labels_present):
        return _batch_resampling_metadata(context, labels_present)

    @staticmethod
    def _screening_mode(mode, *, warn_deprecated=False):
        return _canonicalize_sparse_screening_mode(mode, warn_deprecated=warn_deprecated)

    @staticmethod
    def _distribution_record(summary):
        return _serialize_distribution_summary(summary)

    # These signatures refer to types defined on this module. Keep them here
    # so runtime annotation readers do not depend on a circular stage import.
    def _resolve_meta_learning_runtime_config(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Tuple[Optional[DFFSConfig], Dict[str, Any]]:
        return super()._resolve_meta_learning_runtime_config(X_train, y_train)

    def _capture_nested_pairing_fold(
        self,
        *,
        candidate_name: str,
        fold_index: int,
        raw_context: _NestedPairingRawContext,
        split: Any,
        resolved_fold_plan: ResolvedSplitPlan,
        result: PipelineRunResult,
        prediction_capture: Mapping[str, Any],
    ) -> _NestedPairingFoldCapture:
        return super()._capture_nested_pairing_fold(
            candidate_name=candidate_name,
            fold_index=fold_index,
            raw_context=raw_context,
            split=split,
            resolved_fold_plan=resolved_fold_plan,
            result=result,
            prediction_capture=prediction_capture,
        )

    def _fit_components(
        self,
        X: Any,
        y: np.ndarray,
        dataset_name: str = "dataset",
        seed: Optional[int] = None,
        batch_labels: Optional[Sequence[Any]] = None,
        *,
        sample_weight: Optional[Sequence[float]] = None,
        schema: DatasetSchema | None = None,
        resampling_context: Optional[FitResamplingContext] = None,
        feature_ids: Optional[Sequence[str]] = None,
        _classifier_fold_validation: Optional[np.ndarray] = None,
        _classifier_fold_batches: Optional[Sequence[Any]] = None,
    ) -> FittedPipelineComponents | NumericClassifierFold:
        """Fit reusable state on all supplied rows without evaluation artifacts.

        ``X_apply`` below is an inference transform view of the *same* training
        matrix unless an inner classifier fold supplies raw validation features.
        In that case only the two numeric representations are returned and the
        caller owns classifier fitting. The apply view has no labels and is never used
        for metrics or policy selection.  Selector and classifier policy are
        chosen exclusively by their configured training-only CV routines.
        """
        return fit_training_rows(
            self,
            X=X,
            y=y,
            dataset_name=dataset_name,
            seed=seed,
            batch_labels=batch_labels,
            sample_weight=sample_weight,
            schema=schema,
            resampling_context=resampling_context,
            feature_ids=feature_ids,
            _classifier_fold_validation=_classifier_fold_validation,
            _classifier_fold_batches=_classifier_fold_batches,
            runtime_model_type=DFFSReproducibleModel,
            result_type=FittedPipelineComponents,
        )

    @_scope_pipeline_sklearn_n_jobs
    def run(
        self,
        X: Any,
        y: np.ndarray,
        dataset_name: str = "dataset",
        seed: Optional[int] = None,
        batch_labels: Optional[Sequence[Any]] = None,
        *,
        sample_weight: Optional[Sequence[float]] = None,
        schema: DatasetSchema | None = None,
        resampling_context: Optional[FitResamplingContext] = None,
        supplied_split_id: Optional[str] = None,
        capture_artifacts: bool = False,
        capture_diagnostics: bool = False,
        feature_ids: Optional[Sequence[str]] = None,
    ) -> PipelineRunResult:
        X, grouped_ids = self._grouped_boundary(X, feature_ids=feature_ids, schema=schema)
        if grouped_ids is not None and np.ma.isMaskedArray(y):
            raise ValueError("grouped_masked_target_unsupported")
        seed = int(self.config.random_seed if seed is None else seed)
        typed_requested = self._typed_frontend_requested(X, schema=schema)
        input_schema: DatasetSchema | None = None
        if typed_requested:
            input_schema = infer_dataset_schema(X, schema=schema)
            n_rows = int(X.shape[0])
            n_columns = int(X.shape[1])
            if n_columns != int(input_schema.n_features):
                raise SchemaContractError(
                    "Input width does not match the resolved typed input schema."
                )
            X_arr: np.ndarray | None = None
        else:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim != 2:
                raise ValueError(f"Expected 2D X, got shape {X_arr.shape}")
            n_rows = int(X_arr.shape[0])
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            y_arr = y_arr.ravel()
        if int(y_arr.size) != n_rows:
            raise ValueError(f"y has {y_arr.size} rows but X has {n_rows}.")
        supplied_sample_weights = coerce_sample_weights(
            sample_weight,
            n_rows=n_rows,
            field_name="sample_weight",
        )
        batch_arr: Optional[np.ndarray]
        if batch_labels is None:
            batch_arr = None
        else:
            batch_arr = np.asarray(list(batch_labels), dtype=object).ravel()
            if int(batch_arr.size) != n_rows:
                raise ValueError(
                    f"batch_labels has {batch_arr.size} rows but X has {n_rows}."
                )

        if resampling_context is None:
            full_context = FitResamplingContext(
                n_rows=n_rows,
                batch_ids=(
                    tuple()
                    if batch_arr is None
                    else tuple(batch_arr.tolist())
                ),
                sample_weights=supplied_sample_weights,
                policy=ResamplingPolicy(kind="iid"),
            )
        else:
            full_context = ensure_fit_resampling_context(
                resampling_context,
                n_rows=n_rows,
            )
            if supplied_sample_weights:
                if not full_context.sample_weights:
                    raise ResamplingContractError(
                        "sample_weight was supplied separately but the resampling "
                        "context has no aligned sample_weights vector.",
                        code="sample_weight_context_missing",
                        diagnostics={"n_rows": n_rows},
                    )
                if tuple(full_context.sample_weights) != tuple(supplied_sample_weights):
                    raise ResamplingContractError(
                        "sample_weight does not match resampling_context.sample_weights.",
                        code="sample_weight_context_mismatch",
                        diagnostics={"n_rows": n_rows},
                    )
            if batch_arr is not None and full_context.batch_ids:
                context_batch_keys = tuple(
                    typed_scalar_key(value) for value in full_context.batch_ids
                )
                supplied_batch_keys = tuple(
                    typed_scalar_key(value) for value in batch_arr.tolist()
                )
                if context_batch_keys != supplied_batch_keys:
                    raise ResamplingContractError(
                        "batch_labels and resampling_context.batch_ids describe different row metadata.",
                        code="batch_identity_mismatch",
                        diagnostics={"n_rows": n_rows},
                    )

        outer_plan = self._resolve_outer_split_plan(
            y_arr,
            seed=seed,
            resampling_context=full_context,
            supplied_split_id=supplied_split_id,
        )
        train_idx = np.asarray(outer_plan.primary.train_indices, dtype=int)
        test_idx = np.asarray(outer_plan.primary.test_indices, dtype=int)

        return self.run_pre_split(
            X_train=(
                self._take_input_rows(X, train_idx)
                if typed_requested or grouped_ids is not None
                else X_arr[train_idx]
            ),
            y_train=y_arr[train_idx],
            X_test=(
                self._take_input_rows(X, test_idx)
                if typed_requested or grouped_ids is not None
                else X_arr[test_idx]
            ),
            y_test=y_arr[test_idx],
            dataset_name=dataset_name,
            seed=seed,
            split_indices_train=train_idx,
            split_indices_test=test_idx,
            batch_labels_train=(
                None
                if batch_arr is None
                else np.asarray(batch_arr[train_idx], dtype=object)
            ),
            batch_labels_test=(
                None
                if batch_arr is None
                else np.asarray(batch_arr[test_idx], dtype=object)
            ),
            sample_weight_train=(
                None
                if not full_context.sample_weights
                else np.asarray(full_context.sample_weights, dtype=float)[train_idx]
            ),
            sample_weight_test=(
                None
                if not full_context.sample_weights
                else np.asarray(full_context.sample_weights, dtype=float)[test_idx]
            ),
            schema=input_schema,
            resampling_context=full_context,
            resolved_outer_split=outer_plan,
            capture_artifacts=bool(capture_artifacts),
            capture_diagnostics=bool(capture_diagnostics),
        )

    def fit_multiomics(self, X, y, *, feature_budgets, fusion="late", transforms=None,
                       annotation_groups=None, penalty_factors=None, cv=5, resampling_context=None):
        """Fit a raw-assay classifier using the configured named feature blocks.

        Use the returned model's predict or predict_proba methods on new rows
        with the same columns. Missing assays are all-NaN blocks. The late
        fusion path fits each block's supervised selector inside each inner
        training split, then trains the final experts on all eligible fit rows.
        """
        from .multiomics import MultiOmicsClassifier

        model = MultiOmicsClassifier(
            self.config.multiomics_feature_blocks, feature_budgets, fusion=fusion,
            transforms=transforms, annotation_groups=annotation_groups,
            penalty_factors=penalty_factors, cv=cv, random_state=self.config.random_seed,
        )
        return model.fit(X, y, resampling_context=resampling_context)

    def run_pre_split(
        self,
        X_train: Any,
        y_train: np.ndarray,
        X_test: Any,
        y_test: np.ndarray,
        dataset_name: str = "dataset",
        seed: Optional[int] = None,
        split_indices_train: Optional[Sequence[int]] = None,
        split_indices_test: Optional[Sequence[int]] = None,
        batch_labels_train: Optional[Sequence[Any]] = None,
        batch_labels_test: Optional[Sequence[Any]] = None,
        *,
        sample_weight_train: Optional[Sequence[float]] = None,
        sample_weight_test: Optional[Sequence[float]] = None,
        schema: DatasetSchema | None = None,
        resampling_context: Optional[FitResamplingContext] = None,
        resolved_outer_split: Optional[ResolvedSplitPlan] = None,
        capture_artifacts: bool = False,
        capture_diagnostics: bool = False,
        _meta_learning_resolution: Optional[Dict[str, Any]] = None,
        _capture_evaluation_predictions: bool = False,
        _evaluation_prediction_sink: Optional[Any] = None,
        _nested_pairing_reentrancy: bool = False,
        feature_ids: Optional[Sequence[str]] = None,
    ) -> PipelineRunResult:
        """Run DF+FS pipeline on an explicit train/test split.

        This is primarily used for protocol overlays (e.g., repeated nested CV audits)
        where the caller controls the split and the pipeline must not re-split.

        """
        return evaluate_partition(
            self,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            dataset_name=dataset_name,
            seed=seed,
            split_indices_train=split_indices_train,
            split_indices_test=split_indices_test,
            batch_labels_train=batch_labels_train,
            batch_labels_test=batch_labels_test,
            sample_weight_train=sample_weight_train,
            sample_weight_test=sample_weight_test,
            schema=schema,
            resampling_context=resampling_context,
            resolved_outer_split=resolved_outer_split,
            capture_artifacts=capture_artifacts,
            capture_diagnostics=capture_diagnostics,
            _meta_learning_resolution=_meta_learning_resolution,
            _capture_evaluation_predictions=_capture_evaluation_predictions,
            _evaluation_prediction_sink=_evaluation_prediction_sink,
            _nested_pairing_reentrancy=_nested_pairing_reentrancy,
            feature_ids=feature_ids,
            runtime_model_type=DFFSReproducibleModel,
            result_type=PipelineRunResult,
        )

    @staticmethod
    def _safe_log_loss(
        model: Any,
        X_eval: np.ndarray,
        y_true: np.ndarray,
        descriptor: Optional[FittedClassifierDescriptor] = None,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> float:
        value, _ = DistributionFeatureSelectionPipeline._safe_log_loss_with_meta(
            model,
            X_eval,
            y_true,
            descriptor,
            sample_weight=sample_weight,
        )
        return float(value)

    def _classification_cfg(self) -> ClassificationConfig:
        cfg = getattr(self.config, "classification", None)
        if isinstance(cfg, ClassificationConfig):
            return cfg
        return ClassificationConfig(
            selection_mode=str(getattr(self.config, "classification_selection_mode", "legacy") or "legacy"),
            backend=str(getattr(self.config, "classification_backend", "sklearn") or "sklearn"),
            flaml_time_budget=int(getattr(self.config, "flaml_time_budget", 60) or 60),
            optuna_time_budget=int(getattr(self.config, "optuna_time_budget", 120) or 120),
            optuna_n_trials=int(getattr(self.config, "optuna_n_trials", 25) or 25),
            model_candidates=tuple(getattr(self.config, "model_candidates", ("lr", "svm_rbf"))),
            include_elastic_net_model=bool(getattr(self.config, "include_elastic_net_model", False)),
            include_rf_model=bool(getattr(self.config, "include_rf_model", False)),
            include_knn_model=bool(getattr(self.config, "include_knn_model", False)),
            include_svm_linear_model=bool(getattr(self.config, "include_svm_linear_model", False)),
            include_dlda_model=bool(getattr(self.config, "include_dlda_model", False)),
            include_nsc_model=bool(getattr(self.config, "include_nsc_model", False)),
            include_pls_da_model=bool(getattr(self.config, "include_pls_da_model", False)),
            include_gpc_model=bool(getattr(self.config, "include_gpc_model", False)),
            include_nb_model=bool(getattr(self.config, "include_nb_model", False)),
            include_vote_ensemble_model=bool(getattr(self.config, "include_vote_ensemble_model", False)),
            include_rp_ensemble_model=bool(getattr(self.config, "include_rp_ensemble_model", False)),
            include_dbda_model=bool(getattr(self.config, "include_dbda_model", False)),
            include_gqda_model=bool(getattr(self.config, "include_gqda_model", False)),
            include_bc_svm_linear_model=bool(getattr(self.config, "include_bc_svm_linear_model", False)),
            include_sglnn_model=bool(getattr(self.config, "include_sglnn_model", False)),
            include_xgb_model=bool(getattr(self.config, "include_xgb_model", False)),
            include_lgbm_model=bool(getattr(self.config, "include_lgbm_model", False)),
            include_extra_tree_model=bool(getattr(self.config, "include_extra_tree_model", False)),
            include_catboost_model=bool(getattr(self.config, "include_catboost_model", False)),
            include_tabpfn_model=bool(getattr(self.config, "include_tabpfn_model", False)),
            native_categorical_stage2_enabled=bool(
                getattr(self.config, "native_categorical_stage2_enabled", False)
            ),
            native_categorical_stage2_estimator=str(
                getattr(self.config, "native_categorical_stage2_estimator", "") or ""
            ),
            lr_max_iter=int(getattr(self.config, "model_cv_lr_max_iter", 10000) or 10000),
            stage2_scoring=getattr(self.config, "model_cv_scoring", "balanced_accuracy"),
            stage2_representation_scope=getattr(self.config, "model_cv_representation_scope", "conditional"),
            stage2_allocation=getattr(self.config, "model_cv_allocation", "legacy"),
            stage2_selection_rule=getattr(self.config, "model_cv_selection_rule", "mean"),
            stage2_paired_margin=getattr(self.config, "model_cv_paired_margin", 0.0),
            use_hybrid_score=bool(getattr(self.config, "model_cv_use_hybrid_score", False)),
            hybrid_balanced_weight=float(getattr(self.config, "model_cv_balanced_weight", 0.6) or 0.6),
            hybrid_macro_f1_weight=float(getattr(self.config, "model_cv_macro_f1_weight", 0.4) or 0.4),
            runtime_containment_enabled=bool(
                getattr(self.config, "model_cv_runtime_containment_enabled", False)
            ),
            runtime_max_candidates=int(getattr(self.config, "model_cv_runtime_max_candidates", 0) or 0),
            runtime_high_p_over_n_threshold=float(
                getattr(self.config, "model_cv_runtime_high_p_over_n_threshold", 40.0) or 40.0
            ),
            runtime_high_class_threshold=int(
                getattr(self.config, "model_cv_runtime_high_class_threshold", 6) or 6
            ),
            runtime_min_class_count_threshold=int(
                getattr(self.config, "model_cv_runtime_min_class_count_threshold", 12) or 12
            ),
            enable_svc_probability=bool(
                getattr(self.config, "model_cv_enable_svc_probability", False)
            ),
            oracle_k=int(getattr(self.config, "classifier_oracle_k", 1) or 1),
            oracle_weighting_mode=str(
                getattr(self.config, "classifier_oracle_weighting_mode", "tritrust") or "tritrust"
            ),
            oracle_include_robustness=bool(
                getattr(self.config, "classifier_oracle_include_robustness", True)
            ),
            oracle_include_complexity=bool(
                getattr(self.config, "classifier_oracle_include_complexity", True)
            ),
            oracle_include_calibration=bool(
                getattr(self.config, "classifier_oracle_include_calibration", True)
            ),
            oracle_include_worst_class_recall=bool(
                getattr(self.config, "classifier_oracle_enable_worst_class", True)
            ),
            oracle_include_james_stein=bool(
                getattr(self.config, "classifier_oracle_include_james_stein", True)
            ),
            oracle_complexity_shrinkage=bool(
                getattr(self.config, "classifier_oracle_complexity_shrinkage", False)
            ),
            oracle_include_cvar=bool(
                getattr(self.config, "classifier_oracle_include_cvar", False)
            ),
            oracle_cvar_alpha=float(
                getattr(self.config, "classifier_oracle_cvar_alpha", 0.33) or 0.33
            ),
            oracle_use_dynamic_complexity=bool(
                getattr(self.config, "classifier_oracle_use_dynamic_complexity", False)
            ),
            oracle_portfolio_diversity=bool(
                getattr(self.config, "classifier_oracle_portfolio_diversity", False)
            ),
            oracle_portfolio_overlap_threshold=float(
                getattr(self.config, "classifier_oracle_portfolio_overlap_threshold", 0.75) or 0.75
            ),
            oracle_portfolio_corr_threshold=float(
                getattr(self.config, "classifier_oracle_portfolio_corr_threshold", 0.85) or 0.85
            ),
            oracle_enable_hoeffding_racing=bool(
                getattr(self.config, "classifier_oracle_enable_hoeffding_racing", True)
            ),
            oracle_hoeffding_delta=float(
                getattr(self.config, "classifier_oracle_hoeffding_delta", 0.10) or 0.10
            ),
            oracle_enable_bbc=bool(getattr(self.config, "classifier_oracle_enable_bbc", True)),
            oracle_bbc_bootstrap_rounds=int(
                getattr(self.config, "classifier_oracle_bbc_bootstrap_rounds", 200) or 200
            ),
            oracle_bbc_ci_level=float(
                getattr(self.config, "classifier_oracle_bbc_ci_level", 0.90) or 0.90
            ),
            oracle_enable_ensemble=bool(
                getattr(self.config, "classifier_oracle_enable_ensemble", False)
            ),
            oracle_use_per_family_flaml=bool(
                getattr(self.config, "classifier_oracle_use_per_family_flaml", True)
            ),
            posthoc_calibration_enabled=bool(
                getattr(self.config, "classifier_posthoc_calibration_enabled", False)
            ),
            posthoc_calibration_method=str(
                getattr(self.config, "classifier_posthoc_calibration_method", "sigmoid") or "sigmoid"
            ),
            posthoc_calibration_fraction=float(
                getattr(self.config, "classifier_posthoc_calibration_fraction", 0.20) or 0.20
            ),
            posthoc_calibration_min_calibration=int(
                getattr(self.config, "classifier_posthoc_calibration_min_calibration", 20) or 20
            ),
            posthoc_calibration_refinement_stopping=bool(
                getattr(self.config, "classifier_posthoc_calibration_refinement_stopping", True)
            ),
            stage2_ratio_augmentation_enabled=bool(
                getattr(self.config, "stage2_ratio_augmentation_enabled", False)
            ),
            stage2_ratio_max_features=int(
                getattr(self.config, "stage2_ratio_max_features", 16) or 16
            ),
            stage2_ratio_selection_method=str(
                getattr(self.config, "stage2_ratio_selection_method", "correlation") or "correlation"
            ),
            stage2_ratio_epsilon=float(
                getattr(self.config, "stage2_ratio_epsilon", 1e-6) or 1e-6
            ),
            conformal_enabled=bool(
                getattr(self.config, "classifier_conformal_enabled", False)
            ),
            conformal_alpha=float(
                getattr(self.config, "classifier_conformal_alpha", 0.10) or 0.10
            ),
            conformal_calibration_fraction=float(
                getattr(self.config, "classifier_conformal_calibration_fraction", 0.25) or 0.25
            ),
            conformal_min_calibration=int(
                getattr(self.config, "classifier_conformal_min_calibration", 20) or 20
            ),
            conformal_output_sets=bool(
                getattr(self.config, "classifier_conformal_output_sets", False)
            ),
            n_jobs=resolve_sklearn_n_jobs(getattr(self.config, "n_jobs", 1)),
        )

    def _build_xgb_model(self, y_train: np.ndarray, seed: int):
        if _XGBClassifier is None:
            return None, "optional dependency unavailable"
        n_classes = int(np.unique(np.asarray(y_train)).size)
        params: Dict[str, Any] = {
            "n_estimators": 220,
            "max_depth": 5,
            "learning_rate": 0.06,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": 1,
            "tree_method": "hist",
            "verbosity": 0,
            "use_label_encoder": False,
        }
        if n_classes <= 2:
            params["objective"] = "binary:logistic"
            params["eval_metric"] = "logloss"
        else:
            params["objective"] = "multi:softprob"
            params["num_class"] = n_classes
            params["eval_metric"] = "mlogloss"
        try:
            return _XGBClassifier(**params), None
        except Exception as exc:
            return None, self._format_optional_candidate_failure(exc)

    def _build_tabpfn_model(self, seed: int):
        try:
            # Probe the optional comparator before loading the torch runtime.
            from tabpfn import TabPFNClassifier  # isort: skip
            import torch
        except ImportError:
            return None, "optional dependency unavailable"
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch allows this limit to be set only before parallel work starts.
            pass
        # Force CPU device when no NVIDIA GPU is present to avoid
        # cuBLAS initialisation deadlock in loky workers.
        _device = "auto" if _HAS_NVIDIA_GPU else "cpu"
        attempts: List[Dict[str, Any]] = [
            {"random_state": seed, "device": _device},
            {"device": _device},
            {"random_state": seed},
            {},
        ]
        last_failure_reason: Optional[str] = None
        for kwargs in attempts:
            try:
                candidate = TabPFNClassifier(**kwargs)
                if kwargs.get("device") is not None:
                    try:
                        setattr(
                            candidate,
                            "_tabnetics_requested_device",
                            str(kwargs["device"]),
                        )
                    except Exception:
                        pass
                return candidate, None
            except TypeError as exc:
                last_failure_reason = self._format_optional_candidate_failure(exc)
                continue
            except Exception as exc:
                last_failure_reason = self._format_optional_candidate_failure(exc)
                continue
        return None, str(last_failure_reason or "constructor_rejected_all_attempts")

    @staticmethod
    def _timer() -> float:
        # Isolated method for easier testing/mocking if needed.
        import time

        return float(time.perf_counter())
