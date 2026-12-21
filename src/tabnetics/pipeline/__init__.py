"""Stable DF+FS pipeline surface with the promoted leakage-safe FS->DF workflow (``df_stage_position="after_fs"``), so distribution fitting operates on the feature space that survives selection rather than the full raw matrix."""

from tabnetics.classification.conformal_risk import DensityRatioProvenance
from tabnetics.classification.risk_policy import RiskPolicy, RiskPrediction

from .balancing import (
    TRAINING_BALANCE_METHODS,
    TRAINING_BALANCE_SCHEMA_VERSION,
    TrainingBalanceContractError,
    TrainingBalanceProvenance,
    TrainingBalanceResult,
    apply_training_balance,
)
from .bundle import (
    SAFE_DFFS_BUNDLE_ARTIFACT,
    SAFE_DFFS_BUNDLE_SCHEMA_VERSION,
    SAFE_DFFS_BUNDLE_TRUST_MODE,
    SAFE_DFFS_ROUTE_ID,
    DFFSSafeBundleError,
    SafeBundleIntegrityError,
    SafeBundleSchemaError,
    SafeDFFSInferenceModel,
    UnsupportedSafeBundleStateError,
    create_safe_dffs_bundle,
    load_safe_dffs_bundle,
)
from .config import (
    ClassificationConfig,
    DFFSConfig,
    DistributionFitterConfig,
    TrainingBalanceConfig,
)
from .estimator import DFFSClassifier
from .joint_bundle import JointViewPredictor, load_joint_view_bundle
from .joint_calibration import (
    JOINT_CALIBRATION_PURPOSE,
    JOINT_CROSS_CALIBRATION_PURPOSE,
    CalibratedJointViewClassifier,
    CalibratedJointViewPredictor,
    CrossFittedJointViewClassifier,
    load_calibrated_joint_view_bundle,
)
from .joint_views import JOINT_VIEW_PURPOSE, JointViewClassifier
from .multiomics import MultiOmicsClassifier
from .outcome_bundle import load_outcome_bundle
from .outcome_evaluation import (
    TaskEvaluation,
    evaluate_task,
    paired_comparison,
    regression_metrics,
)
from .pipeline import (
    DistributionFeatureSelectionPipeline,
    FittedPipelineComponents,
    IncompleteFeatureSelectionError,
)
from .regression import TabneticsRegressor
from .resampling import (
    FitResamplingContext,
    LeakageAudit,
    ResamplingContractError,
    ResamplingPolicy,
    ResolvedSplit,
    ResolvedSplitPlan,
    SplitAssignment,
    resolve_assignment,
    resolve_cv,
    resolve_holdout,
    resolve_leave_one_source_out,
)
from .risk import RiskControlledDFFSClassifier, RiskSplit
from .risk_bundle import SafeRiskInferenceModel, load_safe_risk_bundle
from .shift import assess_batch_shift
from .survival import TabneticsSurvival
from .tasks import TASKS, MetricSpec, SurvivalTarget, TaskError, TaskSpec, get_task

__all__ = [
    "JOINT_CALIBRATION_PURPOSE",
    "JOINT_CROSS_CALIBRATION_PURPOSE",
    "JOINT_VIEW_PURPOSE",
    "SAFE_DFFS_BUNDLE_ARTIFACT",
    "SAFE_DFFS_BUNDLE_SCHEMA_VERSION",
    "SAFE_DFFS_BUNDLE_TRUST_MODE",
    "SAFE_DFFS_ROUTE_ID",
    "TASKS",
    "TRAINING_BALANCE_METHODS",
    "TRAINING_BALANCE_SCHEMA_VERSION",
    "CalibratedJointViewClassifier",
    "CalibratedJointViewPredictor",
    "ClassificationConfig",
    "CrossFittedJointViewClassifier",
    "DFFSClassifier",
    "DFFSConfig",
    "DFFSSafeBundleError",
    "DensityRatioProvenance",
    "DistributionFeatureSelectionPipeline",
    "DistributionFitterConfig",
    "FitResamplingContext",
    "FittedPipelineComponents",
    "IncompleteFeatureSelectionError",
    "JointViewClassifier",
    "JointViewPredictor",
    "LeakageAudit",
    "MetricSpec",
    "MultiOmicsClassifier",
    "ResamplingContractError",
    "ResamplingPolicy",
    "ResolvedSplit",
    "ResolvedSplitPlan",
    "RiskControlledDFFSClassifier",
    "RiskPolicy",
    "RiskPrediction",
    "RiskSplit",
    "SafeBundleIntegrityError",
    "SafeBundleSchemaError",
    "SafeDFFSInferenceModel",
    "SafeRiskInferenceModel",
    "SplitAssignment",
    "SurvivalTarget",
    "TabneticsRegressor",
    "TabneticsSurvival",
    "TaskError",
    "TaskEvaluation",
    "TaskSpec",
    "TrainingBalanceConfig",
    "TrainingBalanceContractError",
    "TrainingBalanceProvenance",
    "TrainingBalanceResult",
    "UnsupportedSafeBundleStateError",
    "apply_training_balance",
    "assess_batch_shift",
    "create_safe_dffs_bundle",
    "evaluate_task",
    "get_task",
    "load_calibrated_joint_view_bundle",
    "load_joint_view_bundle",
    "load_outcome_bundle",
    "load_safe_dffs_bundle",
    "load_safe_risk_bundle",
    "paired_comparison",
    "regression_metrics",
    "resolve_assignment",
    "resolve_cv",
    "resolve_holdout",
    "resolve_leave_one_source_out",
]
