"""Shared source identities for standalone stack fitting and outer receipts.

This is an explicit inventory of the fitting and observation code. The full
validation runner additionally binds the package source tree and environment.
Read the files again for each check so changes during a run remain observable.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SELECTOR_PATHS = (
    "core/runtime.py",
    "feature_selection/base.py",
    "feature_selection/cv.py",
    "feature_selection/stability_base.py",
    "feature_selection/selector.py",
    "feature_selection/dispatch.py",
    "feature_selection/selector_diagnostics.py",
    "feature_selection/registry.py",
    "feature_selection/method_execution.py",
    "feature_selection/candidate_preparation.py",
    "feature_selection/fold_candidates.py",
    "feature_selection/mnpo/portfolio.py",
)
STAGE_PATHS = (
    "pipeline/stages/__init__.py",
    "pipeline/stages/audit.py",
    "pipeline/stages/classification.py",
    "pipeline/stages/distribution.py",
    "pipeline/stages/evaluation.py",
    "pipeline/stages/fitting.py",
    "pipeline/stages/inputs.py",
    "pipeline/stages/metrics.py",
    "pipeline/stages/native.py",
    "pipeline/stages/options.py",
    "pipeline/stages/pairing.py",
    "pipeline/stages/reporting.py",
    "pipeline/stages/representation.py",
    "pipeline/stages/routing.py",
    "pipeline/stages/selection.py",
    "pipeline/stages/selector_factory.py",
    "pipeline/stages/splits.py",
    "pipeline/stages/training.py",
)
OBSERVER_PATHS = (
    "pipeline/stacking_sources.py",
    "pipeline/pipeline.py",
    *SELECTOR_PATHS,
    *STAGE_PATHS,
)
FIT_PATHS = (
    *OBSERVER_PATHS,
    "pipeline/stacking.py",
    "pipeline/stacking_weights.py",
    "pipeline/estimator.py",
    "pipeline/resampling.py",
    "pipeline/grouped_identity.py",
    "pipeline/fold_inputs.py",
    "pipeline/balancing.py",
    "pipeline/numeric_stage_graph.py",
    "pipeline/numeric_stages.py",
    "pipeline/preprocessing.py",
    "classification/backends.py",
    "classification/conformance.py",
    "classification/registry.py",
    "classification/regularized.py",
    "classification/selection.py",
)
OUTER_PATHS = (*FIT_PATHS, "pipeline/stacking_evaluation.py")


def source_hashes(paths: tuple[str, ...]) -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths
    }
