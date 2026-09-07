"""Train-fitted candidate state, separate from portfolio aggregation."""

from dataclasses import dataclass
from typing import Any

import numpy as np


class FoldCandidateContractError(ValueError):
    """A fold cannot honor the train-only candidate contract."""


@dataclass(frozen=True)
class PreparedCandidateMethods:
    """Private in-memory state; never an external evidence/identity surface."""

    X: np.ndarray
    y: np.ndarray
    X_uncorr: np.ndarray
    feature_mapping: np.ndarray
    eliminated_features: dict
    n_target: int
    n_classes: int
    class_pareto_min_classes_effective: int
    use_oracle_redundancy_penalty_effective: bool
    binary_redundancy_penalty_disabled: bool
    binary_class_pareto_override: bool
    method_results: dict
    method_runtimes: dict
    variance_support: np.ndarray
    scaler: Any
    correlation_fit: Any = None

    def transform(self, X):
        """Apply only the fitted variance/scaler/correlation/screening mapping."""
        values = np.asarray(X)
        if values.ndim != 2 or values.shape[1] != self.X.shape[1]:
            raise ValueError("candidate_preparation_feature_width_mismatch")
        scaled = self.scaler.transform(values[:, self.variance_support])
        variance_indices = np.flatnonzero(self.variance_support)
        columns = np.searchsorted(variance_indices, self.feature_mapping)
        return scaled[:, columns]
