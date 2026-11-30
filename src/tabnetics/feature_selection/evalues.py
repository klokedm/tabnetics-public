"""Full-family e-BH discovery and the historical reciprocal-p ranking rule."""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.utils.multiclass import check_classification_targets


def pvalues_to_evalues(p_values: np.ndarray) -> np.ndarray:
    """Calibrate valid null p-values with f(p) = 0.5/sqrt(p), integral one.

    Invalid p-values supply no evidence. Flooring at the smallest normal float
    keeps the result finite at p=0 and can only decrease the calibrated value.
    """
    p = np.asarray(p_values, dtype=float).ravel()
    e = np.zeros_like(p)
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    e[valid] = 0.5 / np.sqrt(np.maximum(p[valid], np.finfo(float).tiny))
    return e


def _step_up(scores, thresholds):
    order = np.argsort(scores)[::-1]
    accepted = np.flatnonzero(scores[order] >= thresholds)
    if not accepted.size:
        return np.array([], dtype=int)
    return np.sort(order[: accepted[-1] + 1])


def ebh_support(e_values: np.ndarray, alpha: float) -> np.ndarray:
    """e-BH discoveries over every supplied hypothesis, including empty support."""
    if not 0 < alpha < 1:
        raise ValueError("e-BH alpha must lie strictly between zero and one")
    e = np.asarray(e_values, dtype=float).ravel()
    if np.any(np.isnan(e) | (e < 0)):
        raise ValueError("e-values must be nonnegative and defined")
    ranks = np.arange(1, e.size + 1, dtype=float)
    return _step_up(e, e.size / ranks / alpha)


def legacy_reciprocal_screen(p_values, alpha, min_features):
    """Replay historical clipped reciprocal-p screening and predictive padding."""
    p = np.asarray(p_values, dtype=float).ravel()
    p = np.clip(np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=1.0), 1e-12, 1.0)
    scores = 1.0 / p
    ranks = np.arange(1, p.size + 1, dtype=float)
    thresholds = 1.0 / np.maximum(ranks * float(alpha) / p.size, 1e-12)
    support = _step_up(scores, thresholds)
    if support.size < max(1, min_features):
        support = np.sort(np.argsort(scores)[::-1][:max(1, min_features)])
    return support


@dataclass(frozen=True)
class FullFamilyDiscoveries:
    alpha: float
    n_samples: int
    n_features: int
    discovery_indices: np.ndarray
    untestable_indices: np.ndarray

    def to_record(self, predictive_indices):
        predictive_only = None
        if predictive_indices is not None:
            predictive_only = np.setdiff1d(
                np.asarray(predictive_indices, dtype=int), self.discovery_indices
            ).tolist()
        return {
            "procedure": "full_family_ebh",
            "p_value_test": "one_way_anova",
            "assumptions": "Independent observations and valid null ANOVA p-values (normal, equal-variance errors).",
            "calibrator": "0.5/sqrt(p)",
            "alpha": self.alpha,
            "n_training_rows": self.n_samples,
            "original_family_size": self.n_features,
            "discovery_indices": self.discovery_indices.tolist(),
            "untestable_indices": self.untestable_indices.tolist(),
            "predictive_only_indices": predictive_only,
        }


def full_family_discoveries(X, y, *, alpha, policy="iid", context=None, batch_labels=None):
    """Test raw training columns before any fitted filtering or feature construction.

    A column with missing/nonfinite observations or an undefined F test stays
    in the hypothesis denominator and supplies zero evidence.
    """
    declared_structure = context is not None and (
        context.policy.kind != "iid" or context.groups or context.patient_ids
        or context.site_ids or context.batch_ids or context.timestamps or context.sample_weights
    )
    if policy != "iid" or declared_structure or batch_labels is not None:
        raise ValueError("Full-family ANOVA e-BH requires independent, unweighted observations")
    if np.ma.isMaskedArray(X) or np.ma.isMaskedArray(y):
        raise ValueError("Full-family ANOVA e-BH requires explicit observations without masks")
    X = np.asarray(X)
    labels = np.asarray(y)
    if X.ndim != 2 or X.dtype.kind not in "biuf" or labels.ndim != 1 or X.shape[0] != labels.size:
        raise ValueError("Full-family ANOVA e-BH requires a dense numeric matrix and aligned class labels")
    check_classification_targets(labels)
    n_classes = np.unique(labels).size
    if not 1 < n_classes < labels.size:
        raise ValueError("Full-family ANOVA e-BH needs multiple classes and residual degrees of freedom")
    p = np.full(X.shape[1], np.nan)
    complete = np.all(np.isfinite(X), axis=0)
    if complete.any():
        p[complete] = f_classif(X[:, complete], labels)[1]
    e = pvalues_to_evalues(p)
    return FullFamilyDiscoveries(
        float(alpha), labels.size, p.size, ebh_support(e, alpha), np.flatnonzero(e == 0.0),
    )
