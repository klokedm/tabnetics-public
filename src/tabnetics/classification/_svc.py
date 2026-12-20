"""Opt-in Stage-2 SVC calibration with native margin and prediction semantics."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import BaseCrossValidator, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


class _CalibrationFolds(BaseCrossValidator):
    """Choose folds from the rows of this fit, including when cloned inside CV."""

    def __init__(self, seed: int):
        self.seed = seed

    def get_n_splits(self, X=None, y=None, groups=None):
        if groups is not None:
            raise ValueError("SVC probability calibration requires IID training rows")
        _, counts = np.unique(y, return_counts=True)
        if counts.size < 2 or counts.min() < 2:
            raise ValueError("SVC probability calibration requires at least two rows per class")
        return min(5, int(counts.min()))

    def split(self, X, y, groups=None):
        folds = self.get_n_splits(X, y, groups)
        return StratifiedKFold(folds, shuffle=True, random_state=self.seed).split(X, y)


class CalibratedSVC(CalibratedClassifierCV):
    """Calibrate out-of-fold margins while preserving libsvm's hard decisions.

    With ensemble=False sklearn refits the base estimator on all supplied training
    rows. Its native vote can differ from the argmax of calibrated probabilities.
    """

    def __init__(self, estimator: BaseEstimator, *, cv: _CalibrationFolds):
        super().__init__(estimator, method="sigmoid", cv=cv, ensemble=False, n_jobs=1)

    def fit(self, X, y, sample_weight=None, **fit_params):
        # A Pipeline cannot receive unprefixed weights. sklearn would otherwise
        # weight the sigmoid alone and leave the underlying SVC unweighted.
        if sample_weight is not None and isinstance(self.estimator, Pipeline):
            self.calibrated_classifiers_ = []
            raise ValueError("Weighted calibration of a scaled SVC is unsupported")
        return super().fit(X, y, sample_weight=sample_weight, **fit_params)

    def __sklearn_is_fitted__(self) -> bool:
        # A failed calibration can leave classes_ and an empty list behind.
        return bool(getattr(self, "calibrated_classifiers_", None))

    def _refit_estimator(self) -> BaseEstimator:
        check_is_fitted(self)
        return self.calibrated_classifiers_[0].estimator

    def predict(self, X):
        return self._refit_estimator().predict(X)

    def decision_function(self, X):
        return self._refit_estimator().decision_function(X)


def calibrate_svc(estimator: BaseEstimator, *, seed: int) -> CalibratedSVC:
    return CalibratedSVC(estimator, cv=_CalibrationFolds(seed))
