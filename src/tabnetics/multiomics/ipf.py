"""Fixed-factor logistic IPF-LASSO, Boulesteix et al. (2017).

Primary source: https://doi.org/10.1155/2017/7691937. This implements the
fixed positive penalty-factor model, not the paper's factor-search procedure.
"""

import numbers

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from tabnetics.core.compat import make_logistic_regression


class BlockPenaltyLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Binary logistic L1 with a fixed positive penalty factor per block.

    After training-only median imputation and per-column standardization Z,
    minimize sum_i a_i*logloss(y_i, intercept+Z_i beta) +
    (1/C)*sum_b factor_b*||beta_b||_1. The intercept is unpenalized. Class
    weights a_i are those of sklearn's LogisticRegression. For fixed factors,
    fitting ordinary L1 on Z_j/factor_j is exactly equivalent; importantly,
    NO standardization follows factor division. This is not group Lasso.

    ``blocks`` partitions all columns exactly once into nonempty integer-index
    sequences; ``penalty_factors`` has one finite positive value per block.
    Lower factors favor a block but do not force inclusion. Zero factors
    (unpenalized blocks), multiclass labels, factor tuning and missing-view
    adaptation are outside this initial implementation. Uniform factors equal
    ordinary L1; a common factor c is equivalent to changing C to C/c.

    Construction is explicit opt-in; no automatic/default portfolio includes
    this estimator. Probabilities are fitted logistic outputs, not externally
    calibrated clinical risk. ``converged_`` reports whether SAGA hit its budget;
    sklearn's convergence warnings remain visible. Coefficients use original
    imputed-input units; ``standardized_coef_`` uses Z units.
    """

    def __init__(
        self,
        blocks,
        penalty_factors,
        *,
        C=1.0,
        class_weight=None,
        max_iter=20000,
        tol=1e-4,
        random_state=42,
    ):
        self.blocks = blocks
        self.penalty_factors = penalty_factors
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        for name in ("classes_", "coef_", "intercept_", "classifier_", "converged_"):
            self.__dict__.pop(name, None)
        X, y = check_X_y(X, y, dtype=float, ensure_all_finite="allow-nan")
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(
                "BlockPenaltyLogisticClassifier requires exactly two classes"
            )
        for name, value in (("C", self.C), ("tol", self.tol)):
            if (
                not isinstance(value, numbers.Real)
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.max_iter, numbers.Integral) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        blocks = []
        for block in self.blocks:
            idx = np.asarray(block)
            if idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu":
                raise ValueError("blocks must contain nonempty integer-index sequences")
            blocks.append(idx.astype(int, copy=True))
        if not blocks or not np.array_equal(
            np.sort(np.concatenate(blocks)), np.arange(X.shape[1])
        ):
            raise ValueError("blocks must partition all columns exactly once")
        factors = np.asarray(self.penalty_factors, dtype=float)
        if (
            factors.shape != (len(blocks),)
            or not np.isfinite(factors).all()
            or (factors <= 0).any()
        ):
            raise ValueError("one finite positive penalty factor is required per block")
        self.n_features_in_ = X.shape[1]
        self.blocks_ = tuple(blocks)
        self.feature_penalty_factors_ = np.empty(X.shape[1])
        for block, factor in zip(blocks, factors, strict=True):
            self.feature_penalty_factors_[block] = factor
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        values = self.imputer_.fit_transform(X)
        self.scaler_ = StandardScaler().fit(values)
        Z = self.scaler_.transform(values)
        classifier = make_logistic_regression(
            penalty="l1",
            solver="saga",
            C=self.C,
            class_weight=self.class_weight,
            fit_intercept=True,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        )
        classifier.fit(Z / self.feature_penalty_factors_, y)
        self.standardized_coef_ = (
            classifier.coef_ / self.feature_penalty_factors_[None, :]
        )
        self.coef_ = self.standardized_coef_ / self.scaler_.scale_[None, :]
        self.intercept_ = classifier.intercept_ - self.coef_ @ self.scaler_.mean_
        self.classes_ = classifier.classes_
        self.classifier_ = classifier
        self.n_iter_ = classifier.n_iter_.copy()
        self.converged_ = bool((self.n_iter_ < self.max_iter).all())
        self.selected_features_ = np.flatnonzero(np.any(self.coef_ != 0.0, axis=0))
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["coef_", "classes_"])
        X = check_array(X, dtype=float, ensure_all_finite="allow-nan")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X feature count differs from fitted input")
        return self.imputer_.transform(X) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
