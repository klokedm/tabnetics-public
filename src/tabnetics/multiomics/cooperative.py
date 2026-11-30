"""Opt-in cooperative ridge scores for binary, multi-view classification.

Adapted from Ding et al. (2022), Cooperative learning for multiview analysis,
PNAS 119:e2202113119, https://doi.org/10.1073/pnas.2202113119, Eq. 22–24.
The prediction/agreement loss is preserved; L2 replaces their sparse penalty.
This is squared-loss classification, not their logistic GLM or calibrated risk.
"""

import numbers
from itertools import combinations

import numpy as np
from scipy.linalg import solve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class CooperativeRidgeClassifier(ClassifierMixin, BaseEstimator):
    """Joint additive block predictions with a pairwise agreement penalty.

    For centered binary responses t in {-1,+1} and preprocessed blocks Z_b,
    minimize::

        ||t - sum_b Z_b w_b||² / (2 n)
        + rho * sum_{b<c} ||Z_b w_b - Z_c w_c||² / (2 n)
        + alpha * sum_b ||w_b||² / 2.

    One shared, unpenalized intercept is fitted. Median imputation, centering
    and variance scaling use training data only; all-empty columns become zero.
    With ``normalize_blocks=True``, each block is additionally divided by the
    square root of its width, preventing raw column count from determining its
    total variance. No feature selection or label-driven tuning is implicit.

    ``blocks`` is a sequence of nonempty integer-index sequences partitioning
    ALL columns exactly once (at least two blocks). ``rho`` must be finite and
    nonnegative; ``alpha`` must be finite and positive. Explicit construction
    is the opt-in: this estimator is not in any automatic/default portfolio.

    rho=0 gives concatenated ridge on the declared scaled inputs. rho=1 gives
    the average of B separately fitted block ridge scores with penalty alpha/B.
    Larger rho enforces stronger agreement, which can suppress useful signals
    confined to one view. No multiplicative cross-view interactions are learned.

    The augmented dual solve uses O((n*(1+B*(B-1)/2))²) kernel storage, so this
    implementation is intended for small-n/few-view data, not large cohorts.
    Labels may be any binary classification labels; decision scores increase
    toward classes_[1]. No predict_proba is exposed.
    """

    def __init__(self, blocks, *, alpha=1.0, rho=0.0, normalize_blocks=True):
        self.blocks = blocks
        self.alpha = alpha
        self.rho = rho
        self.normalize_blocks = normalize_blocks

    def fit(self, X, y):
        # A failed refit must not leave the previous model usable.
        for name in ("coef_", "intercept_", "classes_", "normalized_coef_"):
            self.__dict__.pop(name, None)
        X, y = check_X_y(X, y, dtype=float, ensure_all_finite="allow-nan")
        check_classification_targets(y)
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("CooperativeRidgeClassifier requires exactly two classes")
        if (
            not isinstance(self.alpha, numbers.Real)
            or not np.isfinite(self.alpha)
            or self.alpha <= 0
        ):
            raise ValueError("alpha must be finite and positive")
        if (
            not isinstance(self.rho, numbers.Real)
            or not np.isfinite(self.rho)
            or self.rho < 0
        ):
            raise ValueError("rho must be finite and nonnegative")
        if not isinstance(self.normalize_blocks, (bool, np.bool_)):
            raise ValueError("normalize_blocks must be boolean")  # noqa: TRY004 — invalid estimator configuration
        blocks = []
        for block in self.blocks:
            indices = np.asarray(block)
            if indices.ndim != 1 or indices.size == 0 or indices.dtype.kind not in "iu":
                raise ValueError("blocks must contain nonempty integer index sequences")
            blocks.append(indices.astype(int, copy=True))
        if len(blocks) < 2 or not np.array_equal(
            np.sort(np.concatenate(blocks)), np.arange(X.shape[1])
        ):
            raise ValueError(
                "at least two blocks must partition all columns exactly once"
            )
        self.n_features_in_ = X.shape[1]
        self.blocks_ = tuple(blocks)
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        values = self.imputer_.fit_transform(X)
        self.scaler_ = StandardScaler().fit(values)
        Z = self.scaler_.transform(values)
        self.block_scales_ = np.ones(X.shape[1])
        for block in blocks:
            if self.normalize_blocks:
                self.block_scales_[block] = np.sqrt(len(block))
        Z /= self.block_scales_
        response = 2.0 * encoded - 1.0
        response_mean = float(response.mean())
        response -= response_mean
        rows = [Z]
        if self.rho > 0:
            for left, right in combinations(blocks, 2):
                agreement = np.zeros_like(Z)
                agreement[:, left] = np.sqrt(self.rho) * Z[:, left]
                agreement[:, right] = -np.sqrt(self.rho) * Z[:, right]
                rows.append(agreement)
        augmented = np.vstack(rows)
        target = np.zeros(len(augmented))
        target[: len(X)] = response
        regularization = len(X) * self.alpha
        # Use the smaller exact positive-definite system; no approximate inverse.
        if augmented.shape[0] <= augmented.shape[1]:
            kernel = augmented @ augmented.T
            kernel.flat[:: len(kernel) + 1] += regularization
            coefficients = augmented.T @ solve(kernel, target, assume_a="pos")
            self.solver_ = "dual"
        else:
            gram = augmented.T @ augmented
            gram.flat[:: len(gram) + 1] += regularization
            coefficients = solve(gram, augmented.T @ target, assume_a="pos")
            self.solver_ = "primal"
        if not np.isfinite(coefficients).all():
            raise ValueError("cooperative ridge solve returned nonfinite coefficients")
        self.normalized_coef_ = coefficients
        self.coef_ = (coefficients / self.scaler_.scale_ / self.block_scales_)[None, :]
        self.intercept_ = np.array([response_mean - self.scaler_.mean_ @ self.coef_[0]])
        self.response_mean_ = response_mean
        self.classes_ = classes
        return self

    def _values(self, X):
        check_is_fitted(self, ["coef_", "classes_"])
        X = check_array(X, dtype=float, ensure_all_finite="allow-nan")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X feature count differs from fitted input")
        return self.imputer_.transform(X)

    def decision_function(self, X):
        return self._values(X) @ self.coef_[0] + self.intercept_[0]

    def block_decision_function(self, X):
        """Centered per-block contributions; sum plus response_mean_ is score."""
        centered = self._values(X) - self.scaler_.mean_
        return np.column_stack(
            [centered[:, b] @ self.coef_[0, b] for b in self.blocks_]
        )

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
