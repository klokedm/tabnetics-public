"""Opt-in dense numeric regression and split-conformal prediction intervals."""

from __future__ import annotations

import math

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.tree import DecisionTreeRegressor

from .resampling import resolve_holdout
from .tasks import OutcomeEstimator, TaskError, get_task, take_rows, task_context


def _tree_predict(state, z):
    # sklearn's tree partition tests use float32 inputs and float64 thresholds.
    values = z.astype(np.float32)
    if not np.isfinite(values).all():
        raise TaskError("tree_input_out_of_range")
    nodes = np.zeros(len(z), dtype=int)
    while True:
        active = np.flatnonzero(state["left"][nodes] != -1)
        if not len(active):
            return state["value"][nodes]
        current = nodes[active]
        left = values[active, state["feature"][current]] <= state["threshold"][current]
        nodes[active] = np.where(left, state["left"][current], state["right"][current])


class TabneticsRegressor(RegressorMixin, OutcomeEstimator):
    """Explicit Ridge, elastic net or bounded-depth regression tree.

    The default fit uses every row. Setting interval_coverage reserves a
    disjoint calibration partition before fitting anything. Weighted intervals
    are unsupported. Use a protected resampling context for groups or time.
    """

    task = "regression"

    def __init__(
        self,
        model="ridge",
        *,
        alpha=1.0,
        l1_ratio=0.5,
        max_depth=5,
        k=None,
        schema=None,
        random_state=42,
        interval_coverage=None,
        calibration_fraction=0.2,
    ):
        self.model = model
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_depth = max_depth
        self.k = k
        self.schema = schema
        self.random_state = random_state
        self.interval_coverage = interval_coverage
        self.calibration_fraction = calibration_fraction

    def fit(self, X, y, sample_weight=None, *, resampling_context=None):
        self._begin_fit()
        target = get_task(self.task).validate_target(y)
        context = task_context(X, y, resampling_context, sample_weight)
        calibration = None
        if self.interval_coverage is not None:
            if context.sample_weights:
                raise TaskError("weighted_intervals_unsupported")
            if (
                not 0 < self.interval_coverage < 1
                or not 0 < self.calibration_fraction < 1
            ):
                raise TaskError("invalid_interval_configuration")
            split = resolve_holdout(
                context,
                np.zeros(len(target)),
                seed=self.random_state,
                test_size=self.calibration_fraction,
                purpose="regression_calibration",
            ).primary
            size = len(split.test_indices)
            rank = math.ceil((size + 1) * self.interval_coverage)
            if rank > size:
                raise TaskError("insufficient_calibration_rows", count=size)
            calibration = (
                take_rows(X, split.test_indices),
                take_rows(target, split.test_indices),
            )
            X, target = (
                take_rows(X, split.train_indices),
                take_rows(target, split.train_indices),
            )
            context = context.take(
                split.train_indices, parent_split_fingerprint=split.fingerprint
            )

        def score(z, w):
            return z.T @ (w * (target - np.average(target, weights=w)))

        z, w = self._design(X, context, score)
        if self.model == "ridge":
            estimator = Ridge(alpha=self.alpha)
        elif self.model == "elastic_net":
            estimator = ElasticNet(
                alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=10000
            )
        else:
            if type(self.max_depth) is not int or not 1 <= self.max_depth <= 16:
                raise TaskError("tree_depth_out_of_range")
            estimator = DecisionTreeRegressor(
                max_depth=self.max_depth, random_state=self.random_state
            )
        estimator.fit(z, target, sample_weight=w)
        if self.model == "tree":
            tree = estimator.tree_
            state = {
                "left": tree.children_left.copy(),
                "right": tree.children_right.copy(),
                "feature": tree.feature.copy(),
                "threshold": tree.threshold.copy(),
                "value": tree.value[:, 0, 0].copy(),
            }
        else:
            state = {
                "coef": estimator.coef_.copy(),
                "intercept": float(estimator.intercept_),
            }
        if not all(np.isfinite(v).all() for v in state.values()):
            raise TaskError("nonfinite_fit")
        self.interval_radius_ = None
        self.state_ = state
        if calibration is not None:
            try:
                residuals = np.abs(calibration[1] - self.predict(calibration[0]))
                self.interval_radius_ = float(
                    np.partition(residuals, rank - 1)[rank - 1]
                )
                self.fit_provenance_["calibration"] = {
                    "split": split.to_metadata(),
                    "rank": rank,
                    "coverage": self.interval_coverage,
                }
            except Exception:
                self._begin_fit()
                raise
        return self._record_fit()

    def predict(self, X):
        z = self.transform(X)
        if "left" in self.state_:
            return _tree_predict(self.state_, z)
        values = z @ self.state_["coef"] + self.state_["intercept"]
        if not np.isfinite(values).all():
            raise TaskError("nonfinite_prediction")
        return values

    def predict_interval(self, X):
        pred = self.predict(X)
        if self.interval_radius_ is None:
            raise TaskError("regression_intervals_not_calibrated")
        return np.column_stack(
            (pred - self.interval_radius_, pred + self.interval_radius_)
        )
