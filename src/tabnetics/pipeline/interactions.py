"""Explicit geometry for ordered histories and related numeric columns."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from tabnetics.core._checks import number, real_array, unit_mass


def ordered_history(increments, times):
    """Return two totals and twice signed area after merging equal timestamps."""
    xy = real_array(increments, "history", 2)
    t = real_array(times, "timestamps", shape=(len(xy),))
    if xy.shape[1] != 2 or np.any(t[1:] < t[:-1]):
        raise ValueError("Require ordered two-coordinate increments")
    starts = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    x, y = np.add.reduceat(xy, starts, axis=0).T
    area = np.cumsum(x)[:-1] @ y[1:] - np.cumsum(y)[:-1] @ x[1:]
    return np.array([x.sum(), y.sum(), area])


class InteractionExpansion(TransformerMixin, BaseEstimator):
    """Append interactions for explicitly declared column groups.

    odd and bounded use pairs. relative takes (x, y, u, v). rectangle takes
    row-major cells and appends their contrast followed by availability.
    Unavailable rectangles retain NaN and need a later imputation policy.
    """

    def __init__(
        self,
        kind: str,
        groups: tuple[tuple[int, ...], ...],
        *,
        scale: float | None = None,
        include_slack: bool = False,
    ):
        self.kind = kind
        self.groups = groups
        self.scale = scale
        self.include_slack = include_slack

    def _values(self, X, reset):
        return validate_data(
            self,
            X,
            reset=reset,
            dtype=np.float64,
            ensure_all_finite="allow-nan" if self.kind == "rectangle" else True,
        )

    def fit(self, X, y=None, *, sample_weight=None):
        x = self._values(X, True)
        size = {"relative": 4, "rectangle": 4, "odd": 2, "bounded": 2}.get(self.kind)
        groups = np.asarray(self.groups)
        if (
            not size
            or groups.ndim != 2
            or not groups.size
            or groups.shape[1] != size
            or groups.dtype.kind not in "iu"
            or np.any(groups < 0)
            or np.any(groups >= x.shape[1])
            or any(np.unique(g).size != size for g in groups)
        ):
            raise ValueError(
                "Require a supported interaction and distinct valid columns per group"
            )
        if self.kind != "bounded" and (self.scale is not None or self.include_slack):
            raise ValueError("Scale and slack apply only to bounded products")
        if self.kind != "odd" and sample_weight is not None:
            raise ValueError("Only odd residuals use training weights")
        if self.kind == "odd":
            w = unit_mass(sample_weight, len(x))
            pivot = x[:, groups[:, 0]] ** 2
            denom = w @ pivot
            if np.any(denom <= 0):
                raise ValueError("Zero weighted pivot for odd residual")
            self.coefficient_ = (w @ (pivot * x[:, groups[:, 1]] ** 2)) / denom
            if not np.isfinite(self.coefficient_).all():
                raise ValueError("Overflow in training interaction")
        if self.kind == "bounded":
            if self.scale is None:
                magnitude = np.hypot(x[:, groups[:, 0]], x[:, groups[:, 1]])
                fitted = np.median(magnitude, axis=0)
                self.scale_ = np.where(fitted > 0, fitted, 1.0)
            else:
                self.scale_ = number(self.scale, "scale", np.nextafter(0.0, 1.0))
        self.groups_ = groups.copy()
        return self

    def transform(self, X):
        check_is_fitted(self, "groups_")
        x = self._values(X, False)
        a, b, *others = [x[:, i] for i in self.groups_.T]
        if self.kind == "relative":
            c, d = others
            extra = [a * c + b * d, a * d - b * c]
        elif self.kind == "rectangle":
            c, d = others
            contrast = (a - b) - (c - d)
            extra = [contrast, ~np.isnan(contrast)]
        elif self.kind == "odd":
            extra = [a * (b * b - self.coefficient_)]
        else:
            m = np.maximum(self.scale_, np.maximum(np.abs(a), np.abs(b)))
            u, v = a / m, b / m
            product = (u * v) / ((self.scale_ / m) ** 2 + u * u + v * v)
            extra = [product]
            if self.include_slack:
                extra.append(0.5 - np.abs(product))
        return np.hstack([x, *extra])
