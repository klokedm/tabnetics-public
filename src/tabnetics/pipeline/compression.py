"""Opt-in pair folds, protected sketches and finite linear-read diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from tabnetics.core._checks import count, number, real_array, unit_mass


class PairFold(TransformerMixin, BaseEstimator):
    """Greedily match candidate pairs by training squared reconstruction cost.

    Pair columns precede untouched columns. Radius mode refuses pairs with
    a small signed anchor relative to the radius on any active training row.
    The same orientation check applies at replay. Defect is per retained pair.
    """

    def __init__(
        self,
        pairs: tuple[tuple[int, int], ...],
        *,
        mode: str = "linear",
        max_pairs: int | None = None,
        max_defect: float | None = None,
        anchor_floor: float = 0.05,
    ):
        self.pairs = pairs
        self.mode = mode
        self.max_pairs = max_pairs
        self.max_defect = max_defect
        self.anchor_floor = anchor_floor

    def fit(self, X, y=None, *, sample_weight=None):
        x = validate_data(self, X, dtype=np.float64)
        w = unit_mass(sample_weight, len(x))
        pairs = np.asarray(self.pairs)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not pairs.size
            or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0)
            or np.any(pairs >= x.shape[1])
            or np.any(pairs[:, 0] == pairs[:, 1])
        ):
            raise ValueError("Require pairs of distinct valid column positions")
        maximum = (
            len(pairs)
            if self.max_pairs is None
            else count(self.max_pairs, "max_pairs", 1)
        )
        limit = (
            np.inf
            if self.max_defect is None
            else number(self.max_defect, "max_defect", 0.0)
        )
        floor = number(self.anchor_floor, "anchor_floor", np.finfo(float).eps, 1.0)
        candidates = []
        for i, j in pairs:
            a, b = x[:, i], x[:, j]
            if self.mode == "linear":
                sign = 1 if (w * a) @ b >= 0 else -1
                error = 0.5 * w @ ((a - sign * b) ** 2)
            elif self.mode == "radius":
                radius = np.hypot(a, b)
                if np.any((np.abs(a) < floor * radius) & (w > 0)):
                    continue
                sign = 0
                error = w @ ((radius - np.abs(a)) ** 2 + b * b)
            else:
                raise ValueError("mode must be linear or radius")
            if np.isfinite(error) and error <= limit:
                candidates.append((float(error), int(i), int(j), sign))
        used = set()
        chosen = []
        for error, i, j, sign in sorted(candidates):
            if i not in used and j not in used:
                used.update((i, j))
                chosen.append((i, j, sign, error))
                if len(chosen) == maximum:
                    break
        if not chosen:
            raise ValueError("No stable pair within the reconstruction budget")
        self.pairs_ = np.array([row[:2] for row in chosen])
        self.signs_ = np.array([row[2] for row in chosen])
        self.defects_ = np.array([row[3] for row in chosen])
        self.unpaired_ = np.array(sorted(set(range(x.shape[1])) - used), dtype=np.intp)
        return self

    def transform(self, X):
        check_is_fitted(self, "pairs_")
        x = validate_data(self, X, reset=False, dtype=np.float64)
        a, b = x[:, self.pairs_[:, 0]], x[:, self.pairs_[:, 1]]
        if self.mode == "linear":
            folded = 0.5 * a + 0.5 * self.signs_ * b
        else:
            r = np.hypot(a, b)
            if np.any(np.abs(a) < self.anchor_floor * r):
                raise ValueError("Unstable radial anchor at replay")
            folded = np.copysign(r, a)
        return np.hstack((folded, x[:, self.unpaired_]))

    def inverse_transform(self, X):
        check_is_fitted(self, "pairs_")
        z = real_array(X, "folded features", 2)
        n = len(self.pairs_)
        if z.shape[1] != n + len(self.unpaired_):
            raise ValueError("Fold width mismatch")
        out = np.empty((len(z), self.n_features_in_))
        out[:, self.pairs_[:, 0]] = z[:, :n]
        out[:, self.pairs_[:, 1]] = z[:, :n] * self.signs_
        out[:, self.unpaired_] = z[:, n:]
        return out


class ProtectedSketch(TransformerMixin, BaseEstimator):
    """Keep one specified linear score, then sketch its orthogonal complement."""

    def __init__(self, direction, width: int, *, seed: int = 0):
        self.direction = direction
        self.width = width
        self.seed = seed

    def fit(self, X, y=None):
        x = validate_data(self, X, dtype=np.float64)
        d = x.shape[1]
        width = count(self.width, "width", 1, d)
        w = real_array(self.direction, "direction", shape=(d,))
        norm = np.linalg.norm(w)
        if not 0 < norm < np.inf:
            raise ValueError("Require a finite nonzero direction norm")
        self.direction_ = w.copy()
        self.norm_ = norm
        self.axis_ = w / norm
        random = np.random.default_rng(self.seed).standard_normal((d, width - 1))
        self.sketch_ = np.linalg.qr(
            np.column_stack((self.axis_, random)), mode="reduced"
        )[0][:, 1:]
        return self

    def transform(self, X):
        check_is_fitted(self, "sketch_")
        x = validate_data(self, X, reset=False, dtype=np.float64)
        score = x @ self.direction_
        residual = x - np.outer(score / self.norm_, self.axis_)
        return np.column_stack((score, residual @ self.sketch_))

    def inverse_transform(self, X):
        check_is_fitted(self, "sketch_")
        z = real_array(X, "sketch", 2)
        if z.shape[1] != self.sketch_.shape[1] + 1:
            raise ValueError("Sketch width mismatch")
        approx = z[:, 1:] @ self.sketch_.T
        return approx + np.outer(z[:, 0] / self.norm_ - approx @ self.axis_, self.axis_)


@dataclass(frozen=True)
class MarginRead:
    lower: np.ndarray
    upper: np.ndarray
    positive: np.ndarray
    reread: np.ndarray
    initial_values: int
    extra_values: int


def margin_read(X, direction, kept, *, intercept: float = 0.0) -> MarginRead:
    """Bound a binary score after scanning a dropped block for its norm.

    Re-read ambiguous rows from their own retained originals only. Bounds
    and signs use floating arithmetic and are not interval certificates.
    """
    x = real_array(X, "features", 2)
    w = real_array(direction, "direction", shape=(x.shape[1],))
    keep = np.asarray(kept)
    if (
        keep.ndim != 1
        or keep.dtype.kind not in "iu"
        or not len(keep)
        or len(np.unique(keep)) != len(keep)
        or np.any(keep < 0)
        or np.any(keep >= len(w))
    ):
        raise ValueError("Require distinct retained column positions")
    omit = np.setdiff1d(np.arange(len(w)), keep)
    center = x[:, keep] @ w[keep] + number(intercept, "intercept")
    radius = np.linalg.norm(x[:, omit], axis=1) * np.linalg.norm(w[omit])
    if not np.isfinite([center, radius]).all():
        raise ValueError("Nonfinite margin")
    lower, upper = center - radius, center + radius
    reread = (lower <= 0) & (upper >= 0)
    positive = lower > 0
    positive[reread] = center[reread] + x[np.ix_(reread, omit)] @ w[omit] >= 0
    return MarginRead(
        lower, upper, positive, reread, x.size, int(reread.sum()) * len(omit)
    )


@dataclass(frozen=True)
class TailRead:
    value: float
    terms_used: int
    tail_bound: float


def sum_ordered_terms(
    terms, *, tolerance: float = 0.0, declared_decay: tuple[float, float] | None = None
) -> TailRead:
    """Sum a finite ordered expansion. Only an external envelope permits stopping.

    Declaring (b, r) asserts abs(term[i]) <= b*r**i for every term including
    unvisited terms. Omit it for an empirical trend or unordered columns.
    """
    budget = number(tolerance, "tolerance", 0.0)
    if declared_decay is not None:
        bound = number(declared_decay[0], "initial bound", 0.0)
        ratio = number(declared_decay[1], "ratio", 0.0, np.nextafter(1.0, 0.0))
    seen = []
    it = iter(terms)
    while True:
        if declared_decay is not None and bound / (1 - ratio) <= budget:
            return TailRead(fsum(seen), len(seen), bound / (1 - ratio))
        try:
            term = number(next(it), "term")
        except StopIteration:
            return TailRead(fsum(seen), len(seen), 0.0)
        seen.append(term)
        if declared_decay is not None:
            if abs(term) > bound:
                raise ValueError("Observed term violates the declared bound")
            bound *= ratio
