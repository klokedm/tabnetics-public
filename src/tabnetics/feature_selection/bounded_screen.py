"""Training-only exclusion tests for named marginal statistics."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Literal

import numpy as np

from .column_support import _aligned, _centered, _ColumnSelector, _matrix, _weights
from .rank_fusion import _fraction, _indices, _positive_integer


def _suffix(v, starts):
    # Summing backwards avoids subtracting two nearly equal energies.
    return np.add.reduceat(v * v, starts)[::-1].cumsum()[::-1]


def _prefix(x, y, cutoff, block, starts, ey):
    """Absolute dot product of fully normalized vectors, or a suffix bound."""
    n = len(x)
    if ey is None:
        return abs(float(x @ y)), n, False
    ex = _suffix(x, starts)
    partial = 0.0
    # This is a conservative float guard, not an interval-arithmetic proof.
    guard = 16 * n * np.finfo(float).eps
    for b, end in enumerate(starts[1:], 1):
        partial += float(x[end - block : end] @ y[end - block : end])
        upper = abs(partial) + sqrt(ex[b] * ey[b]) + guard
        if upper < cutoff:
            return upper, int(end), True
    partial += float(x[starts[-1] :] @ y[starts[-1] :])
    if abs(abs(partial) - cutoff) <= guard:
        partial = float(x @ y)
    return abs(partial), n, False


def _rank(x, y, w, cutoff, block, prune):
    """Frequency-weighted orientation-free AUC on a fixed eligible set."""
    observed = ~np.isnan(x)
    pos = np.flatnonzero(observed & y)
    neg = np.flatnonzero(observed & ~y)
    if not pos.size or not neg.size:
        return np.nan, 0, False, 0
    neg = neg[np.argsort(x[neg], kind="stable")]
    reference = x[neg]
    counts = np.r_[np.int64(0), np.cumsum(w[neg])]
    mass = int(counts[-1])
    total = mass * int(w[pos].sum())
    remaining = total
    credit = 0
    for start in range(0, len(pos), block):
        part = pos[start : start + block]
        # Wins count twice and tied observations once.
        left = np.searchsorted(reference, x[part], "left")
        right = np.searchsorted(reference, x[part], "right")
        credit += int((counts[left] + counts[right]) @ w[part])
        remaining -= int(w[part].sum()) * mass
        bound = max(credit + 2 * remaining, 2 * total - credit)
        if (
            prune
            and remaining
            and bound * cutoff.denominator < 2 * total * cutoff.numerator
            and bound / (2 * total) < float(cutoff)
        ):
            return bound / (2 * total), start + len(part), True, len(pos)
    return max(credit, 2 * total - credit) / (2 * total), len(pos), False, len(pos)


def _binary(x, y, w, cutoff, prune):
    lo, hi = x.min(), x.max()
    if lo == hi:
        return np.nan, 0, False
    active = x == hi
    if not np.all(active | (x == lo)):
        raise ValueError("Binary screening requires at most two values per column")
    n = int(w.sum())
    a, b = int(w[active].sum()), int(w[y].sum())
    denominator = a * (n - a) * b * (n - b)
    ceiling = max(min(a * (n - b), b * (n - a)), min(a * b, (n - a) * (n - b)))
    if (
        prune
        and (ceiling * cutoff.denominator) ** 2 < denominator * cutoff.numerator**2
        and ceiling / sqrt(denominator) < float(cutoff)
    ):
        return ceiling / sqrt(denominator), 0, True
    overlap = int(w[active & y].sum())
    return abs(n * overlap - a * b) / sqrt(denominator), 1, False


def _deletion(z, t, w, groups):
    if groups is None or np.shape(groups) != (len(t),):
        raise ValueError("Deletion requires one source per training row")
    if isinstance(groups, (list, tuple)) or np.asarray(groups).dtype.kind == "O":
        kinds = {np.asarray(g).dtype.kind for g in groups}
        if len(kinds) != 1 or not kinds <= set("iufU"):
            raise ValueError("Expected complete homogeneous source labels")
        groups = list(groups)
    ids = np.asarray(groups)
    if (
        ids.dtype.kind not in "iufU"
        or (ids.dtype.kind == "f" and not np.isfinite(ids).all())
        or (ids.dtype.kind == "U" and any(not g.strip() for g in ids))
    ):
        raise ValueError("Invalid source labels")
    _, codes = np.unique(ids, return_inverse=True)
    masses = np.bincount(codes, weights=w)
    if len(masses) < 2 or np.any(1 - masses <= 16 * np.finfo(float).eps):
        raise ValueError("Deletion must retain positive source mass")
    contribution = np.zeros((len(masses), z.shape[1]))
    np.add.at(contribution, codes, z * t[:, None])
    deleted = (contribution.sum(axis=0) - contribution) / (1 - masses[:, None])
    positive = deleted.min(axis=0)
    negative = -deleted.max(axis=0)
    return (
        np.maximum(positive, negative),
        np.where(positive >= negative, 1, -1),
        len(masses),
    )


class BoundedScreen(_ColumnSelector):
    """Screen a binary endpoint on one training partition.

    AUC uses half-credit for ties and omits missing observations per column.
    Source deletion evaluates fixed-reference contributions in either sign.
    Unfinished columns have NaN scores and a separate upper bound. Transform
    returns selected columns in original order, including an empty selection.
    """

    def __init__(
        self,
        *,
        statistic: Literal["correlation", "auc", "binary", "deletion"] = "correlation",
        cutoff: float = 0.2,
        block_size: int = 32,
        prune: bool = True,
    ):
        self.statistic = statistic
        self.cutoff = cutoff
        self.block_size = block_size
        self.prune = prune

    def fit(self, X, y, *, groups=None, sample_weight=None):
        """Learn support using training rows and optional positive weights only."""
        auc = self.statistic == "auc"
        data, classes, codes, w = self._training(
            X, y, sample_weight, groups, allow_nan=auc
        )
        n, width = data.shape
        cutoff = _fraction(self.cutoff, "cutoff")
        block = _positive_integer(self.block_size, "block_size")
        if type(self.prune) is not bool or not 0 <= cutoff <= 1:
            raise ValueError("Expected a boolean prune and cutoff in [0,1]")
        if len(classes) != 2:
            raise ValueError("Expected two classes, use explicit one-vs-rest screens")
        if self.statistic != "deletion" and groups is not None:
            raise ValueError("Source labels are only used by deletion")
        self.scores_ = np.full(width, np.nan)
        self.upper_bounds_ = np.full(width, np.nan)
        self.pruned_ = np.zeros(width, dtype=bool)
        self.work_ = np.zeros(width, dtype=int)
        potential = 0
        sources = 0
        truth = codes.astype(bool)
        if self.statistic in ("binary", "auc"):
            # Bound 2 * total pair mass in signed int64 even for frequency weights.
            if not np.all(np.equal(w, np.floor(w))) or w.sum() > 2**31:
                raise ValueError(
                    "Expected integer frequencies with total at most 2**31"
                )
            w = w.astype(np.int64)
            for i, x in enumerate(data.T):
                if auc:
                    value, spent, pruned, available = _rank(
                        x, truth, w, cutoff, block, self.prune
                    )
                else:
                    value, spent, pruned = _binary(x, truth, w, cutoff, self.prune)
                    available = int(np.isfinite(value))
                potential += available
                self.work_[i] = spent
                self.pruned_[i] = pruned
                self.upper_bounds_[i] = value
        elif self.statistic in ("correlation", "deletion"):
            w = w / w.max()
            w = w / w.sum()
            if np.any(w == 0):
                raise ValueError("Weights too disparate for normalized coordinates")
            z = _centered(data, w)
            target = _centered(codes[:, None], w)[:, 0]
            variable = data.min(axis=0) != data.max(axis=0)
            if self.statistic == "deletion":
                values, direction, sources = _deletion(z, target, w, groups)
                self.upper_bounds_[variable] = values[variable]
                self.direction_ = direction
                self.work_[variable] = sources
                potential = int(variable.sum()) * sources
            else:
                potential = int(variable.sum()) * n
                starts = np.arange(0, n, block)
                suffix = _suffix(target, starts) if self.prune and block < n else None
                for i in np.flatnonzero(variable):
                    value, spent, pruned = _prefix(
                        z[:, i], target, float(cutoff), block, starts, suffix
                    )
                    # A two-level predictor constant within each class is exactly collinear.
                    if (
                        not pruned
                        and abs(value - 1) <= 16 * n * np.finfo(float).eps
                        and all(
                            np.all(v == v[0]) for v in (data[truth, i], data[~truth, i])
                        )
                    ):
                        value = 1.0
                    self.work_[i] = spent
                    self.pruned_[i] = pruned
                    self.upper_bounds_[i] = min(1.0, value)
        else:
            raise ValueError("Unknown screen statistic")
        complete = ~self.pruned_
        self.scores_[complete] = self.upper_bounds_[complete]
        eligible = self.scores_ >= float(cutoff)
        if self.statistic == "deletion":
            eligible = self.scores_ > float(cutoff)
        ids = np.flatnonzero(eligible)
        order = ids[np.argsort(-self.scores_[ids], kind="stable")]
        self.diagnostics_ = {
            "statistic": self.statistic,
            "sources": sources,
            "pruned": int(self.pruned_.sum()),
            "invalid": int(np.isnan(self.upper_bounds_).sum()),
            "work": int(self.work_.sum()),
            "potential": potential,
            "skipped": potential - int(self.work_.sum()),
        }
        return self._finish(X, width, classes, order, allow_nan=auc)


@dataclass(frozen=True)
class ParityContrast:
    columns: tuple[int, int]
    main: tuple[float, float]
    interaction: float
    balanced: bool


def parity_contrasts(
    X, y, *, pairs, sample_weight=None, rebalance: bool = False
) -> list[ParityContrast]:
    """Compute signed main and parity coefficients on a fixed binary graph.

    A numeric target may be continuous. Unequal joint cell mass requires
    explicit rebalancing to equal cell weights. Missing cells are unsupported.
    """
    _aligned(X, y, sample_weight)
    data = _matrix(X)
    target = np.asarray(y)
    n, width = data.shape
    w = _weights(sample_weight, n)
    if (
        type(rebalance) is not bool
        or target.shape != (n,)
        or target.dtype.kind not in "biuf"
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected a finite numeric target and boolean rebalance")
    result = []
    seen = set()
    for pair in pairs:
        edge = tuple(sorted(_indices(pair, width)))
        if len(edge) != 2 or edge in seen:
            raise ValueError("Expected distinct unordered pairs")
        seen.add(edge)
        i, j = edge
        _, left = np.unique(data[:, i], return_inverse=True)
        _, right = np.unique(data[:, j], return_inverse=True)
        if left.max() != 1 or right.max() != 1:
            raise ValueError("Parity requires two binary columns")
        cell = 2 * left + right
        masses = np.bincount(cell, weights=w, minlength=4)
        if (masses <= 0).any() or not np.isfinite(masses).all():
            raise ValueError("Parity requires all four finite positive cell masses")
        balanced = bool(np.all(masses == masses[0]))
        if not balanced and not rebalance:
            raise ValueError("Unequal cell masses require explicit rebalancing")
        a, b, c, d = np.bincount(cell, weights=w * target, minlength=4) / masses
        main = (float((-a - b + c + d) / 4), float((-a + b - c + d) / 4))
        effect = float((a - b - c + d) / 4)
        if not np.isfinite((*main, effect)).all():
            raise ValueError("Nonfinite parity contrast")
        result.append(ParityContrast(edge, main, effect, balanced))
    if not result:
        raise ValueError("Supply a nonempty pair graph")
    return result
