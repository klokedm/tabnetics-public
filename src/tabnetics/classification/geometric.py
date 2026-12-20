"""Decision-only geometric estimators for explicitly chosen measurement models."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import Literal

import numpy as np

from ._control_inputs import (
    DecisionClassifier,
    count,
    number,
    plane_indices,
    real_vector,
    source_codes,
)


def _means(x, y, w, k):
    return np.stack(
        [np.average(x[y == i], axis=0, weights=w[y == i]) for i in range(k)]
    )


def _pairs(x, pairs, max_features, w):
    if pairs is not None:
        return plane_indices(pairs, x.shape[1])
    limit = min(count(max_features, "max_features"), x.shape[1])
    if limit < 2:
        raise ValueError("pair search requires at least two features")
    # Screen by training dispersion before building any quadratic-size object.
    finite = np.isfinite(x)
    mass = w @ finite
    observed = np.where(finite, x, 0)
    mean = w @ observed / np.where(mass > 0, mass, 1)
    var = w @ np.where(finite, np.square(observed - mean), 0)
    cols = np.argsort(-var, kind="stable")[:limit]
    return np.array(list(combinations(sorted(cols), 2)), dtype=np.intp)


def _disjoint(candidate_pairs, reliability, limit):
    chosen, used = [], set()
    for i in np.argsort(-reliability, kind="stable"):
        pair = candidate_pairs[i]
        if reliability[i] > 0 and not used.intersection(pair):
            chosen.append(i)
            used.update(pair)
            if len(chosen) == limit:
                break
    return np.asarray(chosen, dtype=np.intp)


class BoxPrototypeClassifier(DecisionClassifier):
    """Class prototypes with fixed tolerances or leave-one-source-out radii.

    The deletion radius is the maximum absolute coordinate shift across
    deletions within that class. Pooled mode uses its maximum across classes.
    """

    def __init__(
        self,
        *,
        radius: Literal["deletion", "pooled"] | float | tuple[float, ...] = "deletion",
        feature_weights: tuple[float, ...] | None = None,
    ):
        self.radius = radius
        self.feature_weights = feature_weights

    def fit(self, X, y, sample_weight=None, *, sources=None):
        x, c, w, classes, active = self._training(X, y, sample_weight)
        p = x.shape[1]
        weights = (
            np.ones(p)
            if self.feature_weights is None
            else real_vector(self.feature_weights, "feature_weights", p).copy()
        )
        if (weights < 0).any() or not (weights > 0).any():
            raise ValueError("feature_weights must be nonnegative and not all zero")
        centers = _means(x, c, w, len(classes))
        if isinstance(self.radius, str):
            if self.radius not in ("deletion", "pooled"):
                raise ValueError("expected deletion, pooled or a nonnegative radius")
            codes = source_codes(sources, active)
            radii = np.zeros_like(centers)
            for k, center in enumerate(centers):
                mask = c == k
                groups, inverse = np.unique(codes[mask], return_inverse=True)
                if len(groups) < 2:
                    raise ValueError(
                        "deletion needs at least two sources in every class"
                    )
                weights_k = w[mask]
                masses = np.bincount(inverse, weights_k)
                sums = np.zeros((len(groups), p))
                np.add.at(sums, inverse, weights_k[:, None] * (x[mask] - center))
                remaining = weights_k.sum() - masses
                if np.any(remaining <= 0):
                    raise ValueError(
                        "insufficient remaining mass after source deletion"
                    )
                radii[k] = np.max(np.abs(sums) / remaining[:, None], axis=0)
            if self.radius == "pooled":
                radii[:] = radii.max(axis=0)
        else:
            tolerance = (
                np.full(p, number(self.radius, "radius"))
                if np.ndim(self.radius) == 0
                else real_vector(self.radius, "radius", p)
            )
            if (tolerance < 0).any():
                raise ValueError("radius must be nonnegative")
            radii = np.broadcast_to(tolerance, centers.shape).copy()
        if not (np.isfinite(centers).all() and np.isfinite(radii).all()):
            raise ValueError("nonfinite centers or radii")
        self.centers_, self.radii_, self.feature_weights_ = centers, radii, weights
        self.classes_ = classes
        return self

    def ordinary_distances(self, X):
        """Squared distances without any uncertainty penalty."""
        x = self._values(X)
        return np.column_stack(
            [np.square(x - center) @ self.feature_weights_ for center in self.centers_]
        )

    def _scores(self, x):
        return -np.column_stack(
            [
                np.square(np.abs(x - center) + radius) @ self.feature_weights_
                for center, radius in zip(self.centers_, self.radii_, strict=True)
            ]
        )


class AxisPrototypeClassifier(DecisionClassifier):
    """Class means on declared unoriented coordinate planes."""

    def __init__(
        self,
        *,
        planes: tuple[tuple[int, int], ...] | None = None,
        damping: float = 1.0,
        origin: Literal["zero", "mean"] = "zero",
    ):
        self.planes = planes
        self.damping = damping
        self.origin = origin

    def _lift(self, x):
        u, v = (x[:, self.planes_] - self.origin_).transpose(2, 0, 1)
        # Shared scaling preserves the quotient without squaring huge raw values.
        scale = np.maximum(np.maximum(np.abs(u), np.abs(v)), self.damping_)
        u, v = u / scale, v / scale
        denom = np.square(self.damping_ / scale) + u * u + v * v
        return np.concatenate(((u * u - v * v) / denom, 2 * u * v / denom), axis=1)

    def fit(self, X, y, sample_weight=None):
        x, c, w, classes, _ = self._training(X, y, sample_weight)
        self.planes_ = plane_indices(self.planes, x.shape[1])
        self.damping_ = number(self.damping, "damping", positive=True)
        if self.origin not in ("mean", "zero"):
            raise ValueError("origin must be mean or zero")
        self.origin_ = (
            np.average(x[:, self.planes_], axis=0, weights=w)
            if self.origin == "mean"
            else np.zeros(self.planes_.shape)
        )
        self.centers_ = _means(self._lift(x), c, w, len(classes))
        self.classes_ = classes
        return self

    def _scores(self, x):
        z = self._lift(x)
        return -np.column_stack(
            [np.square(z - center).sum(axis=1) for center in self.centers_]
        )


@dataclass(frozen=True)
class OffsetMargins:
    """Minimum class gap over rivals for three offset assumptions."""

    shared: np.ndarray
    independent: np.ndarray
    endpoints: np.ndarray


def _quadratic_minimum(a, b, c):
    """Minimum on [-1,1]. Divide only at a strictly interior vertex."""
    a, b, c = np.broadcast_arrays(a, b, c)
    margin = c + a - np.abs(b)
    inside = (a > 0) & (np.abs(b) / 2 < a)
    vertex = np.divide(-b / 2, a, where=inside, out=np.zeros_like(c, dtype=float))
    return np.where(inside, c + (b / 2) * vertex, margin)


def _exact_shared_minimum(x, y, u, v, weights, intercept):
    # This is exact only for the already represented, standardized inputs.
    a = b = Fraction(0)
    c = Fraction(float(intercept))
    for terms in zip(x, y, u, v, weights, strict=True):
        xi, yi, ui, vi, wi = (Fraction(float(z)) for z in terms)
        a += wi * ui * vi
        b += wi * (ui * yi + vi * xi)
        c += wi * xi * yi
    return float(c - b * b / (4 * a) if a > 0 and abs(b) < 2 * a else c + a - abs(b))


def offset_margins(
    observations,
    shift,
    coefficients,
    *,
    intercept: float = 0.0,
) -> OffsetMargins:
    """Bound a pair-product contrast on one shared interval.

    observations is (rows, pairs, 2). The signed shift is (pairs, 2)
    in the same units and already includes the offset radius. Each
    coefficient multiplies the product of the two channels of one pair.
    """
    z, delta = np.asarray(observations), np.asarray(shift)
    if (
        np.ma.isMaskedArray(observations)
        or np.ma.isMaskedArray(shift)
        or z.ndim != 3
        or not z.shape[0]
        or z.shape[2] != 2
        or delta.shape != z.shape[1:]
        or z.dtype.kind not in "iuf"
        or delta.dtype.kind not in "iuf"
        or not np.isfinite(z).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError(
            "expected finite observations (rows,pairs,2) and aligned shift (pairs,2)"
        )
    intercept = real_vector([intercept], "intercept", 1)[0]
    weights = real_vector(coefficients, "coefficients", z.shape[1])
    x, y = z.astype(float, copy=False).transpose(2, 0, 1)
    u, v = delta.astype(float, copy=False).T
    with np.errstate(over="raise", invalid="raise"):
        a = weights * u * v
        b = weights * (u * y + v * x)
        c = weights * x * y
        aa, bb, cc = a.sum(), b.sum(axis=1), c.sum(axis=1) + intercept
        shared = _quadratic_minimum(aa, bb, cc)
        endpoints = aa + cc - np.abs(bb)
        independent = _quadratic_minimum(a, b, c).sum(axis=1) + intercept
        scale = abs(intercept) + (
            np.abs(weights) * (np.abs(x) + np.abs(u)) * (np.abs(y) + np.abs(v))
        ).sum(axis=1)
    for i in np.flatnonzero(np.abs(shared) <= 32 * np.finfo(float).eps * scale):
        shared[i] = _exact_shared_minimum(x[i], y[i], u, v, weights, intercept)
    return OffsetMargins(shared, independent, endpoints)


class CorrelationSignClassifier(DecisionClassifier):
    """Signed interactions with common scales and deletion-stable class signs.

    A pair must have differing signs across classes, and each sign must survive
    every single training-row deletion within its class. Only an explicit
    raw-coordinate direction enables the shared-offset selective decision.
    """

    def __init__(
        self,
        *,
        pairs: tuple[tuple[int, int], ...] | None = None,
        max_features: int = 64,
        max_pairs: int = 16,
        min_correlation: float = 0.1,
        shrinkage: float = 3.0,
        offset_direction: tuple[float, ...] | None = None,
        offset_radius: float = 0.0,
    ):
        self.pairs = pairs
        self.max_features = max_features
        self.max_pairs = max_pairs
        self.min_correlation = min_correlation
        self.shrinkage = shrinkage
        self.offset_direction = offset_direction
        self.offset_radius = offset_radius

    def fit(self, X, y, sample_weight=None):
        x, c, w, classes, _ = self._training(X, y, sample_weight)
        limit = count(self.max_pairs, "max_pairs")
        threshold = number(self.min_correlation, "min_correlation")
        shrink = number(self.shrinkage, "shrinkage", positive=True)
        radius = number(self.offset_radius, "offset_radius")
        if threshold >= 1:
            raise ValueError("min_correlation must be below one")
        if (self.offset_direction is None) != (radius == 0):
            raise ValueError(
                "declare both an offset direction and a positive radius, or neither"
            )
        if np.min(np.bincount(c)) < 3:
            raise ValueError(
                "stable correlations require at least three rows per class"
            )
        candidates = _pairs(x, self.pairs, self.max_features, w)
        corr = np.zeros((len(classes), len(candidates)))
        for k in range(len(classes)):
            mask = c == k
            wk = w[mask] / w[mask].sum()
            if np.max(wk) >= 1:
                raise ValueError("insufficient effective class weight")
            centered = x[mask] - np.average(x[mask], axis=0, weights=wk)
            std = np.sqrt(wk @ np.square(centered))
            centered /= np.where(std > 0, std, 1)
            # A deletion changes the sign exactly when the corresponding
            # centered cross-product exceeds the aggregate in that direction.
            for lo in range(0, len(candidates), 128):
                i, j = candidates[lo : lo + 128].T
                products = centered[:, i] * centered[:, j]
                raw = wk @ products
                deleted = raw - (wk / (1 - wk))[:, None] * products
                stable = (np.sign(raw) * deleted > 32 * np.finfo(float).eps).all(axis=0)
                corr[k, lo : lo + len(i)] = np.where(
                    stable, raw / (1 + shrink * (wk @ wk)), 0
                )
        strength = np.min(np.abs(corr), axis=0)
        strength[
            (strength < threshold) | (corr.min(axis=0) >= 0) | (corr.max(axis=0) <= 0)
        ] = 0
        indices = _disjoint(candidates, strength, limit)
        if not len(indices):
            raise ValueError("no reliably opposite class correlation signs")
        self.pairs_ = candidates[indices]
        self.center_ = np.average(x, axis=0, weights=w)
        self.scale_ = np.sqrt(
            np.average(np.square(x - self.center_), axis=0, weights=w)
        )
        self.scale_[self.scale_ == 0] = 1
        self.strength_ = np.minimum(strength[indices], np.nextafter(1.0, 0.0))
        self.coefficients_ = (
            np.sign(corr[:, indices])
            * (2 * self.strength_ / (1 - self.strength_**2))
            / len(indices)
        )
        self.shift_ = None
        if radius > 0:
            direction = real_vector(
                self.offset_direction, "offset_direction", x.shape[1]
            )
            self.shift_ = (direction * radius / self.scale_)[self.pairs_]
            if not np.any(self.shift_) or not np.isfinite(self.shift_).all():
                raise ValueError("offset must have a finite effect on an active pair")
        self.classes_ = classes
        return self

    @property
    def _selective(self):
        return self.shift_ is not None

    def _coordinates(self, x):
        return ((x - self.center_) / self.scale_)[:, self.pairs_]

    def _bounds(self, z):
        if self.shift_ is None:
            raise ValueError("no shared offset was declared")
        result = [np.full((len(z), len(self.classes_)), np.inf) for _ in range(3)]
        for k, coef in enumerate(self.coefficients_):
            for j, rival in enumerate(self.coefficients_):
                if k == j:
                    continue
                m = offset_margins(z, self.shift_, coef - rival)
                for out, gap in zip(
                    result, (m.shared, m.independent, m.endpoints), strict=True
                ):
                    out[:, k] = np.minimum(out[:, k], gap)
        return OffsetMargins(*result)

    def margin_bounds(self, X):
        """Compare shared, independent per-pair and endpoint-only hypotheses."""
        return self._bounds(self._coordinates(self._values(X)))

    def _scores(self, x):
        z = self._coordinates(x)
        if self.shift_ is None:
            return z[:, :, 0] * z[:, :, 1] @ self.coefficients_.T
        return self._bounds(z).shared


@dataclass(frozen=True)
class VoteBounds:
    """Pairwise lower margins and unobserved fractions, indexed by row and class pair."""

    lower: np.ndarray
    unknown: np.ndarray


@dataclass(frozen=True)
class _Contest:
    left: int
    right: int
    pairs: np.ndarray
    thresholds: np.ndarray
    signed_weights: np.ndarray


class IntervalVoteClassifier(DecisionClassifier):
    """Learn weighted stumps on ordered differences and retain all unknown mass.

    A row receives a label only when one class beats every rival even if
    every unknown comparison is assigned against that class.
    """

    _allow_nan = True
    _selective = True

    def __init__(
        self,
        *,
        pairs: tuple[tuple[int, int], ...] | None = None,
        max_features: int = 16,
        max_pairs: int = 5,
        gap: float = 0.0,
    ):
        self.pairs = pairs
        self.max_features = max_features
        self.max_pairs = max_pairs
        self.gap = gap

    def _stump(self, delta, labels, weights):
        valid = np.isfinite(delta)
        if min(np.bincount(labels[valid], minlength=2)) < 2:
            return 0.0, 0.0
        order = np.argsort(delta[valid], kind="stable")
        x = delta[valid][order]
        cuts = np.flatnonzero(x[:-1] < x[1:])
        if not len(cuts):
            return 0.0, 0.0
        thresholds = x[cuts] / 2 + x[cuts + 1] / 2
        total = np.r_[0.0, np.cumsum(weights[valid][order])]
        below = np.searchsorted(x, thresholds - self.gap_, side="left")
        above = np.searchsorted(x, thresholds + self.gap_, side="right")
        advantage = (total[-1] - total[above] - total[below]) / 2
        best = np.argmax(np.abs(advantage))
        return thresholds[best], advantage[best]

    def fit(self, X, y, sample_weight=None):
        x, c, w, classes, _ = self._training(X, y, sample_weight)
        self.gap_ = number(self.gap, "gap")
        limit = count(self.max_pairs, "max_pairs")
        pairs = _pairs(x, self.pairs, self.max_features, w)
        contests = []
        for i, j in combinations(range(len(classes)), 2):
            rows = (c == i) | (c == j)
            labels = (c[rows] == j).astype(int)
            mass = w[rows] / np.bincount(labels, weights=w[rows])[labels]
            signed = mass * (2 * labels - 1)
            block = x[rows]
            with np.errstate(over="raise"):
                threshold, weights = np.asarray(
                    [
                        self._stump(block[:, a] - block[:, b], labels, signed)
                        for a, b in pairs
                    ]
                ).T
            weights[np.abs(weights) <= 32 * np.finfo(float).eps] = 0
            keep = _disjoint(pairs, np.abs(weights), limit)
            votes = weights[keep]
            if len(votes):
                votes /= np.sum(np.abs(votes))
            contests.append(_Contest(i, j, pairs[keep], threshold[keep], votes))
        if not any(len(co.pairs) for co in contests):
            raise ValueError("no informative observed comparisons")
        self.contests_ = tuple(contests)
        self.classes_ = classes
        return self

    def _contest_margins(self, x):
        for co in self.contests_:
            if len(co.pairs):
                a, b = co.pairs.T
                with np.errstate(over="raise"):
                    difference = x[:, a] - x[:, b] - co.thresholds
                known = np.isfinite(difference) & (np.abs(difference) > self.gap_)
                margin = np.where(known, np.sign(difference), 0) @ co.signed_weights
                missing = (~known) @ np.abs(co.signed_weights)
            else:
                margin = np.zeros(len(x))
                missing = np.ones(len(x))
            yield co.left, co.right, margin, missing

    def vote_bounds(self, X):
        """Return full per-rival diagnostics. Diagonal entries are not contests."""
        x = self._values(X)
        lower = np.zeros((len(x), len(self.classes_), len(self.classes_)))
        unknown = np.zeros_like(lower)
        for i, j, margin, missing in self._contest_margins(x):
            lower[:, i, j] = -margin - missing
            lower[:, j, i] = margin - missing
            unknown[:, i, j] = unknown[:, j, i] = missing
        return VoteBounds(lower, unknown)

    def _scores(self, x):
        scores = np.full((len(x), len(self.classes_)), np.inf)
        for i, j, margin, missing in self._contest_margins(x):
            scores[:, i] = np.minimum(scores[:, i], -margin - missing)
            scores[:, j] = np.minimum(scores[:, j], margin - missing)
        scores[np.abs(scores) <= 32 * np.finfo(float).eps] = 0
        return scores


@dataclass(frozen=True)
class SourceVotes:
    """Original votes, lower envelopes and class-wise deletion witnesses."""

    nominal: np.ndarray
    lower: np.ndarray
    worst_source: np.ndarray
    largest_change_source: np.ndarray


class SourceVoteClassifier(DecisionClassifier):
    """Kernel votes from class prototypes grouped by training source.

    A source receives equal total budget or its training mass. A positive
    uniform prior remains when any one source is removed. Source identifiers
    are sorted during fitting and only their integer positions are retained.
    """

    def __init__(
        self,
        *,
        prior_mass: float = 1.0,
        bandwidth: float = 1.0,
        mass: Literal["equal", "count"] = "equal",
    ):
        self.prior_mass = prior_mass
        self.bandwidth = bandwidth
        self.mass = mass

    def fit(self, X, y, sample_weight=None, *, sources=None):
        x, c, w, classes, active = self._training(X, y, sample_weight)
        codes = source_codes(sources, active)
        n_sources = int(codes.max() + 1)
        if self.mass not in ("equal", "count"):
            raise ValueError("mass must be equal or count")
        self.prior_mass_ = number(self.prior_mass, "prior_mass", positive=True)
        self.bandwidth_ = number(self.bandwidth, "bandwidth", positive=True)
        if self.prior_mass_ / len(classes) == 0:
            raise ValueError("the prior must leave positive mass for each class")
        cells, inverse = np.unique(codes * len(classes) + c, return_inverse=True)
        weights = np.bincount(inverse, weights=w)
        centers = np.zeros((len(cells), x.shape[1]))
        np.add.at(centers, inverse, x * w[:, None])
        centers /= weights[:, None]
        if not np.isfinite(centers).all():
            raise ValueError("nonfinite prototype coordinates")
        self.centers_ = centers
        self.source_indices_, self.class_indices_ = np.divmod(cells, len(classes))
        self.mass_ = (
            weights
            if self.mass == "count"
            else weights / np.bincount(codes, weights=w)[self.source_indices_]
        )
        self.n_sources_ = n_sources
        self.classes_ = classes
        return self

    def _votes(self, x):
        from scipy.spatial.distance import cdist

        k = len(self.classes_)
        s = self.n_sources_
        nominal = np.empty((len(x), k))
        lower = np.empty_like(nominal)
        worst = np.empty_like(nominal, dtype=np.intp)
        change = np.empty(len(x), dtype=np.intp)
        chunk = max(1, 1_000_000 // (k * s))
        for start in range(0, len(x), chunk):
            rows = slice(start, start + chunk)
            votes = np.zeros((len(x[rows]), s, k))
            dist = cdist(x[rows], self.centers_, "sqeuclidean")
            with np.errstate(over="raise", invalid="raise"):
                kernel = np.exp(
                    (-0.5 / x.shape[1]) * dist / self.bandwidth_ / self.bandwidth_
                )
                votes[:, self.source_indices_, self.class_indices_] = (
                    kernel * self.mass_
                )
                # Prefix and suffix sums avoid cancelling a dominant source
                # against the total before adding the prior.
                retained = np.full_like(votes, self.prior_mass_ / k)
                retained[:, 1:] += np.cumsum(votes[:, :-1], axis=1)
                retained[:, :-1] += np.cumsum(votes[:, :0:-1], axis=1)[:, ::-1]
                retained /= retained.sum(axis=2, keepdims=True)
                total = self.prior_mass_ / k + votes.sum(axis=1)
                nominal[rows] = total / total.sum(axis=1, keepdims=True)
            lower[rows] = retained.min(axis=1)
            worst[rows] = retained.argmin(axis=1)
            change[rows] = (
                np.abs(retained - nominal[rows, None, :]).sum(axis=2).argmax(axis=1)
            )
        return SourceVotes(nominal, lower, worst, change)

    def votes(self, X):
        """Return the unperturbed vote and each class's worst one-source deletion."""
        return self._votes(self._values(X))

    def _scores(self, x):
        return self._votes(x).lower
