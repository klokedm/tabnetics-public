"""Explicit category controls for a single field or a fixed token dictionary."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold
from sklearn.utils import murmurhash3_32
from sklearn.utils.validation import check_is_fitted, validate_data

from tabnetics.core._checks import count, number, real_array, unit_mass


def _key(value):
    if not pd.api.types.is_scalar(value):
        raise ValueError("Categories must be scalar")
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    return type(value), value


def _keys(X):
    x = np.asarray(X, dtype=object)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1 or not x.size:
        raise ValueError("Require a nonempty single field")
    return [_key(v) for v in x]


def _units(groups, n):
    if groups is None:
        return np.arange(n)
    keys = _keys(groups)
    if len(keys) != n or None in keys:
        raise ValueError("Require a known unit for each row")
    ids = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    return np.array([ids[k] for k in keys])


def _encode(keys, mapping, default):
    result = np.zeros((len(keys), len(default) + 2))
    for i, k in enumerate(keys):
        result[i, :-2] = mapping.get(k, default)
        result[i, -2] = k is None
        result[i, -1] = k is not None and k not in mapping
    return result


class BudgetTargetEncoder(TransformerMixin, BaseEstimator):
    """Cross-fit bounded scalar targets with one contribution per level and unit.

    Output is the smoothed mean plus separate missing and unseen flags.
    Use fit_transform on training rows and transform on held-out rows.
    """

    def __init__(self, *, prior: float = 0.5, max_change: float = 0.1, folds: int = 5):
        self.prior = prior
        self.max_change = max_change
        self.folds = folds

    def fit(self, X, y, *, groups=None):
        keys = _keys(X)
        values = real_array(y, "targets", shape=(len(keys),))
        units = _units(groups, len(keys))
        prior = number(self.prior, "prior", 0.0, 1.0)
        bound = number(self.max_change, "max_change", np.finfo(float).eps, 1.0)
        if np.any((values < 0) | (values > 1)):
            raise ValueError("Require targets in [0,1]")
        per_unit = defaultdict(list)
        for key, row, v in zip(keys, units, values, strict=True):
            if key is not None:
                per_unit[key, row].append(v)
        pooled = defaultdict(list)
        for (key, _), outcomes in per_unit.items():
            pooled[key].append(float(np.mean(outcomes)))
        self.counts_ = {k: len(v) for k, v in pooled.items()}
        self.pseudo_mass_ = max(1.0, 1 / bound - min(self.counts_.values(), default=1))
        a = self.pseudo_mass_
        self.mapping_ = {
            k: ((sum(v) + a * prior) / (len(v) + a),) for k, v in pooled.items()
        }
        self.prior_ = prior
        return self

    def transform(self, X):
        check_is_fitted(self, "mapping_")
        return _encode(_keys(X), self.mapping_, [self.prior_])

    def fit_transform(self, X, y, *, groups=None):
        x = np.asarray(X, dtype=object)
        keys = _keys(x)
        values = real_array(y, "targets", shape=(len(keys),))
        units = _units(groups, len(keys))
        n = count(self.folds, "folds", 2, len(np.unique(units)))
        result = np.empty((len(x), 3))
        for train, test in GroupKFold(n).split(x, groups=units):
            model = BudgetTargetEncoder(
                prior=self.prior, max_change=self.max_change, folds=n
            )
            model.fit(x[train], values[train], groups=units[train])
            result[test] = model.transform(x[test])
        self.fit(x, values, groups=units)
        return result


class SiblingEncoder(TransformerMixin, BaseEstimator):
    """Encode declared binary taxonomy forks with parent and child coordinates.

    Each fork contains two nonempty, disjoint tuples of leaves. A zero-mass
    child or low-energy split suppresses only that fork's contrast.
    """

    def __init__(self, forks, *, min_energy: float = 0.0):
        self.forks = forks
        self.min_energy = min_energy

    def fit(self, X, y=None, *, sample_weight=None):
        keys = _keys(X)
        w = unit_mass(sample_weight, len(keys))
        minimum = number(self.min_energy, "min_energy", 0.0)
        masses = defaultdict(float)
        for key, mass in zip(keys, w, strict=True):
            if key is not None and mass > 0:
                masses[key] += mass
        mapping = {k: [] for k in masses}
        energy = []
        for left, right in self.forks:
            a, b = set(_keys(left)), set(_keys(right))
            if None in a | b or a & b:
                raise ValueError("Use disjoint nonmissing child sets")
            p, q = (sum(masses.get(k, 0.0) for k in part) for part in (a, b))
            e = p * q / (p + q) if p + q > 0 else 0.0
            for k, entry in mapping.items():
                entry.append(float(k in a or k in b))
                if e > 0 and e >= minimum:
                    entry.append(
                        q / (p + q) if k in a else -p / (p + q) if k in b else 0.0
                    )
            energy.append(e)
        if not energy or not mapping:
            raise ValueError("Need observed categories and at least one fork")
        self.energy_ = tuple(energy)
        self.mapping_ = mapping
        self.width_ = len(next(iter(mapping.values())))
        return self

    def transform(self, X):
        check_is_fitted(self, "mapping_")
        return _encode(_keys(X), self.mapping_, np.zeros(self.width_))


class SignedTokenBuckets(TransformerMixin, BaseEstimator):
    """Two sparse banks over a fixed token-count vocabulary.

    Token columns must retain their identities at replay. Co-occurring tokens in
    the same bucket form conflict edges. Only one- and two-token buckets admit
    unconditional decoding, even if a larger graph happens to be bipartite.
    """

    def __init__(self, width: int, *, seed: int = 0):
        self.width = width
        self.seed = seed

    def fit(self, X, y=None):
        x = sparse.csr_matrix(
            validate_data(self, X, dtype=np.float64, accept_sparse="csr"), copy=True
        )
        x.sum_duplicates()
        x.eliminate_zeros()
        width = count(self.width, "width", 1)
        seed = count(self.seed, "seed", 0, 2**32 - 1)
        d = x.shape[1]
        ids = np.array(
            [murmurhash3_32(str(j), seed=seed, positive=True) % width for j in range(d)]
        )
        buckets = defaultdict(list)
        for j, h in enumerate(ids):
            buckets[h].append(j)
        graph = [set() for _ in range(d)]
        for row in range(len(x.indptr) - 1):
            present = defaultdict(list)
            for j in x.indices[x.indptr[row] : x.indptr[row + 1]]:
                present[ids[j]].append(j)
            for active in present.values():
                for i, j in combinations(active, 2):
                    graph[i].add(j)
                    graph[j].add(i)
        signs = np.zeros(d, dtype=int)
        odd = set()
        for h, tokens in buckets.items():
            if len(tokens) == 2:
                signs[tokens] = (1, -1)
                continue
            for root in tokens:
                if signs[root]:
                    continue
                signs[root] = 1
                stack = [root]
                while stack:
                    i = stack.pop()
                    for j in sorted(graph[i]):
                        if not signs[j]:
                            signs[j] = -signs[i]
                            stack.append(j)
                        elif signs[j] == signs[i]:
                            odd.add(h)
        self.ids_ = ids
        self.signs_ = signs
        self.sizes_ = np.bincount(ids, minlength=width)
        self.unresolved_ = self.sizes_ > 2
        self.odd_cycles_ = tuple(sorted(odd))
        self.operator_ = sparse.csr_matrix(
            (
                np.r_[np.ones(d), signs],
                (np.tile(np.arange(d), 2), np.r_[ids, ids + width]),
            ),
            shape=(d, 2 * width),
        )
        return self

    def transform(self, X):
        check_is_fitted(self, "operator_")
        x = validate_data(self, X, reset=False, dtype=np.float64, accept_sparse="csr")
        return sparse.csr_matrix(x) @ self.operator_

    def inverse_transform(self, X):
        check_is_fitted(self, "operator_")
        if np.any(self.unresolved_):
            raise ValueError(
                "Decoding disabled for unresolved bucket with more than two tokens"
            )
        x = sparse.csr_matrix(X)
        if x.shape[1] != self.operator_.shape[1]:
            raise ValueError("Bucket width mismatch")
        return 0.5 * (x @ self.operator_.T)


def match_or_unknown(similarities, radii, *, threshold: float):
    """Return one-hot matches and a final unmatched coordinate.

    Inputs list similarities to a fixed ordered dictionary for each query.
    A candidate must clear the threshold and beat every rival upper endpoint.
    """
    scores = real_array(similarities, "similarities", 2)
    err = real_array(radii, "radii", 2, shape=scores.shape)
    floor = number(threshold, "threshold", 0.0, 1.0)
    if np.any(err < 0) or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Require bounded similarities and nonnegative radii")
    winner = scores.argmax(axis=1)
    rows = np.arange(len(scores))
    upper = scores + err
    upper[rows, winner] = -np.inf
    lower = (scores - err)[rows, winner]
    ok = (lower > floor) & (lower > upper.max(axis=1))
    out = np.zeros((len(scores), scores.shape[1] + 1))
    out[rows, np.where(ok, winner, -1)] = 1.0
    return out


@dataclass(frozen=True)
class OrdinalCalibration:
    levels: tuple
    values: tuple[float, ...]
    repair_cost: float
    fallback: bool

    def transform(self, X):
        """Apply the reference to units outside the calibration sample."""
        values = (
            np.eye(len(self.levels))
            if self.fallback
            else np.asarray(self.values)[:, None]
        )
        return _encode(
            _keys(X),
            dict(zip(self.levels, values, strict=True)),
            np.zeros(values.shape[1]),
        )


def calibrate_ordinal(levels, means, masses, *, budget: float) -> OrdinalCalibration:
    """Budget weighted isotonic distortion on independent calibration summaries.

    Input means follow the declared order. Zero-mass levels are unknown at
    replay. If the total repair exceeds budget, emit unordered indicators.
    """
    keys = _keys(levels)
    x = real_array(means, "level means", shape=(len(keys),))
    w = real_array(masses, "masses", shape=x.shape)
    limit = number(budget, "budget", 0.0)
    if len(set(keys)) != len(keys) or None in keys or w.min() < 0 or w.max() <= 0:
        raise ValueError("Require distinct nonmissing levels and valid masses")
    stack = []
    active = []
    cost = 0.0
    for key, value, mass in zip(keys, x, w, strict=True):
        if not mass:
            continue
        active.append(key)
        stack.append((1, value, mass))
        while len(stack) > 1 and stack[-2][1] > stack[-1][1]:
            m, b, q = stack.pop()
            n, a, p = stack.pop()
            cost += p * q / (p + q) * (a - b) ** 2
            stack.append((n + m, (p * a + q * b) / (p + q), p + q))
    ordered = tuple(float(v) for n, v, _ in stack for _ in range(n))
    if not np.isfinite(ordered).all() or np.any(np.diff(ordered) < 0):
        raise ValueError("Numerical ordinal repair failed")
    return OrdinalCalibration(tuple(active), ordered, float(cost), bool(cost > limit))
