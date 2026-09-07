"""Opt-in train-fitted correlation cliques with conservative representatives.

This kernel is not wired into production selection defaults. Correlation groups
are empirical cliques, not causal modules. Location/scale champions and multiple
representatives protect some marginal signals, not arbitrary conditional signal.
The fit workspace is O(n*p + n*block_size + p), with O(n*p*p + C*n*p) work
in the worst case (C observed classes, zero for regression).
There is no retained p-by-p matrix or graph; this is not a process RSS guarantee.
"""

import hashlib
import json
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


def _ids(values, width):
    if isinstance(values, (str, bytes)):
        raise TypeError("feature_ids_must_be_a_sequence")
    ids = tuple(values)
    if len(ids) != width or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("feature_ids_require_one_nonempty_string_per_column")
    if len(set(ids)) != width:
        raise ValueError("feature_ids_must_be_unique")
    return ids


def _matrix(X):
    if np.ma.isMaskedArray(X):
        raise ValueError("grouped_correlation_masked_features_unsupported")
    values = np.asarray(X)
    if values.ndim != 2 or values.dtype.kind not in "biuf":
        raise ValueError("grouped_correlation_requires_dense_numeric_matrix")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("grouped_correlation_requires_finite_features")
    return values


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name}_must_be_integer_at_least_{minimum}")
    return int(value)


def _unit_columns(values):
    """Avoid overflow before centering; constant columns become exact zeros."""
    z = np.array(values.T, dtype=np.float64, order="C", copy=True)
    if z.shape[1] == 0:
        return z
    scale = np.max(np.abs(z), axis=1)
    z /= np.where(scale > 0, scale, 1.0)[:, None]
    z -= z.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.einsum("ij,ij->i", z, z))
    z /= np.where(norm > 0, norm, 1.0)[:, None]
    return z


def _digest(ids, values, target, config):
    digest = hashlib.sha256(json.dumps(ids, ensure_ascii=True).encode())
    digest.update(str(values.shape).encode())
    # Iterate rows to avoid another full C-contiguous matrix copy.
    for row in values:
        digest.update(np.ascontiguousarray(row, dtype="<f8").tobytes())
    digest.update(str(target.dtype).encode())
    if target.dtype.kind == "S":
        labels = [bytes(label).hex() for label in target]
    else:
        labels = target.tolist()
    digest.update(json.dumps(labels, ensure_ascii=True, allow_nan=False).encode())
    digest.update(json.dumps(config, sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class GroupedCorrelationFit:
    """Immutable mappings only: no labels, matrix, or live estimator retained.

    IDs refer to the supplied selector-input schema, not inferred identities of
    biological features. Transform accepts reordered columns only with the same
    exact ID set. Public diagnostics deliberately omit per-feature memberships.
    """

    feature_ids: tuple[str, ...]
    selected_ids: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    primary_scores: tuple[float, ...]
    retention_reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reason: str
    problem_type: str
    threshold: float
    block_size: int
    min_representatives: int
    min_class_count: int
    protected_ids: tuple[str, ...]
    training_sha256: str
    pair_tests: int
    max_comparison_batch: int

    @property
    def selected_indices(self):
        positions = {name: i for i, name in enumerate(self.feature_ids)}
        return np.array([positions[name] for name in self.selected_ids], dtype=np.int64)

    def transform(self, X, *, feature_ids):
        values = _matrix(X)
        ids = _ids(feature_ids, values.shape[1])
        if set(ids) != set(self.feature_ids):
            raise ValueError("grouped_correlation_transform_feature_identity_mismatch")
        positions = {name: i for i, name in enumerate(ids)}
        return values[:, [positions[name] for name in self.selected_ids]]

    def diagnostics(self):
        return {
            "schema": "grouped_correlation_kernel_v1",
            "scope": "supplied_selector_input_feature_ids_and_training_rows",
            "promotion_eligible": False,
            "reason": self.reason,
            "problem_type": self.problem_type,
            "input_features": len(self.feature_ids),
            "retained_features": len(self.selected_ids),
            "group_count": len(self.groups),
            "max_group_size": max(map(len, self.groups), default=0),
            "threshold": self.threshold,
            "correlation_boundary_epsilon": 1e-12,
            "block_size": self.block_size,
            "min_representatives": self.min_representatives,
            "min_class_count": self.min_class_count,
            "protected_count": len(self.protected_ids),
            "retention_reason_counts": {
                reason: sum(reason in reasons for _, reasons in self.retention_reasons)
                for reason in sorted(
                    {r for _, reasons in self.retention_reasons for r in reasons}
                )
            },
            "training_sha256": self.training_sha256,
            "pair_tests": self.pair_tests,
            "max_comparison_batch": self.max_comparison_batch,
            "workspace_bound": "O(n*p+n*block_size+p), not total process RSS",
            "signal_preservation": "marginal_location_scale_safeguards_only",
        }


def fit_grouped_correlation(
    X,
    y,
    *,
    feature_ids,
    problem_type="classification",
    threshold=0.9,
    block_size=256,
    min_representatives=2,
    min_class_count=2,
    protected_feature_ids=(),
):
    """Fit disjoint relevance-ordered correlation cliques on training rows only.

    Each group starts at the highest-priority unassigned feature. A later member
    must correlate strictly above threshold+1e-12 with EVERY accepted member.
    Failed candidates remain available to seed/join subsequent groups. Constants
    remain singletons. Scores are rounded to 12 decimals, then unique stable IDs
    break ties; floating-point row invariance is limited by this boundary rule.

    Classification priority is eta-squared. Each group retains its first two
    (or more) priority members, every class location/scale champion, and explicit
    protected IDs. Regression uses squared linear correlation and the declared
    minimum representatives, without a nonlinear-utility claim. Unsupported
    sample counts/degenerate targets preserve all features with an explicit
    reason; malformed labels/configurations fail, rather than silently adapting.
    """
    values = _matrix(X)
    n, p = values.shape
    ids = _ids(feature_ids, p)
    block_size = _integer(block_size, "block_size", 1)
    min_representatives = _integer(min_representatives, "min_representatives", 2)
    min_class_count = _integer(min_class_count, "min_class_count", 2)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or not 0 < threshold <= 1
    ):
        raise ValueError("threshold_must_be_finite_in_0_1")
    if problem_type not in {"classification", "regression"}:
        raise ValueError("problem_type_must_be_classification_or_regression")
    protected = _ids(protected_feature_ids, len(protected_feature_ids))
    if not set(protected).issubset(ids):
        raise ValueError("protected_feature_ids_not_in_input_schema")
    if np.ma.isMaskedArray(y):
        raise ValueError("grouped_correlation_masked_target_unsupported")
    target = np.asarray(y)
    if target.ndim != 1 or len(target) != n or target.dtype.kind not in "biufUS":
        raise ValueError("target_requires_aligned_numeric_or_string_vector")
    if target.dtype.kind in "biuf" and not np.isfinite(target).all():
        raise ValueError("target_requires_finite_values")
    if target.dtype.kind in "US" and np.any(
        target == (b"" if target.dtype.kind == "S" else "")
    ):
        raise ValueError("target_requires_nonempty_labels")
    if problem_type == "regression" and target.dtype.kind not in "biuf":
        raise ValueError("regression_requires_numeric_target")
    fingerprint = _digest(
        ids,
        values,
        target,
        {
            "problem_type": problem_type,
            "threshold": float(threshold),
            "block_size": block_size,
            "min_representatives": min_representatives,
            "min_class_count": min_class_count,
            "protected_ids": sorted(protected),
            "policy": "clique_eta_or_corr2_location_scale_v1",
            "epsilon": 1e-12,
        },
    )
    reason = "fitted"
    classes = np.array([])
    encoded = np.zeros(n, dtype=int)
    counts = np.array([], dtype=int)
    if n < 2:
        reason = "preserved_all_insufficient_rows"
    elif problem_type == "classification":
        classes, encoded, counts = np.unique(
            target, return_inverse=True, return_counts=True
        )
        if len(classes) < 2:
            reason = "preserved_all_degenerate_target"
        elif counts.min() < min_class_count:
            reason = "preserved_all_insufficient_class_support"
    elif np.all(target == target[0]):
        reason = "preserved_all_degenerate_target"

    scores = np.zeros(p, dtype=float)
    if reason != "fitted" or not p:
        ordered = tuple(sorted(ids))
        return GroupedCorrelationFit(
            ids,
            ordered,
            tuple((x,) for x in ordered),
            tuple(scores),
            tuple((x, (reason,)) for x in ordered),
            reason,
            problem_type,
            float(threshold),
            block_size,
            min_representatives,
            min_class_count,
            tuple(sorted(protected)),
            fingerprint,
            0,
            0,
        )

    z = _unit_columns(values)
    if problem_type == "classification":
        for cls, count in enumerate(counts):
            for start in range(0, p, block_size):
                stop = min(p, start + block_size)
                means = z[start:stop, :][:, encoded == cls].mean(axis=1)
                scores[start:stop] += count * means**2
    else:
        target_unit = _unit_columns(np.asarray(target, dtype=float)[:, None])[0]
        scores = np.square(z @ target_unit)
    scores = np.round(np.clip(scores, 0.0, 1.0), decimals=12)
    order = np.array(sorted(range(p), key=lambda j: (-scores[j], ids[j])), dtype=int)
    unassigned = np.ones(p, dtype=bool)
    groups = []
    pair_tests = 0
    largest_batch = 0
    for anchor in order:
        if not unassigned[anchor]:
            continue
        group = [int(anchor)]
        unassigned[anchor] = False
        pool = order[unassigned[order]]
        member = int(anchor)
        while pool.size:
            # Only an O(p) boolean vector and O(n*B) feature tile are temporary.
            eligible = np.empty(len(pool), dtype=bool)
            for start in range(0, len(pool), block_size):
                batch = pool[start : start + block_size]
                corr = np.abs(z[batch] @ z[member])
                eligible[start : start + len(batch)] = np.isfinite(corr) & (
                    np.clip(corr, 0.0, 1.0) > float(threshold) + 1e-12
                )
                pair_tests += len(batch)
                largest_batch = max(largest_batch, len(batch))
            pool = pool[eligible]
            if not pool.size:
                break
            member = int(pool[0])
            group.append(member)
            unassigned[member] = False
            pool = pool[1:]
        groups.append(group)

    retention = {name: {"explicit_protected"} for name in protected}

    def retain(name, reason):
        retention.setdefault(name, set()).add(reason)

    for group in groups:
        for j in group[:min_representatives]:
            retain(ids[j], "minimum_representatives")
        if problem_type != "classification" or len(group) <= min_representatives:
            continue
        # Per-class passes avoid storing a class-by-feature score matrix.
        for cls, count in enumerate(counts):
            mask = encoded == cls
            best_location = (-np.inf, "")
            best_scale = (-np.inf, "")
            for start in range(0, len(group), block_size):
                batch = group[start : start + block_size]
                tile = z[batch]
                inside, outside = tile[:, mask], tile[:, ~mask]
                location = np.abs(inside.mean(axis=1) - outside.mean(axis=1))
                location *= np.sqrt(float(count) * (n - count) / n)
                scale = n * np.abs(inside.var(axis=1) - outside.var(axis=1))
                for j, loc, scl in zip(batch, location, scale):
                    name = ids[j]
                    loc, scl = float(np.round(loc, 12)), float(np.round(scl, 12))
                    if loc > best_location[0] or (
                        loc == best_location[0] and name < best_location[1]
                    ):
                        best_location = (loc, name)
                    if scl > best_scale[0] or (
                        scl == best_scale[0] and name < best_scale[1]
                    ):
                        best_scale = (scl, name)
            retain(best_location[1], "location_champion")
            retain(best_scale[1], "scale_champion")
    return GroupedCorrelationFit(
        ids,
        tuple(sorted(retention)),
        tuple(tuple(ids[j] for j in g) for g in groups),
        tuple(float(x) for x in scores),
        tuple(
            (name, tuple(sorted(reasons)))
            for name, reasons in sorted(retention.items())
        ),
        reason,
        problem_type,
        float(threshold),
        block_size,
        min_representatives,
        min_class_count,
        tuple(sorted(protected)),
        fingerprint,
        pair_tests,
        largest_batch,
    )
