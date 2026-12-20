"""Fit and apply conditional policies to probabilities from a frozen scorer."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy.stats import beta

from .conformal_risk import (
    DensityRatioProvenance,
    _finite_real,
    _hoeffding_upper_risk,
    _overlap,
    _sha256,
    _typed_key,
)

_GROUPS = ("", "site_ids", "batch_ids", "groups", "cohort_ids")


@dataclass(frozen=True)
class RiskPolicy:
    """Predeclared calibration and serving options.

    Selective classification conditions on predicted class. Prediction sets
    condition on candidate true class. An optional group refines either type.
    The caller must explicitly assert IID sampling to qualify for bounds.
    """

    mode: str = "selective"
    group_axis: str = ""
    min_stratum_size: int = 20
    threshold_grid: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9)
    target_risk: float = 0.1
    confidence_delta: float = 0.05
    alpha: float = 0.1
    calibration_fraction: float = 0.25
    random_state: int = 42
    assume_iid: bool = False

    def __post_init__(self):
        if (
            self.mode not in ("selective", "prediction_set")
            or self.group_axis not in _GROUPS
        ):
            raise ValueError("invalid risk policy mode or group_axis")
        for value in (
            self.target_risk,
            self.confidence_delta,
            self.alpha,
            self.calibration_fraction,
        ):
            if not _finite_real(value) or not 0 < value < 1:
                raise ValueError("risk parameters must be finite fractions in (0, 1)")
        if type(self.min_stratum_size) is not int or self.min_stratum_size < 1:
            raise ValueError("invalid min_stratum_size")
        if (
            type(self.assume_iid) is not bool
            or type(self.random_state) is not int
            or not 0 <= self.random_state < 2**32
        ):
            raise ValueError("invalid assume_iid or random_state")
        grid = self.threshold_grid
        if not (
            isinstance(grid, tuple)
            and grid
            and all(_finite_real(p) and 0 <= p <= 1 for p in grid)
            and tuple(sorted(set(grid))) == grid
        ):
            raise ValueError("threshold_grid must be an increasing tuple in [0, 1]")

    @property
    def class_role(self):
        return "true_class" if self.mode == "prediction_set" else "predicted_class"

    def to_record(self):
        return {**asdict(self), "threshold_grid": list(self.threshold_grid)}


@dataclass(frozen=True)
class RiskPrediction:
    """An ordinary prediction is returned on fallback. Only abstentions have no label."""

    classes: np.ndarray
    labels: np.ndarray
    ordinary: np.ndarray
    predicted_indices: np.ndarray
    prediction_sets: np.ndarray
    applied: np.ndarray
    abstained: np.ndarray
    reasons: tuple[str, ...]
    guarantee_status: tuple[str, ...]

    @property
    def accepted(self):
        return self.applied & ~self.abstained


def _positions(y, classes, n_rows):
    if np.ma.isMaskedArray(y) or np.asarray(y, dtype=object).shape != (n_rows,):
        raise ValueError("label alignment mismatch")
    lookup = {_typed_key(label): i for i, label in enumerate(classes)}
    if len(lookup) != len(classes) or len(lookup) < 2:
        raise ValueError("invalid typed class order")
    try:
        return np.array([lookup[_typed_key(label)] for label in y], dtype=int)
    except KeyError as exc:
        raise ValueError("label outside typed class order") from exc


def _group_keys(axis, groups, n):
    if not axis:
        if groups is not None:
            raise ValueError("unexpected serving groups")
        return [""] * n
    if groups is None:
        return [None] * n
    if (
        isinstance(groups, (str, bytes))
        or np.ma.isMaskedArray(groups)
        or np.asarray(groups, dtype=object).shape != (n,)
    ):
        raise ValueError("serving group alignment mismatch")
    keys = []
    for group in groups:
        value = group.item() if isinstance(group, np.generic) else group
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            keys.append(None)
        elif type(value) in (str, int, float, bool):
            keys.append(_sha256([axis, _typed_key(value)]))
        else:
            raise ValueError("unsupported serving group identifier")
    return keys


def _supported(diagnostic, ratio):
    return (
        diagnostic["effective_sample_size"] >= ratio["minimum_effective_sample_size"]
        and diagnostic["overlap_fraction"] >= ratio["minimum_overlap"]
    )


def _weights(density_ratio, split):
    if density_ratio is None:
        return None, {}
    if type(density_ratio) is not DensityRatioProvenance:
        raise ValueError("expected DensityRatioProvenance")
    if (
        density_ratio.training_rows_sha256 != split["training_rows_sha256"]
        or density_ratio.feature_schema_sha256 != split["feature_schema_sha256"]
    ):
        raise ValueError("density_ratio_provenance_mismatch")
    raw = density_ratio._checked_ratios(
        n_calibration=split["n_calibration"],
        calibration_rows_sha256=split["calibration_rows_sha256"],
        context_fingerprint=split["context_fingerprint"],
    )
    data = {
        f.name: getattr(density_ratio, f.name)
        for f in fields(density_ratio)
        if f.name != "ratios"
    }
    data.update(_overlap(raw, density_ratio.clip_min, density_ratio.clip_max))
    return raw, data


def _set_quantile(scores, alpha, weights, maximum_mass):
    # A query has an atom at +infinity. For clipped importance weights
    # use the largest possible query mass so thresholds are fixed at fit.
    ordered = np.argsort(scores)
    if weights is None:
        rank = math.ceil((len(scores) + 1) * (1 - alpha))
    else:
        cumulative = np.cumsum(weights[ordered] / maximum_mass)
        mass = (1 - alpha) * (cumulative[-1] + 1)
        rank = 1 + np.searchsorted(cumulative, mass, side="left")
    return 1.0 if rank > len(scores) else float(scores[ordered[rank - 1]])


def _select(policy, confidences, errors, weights, delta, ratio, raw):
    for threshold in policy.threshold_grid:
        take = confidences >= threshold
        accepted = int(take.sum())
        if accepted < policy.min_stratum_size:
            continue
        overlap = {}
        if weights is not None:
            overlap = _overlap(raw[take], ratio["clip_min"], ratio["clip_max"])
            if not _supported(overlap, ratio):
                continue
            scaled = weights[take] / weights[take].max()
            risk = float(np.average(errors[take], weights=scaled))
        else:
            risk = float(errors[take].mean())
        upper = (
            None
            if delta is None
            else _hoeffding_upper_risk(int(errors[take].sum()), accepted, delta=delta)
        )
        if (risk if upper is None else upper) <= policy.target_risk:
            return {
                "threshold": threshold,
                "accepted": accepted,
                "risk": risk,
                "risk_upper": upper,
                "accepted_overlap": overlap,
            }
    return {"fallback_reason": "no_risk_qualified_threshold"}


def _calibrate(policy, probabilities, truth, keys, *, iid, density_ratio, split):
    raw, ratio = _weights(density_ratio, split)
    if any(key is None for key in keys):
        raise ValueError("missing calibration group identifier")
    predicted = probabilities.argmax(axis=1)
    role = predicted if policy.mode == "selective" else truth
    strata = {}
    for key in sorted(set(keys)):
        for position in range(probabilities.shape[1]):
            strata[key, position] = []
    for i, key in enumerate(keys):
        strata[key, role[i]].append(i)
    delta = None
    if iid and not ratio and policy.mode == "selective":
        delta = policy.confidence_delta / (len(strata) * len(policy.threshold_grid))
        if delta < np.finfo(float).tiny:
            raise ValueError("confidence_delta too small for policy family")
    rows = []
    for (key, position), indices in strata.items():
        points = np.array(indices, dtype=int)
        row = {
            "group_sha256": key,
            "class_index": position,
            "count": len(indices),
            "threshold": None,
            "fallback_reason": "",
            "overlap": {},
            "accepted": None,
            "accepted_overlap": {},
            "risk": None,
            "risk_upper": None,
        }
        rows.append(row)
        weights = None
        if ratio and indices:
            lo, hi = ratio["clip_min"], ratio["clip_max"]
            row["overlap"] = _overlap(raw[points], lo, hi)
            weights = np.clip(raw[points], lo, hi)
        if len(points) < policy.min_stratum_size:
            row["fallback_reason"] = "insufficient_mondrian_stratum"
        elif ratio and (
            not _supported(ratio, ratio) or not _supported(row["overlap"], ratio)
        ):
            row["fallback_reason"] = "density_ratio_overlap_failure"
        elif policy.mode == "prediction_set":
            row["threshold"] = _set_quantile(
                1 - probabilities[points, position],
                policy.alpha,
                weights,
                ratio.get("clip_max"),
            )
        else:
            row.update(
                _select(
                    policy,
                    probabilities[points, position],
                    truth[points] != position,
                    weights,
                    delta,
                    ratio,
                    None if raw is None else raw[points],
                )
            )
    if policy.mode == "prediction_set":
        # Incomplete class support makes the whole group unavailable.
        width = probabilities.shape[1]
        for offset in range(0, len(rows), width):
            members = rows[offset : offset + width]
            reason = next(
                (r["fallback_reason"] for r in members if r["fallback_reason"]), ""
            )
            if reason:
                for r in members:
                    r.update(threshold=None, fallback_reason=reason)
    return rows, ratio


def _status(policy, iid, weighted, rows):
    if not any(row["threshold"] is not None for row in rows):
        return "not_available"
    if not iid or weighted:
        return "empirical_only"
    return (
        "iid_selective_risk" if policy.mode == "selective" else "iid_mondrian_coverage"
    )


def _apply(policy, rows, status, probabilities, classes, keys, *, default_labels=None):
    predicted = probabilities.argmax(axis=1)
    if default_labels is None:
        default_labels = classes[predicted]
    sets = np.zeros_like(probabilities, dtype=bool)
    applied = np.zeros(len(keys), dtype=bool)
    lookup = {}
    for row in rows:
        lookup.setdefault(row["group_sha256"], {})[row["class_index"]] = row
    reasons = []
    for i, (key, k) in enumerate(zip(keys, predicted)):
        group = lookup.get(key)
        if not group:
            reasons.append("missing_group" if key is None else "unknown_group")
            continue
        if policy.mode == "prediction_set":
            unavailable = next(
                (r["fallback_reason"] for r in group.values() if r["fallback_reason"]),
                "",
            )
            if unavailable:
                reasons.append(unavailable)
                continue
            sets[i] = [
                1 - probabilities[i, j] <= group[j]["threshold"]
                for j in range(len(classes))
            ]
            reasons.append(
                ("empty_set" if not sets[i].any() else "multiple_classes")
                if sets[i].sum() != 1
                else ""
            )
        else:
            row = group[k]
            if row["fallback_reason"]:
                reasons.append(row["fallback_reason"])
                continue
            sets[i, k] = probabilities[i, k] >= row["threshold"]
            reasons.append("" if sets[i, k] else "below_threshold")
        applied[i] = True
    abstained = applied & (sets.sum(axis=1) != 1)
    labels = default_labels.astype(object)
    accepted = applied & ~abstained
    labels[accepted] = classes[sets[accepted].argmax(axis=1)]
    labels[abstained] = None
    return RiskPrediction(
        classes.copy(),
        labels,
        default_labels,
        predicted,
        sets,
        applied,
        abstained,
        tuple(reasons),
        tuple(status if used else "not_available" for used in applied),
    )


def _mean(values):
    return float(values.mean()) if values.size else None


def _lower(values, delta):
    # One-sided Clopper-Pearson. Descriptive only under dependence or shift.
    n = len(values)
    k = int(values.sum())
    if not n:
        return None
    return float(beta.ppf(delta, k, n - k + 1)) if k else 0.0


def _evaluate(policy, prediction, y, keys):
    n = len(keys)
    classes = prediction.classes
    truth = _positions(y, classes, n)
    ordinary = _positions(prediction.ordinary, classes, n)
    default_correct = ordinary == truth
    contained = prediction.prediction_sets[np.arange(n), truth]
    correct = np.where(
        prediction.applied, contained & prediction.accepted, default_correct
    )

    def metrics(ix):
        applied = ix & prediction.applied
        accepted = ix & prediction.accepted
        recalls = [_mean(correct[ix & (truth == k)]) for k in range(len(classes))]
        return {
            "n": int(ix.sum()),
            "applied": int(applied.sum()),
            "fallback": int((ix & ~prediction.applied).sum()),
            "accepted": int(accepted.sum()),
            "coverage": _mean(accepted[ix]),
            "coverage_lcb": _lower(accepted[ix], policy.confidence_delta),
            "abstention_rate": _mean(prediction.abstained[ix]),
            "selective_risk": _mean(~correct[accepted]),
            "set_coverage": _mean(contained[applied]),
            "set_coverage_lcb": _lower(contained[applied], policy.confidence_delta),
            "mean_set_size": _mean(prediction.prediction_sets[applied].sum(axis=1)),
            "worst_class_recall": min(
                (v for v in recalls if v is not None), default=None
            ),
            "paired_harms": int(np.sum(ix & default_correct & ~correct)),
            "paired_gains": int(np.sum(ix & ~default_correct & correct)),
        }

    role = prediction.predicted_indices if policy.mode == "selective" else truth
    group_vector = np.asarray(keys, dtype=object)
    return {
        "marginal": metrics(np.ones(n, dtype=bool)),
        "strata": [
            {
                "class_index": k,
                "group_sha256": key,
                **metrics((role == k) & (group_vector == key)),
            }
            for key in sorted(set(keys), key=str)
            for k in range(len(classes))
        ],
        "fallback_counts": dict(
            Counter(
                reason
                for reason, used in zip(prediction.reasons, prediction.applied)
                if not used
            )
        ),
        "bounds": "pointwise_clopper_pearson_descriptive_unless_independent_iid_evaluation",
    }
