"""Research-only source-group cross-fitting with the actual runtime router.

Each source contributes one paired query. The caller establishes the source
closure and supplies descriptors computed on support rows only. These helpers
do not inspect evaluation labels or historical profile libraries.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from tabnetics.auto_router.runtime import (
    SCORE_ROUTER_ARTIFACT_TYPE,
    DescriptorOODGate,
    ScoreExpandedRouter,
    ScoreRouterConfig,
    router_base_sha256,
)
from tabnetics.auto_router.source_identity import identity_sha256
from tabnetics.auto_router.uncertainty import (
    RouterOutcomeRow,
    RouterUncertaintyError,
    fit_crossfit_router_uncertainty,
    router_descriptor_schema_sha256,
)

METRICS = ("balanced_accuracy", "macro_f1")


def utility(scores):
    """Fixed utility in both base predictions and measured paired outcomes."""
    return 0.7 * scores["balanced_accuracy"] + 0.3 * scores["macro_f1"]


def _validate(cases, actions, features, excluded):
    ids = [a["id"] for a in actions]
    if not features or len(set(features)) != len(features):
        raise RouterUncertaintyError("unique descriptor features required")
    if len(set(ids)) != len(ids) or "default" not in ids or len(ids) < 2:
        raise RouterUncertaintyError(
            "a fixed default and distinct challengers are required"
        )
    fields = {"enabled_methods", "config_overrides", "classification_overrides"}
    for action in actions:
        if set(action) - fields - {"id"}:
            raise RouterUncertaintyError("unexpected action metadata")
        if action["id"] == "default" and any(action.get(k) for k in fields):
            raise RouterUncertaintyError(
                "guard fallback cannot override the fixed default"
            )
    for field in ("dataset_id", "source_id", "split_fingerprint"):
        if len({c[field] for c in cases}) != len(cases):
            raise RouterUncertaintyError(f"duplicate {field} in source roster")
    if {c["source_id"] for c in cases} & set(excluded):
        raise RouterUncertaintyError("frozen source entered training")
    for c in cases:
        if set(c["scores"]) != set(ids) or set(c["descriptor"]) != set(features):
            raise RouterUncertaintyError("incomplete candidate or descriptor identity")
        if not np.isfinite([c["descriptor"][k] for k in features]).all():
            raise RouterUncertaintyError("nonfinite training descriptor")
        for score in c["scores"].values():
            if any(not 0 <= score[key] <= 1 for key in METRICS):
                raise RouterUncertaintyError("invalid paired score")


def source_folds(cases, n_folds):
    """Exact source folds, independent of input row ordering or observed scores."""
    groups = sorted({c["source_id"] for c in cases})
    if type(n_folds) is not int or not 2 <= n_folds <= len(groups):
        raise RouterUncertaintyError("insufficient sources for requested folds")
    for fold in range(n_folds):
        held = set(groups[fold::n_folds])
        yield (
            [c for c in cases if c["source_id"] not in held],
            [c for c in cases if c["source_id"] in held],
        )


def _base(cases, actions, features):
    # All clipping, support counts and OOD envelopes are fold-local.
    A = np.array([[c["descriptor"][k] for k in features] for c in cases], dtype=float)
    q1, median, q3 = np.quantile(A, [0.25, 0.5, 0.75], axis=0)
    scale = (q3 - q1) / 1.349
    scale = np.where(scale > 0, scale, A.std(axis=0)).clip(1e-9)
    gate = DescriptorOODGate(
        tuple(features), median, scale, median - 4 * scale, median + 4 * scale
    )
    ids = [a["id"] for a in actions]
    matrix = np.column_stack(
        [np.repeat(A, len(ids), axis=0), np.tile(np.eye(len(ids)), (len(cases), 1))]
    )
    common = {
        "n_estimators": 64,
        "min_samples_leaf": 2,
        "random_state": 11,
        "n_jobs": 1,
    }
    scores = [c["scores"][name] for c in cases for name in ids]
    heads = {
        k: ExtraTreesRegressor(**common).fit(matrix, [r[k] for r in scores])
        for k in METRICS
    }
    comparisons = np.tile([name != "default" for name in ids], len(cases))
    wins = [
        int(utility(c["scores"][name]) > utility(c["scores"]["default"]))
        for c in cases
        for name in ids
        if name != "default"
    ]
    # A one-class training fold produces a constant 0/1 probability through
    # the runtime's explicit class alignment, never an omitted probability head.
    heads["beats_default"] = ExtraTreesClassifier(**common).fit(
        matrix[comparisons], wins
    )
    config = ScoreRouterConfig(
        crossfit_uncertainty_enabled=True, descriptor_ood_gate_enabled=True
    )
    metadata = {
        "training_sources_sha256": identity_sha256(
            sorted(c["source_id"] for c in cases)
        ),
        "training_cases_sha256": identity_sha256(cases),
        "candidate_actions_sha256": identity_sha256(actions),
        "promotion_eligible": False,
    }
    manifest = {
        "artifact_type": SCORE_ROUTER_ARTIFACT_TYPE,
        "feature_names": list(features),
        "action_feature_names": ids,
        "candidates": [
            {
                **a,
                "action_features": {a["id"]: 1.0},
                "support_dataset_seed_groups": len(cases),
            }
            for a in actions
        ],
        "default_candidate_id": "default",
        "feature_median": median.tolist(),
        "feature_low": A.min(axis=0).tolist(),
        "feature_high": A.max(axis=0).tolist(),
        "descriptor_ood_gate": gate.to_manifest(),
        "config": asdict(config),
        "training_metadata": metadata,
    }
    router = ScoreExpandedRouter.from_components(
        feature_names=features,
        action_feature_names=ids,
        candidates=manifest["candidates"],
        default_candidate_id="default",
        feature_median=median,
        feature_low=A.min(axis=0),
        feature_high=A.max(axis=0),
        score_models=heads,
        descriptor_ood_gate=gate,
        config=config,
        metadata=metadata,
    )
    return router, manifest


def _outcomes(router, case, fold):
    X = router._candidate_matrix(case["descriptor"])
    scores = {k: router.score_models_[k].predict(X) for k in METRICS}
    probabilities = router._beats_default_probabilities(X)
    u = utility(scores)
    ids = [a["id"] for a in router.candidates_]
    default = ids.index("default")
    for i, name in enumerate(ids):
        yield RouterOutcomeRow(
            dataset_id=case["dataset_id"],
            source_id=case["source_id"],
            seed=case["seed"],
            split_fingerprint=case["split_fingerprint"],
            descriptor_sha256=identity_sha256(case["descriptor"]),
            candidate_id=name,
            fold_id=str(fold),
            predicted_delta_utility=float(u[i] - u[default]),
            realized_delta_utility=utility(case["scores"][name])
            - utility(case["scores"]["default"]),
            beats_default_probability=float(probabilities[i]) if i != default else 0.0,
        )


def fit_guard_router(
    cases,
    actions,
    features,
    *,
    frozen_source_ids,
    output: Path,
    n_folds=4,
    minimum_support=3,
):
    """Fit on development cases only, save and reload a privately trusted artifact.

    The output directory must be new. The source ledger is returned to the
    caller for private audit and never stored among runtime files.
    """
    cases = sorted(cases, key=lambda c: c["source_id"])
    actions = sorted(actions, key=lambda a: a["id"])
    frozen = tuple(frozen_source_ids)
    _validate(cases, actions, features, frozen)
    rows = []
    for fold, (training, validation) in enumerate(source_folds(cases, n_folds)):
        base, _ = _base(training, actions, features)
        for case in validation:
            rows.extend(_outcomes(base, case, fold))
    fitted, manifest = _base(cases, actions, features)
    stream = io.BytesIO()
    joblib.dump(fitted.score_models_, stream)
    model_bytes = stream.getvalue()
    base_digest = router_base_sha256(manifest, model_bytes)
    guard = fit_crossfit_router_uncertainty(
        rows,
        base_router_sha256=base_digest,
        descriptor_schema_sha256=router_descriptor_schema_sha256(features),
        frozen_source_ids=frozen,
        residual_quantile_level=0.90,
        minimum_support=minimum_support,
    )
    guard.validate_runtime(
        base_router_sha256=base_digest,
        candidate_ids=[a["id"] for a in actions],
        descriptor_schema_sha256=router_descriptor_schema_sha256(features),
    )
    manifest["crossfit_uncertainty_artifact"] = guard.to_dict()
    manifest["crossfit_uncertainty_artifact_sha256"] = guard.artifact_sha256
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, allow_nan=False)
    )
    (output / "score_models.joblib").write_bytes(model_bytes)
    loaded = ScoreExpandedRouter.load(output)
    if (
        loaded.artifact_identity_.get("base_router_sha256") != base_digest
        or loaded.crossfit_uncertainty_artifact_ != guard
    ):
        raise RouterUncertaintyError("router guard reload failed")
    fitted.artifact_identity_ = dict(loaded.artifact_identity_)
    fitted.crossfit_uncertainty_artifact_ = guard
    for case in cases:
        if (
            fitted.predict(case["descriptor"]).metadata
            != loaded.predict(case["descriptor"]).metadata
        ):
            raise RouterUncertaintyError("router prediction differs after reload")
    return loaded, [r.ledger_record() for r in rows]


def route_record(router, descriptor):
    """Runtime evidence without outcome lookups or raw source identifiers."""
    result = router.predict(descriptor, crossfit_uncertainty_enabled=True)
    meta = result.metadata
    return {
        "selected": meta["selected_candidate_id"],
        "defaulted": meta["policy_defaulted"],
        "fallback_reason": meta["crossfit_uncertainty_fallback_reason"],
        "candidates": meta["crossfit_candidates"],
        "guard_sha256": meta["crossfit_uncertainty_artifact_sha256"],
        "router_sha256": meta["artifact_identity"]["artifact_sha256"],
        "descriptor_sha256": identity_sha256(descriptor),
        "ood": {
            key: value
            for key, value in meta.items()
            if key.startswith("descriptor_ood_")
        },
    }


def score_decision(decision, case):
    """Join independently frozen decisions to complete paired score records."""
    scores = case["scores"]
    if decision["descriptor_sha256"] != identity_sha256(case["descriptor"]) or set(
        scores
    ) != {"default", *(r["candidate_id"] for r in decision["candidates"])}:
        raise RouterUncertaintyError("decision and score identities differ")
    selected = scores[decision["selected"]]
    default = scores["default"]
    return {
        **decision,
        "source_id": case["source_id"],
        "dataset_id": case["dataset_id"],
        "tier": case["tier"],
        "split_fingerprint": case["split_fingerprint"],
        "selected_scores": {k: selected[k] for k in METRICS},
        "default_scores": {k: default[k] for k in METRICS},
        "selected_utility": utility(selected),
        "default_utility": utility(default),
        "delta_utility": utility(selected) - utility(default),
        "delta_balanced_accuracy": selected["balanced_accuracy"]
        - default["balanced_accuracy"],
        "delta_macro_f1": selected["macro_f1"] - default["macro_f1"],
        "regret_oracle": max(utility(r) for r in scores.values()) - utility(selected),
        "regret_default": utility(default) - utility(selected),
        "wins": {
            k: int(utility(v) > utility(default))
            for k, v in scores.items()
            if k != "default"
        },
    }


def _summary(records):
    return {
        "queries": len(records),
        "sources": len({r["source_id"] for r in records}),
        **{
            k: float(np.mean([r[k] for r in records]))
            for k in (
                "selected_utility",
                "default_utility",
                "delta_utility",
                "delta_balanced_accuracy",
                "delta_macro_f1",
                "regret_oracle",
                "regret_default",
            )
        },
        **{
            f"{arm}_{metric}": float(
                np.mean([r[f"{arm}_scores"][metric] for r in records])
            )
            for arm in ("selected", "default")
            for metric in METRICS
        },
        "default_rate": float(np.mean([r["defaulted"] for r in records])),
        "utility_harms": sum(r["delta_utility"] < 0 for r in records),
        "ba_harms_gt_003": sum(r["delta_balanced_accuracy"] < -0.03 for r in records),
    }


def _calibration(pairs):
    p, y = np.asarray(pairs, dtype=float).T
    ids = np.minimum((p * 5).astype(int), 4)
    bins = []
    for i in sorted(set(ids.tolist())):
        ix = ids == i
        bins.append(
            {
                "bin": i,
                "n": int(ix.sum()),
                "probability": float(p[ix].mean()),
                "win_rate": float(y[ix].mean()),
            }
        )
    return {
        "n": len(pairs),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": sum(b["n"] * abs(b["probability"] - b["win_rate"]) for b in bins)
        / len(pairs),
        "bins": bins,
    }


def panel_report(records):
    if not records or len({r["dataset_id"] for r in records}) != len(records):
        raise RouterUncertaintyError("missing or duplicate panel records")
    pairs = {}
    for row in records:
        for item in row["candidates"]:
            name = item["candidate_id"]
            pairs.setdefault(name, []).append(
                (item["beats_default_probability"], row["wins"][name])
            )
    return {
        "records": records,
        "summary": _summary(records),
        **{
            f"by_{key}": {
                v: _summary([r for r in records if r[key] == v])
                for v in sorted({r[key] for r in records})
            }
            for key in ("tier", "source_id")
        },
        "win_probability": {
            name: _calibration(values) for name, values in pairs.items()
        },
    }
