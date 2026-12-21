"""Candidate constraints and recorded evidence for matched classifier protocols."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence

from tabnetics.classification.registry import canonical_classifier_name
from tabnetics.pipeline.pipeline import DFFSConfig

from .profiles import SotaMatchedClassifierProtocol


def _sota_protocol_record(
    protocol: SotaMatchedClassifierProtocol,
    candidates: Sequence[str],
    *,
    rule_dataset_id: str,
) -> Dict[str, Any]:
    record = dict(protocol.to_record())
    record["rule_dataset_id"] = str(rule_dataset_id)
    record["candidates"] = [str(candidate) for candidate in candidates]
    return record


def _sota_row_metadata(protocol: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if protocol is None:
        return {
            "sota_matched_protocol_status": "not_applicable",
            "sota_matched_rule_dataset_id": "",
            "sota_matched_protocol_source": "",
            "sota_matched_selector_classifier_coupling": "",
            "sota_matched_structured_state_required": 0,
            "sota_matched_structured_rule_id": "",
            "sota_matched_unavailable_requirements": "[]",
            "sota_matched_candidates": "[]",
            "sota_matched_protocol_notes": "",
        }
    return {
        "sota_matched_protocol_status": str(protocol.get("match_status", "unknown")),
        "sota_matched_rule_dataset_id": str(protocol.get("rule_dataset_id", "")),
        "sota_matched_protocol_source": str(protocol.get("source", "")),
        "sota_matched_selector_classifier_coupling": str(
            protocol.get("selector_classifier_coupling", "")
        ),
        "sota_matched_structured_state_required": int(
            bool(protocol.get("structured_state_required", False))
        ),
        "sota_matched_structured_rule_id": str(protocol.get("structured_rule_id", "")),
        "sota_matched_unavailable_requirements": json.dumps(
            list(protocol.get("unavailable_requirements", []) or []),
            sort_keys=True,
        ),
        "sota_matched_candidates": json.dumps(
            list(protocol.get("candidates", []) or []),
            sort_keys=True,
        ),
        "sota_matched_protocol_notes": str(protocol.get("notes", "")),
    }


def _validate_sota_matched_execution(
    protocol: Dict[str, Any],
    *,
    model_name: Any,
) -> tuple[Dict[str, str], str | None]:
    """Ensure the fitted Stage-2 model is one declared by its protocol."""

    raw_model_name = str(model_name or "").strip()
    metadata = {
        "sota_matched_executed_classifier": raw_model_name,
        "sota_matched_executed_canonical_classifier": "",
    }
    try:
        canonical_model_name = canonical_classifier_name(raw_model_name)
    except KeyError:
        return metadata, (
            "Pipeline selected an unknown classifier outside the matched protocol: "
            f"{raw_model_name!r}."
        )
    metadata["sota_matched_executed_canonical_classifier"] = canonical_model_name
    declared_candidates = tuple(
        str(candidate) for candidate in protocol.get("candidates", []) or ()
    )
    if canonical_model_name not in declared_candidates:
        return metadata, (
            "Pipeline selected a classifier outside the matched protocol: "
            f"{canonical_model_name!r} not in {declared_candidates!r}."
        )
    return metadata, None


def _apply_matched_model_candidate_set(cfg: DFFSConfig, candidates: Sequence[str]) -> None:
    # Ensure the config's candidate list is the declared matched set: include
    # flags would otherwise expand the set beyond cfg.model_candidates.
    cand_set = set(str(c) for c in candidates)
    cfg.model_candidates = tuple(str(c) for c in candidates)
    if hasattr(cfg, "classification") and cfg.classification is not None:
        cfg.classification.model_candidates = tuple(str(c) for c in candidates)
    cfg.include_elastic_net_model = "elastic_net_lr" in cand_set
    cfg.include_rf_model = "rf" in cand_set
    cfg.include_knn_model = "knn" in cand_set
    cfg.include_svm_linear_model = "svm_linear" in cand_set
    cfg.include_dlda_model = "dlda" in cand_set
    cfg.include_nsc_model = "nsc" in cand_set
    cfg.include_pls_da_model = "pls_da_classifier" in cand_set
    cfg.include_gpc_model = "gpc" in cand_set
    cfg.include_nb_model = "nb" in cand_set
    cfg.include_vote_ensemble_model = "vote_ensemble" in cand_set
    cfg.include_rp_ensemble_model = "rp_ensemble" in cand_set
    cfg.include_dbda_model = "dbda" in cand_set
    cfg.include_gqda_model = "gqda" in cand_set
    cfg.include_bc_svm_linear_model = "bc_svm_linear" in cand_set
    cfg.include_sglnn_model = "sglnn" in cand_set
    cfg.include_xgb_model = "xgb" in cand_set
    cfg.include_lgbm_model = "lgbm" in cand_set
    cfg.include_extra_tree_model = "extra_tree" in cand_set
    cfg.include_catboost_model = "catboost" in cand_set
    cfg.include_tabpfn_model = "tabpfn" in cand_set
    if hasattr(cfg, "classification") and cfg.classification is not None:
        cfg.classification.include_elastic_net_model = bool(cfg.include_elastic_net_model)
        cfg.classification.include_rf_model = bool(cfg.include_rf_model)
        cfg.classification.include_knn_model = bool(cfg.include_knn_model)
        cfg.classification.include_svm_linear_model = bool(cfg.include_svm_linear_model)
        cfg.classification.include_dlda_model = bool(cfg.include_dlda_model)
        cfg.classification.include_nsc_model = bool(cfg.include_nsc_model)
        cfg.classification.include_pls_da_model = bool(cfg.include_pls_da_model)
        cfg.classification.include_gpc_model = bool(cfg.include_gpc_model)
        cfg.classification.include_nb_model = bool(cfg.include_nb_model)
        cfg.classification.include_vote_ensemble_model = bool(cfg.include_vote_ensemble_model)
        cfg.classification.include_rp_ensemble_model = bool(cfg.include_rp_ensemble_model)
        cfg.classification.include_dbda_model = bool(cfg.include_dbda_model)
        cfg.classification.include_gqda_model = bool(cfg.include_gqda_model)
        cfg.classification.include_bc_svm_linear_model = bool(cfg.include_bc_svm_linear_model)
        cfg.classification.include_sglnn_model = bool(cfg.include_sglnn_model)
        cfg.classification.include_xgb_model = bool(cfg.include_xgb_model)
        cfg.classification.include_lgbm_model = bool(cfg.include_lgbm_model)
        cfg.classification.include_extra_tree_model = bool(cfg.include_extra_tree_model)
        cfg.classification.include_catboost_model = bool(cfg.include_catboost_model)
        cfg.classification.include_tabpfn_model = bool(cfg.include_tabpfn_model)
