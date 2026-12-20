"""Rebuild and compare paired selector policies within the outer training set."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from tabnetics.datasets.schema import DatasetSchema
from tabnetics.feature_selection.registry import require_registered_methods

from ..resampling import (
    FitResamplingContext,
    ResolvedSplitPlan,
    resolve_assignment,
    typed_scalar_key,
)
from .reporting import _json_safe

if TYPE_CHECKING:
    from ..pipeline import PipelineRunResult


class NestedPairingEvaluationError(RuntimeError):
    """Fail closed when an opt-in nested pairing contract cannot be honored."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        diagnostics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.diagnostics = _json_safe(dict(diagnostics or {}))


@dataclass(frozen=True)
class _NestedPairingFoldCapture:
    """Ephemeral row-aligned predictions for one candidate/outer fold.

    This object deliberately exists only while ``run_pre_split`` is resolving a
    nested pairing. Its raw vectors are used for the BBC procedure estimate and
    are reduced to aggregates before a public result is constructed.
    """

    candidate_name: str
    fold_index: int
    split_fingerprint: str
    test_indices: Tuple[int, ...]
    test_row_ids_fingerprint: str
    y_true: Tuple[Any, ...]
    y_pred: Tuple[Any, ...]
    sample_weights: Tuple[float, ...]
    balanced_accuracy: float
    leakage_audit: Dict[str, Any]


@dataclass(frozen=True)
class _NestedPairingRawContext:
    """Raw outer-train inputs needed to rebuild every nested fold safely."""

    X_train: Any
    y_train: np.ndarray
    schema: DatasetSchema | None
    batch_labels: np.ndarray | None
    fit_resampling_context: FitResamplingContext
    outer_plan: ResolvedSplitPlan
    dataset_name: str
    seed: int


class NestedPairing:
    """Rebuild and compare paired selector policies within the outer training set."""

    def _maqc_pairing_candidates(
        self,
        configured_methods: Sequence[str],
    ) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
        """Return deterministic MAQC candidate stacks including the baseline."""

        raw_sets = list(self.config.maqc_pairing_method_sets or ())
        raw_names = list(self.config.maqc_pairing_method_set_names or ())
        if len(raw_names) != len(raw_sets):
            raw_names = [f"candidate_{index}" for index in range(len(raw_sets))]
        active_names = [
            str(name).strip() or f"candidate_{index}"
            for index, (name, methods) in enumerate(zip(raw_names, raw_sets))
            if tuple(str(method) for method in methods)
        ]
        if len(set(active_names)) != len(active_names):
            raise NestedPairingEvaluationError(
                "nested_pairing_duplicate_candidate_name",
                "Nested MAQC pairing requires unique names for every configured selector candidate.",
                diagnostics={"candidate_names": list(active_names)},
            )
        raw_sets.append(tuple(str(method) for method in configured_methods))
        raw_names.append("configured_enabled_methods")

        deduped: List[Tuple[str, Tuple[str, ...]]] = []
        seen: Set[Tuple[str, ...]] = set()
        seen_names: Set[str] = set()
        for name, methods in zip(raw_names, raw_sets):
            methods_t = tuple(str(method) for method in methods)
            require_registered_methods(methods_t)
            if not methods_t or methods_t in seen:
                continue
            candidate_name = str(name).strip() or f"candidate_{len(deduped)}"
            if candidate_name in seen_names:
                raise NestedPairingEvaluationError(
                    "nested_pairing_duplicate_candidate_name",
                    "Nested MAQC pairing requires unique names for every active selector candidate.",
                    diagnostics={"candidate_name": str(candidate_name)},
                )
            deduped.append((candidate_name, methods_t))
            seen.add(methods_t)
            seen_names.add(candidate_name)
        if not deduped:
            raise NestedPairingEvaluationError(
                "nested_pairing_no_candidates",
                "Nested MAQC pairing requires at least one non-empty selector stack.",
            )
        return tuple(deduped)

    def _nested_pairing_mode(self) -> str:
        """Return the validated opt-in pairing score mode."""

        mode = str(getattr(self.config, "maqc_pairing_score_mode", "raw_cv") or "raw_cv")
        return mode.strip().lower()

    def _nested_pairing_unsupported_reasons(self) -> Tuple[str, ...]:
        """List configurations whose fold-local identity cannot yet be proven."""

        reasons: List[str] = []
        cls_cfg = self._classification_cfg()
        if bool(getattr(cls_cfg, "native_categorical_stage2_enabled", False)):
            reasons.append("native_categorical_stage2")
        classifier_candidates = {
            str(name).strip().lower()
            for name in tuple(getattr(cls_cfg, "model_candidates", tuple()) or tuple())
        }
        if (
            bool(getattr(cls_cfg, "include_tabpfn_model", False))
            or "tabpfn" in classifier_candidates
        ):
            reasons.append("tabpfn_classifier")
        if bool(getattr(self.config, "auto_router_enabled", False)):
            reasons.append("auto_router")
        if str(
            getattr(self.config, "meta_learning_selector_mode", "none") or "none"
        ).strip().lower() != "none":
            reasons.append("meta_learning_selector")
        if str(getattr(self.config, "multiomics_adapter", "none") or "none").strip().lower() != "none":
            reasons.append("multiomics_adapter")
        if bool(getattr(self.config, "regime_gating_enabled", False)):
            reasons.append("regime_gating")
        if bool(getattr(self.config, "tier_lockout_enabled", False)):
            reasons.append("tier_lockout")
        if bool(getattr(self.config, "tier_routing_enabled", False)):
            reasons.append("tier_routing")
        if str(getattr(self.config, "tier_classifier_mode", "heuristic") or "heuristic").strip().lower() != "heuristic":
            reasons.append("learned_tier_router")
        if str(getattr(cls_cfg, "backend", "sklearn") or "sklearn").strip().lower() != "sklearn":
            reasons.append("classification_backend_not_sklearn")
        if str(getattr(cls_cfg, "selection_mode", "legacy") or "legacy").strip().lower() != "legacy":
            reasons.append("classification_selection_mode_not_legacy")
        return tuple(sorted(set(reasons)))

    def _prepare_nested_pairing_raw_context(
        self,
        *,
        X_train: Any,
        y_train: np.ndarray,
        schema: DatasetSchema | None,
        batch_labels: np.ndarray | None,
        fit_resampling_context: FitResamplingContext,
        dataset_name: str,
        seed: int,
        configured_methods: Sequence[str],
        reentrancy_guard: bool,
    ) -> _NestedPairingRawContext | None:
        """Resolve raw-row outer folds before any learned typed transform runs."""

        if not bool(getattr(self.config, "enable_maqc_pairing", False)):
            return None
        mode = self._nested_pairing_mode()
        if mode == "raw_cv":
            return None
        if reentrancy_guard:
            raise NestedPairingEvaluationError(
                "nested_pairing_reentrancy",
                "Nested MAQC pairing cannot recursively invoke another nested pairing.",
            )

        unsupported = self._nested_pairing_unsupported_reasons()
        if unsupported:
            raise NestedPairingEvaluationError(
                "nested_pairing_unsupported_composition",
                "Nested MAQC pairing cannot prove fold-local identity for the requested composition.",
                diagnostics={"unsupported": list(unsupported), "mode": mode},
            )
        if mode == "nested_bbc":
            if int(self.config.maqc_pairing_outer_repeats) != 1:
                raise NestedPairingEvaluationError(
                    "nested_bbc_repeats_unsupported",
                    "Nested BBC v1 requires maqc_pairing_outer_repeats=1 so each row has one OOF prediction.",
                    diagnostics={
                        "outer_repeats": int(self.config.maqc_pairing_outer_repeats)
                    },
                )
            if fit_resampling_context.policy.kind not in {"iid", "stratified"}:
                raise NestedPairingEvaluationError(
                    "nested_bbc_resampling_policy_unsupported",
                    "Nested BBC v1 supports only IID or stratified row bootstraps; use nested_cv for grouped, temporal, or supplied policies.",
                    diagnostics={"policy": fit_resampling_context.policy.kind},
                )

        classes, counts = np.unique(np.asarray(y_train).ravel(), return_counts=True)
        if classes.size < 2:
            raise NestedPairingEvaluationError(
                "nested_pairing_insufficient_classes",
                "Nested MAQC pairing requires at least two observed classes.",
            )
        if int(counts.min()) < int(self.config.maqc_pairing_outer_splits):
            raise NestedPairingEvaluationError(
                "nested_pairing_outer_stratification_impossible",
                "Nested MAQC pairing cannot allocate every class across the requested outer folds.",
                diagnostics={
                    "minimum_class_count": int(counts.min()),
                    "outer_splits": int(self.config.maqc_pairing_outer_splits),
                },
            )

        candidates = self._maqc_pairing_candidates(configured_methods)
        policy_kind = str(fit_resampling_context.policy.kind)
        outer_plan = self._resolve_inner_split_plan(
            fit_resampling_context,
            np.asarray(y_train).ravel(),
            purpose="maqc_pairing_nested_outer",
            n_splits=int(self.config.maqc_pairing_outer_splits),
            n_repeats=int(self.config.maqc_pairing_outer_repeats),
            seed=int(seed) + int(self.config.maqc_pairing_seed_stride),
            stratified=policy_kind in {"iid", "stratified", "stratified_group"},
            shuffle=policy_kind not in {"blocked_temporal", "supplied"},
        )
        expected_outer_folds = int(
            self.config.maqc_pairing_outer_splits
            * self.config.maqc_pairing_outer_repeats
        )
        if len(outer_plan.splits) != expected_outer_folds:
            raise NestedPairingEvaluationError(
                "nested_pairing_outer_fold_count",
                "Nested MAQC pairing requires the resolved outer plan to match its declared split and repeat count.",
                diagnostics={
                    "policy": str(policy_kind),
                    "expected_outer_folds": int(expected_outer_folds),
                    "resolved_outer_folds": int(len(outer_plan.splits)),
                },
            )
        split_fingerprints = [str(split.fingerprint) for split in outer_plan.splits]
        if len(set(split_fingerprints)) != len(split_fingerprints):
            raise NestedPairingEvaluationError(
                "nested_pairing_duplicate_outer_fold",
                "Nested MAQC pairing requires unique resolved outer-fold fingerprints.",
                diagnostics={"resolved_outer_folds": int(len(split_fingerprints))},
            )
        for split in outer_plan.splits:
            fold_y = np.asarray(y_train).ravel()[np.asarray(split.train_indices, dtype=int)]
            _, fold_counts = np.unique(fold_y, return_counts=True)
            if (
                fold_counts.size < classes.size
                or int(fold_counts.min())
                < int(self.config.maqc_pairing_min_train_per_class)
            ):
                raise NestedPairingEvaluationError(
                    "nested_pairing_fold_train_class_support",
                    "A nested outer-train fold lacks the configured minimum per-class support.",
                    diagnostics={
                        "split_fingerprint": split.fingerprint,
                        "minimum_train_per_class": int(
                            self.config.maqc_pairing_min_train_per_class
                        ),
                    },
                )

        planned = int(len(candidates) * len(outer_plan.splits))
        cap = int(self.config.maqc_pairing_max_outer_evaluations)
        if cap > 0 and planned > cap:
            raise NestedPairingEvaluationError(
                "nested_pairing_evaluation_cap",
                "Nested MAQC pairing would exceed its explicit outer-evaluation cap.",
                diagnostics={"planned": planned, "cap": cap},
            )
        return _NestedPairingRawContext(
            X_train=X_train,
            y_train=np.asarray(y_train).ravel().copy(),
            schema=schema,
            batch_labels=(
                None if batch_labels is None else np.asarray(batch_labels, dtype=object).copy()
            ),
            fit_resampling_context=fit_resampling_context,
            outer_plan=outer_plan,
            dataset_name=str(dataset_name),
            seed=int(seed),
        )

    @staticmethod
    def _nested_pairing_fold_seed(
        *,
        seed: int,
        seed_stride: int,
        candidate_index: int,
        fold_index: int,
    ) -> int:
        """Derive a deterministic, independent stream for one candidate/fold."""

        stream = np.random.SeedSequence(
            [
                int(seed),
                int(seed_stride),
                int(candidate_index),
                int(fold_index),
            ]
        )
        return int(stream.generate_state(1, dtype=np.uint32)[0])

    def _nested_pairing_check_runtime(
        self,
        *,
        started_at: float,
        phase: str,
        planned_evaluations: int,
        completed_evaluations: int,
    ) -> float:
        """Enforce the explicit nested-evaluation wall-clock contract."""

        elapsed = float(max(0.0, self._timer() - float(started_at)))
        cap = float(getattr(self.config, "maqc_pairing_max_runtime_seconds", 0.0) or 0.0)
        if cap > 0.0 and elapsed > cap:
            raise NestedPairingEvaluationError(
                "nested_pairing_runtime_cap",
                "Nested MAQC pairing exceeded its explicit runtime cap; the entire evaluation must be rerun.",
                diagnostics={
                    "phase": str(phase),
                    "elapsed_seconds": float(elapsed),
                    "cap_seconds": float(cap),
                    "planned_evaluations": int(planned_evaluations),
                    "completed_evaluations": int(completed_evaluations),
                    "resume_policy": "rerun_all_atomic",
                },
            )
        return elapsed

    def _capture_nested_pairing_fold(
        self,
        *,
        candidate_name: str,
        fold_index: int,
        raw_context: _NestedPairingRawContext,
        split: Any,
        resolved_fold_plan: ResolvedSplitPlan,
        result: PipelineRunResult,
        prediction_capture: Mapping[str, Any],
    ) -> _NestedPairingFoldCapture:
        """Validate and freeze one private clone prediction capture."""

        if not isinstance(prediction_capture, Mapping):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_capture_missing",
                "Nested evaluation did not provide a private prediction capture.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                },
            )
        capture = dict(prediction_capture)
        expected_test = tuple(int(value) for value in split.test_indices)
        expected_train = tuple(int(value) for value in split.train_indices)
        if tuple(int(value) for value in result.split_indices_train) != expected_train:
            raise NestedPairingEvaluationError(
                "nested_pairing_train_assignment_mismatch",
                "A nested clone did not honor its resolved outer-train assignment.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                },
            )
        if tuple(int(value) for value in result.split_indices_test) != expected_test:
            raise NestedPairingEvaluationError(
                "nested_pairing_test_assignment_mismatch",
                "A nested clone did not honor its resolved outer-test assignment.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                },
            )
        if str(result.outer_split_fingerprint) != str(
            resolved_fold_plan.primary.fingerprint
        ):
            raise NestedPairingEvaluationError(
                "nested_pairing_split_fingerprint_mismatch",
                "A nested clone returned a different resolved split fingerprint.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                    "expected_split_fingerprint": str(
                        resolved_fold_plan.primary.fingerprint
                    ),
                    "observed_split_fingerprint": str(result.outer_split_fingerprint),
                },
            )
        if not bool(dict(result.leakage_audit or {}).get("ok", False)):
            raise NestedPairingEvaluationError(
                "nested_pairing_clone_leakage_audit_failed",
                "A nested clone failed its outer-fold leakage audit.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                    "leakage_reason": str(
                        dict(result.leakage_audit or {}).get("reason", "unknown")
                    ),
                },
            )

        y_true = tuple(capture.get("y_true", tuple()) or tuple())
        y_pred = tuple(capture.get("y_pred", tuple()) or tuple())
        weights = tuple(
            float(value)
            for value in (capture.get("sample_weights", tuple()) or tuple())
        )
        if not (len(y_true) == len(y_pred) == len(weights) == len(expected_test)):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_capture_alignment",
                "A nested clone returned prediction vectors that are not aligned to its test fold.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                    "expected_rows": int(len(expected_test)),
                    "y_true_rows": int(len(y_true)),
                    "y_pred_rows": int(len(y_pred)),
                    "sample_weight_rows": int(len(weights)),
                },
            )

        expected_y = tuple(
            np.asarray(raw_context.y_train, dtype=object)
            .ravel()[np.asarray(expected_test, dtype=int)]
            .tolist()
        )
        if tuple(typed_scalar_key(value) for value in y_true) != tuple(
            typed_scalar_key(value) for value in expected_y
        ):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_label_mismatch",
                "A nested clone prediction capture is not aligned to the raw outer-fold labels.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                    "n_rows": int(len(expected_test)),
                },
            )
        expected_weights = (
            tuple(1.0 for _ in expected_test)
            if not raw_context.fit_resampling_context.sample_weights
            else tuple(
                float(raw_context.fit_resampling_context.sample_weights[index])
                for index in expected_test
            )
        )
        if not np.allclose(
            np.asarray(weights, dtype=float),
            np.asarray(expected_weights, dtype=float),
            equal_nan=False,
        ):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_weight_mismatch",
                "A nested clone prediction capture is not aligned to the declared test weights.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                    "n_rows": int(len(expected_test)),
                },
            )
        recomputed_score = self._safe_balanced_accuracy(
            np.asarray(y_true),
            np.asarray(y_pred),
            sample_weight=np.asarray(weights, dtype=float),
        )
        if not np.isfinite(recomputed_score) or not np.isclose(
            float(result.balanced_accuracy),
            float(recomputed_score),
            rtol=1e-10,
            atol=1e-12,
        ):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_score_mismatch",
                "A nested clone score does not match its private row-level prediction capture.",
                diagnostics={
                    "candidate_name": str(candidate_name),
                    "fold_index": int(fold_index),
                    "reported_balanced_accuracy": float(result.balanced_accuracy),
                    "recomputed_balanced_accuracy": float(recomputed_score),
                },
            )
        test_context = raw_context.fit_resampling_context.take(
            expected_test,
            parent_split_fingerprint=resolved_fold_plan.primary.fingerprint,
        )
        return _NestedPairingFoldCapture(
            candidate_name=str(candidate_name),
            fold_index=int(fold_index),
            split_fingerprint=str(resolved_fold_plan.primary.fingerprint),
            test_indices=expected_test,
            test_row_ids_fingerprint=str(test_context.row_ids_fingerprint),
            y_true=y_true,
            y_pred=y_pred,
            sample_weights=weights,
            balanced_accuracy=float(recomputed_score),
            leakage_audit=_json_safe(dict(result.leakage_audit or {})),
        )

    def _select_nested_pairing_from_fold_scores(
        self,
        *,
        candidates: Sequence[Tuple[str, Tuple[str, ...]]],
        scores_by_candidate: Mapping[str, np.ndarray],
        configured_name: str,
    ) -> Dict[str, Any]:
        """Apply the single paired outer-fold selection and reversion rule."""

        ordered_names = tuple(str(name) for name, _ in candidates)
        if not ordered_names or str(configured_name) not in scores_by_candidate:
            raise NestedPairingEvaluationError(
                "nested_pairing_selection_inputs_invalid",
                "Nested pairing selection requires a configured candidate and complete score matrix.",
            )
        expected_folds: Optional[int] = None
        for name in ordered_names:
            scores = np.asarray(scores_by_candidate.get(name, tuple()), dtype=float)
            if scores.ndim != 1 or scores.size < 2 or not bool(np.all(np.isfinite(scores))):
                raise NestedPairingEvaluationError(
                    "nested_pairing_selection_score_coverage",
                    "Nested pairing selection requires at least two finite paired scores per candidate.",
                    diagnostics={"candidate_name": str(name)},
                )
            if expected_folds is None:
                expected_folds = int(scores.size)
            elif int(scores.size) != expected_folds:
                raise NestedPairingEvaluationError(
                    "nested_pairing_selection_fold_mismatch",
                    "Nested pairing candidates must be compared on identical outer-fold coverage.",
                    diagnostics={
                        "candidate_name": str(name),
                        "expected_folds": int(expected_folds),
                        "observed_folds": int(scores.size),
                    },
                )

        raw_best_name = ordered_names[0]
        raw_best_scores = np.asarray(scores_by_candidate[raw_best_name], dtype=float)
        raw_best_mean = float(np.mean(raw_best_scores))
        for name in ordered_names[1:]:
            candidate_scores = np.asarray(scores_by_candidate[name], dtype=float)
            candidate_mean = float(np.mean(candidate_scores))
            if candidate_mean > raw_best_mean:
                raw_best_name = str(name)
                raw_best_scores = candidate_scores
                raw_best_mean = float(candidate_mean)

        base_scores = np.asarray(scores_by_candidate[str(configured_name)], dtype=float)
        selected_name = str(raw_best_name)
        reverted = False
        revert_reason = ""
        improvement = float("nan")
        paired_se = float("nan")
        abs_thr = float(max(0.0, self.config.maqc_pairing_min_improvement))
        se_mult = float(max(0.0, self.config.maqc_pairing_min_improvement_se_mult))
        if str(raw_best_name) != str(configured_name):
            differences = np.asarray(raw_best_scores - base_scores, dtype=float)
            if not bool(np.all(np.isfinite(differences))):
                raise NestedPairingEvaluationError(
                    "nested_pairing_unpaired_score_coverage",
                    "Nested candidate comparisons require complete paired outer-fold scores.",
                    diagnostics={
                        "best_candidate": str(raw_best_name),
                        "configured_candidate": str(configured_name),
                    },
                )
            improvement = float(np.mean(differences))
            paired_se = float(
                np.std(differences, ddof=1) / np.sqrt(float(differences.size))
            )
            below_abs = bool(abs_thr > 0.0 and improvement < abs_thr)
            below_se = bool(
                se_mult > 0.0 and improvement < float(se_mult * paired_se)
            )
            if below_abs or below_se:
                selected_name = str(configured_name)
                reverted = True
                revert_reason = "|".join(
                    value
                    for value, active in (
                        ("below_min_improvement", below_abs),
                        ("below_min_improvement_se", below_se),
                    )
                    if active
                )
        selected_scores = np.asarray(scores_by_candidate[selected_name], dtype=float)
        return {
            "raw_best_name": str(raw_best_name),
            "raw_best_scores": raw_best_scores,
            "configured_scores": base_scores,
            "selected_name": str(selected_name),
            "selected_scores": selected_scores,
            "reverted": bool(reverted),
            "revert_reason": str(revert_reason),
            "improvement": float(improvement),
            "paired_se": float(paired_se),
            "min_improvement": float(abs_thr),
            "min_improvement_se_mult": float(se_mult),
        }

    def _nested_pairing_bbc_metadata(
        self,
        *,
        raw_context: _NestedPairingRawContext,
        candidates: Sequence[Tuple[str, Tuple[str, ...]]],
        captures_by_candidate: Mapping[str, Sequence[_NestedPairingFoldCapture]],
        configured_candidate_name: str,
        selected_candidate_name: str,
        started_at: float,
        planned_evaluations: int,
        completed_evaluations: int,
    ) -> Dict[str, Any]:
        """Estimate the deployed paired-fold policy without persisting OOF rows."""

        n_rows = int(np.asarray(raw_context.y_train).ravel().size)
        if n_rows < 2:
            raise NestedPairingEvaluationError(
                "nested_bbc_insufficient_oof_rows",
                "Nested BBC requires at least two row-level OOF observations.",
                diagnostics={"n_rows": int(n_rows)},
            )
        candidate_names = tuple(str(name) for name, _ in candidates)
        outer_splits = tuple(raw_context.outer_plan.splits)
        if len(outer_splits) < 2:
            raise NestedPairingEvaluationError(
                "nested_bbc_insufficient_outer_folds",
                "Nested BBC requires at least two paired outer folds.",
                diagnostics={"outer_folds": int(len(outer_splits))},
            )
        if str(configured_candidate_name) not in candidate_names:
            raise NestedPairingEvaluationError(
                "nested_bbc_configured_candidate_missing",
                "Nested BBC cannot reconstruct the deployed configured candidate.",
                diagnostics={
                    "configured_candidate": str(configured_candidate_name)
                },
            )
        expected_y = tuple(np.asarray(raw_context.y_train).ravel().tolist())
        expected_y_array = np.asarray(expected_y)
        expected_weights = np.asarray(
            (
                tuple(1.0 for _ in range(n_rows))
                if not raw_context.fit_resampling_context.sample_weights
                else raw_context.fit_resampling_context.sample_weights
            ),
            dtype=float,
        )
        if expected_weights.size != n_rows:
            raise NestedPairingEvaluationError(
                "nested_bbc_weight_coverage_invalid",
                "Nested BBC requires one declared evaluation weight per OOF row.",
                diagnostics={
                    "n_rows": int(n_rows),
                    "weight_rows": int(expected_weights.size),
                },
            )
        fold_positions: List[np.ndarray] = []
        for fold_index, split in enumerate(outer_splits):
            positions = np.asarray(split.test_indices, dtype=int)
            if (
                positions.size == 0
                or np.any(positions < 0)
                or np.any(positions >= n_rows)
            ):
                raise NestedPairingEvaluationError(
                    "nested_bbc_oof_index_invalid",
                    "Nested BBC received an invalid outer-fold OOF row position.",
                    diagnostics={"fold_index": int(fold_index)},
                )
            fold_positions.append(positions)
        predictions: Dict[str, np.ndarray] = {
            name: np.empty(n_rows, dtype=object) for name in candidate_names
        }
        seen_by_candidate: Dict[str, np.ndarray] = {
            name: np.zeros(n_rows, dtype=bool) for name in candidate_names
        }
        captures_by_candidate_fold: Dict[
            str, Dict[int, _NestedPairingFoldCapture]
        ] = {}

        for name in candidate_names:
            captures = tuple(captures_by_candidate.get(name, tuple()) or tuple())
            if len(captures) != len(outer_splits):
                raise NestedPairingEvaluationError(
                    "nested_bbc_candidate_fold_coverage",
                    "Nested BBC requires complete candidate/fold OOF coverage.",
                    diagnostics={
                        "candidate_name": str(name),
                        "expected_folds": int(len(outer_splits)),
                        "observed_folds": int(len(captures)),
                    },
                )
            captures_for_fold: Dict[int, _NestedPairingFoldCapture] = {}
            for capture in captures:
                fold_index = int(capture.fold_index)
                if fold_index < 0 or fold_index >= len(outer_splits):
                    raise NestedPairingEvaluationError(
                        "nested_bbc_fold_index_invalid",
                        "Nested BBC received an invalid candidate fold index.",
                        diagnostics={
                            "candidate_name": str(name),
                            "fold_index": int(fold_index),
                        },
                    )
                if fold_index in captures_for_fold:
                    raise NestedPairingEvaluationError(
                        "nested_bbc_duplicate_candidate_fold",
                        "Nested BBC requires one capture per candidate and outer fold.",
                        diagnostics={
                            "candidate_name": str(name),
                            "fold_index": int(fold_index),
                        },
                    )
                expected_split = outer_splits[fold_index]
                positions = fold_positions[fold_index]
                if (
                    str(capture.split_fingerprint) != str(expected_split.fingerprint)
                    or tuple(int(value) for value in capture.test_indices)
                    != tuple(int(value) for value in positions.tolist())
                ):
                    raise NestedPairingEvaluationError(
                        "nested_bbc_fold_provenance_mismatch",
                        "Nested BBC candidate captures must retain their original outer-fold membership.",
                        diagnostics={
                            "candidate_name": str(name),
                            "fold_index": int(fold_index),
                        },
                    )
                if bool(np.any(seen_by_candidate[name][positions])):
                    raise NestedPairingEvaluationError(
                        "nested_bbc_oof_duplicate_row",
                        "Nested BBC v1 requires exactly one OOF prediction per row.",
                        diagnostics={
                            "candidate_name": str(name),
                            "fold_index": int(fold_index),
                        },
                    )
                capture_y = tuple(capture.y_true)
                expected_fold_y = tuple(expected_y[index] for index in positions.tolist())
                if tuple(typed_scalar_key(value) for value in capture_y) != tuple(
                    typed_scalar_key(value) for value in expected_fold_y
                ):
                    raise NestedPairingEvaluationError(
                        "nested_bbc_oof_label_alignment",
                        "Nested BBC candidate captures disagree on raw row labels.",
                        diagnostics={
                            "candidate_name": str(name),
                            "fold_index": int(fold_index),
                        },
                    )
                if not np.allclose(
                    np.asarray(capture.sample_weights, dtype=float),
                    expected_weights[positions],
                    equal_nan=False,
                ):
                    raise NestedPairingEvaluationError(
                        "nested_bbc_oof_weight_alignment",
                        "Nested BBC candidate captures disagree on declared row weights.",
                        diagnostics={
                            "candidate_name": str(name),
                            "fold_index": int(fold_index),
                        },
                    )
                predictions[name][positions] = list(capture.y_pred)
                seen_by_candidate[name][positions] = True
                captures_for_fold[fold_index] = capture
            if not bool(np.all(seen_by_candidate[name])):
                raise NestedPairingEvaluationError(
                    "nested_bbc_oof_incomplete_coverage",
                    "Nested BBC v1 requires every outer-train row to have one OOF prediction per candidate.",
                    diagnostics={
                        "candidate_name": str(name),
                        "covered_rows": int(np.sum(seen_by_candidate[name])),
                        "expected_rows": int(n_rows),
                    },
                )
            if len(captures_for_fold) != len(outer_splits):
                raise NestedPairingEvaluationError(
                    "nested_bbc_candidate_fold_coverage",
                    "Nested BBC requires a capture for every candidate and outer fold.",
                    diagnostics={
                        "candidate_name": str(name),
                        "expected_folds": int(len(outer_splits)),
                        "observed_folds": int(len(captures_for_fold)),
                    },
                )
            captures_by_candidate_fold[name] = captures_for_fold

        label_keys = np.empty(n_rows, dtype=object)
        label_keys[:] = [typed_scalar_key(value) for value in expected_y]
        class_keys = tuple(sorted(set(label_keys.tolist())))
        if len(class_keys) < 2:
            raise NestedPairingEvaluationError(
                "nested_bbc_insufficient_classes",
                "Nested BBC requires at least two classes in its OOF row universe.",
                diagnostics={"n_classes": int(len(class_keys))},
            )
        for key in class_keys:
            class_mask = np.asarray(
                [value == key for value in label_keys.tolist()], dtype=bool
            )
            if not float(np.sum(expected_weights[class_mask])) > 0.0:
                raise NestedPairingEvaluationError(
                    "nested_bbc_zero_class_weight",
                    "Nested BBC cannot score a class with zero declared weight mass.",
                    diagnostics={"n_classes": int(len(class_keys))},
                )

        prediction_arrays = {
            name: np.asarray(predictions[name].tolist()) for name in candidate_names
        }
        if str(selected_candidate_name) not in prediction_arrays:
            raise NestedPairingEvaluationError(
                "nested_bbc_selected_candidate_missing",
                "Nested BBC cannot find the candidate selected from nested outer-fold evidence.",
                diagnostics={"selected_candidate": str(selected_candidate_name)},
            )
        deployed_reference_scores = np.asarray(
            [
                float(
                    captures_by_candidate_fold[str(selected_candidate_name)][
                        fold_index
                    ].balanced_accuracy
                )
                for fold_index in range(len(outer_splits))
            ],
            dtype=float,
        )
        if not bool(np.all(np.isfinite(deployed_reference_scores))):
            raise NestedPairingEvaluationError(
                "nested_bbc_fold_reference_score_invalid",
                "Nested BBC could not compute the deployed selected candidate's fold-mean reference.",
                diagnostics={"selected_candidate": str(selected_candidate_name)},
            )
        deployed_reference_score = float(np.mean(deployed_reference_scores))

        def class_supported(indices: np.ndarray) -> bool:
            if indices.size == 0:
                return False
            for key in class_keys:
                mask = np.asarray(
                    [value == key for value in label_keys[indices].tolist()],
                    dtype=bool,
                )
                if not bool(np.any(mask)):
                    return False
                if not float(np.sum(expected_weights[indices][mask])) > 0.0:
                    return False
            return True

        rounds = int(self.config.maqc_pairing_bbc_bootstrap_rounds)
        max_attempts = int(max(rounds, 10 * rounds))
        seed_stream = np.random.SeedSequence(
            [
                int(raw_context.seed),
                int(self.config.maqc_pairing_seed_stride),
                3004,
            ]
        )
        bootstrap_seed = int(seed_stream.generate_state(1, dtype=np.uint32)[0])
        rng = np.random.default_rng(bootstrap_seed)
        oob_scores: List[float] = []
        winner_counts = {name: 0 for name in candidate_names}
        raw_best_counts = {name: 0 for name in candidate_names}
        reverted_draws = 0
        revert_reason_counts: Dict[str, int] = {}
        rejected = {
            "missing_inbag_class": 0,
            "missing_oob_class": 0,
            "invalid_candidate_score": 0,
        }
        oob_seen = np.zeros(n_rows, dtype=bool)
        oob_row_draws = 0
        attempted = 0
        while len(oob_scores) < rounds and attempted < max_attempts:
            attempted += 1
            self._nested_pairing_check_runtime(
                started_at=started_at,
                phase="nested_bbc_bootstrap",
                planned_evaluations=planned_evaluations,
                completed_evaluations=completed_evaluations,
            )
            inbag_by_fold: List[np.ndarray] = []
            oob_by_fold: List[np.ndarray] = []
            rejected_draw = False
            for positions in fold_positions:
                inbag_local = np.asarray(
                    rng.integers(0, positions.size, size=positions.size), dtype=int
                )
                oob_mask = np.ones(positions.size, dtype=bool)
                oob_mask[inbag_local] = False
                inbag = positions[inbag_local]
                oob = positions[np.flatnonzero(oob_mask)]
                if not class_supported(inbag):
                    rejected["missing_inbag_class"] += 1
                    rejected_draw = True
                    break
                if not class_supported(oob):
                    rejected["missing_oob_class"] += 1
                    rejected_draw = True
                    break
                inbag_by_fold.append(inbag)
                oob_by_fold.append(oob)
            if rejected_draw:
                continue

            inbag_scores_by_candidate: Dict[str, np.ndarray] = {}
            for name in candidate_names:
                scores = np.asarray(
                    [
                        self._safe_balanced_accuracy(
                            expected_y_array[inbag],
                            prediction_arrays[name][inbag],
                            sample_weight=expected_weights[inbag],
                        )
                        for inbag in inbag_by_fold
                    ],
                    dtype=float,
                )
                if not bool(np.all(np.isfinite(scores))):
                    rejected["invalid_candidate_score"] += 1
                    rejected_draw = True
                    break
                inbag_scores_by_candidate[name] = scores
            if rejected_draw:
                continue
            try:
                bootstrap_selection = self._select_nested_pairing_from_fold_scores(
                    candidates=candidates,
                    scores_by_candidate=inbag_scores_by_candidate,
                    configured_name=str(configured_candidate_name),
                )
            except NestedPairingEvaluationError:
                rejected["invalid_candidate_score"] += 1
                continue
            winner_name = str(bootstrap_selection["selected_name"])
            oob_fold_scores = np.asarray(
                [
                    self._safe_balanced_accuracy(
                        expected_y_array[oob],
                        prediction_arrays[winner_name][oob],
                        sample_weight=expected_weights[oob],
                    )
                    for oob in oob_by_fold
                ],
                dtype=float,
            )
            if not bool(np.all(np.isfinite(oob_fold_scores))):
                rejected["invalid_candidate_score"] += 1
                continue
            oob_scores.append(float(np.mean(oob_fold_scores)))
            winner_counts[winner_name] += 1
            raw_best_name = str(bootstrap_selection["raw_best_name"])
            raw_best_counts[raw_best_name] += 1
            if bool(bootstrap_selection["reverted"]):
                reverted_draws += 1
                reason = str(bootstrap_selection["revert_reason"])
                revert_reason_counts[reason] = int(
                    revert_reason_counts.get(reason, 0) + 1
                )
            for oob in oob_by_fold:
                oob_seen[oob] = True
                oob_row_draws += int(oob.size)

        if len(oob_scores) != rounds:
            raise NestedPairingEvaluationError(
                "nested_bbc_valid_draws_incomplete",
                "Nested BBC could not produce the predeclared number of valid paired OOB draws.",
                diagnostics={
                    "requested_valid_draws": int(rounds),
                    "valid_draws": int(len(oob_scores)),
                    "attempted_draws": int(attempted),
                    "max_attempts": int(max_attempts),
                    "rejected_draws": dict(rejected),
                },
            )
        score_array = np.asarray(oob_scores, dtype=float)
        alpha_low = float((1.0 - float(self.config.maqc_pairing_bbc_ci_level)) / 2.0)
        alpha_high = float(1.0 - alpha_low)
        corrected = float(np.mean(score_array))
        return {
            "maqc_pairing_bbc_score_space": "bbc_oob_fold_mean",
            "maqc_pairing_bbc_bootstrap_unit": "within_outer_fold_rows",
            "maqc_pairing_bbc_selection_rule": "paired_outer_fold_mean_with_reversion",
            "maqc_pairing_bbc_bootstrap_seed": int(bootstrap_seed),
            "maqc_pairing_bbc_bootstrap_rounds": int(rounds),
            "maqc_pairing_bbc_ci_level": float(self.config.maqc_pairing_bbc_ci_level),
            "maqc_pairing_bbc_corrected_score": float(corrected),
            "maqc_pairing_bbc_reference_score_space": "nested_oof_fold_mean",
            "maqc_pairing_bbc_reference_nested_oof_fold_mean": float(
                deployed_reference_score
            ),
            "maqc_pairing_bbc_correction": float(
                corrected - deployed_reference_score
            ),
            "maqc_pairing_bbc_ci_low": float(np.quantile(score_array, alpha_low)),
            "maqc_pairing_bbc_ci_high": float(np.quantile(score_array, alpha_high)),
            "maqc_pairing_bbc_oob_score_std": float(
                np.std(score_array, ddof=1) if score_array.size > 1 else 0.0
            ),
            "maqc_pairing_bbc_attempted_draws": int(attempted),
            "maqc_pairing_bbc_valid_draws": int(score_array.size),
            "maqc_pairing_bbc_rejected_draws": dict(rejected),
            "maqc_pairing_bbc_max_attempts": int(max_attempts),
            "maqc_pairing_bbc_oob_unique_rows": int(np.sum(oob_seen)),
            "maqc_pairing_bbc_oob_row_draws": int(oob_row_draws),
            "maqc_pairing_bbc_oob_fold_count": int(len(outer_splits)),
            "maqc_pairing_bbc_selection_frequency": {
                name: float(winner_counts[name] / float(score_array.size))
                for name in candidate_names
            },
            "maqc_pairing_bbc_raw_best_frequency": {
                name: float(raw_best_counts[name] / float(score_array.size))
                for name in candidate_names
            },
            "maqc_pairing_bbc_reverted_draws": int(reverted_draws),
            "maqc_pairing_bbc_revert_reason_frequency": {
                reason: float(count / float(score_array.size))
                for reason, count in sorted(revert_reason_counts.items())
            },
        }

    def _run_nested_pairing_evaluation(
        self,
        *,
        raw_context: _NestedPairingRawContext,
        configured_methods: Sequence[str],
    ) -> Dict[str, Any]:
        """Run every candidate/fold clone and select only from paired outer evidence."""

        mode = self._nested_pairing_mode()
        if mode not in {"nested_cv", "nested_bbc"}:
            raise NestedPairingEvaluationError(
                "nested_pairing_mode_not_active",
                "Nested pairing evaluation was invoked outside a nested score mode.",
                diagnostics={"mode": str(mode)},
            )
        candidates = self._maqc_pairing_candidates(configured_methods)
        configured_methods_t = tuple(str(method) for method in configured_methods)
        configured_name = next(
            (
                str(name)
                for name, methods in candidates
                if tuple(methods) == configured_methods_t
            ),
            None,
        )
        if configured_name is None:
            raise NestedPairingEvaluationError(
                "nested_pairing_configured_candidate_missing",
                "Nested MAQC pairing could not retain the configured selector stack as its baseline.",
            )

        planned = int(len(candidates) * len(raw_context.outer_plan.splits))
        cap = int(self.config.maqc_pairing_max_outer_evaluations)
        if cap > 0 and planned > cap:
            raise NestedPairingEvaluationError(
                "nested_pairing_evaluation_cap",
                "Nested MAQC pairing would exceed its explicit outer-evaluation cap.",
                diagnostics={"planned": int(planned), "cap": int(cap)},
            )

        started_at = self._timer()
        captures_by_candidate: Dict[str, List[_NestedPairingFoldCapture]] = {
            str(name): [] for name, _ in candidates
        }
        completed = 0
        raw_y = np.asarray(raw_context.y_train).ravel()
        raw_weights = raw_context.fit_resampling_context.sample_weights
        for candidate_index, (candidate_name, methods) in enumerate(candidates):
            for fold_index, split in enumerate(raw_context.outer_plan.splits):
                self._nested_pairing_check_runtime(
                    started_at=started_at,
                    phase="nested_outer_fold_start",
                    planned_evaluations=planned,
                    completed_evaluations=completed,
                )
                fold_plan = resolve_assignment(
                    raw_context.fit_resampling_context,
                    split.assignment,
                    y=raw_y,
                    purpose=f"maqc_pairing_nested_outer_fold_{fold_index}",
                )
                if str(fold_plan.primary.fingerprint) != str(split.fingerprint):
                    raise NestedPairingEvaluationError(
                        "nested_pairing_resolved_fold_mismatch",
                        "The nested fold could not be rebound to its raw-row resolved assignment.",
                        diagnostics={
                            "candidate_name": str(candidate_name),
                            "fold_index": int(fold_index),
                            "expected_split_fingerprint": str(split.fingerprint),
                            "observed_split_fingerprint": str(fold_plan.primary.fingerprint),
                        },
                    )
                train_indices = np.asarray(split.train_indices, dtype=int)
                test_indices = np.asarray(split.test_indices, dtype=int)
                fold_config = copy.deepcopy(self.config)
                fold_config.enable_maqc_pairing = False
                fold_config.maqc_pairing_score_mode = "raw_cv"
                fold_config.maqc_pairing_method_sets = tuple()
                fold_config.maqc_pairing_method_set_names = tuple()
                fold_config.enabled_methods = tuple(str(method) for method in methods)
                fold_seed = self._nested_pairing_fold_seed(
                    seed=int(raw_context.seed),
                    seed_stride=int(self.config.maqc_pairing_seed_stride),
                    candidate_index=int(candidate_index),
                    fold_index=int(fold_index),
                )
                fold_pipeline = self._new_pipeline(fold_config)
                fold_prediction_captures: List[Mapping[str, Any]] = []

                def capture_fold_predictions(payload: Mapping[str, Any]) -> None:
                    if not isinstance(payload, Mapping):
                        raise NestedPairingEvaluationError(
                            "nested_pairing_prediction_capture_invalid",
                            "The nested clone emitted a non-mapping prediction capture.",
                            diagnostics={
                                "candidate_name": str(candidate_name),
                                "fold_index": int(fold_index),
                            },
                        )
                    fold_prediction_captures.append(dict(payload))

                try:
                    fold_result = fold_pipeline.run_pre_split(
                        self._take_input_rows(raw_context.X_train, train_indices),
                        raw_y[train_indices],
                        self._take_input_rows(raw_context.X_train, test_indices),
                        raw_y[test_indices],
                        dataset_name=str(raw_context.dataset_name),
                        seed=int(fold_seed),
                        split_indices_train=tuple(int(value) for value in train_indices.tolist()),
                        split_indices_test=tuple(int(value) for value in test_indices.tolist()),
                        batch_labels_train=(
                            None
                            if raw_context.batch_labels is None
                            else raw_context.batch_labels[train_indices]
                        ),
                        batch_labels_test=(
                            None
                            if raw_context.batch_labels is None
                            else raw_context.batch_labels[test_indices]
                        ),
                        sample_weight_train=(
                            None
                            if not raw_weights
                            else tuple(raw_weights[index] for index in train_indices.tolist())
                        ),
                        sample_weight_test=(
                            None
                            if not raw_weights
                            else tuple(raw_weights[index] for index in test_indices.tolist())
                        ),
                        schema=raw_context.schema,
                        resampling_context=raw_context.fit_resampling_context,
                        resolved_outer_split=fold_plan,
                        _capture_evaluation_predictions=True,
                        _evaluation_prediction_sink=capture_fold_predictions,
                        _nested_pairing_reentrancy=True,
                    )
                except NestedPairingEvaluationError:
                    raise
                except Exception as exc:
                    raise NestedPairingEvaluationError(
                        "nested_pairing_candidate_fold_failed",
                        "A nested selector candidate/fold failed; partial evidence cannot be promoted.",
                        diagnostics={
                            "candidate_name": str(candidate_name),
                            "fold_index": int(fold_index),
                            "exception_type": type(exc).__name__,
                        },
                    ) from exc
                if len(fold_prediction_captures) != 1:
                    raise NestedPairingEvaluationError(
                        "nested_pairing_prediction_capture_count",
                        "Nested evaluation requires exactly one in-memory prediction capture per candidate/fold.",
                        diagnostics={
                            "candidate_name": str(candidate_name),
                            "fold_index": int(fold_index),
                            "capture_count": int(len(fold_prediction_captures)),
                        },
                    )
                captures_by_candidate[str(candidate_name)].append(
                    self._capture_nested_pairing_fold(
                        candidate_name=str(candidate_name),
                        fold_index=int(fold_index),
                        raw_context=raw_context,
                        split=split,
                        resolved_fold_plan=fold_plan,
                        result=fold_result,
                        prediction_capture=fold_prediction_captures[0],
                    )
                )
                completed += 1
                self._nested_pairing_check_runtime(
                    started_at=started_at,
                    phase="nested_outer_fold_complete",
                    planned_evaluations=planned,
                    completed_evaluations=completed,
                )

        scores_by_candidate: Dict[str, np.ndarray] = {}
        summaries: List[Dict[str, Any]] = []
        for candidate_name, _ in candidates:
            captures = tuple(captures_by_candidate[str(candidate_name)])
            if len(captures) != len(raw_context.outer_plan.splits):
                raise NestedPairingEvaluationError(
                    "nested_pairing_candidate_fold_coverage",
                    "Nested pairing requires complete coverage for every candidate and outer fold.",
                    diagnostics={
                        "candidate_name": str(candidate_name),
                        "expected_folds": int(len(raw_context.outer_plan.splits)),
                        "observed_folds": int(len(captures)),
                    },
                )
            scores = np.asarray(
                [float(capture.balanced_accuracy) for capture in captures], dtype=float
            )
            if not bool(np.all(np.isfinite(scores))):
                raise NestedPairingEvaluationError(
                    "nested_pairing_nonfinite_fold_score",
                    "Nested pairing requires finite score coverage for every candidate/fold.",
                    diagnostics={"candidate_name": str(candidate_name)},
                )
            scores_by_candidate[str(candidate_name)] = scores
            summaries.append(
                {
                    "candidate_name": str(candidate_name),
                    "nested_oof_mean": float(np.mean(scores)),
                    "nested_oof_std": float(
                        np.std(scores, ddof=1) if scores.size > 1 else 0.0
                    ),
                    "nested_oof_fold_count": int(scores.size),
                    "nested_oof_test_rows": int(
                        sum(len(capture.test_indices) for capture in captures)
                    ),
                    "nested_oof_split_fingerprints": [
                        str(capture.split_fingerprint) for capture in captures
                    ],
                }
            )

        selection = self._select_nested_pairing_from_fold_scores(
            candidates=candidates,
            scores_by_candidate=scores_by_candidate,
            configured_name=str(configured_name),
        )
        raw_best_name = str(selection["raw_best_name"])
        selected_name = str(selection["selected_name"])
        selected_source = f"maqc_pairing_{mode}"
        if bool(selection["reverted"]):
            selected_source = f"maqc_pairing_{mode}_reverted"
        base_scores = np.asarray(selection["configured_scores"], dtype=float)
        best_scores = np.asarray(selection["raw_best_scores"], dtype=float)
        improvement = float(selection["improvement"])
        paired_se = float(selection["paired_se"])
        abs_thr = float(selection["min_improvement"])
        se_mult = float(selection["min_improvement_se_mult"])
        reverted = bool(selection["reverted"])
        revert_reason = str(selection["revert_reason"])

        selected_methods = next(
            tuple(methods) for name, methods in candidates if str(name) == selected_name
        )
        selected_scores = scores_by_candidate[selected_name]
        elapsed = self._nested_pairing_check_runtime(
            started_at=started_at,
            phase="nested_selection_complete",
            planned_evaluations=planned,
            completed_evaluations=completed,
        )
        pairing_meta: Dict[str, Any] = {
            "maqc_pairing_enabled": True,
            "maqc_pairing_score_mode": str(mode),
            "maqc_pairing_score_space": "nested_oof",
            "maqc_pairing_selected_fs_name": str(selected_name),
            "maqc_pairing_selected_cv_score": float(np.mean(selected_scores)),
            "maqc_pairing_selected_cv_score_std": float(
                np.std(selected_scores, ddof=1) if selected_scores.size > 1 else 0.0
            ),
            "maqc_pairing_selected_cv_n_splits": int(selected_scores.size),
            "maqc_pairing_raw_best_fs_name": str(raw_best_name),
            "maqc_pairing_raw_best_cv_score": float(np.mean(best_scores)),
            "maqc_pairing_raw_best_cv_score_std": float(
                np.std(best_scores, ddof=1) if best_scores.size > 1 else 0.0
            ),
            "maqc_pairing_configured_fs_name": str(configured_name),
            "maqc_pairing_configured_cv_score": float(np.mean(base_scores)),
            "maqc_pairing_configured_cv_score_std": float(
                np.std(base_scores, ddof=1) if base_scores.size > 1 else 0.0
            ),
            "maqc_pairing_improvement": float(improvement),
            "maqc_pairing_improvement_se": float(paired_se),
            "maqc_pairing_min_improvement": float(abs_thr),
            "maqc_pairing_min_improvement_se_mult": float(se_mult),
            "maqc_pairing_reverted": bool(reverted),
            "maqc_pairing_revert_reason": str(revert_reason),
            "maqc_pairing_candidate_count": int(len(candidates)),
            "maqc_pairing_evaluated_count": int(len(candidates)),
            "maqc_pairing_failed_count": 0,
            "maqc_pairing_outer_plan_fingerprint": str(raw_context.outer_plan.fingerprint),
            "maqc_pairing_outer_context_fingerprint": str(
                raw_context.fit_resampling_context.fingerprint
            ),
            "maqc_pairing_outer_row_ids_fingerprint": str(
                raw_context.fit_resampling_context.row_ids_fingerprint
            ),
            "maqc_pairing_outer_policy": str(
                raw_context.fit_resampling_context.policy.kind
            ),
            "maqc_pairing_outer_fold_count": int(len(raw_context.outer_plan.splits)),
            "maqc_pairing_outer_evaluations_planned": int(planned),
            "maqc_pairing_outer_evaluations_completed": int(completed),
            "maqc_pairing_max_outer_evaluations": int(cap),
            "maqc_pairing_max_runtime_seconds": float(
                self.config.maqc_pairing_max_runtime_seconds
            ),
            "maqc_pairing_elapsed_seconds": float(elapsed),
            "maqc_pairing_resume_policy": "rerun_all_atomic",
            "maqc_pairing_candidate_score_summary": summaries,
        }
        if mode == "nested_bbc":
            pairing_meta.update(
                self._nested_pairing_bbc_metadata(
                    raw_context=raw_context,
                    candidates=candidates,
                    captures_by_candidate=captures_by_candidate,
                    configured_candidate_name=str(configured_name),
                    selected_candidate_name=str(selected_name),
                    started_at=started_at,
                    planned_evaluations=planned,
                    completed_evaluations=completed,
                )
            )
            pairing_meta["maqc_pairing_elapsed_seconds"] = self._nested_pairing_check_runtime(
                started_at=started_at,
                phase="nested_bbc_complete",
                planned_evaluations=planned,
                completed_evaluations=completed,
            )
        return {
            "selected_name": str(selected_name),
            "selected_methods": tuple(str(method) for method in selected_methods),
            "selected_source": str(selected_source),
            "pairing_meta": pairing_meta,
        }

    def _choose_nested_selector_candidate(
        self,
        *,
        raw_context: _NestedPairingRawContext,
        configured_methods: Sequence[str],
        X_fs: np.ndarray,
        y_fs: np.ndarray,
        X_train_full: np.ndarray,
        X_test_full: np.ndarray,
        y_train_full: np.ndarray,
        seed: int,
        dataset_name: str,
        selector_overrides: Optional[Dict[str, Any]],
        post_df_source_raw_train: Optional[np.ndarray],
        post_df_source_raw_test: Optional[np.ndarray],
        post_df_source_base_train: Optional[np.ndarray],
        post_df_source_base_test: Optional[np.ndarray],
        post_df_source_space: str,
    ) -> Dict[str, Any]:
        """Fit exactly one full-outer candidate after nested-only selection."""

        evidence = self._run_nested_pairing_evaluation(
            raw_context=raw_context,
            configured_methods=configured_methods,
        )
        try:
            selected = self._evaluate_selector_candidate(
                X_fs=X_fs,
                y_fs=y_fs,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=tuple(evidence["selected_methods"]),
                candidate_name=str(evidence["selected_name"]),
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
        except Exception as exc:
            raise NestedPairingEvaluationError(
                "nested_pairing_final_fit_failed",
                "The nested-selected selector stack could not complete its one full-outer-train fit.",
                diagnostics={
                    "selected_candidate": str(evidence["selected_name"]),
                    "exception_type": type(exc).__name__,
                },
            ) from exc
        pairing_meta = dict(evidence["pairing_meta"])
        pairing_meta.update(
            {
                "maqc_pairing_final_fit_candidate_name": str(
                    evidence["selected_name"]
                ),
                "maqc_pairing_final_fit_model_cv_score": float(
                    selected.get("model_cv_score", float("nan"))
                ),
                "maqc_pairing_final_fit_model_cv_score_std": float(
                    selected.get("model_cv_score_std", float("nan"))
                ),
                "maqc_pairing_final_fit_model_cv_n_splits": int(
                    selected.get("model_cv_score_n_splits", 0) or 0
                ),
                "maqc_pairing_final_fit_model_cv_used_for_selection": False,
            }
        )
        selected["enabled_methods_source"] = str(evidence["selected_source"])
        selected["pairing_meta"] = pairing_meta
        return selected
