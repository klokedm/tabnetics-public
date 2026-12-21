"""Validate grouped and typed inputs and apply explicit domain adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone

from tabnetics.classification.backends import (
    NativeCategoricalStage2Adapter,
    NativeCategoricalStage2Error,
    resolve_native_categorical_stage2_adapter,
)
from tabnetics.classification.registry import (
    DEFAULT_CLASSIFIER_REGISTRY,
    ClassifierCapabilityOverrides,
    ClassifierRuntimeFacts,
    SupportLevel,
    resolve_classifier_capabilities,
)
from tabnetics.datasets.schema import DatasetSchema, FeatureRole, infer_dataset_schema
from tabnetics.domains.base import resolve_dataset_catalog_context
from tabnetics.domains.bio import apply_multiomics_adapter_train_test
from tabnetics.domains.face import apply_face_domain_projection

from ..grouped_identity import grouped_options, validate_grouped_input
from ..preprocessing import (
    FoldLocalPreprocessor,
    NativeCategoricalStage2Bridge,
    TypedInputCapabilityError,
    guarded_sparse_to_dense,
    is_sparse_input,
    is_typed_input,
)
from ..resampling import FitResamplingContext


@dataclass(frozen=True)
class _NativeCategoricalStage2Context:
    """Private, pre-CV native view context for the narrow Stage-2 route."""

    preprocessor: FoldLocalPreprocessor
    bridge: NativeCategoricalStage2Bridge
    train_transformed: Any
    test_transformed: Any
    raw_train: Any
    source_schema: DatasetSchema
    adapter: NativeCategoricalStage2Adapter
    classifier_name: str
    resolved_capabilities: Mapping[str, Any]
    selector_numeric_positions: tuple[int, ...] = tuple()

    def with_selector_numeric_positions(
        self,
        positions: Sequence[int],
    ) -> "_NativeCategoricalStage2Context":
        normalized = tuple(int(value) for value in positions)
        return _NativeCategoricalStage2Context(
            preprocessor=self.preprocessor,
            bridge=self.bridge,
            train_transformed=self.train_transformed,
            test_transformed=self.test_transformed,
            raw_train=self.raw_train,
            source_schema=self.source_schema,
            adapter=self.adapter,
            classifier_name=self.classifier_name,
            resolved_capabilities=dict(self.resolved_capabilities),
            selector_numeric_positions=normalized,
        )

    def selected_views(
        self,
        selector_positions: Sequence[int],
    ) -> tuple[Any, Any, Mapping[str, Any]]:
        if not self.selector_numeric_positions:
            raise TypedInputCapabilityError(
                "native_stage2_selector_context_unavailable",
                "Native Stage-2 routing reached candidate CV without the precomputed selector-to-numeric mapping.",
                diagnostics={
                    "numeric_schema_fingerprint": self.bridge.numeric_schema_fingerprint,
                    "native_schema_fingerprint": self.bridge.native_schema_fingerprint,
                },
            )
        normalized: list[int] = []
        for raw_position in selector_positions:
            if isinstance(raw_position, (bool, np.bool_)):
                raise TypedInputCapabilityError(
                    "native_stage2_selector_position_non_integer",
                    "Native Stage-2 selector positions must be integer indices.",
                    diagnostics={"position": repr(raw_position)},
                )
            try:
                position = int(raw_position)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TypedInputCapabilityError(
                    "native_stage2_selector_position_non_integer",
                    "Native Stage-2 selector positions must be integer indices.",
                    diagnostics={"position": repr(raw_position)},
                ) from exc
            if position != raw_position:
                raise TypedInputCapabilityError(
                    "native_stage2_selector_position_non_integer",
                    "Native Stage-2 selector positions must be integer indices.",
                    diagnostics={"position": repr(raw_position)},
                )
            if not 0 <= position < len(self.selector_numeric_positions):
                raise TypedInputCapabilityError(
                    "native_stage2_selector_position_out_of_range",
                    "Native Stage-2 routing received an out-of-range selector position.",
                    diagnostics={
                        "position": int(position),
                        "selector_width": len(self.selector_numeric_positions),
                    },
                )
            normalized.append(position)
        numeric_positions = tuple(
            int(self.selector_numeric_positions[position]) for position in normalized
        )
        train_view, train_record = self.preprocessor.select_native_stage2_view(
            self.train_transformed,
            bridge=self.bridge,
            selected_numeric_positions=numeric_positions,
        )
        test_view, test_record = self.preprocessor.select_native_stage2_view(
            self.test_transformed,
            bridge=self.bridge,
            selected_numeric_positions=numeric_positions,
        )
        if dict(train_record) != dict(test_record):
            raise TypedInputCapabilityError(
                "native_stage2_train_test_view_mismatch",
                "Native Stage-2 train/test selected views disagree on immutable schema provenance.",
                diagnostics={
                    "train_record": dict(train_record),
                    "test_record": dict(test_record),
                },
            )
        if not tuple(train_record.get("selected_categorical_columns", ())):
            raise TypedInputCapabilityError(
                "native_stage2_no_selected_categorical_columns",
                "The explicit native Stage-2 route selected no categorical feature.",
                diagnostics={
                    "selected_numeric_positions": list(numeric_positions),
                    "selected_native_columns": list(
                        train_record.get("selected_native_columns", ())
                    ),
                },
            )
        return train_view, test_view, train_record

    @staticmethod
    def _take_rows(values: Any, positions: np.ndarray) -> Any:
        if hasattr(values, "iloc"):
            return values.iloc[positions].copy()
        return np.asarray(values)[positions].copy()

    def fold_view_factory(
        self,
        *,
        selected_numeric_positions: Sequence[int],
    ) -> Any:
        """Build native CV views from fold-train-only typed state.

        The outer preprocessor remains available only for final fit.  Inner CV
        must never slice its already-fitted native view because doing so leaks
        category vocabulary and imputation state from held-out fold rows.
        """

        numeric_positions = tuple(int(value) for value in selected_numeric_positions)
        if not numeric_positions:
            raise TypedInputCapabilityError(
                "native_stage2_selection_empty",
                "Native Stage-2 CV requires at least one selected numeric feature.",
            )
        if len(set(numeric_positions)) != len(numeric_positions):
            raise TypedInputCapabilityError(
                "native_stage2_selection_duplicate",
                "Native Stage-2 CV refuses duplicate selected numeric positions.",
                diagnostics={"selected_numeric_positions": list(numeric_positions)},
            )
        invalid = [
            int(position)
            for position in numeric_positions
            if not 0 <= int(position) < len(self.bridge.numeric_feature_names)
        ]
        if invalid:
            raise TypedInputCapabilityError(
                "native_stage2_selection_out_of_range",
                "Native Stage-2 CV received an out-of-range numeric selection position.",
                diagnostics={"invalid_positions": invalid},
            )
        expected_numeric_columns = tuple(
            self.bridge.numeric_feature_names[position]
            for position in numeric_positions
        )
        expected_native_columns = tuple(
            self.bridge.native_feature_names[
                self.bridge.native_position_by_numeric_position[position]
            ]
            for position in numeric_positions
        )

        def build_fold_views(
            train_positions: np.ndarray,
            validation_positions: np.ndarray,
        ) -> tuple[Any, Any, Sequence[str], Mapping[str, Any]]:
            raw_fold_train = self._take_rows(self.raw_train, train_positions)
            raw_fold_validation = self._take_rows(
                self.raw_train, validation_positions
            )
            fold_preprocessor = clone(self.preprocessor)
            fold_preprocessor.fit(raw_fold_train, schema=self.source_schema)
            fold_bridge = fold_preprocessor.native_stage2_bridge()
            if (
                str(fold_bridge.source_schema_fingerprint)
                != str(self.bridge.source_schema_fingerprint)
            ):
                raise TypedInputCapabilityError(
                    "native_stage2_fold_source_schema_mismatch",
                    "Fold-local native Stage-2 preprocessing changed the admitted source schema.",
                    diagnostics={
                        "expected_source_schema_fingerprint": self.bridge.source_schema_fingerprint,
                        "observed_source_schema_fingerprint": fold_bridge.source_schema_fingerprint,
                    },
                )
            if tuple(fold_bridge.numeric_feature_names) != tuple(
                self.bridge.numeric_feature_names
            ) or tuple(fold_bridge.native_feature_names) != tuple(
                self.bridge.native_feature_names
            ):
                raise TypedInputCapabilityError(
                    "native_stage2_fold_feature_identity_mismatch",
                    "Fold-local native Stage-2 preprocessing changed numeric/native feature identity or order.",
                    diagnostics={
                        "expected_numeric_feature_names": list(
                            self.bridge.numeric_feature_names
                        ),
                        "observed_numeric_feature_names": list(
                            fold_bridge.numeric_feature_names
                        ),
                        "expected_native_feature_names": list(
                            self.bridge.native_feature_names
                        ),
                        "observed_native_feature_names": list(
                            fold_bridge.native_feature_names
                        ),
                    },
                )
            fold_positions_by_name = {
                str(name): int(position)
                for position, name in enumerate(fold_bridge.numeric_feature_names)
            }
            if len(fold_positions_by_name) != len(fold_bridge.numeric_feature_names):
                raise TypedInputCapabilityError(
                    "native_stage2_fold_duplicate_numeric_columns",
                    "Fold-local native Stage-2 numeric schema contains duplicate feature names.",
                )
            try:
                fold_numeric_positions = tuple(
                    fold_positions_by_name[name] for name in expected_numeric_columns
                )
            except KeyError as exc:
                raise TypedInputCapabilityError(
                    "native_stage2_fold_selected_name_missing",
                    "Fold-local native Stage-2 schema cannot map a selected outer numeric feature by name.",
                    diagnostics={
                        "selected_numeric_columns": list(expected_numeric_columns),
                        "fold_numeric_feature_names": list(
                            fold_bridge.numeric_feature_names
                        ),
                    },
                ) from exc
            for name, outer_position, fold_position in zip(
                expected_numeric_columns,
                numeric_positions,
                fold_numeric_positions,
            ):
                outer_feature = self.preprocessor.numeric_schema_.features[
                    int(outer_position)
                ]
                fold_feature = fold_preprocessor.numeric_schema_.features[
                    int(fold_position)
                ]
                outer_lineage = next(
                    record
                    for record in self.preprocessor.numeric_schema_.lineage
                    if record.output_name == name
                )
                fold_lineage = next(
                    record
                    for record in fold_preprocessor.numeric_schema_.lineage
                    if record.output_name == name
                )
                if (
                    str(outer_feature.source_name) != str(fold_feature.source_name)
                    or str(outer_lineage.operation) != str(fold_lineage.operation)
                    or tuple(outer_lineage.input_names)
                    != tuple(fold_lineage.input_names)
                    or str(outer_lineage.source_schema_hash)
                    != str(fold_lineage.source_schema_hash)
                ):
                    raise TypedInputCapabilityError(
                        "native_stage2_fold_selected_lineage_mismatch",
                        "Fold-local native Stage-2 feature lineage does not match the selected outer numeric feature.",
                        diagnostics={
                            "feature": name,
                            "outer_numeric_position": int(outer_position),
                            "fold_numeric_position": int(fold_position),
                            "outer_source_name": str(outer_feature.source_name),
                            "fold_source_name": str(fold_feature.source_name),
                            "outer_operation": str(outer_lineage.operation),
                            "fold_operation": str(fold_lineage.operation),
                        },
                    )
            capability_overrides = ClassifierCapabilityOverrides(
                categorical_input=SupportLevel.SUPPORTED
            )
            train_transformed = fold_preprocessor.transform_for_classifier(
                raw_fold_train,
                classifier_name=self.classifier_name,
                dependency_facts=self.adapter.dependency_facts,
                capability_overrides=capability_overrides,
            )
            validation_transformed = fold_preprocessor.transform_for_classifier(
                raw_fold_validation,
                classifier_name=self.classifier_name,
                dependency_facts=self.adapter.dependency_facts,
                capability_overrides=capability_overrides,
            )
            train_view, train_record = fold_preprocessor.select_native_stage2_view(
                train_transformed,
                bridge=fold_bridge,
                selected_numeric_positions=fold_numeric_positions,
            )
            validation_view, validation_record = (
                fold_preprocessor.select_native_stage2_view(
                    validation_transformed,
                    bridge=fold_bridge,
                    selected_numeric_positions=fold_numeric_positions,
                )
            )
            if dict(train_record) != dict(validation_record):
                raise TypedInputCapabilityError(
                    "native_stage2_fold_train_validation_view_mismatch",
                    "Fold-local native Stage-2 train/validation views disagree on immutable provenance.",
                    diagnostics={
                        "train_record": dict(train_record),
                        "validation_record": dict(validation_record),
                    },
                )
            if tuple(train_record["selected_numeric_columns"]) != expected_numeric_columns or tuple(
                train_record["selected_native_columns"]
            ) != expected_native_columns:
                raise TypedInputCapabilityError(
                    "native_stage2_fold_selected_lineage_mismatch",
                    "Fold-local native Stage-2 selected view does not map the outer numeric selection exactly.",
                    diagnostics={
                        "expected_numeric_columns": list(expected_numeric_columns),
                        "observed_numeric_columns": list(
                            train_record["selected_numeric_columns"]
                        ),
                        "expected_native_columns": list(expected_native_columns),
                        "observed_native_columns": list(
                            train_record["selected_native_columns"]
                        ),
                    },
                )
            categorical_columns = tuple(
                str(value)
                for value in train_record.get("selected_categorical_columns", ())
            )
            if not categorical_columns:
                raise TypedInputCapabilityError(
                    "native_stage2_no_selected_categorical_columns",
                    "Fold-local native Stage-2 CV selected no categorical feature.",
                )
            return (
                train_view,
                validation_view,
                categorical_columns,
                {
                    "source_schema_fingerprint": fold_bridge.source_schema_fingerprint,
                    "numeric_schema_fingerprint": fold_bridge.numeric_schema_fingerprint,
                    "native_schema_fingerprint": fold_bridge.native_schema_fingerprint,
                    "selected_numeric_positions": list(
                        train_record["selected_numeric_positions"]
                    ),
                    "outer_selected_numeric_positions": list(numeric_positions),
                    "selected_numeric_columns": list(
                        train_record["selected_numeric_columns"]
                    ),
                    "selected_native_positions": list(
                        train_record["selected_native_positions"]
                    ),
                    "selected_native_columns": list(
                        train_record["selected_native_columns"]
                    ),
                    "selected_category_vocabularies": dict(
                        train_record["selected_category_vocabularies"]
                    ),
                    "preprocessor_fit_rows": int(fold_preprocessor.fit_row_count_),
                    "preprocessor_scope": "fold_train_only",
                },
            )

        return build_fold_views


class InputPreparation:
    """Validate grouped and typed inputs and apply explicit domain adapters."""

    def _grouped_boundary(self, X, *, feature_ids=None, schema=None):
        options = grouped_options(self.config)
        if options["correlation_mode"] != "grouped":
            if feature_ids is not None:
                raise ValueError("feature_ids_require_grouped_correlation_mode")
            return X, None
        unsupported = []
        for name in ("typed_input_enabled", "enable_ratio_features", "enable_face_domain_projection", "auto_router_enabled"):
            if getattr(self.config, name, False):
                unsupported.append(name)
        if schema is not None:
            unsupported.append("typed_schema")
        if self.config.multiomics_adapter != "none":
            unsupported.append("multiomics_adapter")
        if self.config.meta_learning_selector_mode != "none":
            unsupported.append("meta_learning_selector")
        if self._nested_pairing_mode() != "raw_cv":
            unsupported.append("nested_pairing")
        if self._classification_cfg().native_categorical_stage2_enabled:
            unsupported.append("native_stage2")
        if self._df_stage_position() != "after_fs" and self.config.folding_method != "none":
            unsupported.append("pre_selector_folding")
        # Requested inactive methods must reach their existing empty guards.
        # Public DFFSConfig overrides nested selector-method activation fields;
        # active/static-sidecar remapping remains outside the grouped contract.
        if unsupported:
            raise ValueError("grouped_unsupported_composition:" + ",".join(unsupported))
        frame = validate_grouped_input(X, feature_ids)
        ids = tuple(frame.columns)
        if not set(options["correlation_protected_feature_ids"]).issubset(ids):
            raise ValueError("grouped_unknown_protected_feature_ids")
        return frame, ids

    @staticmethod
    def _take_input_rows(X: Any, indices: Sequence[int]) -> Any:
        """Slice rows without converting DataFrames into column selection."""

        positions = np.asarray(indices, dtype=int).ravel()
        if hasattr(X, "iloc"):
            return X.iloc[positions].copy()
        if is_sparse_input(X):
            return X[positions]
        return np.asarray(X)[positions]

    def _typed_frontend_requested(
        self,
        X: Any,
        *,
        schema: DatasetSchema | None,
    ) -> bool:
        """An explicit schema is itself an opt-in request for the new boundary."""

        return bool(
            schema is not None
            or bool(getattr(self.config, "typed_input_enabled", False))
            and is_typed_input(X)
        )

    def _prepare_typed_train_test_inputs(
        self,
        *,
        X_train: Any,
        X_test: Any,
        schema: DatasetSchema | None,
    ) -> tuple[np.ndarray, np.ndarray, FoldLocalPreprocessor | None, Dict[str, Any]]:
        """Fit typed state on train and adapt the legacy numeric core safely."""

        typed_requested = self._typed_frontend_requested(X_train, schema=schema)
        if not typed_requested:
            return (
                np.asarray(X_train, dtype=float),
                np.asarray(X_test, dtype=float),
                None,
                {},
            )

        source_schema = infer_dataset_schema(X_train, schema=schema)
        source_schema.validate_input(X_test)
        preprocessor = FoldLocalPreprocessor(
            text_encoding=str(
                getattr(self.config, "typed_text_encoding", "tfidf_hash")
                or "tfidf_hash"
            ),
            text_hash_buckets=int(
                getattr(self.config, "typed_text_hash_buckets", 16) or 16
            ),
        )
        train_typed = preprocessor.fit_transform_with_schema(
            X_train,
            schema=source_schema,
            output_mode="numeric",
        )
        test_typed = preprocessor.transform_with_schema(
            X_test,
            schema=source_schema,
            output_mode="numeric",
        )
        raw_is_sparse = bool(is_sparse_input(X_train))
        adapter = "numeric"
        if raw_is_sparse:
            adapter = "bounded_dense"
            train_arr = guarded_sparse_to_dense(
                train_typed.X,
                max_elements=int(
                    getattr(self.config, "typed_sparse_dense_max_elements", 0)
                    or 0
                ),
                callsite="pipeline_train",
            ).astype(float, copy=False)
            test_arr = guarded_sparse_to_dense(
                test_typed.X,
                max_elements=int(
                    getattr(self.config, "typed_sparse_dense_max_elements", 0)
                    or 0
                ),
                callsite="pipeline_test",
            ).astype(float, copy=False)
        else:
            train_arr = np.asarray(train_typed.X, dtype=float)
            test_arr = np.asarray(test_typed.X, dtype=float)

        context: Dict[str, Any] = {
            "enabled": True,
            "adapter": adapter,
            "source_schema": source_schema.to_record(),
            "model_input_schema": train_typed.schema.to_record(),
            "source_schema_fingerprint": source_schema.fingerprint,
            "model_input_schema_fingerprint": train_typed.schema.fingerprint,
            "preprocessor": {
                "class": "FoldLocalPreprocessor",
                "cloneable": True,
                "fit_rows": int(preprocessor.fit_row_count_),
                "input_has_missing_train": bool(preprocessor.input_has_missing_),
                "text_encoding": str(preprocessor.text_encoding),
                "text_hash_buckets": int(preprocessor.text_hash_buckets),
                "native_categorical_route": {
                    "available": False,
                    "status": "disabled_by_config",
                    "reason": "native_categorical_stage2_disabled",
                    "pipeline_route": "numeric_adapter_for_feature_selection",
                },
                "sparse": {
                    "input_is_sparse": raw_is_sparse,
                    "preserved_by_preprocessor": raw_is_sparse,
                    "numeric_core_bridge": adapter,
                    "max_dense_elements": int(
                        getattr(self.config, "typed_sparse_dense_max_elements", 0)
                        or 0
                    ),
                },
            },
        }
        return train_arr, test_arr, preprocessor, context

    def _prepare_native_categorical_stage2_context(
        self,
        *,
        typed_requested: bool,
        preprocessor: FoldLocalPreprocessor | None,
        X_train: Any,
        X_test: Any,
        source_schema: DatasetSchema | None,
        fit_resampling_context: FitResamplingContext,
        sample_weight_requested: bool,
    ) -> _NativeCategoricalStage2Context | None:
        """Admit the explicit singleton native route before any candidate CV.

        This is intentionally a narrow capability boundary.  It fails before
        numeric fallback whenever the request would need a mixed candidate,
        replay, transformation, resampling, calibration, or weighting contract
        that this v1 adapter does not own.
        """

        cls_cfg = self._classification_cfg()
        if not bool(getattr(cls_cfg, "native_categorical_stage2_enabled", False)):
            return None
        requested_name = str(
            getattr(cls_cfg, "native_categorical_stage2_estimator", "") or ""
        ).strip()
        if not requested_name:
            raise TypedInputCapabilityError(
                "native_stage2_estimator_required",
                "Native categorical Stage-2 routing requires an explicit CatBoost or LightGBM estimator.",
            )
        if not typed_requested or preprocessor is None or source_schema is None:
            raise TypedInputCapabilityError(
                "native_stage2_typed_input_required",
                "Native categorical Stage-2 routing requires the opt-in typed DataFrame boundary.",
                diagnostics={"typed_requested": bool(typed_requested)},
            )
        if bool(is_sparse_input(X_train)) or bool(is_sparse_input(X_test)):
            raise TypedInputCapabilityError(
                "native_stage2_sparse_unavailable",
                "Native categorical Stage-2 routing does not support sparse input.",
            )
        if not any(
            feature.role is FeatureRole.CATEGORICAL
            for feature in source_schema.features
        ):
            raise TypedInputCapabilityError(
                "native_stage2_categorical_input_required",
                "Native categorical Stage-2 routing requires at least one categorical source feature.",
                diagnostics={"source_schema_fingerprint": source_schema.fingerprint},
            )

        unsupported: list[str] = []
        if str(getattr(cls_cfg, "backend", "sklearn") or "sklearn").strip().lower() != "sklearn":
            unsupported.append("classification_backend_not_sklearn")
        if str(getattr(cls_cfg, "selection_mode", "legacy") or "legacy").strip().lower() != "legacy":
            unsupported.append("classification_selection_mode_not_legacy")
        if bool(getattr(self.config, "enable_maqc_pairing", False)):
            unsupported.append("maqc_pairing")
        if bool(sample_weight_requested):
            unsupported.append("sample_weights")
        if str(fit_resampling_context.policy.kind) != "iid":
            unsupported.append("structured_resampling")
        if bool(getattr(self.config, "enable_ratio_features", False)):
            unsupported.append("stage1_ratio_features")
        if bool(getattr(cls_cfg, "stage2_ratio_augmentation_enabled", False)):
            unsupported.append("stage2_ratio_features")
        if bool(getattr(self.config, "apply_cdf_transform", False)):
            unsupported.append("distribution_transform")
        if str(getattr(self.config, "df_stage_position", "after_fs") or "after_fs").strip().lower() != "after_fs":
            unsupported.append("distribution_stage_position")
        if str(getattr(self.config, "folding_method", "none") or "none").strip().lower() != "none":
            unsupported.append("folding")
        if str(getattr(self.config, "batch_correction", "none") or "none").strip().lower() != "none":
            unsupported.append("batch_correction")
        if str(getattr(self.config, "multiomics_adapter", "none") or "none").strip().lower() != "none":
            unsupported.append("multiomics_adapter")
        if bool(getattr(self.config, "enable_face_domain_projection", False)):
            unsupported.append("face_projection")
        if bool(getattr(self.config, "calibration_reporting_enabled", False)):
            unsupported.append("calibration_reporting")
        if bool(getattr(cls_cfg, "posthoc_calibration_enabled", False)):
            unsupported.append("posthoc_calibration")
        if bool(getattr(cls_cfg, "conformal_enabled", False)):
            unsupported.append("conformal")
        if bool(getattr(cls_cfg, "use_hybrid_score", False)):
            unsupported.append("hybrid_classifier_score")
        if bool(getattr(self.config, "tier_lockout_enabled", False)):
            unsupported.append("tier_lockout")
        if bool(getattr(self.config, "tier_routing_enabled", False)):
            unsupported.append("tier_routing")
        if bool(getattr(self.config, "regime_gating_enabled", False)):
            unsupported.append("regime_gating")
        if str(getattr(self.config, "meta_learning_selector_mode", "none") or "none").strip().lower() != "none":
            unsupported.append("meta_learning_selector")
        if bool(getattr(self.config, "auto_router_enabled", False)):
            unsupported.append("auto_router")
        if unsupported:
            raise TypedInputCapabilityError(
                "native_stage2_unsupported_composition",
                "Native categorical Stage-2 routing rejects unsupported pipeline composition before fitting.",
                diagnostics={
                    "unsupported": sorted(set(unsupported)),
                    "requested_estimator": requested_name,
                },
            )

        try:
            requested_spec = DEFAULT_CLASSIFIER_REGISTRY.get(requested_name)
        except Exception as exc:
            raise TypedInputCapabilityError(
                "native_stage2_classifier_unknown",
                "Native categorical Stage-2 routing requires a registered CatBoost or LightGBM classifier.",
                diagnostics={"requested_estimator": requested_name},
            ) from exc
        canonical_name = str(requested_spec.name)
        candidate_names = tuple(self._resolved_model_candidates())
        canonical_candidates: list[str] = []
        for candidate_name in candidate_names:
            try:
                canonical_candidates.append(
                    str(DEFAULT_CLASSIFIER_REGISTRY.get(str(candidate_name)).name)
                )
            except Exception as exc:
                raise TypedInputCapabilityError(
                    "native_stage2_candidate_unknown",
                    "Native categorical Stage-2 routing refuses an unknown configured classifier candidate.",
                    diagnostics={"candidate_name": str(candidate_name)},
                ) from exc
        if len(candidate_names) != 1 or canonical_candidates != [canonical_name]:
            raise TypedInputCapabilityError(
                "native_stage2_mixed_candidates",
                "Native categorical Stage-2 routing requires one configured candidate matching the explicit estimator.",
                diagnostics={
                    "requested_estimator": requested_name,
                    "requested_canonical_name": canonical_name,
                    "configured_candidates": list(candidate_names),
                    "configured_canonical_candidates": canonical_candidates,
                },
            )
        try:
            adapter = resolve_native_categorical_stage2_adapter(canonical_name)
        except NativeCategoricalStage2Error as exc:
            raise TypedInputCapabilityError(
                exc.code,
                str(exc),
                diagnostics=dict(exc.diagnostics),
            ) from exc
        capability_overrides = ClassifierCapabilityOverrides(
            categorical_input=SupportLevel.SUPPORTED
        )
        resolved = resolve_classifier_capabilities(
            canonical_name,
            runtime=ClassifierRuntimeFacts(input_has_categorical=True),
            dependency_facts=adapter.dependency_facts,
            overrides=capability_overrides,
        )
        if not resolved.is_available:
            raise TypedInputCapabilityError(
                "native_stage2_classifier_unavailable",
                "The explicit native categorical Stage-2 classifier is not concretely admitted.",
                diagnostics={
                    "canonical_name": canonical_name,
                    "availability": resolved.availability.value,
                    "availability_reasons": list(resolved.availability_reasons),
                },
            )
        try:
            train_transformed = preprocessor.transform_for_classifier(
                X_train,
                classifier_name=canonical_name,
                dependency_facts=adapter.dependency_facts,
                capability_overrides=capability_overrides,
            )
            test_transformed = preprocessor.transform_for_classifier(
                X_test,
                classifier_name=canonical_name,
                dependency_facts=adapter.dependency_facts,
                capability_overrides=capability_overrides,
            )
            bridge = preprocessor.native_stage2_bridge()
        except TypedInputCapabilityError:
            raise
        except Exception as exc:
            raise TypedInputCapabilityError(
                "native_stage2_adapter_preparation_failed",
                "Native categorical Stage-2 routing could not prepare its validated DataFrame context.",
                diagnostics={"error_type": type(exc).__name__},
            ) from exc
        if train_transformed.output_mode != "native_categorical" or test_transformed.output_mode != "native_categorical":
            raise TypedInputCapabilityError(
                "native_stage2_adapter_view_unavailable",
                "The admitted native categorical classifier did not receive a native categorical view.",
                diagnostics={
                    "train_output_mode": train_transformed.output_mode,
                    "test_output_mode": test_transformed.output_mode,
                },
            )
        resolved_record = {
            "canonical_name": resolved.canonical_name,
            "availability": resolved.availability.value,
            "availability_reasons": list(resolved.availability_reasons),
            "dependency_status": resolved.dependency_status.value,
            "categorical_input": resolved.categorical_input.value,
            "adapter_identity": adapter.adapter_identity,
        }
        return _NativeCategoricalStage2Context(
            preprocessor=preprocessor,
            bridge=bridge,
            train_transformed=train_transformed,
            test_transformed=test_transformed,
            raw_train=X_train,
            source_schema=source_schema,
            adapter=adapter,
            classifier_name=canonical_name,
            resolved_capabilities=resolved_record,
        )

    def _full_family_ebh(self, X, y, fit_context, batch_labels):
        alpha = getattr(self.config, "screening_ebh_alpha", None)
        if alpha is None:
            return None
        from tabnetics.feature_selection.evalues import full_family_discoveries

        return full_family_discoveries(X, y, alpha=alpha, context=fit_context, batch_labels=batch_labels)

    def _apply_multiomics_adapter_train_test(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        *,
        seed: int,
        batch_labels_train: Optional[np.ndarray] = None,
        batch_labels_test: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        del seed  # Adapter behavior is deterministic for a fixed train/test split.
        return apply_multiomics_adapter_train_test(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            adapter_mode=str(getattr(self.config, "multiomics_adapter", "none") or "none"),
            integrator=str(getattr(self.config, "multiomics_integrator", "mb_plsda") or "mb_plsda"),
            n_components=int(getattr(self.config, "multiomics_n_components", 2) or 2),
            feature_blocks=getattr(self.config, "multiomics_feature_blocks", None),
            batch_labels_train=batch_labels_train,
            batch_labels_test=batch_labels_test,
        )

    def _maybe_apply_face_domain_projection(
        self,
        X_train_imp: np.ndarray,
        y_train: np.ndarray,
        X_test_imp: np.ndarray,
        dataset_name: str,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        context = resolve_dataset_catalog_context(dataset_name)
        result = apply_face_domain_projection(
            X_train_imp=X_train_imp,
            y_train=y_train,
            X_test_imp=X_test_imp,
            enabled=bool(getattr(self.config, "enable_face_domain_projection", False)),
            dataset_name=str(dataset_name),
            dataset_context=context,
            seed=seed,
        )
        self._last_face_projection_state = {
            "pca_model": result.state.pca_model,
            "lda_model": result.state.lda_model,
            "dataset_name": str(result.state.dataset_name),
            "seed": int(result.state.seed),
        }
        return result.X_train, result.X_test, result.meta
