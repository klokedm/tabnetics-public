"""Resolve holdout, subsampling and classifier fold assignments."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResamplingPolicy,
    ResolvedSplitPlan,
    SplitAssignment,
    coerce_sample_weights,
    ensure_fit_resampling_context,
    resolve_assignment,
    resolve_cv,
    resolve_holdout,
)


class SplitPreparation:
    """Resolve holdout, subsampling and classifier fold assignments."""

    def _prepare_pre_split_resampling(
        self,
        *,
        y_train: np.ndarray,
        y_test: np.ndarray,
        split_indices_train: Optional[Sequence[int]],
        split_indices_test: Optional[Sequence[int]],
        batch_labels_train: Optional[np.ndarray],
        batch_labels_test: Optional[np.ndarray],
        sample_weight_train: Optional[Sequence[float]] = None,
        sample_weight_test: Optional[Sequence[float]] = None,
        resampling_context: Optional[FitResamplingContext],
        resolved_outer_split: Optional[ResolvedSplitPlan],
    ) -> Tuple[
        FitResamplingContext,
        FitResamplingContext,
        ResolvedSplitPlan,
        Tuple[int, ...],
        Tuple[int, ...],
    ]:
        """Validate an explicit split and derive its aligned fit-row context."""

        n_train = int(np.asarray(y_train).ravel().size)
        n_test = int(np.asarray(y_test).ravel().size)
        n_observed = n_train + n_test
        provided_train_weights = coerce_sample_weights(
            sample_weight_train,
            n_rows=n_train,
            field_name="sample_weight_train",
        )
        provided_test_weights = coerce_sample_weights(
            sample_weight_test,
            n_rows=n_test,
            field_name="sample_weight_test",
        )
        if bool(provided_train_weights) != bool(provided_test_weights):
            raise ResamplingContractError(
                "sample_weight_train and sample_weight_test must be supplied together.",
                code="partial_sample_weights",
                diagnostics={"n_train": n_train, "n_test": n_test},
            )
        provided_train = (
            None
            if split_indices_train is None
            else tuple(
                int(value)
                for value in np.asarray(split_indices_train, dtype=int).ravel().tolist()
            )
        )
        provided_test = (
            None
            if split_indices_test is None
            else tuple(
                int(value)
                for value in np.asarray(split_indices_test, dtype=int).ravel().tolist()
            )
        )
        if (provided_train is None) != (provided_test is None):
            raise ResamplingContractError(
                "split_indices_train and split_indices_test must be supplied together.",
                code="partial_split_indices",
                diagnostics={"n_train": n_train, "n_test": n_test},
            )
        if provided_train is not None and len(provided_train) != n_train:
            raise ResamplingContractError(
                "split_indices_train length does not match X_train/y_train.",
                code="split_partition_length_mismatch",
                diagnostics={
                    "partition": "train",
                    "expected_rows": n_train,
                    "observed_rows": len(provided_train),
                },
            )
        if provided_test is not None and len(provided_test) != n_test:
            raise ResamplingContractError(
                "split_indices_test length does not match X_test/y_test.",
                code="split_partition_length_mismatch",
                diagnostics={
                    "partition": "test",
                    "expected_rows": n_test,
                    "observed_rows": len(provided_test),
                },
            )

        if resampling_context is None:
            if resolved_outer_split is not None:
                raise ResamplingContractError(
                    "resolved_outer_split requires its full-row resampling_context.",
                    code="resolved_split_context_missing",
                    diagnostics={"purpose": resolved_outer_split.purpose},
                )
            public_train = (
                tuple(range(n_train))
                if provided_train is None
                else provided_train
            )
            public_test = (
                tuple(range(n_train, n_observed))
                if provided_test is None
                else provided_test
            )
            row_ids = (*public_train, *public_test)
            batch_ids: tuple[Any, ...] = tuple()
            if batch_labels_train is not None or batch_labels_test is not None:
                train_batch = (
                    (None,) * n_train
                    if batch_labels_train is None
                    else tuple(batch_labels_train.tolist())
                )
                test_batch = (
                    (None,) * n_test
                    if batch_labels_test is None
                    else tuple(batch_labels_test.tolist())
                )
                batch_ids = (*train_batch, *test_batch)
            full_context = FitResamplingContext(
                n_rows=n_observed,
                row_ids=row_ids,
                batch_ids=batch_ids,
                sample_weights=(
                    (*provided_train_weights, *provided_test_weights)
                    if provided_train_weights
                    else tuple()
                ),
                policy=ResamplingPolicy(kind="iid"),
            )
            assignment = SplitAssignment(
                scope="outer",
                split_id="pre-split",
                train_indices=tuple(range(n_train)),
                test_indices=tuple(range(n_train, n_observed)),
                source="caller_pre_split",
                parent_context_fingerprint=full_context.base_fingerprint,
            )
            full_y = tuple(np.asarray(y_train).ravel().tolist()) + tuple(
                np.asarray(y_test).ravel().tolist()
            )
            outer_plan = resolve_assignment(
                full_context,
                assignment,
                y=full_y,
                purpose="outer",
            )
            train_idx_out = public_train
            test_idx_out = public_test
        else:
            if not isinstance(resampling_context, FitResamplingContext):
                raise ResamplingContractError(
                    "resampling_context must be a FitResamplingContext.",
                    code="invalid_resampling_context",
                    diagnostics={
                        "context_type": (
                            f"{type(resampling_context).__module__}."
                            f"{type(resampling_context).__qualname__}"
                        )
                    },
                )
            full_context = resampling_context
            if provided_train_weights:
                if not full_context.sample_weights:
                    raise ResamplingContractError(
                        "Explicit sample weights require aligned "
                        "resampling_context.sample_weights.",
                        code="sample_weight_context_missing",
                        diagnostics={"context_rows": full_context.n_rows},
                    )
            if resolved_outer_split is not None:
                outer_plan = resolved_outer_split
                if outer_plan.context_fingerprint != full_context.fingerprint:
                    raise ResamplingContractError(
                        "resolved_outer_split belongs to a different row context.",
                        code="resolved_split_context_mismatch",
                        diagnostics={
                            "expected_context_fingerprint": full_context.fingerprint,
                            "observed_context_fingerprint": outer_plan.context_fingerprint,
                        },
                    )
                assignment = outer_plan.primary.assignment
            else:
                if provided_train is None or provided_test is None:
                    raise ResamplingContractError(
                        "A full-row resampling_context requires explicit split indices or a resolved split plan.",
                        code="pre_split_assignment_missing",
                        diagnostics={
                            "context_rows": full_context.n_rows,
                            "n_train": n_train,
                            "n_test": n_test,
                        },
                    )
                assignment = SplitAssignment(
                    scope="outer",
                    split_id="pre-split",
                    train_indices=provided_train,
                    test_indices=provided_test,
                    source="caller_pre_split",
                    allow_unassigned=(
                        len(set(provided_train).union(provided_test))
                        < full_context.n_rows
                    ),
                    parent_context_fingerprint=full_context.base_fingerprint,
                )
                full_y: Optional[tuple[Any, ...]] = None
                if len(set(provided_train).union(provided_test)) == full_context.n_rows:
                    staged: list[Any] = [None] * full_context.n_rows
                    for position, value in zip(
                        provided_train,
                        np.asarray(y_train).ravel().tolist(),
                    ):
                        staged[position] = value
                    for position, value in zip(
                        provided_test,
                        np.asarray(y_test).ravel().tolist(),
                    ):
                        staged[position] = value
                    full_y = tuple(staged)
                outer_plan = resolve_assignment(
                    full_context,
                    assignment,
                    y=full_y,
                    purpose="outer",
                )
            if len(assignment.train_indices) != n_train or len(assignment.test_indices) != n_test:
                raise ResamplingContractError(
                    "Resolved split partition sizes do not match the provided arrays.",
                    code="split_partition_length_mismatch",
                    diagnostics={
                        "resolved_train_rows": len(assignment.train_indices),
                        "provided_train_rows": n_train,
                        "resolved_test_rows": len(assignment.test_indices),
                        "provided_test_rows": n_test,
                    },
                )
            if provided_train is not None and provided_train != assignment.train_indices:
                raise ResamplingContractError(
                    "split_indices_train does not match resolved_outer_split.",
                    code="resolved_split_indices_mismatch",
                    diagnostics={"partition": "train"},
                )
            if provided_test is not None and provided_test != assignment.test_indices:
                raise ResamplingContractError(
                    "split_indices_test does not match resolved_outer_split.",
                    code="resolved_split_indices_mismatch",
                    diagnostics={"partition": "test"},
                )
            train_idx_out = assignment.train_indices
            test_idx_out = assignment.test_indices

        if provided_train_weights:
            expected_train_weights = tuple(
                full_context.sample_weights[index]
                for index in outer_plan.primary.train_indices
            )
            expected_test_weights = tuple(
                full_context.sample_weights[index]
                for index in outer_plan.primary.test_indices
            )
            if tuple(provided_train_weights) != expected_train_weights:
                raise ResamplingContractError(
                    "sample_weight_train is not aligned with the resolved split context.",
                    code="sample_weight_context_mismatch",
                    diagnostics={"partition": "train", "n_rows": n_train},
                )
            if tuple(provided_test_weights) != expected_test_weights:
                raise ResamplingContractError(
                    "sample_weight_test is not aligned with the resolved split context.",
                    code="sample_weight_context_mismatch",
                    diagnostics={"partition": "test", "n_rows": n_test},
                )

        fit_context = full_context.take(
            outer_plan.primary.train_indices,
            parent_split_fingerprint=outer_plan.primary.fingerprint,
        )
        return (
            full_context,
            fit_context,
            outer_plan,
            tuple(train_idx_out),
            tuple(test_idx_out),
        )

    def _outer_split_request(self, n_total: int) -> Tuple[float, Optional[int]]:
        """Return the legacy test ratio and optional absolute training cap."""

        forced_train_n: Optional[int] = None
        if (
            self.config.max_train_samples is not None
            and self.config.max_train_samples > 0
            and int(n_total) >= 4
        ):
            train_n = int(max(2, int(self.config.max_train_samples)))
            min_test_n = int(max(2, np.ceil(0.20 * float(n_total))))
            train_n = int(min(train_n, int(n_total) - min_test_n))
            forced_train_n = int(train_n)
        test_size = float(max(0.05, min(0.95, float(self.config.test_size))))
        return test_size, forced_train_n

    def _resolve_outer_split_plan(
        self,
        y: np.ndarray,
        *,
        seed: int,
        resampling_context: FitResamplingContext,
        supplied_split_id: Optional[str] = None,
    ) -> ResolvedSplitPlan:
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            y_arr = y_arr.ravel()
        context = ensure_fit_resampling_context(
            resampling_context,
            n_rows=int(y_arr.shape[0]),
        )
        test_size, forced_train_n = self._outer_split_request(int(y_arr.shape[0]))
        return resolve_holdout(
            context,
            y_arr,
            seed=int(seed),
            test_size=float(test_size),
            train_size=forced_train_n,
            purpose="outer",
            supplied_split_id=supplied_split_id,
        )

    def _resolve_inner_split_plan(
        self,
        context: FitResamplingContext,
        y: Sequence[Any],
        *,
        purpose: str,
        n_splits: int,
        n_repeats: int,
        seed: int,
        stratified: bool,
        shuffle: bool = True,
    ) -> ResolvedSplitPlan:
        plan = resolve_cv(
            context,
            y,
            n_splits=int(n_splits),
            seed=int(seed),
            purpose=str(purpose),
            n_repeats=int(n_repeats),
            stratified=bool(stratified),
            shuffle=bool(shuffle),
        )
        trace = getattr(self, "_active_resampling_plans", None)
        if isinstance(trace, dict):
            trace[str(purpose)] = plan.to_metadata()
        return plan

    def _split_indices(
        self,
        idx_all: np.ndarray,
        y: np.ndarray,
        seed: int,
        resampling_context: Optional[FitResamplingContext] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compatibility wrapper around the authoritative outer resolver."""

        index_values = np.asarray(idx_all, dtype=int).ravel()
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            y_arr = y_arr.ravel()
        if int(index_values.size) != int(y_arr.size):
            raise ValueError(
                f"idx_all has {index_values.size} rows but y has {y_arr.size}."
            )
        context = ensure_fit_resampling_context(
            resampling_context,
            n_rows=int(y_arr.size),
        )
        plan = self._resolve_outer_split_plan(
            y_arr,
            seed=int(seed),
            resampling_context=context,
        )
        train_positions = np.asarray(plan.primary.train_indices, dtype=int)
        test_positions = np.asarray(plan.primary.test_indices, dtype=int)
        return (
            np.asarray(index_values[train_positions], dtype=int),
            np.asarray(index_values[test_positions], dtype=int),
        )


def sample_fs_indices(
    y_train: np.ndarray,
    fs_fraction: float,
    seed: int,
    use_balanced: bool = True,
    min_per_class: int = 2,
    *,
    splitter_type,
) -> np.ndarray:
    y_arr = np.asarray(y_train)
    fs_fraction = float(max(0.05, min(1.0, fs_fraction)))
    n = int(y_arr.shape[0])
    if fs_fraction >= 0.999:
        return np.arange(n, dtype=int)

    n_fs = int(max(2, round(fs_fraction * n)))
    classes, counts = np.unique(y_arr, return_counts=True)
    rng = np.random.default_rng(seed)

    if use_balanced and len(classes) >= 2:
        # Guarantee at least one per class if possible, or up to min_per_class
        min_per_class = int(max(1, min_per_class))

        # Pass 1: Ensure absolute minimum coverage (1 per class)
        chosen: List[int] = []
        pool_indices: List[int] = []

        # Group indices by class
        class_indices: Dict[int, List[int]] = {}
        for cls in classes:
            cls_idx = np.where(y_arr == cls)[0]
            cls_idx = np.asarray(cls_idx, dtype=int)
            rng.shuffle(cls_idx)
            class_indices[cls] = cls_idx.tolist()

        # Take 1 from each class first (Hard Constraint)
        for cls in classes:
            indices = class_indices[cls]
            if indices:
                chosen.append(indices.pop(0))

        # Pass 2: Satisfy min_per_class (if > 1)
        if min_per_class > 1:
            for cls in classes:
                indices = class_indices[cls]
                current_count = 1  # We already took 1
                while current_count < min_per_class and indices and len(chosen) < n_fs:
                    chosen.append(indices.pop(0))
                    current_count += 1

        # Pass 3: Fill remaining quota with stratified probability (proportional to remaining size)
        # Collect all remaining available indices
        for cls in classes:
            pool_indices.extend(class_indices[cls])

        remaining_slots = int(max(0, n_fs - len(chosen)))
        if remaining_slots > 0 and pool_indices:
            rng.shuffle(pool_indices) # Shuffle the remaining pool for random fill
            chosen.extend(pool_indices[:remaining_slots])

        if len(chosen) >= 2:
            return np.asarray(sorted(set(chosen)), dtype=int)

    if len(classes) >= 2 and counts.min() >= 2:
        splitter = splitter_type(n_splits=1, train_size=fs_fraction, random_state=seed)
        try:
            idx, _ = next(splitter.split(np.zeros((n, 1)), y_arr))
            return np.asarray(idx, dtype=int)
        except ValueError:
            pass

    idx = rng.choice(np.arange(n), size=n_fs, replace=False)
    return np.asarray(idx, dtype=int)
