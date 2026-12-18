"""Pipeline-to-selector integration for fold-local structured row identities."""

import numpy as np
import pytest

from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.candidate_preparation import FoldCandidateContractError
from tabnetics.feature_selection.config import FeatureSelectorConfig, MNPOConfig
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.pipeline import FitResamplingContext, ResamplingPolicy, SplitAssignment
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline
from tabnetics.pipeline.resampling import ResamplingContractError
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, raw_fold_provider_scope


class _SelectionComplete(Exception):
    """Stop after real selector aggregation; Stage-2 is outside this contract."""


def _pipeline(**overrides):
    values = dict(
        fs_oracle_fit_mode="fold_local",
        selection_strategy="mnpo_portfolio",
        enabled_methods=("anova_f",),
        fs_fraction=1.0,
        fs_inner_cv_splits=2,
        fs_inner_cv_repeats=1,
        n_final_features=2,
        use_rank_prefilter=False,
        apply_cdf_transform=False,
        folding_method="none",
        screening_enabled=False,
        use_stability_oracle=False,
        use_complexity_oracle=False,
        use_robust_oracle=False,
        use_diversity_oracle=False,
    )
    values.update(overrides)
    pipeline = DistributionFeatureSelectionPipeline(DFFSConfig(**values))
    pipeline._active_resampling_plans = {}
    return pipeline


def _run_selector_stage(pipeline, X, y, *, raw_provider=True):
    provider = None
    if raw_provider:
        context = pipeline._active_fs_resampling_context
        provider = RawNumericFitScope(pipeline.config, X, y, seed=17,
            context=context, feature_names=tuple(f"f{i}" for i in range(X.shape[1])),
            dataset_name="").bind(np.arange(len(y)))
    with raw_fold_provider_scope(pipeline, provider):
        return pipeline._evaluate_selector_candidate(
            X_fs=X, y_fs=y, X_train_full=X, X_test_full=X[:4],
            y_train_full=y, seed=17, enabled_methods=("anova_f",),
            candidate_name="structured-contract",
            selector_feature_ids=(provider.scope.feature_names
                if provider is not None and provider.scope.grouped else None),
        )


def _method_cv_probe(monkeypatch, *, reorder_nested=False, root_size=None):
    calls = []

    def methods(selector, X, y, n_target, **kwargs):
        # This invokes the real method-CV adapter, pipeline provider, and
        # resampling resolver, including within freshly cloned fold selectors.
        pairs = selector._get_cv_strategy(len(y), y, purpose="method_internal")
        calls.append((len(y), pairs))
        if reorder_nested and len(y) < root_size:
            positions = np.arange(len(y) - 1, -1, -1, dtype=int)
            selector._resampling_plan_provider(
                y=y[positions], source_row_indices=positions,
                purpose="method_reordered_probe", n_splits=2, n_repeats=1,
                stratified=True, shuffle=True,
            )
        scores = {index: float(X.shape[1] - index) for index in range(X.shape[1])}
        return {"anova_f": ({"selected_indices": np.array([0, 1]),
                              "scores": scores}, scores)}, {"anova_f": 0.0}

    monkeypatch.setattr(FeatureSelector, "_run_selection_methods", methods)
    monkeypatch.setattr(FeatureSelector, "_plot_feature_importance", lambda *args: None)
    return calls


def _capture_completed_selection(monkeypatch):
    completed = []
    original = FeatureSelector.fit_transform

    def fit(selector, *args, **kwargs):
        output = original(selector, *args, **kwargs)
        completed.append((selector, output))
        raise _SelectionComplete

    monkeypatch.setattr(FeatureSelector, "fit_transform", fit)
    return completed


@pytest.mark.parametrize("policy_kind", ["stratified_group", "blocked_temporal"])
@pytest.mark.parametrize("correlation_mode", ["legacy", "grouped"])
def test_pipeline_factory_preserves_child_group_time_and_ordered_source_rows(
    monkeypatch, policy_kind, correlation_mode,
):
    rng = np.random.default_rng(761)
    X_all = rng.normal(size=(128, 6))
    y_all = np.tile([0, 1], 64)
    policy = ResamplingPolicy(
        kind=policy_kind,
        enforced_boundaries=("groups",) if policy_kind == "stratified_group" else (),
    )
    root = FitResamplingContext(
        n_rows=128,
        row_ids=tuple(f"source-row-{index}" for index in range(128)),
        groups=tuple(index // 4 for index in range(128)),
        timestamps=tuple(index // 4 for index in range(128)),
        policy=policy,
    )
    # A noncontiguous, reordered selector input makes accidental identity reset
    # or applying child-local positions directly to the root detectable.
    positions = rng.permutation(np.arange(16, 112))
    context = root.take(positions)
    X, y = X_all[positions], y_all[positions]
    pipeline = _pipeline(fs_correlation_mode=correlation_mode)
    pipeline._active_fs_resampling_context = context
    calls = _method_cv_probe(monkeypatch, reorder_nested=True, root_size=len(y))
    completed = _capture_completed_selection(monkeypatch)
    resolved = []
    original_resolve = pipeline._resolve_inner_split_plan
    labels_by_id = dict(zip(root.row_ids, y_all))

    def resolve(request_context, labels, **request):
        assert request_context.policy == context.policy
        np.testing.assert_array_equal(labels, [labels_by_id[row] for row in request_context.row_ids])
        plan = original_resolve(request_context, labels, **request)
        resolved.append((request["purpose"], request_context, plan))
        for train, validation in plan.index_pairs():
            train_context = request_context.take(train)
            validation_context = request_context.take(validation)
            if policy_kind == "stratified_group":
                assert set(train_context.groups).isdisjoint(validation_context.groups)
            else:
                assert max(train_context.timestamps) < min(validation_context.timestamps)
        return plan

    monkeypatch.setattr(pipeline, "_resolve_inner_split_plan", resolve)
    with pytest.raises(_SelectionComplete):
        _run_selector_stage(pipeline, X, y)

    assert len(completed) == 1
    assert len(calls) >= 3  # full fit plus two distinct oracle-training folds
    outer_plans = [plan for purpose, ctx, plan in resolved
                   if purpose == "feature_selector_oracle_cv" and ctx.row_ids == context.row_ids]
    assert outer_plans
    expected_children = {context.take(train).row_ids
                         for train, _ in outer_plans[0].index_pairs()}
    actual_children = {ctx.row_ids for purpose, ctx, _ in resolved
                       if purpose == "method_internal" and ctx.n_rows < context.n_rows}
    assert actual_children == expected_children
    reordered = {ctx.row_ids for purpose, ctx, _ in resolved
                 if purpose == "method_reordered_probe"}
    assert reordered == {tuple(reversed(rows)) for rows in expected_children}
    for _, child, _ in resolved:
        assert set(child.row_ids).issubset(context.row_ids)
    selector, (_, result) = completed[0]
    assert selector.oracle_fit_mode == "fold_local"
    assert result.config["oracle_fit_mode"] == "fold_local"
    assert selector.mnpo_diagnostics_["fold_candidate_factory"]["library_fits"] == 2


@pytest.mark.parametrize("correlation_mode", ["legacy", "grouped"])
def test_pipeline_supplied_method_folds_cannot_fall_back_after_child_subsetting(monkeypatch, correlation_mode):
    n_rows = 32
    first, second = tuple(range(16)), tuple(range(16, 32))
    assignments = tuple(
        SplitAssignment(scope=scope, split_id=f"{scope}-{index}",
                        train_indices=train, test_indices=validation, source="caller")
        for scope in ("method_internal", "feature_selector_oracle_cv")
        for index, (train, validation) in enumerate(((first, second), (second, first)))
    )
    context = FitResamplingContext(
        n_rows=n_rows, row_ids=tuple(f"original-{i}" for i in range(n_rows)),
        policy=ResamplingPolicy(kind="supplied"),
    ).with_supplied_splits(assignments)
    X = np.random.default_rng(74).normal(size=(n_rows, 6))
    y = np.tile([0, 1], n_rows // 2)
    pipeline = _pipeline(fs_correlation_mode=correlation_mode)
    pipeline._active_fs_resampling_context = context
    calls = _method_cv_probe(monkeypatch)
    failures = []
    original_resolve = pipeline._resolve_inner_split_plan

    def resolve(child, labels, **request):
        try:
            return original_resolve(child, labels, **request)
        except ResamplingContractError:
            failures.append((child, request["purpose"]))
            raise

    monkeypatch.setattr(pipeline, "_resolve_inner_split_plan", resolve)
    with pytest.raises(ResamplingContractError, match="No supplied inner splits"):
        _run_selector_stage(pipeline, X, y)

    assert len(calls) == 1  # root method CV succeeds; child method CV must fail
    assert len(failures) == 1
    child, purpose = failures[0]
    assert purpose == "method_internal"
    assert child.policy.kind == "supplied"
    assert child.row_ids == context.take(first).row_ids
    assert child.supplied_splits == ()


def test_pipeline_supplied_child_folds_retain_published_row_order(monkeypatch):
    rng = np.random.default_rng(94)
    X_all = rng.normal(size=(64, 6))
    y_all = np.tile([0, 1], 32)
    # Published ordering is deliberately unrelated to sorted global row IDs.
    order = np.concatenate([np.arange(40, 56), np.arange(8, 24)])[::-1]
    first, second = tuple(order[:16]), tuple(order[16:])
    assignments = [
        SplitAssignment(scope="feature_selector_oracle_cv", split_id=f"oracle-{index}",
                        train_indices=train, test_indices=validation,
                        allow_unassigned=True, source="published" )
        for index, (train, validation) in enumerate(((first, second), (second, first)))
    ]
    for index, parent_rows in enumerate((first, second)):
        for repeat, (train, validation) in enumerate(
            ((parent_rows[:8], parent_rows[8:]), (parent_rows[8:], parent_rows[:8]))
        ):
            assignments.append(SplitAssignment(
                scope="method_internal", split_id=f"method-{index}-{repeat}",
                train_indices=train, test_indices=validation,
                allow_unassigned=True, source="published",
            ))
    root = FitResamplingContext(
        n_rows=64, row_ids=tuple(f"published-row-{i}" for i in range(64)),
        policy=ResamplingPolicy(kind="supplied"), supplied_splits=tuple(assignments),
    )
    context = root.take(order)
    pipeline = _pipeline()
    pipeline._active_fs_resampling_context = context
    _method_cv_probe(monkeypatch)
    completed = _capture_completed_selection(monkeypatch)
    original_resolve = pipeline._resolve_inner_split_plan
    child_folds = []

    def resolve(child, labels, **request):
        plan = original_resolve(child, labels, **request)
        if request["purpose"] == "method_internal" and child.n_rows < context.n_rows:
            child_folds.append((child, plan))
        return plan

    monkeypatch.setattr(pipeline, "_resolve_inner_split_plan", resolve)
    with pytest.raises(_SelectionComplete):
        _run_selector_stage(pipeline, X_all[order], y_all[order])

    assert len(completed) == 1
    assert len(child_folds) == 2
    for (child, plan), published_rows in zip(child_folds, (first, second)):
        assert child.row_ids == root.take(published_rows).row_ids
        assert child.policy.kind == "supplied"
        assert plan.index_pairs() == (
            (tuple(range(8)), tuple(range(8, 16))),
            (tuple(range(8, 16)), tuple(range(8))),
        )
        assert all(split.parent_context_fingerprint == child.base_fingerprint
                   for split in child.supplied_splits)


@pytest.mark.parametrize("override,reason", [
    ({"apply_cdf_transform": True, "df_stage_position": "before_fs"}, "prefitted_df_features"),
    ({"use_rank_prefilter": True}, "upstream_supervised_prefilter"),
    ({"folding_method": "rff"}, "upstream_folding"),
    ({"enable_face_domain_projection": True}, "upstream_face_projection"),
])
def test_pipeline_requires_factory_for_upstream_fitted_features(monkeypatch, override, reason):
    pipeline = _pipeline(**override)
    X = np.random.default_rng(78).normal(size=(24, 6))
    y = np.tile([0, 1], 12)

    def fit_forbidden(*args, **kwargs):
        raise AssertionError("unsupported upstream inputs reached selector fitting")

    monkeypatch.setattr(FeatureSelector, "fit_transform", fit_forbidden)
    with pytest.raises(FoldCandidateContractError, match=reason):
        _run_selector_stage(pipeline, X, y, raw_provider=False)


def test_pipeline_built_selector_rejects_provider_without_source_subset_contract():
    pipeline = _pipeline()
    selector = pipeline._build_feature_selector(seed=17, enabled_methods=("anova_f",))
    with pytest.raises(FoldCandidateContractError, match="provider_cannot_subset_rows"):
        FoldCandidateFactory(selector, np.ones((12, 4)), np.tile([0, 1], 6), 2,
                             resampling_plan_provider=lambda **request: (),
                             resampling_policy="stratified_group")


@pytest.mark.parametrize("mode", ["fixed_subset", "fold_local"])
def test_mode_propagates_from_typed_config_and_pipeline_builder(mode):
    typed = FeatureSelectorConfig(mnpo=MNPOConfig(oracle_fit_mode=mode))
    assert FeatureSelector.from_config(typed).oracle_fit_mode == mode
    for extra in ({}, {"fs_config": typed}):
        pipeline = _pipeline(fs_oracle_fit_mode=mode, **extra)
        selector = pipeline._build_feature_selector(seed=17, enabled_methods=("anova_f",))
        assert selector.oracle_fit_mode == mode


@pytest.mark.parametrize("mode", ["fixed_subset", "fold_local"])
def test_benchmark_cli_and_clone_preserve_oracle_fit_mode(mode):
    from tabnetics.benchmarks.runner import build_arg_parser, clone_config, _build_base_config
    from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS

    parser = build_arg_parser()
    assert parser.parse_args([]).fs_oracle_fit_mode == "fixed_subset"
    args = parser.parse_args(["--fs-oracle-fit-mode", mode])
    config = _build_base_config(args, BENCHMARK_DATASETS["synthetic_easy_dfshift"], seed=17)
    assert config.fs_oracle_fit_mode == mode
    assert clone_config(config).fs_oracle_fit_mode == mode
