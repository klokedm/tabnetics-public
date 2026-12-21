from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
import pickle

import numpy as np
import pytest

from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResamplingPolicy,
    SplitAssignment,
    materialize_scoring_plan,
    validate_scoring_plan,
)


def _case():
    context = FitResamplingContext(
        n_rows=12,
        row_ids=tuple(f"sample-{i}" for i in range(12)),
        patient_ids=tuple(f"patient-{i // 2}" for i in range(12)),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("patient_ids",)),
    )
    y = [0, 1] * 6
    pairs = tuple(
        (tuple(i for i in range(12) if i // 4 != fold), tuple(range(4 * fold, 4 * fold + 4)))
        for fold in range(3)
    )
    return context, y, pairs


def _bind(context, y, pairs, **kwargs):
    return materialize_scoring_plan(
        context, y=y, index_pairs=pairs,
        purpose=kwargs.pop("purpose", "copula_lcd_cv"),
        expected_n_splits=kwargs.pop("expected_n_splits", 3), **kwargs,
    )


def _consume(plan, context, y, purpose="copula_lcd_cv"):
    return validate_scoring_plan(plan, context=context, y=y, purpose=purpose)


def test_materializes_once_copies_inputs_and_reuses_exact_plan():
    context, y, pairs = _case()
    mutable = [(list(train), np.array(test)) for train, test in pairs]
    plan = _bind(context, y, iter(mutable))
    mutable[0][0][0] = 0
    mutable[0][1][0] = 11
    assert plan.index_pairs() == pairs
    assert _consume(plan, context, y) == plan
    assert _consume(plan, context, y).fingerprint == plan.fingerprint
    assert plan.to_metadata()["expected_n_splits"] == 3
    assert len(plan.to_metadata()["resolved_plan"]["splits"]) == 3
    with pytest.raises(FrozenInstanceError):
        plan.purpose = "changed"
    with pytest.raises(TypeError):
        plan.index_pairs()[0][0][0] = 1


@pytest.mark.parametrize("serializer", [pickle, "cloudpickle"])
def test_serialized_context_and_plan_revalidate(serializer):
    if serializer == "cloudpickle":
        serializer = pytest.importorskip("cloudpickle")
    context, y, pairs = _case()
    plan = _bind(context, y, pairs)
    copied_context, copied_plan = serializer.loads(serializer.dumps((context, plan)))
    assert _consume(copied_plan, copied_context, y).fingerprint == plan.fingerprint


@pytest.mark.parametrize("bad", [
    True, np.bool_(False), "4", 4.0, 4.5, float("nan"), float("inf"), Decimal(4),
])
def test_raw_indices_never_use_legacy_integer_coercion(bad):
    context, y, pairs = _case()
    changed = [(list(train), list(test)) for train, test in pairs]
    changed[0][0][0] = bad
    with pytest.raises(ResamplingContractError, match="integers without coercion"):
        _bind(context, y, changed)


@pytest.mark.parametrize("partition", [4, "4567891011", np.array(4), np.array([[4, 5, 6, 7, 8, 9, 10, 11]]), [[4, 5], [6, 7]]])
def test_partition_shape_rejected_without_flattening(partition):
    context, y, pairs = _case()
    with pytest.raises(ResamplingContractError):
        _bind(context, y, [(partition, pairs[0][1]), *pairs[1:]])


@pytest.mark.parametrize("bad_pair", [(), ((),), ((), (), ()), "ab", np.zeros((2, 4), dtype=int)])
def test_pair_structure_rejected(bad_pair):
    context, y, pairs = _case()
    with pytest.raises(ResamplingContractError):
        _bind(context, y, [bad_pair, *pairs[1:]])


@pytest.mark.parametrize(("train", "test", "code"), [
    ((), (0, 1, 2, 3), "empty_split_partition"),
    ((4, 4, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3), "duplicate_train_index"),
    ((4, 5, 6, 7, 8, 9, 10, 11), (0, 0, 2, 3), "duplicate_test_index"),
    ((-1, 5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3), "split_index_out_of_bounds"),
    ((12, 5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3), "split_index_out_of_bounds"),
    ((0, 5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3), "train_test_overlap"),
    ((5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3), "incomplete_split_coverage"),
    ((3, 5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 4), "identity_boundary_overlap"),
])
def test_authoritative_partition_and_identity_checks(train, test, code):
    context, y, pairs = _case()
    with pytest.raises(ResamplingContractError) as error:
        _bind(context, y, [((train), (test)), *pairs[1:]])
    assert error.value.code == code


def test_class_and_temporal_checks_are_not_reimplemented():
    context = FitResamplingContext(n_rows=4, policy=ResamplingPolicy(kind="stratified"))
    with pytest.raises(ResamplingContractError) as error:
        _bind(context, [0, 0, 1, 1], [((0, 1), (2, 3))] * 2, expected_n_splits=2)
    assert error.value.code == "split_class_support_missing"
    temporal = FitResamplingContext(
        n_rows=4, timestamps=(1, 2, 3, 4), policy=ResamplingPolicy(kind="blocked_temporal"),
    )
    with pytest.raises(ResamplingContractError) as error:
        _bind(temporal, [0, 1, 0, 1], [((2, 3), (0, 1))] * 2, expected_n_splits=2)
    assert error.value.code == "temporal_order_violation"


def test_missing_patient_identity_is_not_invented():
    with pytest.raises(ResamplingContractError) as error:
        FitResamplingContext(
            n_rows=4, patient_ids=("a", "a", None, None),
            policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)),
        )
    assert error.value.code == "missing_identity_value"


@pytest.mark.parametrize("count", [True, 3.0, "3", 0, 1, 2, 4])
def test_expected_count_is_strict_and_complete(count):
    context, y, pairs = _case()
    with pytest.raises(ResamplingContractError):
        _bind(context, y, pairs, expected_n_splits=count)


def test_expected_count_does_not_assert_once_per_repeat_coverage():
    context, y, pairs = _case()
    repeated = [pairs[0]] * 3
    plan = _bind(context, y, repeated)
    assert _consume(plan, context, y).index_pairs() == tuple(repeated)


@pytest.mark.parametrize("purpose", [None, 2, "", " copula_lcd_cv", "copula_lcd_cv "])
def test_materializer_requires_exact_nonempty_purpose(purpose):
    context, y, pairs = _case()
    with pytest.raises(ResamplingContractError):
        _bind(context, y, pairs, purpose=purpose)


@pytest.mark.parametrize("label", [None, np.nan, np.inf, -np.inf, Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_nonfinite_or_missing_labels_fail(label):
    context, y, pairs = _case()
    y[0] = label
    with pytest.raises(ResamplingContractError) as error:
        _bind(context, y, pairs)
    assert error.value.code == "scoring_label_nonfinite"


def test_label_shape_and_length_rejected():
    context, y, pairs = _case()
    for bad in (np.array(y).reshape(-1, 1), y[:-1], [[v] for v in y]):
        with pytest.raises(ResamplingContractError):
            _bind(context, bad, pairs)


def test_label_type_binding_precedes_array_coercion_and_allows_finite_decimal():
    context, _, pairs = _case()
    context = replace(context, policy=ResamplingPolicy())
    ys = [[v] * 12 for v in (True, 1, 1.0, "1", Decimal("1"))]
    plans = [_bind(context, y, pairs) for y in ys]
    assert len({p.labels_fingerprint for p in plans}) == len(ys)
    for plan, y in zip(plans, ys):
        assert _consume(plan, context, y).fingerprint == plan.fingerprint
    for y in ys[1:]:
        with pytest.raises(ResamplingContractError):
            _consume(plans[0], context, y)
    mixed = [True, 1, 1.0] * 4
    mixed_plan = _bind(context, mixed, pairs)
    with pytest.raises(ResamplingContractError):
        _consume(mixed_plan, context, np.asarray(mixed))


def test_continuous_targets_do_not_require_class_coverage_under_iid_policy():
    context, _, pairs = _case()
    context = replace(context, policy=ResamplingPolicy())
    y = np.linspace(0.1, 0.9, 12)
    assert _consume(_bind(context, y, pairs), context, y).expected_n_splits == 3


def test_consumer_rejects_foreign_rows_labels_purpose_and_same_count_reordering():
    context, y, pairs = _case()
    plan = _bind(context, y, pairs)
    foreign = replace(context, row_ids=tuple(f"foreign-{i}" for i in range(12)))
    reordered = context.take((1, 0, *range(2, 12)))
    changed_labels = [1, 0, *y[2:]]
    for ctx, labels, purpose in [
        (foreign, y, "copula_lcd_cv"), (reordered, y, "copula_lcd_cv"),
        (context, changed_labels, "copula_lcd_cv"), (context, y, "another_purpose"),
    ]:
        with pytest.raises(ResamplingContractError):
            _consume(plan, ctx, labels, purpose)


@pytest.mark.parametrize("mutation", [
    lambda p: replace(p, schema_version="unknown"),
    lambda p: replace(p, fingerprint="wrong"),
    lambda p: replace(p, context_fingerprint="wrong"),
    lambda p: replace(p, expected_n_splits=2),
    lambda p: replace(p, expected_n_splits=3.0),
    lambda p: replace(p, resolved_plan=replace(p.resolved_plan, fingerprint="wrong")),
    lambda p: replace(p, resolved_plan=replace(p.resolved_plan, splits=list(p.resolved_plan.splits))),
    lambda p: replace(p, resolved_plan=replace(p.resolved_plan, splits=p.resolved_plan.splits[::-1])),
    lambda p: replace(p, resolved_plan=replace(p.resolved_plan, splits=(
        replace(p.resolved_plan.splits[0], audit=replace(p.resolved_plan.splits[0].audit, ok=1)),
        *p.resolved_plan.splits[1:],
    ))),
    lambda p: replace(p, resolved_plan=replace(p.resolved_plan, splits=(
        replace(p.resolved_plan.splits[0], assignment=replace(p.resolved_plan.splits[0].assignment, source="foreign")),
        *p.resolved_plan.splits[1:],
    ))),
])
def test_direct_dataclass_replacement_cannot_bypass_consumer(mutation):
    context, y, pairs = _case()
    with pytest.raises(ResamplingContractError):
        _consume(mutation(_bind(context, y, pairs)), context, y)


def test_mutated_assignment_and_stale_context_digest_are_rechecked():
    context, y, pairs = _case()
    plan = _bind(context, y, pairs)
    object.__setattr__(plan.resolved_plan.splits[0].assignment, "train_indices", (0, 5, 6, 7, 8, 9, 10, 11))
    with pytest.raises(ResamplingContractError) as error:
        _consume(plan, context, y)
    assert error.value.code == "train_test_overlap"
    plan = _bind(context, y, pairs)
    object.__setattr__(context, "row_ids", tuple(reversed(context.row_ids)))
    with pytest.raises(ResamplingContractError) as error:
        _consume(plan, context, y)
    assert error.value.code == "scoring_context_content_mismatch"


def test_typed_policy_and_context_field_collisions_are_not_equal():
    context, y, pairs = _case()
    plan = _bind(context, y, pairs)
    changed_policy = replace(context.policy, require_full_coverage=1)
    changed_context = replace(context, policy=changed_policy)
    # The historical context serializer coerces this field to bool.
    assert changed_context.fingerprint == context.fingerprint
    with pytest.raises(ResamplingContractError):
        _consume(plan, changed_context, y)
    object.__setattr__(context, "n_rows", 12.0)
    with pytest.raises(ResamplingContractError) as error:
        _consume(plan, context, y)
    assert error.value.code == "scoring_context_content_mismatch"


def test_typed_supplied_context_assignment_is_bound_beyond_legacy_digest():
    context, y, pairs = _case()
    assignment = SplitAssignment(
        scope="another_scope", split_id="outer", train_indices=pairs[0][0],
        test_indices=pairs[0][1], allow_unassigned=True,
    )
    context = replace(context, supplied_splits=(assignment,))
    plan = _bind(context, y, pairs)
    changed = replace(context, supplied_splits=(replace(assignment, allow_unassigned=1),))
    assert changed.fingerprint == context.fingerprint
    with pytest.raises(ResamplingContractError):
        _consume(plan, changed, y)
