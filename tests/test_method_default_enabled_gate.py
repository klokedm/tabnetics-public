"""Explicit opt-in gates for default-disabled feature selection methods."""

from __future__ import annotations

from tabnetics.feature_selection.registry import (
    METHOD_REGISTRY,
    MethodSpec,
    method_excluded_by_default,
)


def test_only_registered_pathway_method_is_opt_in():
    opt_in = {key for key, spec in METHOD_REGISTRY.items() if not spec.default_enabled}
    assert opt_in == {"pathway_group_sparse_lasso"}


def test_methodspec_field_default_is_true():
    assert MethodSpec(key="x", label="X", fn_name="_x").default_enabled is True


def test_default_enabled_method_never_gated():
    spec = MethodSpec(key="mutual_information", label="MI", fn_name="_mi", default_enabled=True)
    assert method_excluded_by_default(spec, None) is False
    assert method_excluded_by_default(spec, {"something_else"}) is False
    assert method_excluded_by_default(spec, {"mutual_information"}) is False


def test_opt_in_method_excluded_unless_explicitly_enabled():
    spec = METHOD_REGISTRY["pathway_group_sparse_lasso"]
    # run-all default still excludes it -> registering it changes nothing by default
    assert method_excluded_by_default(spec, None) is True
    # excluded when an allow-list is set that omits it
    assert method_excluded_by_default(spec, {"mutual_information", "boruta"}) is True
    # included only when explicitly named
    assert method_excluded_by_default(spec, {spec.key}) is False
    assert method_excluded_by_default(spec, {spec.key, "boruta"}) is False
