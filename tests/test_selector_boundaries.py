"""Public selector identity, overrides and failure telemetry across stage boundaries."""

import pickle
from unittest.mock import patch

import numpy as np
import pytest
from tabnetics.feature_selection import (
    METHOD_REGISTRY,
    FeatureSelectionResult,
    FeatureSelector,
    FeatureSelectorConfig,
    base,
)


def sample():
    X = np.random.default_rng(340).normal(size=(42, 12))
    y = (X[:, 3] + X[:, 6] > 0).astype(int)
    return X, y


def test_selector_identity_and_default_strategy_survive_extraction():
    assert FeatureSelector is base.FeatureSelector
    assert FeatureSelector.__module__ == "tabnetics.feature_selection.base"
    assert FeatureSelectorConfig().selection_strategy == "mnpo_portfolio"
    selector = FeatureSelector.from_config(FeatureSelectorConfig())
    assert selector.selection_strategy == "mnpo_portfolio"
    assert base.METHOD_REGISTRY is METHOD_REGISTRY


@pytest.mark.parametrize("available_at_probe", [True, False])
def test_original_isolation_hooks_still_fail_closed(monkeypatch, available_at_probe):
    X, y = sample()
    selector = FeatureSelector(
        enabled_methods={"anova_f"}, method_timeout_seconds=1.0, random_state=19
    )
    calls = []

    def unavailable(tasks, *, worker, max_workers):
        calls.append((tasks[0].method_name, max_workers))
        raise base.ProcessIsolationUnavailable("unavailable after probe")

    monkeypatch.setattr(base, "process_isolation_available", lambda: available_at_probe)
    monkeypatch.setattr(base, "execute_isolated_method_tasks", unavailable)
    results, elapsed = selector._run_selection_methods(X, y, n_target=3)
    payload, scores = results["anova_f"]
    assert calls == ([("anova_f", 1)] if available_at_probe else [])
    assert not scores and elapsed == {"anova_f": 0.0}
    assert payload["stop_reason"] == "process_isolation_unavailable"
    assert payload["execution_status"] == "isolation_unavailable"
    assert payload["execution_provenance"][
        "method_seed"
    ] == selector._derive_method_seed("anova_f")
    assert payload["selected_indices"].size == 0


def test_registry_overrides_and_diagnostics_are_bound_to_fitted_selector(monkeypatch):
    X, y = sample()
    selector = FeatureSelector(
        enabled_methods={"anova_f"}, selection_strategy="legacy_voting", random_state=19
    )
    calls = []
    original = selector._anova_f_selection

    def observe(X, y, n_target_features):
        calls.append((selector.random_state, X.shape))
        return original(X, y, n_target_features)

    with monkeypatch.context() as patch:
        patch.setattr(selector, METHOD_REGISTRY["anova_f"].fn_name, observe)
        selected, result = selector.fit_transform(X, y, n_final_features=3)
    assert calls == [(selector._derive_method_seed("anova_f"), X.shape)]
    assert selector.random_state == 19
    assert isinstance(result, FeatureSelectionResult)
    assert selector.get_selection_result() is result
    assert selector.get_feature_scores() == result.selected_feature_votes
    replay = pickle.loads(pickle.dumps(selector))
    np.testing.assert_array_equal(replay.transform(X), selected)
    assert replay.get_selection_result().to_summary_dict() == result.to_summary_dict()


def test_replacing_module_gate_and_isolation_types_after_construction():
    X, y = sample()
    selector = FeatureSelector(enabled_methods={"anova_f"}, method_timeout_seconds=1.0)
    with patch.object(base, "method_excluded_by_default", return_value=True) as gate:
        results, _ = selector._run_selection_methods(X, y, n_target=3)
    assert not results
    assert gate.call_count == sum(
        spec.maturity != "deprecated" for spec in METHOD_REGISTRY.values()
    )

    class Unavailable(Exception):
        pass

    with (
        patch.object(base, "process_isolation_available", return_value=True),
        patch.object(
            base, "MethodExecutionTask", wraps=base.MethodExecutionTask
        ) as task,
        patch.object(base, "ProcessIsolationUnavailable", Unavailable),
        patch.object(base, "execute_isolated_method_tasks", side_effect=Unavailable),
    ):
        results, _ = selector._run_selection_methods(X, y, n_target=3)
    assert task.call_count == 1
    assert results["anova_f"][0]["execution_status"] == "isolation_unavailable"


def test_replacing_report_and_clock_hooks_after_construction():
    X, y = sample()
    selector = FeatureSelector(
        enabled_methods={"anova_f"}, selection_strategy="legacy_voting"
    )
    with (
        patch.object(
            base, "get_method_weights", wraps=base.get_method_weights
        ) as reader,
        patch.object(
            base, "FeatureSelectionResult", wraps=base.FeatureSelectionResult
        ) as result,
        patch.object(base, "perf_counter", side_effect=[2.5, 5.5]) as clock,
    ):
        _, report = selector.fit_transform(X, y, n_final_features=3)
    assert isinstance(report, FeatureSelectionResult)
    assert reader.call_count == result.call_count == 1
    assert clock.call_count == 2
