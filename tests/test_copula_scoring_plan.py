from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import LassoCV

import tabnetics.feature_selection.copula as copula
from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResamplingPolicy,
    materialize_scoring_plan,
)


def _case():
    X = np.random.default_rng(346).normal(size=(12, 3))
    y = [0, 1] * 6
    context = FitResamplingContext(
        n_rows=12, row_ids=tuple(f"row-{i}" for i in range(12)),
        groups=tuple(f"g-{i // 2}" for i in range(12)),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("groups",)),
    )
    pairs = tuple(
        (tuple(i for i in range(12) if i // 4 != k), tuple(range(4 * k, 4 * k + 4)))
        for k in range(3)
    )
    plan = materialize_scoring_plan(
        context, y=y, purpose="copula_lcd_cv", index_pairs=pairs, expected_n_splits=3,
    )
    return X, y, context, plan


def _fake_vine(monkeypatch):
    class Vine:
        @classmethod
        def from_data(cls, data, **kwargs):
            return cls()

        def rosenblatt(self, data):
            return data

        def inverse_rosenblatt(self, data):
            return data

    class Structure:
        def __init__(self, **kwargs):
            pass

    class Controls:
        def __init__(self, **kwargs):
            self.trunc_lvl = kwargs["trunc_lvl"]

    monkeypatch.setattr(copula, "Vinecop", Vine)
    monkeypatch.setattr(copula, "DVineStructure", Structure)
    monkeypatch.setattr(copula, "FitControlsVinecop", Controls)


def _lasso_spy(monkeypatch, seen):
    class Spy:
        def __init__(self, *, cv, **kwargs):
            self.cv = cv
            self.kwargs = kwargs

        def fit(self, X, y):
            seen.append((self.cv, self.kwargs, X.copy(), np.asarray(y).copy()))
            self.coef_ = np.arange(X.shape[1], dtype=float)
            return self

    monkeypatch.setattr(copula, "LassoCV", Spy)


def test_opt_in_reuses_only_training_bound_vine_and_preserves_protected_draws(monkeypatch):
    from tabnetics.feature_selection.base import FeatureSelector

    X, y, context, _ = _case()
    tests = [tuple(range(4)), *(tuple(range(start, start + 2)) for start in range(4, len(y), 2))]
    pairs = [(tuple(i for i in range(len(y)) if i not in test), test) for test in tests]
    plan = materialize_scoring_plan(context, y=y, purpose="copula_lcd_cv", index_pairs=pairs, expected_n_splits=5)
    _fake_vine(monkeypatch)
    calls = {"fit": 0, "forward": 0}

    class TracedVine(copula.Vinecop):
        @classmethod
        def from_data(cls, data, **kwargs):
            calls["fit"] += 1
            return super().from_data(data, **kwargs)

        def rosenblatt(self, data):
            calls["forward"] += 1
            return super().rosenblatt(data)

    monkeypatch.setattr(copula, "Vinecop", TracedVine)
    seen = []
    _lasso_spy(monkeypatch, seen)

    def fit(reuse, X):
        selector = FeatureSelector(copula_knockoff_draws=3, copula_derandomize_runs=2,
                                   copula_reuse_fitted_vine=reuse, random_state=11)
        selector._resampling_context = context
        selector._copula_scoring_plan = plan
        return selector._copula_knockoff_selection(X, y, 2)

    baseline, scores = fit(False, X)
    assert calls == {"fit": 2, "forward": 6}
    before = list(seen)
    seen.clear()
    calls.update(fit=0, forward=0)
    reused, reused_scores = fit(True, X)
    assert calls == {"fit": 1, "forward": 1}
    assert reused_scores == scores
    for key in ("selected_indices", "copula_derandomized_e_values", "copula_stabilizer_support_frequency"):
        np.testing.assert_array_equal(reused[key], baseline[key])
    assert reused["copula_run_diagnostics"] == baseline["copula_run_diagnostics"]
    for (cv, options, joint, labels), old in zip(seen, before, strict=True):
        assert options == old[1]
        np.testing.assert_array_equal(joint, old[2])
        np.testing.assert_array_equal(labels, old[3])
        for (training, testing), (prior_train, prior_test) in zip(cv, old[0], strict=True):
            np.testing.assert_array_equal(training, prior_train)
            np.testing.assert_array_equal(testing, prior_test)

    fit(True, X[::-1])
    assert calls == {"fit": 2, "forward": 2}
    with pytest.raises(ValueError, match="different selector-training matrix"):
        copula.CopulaKnockoffSelector(M=1).fit(X + 1., y, _vine_cache=copula._VineFitCache(X))


@pytest.mark.parametrize("generator", ["deepdrk", "copula"])
def test_every_lcd_draw_consumes_same_validated_pairs_and_reports_execution(monkeypatch, generator):
    X, y, context, plan = _case()
    _fake_vine(monkeypatch)
    seen = []
    _lasso_spy(monkeypatch, seen)
    selector = copula.CopulaKnockoffSelector(M=3, generator=generator, random_state=7)
    selector.fit(X, y, scoring_plan=plan, resampling_context=context)
    assert len(seen) == 3
    for cv, _, _, _ in seen:
        for actual, expected in zip(cv, plan.index_pairs()):
            for indices, expected_indices in zip(actual, expected):
                np.testing.assert_array_equal(indices, expected_indices)
                assert not indices.flags.writeable
    assert seen[0][0] is seen[1][0] is seen[2][0]
    for _, kwargs, fit_X, fit_y in seen:
        np.testing.assert_array_equal(fit_X[:, :3], X)
        np.testing.assert_array_equal(fit_y, y)
        assert kwargs["max_iter"] == selector.lasso_max_iter
        assert kwargs["n_jobs"] == selector.lasso_n_jobs
    meta = selector.scoring_plan_metadata_
    assert meta["source"] == "validated_plan"
    assert meta["scope"] == "coefficient_tuning_only"
    assert meta["plan_fingerprint"] == plan.fingerprint
    assert meta["labels_fingerprint"] == plan.labels_fingerprint
    assert meta["resolved_plan"] == plan.resolved_plan.to_metadata()
    assert meta["attempted_lcd_draws"] == meta["completed_lcd_draws"] == 3
    assert meta["executed_draws"] == [
        {"draw_ordinal": i, "plan_fingerprint": plan.fingerprint} for i in range(3)
    ]
    # Reuse on a fresh fit is repeatable; neither generator nor sklearn owns the plan.
    seen.clear()
    selector.fit(X, y, scoring_plan=plan, resampling_context=context)
    assert len(seen) == 3
    assert selector.scoring_plan_metadata_["completed_lcd_draws"] == 3


@pytest.mark.parametrize("bad", ["missing_context", "missing_plan", "labels", "rows", "purpose", "plan", "shape", "typed_labels"])
def test_invalid_binding_fails_before_generator_or_estimator(monkeypatch, bad):
    X, y, context, plan = _case()
    selector = copula.CopulaKnockoffSelector(M=2, generator="deepdrk")
    kwargs = dict(scoring_plan=plan, resampling_context=context)
    if bad == "missing_context":
        kwargs.pop("resampling_context")
    elif bad == "missing_plan":
        kwargs.pop("scoring_plan")
    elif bad == "labels":
        y = [1, 0, *y[2:]]
    elif bad == "rows":
        X = X[:-1]
    elif bad == "purpose":
        kwargs["scoring_plan"] = replace(plan, purpose="wrong")
    elif bad == "plan":
        kwargs["scoring_plan"] = replace(plan, fingerprint="wrong")
    elif bad == "shape":
        X = X.ravel()
    else:
        y = [bool(v) for v in y]

    def forbidden(*args, **kwargs):
        pytest.fail("invalid scoring plan reached generation or coefficient fitting")

    monkeypatch.setattr(selector, "_deepdrk_generate_knockoffs", forbidden)
    monkeypatch.setattr(copula, "LassoCV", forbidden)
    with pytest.raises(ResamplingContractError):
        selector.fit(X, y, **kwargs)
    assert selector.scoring_plan_metadata_["source"] == "unvalidated"
    assert selector.scoring_plan_metadata_["attempted_lcd_draws"] == 0
    assert selector.scoring_plan_metadata_["executed_draws"] == []


def test_failed_refit_and_legacy_refit_clear_previous_identity(monkeypatch):
    X, y, context, plan = _case()
    seen = []
    _lasso_spy(monkeypatch, seen)
    selector = copula.CopulaKnockoffSelector(M=1, generator="deepdrk", random_state=7)
    selector.fit(X, y, scoring_plan=plan, resampling_context=context)
    with pytest.raises(ResamplingContractError):
        selector.fit(X, y, scoring_plan=replace(plan, fingerprint="stale"), resampling_context=context)
    assert "plan_fingerprint" not in selector.scoring_plan_metadata_
    assert selector.scoring_plan_metadata_["source"] == "unvalidated"
    selector.fit(X, y)
    assert selector.scoring_plan_metadata_["source"] == "legacy_cv5"
    assert "plan_fingerprint" not in selector.scoring_plan_metadata_
    assert seen[-1][0] == 5


def test_lcd_failure_is_visible_without_default_cv_retry(monkeypatch):
    X, y, context, plan = _case()
    seen = []

    def fail(X, Xtilde, y, cv_kwargs, *, cv):
        seen.append(cv)
        raise RuntimeError("synthetic coefficient failure")

    monkeypatch.setattr(copula, "_lcd_stat", fail)
    selector = copula.CopulaKnockoffSelector(M=3, generator="deepdrk", random_state=7)
    with pytest.raises(RuntimeError, match="synthetic coefficient failure"):
        selector.fit(X, y, scoring_plan=plan, resampling_context=context)
    assert len(seen) == 1
    for actual, expected in zip(seen[0], plan.index_pairs()):
        for indices, expected_indices in zip(actual, expected):
            np.testing.assert_array_equal(indices, expected_indices)
    assert selector.scoring_plan_metadata_["attempted_lcd_draws"] == 1
    assert selector.scoring_plan_metadata_["completed_lcd_draws"] == 0
    assert selector.scoring_plan_metadata_["executed_draws"] == []


@pytest.mark.parametrize("completed", [0, 1])
def test_deadline_metadata_does_not_claim_unexecuted_draws(monkeypatch, completed):
    X, y, context, plan = _case()
    seen = []
    _lasso_spy(monkeypatch, seen)

    class Deadline:
        def __init__(self, budget):
            self.calls = 0

        def expired(self):
            self.calls += 1
            return self.calls > completed

    monkeypatch.setattr(copula, "_Deadline", Deadline)
    selector = copula.CopulaKnockoffSelector(M=3, generator="deepdrk", random_state=7, log_progress_every=0)
    selector.fit(X, y, scoring_plan=plan, resampling_context=context)
    assert len(seen) == completed
    assert selector.scoring_plan_metadata_["completed_lcd_draws"] == completed
    assert selector.scoring_plan_metadata_["attempted_lcd_draws"] == completed
    assert len(selector.scoring_plan_metadata_["executed_draws"]) == completed
    assert selector.low_information_diagnostics_["time_budget_exhausted"]


def test_legacy_fit_keeps_original_private_call_shape(monkeypatch):
    X, y, _, _ = _case()
    seen = []

    # Deliberately no cv argument: existing private spies remain compatible.
    def legacy(X, Xtilde, y, cv_kwargs):
        seen.append(dict(cv_kwargs))
        return np.zeros(X.shape[1])

    monkeypatch.setattr(copula, "_lcd_stat", legacy)
    selector = copula.CopulaKnockoffSelector(M=2, generator="deepdrk", random_state=7)
    selector.fit(X, y)
    expected_seeds = np.random.RandomState(7).randint(0, 2**31 - 1, size=2)
    assert [x["random_state"] for x in seen] == expected_seeds.tolist()
    assert all(x["max_iter"] == 5000 and x["n_jobs"] == 1 for x in seen)
    assert selector.scoring_plan_metadata_["cv"] == 5


def test_omitted_plan_lcd_matches_literal_legacy_lassocv():
    X, y, _, _ = _case()
    Xtilde = X[::-1].copy()
    kwargs = dict(random_state=7, max_iter=5000, n_jobs=1)
    actual = copula._lcd_stat(X, Xtilde, y, cv_kwargs=kwargs)
    model = LassoCV(cv=5, tol=1e-3, **kwargs).fit(np.hstack([X, Xtilde]), y)
    expected = np.abs(model.coef_[:3]) - np.abs(model.coef_[3:])
    np.testing.assert_array_equal(actual, expected)


def test_actual_lassocv_consumes_explicit_row_arrays(monkeypatch):
    """Exercise sklearn's actual iterable-CV row indexing, not only spies."""
    X, y, context, plan = _case()
    models = []

    def real_lasso(*, cv, **kwargs):
        model = LassoCV(cv=cv, **kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(copula, "LassoCV", real_lasso)
    selector = copula.CopulaKnockoffSelector(M=2, generator="deepdrk", random_state=7)
    selector.fit(X, y, scoring_plan=plan, resampling_context=context)
    assert len(models) == 2
    assert all(model.mse_path_.shape[1] == plan.expected_n_splits for model in models)
    assert models[0].cv is models[1].cv
    assert selector.scoring_plan_metadata_["completed_lcd_draws"] == 2
    assert np.isfinite(selector.e_avg_).all()
