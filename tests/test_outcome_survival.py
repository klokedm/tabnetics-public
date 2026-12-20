"""Right censoring, tie handling, protected evaluation and safe curve replay."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import check_grad
from sklearn.exceptions import NotFittedError
from tabnetics.pipeline import (
    FitResamplingContext,
    ResamplingPolicy,
    SafeBundleSchemaError,
    SurvivalTarget,
    TabneticsRegressor,
    TabneticsSurvival,
    TaskError,
    evaluate_task,
    get_task,
    load_outcome_bundle,
    paired_comparison,
    resolve_cv,
)
from tabnetics.pipeline.bundle import _sha256_json
from tabnetics.survival import CensoringKM, concordance_index
from tabnetics.survival.cox import RiskSets


def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 4))
    failure = np.ceil(rng.exponential(10 * np.exp(-x[:, 2])))
    censor = rng.integers(2, 20, size=len(x))
    x[::5, 0] = np.nan
    return pd.DataFrame(x, columns=list("abcd")), SurvivalTarget(
        np.minimum(failure, censor), failure <= censor
    )


@pytest.mark.parametrize(
    "duration,event",
    [
        ([1, 0], [1, 0]),
        ([-1, 2], [1, 0]),
        ([1, np.nan], [1, 0]),
        ([True, False], [1, 0]),
        ([1, 2], [-1, 0]),
        ([1, 2], [0, 2]),
        ([1, 2], [1]),
        ([1, 2], [0.5, 1]),
        ([1, 2], [0, np.nan]),
        ([1, 2], ["0", "1"]),
        ([1, 2], np.ma.array([1, 0], mask=[0, 1])),
    ],
)
def test_explicit_censoring(duration, event):
    with pytest.raises(TaskError):
        SurvivalTarget(duration, event)


def test_require_explicit_task_and_capabilities():
    x, y = sample()
    for ambiguous in (y.duration, y.event, np.column_stack([y.duration, y.event])):
        with pytest.raises(TaskError, match="duration_and_event"):
            TabneticsSurvival().fit(x, ambiguous)
    with pytest.raises(TaskError):
        TabneticsRegressor().fit(x, y)
    with pytest.raises(TaskError, match="sparse"):
        TabneticsSurvival().fit(sparse.csr_matrix(x), y)
    with pytest.raises(TaskError, match="numeric"):
        TabneticsSurvival().fit(x.assign(a="low"), y)
    with pytest.raises(TaskError, match="unsupported_model") as failure:
        TabneticsSurvival("ridge").fit(x, y)
    assert json.loads(json.dumps(failure.value.to_dict())) == {
        "status": "unsupported",
        "reason": "unsupported_model",
        "model": "ridge",
        "task": "survival",
    }
    with pytest.raises(TaskError, match="unsupported_metric"):
        get_task("survival").metric("rmse")
    for params in ({"alpha": -1}, {"alpha": np.nan}, {"l1_ratio": 1.5}):
        with pytest.raises(TaskError, match="penalty"):
            TabneticsSurvival(**params).fit(x, y)


def test_labeled_rows_cannot_silently_change_identity():
    x, y = sample()
    event = pd.Series(y.event)
    with pytest.raises(TaskError, match="row_identity"):
        SurvivalTarget(pd.Series(y.duration), event[::-1])
    with pytest.raises(TaskError, match="row_identity"):
        TabneticsSurvival().fit(x, SurvivalTarget(y.duration, event[::-1]))


def test_zero_event_mass_and_time_contrast_rejected_no_stale_fit():
    x, y = sample()
    estimator = TabneticsSurvival().fit(x, y)
    with pytest.raises(TaskError, match="event_mass"):
        estimator.fit(x, y, sample_weight=(~y.event).astype(float))
    with pytest.raises(NotFittedError):
        estimator.predict(x)
    with pytest.raises(TaskError, match="event_mass"):
        estimator.fit(x, SurvivalTarget(y.duration, np.zeros(len(x))))
    with pytest.raises(TaskError, match="informative_training"):
        estimator.fit(x.iloc[:3], SurvivalTarget([1, 2, 2], [0, 1, 1]))


def test_breslow_likelihood_ties_and_gradient():
    y = SurvivalTarget([3, 1, 1, 1, 4], [1, 1, 0, 1, 0])
    x = np.arange(10, dtype=float).reshape(5, 2)
    risk = RiskSets(y, np.array([3, 1, 2, 1, 1]))
    z = x[risk.rows]
    loss, _ = risk.loss_gradient(z, np.zeros(2))
    assert loss == pytest.approx((2 * np.log(8) + 3 * np.log(4)) / 5)
    error = check_grad(
        lambda b: risk.loss_gradient(z, b)[0],
        lambda b: risk.loss_gradient(z, b)[1],
        np.array([0.3, -0.5]),
    )
    assert error < 1e-6
    state = risk.solve(x, alpha=100, l1_ratio=1)
    np.testing.assert_array_equal(state["coef"], [0, 0])
    np.testing.assert_array_equal(state["event_times"], [1, 3])
    np.testing.assert_allclose(state["cumulative_hazard"], [0.25, 1.0])


@pytest.mark.parametrize("model", ["cox", "cox_quadratic"])
def test_integer_repeats_permutations_and_safe_replay(model):
    x, y = sample()
    w = np.arange(len(x)) % 4
    estimator = TabneticsSurvival(model, k=2).fit(x, y, sample_weight=w)
    assert "c" in estimator.get_feature_names_out()
    risk = estimator.predict(x)
    assert risk.shape == (len(x),)
    times = np.arange(22)
    curves = estimator.predict_survival_function(x, times)
    assert curves.shape == (len(x), len(times))
    assert np.all(curves[:, 0] == 1) and np.all(curves >= 0)
    assert np.all(np.diff(curves, axis=1) <= 0)
    assert curves[risk.argmax(), 1] < curves[risk.argmin(), 1]
    assert curves[:, -1] == pytest.approx(curves[:, -2])
    for bad in ([2, 1], [1, 1], [-1], [np.nan]):
        with pytest.raises(TaskError):
            estimator.predict_survival_function(x, bad)
    indices = np.random.default_rng(21).permutation(np.repeat(np.arange(len(x)), w))
    repeated = TabneticsSurvival(model, k=2).fit(
        x.iloc[indices].reset_index(drop=True), y.take(indices)
    )
    np.testing.assert_allclose(repeated.predict(x), risk, atol=1e-6)
    np.testing.assert_allclose(
        repeated.predict_survival_function(x, times), curves, atol=1e-6
    )
    replay = load_outcome_bundle(
        json.loads(json.dumps(estimator.to_safe_bundle(), allow_nan=False))
    )
    np.testing.assert_array_equal(replay.predict_risk(x), risk)
    np.testing.assert_array_equal(replay.predict_survival_function(x, times), curves)
    with pytest.raises(ValueError):
        replay.predict(x[x.columns[::-1]])


@pytest.mark.parametrize(
    "bad",
    ["event_times", "cumulative_hazard", "coef", "interval_radius", "model", "task"],
)
def test_malformed_survival_bundle_even_with_recomputed_digest(bad):
    x, y = sample()
    bundle = TabneticsSurvival().fit(x, y).to_safe_bundle()
    p = bundle["payload"]
    if bad == "coef":
        p["state"]["coef"].pop()
    elif bad in ("event_times", "cumulative_hazard"):
        p["state"][bad][1] = p["state"][bad][0] / 2
    else:
        p[bad] = {"model": "cox_quadratic", "task": "regression", "interval_radius": 1}[
            bad
        ]
    bundle["sha256"] = _sha256_json(p)
    with pytest.raises(SafeBundleSchemaError):
        load_outcome_bundle(bundle)


def test_weighted_concordance_matches_comparable_pairs_with_ties():
    x, y = sample()
    w = np.arange(len(y)) % 5
    risk = np.round(x.c.to_numpy(), decimals=1)
    numerator = denominator = 0
    for i, t in enumerate(y.duration):
        for j, u in enumerate(y.duration):
            if y.event[i] and (t < u or (t == u and not y.event[j])):
                denominator += w[i] * w[j]
                numerator += (
                    w[i]
                    * w[j]
                    * (1 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0)
                )
    assert concordance_index(y, risk, sample_weight=w) == pytest.approx(
        numerator / denominator
    )
    assert concordance_index(y, np.ones(len(y))) == 0.5
    tied = SurvivalTarget([1, 1, 1], [1, 1, 0])
    assert concordance_index(tied, [2, 1, 0]) == 1
    assert concordance_index(tied, [0, 1, 2]) == 0
    with pytest.raises(TaskError, match="comparable_pairs"):
        concordance_index(SurvivalTarget([1, 1], [1, 1]), [1, 2])


def test_ipcw_uses_training_censoring_and_left_limit_for_failure():
    # At t=1 one failure precedes one censoring among three survivors.
    # G(1-)=1, G(1)=G(2)=2/3, and G(3)=0.
    training = SurvivalTarget([1, 1, 2, 3], [1, 0, 1, 0])
    km = CensoringKM(training)
    np.testing.assert_allclose(km.survival, [1, 2 / 3, 2 / 3, 0])
    test = SurvivalTarget([1, 2, 2, 4], [1, 1, 0, 0])
    actual = km.brier_score(
        test, [0.2, 0.3, 1, 0.8], horizon=2, sample_weight=[2, 1, 3, 1]
    )
    expected = (2 * 0.2**2 + (0.3**2 + (1 - 0.8) ** 2) * 1.5) / 7
    assert actual == pytest.approx(expected)
    weighted = CensoringKM(training, sample_weight=[0, 2, 1, 1])
    np.testing.assert_allclose(weighted.survival, [1, 0.5, 0.5, 0])
    for horizon in (0, 3, 8, np.nan, True):
        with pytest.raises(TaskError, match="horizon"):
            km.brier_score(test, [0.5] * 4, horizon=horizon)
    with pytest.raises(TaskError, match="probabilities"):
        km.brier_score(test, [0.5] * 3 + [1.01], horizon=2)
    with pytest.raises(TaskError, match="no_observed_horizon"):
        km.brier_score(SurvivalTarget([1], [0]), [0.5], horizon=2)


@pytest.mark.parametrize("policy", ["group", "blocked_temporal"])
def test_survival_protected_folds_refit_and_censoring_leakage(policy):
    x, y = sample()
    x.index = [f"subject-{i}" for i in range(len(x))]
    labeled = SurvivalTarget(
        pd.Series(y.duration, index=x.index), pd.Series(y.event, index=x.index)
    )
    context = FitResamplingContext(
        n_rows=len(x),
        row_ids=tuple(x.index),
        groups=tuple(np.repeat(np.arange(9), 10)),
        timestamps=tuple(range(len(x))),
        sample_weights=tuple(1 + np.arange(len(x)) % 3),
        policy=ResamplingPolicy(
            kind=policy, enforced_boundaries=("groups",) if policy == "group" else ()
        ),
    )
    plan = resolve_cv(
        context, np.zeros(len(y)), n_splits=3, seed=42, purpose="survival_cv"
    )
    train, held = list(plan.primary.train_indices), list(plan.primary.test_indices)
    altered = x.copy()
    altered.iloc[held] = 100
    changed = y.duration.copy()
    changed[held] = y.duration[held] * 2
    params = {"n_splits": 3, "resampling_context": context, "horizon": 3}
    model = TabneticsSurvival(k=2)
    a = evaluate_task(model, x, labeled, **params)
    b = evaluate_task(
        model, altered, SurvivalTarget(changed, y.event), refit=False, **params
    )
    for key in ("split", "fit", "training_censoring_sha256"):
        assert a.folds[0][key] == b.folds[0][key]
    assert a.folds[0]["horizon"] == 3
    assert a.folds[0]["split"] == plan.primary.fingerprint
    assert a.folds[0]["metrics"]["brier"] != b.folds[0]["metrics"]["brier"]
    assert a.refit.fit_provenance_["context"]["n_rows"] == len(x)
    assert a.folds[0]["fit"]["context"]["n_rows"] == len(train)
    assert b.refit is None
    json.dumps(a.to_record(), allow_nan=False)
    direct = TabneticsSurvival(k=2).fit(x, labeled, resampling_context=context)
    np.testing.assert_array_equal(a.refit.predict(x), direct.predict(x))
    with pytest.raises(TaskError, match="row_identity"):
        evaluate_task(model, x.iloc[::-1], y, **params)
    with pytest.raises(TaskError, match="identity"):
        paired_comparison(a, b, "concordance")


def test_horizon_and_identity_contracts_do_not_cross_tasks():
    x, y = sample()
    model = TabneticsSurvival()
    concordance_only = evaluate_task(model, x, y)
    assert set(concordance_only.folds[0]["metrics"]) == {"concordance"}
    with pytest.raises(TaskError, match="undefined_paired_metric"):
        paired_comparison(concordance_only, concordance_only, "brier")
    with pytest.raises(TaskError, match="requires_survival"):
        evaluate_task(TabneticsRegressor(), x, y.duration, horizon=1)
    regression = evaluate_task(TabneticsRegressor(), x, y.duration)
    with pytest.raises(TaskError, match="identity"):
        paired_comparison(concordance_only, regression, "concordance")
    a = evaluate_task(model, x, y, horizon=2)
    b = evaluate_task(TabneticsSurvival("cox_quadratic"), x, y, horizon=2)
    for metric, sign in [("concordance", 1), ("brier", -1)]:
        row = paired_comparison(a, b, metric)[0]
        assert row["improvement"] == sign * (row["candidate"] - row["reference"])
    for other in (concordance_only, evaluate_task(model, x, y, horizon=3)):
        with pytest.raises(TaskError, match="identity"):
            paired_comparison(a, other, "concordance")


def test_new_outcomes_do_not_change_classification_bits():
    from sklearn.datasets import make_classification
    from tabnetics.pipeline import DFFSClassifier, DFFSConfig

    X, labels = make_classification(
        n_samples=80, n_features=10, n_informative=6, random_state=42
    )

    def control():
        cfg = DFFSConfig(
            random_seed=17,
            fs_fraction=1.0,
            n_final_features=4,
            enabled_methods=("anova_f",),
            selection_strategy="legacy_voting",
            use_rank_prefilter=False,
            apply_cdf_transform=False,
            folding_method="none",
            model_candidates=("lr",),
            include_elastic_net_model=False,
            include_rf_model=False,
            include_knn_model=False,
            include_svm_linear_model=False,
            include_dlda_model=False,
            include_nb_model=False,
        )
        model = DFFSClassifier(config=cfg).fit(X, labels)
        return model.predict_proba(X).tobytes(), model.predict(X).tobytes()

    before = control()
    x, y = sample()
    evaluate_task(TabneticsRegressor(k=2), x, y.duration)
    evaluate_task(TabneticsSurvival(k=2), x, y, horizon=3)
    assert control() == before
