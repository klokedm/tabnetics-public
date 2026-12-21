"""Training-only decision tests including portable refits and adverse cases."""

from itertools import permutations

import numpy as np
import pytest
from sklearn.base import clone
from tabnetics.classification.comparison import (
    ComparisonRule,
    outage_gain,
    plateau_choice,
    switching_gap,
    transported_gain,
    triangle_choice,
)
from tabnetics.classification.view_budget import (
    compensate_channel,
    minimax_budget,
    omission_margin,
    priced_view,
    view_interaction,
)
from tabnetics.pipeline import (
    FitResamplingContext,
    JointViewClassifier,
    ResamplingPolicy,
    load_joint_view_bundle,
)


def test_pricing_intervals_match_exhaustive_scan():
    costs = {"wide": 4.0, "tiny": 1.0, "mid": 3.0, "other": 1.0, "equal": 4.0}
    loss = {"wide": 0.125, "tiny": 0.5, "mid": 0.49, "other": 0.6, "equal": 0.125}
    for price in np.arange(33) / 32:
        chosen, info = priced_view(loss, costs, price=price, maximum_price=1)
        utility = {k: loss[k] + price * costs[k] for k in costs}
        expected = {k for k, u in utility.items() if u == min(utility.values())}
        assert chosen in expected
        assert {
            k for k, (lo, hi) in info["envelope"].items() if lo <= price <= hi
        } == expected
        assert "mid" not in info["envelope"]


def test_interaction_requires_separation_from_additive_case():
    a = np.array([[0.6, 0.3], [0.4, 0.1]])
    assert view_interaction(a, radii=np.full((2, 2), 0.01))["direction"] == 0
    a[0, 0] += 0.2
    assert view_interaction(a, radii=np.full((2, 2), 0.01))["direction"] == 1
    assert view_interaction(a, radii=np.full((2, 2), 0.1))["direction"] == 0


def test_omission_and_mass_moves_are_matched():
    g = np.array([-0.05, 0.8, 0.03])
    bound = transported_gain(g, moved_mass=0.25)
    for i, j in permutations(range(3), 2):
        moved = np.full(3, 1 / 3)
        moved[i] -= 0.25
        moved[j] += 0.25
        assert moved @ g >= bound - 1e-14
    assert bound == pytest.approx(g.mean() - 0.25 * (g.max() - g.min()))
    assert not omission_margin(g)["admit"]
    assert omission_margin([0.1, 0.1, 0.1])["admit"]
    assert transported_gain(g, moved_mass=1.0) < g.min()


def test_regime_allocation_and_deterministic_replay():
    result = minimax_budget([[0.1, 0.5], [0.4, 0.2]])
    assert result.wide_probability == pytest.approx(1 / 3)
    assert result.draw(rng=np.random.default_rng(42)) == result.draw(
        rng=np.random.default_rng(42)
    )
    for p in np.linspace(0, 1, 101):
        assert result.maximum_expected_regret <= max(0.4 * p, 0.2 * (1 - p)) + 1e-15
    with pytest.raises(ValueError):
        minimax_budget([[0, 1], [0, 2]])


def test_tiny_score_residual_can_change_the_entire_decision():
    x = np.array([-1, -1, 1, 1])
    y = np.array([-1, 1, -1, 1])
    z = x + 1e-6 * y
    for retained in (x, np.ones(4)):
        d = compensate_channel(retained, z, coefficient=2.0)
        design = np.column_stack([retained, np.ones(4)])
        fitted = design @ np.linalg.lstsq(design, 2 * z, rcond=None)[0]
        np.testing.assert_allclose(
            fitted, d["slope_change"] * retained + d["intercept_change"], atol=1e-14
        )
        assert np.mean((fitted - 2 * z) ** 2) == pytest.approx(d["residual_mse"])
    assert compensate_channel(x, z, coefficient=1.0)["residual_mse"] < 2e-12
    np.testing.assert_array_equal(np.sign(z - x), y)


def test_triangle_cyclic_preference_and_leader():
    scores = {"A": [3, 1, 2], "B": [2, 3, 1], "C": [1, 2, 3]}
    winner, detail = triangle_choice(scores, reference="B", max_cycle_fraction=0.1)
    assert winner == "B" and detail["cycle_fraction"] == 1.0
    scores["A"] = [5, 5, 5]
    assert triangle_choice(scores, reference="B", max_cycle_fraction=0.1)[0] == "A"


def test_quadratic_is_exactly_the_neighbor_maximum():
    index, detail = plateau_choice([1, 2, 4, 8, 16], [4, 0, 3, 2, 3])
    assert index == 3 and detail["loss_ceiling"] == 3
    with pytest.raises(ValueError, match="convex"):
        plateau_choice([1, 2, 4], [0, 1, 0])
    with pytest.raises(ValueError):
        plateau_choice([1, 2, 5], [0, 1, 0])


def test_outage_and_retrospective_gap():
    assert not outage_gain(0.1, fallback_penalty=0.1, outage_rate=0.5)["admit"]
    assert outage_gain(0.1, fallback_penalty=0.1, outage_rate=0.49)["admit"]
    a, b = np.arange(10) % 2, 1 - np.arange(10) % 2
    gap = switching_gap(a, b, gate_cost=0.5)
    assert gap["headroom"] == min(a.mean(), b.mean()) - np.minimum(a, b).mean()
    assert not gap["worth_testing"]


@pytest.mark.parametrize(
    "policy",
    [
        ComparisonRule("source_shift"),
        ComparisonRule("cycle"),
        ComparisonRule("omit_source"),
        ComparisonRule("column_price", column_price=0.02),
        ComparisonRule("outage", outage_rate=0.1, fallback_penalty=0.1),
    ],
)
def test_protected_joint_search_replays_constrained_decision(policy):
    rng = np.random.default_rng(424)
    x = rng.normal(size=(90, 10))
    y = np.arange(90) % 2
    x[:, 1] += y
    groups = np.repeat(np.arange(9), 10)
    m = JointViewClassifier(
        budgets=(4,), rankers=("anova",), selection_rule=policy, cv=3
    )
    model = clone(m).fit(x, y, groups=groups)
    assert "comparison" in model.evidence_
    assert len(model.weights_) == 1
    p = load_joint_view_bundle(model.to_bundle()).predict_proba(x[:7])
    np.testing.assert_allclose(model.predict_proba(x[:7]), p)
    if policy.kind == "omit_source":
        assert next(iter(model.weights_)).startswith("lr/")


@pytest.mark.parametrize(
    "policy",
    [
        ComparisonRule("source_shift"),
        ComparisonRule("outage"),
        ComparisonRule("cycle", reference="bad"),
        ComparisonRule("column_price", column_price=-1.0),
    ],
)
def test_invalid_or_unavailable_candidate_cannot_be_chosen(policy):
    x = np.random.default_rng(425).normal(size=(30, 4))
    with pytest.raises(ValueError):
        JointViewClassifier(budgets=(), cv=3, selection_rule=policy).fit(
            x, np.arange(30) % 2
        )


@pytest.mark.parametrize("kind", ["source_shift", "omit_source"])
def test_source_rule_accepts_equivalent_group_context(kind):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 4))
    y = np.arange(90) % 2
    groups = np.repeat(np.arange(9), 10)
    context = FitResamplingContext(
        len(y),
        groups=tuple(groups),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups",)
        ),
    )
    model = JointViewClassifier(
        classifiers=("lr",),
        budgets=(2,),
        rankers=("anova",),
        cv=3,
        selection_rule=ComparisonRule(kind),
    )
    direct = clone(model).fit(x, y, groups=groups)
    via_context = clone(model).fit(x, y, resampling_context=context)
    assert direct.evidence_ == via_context.evidence_


def test_stable_gaussian_is_opt_in_and_checked_on_every_fit(monkeypatch):
    from tabnetics.pipeline.joint_views import _prepare, _StableGaussianNB

    x = np.random.default_rng(42).normal(size=(60, 4))
    y = np.arange(60) % 2
    model = JointViewClassifier(classifiers=("nb",), budgets=(), cv=3)
    assert model.stable_gaussian is False
    default = _prepare(model, x, y, None, None, None)
    with pytest.raises(ValueError, match="normalization"):
        clone(model).set_params(stable_gaussian=True)._finish(default)
    with pytest.raises(ValueError, match="boolean"):
        clone(model).set_params(stable_gaussian=1).fit(x, y)

    fitted = clone(model).set_params(stable_gaussian=True).fit(x, y)
    assert fitted.evidence_["stable_gaussian"]
    replay = load_joint_view_bundle(fitted.to_bundle())
    np.testing.assert_array_equal(fitted.predict_proba(x), replay.predict_proba(x))
    np.testing.assert_allclose(
        fitted.predict_proba(x), model.fit(x, y).predict_proba(x)
    )

    def broken(self, values):
        return np.full((len(values), 2), -np.inf)

    monkeypatch.setattr(_StableGaussianNB, "predict_joint_log_proba", broken)
    with pytest.raises(ValueError, match="Nonfinite Gaussian"):
        _StableGaussianNB().fit(x, y).predict_proba(x)
    with pytest.raises(ValueError, match="predict_proba:raised:ValueError"):
        fitted.fit(x, y)
    assert not fitted.__sklearn_is_fitted__()
    assert not model.fit(x, y).evidence_["stable_gaussian"]


def test_shifted_log_densities_preserve_probability_mass():
    from tabnetics.pipeline.joint_views import _StableGaussianNB

    model = _StableGaussianNB().fit([[-1, 0], [1, 0]] * 2, [0, 0, 1, 1])
    p = model.predict_proba([[0, 5000]])
    np.testing.assert_array_equal(p, [[0.5, 0.5]])
