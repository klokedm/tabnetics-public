"""Exact threshold and real-backend truncated-structure allocation contracts."""
import numpy as np
import pytest

import tabnetics.feature_selection.copula as copula


def legacy_ordering(values):
    p = values.shape[1]
    if p <= 1:
        return [1]
    rho = np.abs(np.corrcoef(values, rowvar=False))
    np.fill_diagonal(rho, 0.)
    visited = [0]
    remaining = np.ones(p, dtype=bool)
    remaining[0] = False
    for _ in range(1, p):
        nxt = int(np.argmax(np.where(remaining, rho[visited[-1]], -np.inf)))
        visited.append(nxt)
        remaining[nxt] = False
    return (np.array(visited) + 1).tolist()


def test_ordering_matches_original_numeric_kernel_and_ties():
    rng = np.random.default_rng(320)
    x = rng.normal(size=(28, 17))
    tied = np.column_stack([x[:, 0], x[:, 0], -x[:, 0],
                            np.nextafter(x[:, 0], np.inf), x[:, 1:]])
    nonfinite = x.copy()
    nonfinite[0, :2] = [np.inf, np.nan]
    cases = [x, tied, nonfinite, np.ones((28, 7)),
             np.column_stack([x, np.ones(28)]), x[:, :0], x[:, :1]]
    for values in cases:
        for transformed in (values, values[::-1], values[:, ::-1]):
            original = transformed.copy()
            with np.errstate(invalid="ignore", divide="ignore"):
                assert copula._greedy_tsp_ordering(transformed) == legacy_ordering(transformed)
            np.testing.assert_array_equal(transformed, original)


def test_ordering_reuses_owned_correlation_result(monkeypatch):
    owned = np.array([[1., -.8, .2], [-.8, 1., -.1], [.2, -.1, 1.]])
    original_abs = np.abs
    seen = []

    def tracked_abs(value, **kwargs):
        if value is owned:
            seen.append(kwargs.get("out") is owned)
        return original_abs(value, **kwargs)

    monkeypatch.setattr(copula.np, "corrcoef", lambda *args, **kwargs: owned)
    monkeypatch.setattr(copula.np, "abs", tracked_abs)
    assert copula._greedy_tsp_ordering(np.zeros((4, 3))) == [1, 2, 3]
    assert seen == [True]


def legacy_threshold(W, alpha):
    grid = np.sort(np.abs(W))[::-1]
    grid = grid[grid > 0]
    if grid.size == 0:
        return float("inf")
    ratio = (1 + (W[:, None] <= -grid).sum(0)) / np.maximum(1, (W[:, None] >= grid).sum(0))
    ok = np.where(ratio <= alpha)[0]
    return float("inf") if not ok.size else float(grid[ok[-1]])


@pytest.mark.parametrize("alpha", [0., .1, .2, .5, 1., 2., np.nan])
def test_sorted_threshold_matches_legacy_ties_nonfinite_and_random(alpha):
    rng = np.random.default_rng(317)
    cases = [np.array([]), np.zeros(8), np.array([np.nan]),
             np.array([np.inf, -np.inf, np.nan, 0., -0., 1., 1., -1., -1.]),
             np.array([3., 3., 2., 2., 1., 1., -2., -.1]),
             np.arange(-20., 20.), np.repeat(1., 20)]
    cases += [rng.choice([-np.inf, -3., -1., -0., 0., 1., 3., np.inf, np.nan], size=73) for _ in range(20)]
    cases += [rng.standard_normal(127) for _ in range(10)]
    for values in cases:
        assert copula._knockoff_threshold(values, alpha) == legacy_threshold(values, alpha)


def test_threshold_workspace_is_linear_at_target_width():
    import tracemalloc
    values = np.linspace(-2., 5., 54_675)
    tracemalloc.start()
    try:
        copula._knockoff_threshold(values, .2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Old Boolean broadcast alone exceeded 2.7 GiB. Linear buffers use <10 MiB.
    assert peak < 10 * 1024**2


@pytest.mark.parametrize("truncation", [0, 1, 2, 4, 99])
def test_actual_backend_truncated_structure_fit_and_transforms_match(truncation):
    pv = pytest.importorskip("pyvinecopulib")
    rng = np.random.default_rng(317)
    data = rng.uniform(.02, .98, size=(48, 5))
    data[:, 1] = .7 * data[:, 0] + .3 * data[:, 1]
    order = [3, 1, 5, 2, 4]
    controls = pv.FitControlsVinecop(trunc_lvl=truncation, num_threads=1,
                                    family_set=[pv.BicopFamily.indep, pv.BicopFamily.gaussian],
                                    selection_criterion="bic", seeds=[317])
    old_structure = pv.DVineStructure(order=order)
    new_structure = pv.DVineStructure(order=order, trunc_lvl=4 if controls.trunc_lvl == 0 else min(controls.trunc_lvl, 4))
    old = pv.Vinecop.from_data(data, structure=old_structure, controls=controls)
    new = pv.Vinecop.from_data(data, structure=new_structure, controls=controls)
    assert old.trunc_lvl == new.trunc_lvl
    assert old.order == new.order
    assert old.families == new.families
    assert old.to_json() == new.to_json()
    assert np.array_equal(old.rosenblatt(data), new.rosenblatt(data))
    uniforms = rng.uniform(.02, .98, size=data.shape)
    assert np.array_equal(old.inverse_rosenblatt(uniforms), new.inverse_rosenblatt(uniforms))


@pytest.mark.parametrize("override", [0, 2, 99])
def test_selector_uses_effective_override_for_structure_and_diagnostics(monkeypatch, override):
    pv = pytest.importorskip("pyvinecopulib")
    seen = []
    def structure(*, order, trunc_lvl):
        seen.append(trunc_lvl)
        return pv.DVineStructure(order=order, trunc_lvl=trunc_lvl)
    monkeypatch.setattr(copula, "DVineStructure", structure)
    monkeypatch.setattr(copula, "_lcd_stat", lambda X, Xtilde, y, cv_kwargs: np.ones(X.shape[1]))
    rng = np.random.default_rng(317)
    selector = copula.CopulaKnockoffSelector(M=1, truncation_level=1, vine_num_threads=1,
        vine_kwargs=dict(trunc_lvl=override, family_set=[pv.BicopFamily.indep, pv.BicopFamily.gaussian], seeds=[317]),
        random_state=317)
    selector.fit(rng.normal(size=(32, 5)), np.arange(32) % 2)
    assert seen == [4 if override == 0 else min(override, 4)]
    assert selector.truncation_level_effective_["vine_x"] == min(override, 4)
