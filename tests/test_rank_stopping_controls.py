"""Small exhaustive controls for possible shortcuts to completed rank fusion.

These are comparison oracles only. Library code always fuses completed ballots.
"""

from fractions import Fraction
from itertools import permutations, product

import pytest
from tabnetics.feature_selection import family_rank_fusion


def _credit(rank):
    return Fraction(1, 1 + rank)


def _feasible(runs):
    # One score pair per run, with an independent completion choice per run.
    floor = max(min(u for u, _ in run) for run in runs)
    plain = floor - max(v for run in runs for _, v in run)
    joint = min(max(floor, u) - v for run in runs for u, v in run)
    actual = min(
        max(x for x, _ in state) - max(y for _, y in state) for state in product(*runs)
    )
    assert plain <= joint == actual
    return plain, joint


def test_feasible_rank_pairs_against_weighted_completions():
    a = [(_credit(1), _credit(2)), (_credit(4), _credit(9))]
    b = [(_credit(3), _credit(4)), (_credit(2), _credit(5))]
    plain, joint = _feasible([a, b])
    assert (plain, joint) == (Fraction(-1, 12), Fraction(1, 20))
    assert _feasible([a, b, b])[1] == joint
    assert _feasible([a, b, [(0, 0)]])[1] == joint
    # A missing but still possible ballot is different from permanent absence.
    assert _feasible([a, b, [(0, 0), (0, _credit(1))]])[1] < 0

    extra = [(_credit(2), _credit(1)), (_credit(1), _credit(1))]
    weights = {"filters": Fraction(3, 2), "other": Fraction(1, 3)}
    margins = []
    for first, second, third in product(a, b, extra):
        votes = {
            key: {i: int(1 / score - 1) for i, score in enumerate(pair)}
            for key, pair in zip("abc", (first, second, third), strict=True)
        }
        result = family_rank_fusion(
            votes,
            {"a": "filters", "b": "filters", "c": "other"},
            n_features=9,
            weights=weights,
        )
        margins.append(result.scores[0] - result.scores[1])
    expected = weights["filters"] * joint + weights["other"] * _feasible([extra])[1]
    assert min(margins) == pytest.approx(float(expected))


def _extensions(n, orders):
    # Each strict relation is already transitively closed. Candidate 0 vs rival 1.
    pairs = []
    for edges in orders:
        pairs.append(
            {
                (_credit(order.index(0) + 1), _credit(order.index(1) + 1))
                for order in permutations(range(n))
                if all(order.index(i) < order.index(j) for i, j in edges)
            }
        )
    plain, exact = _feasible(pairs)
    later = [{j for i, j in edges if i == 0} for edges in orders]
    earlier = [{i for i, j in edges if j == 1} for edges in orders]
    k = n - max(map(len, later))
    adverse = min(
        max(1 + len(b), k + 1 + len(a & b) if 1 in a else 0)
        for a, b in zip(later, earlier, strict=True)
    )
    assert _credit(k) - _credit(adverse) == exact
    return plain, exact


def test_free_suffixes_have_no_improvement():
    n = 3
    prefixes = {
        frozenset(
            (i, j) for pos, i in enumerate(order[:stop]) for j in order[pos + 1 :]
        )
        for order in permutations(range(n))
        for stop in range(n + 1)
    }
    for runs in product(prefixes, repeat=2):
        plain, exact = _extensions(n, runs)
        assert plain == exact


def _intervals(*runs):
    orders = []
    for bounds in runs:
        if any(lo > hi for lo, hi in bounds):
            raise ValueError("Invalid bounds")
        orders.append(
            {
                (i, j)
                for i, (lo, _) in enumerate(bounds)
                for j, (_, hi) in enumerate(bounds)
                if lo > hi
            }
        )
    return _extensions(len(runs[0]), orders)


def test_one_forced_run_is_insufficient_and_nesting_changes_the_margin():
    forced = [(3, 5), (0, 2), (Fraction(3, 2), Fraction(7, 2))]
    assert _intervals(forced) == (0, Fraction(1, 12))
    assert _intervals(forced, [(0, 1)] * 3)[1] == Fraction(-1, 6)
    nested = [(4, 5), (0, 1), (2, 3), (-1, 6)]
    assert _intervals(nested) == (Fraction(1, 12), Fraction(2, 15))


def test_completed_bound_keeps_exact_score_and_ties():
    x = 5.6651541536984285
    with pytest.raises(ValueError):
        _intervals([(x, x + 24 - 24), (x, x)])
    exact = Fraction.from_float(x)
    tied = [(exact, exact + 24 - 24), (exact, exact)]
    assert _intervals(tied)[1] == Fraction(-1, 6)
