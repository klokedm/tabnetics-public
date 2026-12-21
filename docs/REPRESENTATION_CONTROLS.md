---
title: Encoding and representation
nav_order: 20
parent: Opt-in controls
---

# Optional representation controls

These estimators and diagnostics make assumptions about feature order, support and grouping explicit. They are separate from existing preprocessing defaults. Select them inside the training pipeline only when the required information is available at prediction time. Use fresh training folds for tuning. A reconstruction or invariance property alone does not establish a downstream gain.

## Categorical inputs

Use `tabnetics.pipeline.encoding_controls`. The category estimators accept one scalar field per fit. Preserve source types, especially for values such as `1`, `True` and `"1"`. Use an object array when a NumPy coercion would lose that distinction. The level encoders append independent missing and unknown coordinates. Fitted dictionaries contain observed levels.

```python
from tabnetics.pipeline.encoding_controls import BudgetTargetEncoder

level_train = ["east", "east", "west", "west", "east", "west"] * 2
y_binary = [1, 1, 0, 0, 1, 0] * 2
unit_train = [i // 2 for i in range(len(y_binary))]
level_test = ["west", "unseen"]
encoder = BudgetTargetEncoder(prior=0.5, max_change=0.1, folds=3)
train_encoded = encoder.fit_transform(level_train, y_binary, groups=unit_train)
test_encoded = encoder.transform(level_test)
```

- **Bounded target estimates.** Supply outcomes in [0, 1] and a fixed external prior. Repeated rows in one level and unit contribute one average. Training outputs use inner folds with disjoint units. The final dictionary is fitted on all supplied training rows for replay. If each row is its own unit, omit `groups`. The bound covers replacing one contribution at fixed level count, prior and pseudo-mass. A category change, deletion or refitted prior can change several terms. Each inner pass is linear in observed records apart from grouping.
- **Sibling contrasts.** `SiblingEncoder(forks=((("east",), ("west",)),))` emits a parent indicator and, with positive mass on both sides, a centered contrast. A child can contain several declared levels. Multiple forks may describe nested groups. The `min_energy` cutoff uses normalized training mass. Zero-mass and suppressed splits contribute only their parent. The dense dictionary uses space proportional to observed levels times output width.
- **Token collisions.** `SignedTokenBuckets(width=16)` accepts a numeric dense or CSR token matrix in a fixed vocabulary. It emits two sparse banks. Encode missing and unknown indicators separately outside the banks. Fitting scans co-occurrences within buckets, potentially quadratic in a row's occupied width. `odd_cycles_` identifies inconsistent sign constraints. Even a bipartite graph cannot guarantee recovery of three token values in two coordinates. Check `unresolved_` before calling `inverse_transform`.
- **Dictionary matches.** `match_or_unknown(scores, radii, threshold=0.8)` requires one bounded similarity and a nonnegative uncertainty radius for every query and permitted training candidate. A row transfers only if its winner's lower endpoint strictly exceeds every rival upper endpoint and the threshold. The final column denotes no match. Supply separate missingness information outside this linear scan.
- **Ordinal calibration.** Pass ordered levels, independent level means and masses to `calibrate_ordinal(..., budget=...)`. The adjacent pooling stack charges weighted total squared distortion. A zero-mass level is unknown. A budget violation switches the whole map to unordered indicators. Inspect `repair_cost` and `fallback` before using `transform`. A target-derived calibration must come from separate units. The pooling pass is linear after ordering.

## Single-field distributions

The estimators in `tabnetics.distribution.controls` take a finite two-dimensional array with one column. Audit whether a recorded zero is an observed value, a detection limit or a missing-value marker first. A CDF evaluated on held-out data need not be uniform.

- `AtomCDF(tail="exponential")` or `tail="lognormal"` reserves the observed zero mass and fits the positive tail separately. No supported positive observations, negative inputs or a degenerate fitted scale cause refusal. `interval` gives the jump at zero and `transform` its midpoint. Positive observations beyond the training range follow the fitted family. Fit and apply take linear time.
- `interval_cdf_excess(grid, candidate, reference, lower, upper)` compares squared event losses on fixed thresholds. Negative excess favors the candidate. `shared` finds the worst consistent latent observation, `conservative` maximizes each threshold separately and `midpoint` substitutes interval centers. Work is proportional to rows times thresholds. Use training-only validation observations for selecting a family.
- `SlopeQuantiles(continuous=True, fraction=0.1)` mixes empirical and equally spaced reference quantiles with one global weight. The reference spans the training range. A constant support or unresolvable increment fails. Replay clips to the endpoints. Inverse round trips therefore exclude extrapolated values. Keep true discrete supports discrete.
- `JumpCDF()` stores the weighted empirical support. `interval` returns the lower and upper ranks and `transform` returns the midpoint without tail clipping. `integrated_square(X, targets)` integrates over a uniform unresolved rank within the jump. This targets probability-scale quadratic loss. A point estimand or nonlinear inverse map requires another calculation.
- `MomentBinner(budget=0.01, thresholds=(0.0,))` merges adjacent atoms while preserving the weighted mean and charging training mean squared error to `cost_`. A threshold belongs to the upper side. Within each protected region, a bin starts at its first original training value. Empty regions pass through. The budget limits training distortion only. A heap over k distinct values needs O(k log k) work after sorting.

Quantile, jump and bin lookups use binary search in the fitted grid.

## Declared interactions

```python
from tabnetics.pipeline.interactions import InteractionExpansion, ordered_history

X_train = [[1, 0, 1, 2], [-1, 1, -2, 1], [2, -2, 3, 0]]
X_test = [[0, 1, 1, -1]]
expand = InteractionExpansion("odd", ((0, 1), (2, 3)))
expanded_train = expand.fit_transform(X_train)
expanded_test = expand.transform(X_test)
totals_and_area = ordered_history([[1, 0], [0, 2], [1, 1]], [1, 2, 2])
```

`ordered_history` takes ordered two-coordinate increments and nondecreasing timestamps. It combines simultaneous events before accumulating twice the signed area and returns the two totals first. Unordered tabular columns have no implicit event order.

`InteractionExpansion` preserves original columns first. Declare column groups before evaluation. For pairs, `odd` removes the weighted training projection of the cubic term onto its first column, refusing zero pivots. `bounded` uses a positive fixed or training-fitted scale and rescales before multiplication. `include_slack=True` adds a deterministic distance to the limiting magnitude. Rounding can reach the limit. For quadruples, `relative` gives the dot product and determinant of two planar pairs. `rectangle` gives a row-major interaction contrast and an availability indicator. Incomplete rectangles retain a missing contrast. Specify a downstream fallback. Work is linear in events or rows times declared groups. Charge every added feature to subsequent fitting.

## Folding and partial linear reads

Use `tabnetics.pipeline.compression`. Keep the original column order and the fitted object. Always compare at the same final width and include the uncompressed reference.

- `PairFold(pairs, mode="linear")` selects the cheaper sign by a training cross moment. `mode="radius"` saves a signed radius relative to the first coordinate and refuses unstable orientations. `max_defect` limits weighted training squared error per pair. Candidate screening takes one row scan per pair followed by a greedy matching in cost order. The output places retained pairs first and then `unpaired_`. `inverse_transform` restores original positions approximately. Low-energy discarded directions can still determine a class.
- `ProtectedSketch(direction, width=4, seed=0)` reserves the first output for the original linear read and sketches the residual in an orthogonal basis. Estimate a supervised direction on the appropriate training partition. The direction must have nonzero norm. Reconstruction projects out any parallel residual error before restoring the saved read. Replay uses dense products proportional to input width times output width.
- `margin_read(X, direction, kept)` returns approximate bounds for a binary linear score. It scans every input once to measure omitted block norms and re-reads ambiguous rows from their own originals. Charge both `initial_values` and `extra_values`. It cannot recover missing data.
- `sum_ordered_terms(terms, tolerance=..., declared_decay=(b, r))` takes a finite expansion with an external assertion that term i, including its basis value, has magnitude at most b times r to the power i. A violation seen before stopping raises. Unvisited terms cannot be checked. For empirical decay or absent order, omit the declaration to consume every term.

These computations use floating point. Near ties, rounded thresholds and ill-conditioned data need independent checks before making hard decisions. Same-environment pickle or joblib replay requires trusted artifacts and identical input conventions. No portable cross-version bundle is defined. Protect fitted category identities, reference supports and supervised directions as learned training state.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
