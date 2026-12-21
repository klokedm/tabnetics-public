---
title: Screening and selection
nav_order: 21
parent: Opt-in controls
---

# Screening and complementary feature selection

These controls are opt-in. Fit them separately inside each training fold, including any inner folds used to choose thresholds, pair proposals or feature budgets. Keep all records from a protected unit together when making splits. A screening score measures one statistic on training rows. The predictive value of the resulting columns still needs evaluation on held-out rows.

## Fit and replay a column mask

```python
import json
import numpy as np
from tabnetics.feature_selection import (
    BoundedScreen, ComplementarySelector, load_feature_selection,
)

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 8))
y = np.arange(100) % 2
X[:, :2] += 2 * y[:, None]
train, query = X[:80], X[80:]
screen = BoundedScreen(statistic="auc", cutoff=0.65).fit(train, y[:80])
assert screen.get_support().any()

select = ComplementarySelector(2, method="partial").fit(
    screen.transform(train), y[:80]
)
assert select.get_support().any()
masks = json.loads(json.dumps([screen.to_bundle(), select.to_bundle()]))
replayed = query
for mask in masks:
    replayed = load_feature_selection(mask).transform(replayed)
np.testing.assert_array_equal(replayed, select.transform(screen.transform(query)))
```

Both estimators accept dense real numeric matrices. Use matching, unique row IDs on indexed inputs and preserve column names and order at inference. The returned array contains the **original columns in input order**. Inspect `selection_order_` for ranking and `get_support(indices=True)` for positions in each estimator's immediate input. The JSON bundle stores only that input schema and support. Save any upstream transforms separately.

A screen can return zero columns and a selector can return fewer than requested. Decide how to handle these outcomes before evaluation. The example stops on an empty support.

## Choose a screen

`BoundedScreen` expects two classes. For multiclass data, define and validate a one-vs-rest combination explicitly. Weights must be finite and positive. Only AUC accepts NaN features. If the next stage requires finite data, fit an imputer on the training partition.

| `statistic` | Selection rule | Cost and restrictions |
| --- | --- | --- |
| `correlation` | Absolute weighted correlation at least `cutoff` | Normalize the full training fold, then bound the remaining dot product using suffix energies. Building these arrays can cost more than finishing a short dot product. |
| `auc` | Larger of AUC and one minus AUC at least `cutoff` | Fix eligible rows per column by omitting missing values. Sort negatives once per column, then bound unresolved positive comparisons. Half credit for ties. Both classes must remain. Use a cutoff above 0.5 for filtering. |
| `binary` | Absolute phi coefficient at least `cutoff` | Check two levels and marginal counts first. Skip a joint count only when neither orientation can pass. Constant columns have undefined phi. |
| `deletion` | For one common sign, the mean standardized product after **each** source deletion must exceed `cutoff` | Supply `groups=` at fit time with at least two sources. Freeze the original center and scale. Accumulate one row of sums per source. Recomputing means and scales after deletion gives a different statistic. |

AUC and binary screening require integer frequencies totaling at most `2**31`. They compare integer bounds before skipping work. Correlation uses a floating-point guard and recomputes near the cutoff. This guard has no formal interval guarantee. Use `prune=False` for exhaustive scores on the first three screens. Deletion always computes every source contrast.

An unfinished column has `pruned_[j]` true, `scores_[j]` NaN and a separate `upper_bounds_[j]`. Undefined statistics have no finite upper bound. `diagnostics_` counts evaluated and skipped terms, positive rows or joint counts according to the statistic. Measure whole-fit time to include setup costs.

**Reserve an interaction budget.** Two columns may each have zero marginal correlation while their product determines the response. `parity_contrasts` evaluates only the supplied binary pairs, with work proportional to the rows scanned per edge plus level identification. The low and high levels map to −1 and +1. The signed coefficients use four cell means. All four cells must have positive mass. With unequal cell masses, `rebalance=True` explicitly gives the four means equal influence.

```python
from tabnetics.feature_selection import parity_contrasts

X_pair = [[0, 0], [0, 1], [1, 0], [1, 1]]
effect = parity_contrasts(X_pair, [0, 1, 1, 0], pairs=[(0, 1)])[0]
assert effect.main == (0, 0) and effect.interaction == -0.5
```

The contrast nominates a pair. A downstream linear model needs an explicit product or another interaction representation to capture this example.

## Rank complementary columns

`ComplementarySelector(n_features=k, method=...)` supports multiple classes. For `partial` and `area`, relevance is between-class energy in centered, unit-length columns with square-root observation weights. Both methods scan the working matrix up to `k` times.

- `partial` reduces overlap with each chosen direction. The update aims for absolute overlap at most `overlap`, spending at most `max_loss` of each candidate's current squared norm per step. A binding budget can leave extra overlap. Inspect `projection_steps_` for pivots and coefficients and `diagnostics_` for limited updates. These projections affect the training ranking only.
- `area` multiplies relevance by the smallest pairwise Gram determinant against a selected anchor. Inspect `relevance_` and the selected and total relevance sums. Pairwise diversity gives no higher-dimensional volume guarantee.
- `attenuation` estimates squared separations between class midrank prototypes. Each pick reduces the remaining mass of a class pair by its covered fraction. Use positive `costs` and nonnegative `pair_mass` in upper-triangle order. Observation weights are unsupported. The dense table is limited to four million class-pair by feature entries. For precomputed fractions, `attenuated_cover` also accepts sparse tables. Each step computes gains per cost on the remaining mass. This is a utility score without an independence assumption.

## Combine selectors and count failures

```python
from tabnetics.feature_selection import family_rank_fusion, selection_consensus

votes = {"a": [2, 0], "b": [2], "c": None}
families = {"a": "filter", "b": "filter", "c": "sparse"}
ranked = family_rank_fusion(votes, families, n_features=3)
assert ranked.order.tolist() == [2, 0]
assert ranked.coverage["missing"] == ["c"]

consensus = selection_consensus(list(families), votes, n_features=3, threshold=0.6)
assert consensus.accepted.tolist() == [False, False, True]
assert consensus.unresolved.tolist() == [True, False, False]
```

For each feature, `family_rank_fusion` sums each family's best `weight / (offset + rank)`. Weights are fixed and nonnegative. The offset defaults to one. Ballots use zero-based column positions. A mapping from column to one-based rank can express ties. Exact rational ordering costs more than float sorting. The returned float scores are for reporting. Repeating an identical ballot in the same family leaves the ranking unchanged when the other ballots stay fixed. A failed or absent ballot contributes zero and remains visible in coverage.

To add this candidate to MNPO, set `FeatureSelector(selection_strategy="mnpo_portfolio", rank_aggregation_mode="family_rrf")`, or set `fs_rank_aggregation_mode="family_rrf"` in the pipeline configuration. MNPO ranks the eligible selected columns by each method's score vector and groups methods by registered paradigm. It scales by the declared family count. Aggregation still requires the source fits.

For `selection_consensus`, fix the schedule before fitting. Supply one final outcome per run ID. An empty list records a completed fit with no selections. An omitted ID or `None` records a failure. A feature is accepted when its known votes meet the scheduled proportion, rejected when even all missing votes cannot suffice, and unresolved otherwise. Counting takes one pass over the votes plus the feature width. This rule gives no false-discovery guarantee.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
