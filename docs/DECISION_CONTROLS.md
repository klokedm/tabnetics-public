---
title: Calibration and decisions
nav_order: 25
parent: Opt-in controls
---

# Calibration and decisions

Start with a frozen predictor and record the class order. Reserve independent units for fitting a calibration map. If a subsequent risk procedure needs calibration labels, reserve a separate sample for that procedure too. Evaluate the complete sequence once on untouched units. See [Risk control](RISK_CONTROL.md) for the integrated workflow.

## Calibrate a binary probability

Here the inputs to `fit` are predictions and outcomes from an isolated calibration sample. The separate query supplies probabilities only. The last call returns the action with smallest expected loss throughout the stated odds interval, or `-1` if no such action exists.

```python
from tabnetics.classification.actions import common_action
from tabnetics.classification.calibration import PriorOdds, QuadraticCalibration

mapping = QuadraticCalibration.fit(
    [0.1, 0.3, 0.4, 0.6, 0.7, 0.9], [0, 0, 1, 0, 1, 1], limit=0.5
)
p = mapping.transform([0.05, 0.5, 0.95])
lo, hi = PriorOdds(low=0.8, high=1.25).interval(p)
decision = common_action(lo, hi, costs=[[0, 1], [1, 0]])
assert decision.tolist() == [0, -1, 1]
```

`tabnetics.classification.calibration` uses zero-based class indices. Binary inputs are probabilities for class 1. Multiclass matrices have one complete row per observation. Fit costs are linear in calibration rows for a fixed number of classes and bins.

- `QuadraticCalibration` adds a multiple of `p * (1 - p)`. A coefficient limit below one keeps a positive slope. Endpoints are fixed. Ranking can remain unchanged while probability error changes.
- `PriorOdds` applies positive multipliers under unchanged class-conditional distributions. `point` returns a mask and missing values where the interval is too wide. An incorrect shift assumption invalidates the interval.
- `ConfusionTransport` estimates a class transition matrix on permitted predicted-to-true edges and shrinks toward the identity. Classes with no predicted mass keep the identity. Preserve the edge list and column order.
- `ContextCorrection` fits opposing residual offsets inside one fixed closed probability bin. Both contexts must have positive mass there. Its average-preservation property uses the calibration mix. The context must also be available at prediction.
- `BinCalibration` uses fixed interior cuts. Each bin must have data. Its rate minimizes the worst squared loss for the declared per-bin label error allowance. A cut belongs to the higher bin. Report the resulting intervals as sensitivity to errors.

## Inspect prediction sets

In `tabnetics.classification.uncertainty`, smaller scores mean stronger support for inclusion. Supply a rank chosen before querying. The example uses lower and upper nonconformity scores for the true calibration classes and both possible query classes.

```python
from tabnetics.classification.uncertainty import RankEnvelope

band = RankEnvelope.fit([0.1, 0.2, 0.3], [0.15, 0.25, 0.35], rank=2)
inner, outer = band.sets([[0.05, 0.21]], [[0.08, 0.28]])
assert inner.tolist() == [[True, False]]
assert outer.tolist() == [[True, True]]
```

- `RankEnvelope` sorts once and searches each score interval twice. With n calibration rows, rank n + 1 gives the full set.
- `ambiguous_quantile` requires overlap, positive bounds on every calibration density ratio and a positive upper bound for the query. A threshold of infinity means the calibration mass is insufficient. Exact rational prefix comparisons cost more than floating-point sums.
- `tied_set` includes ties by default. To randomize, supply and record one uniform draw per query. Reuse it for that query's candidates.
- `consensus_sets` combines aligned Boolean membership masks. The `misses` parameter controls how many producer omissions are required to exclude a class. A union or intersection can change coverage substantially.
- `replay_interval` propagates simultaneous numerical errors in a center, scale and quantile, including products of the errors. This is a numerical enclosure. Statistical coverage requires separate assumptions and validation.

## Price actions explicitly

Use `tabnetics.classification.actions` with a single loss convention. Save the action order, cost table, policy parameters and any state needed for the next observation.

| Function | Decision contract |
| --- | --- |
| `common_action` | Rows of the cost table are actions. The two columns are losses under classes 0 and 1. Handle a deferral explicitly before indexing any action table. |
| `rejection_region` | Specify two positive error costs and either rejection cost or interval width. Only the open interval gives a strict preference for rejection. |
| `allocate_reviews` | Sort a fixed batch by estimated saving. Charge residual review error. All slots must cost the same. Unprofitable slots can stay empty. |
| `measurement_value` | Compare a two-branch measurement with its price. Estimate probabilities and conditional cost differences without reading the unrevealed measurement. |
| `switching_actions` | Apply two strict switching thresholds in timestamp order. Unit rows must be contiguous. Reset after a unit change or a gap above the declared maximum. |

Review allocation sorts the batch. The remaining operations scan their inputs for a fixed action count. Fewer switches or more deferrals can increase total loss. Compare the total cost, workload and error rates on the same evaluation units.

### Allocate a fixed number of reviews

Suppose a missed positive costs two units and a false alarm costs one. At probability `p`, the cheaper immediate action costs `min(2*p, 1-p)` in expectation. The choice is hardest near one third. This example spends its only review on the second row, even though the third row is closer to one half.

```python
import numpy as np
from tabnetics.classification.actions import allocate_reviews

p = np.array([0.10, 0.32, 0.50, 0.92])
ordinary = np.minimum(2 * p, 1 - p)
review = np.full(len(p), 0.40)
plan = allocate_reviews(ordinary, review, slots=1)
assert plan["indices"].tolist() == [1]
assert np.isclose(plan["saving"], 0.24)
```

Supply probabilities calibrated for the intended population and include the remaining error after review in its expected cost. The returned saving is a model estimate. To assess it, record realized losses and compare other policies on the same batch with the same number of reviews.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
