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

## Calibrate a joint classifier

Choose a calibration design before looking at the test labels.

| What the final classifier should use | Wrapper | Main limitation |
| --- | --- | --- |
| Every training unit | [CrossFittedJointViewClassifier](#fit-the-final-classifier-on-all-training-units) | Several complete searches. A fold can choose a different model from the final fit. |
| A proper training subset, frozen before calibration | `CalibratedJointViewClassifier` | Fewer rows for training the classifier. |

### Reserve independent calibration units

Use `CalibratedJointViewClassifier` when a joint search may give overconfident
probabilities and enough **training** units can be set aside. First keep an
outer test sample separate. The wrapper splits the remaining rows before
imputation, feature ranking or cross-validation. It fits a clone of the
specified joint classifier on the proper training portion only. It never
refits that classifier on the calibration reserve.

The example holds out whole groups for testing. Each group contains two
observations per class. The calibrated probabilities and the unadjusted
probabilities below use exactly the same classifier.

```python
import json
import numpy as np
from tabnetics.pipeline import (
    CalibratedJointViewClassifier,
    JointViewClassifier,
    load_calibrated_joint_view_bundle,
)

rng = np.random.default_rng(16)
groups = np.repeat(np.arange(36), 6)
y = np.tile(["a", "b", "c"], 72)
X = rng.normal(size=(len(y), 24))
X[:, :3] += (y == "a")[:, None]
train = groups < 30

model = CalibratedJointViewClassifier(
    JointViewClassifier(budgets=(8,), rankers=("anova",), cv=3, random_state=5),
    calibration_fraction=0.25, max_weight=0.5, random_state=17,
)
model.fit(X[train], y[train], groups=groups[train])
print(model.calibration_)
original = model.estimator_.predict_proba(X[~train])
adjusted = model.predict_proba(X[~train])
np.testing.assert_array_equal(original.argmax(1), adjusted.argmax(1))

payload = json.dumps(model.to_bundle(), allow_nan=False)
replay = load_calibrated_joint_view_bundle(payload)
np.testing.assert_array_equal(replay.predict_proba(X[~train]), adjusted)
np.testing.assert_array_equal(replay.base.predict_proba(X[~train]), original)
```

By default the split is stratified. Pass `groups` or a `resampling_context`
with enforced identity boundaries for repeated observations. Connected
rows stay together in the reserve and in inner folds. To inspect the split
before fitting, call `model.calibration_split(X, y, groups=groups)` on just
the training inputs. Its `test_indices` identify the reserve. A supplied
`JOINT_CALIBRATION_PURPOSE` split takes precedence over the requested
fraction. Supply any `JOINT_VIEW_PURPOSE` folds in original row positions
entirely within the proper training partition. Unusable splits, sample
weights and forward temporal plans raise errors.

### Fit the final classifier on all training units

`CrossFittedJointViewClassifier` runs the entire search inside each outer
training fold. This includes imputation, ranking, choice of model and
any blend. Every observation receives a probability from a fit that
excluded its whole unit. One probability adjustment is estimated from
these predictions. A separate clone then uses **all** training rows.
Its class decisions match the direct uncalibrated fit on those rows.

The default `method="guarded"` reduces the adjustment when the estimated
benefit varies across units. It can leave the probabilities unchanged
if the benefit depends on a single fold. For the earlier behavior, pass
`method="pooled"`. See [how the adjustment works](#how-the-adjustment-works)
for the formula and alternatives.

```python
import json
import numpy as np
from sklearn.base import clone
from tabnetics.pipeline import (
    CrossFittedJointViewClassifier, JointViewClassifier,
    load_calibrated_joint_view_bundle,
)

rng = np.random.default_rng(7)
groups = np.repeat(np.arange(20), 6)
y = np.tile(["a", "b", "c"], 40)
X = rng.normal(size=(len(y), 12))
X[:, 0] += y == "a"
train = groups < 16
search = JointViewClassifier(cv=3, budgets=(4,), rankers=("anova",), random_state=5)
model = CrossFittedJointViewClassifier(search, cv=3, random_state=7)
model.fit(X[train], y[train], groups=groups[train])
assert model.calibration_["method"] == "guarded"
print(model.calibration_["reason"], model.calibration_["direction_penalty"])
direct = clone(search).fit(X[train], y[train], groups=groups[train])
np.testing.assert_array_equal(model.predict(X[~train]), direct.predict(X[~train]))
saved = load_calibrated_joint_view_bundle(json.dumps(model.to_bundle(), allow_nan=False))
np.testing.assert_array_equal(saved.predict_proba(X[~train]), model.predict_proba(X[~train]))
print(model.calibration_["weight"], model.calibration_["folds"][0]["weights"])

# Score both outputs on the same independent groups after fitting.
p = saved.base.predict_proba(X[~train])
q = saved.predict_proba(X[~train])
observed = y[~train, None] == saved.classes_
assert np.all(observed.sum(axis=1) == 1)
movement = p - q
direction = 2 * np.mean(((p - observed) * movement).sum(axis=1))
cost = np.mean((movement ** 2).sum(axis=1))
gain = np.mean(((p - observed) ** 2 - (q - observed) ** 2).sum(axis=1))
np.testing.assert_allclose(gain, direction - cost, rtol=0, atol=1e-12)
print("Brier reduction", gain, "directional benefit", direction, "cost", cost)
```

**If Brier loss increases**, check the last two values. A nonpositive
`direction` means even a small move in the observed direction would hurt
on this sample. A positive `direction` smaller than `cost` means the move
went too far. A zero weight leaves both terms at zero. The calculation
uses the changes actually made, including any rows left alone to preserve
the winning class. It weights observations equally. The example groups
are the same size, so this also gives each group equal weight.

Use the calculation to explain an evaluation. Choosing a smaller cap or
a different method requires separate validation data. Even if every fold
chooses the same model and feature budget, its parameters and selected
columns can differ from the final fit.

The wrapper's `cv` sets the number of outer folds (2–20, default 3).
Inside each, the search uses at most the number of training rows in the
smallest class as its inner fold count. The final fit keeps the requested
`search.cv`. Each outer training partition needs at least two independent
units of every class and a feasible inner split. Invalid partitions raise
an error. A failed fold cannot be omitted from calibration.

Use `calibration_plan` to inspect the outer splits before fitting. To
supply them, use `JOINT_CROSS_CALIBRATION_PURPOSE` in a resampling context
whose policy can generate inner folds, such as `stratified_group`.
Each split must partition all rows and each row must be assessed once.
The wrapper rejects other supplied split scopes, sample weights and forward
temporal policies. `calibration_["folds"]` records split fingerprints,
sizes, inner fold counts and selected weights. The fitted wrapper retains
no per-row calibration scores or fold estimators.

The final model can differ from the models that produced the calibration
scores. Their training folds overlap. Use an independent reserve for
procedures that require a fixed model before observing calibration outcomes.
Always evaluate on fresh units.

### How the adjustment works

For `K` classes the new probability of each class is `(1 - w) * p + w / K`.
The common weight stays below one. This softens extreme predictions,
including zeros and ones. It preserves the winning class and the first
maximum on ties. If rounding would change the winner, that row keeps its
original probabilities. A constant score cannot recover lost ranking.

Preserving the winning class within a row does not guarantee the same
ranking across rows. Adding uniform mass can round distinct tiny scores
to the same value. These ties can move ROC AUC in either direction.
For unadjusted probabilities use `model.estimator_.predict_proba(X)` or
`replay.base.predict_proba(X)`. For [ranking with extreme scores](USING.md#ranking-when-probabilities-saturate)
use the base predictor's `predict_log_odds(X)` and report which score you evaluated.

The adjustment uses the mean sum of squared errors across classes
(multiclass Brier loss). Each independent unit has equal weight and its
rows share that weight. For a one-hot target `y` and uniform vector `u`,
average `(p - u) · (p - y)` within each unit to get its direction of
improvement. The unconstrained optimum divides the mean of those
directions by the unit-weighted mean of `||p - u||²`.

| Method | How the weight is chosen |
| --- | --- |
| `"pooled"` | Use the optimum on all the calibration predictions. |
| `"conservative"` | Take the smallest optimum over the pool and every single-unit omission. The independent reserve uses this rule. |
| `"guarded"` | Subtract the sample standard deviation of unit directions divided by the square root of the unit count from the mean direction before dividing. Limit the result to the smallest unpenalized optimum from omitting each whole assessment fold in turn. |

All three weights are bounded below by zero and above by `max_weight`
(default 0.5). The omission checks reuse the same predictions without
refitting. In guarded mode, inspect `calibration_["mean_direction"]` and
`calibration_["direction_penalty"]`. A `"weak_direction"` leaves the
probabilities alone. So does `"fold_disagreement"` when an omitted-fold
estimate has no positive direction. The penalty is a heuristic because
the folds share training data. It can leave some overconfidence uncorrected.

The standalone `fit_brier_shrinkage(p, y, units=...)` in
`tabnetics.classification.calibration` takes integer class positions
in probability column order. It defaults to `method="conservative"`.
For guarded cross-fitted predictions also pass `method="guarded"` and
`fold_ids` with one assessment fold ID per row. Supply at least two
folds and keep each unit in a single fold. The function returns a map
and its weight diagnostics.

`calibration_["reason"]` explains a zero weight. The cap can be zero, a
class can have fewer than two calibration units, there can be too little
contrast with uniform probabilities, or the smallest measured reduction
in Brier loss can be at most `1e-12`. The gain is a calibration diagnostic.
Check the result on independent data, both against the same frozen fit
and against a classifier trained on all available training rows. Even the
identity fallback pays the cost of the chosen design. A new population can
make the adjustment harmful. Use separate reference units for monitoring
the calibrated probabilities.

The dedicated JSON loader verifies the outer envelope and the nested
joint predictor. The payload includes class and column order, model
parameters, a split fingerprint and the weight. It omits calibration rows
and group IDs. As with other bundles, verify the source separately and
keep sensitive model state private.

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
