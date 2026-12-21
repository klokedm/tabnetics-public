---
title: Regression and survival controls
nav_order: 24
parent: Opt-in controls
---

# Optional regression and survival controls

Use these helpers directly when the endpoint and the required structure are
known. The [standard outcome estimators](TASKS.md), task registry and
portable bundle formats keep their existing behavior.

## Keep training, calibration and evaluation separate

Choose protected units, time origin, horizons, cut points and allowable
effects before scoring. Split by the highest shared unit, such as a study
or participant, and preserve time order when required. Refit preprocessing
inside each training fold. Keep the final evaluation partition out of
training and calibration. The array helpers use positional alignment.

For intervals, reserve the existing regression calibration partition before
fitting the point model. Fit the controls on the remaining rows. For example,
compute training residuals in another set of protected folds. Select any
charge threshold there. Only the standard interval route estimates a radius.
Changing the point model requires fresh calibration.

Weights must be finite, nonnegative and carry positive total mass. A zero
weight supplies no support. The estimators accept dense numeric predictors
in a fixed order and impute NaNs from their training partition. They refuse a
feature with no positive-weight observations. The array helpers expect finite
inputs. Keep missing targets, unknown order and masked values out of the fit.

## Regression

```python
import numpy as np
from tabnetics.pipeline.regression_controls import (
    LeverageRegressor,
    TailTable,
    leaf_mass,
    risk_floor,
    swap_loss,
)

rng = np.random.default_rng(16)
X = rng.normal(size=(80, 3))
y = X[:, 0] + 0.1 * rng.normal(size=len(X))
query = np.array([[-0.2, 0.1, 0.4]])
location = LeverageRegressor(step=0.5, passes=12).fit(X, y)
predicted = location.predict(query)

repair = swap_loss([[2.0, 1.0, 4.0]], [0.1, 0.5, 0.9])
np.testing.assert_allclose(repair.charge, [0.4 / 3])
table = TailTable.fit([-1, 0, 1], [1, 2, 3], allowances=(1, 2), slope_cap=1)
np.testing.assert_allclose(table.predict([3]), [4])

# Small example of already cross-fitted residuals from a common partition.
residuals = [-2.0, 0.0, 1.0, 3.0]
shift = risk_floor(residuals, ["a", "a", "b", "b"])
np.testing.assert_allclose(shift.shift, 0.5)
leaves = leaf_mass([-2, -1, 1, 2], residuals, cuts_by_fold=[[0], [0]], strength=2)
np.testing.assert_allclose(leaves.masses @ leaves.corrections, sum(residuals))
```

| Operation | Contract and limitations | Main work |
| --- | --- | --- |
| `swap_loss` | Rows are forecasts for one outcome at strictly increasing levels inside (0, 1). The output contains ordered forecasts, adjacent swap counts per row and total pinball charge by level gap. The `charge` property averages the reduction over levels. Use `admit(max_charge=...)` on inner predictions only. Ordering gives no interval coverage guarantee. | For n rows and q quantiles, O(nq²) worst case and O(nq) storage. |
| `LeverageRegressor` | Uses weighted medians and scaled median absolute deviations, with unit fallback for zero spread. Starts at ridge with weights summing to one. The default `both` gates feature and residual separately by z/(1+z²). Each coordinate correction before the step has magnitude at most 1/4. The intercept is a separate residual median. `largest_update_` excludes the step. The `feature`, `residual` and `row_norm` modes are comparisons. A clean steep tail can suffer. | Ridge plus feature sorts. Each pass over p predictors costs O(np + n log n), including the median. |
| `risk_floor` | Add `shift` to a fixed base prediction. Supply observed minus predicted residuals from exactly two sources. The fit minimizes the larger empirical source MSE over shared intercepts, including unequal noise floors. A change of source mix, predictor or distribution may invalidate those risks. | Source coding by sorting, followed by linear aggregation. |
| `TailTable` | A single ordered feature supplies knots. Duplicate knots use weighted means. Inside the range predictions interpolate linearly. Outside, each outward terminal secant is clipped to `slope_cap` and applied over distance ad/(a+d), with left and right positive allowances a. The magnitude of the extension is bounded by the clipped absolute slope times a. Future trends may reverse. | Sort and group training knots. Prediction uses a binary search and constant tail work. |
| `leaf_mass` | Supply one identical ordered cut vector per training fold for the same feature. A cut belongs to its right bin. The penalty pairs leaves 0 and 1, 2 and 3, and so on. It preserves frequency-weighted residual mass. A pair with an empty leaf is skipped. Prediction in an empty leaf raises. Changed fold partitions, unknown adjacency and real jumps require care. | O(n log L) for assignment to L leaves and O(L) for corrections. |

## Right-censored survival

Use positive durations and a single explicit event indicator, with 1 for
failure and 0 for right censoring. Give durations and optional entry times
in the same absolute time units from a common origin. Risk sets use
`entry < time <= duration`. Without supplied entry, all rows enter at zero.
Delayed entry is available for risk tables, tie sensitivity and the piecewise
Cox fit. The reverse Kaplan–Meier controls assume entry at zero.

```python
import numpy as np
from tabnetics.pipeline import SurvivalTarget
from tabnetics.survival.controls import pooled_hazard, risk_table, tie_span
from tabnetics.survival.piecewise import PiecewiseCox

X = np.array([[1.0], [0.5], [-1.0], [0.0], [-0.5], [1.5]])
y = SurvivalTarget([1, 1, 2, 3, 4, 5], [1, 0, 1, 1, 1, 0])
span = tie_span(y, tolerance=0.02)
counts = risk_table(y, leaves=[0, 0, 1, 0, 1, 1])
local = pooled_hazard(counts.at_risk, counts.events, budget=0.1)
assert np.all(local.spent <= 0.1 + 1e-12)

model = PiecewiseCox(landmark=2).fit(X, y)
query = np.array([[-1.0], [1.0]])
curves = model.predict_survival_function(query, times=[1, 2, 4])
pairs = model.crossings(query, horizon=4)
```

| Operation | Contract and limitations | Main work |
| --- | --- | --- |
| `risk_table` and `tie_span` | Integer leaves and tied exit times define a risk table. Survival is bracketed by event-first and censor-first products. A tied censoring that exhausts support makes the latter unavailable from then on. Inspect `supported` before using `flagged`. The range describes unresolved recording order given the counts. | Sorting and scans plus a dense L by T table for L leaves and T distinct exit times. |
| `pooled_hazard` | Rows are leaves and columns are chronological risk sets. Each cell borrows the largest mass allowed by the remaining cumulative absolute change budget, the disjoint reference mass and the optional cap. When the reference is empty the local hazard stays unchanged. A missing target risk set produces NaN and a false `supported` flag. Keep frequency weight units fixed. The budget limits a change in hazards. Estimation error remains unknown. | O(LT) time and space. |
| `PiecewiseCox` | The Breslow likelihood uses a shared coefficient and a penalized change strictly after the landmark. Both intervals require informative events and predictor contrast. Prediction returns curves for increasing times through training follow-up. For opposing relative risks `crossings` returns the exposure threshold for a tie, whether it was reached and whether the order actually reversed. The predictions can be noisy even when true hazards are proportional. | With D distinct event times the dense risk sets take O(nD) space. Each solver step costs O(nD + np). A complete comparison of m query rows takes O(m²) time and space. |

Score curves at supported horizons with a time-specific task. A single
Harrell concordance score requires a fixed scalar ranking. The piecewise
model refuses that operation. Preserve the number of observable failures
and survivors alongside any horizon ranking.

## Calibrating event time and checking censoring support

```python
import numpy as np
from tabnetics.pipeline import SurvivalTarget
from tabnetics.survival import CensoringKM
from tabnetics.survival.controls import censor_error, fit_retime

train = SurvivalTarget([1, 2, 2, 3, 5, 9], [1, 0, 1, 1, 1, 0])
cal = SurvivalTarget([1, 2, 2, 6, 7, 9], [1, 0, 1, 1, 1, 0])
km = CensoringKM(train)
inner_hazards = np.tile([0.1, 0.7], (len(cal), 1))
timing = fit_retime(cal, inner_hazards, [2, 6], km)
query_hazards = np.array([[0.2, 0.6]])
adjusted = timing.transform(query_hazards)
np.testing.assert_allclose((1 - adjusted).prod(), (1 - query_hazards).prod())
stress = censor_error(cal, km, horizon=6, radius=0.02, budget=0.1)
```

* `fit_retime` uses independent calibration predictions and the training
  censoring curve. Supply conditional failure probabilities in adjacent
  disjoint pairs, with columns in increasing time order. It estimates the
  forward fraction of second-bin mass that minimizes inverse-probability
  weighted squared error at each first time. The probability of surviving
  the pair is preserved. Direct `retime` also accepts a declared fraction and
  censoring support. Both times require positive support. A full transfer
  that leaves an undefined second bin raises. A reversed transfer is
  unsupported. Terminal miscalibration survives this adjustment.
* `censor_error` applies an external stress radius e to censoring survival g.
  Failures use the left limit at failure and survivors use the horizon value.
  Earlier censored rows contribute zero and stay in the total weight. Each
  contributing unit reserves e/(g(g-e)). The method raises for g ≤ e and
  returns an eligibility flag for the declared budget. Freeze the decision
  on protected inner observations. Record exclusions when reporting results.
  The stress radius cannot establish independent censoring.

For each horizon, censoring lookups take O(n log T) time for n calibration
rows and T training exit times. Transforming paired hazards is linear in
the number of supplied cells.

## Replay

The new fitted controls refuse portable outcome bundle export. Their
state can be replayed in the same environment with trusted local objects.
Never load untrusted pickles. Preserve the original feature order, time
units, entry assumptions, protected folds and fitted base predictor with
any adjustment. Treat fitted parameters and source summaries as sensitive.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
