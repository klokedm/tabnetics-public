---
title: Imputation and scaling
nav_order: 19
parent: Opt-in controls
---

# Optional numeric controls

Use these transformers on dense numeric arrays with a fixed feature order. All column references are zero-based. Each transformer works in a scikit-learn pipeline, and each requires an explicit choice. Existing preprocessing remains unchanged.

## Fit and replay

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from tabnetics.pipeline.imputation import SharedErrorImputer
from tabnetics.pipeline.normalization import SlopeScaler
from tabnetics.pipeline.numeric_stages import make_numeric_controls

rng = np.random.default_rng(42)
train_groups = np.repeat(np.arange(12), 4)
X_train = rng.normal(size=(48, 3))
y_train = (X_train[:, 0] > 0).astype(int)
X_train[::5, 1] = np.nan
X_held_out = np.array([[0.7, np.nan, 0.1], [-0.5, 0.0, 0.4]])
controls = make_numeric_controls(
    imputer=SharedErrorImputer(folds=3),
    normalizer=SlopeScaler(slope=0.2),
)
model = make_pipeline(controls, LogisticRegression())
model.fit(X_train, y_train, pipeline__imputer__groups=train_groups)
predictions = model.predict_proba(X_held_out)
np.testing.assert_allclose(predictions.sum(axis=1), 1)
```

Create a fresh fit inside every outer training fold. Only the imputer's internal comparison uses the supplied training groups in this example. The outer split is still the caller's responsibility. The builder clones supplied estimators and passes omitted stages through. For direct use, call `fit(X_train, **fit_options)` and `transform(X_held_out)`. The unsupervised transformers ignore `y`.

Keep the fitted estimator, input order, units and mask conventions together. Same-environment pickle or joblib round trips preserve the fitted state. Load only trusted artifacts. No portable bundle or cross-version compatibility is assumed. The interval estimator retains donor observations. Its serialized state needs the same handling as the training data.

## Imputation

Import the following classes from `tabnetics.pipeline.imputation`. Unknown entries must be NaN. Leave structural absences outside these models. A declared-target imputer leaves unrelated missing columns alone. An abstention leaves the requested value NaN, so callers must explicitly route unsupported rows or supply a subsequent fallback before a finite-only estimator.

| Option | Assumptions and feedback | Main work |
| --- | --- | --- |
| `PhaseImputer(target, context)` | One stratum with two fixed unit-disk coordinates, such as cosine and sine of a known angle. Give optional nonnegative `sample_weight` at fit. Missing contexts abstain. Empty positive-weight strata fail. | Linear donor aggregation and constant work per query without a group policy. See below for policies. |
| `TotalImputer(pair, total, known_at_prediction=True)` | Supply a known residual sum, two positive reliability weights and optional component bounds. Missing totals, inconsistent observations or infeasible bounds raise. Outputs are continuous, including for counts. | Linear in rows. |
| `ContractiveImputer(neighbors=8)` | For each coordinate, regress on the next k columns cyclically in observed-standardized units. Missing training predictors use zero after centering. Clip to observed ranges and keep observations fixed. `transform_with_error` returns the values and scaled fixed-point error estimates. | For n rows and d columns, fit costs O(d(nk² + k³)). Each active row costs O(d(k+1)) per iteration. |
| `IntervalImputer(target, context, lipschitz=L)` | Supply the distance scale, error allowance and physical bounds externally. `transform_with_width` gives values and half-widths. Conflicts or missing contexts abstain. Coverage depends on the declared envelope. | Each missing target scans complete donors, linear in donor count times context width. |
| `SharedErrorImputer(bins=5, folds=3)` | Compare an overall mean and conditional bin means using held-out training rows. The next column cyclically defines the bins. Pass `groups` at fit for blocked folds. Inspect `support_`, `moments_` and `local_weight_`. Insufficient paired support or an unidentified blend uses the overall mean. | Each internal fold fits quantiles for d columns. Each query costs O(d log bins). |

The two full-matrix imputers require an observed value in every training column. Choose column order before training, since the cyclic neighborhoods depend on it. A stopping error estimate concerns the fitted equilibrium in standardized coordinates. Reconstruction against unknown truth is a separate question.

By default, `ContractiveImputer` stops each row at the requested tolerance and raises if `max_iter` runs out. For a fixed cost per row, set `solver="single_step"`. All missing coordinates update simultaneously from their fitted means. The error estimate can exceed `tol` in this mode. Compare the two solvers on the same held-out masks before choosing one.

```python
import numpy as np
from tabnetics.pipeline.imputation import ContractiveImputer

train = [[0, 0, 1], [1, 2, 2], [2, 4, 3], [3, 6, 4]]
model = ContractiveImputer(solver="single_step").fit(train)
filled, error = model.transform_with_error([[np.nan, np.nan, 3]])
assert filled[0, 2] == 3 and np.isfinite(filled).all()
assert error.shape == (1,)
```

### Group concentration and outages

```python
from tabnetics.pipeline.imputation import DonorCap, PhaseImputer

train = [[0.1, 1, 0], [0.4, 0, 1], [0.8, -1, 0], [0.6, 0, -1]]
source_ids = ["north", "east", "south", "west"]
mass = [1, 1, 1, 1]
query = [[float("nan"), 0.5, 0.5]]
failed_id = "north"
policy = DonorCap(limit=0.55, prior=0.5, coalition=2, deletions=1)
read = PhaseImputer(target=0, context=(1, 2), radius=0.75, cap=policy)
read.fit(train, groups=source_ids, sample_weight=mass)
filled, reserve = read.transform_with_reserve(query, unavailable=(failed_id,))
assert 0 <= filled[0, 0] <= 1
```

A policy limits the combined normalized mass of any coalition of at most the specified size after the allowed number of other groups leave. Pass one finite numeric or string group identifier per training row. Use a fixed external prior that is independent of every deletable source. Keep that prior, the group map, query and masses fixed during an outage. A lower prior share can amplify contaminated donors. The cap concerns influence and supplies no promise of lower prediction error.

* `constant` fits one reserve to cover all directions. After grouping, the single-group case scans G groups. Coalitions and outages use at most O(G²) circle intervals with a sort per interval.
* `affine` fits a slope and intercept over the same active planes, with additional numerical optimization. Its intercept describes average reserve for zero-mean unit-disk queries.
* `pointwise` retains group statistics and sorts G masses per query. All outage-enabled variants retain group statistics for recomputing the surviving aggregates.
* `polygon` uses four times `resolution` rational sorts for a fixed slope. Inspect `reserve_bounds_` or call `reserve_bounds(moments, radius, policy)` with exact rational triples of mass and the two weighted direction sums. The returned lower witness and upper intercept apply to the supplied rational inputs. Floating inputs mean their exact binary values. The estimator rounds the intercept up to float before replay. Kernel evaluation, aggregation and predictions still use floating point. Rational arithmetic can be expensive.

The floating circle scan, optimized affine policy and pointwise evaluations are numerical approximations. Test near-ties and threshold tolerances explicitly. Do not infer an exact runtime guarantee from the rational intercept bracket.

## Normalization

Import these classes from `tabnetics.pipeline.normalization`. All except `MissingVarianceScaler` require complete input. A zero ordinary scale uses one for the individual column controls. The pair transform refuses singular pairs.

| Option | Training convention and replay | Main work |
| --- | --- | --- |
| `SlopeScaler(slope=0.1)` | Median and IQR, then odd rational compression with a training quantile knee. A positive slope limits inverse amplification in scaled units. | Column quantiles and linear replay. |
| `MissingVarianceScaler(alpha=0.5)` | Use raw NaNs. Mean fill in centered units and append the original missing indicators, giving 2d outputs. The endpoints 0 and 1 scale after and before mean filling, respectively. All-missing columns fail. Do not pre-impute. | Linear fit and replay. |
| `QuantileBendScaler(n_knots=9)` | Collapse duplicate quantiles, fit bounded rank corrections within cells and extend tails linearly. A constant column maps to 0.5. Set `max_bend=0` for a piecewise linear control. | Column sorting for fit and binary knot lookup at replay. |
| `ChordScaler(resolution=0.05)` | Return two circular coordinate blocks and a signed residual block, giving 3d outputs. Keep the signed residual only when opposite tails at that magnitude would collide within the resolution. | Linear fit and replay. |
| `ContrastScaler(pair=(0, 1))` | Standardize a pair, reflect negative correlation, then scale the contrast toward a requested absolute correlation. Reject excess coordinate gain over `max_gain`. | Linear fit and replay. |

For a shared gain across sources, set `mode="minimax"` and pass `groups=training_sources` to fit. This mode preserves the raw pair sum. Every training source needs three or more complete rows and a well-conditioned positive definite covariance. Optional `uncertainty={source: (lower, upper), ...}` bounds covariance in every direction by positive relative factors bracketing one. The bounds are externally declared stresses. They carry no sampling confidence level.

Inspect `gain_`, `active_sources_` and `worst_correlation_`. A coordinate gain changes contrast variance by its square. The `crossing` solver evaluates O(S²) ordered source pairs using an analytic root in floating point. The `interval` solver uses a bounded number of O(S) feasibility scans. Both operate after estimating source moments, and replay needs no source label. Neither solver certifies floating-point decisions near a boundary. Check held-out correlations and predictive performance separately.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
