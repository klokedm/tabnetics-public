---
title: Decision-only classifiers
nav_order: 22
parent: Opt-in controls
---

# Decision-only classifier controls

Use these standalone scikit-learn estimators to test an explicit assumption
about measurements or training objectives. The default pipeline and automatic
candidate inventory are unchanged. Each model supports cloning, fitting,
decision scores, label prediction and trusted same-environment persistence.
None exposes `predict_proba`.

## Start with a declared measurement tolerance

```python
import numpy as np
from tabnetics.classification.controls import make_classifier_control

X = np.array([[-2., 0.], [-1., 1.], [1., 0.], [2., 1.]])
y = np.array(["low", "low", "high", "high"])
model = make_classifier_control("box", box_radius=(0.2, 0.1))
model.fit(X, y)
labels = model.predict([[-1.5, 0.], [1.5, 0.]])
assert labels.tolist() == ["low", "high"]
```

All fits use only the rows passed to `fit`. Resolve the train/test boundary
first, including any grouping or time rules. Learn imputation, scaling,
feature screens and model choices inside the training portion of **each**
fold. Supply feature pairs in the final column order. Pass real source IDs
only for the training rows, for example `model.fit(X_train, y_train,
sources=training_source)`. Do not infer sources from target labels.
These estimators perform no hidden cross-validation, calibration or tuning.

Use dense real matrices and homogeneous target labels. Each fit accepts
`sample_weight`. Weights must be finite and nonnegative, with positive
mass in every class. A zero-weight row contributes no fitted information.
Only the ordinal vote accepts NaN measurements. Missing source IDs, invalid
weights, sparse matrices and masked inputs are refused. DataFrames with
string column names must have the same columns in the same order at replay.

`class_scores(X)` follows the sorted `classes_` order. Binary
`decision_function(X)` gives the second score minus the first. For more than
two classes it returns all scores. Equal scores choose the first sorted class
for ordinary predictions. A signed offset model or interval vote returns
`None` on abstention. For batch scoring, use
`tentative, resolved = model.predict_with_mask(X)`. Keep every row in the
coverage denominator and evaluate accepted risk on `resolved` rows only.
Report zero coverage explicitly if no row resolves. Never feed lower
envelopes or votes to metrics that assume calibrated probabilities.

## Geometric assumptions

Use the factory keys below or import the estimators from
`tabnetics.classification.geometric` for their full parameter sets.
Here `n` is the number of training rows, `d` the input width, `K` the
class count, `S` the number of positive-weight sources and `P` the number
of retained pairs. Costs for scoring refer to a single input row.

### Box prototypes

`box` constructs `BoxPrototypeClassifier`. The default `radius="deletion"`
takes the maximum movement in each class mean and coordinate after deleting
one source. Each class must have support from two or more sources.
`radius="pooled"` takes the largest such radius across classes. A fixed
nonnegative scalar or one value per input feature specifies a measurement
tolerance in the original units. Set zero for the ordinary prototype.
`feature_weights` accepts nonnegative coordinate weights.

The model minimizes the sum of weighted squared absolute deviations after
adding each radius. This is the worst corner of a product box. The corner
may combine changes from different sources. The radius carries no confidence
level and can disadvantage a rare class. Inspect `ordinary_distances(X)`
and class-specific errors. Scoring takes O(Kd) work.

### Correlation signs and a shared offset

`signs` constructs `CorrelationSignClassifier`. The default training screen
keeps up to 64 features by dispersion. Supply `pairs` for a fixed disjoint
graph. Each pair needs at least three positive-weight rows per class,
opposite signs across classes and a stable sign after each single-row
deletion within each class. Weak pairs are discarded. The weaker supported
correlation controls a common magnitude across classes. Correlations use
within-class means. Input products use a pooled center and scale fitted
once. A common covariance sign is uninformative. If no pair qualifies, fit
raises `ValueError`. For a screen of width q, pair search costs O(nq²).
Nominal scoring takes O(d + KP).

```python
from tabnetics.classification.geometric import CorrelationSignClassifier

model = CorrelationSignClassifier(
    pairs=((0, 1), (2, 3)),
    offset_direction=(1., 1., -1., -1.),
    offset_radius=0.25,
)
```

Declare the direction and radius independently of the evaluation outcomes.
The classifier converts the raw direction to standardized units. For an
affine shift shared by all pairs it minimizes every class contrast over
the full interval, checking both endpoints and any interior minimum.
`margin_bounds(X)` compares shared, independently varying pair and
endpoint-only margins. Selective scoring takes O(d + K²P). The standalone
`offset_margins` helper accepts pre-scaled pair coordinates and a shift
that already includes the radius. It uses floating-point arithmetic and
rechecks near-zero shared margins with rational arithmetic on the supplied
floating-point values. This does not certify earlier rounding, errors
outside the declared direction or nonlinear changes in representation.
Endpoints alone can miss an interior reversal.

### Unoriented planes

`axis` constructs `AxisPrototypeClassifier`. Supply disjoint two-coordinate
`planes` only when reversing both channels preserves meaning. For example,
the polarity of a measured gradient may be ambiguous. A doubled-angle
transform with positive damping suppresses tiny observations. The default
origin is zero. With `origin="mean"` the symmetry applies around the fitted
pooled mean. Opposite labels on antipodal measurements can become
indistinguishable. Compare ordinary and quadratic-feature predictions.
Scoring takes O(KP).

### Ordinal evidence

`unknown_votes` constructs `IntervalVoteClassifier`. It considers up to 16
features by training dispersion or uses declared `pairs`. For each pair
of classes it searches thresholds on ordered differences and keeps the
strongest disjoint stumps by balanced signed training advantage. Each stump
needs two observed rows from each class. Missing comparisons and differences
within `gap` of a threshold count against either proposed winner. An
unlearnable contest stays entirely unknown. Fit refuses a panel with no
informative comparison. `vote_bounds(X)` reports per-rival lower margins and
unknown masses. A cycle or nonpositive worst margin causes abstention.
For q screened features the conservative training cost is O(K²q²n log n).
Scoring takes O(K²P).

### Deleting an unreliable source

`donor` constructs `SourceVoteClassifier`. Supply at least two training
sources. Each populated source-class cell gives a prototype, weighted by
its class fraction and a radial kernel of mean squared coordinate distance.
Source totals are equal by default. `mass="count"` uses the training weight
of each source. A strictly positive uniform prior remains after deletion.

`votes(X)` exposes the nominal normalized vote, class-wise minima over
single-source deletions, integer positions of minimizing sources in sorted
training-source order and the deletion with largest absolute vote change
summed over classes. The minima can sum to less than one. A large erroneous
source can still change a decision. With M populated cells the cost is
O(Md + KS) per query. Fitted prototypes require O(Md) space and may reveal
individual examples in small cells.


## Training objectives

`ControlledLinearClassifier` in `tabnetics.classification.optimization`
uses a dense linear score with a free intercept and L2 coefficient penalty.
Scale the features using training observations. Logistic modes fit one
binary score or one-vs-rest scores. The ranking mode requires two classes.

```python
import numpy as np
from tabnetics.classification.controls import make_classifier_control

X = np.array([[-2., 1.], [2., 1.], [-1., -1.], [1., -1.]])
y = np.array([0, 1, 0, 1])
source = np.array(["a", "a", "b", "b"])
head = make_classifier_control("protected_step", max_iter=8)
head.fit(X, y, sources=source)
report, = head.diagnostics_
assert report["final_loss"] < report["initial_loss"]
```

Every trial is checked against the actual penalized training objective.
Inspect `diagnostics_` for each fitted score. It records termination, loss
and gradient evaluations, accepted and rejected steps, initial and final
loss and a history of accepted updates. A refused first step leaves the
initial zero score in place. Check `accepted_steps` before using a head.
A zero-step fit is an unresolved optimization problem. Compare methods
under the same gradient or objective budget and report early termination.
Training-loss decrease alone gives no validation or calibration guarantee.

| Key | Training rule and refusal | Additional work beyond a dense gradient |
| --- | --- | --- |
| `repair` | Combine the row-weighted logistic gradient with its equally weighted source counterpart. Clip, apply first-step adaptive gains and project the **attempted** update onto a minimum agreement with the main gradient. The floor is a fraction of the squared main gradient norm. Skip tiny gradients and reject a repair over budget. | One additional gradient and O(d) for the projection. |
| `protected_step` | Along the proposed direction bound the logistic curvature by one quarter of the mean squared projected feature, plus the penalty curvature. Limit the step by the smallest positive slope-to-curvature ratio across training sources. Decline conflicting directions. Each accepted trial must lower every source loss and pass its upper bound up to roundoff. | O(nd + S) per directional check. |
| `plane` | Specify disjoint `planes`. Each declared pair shares one mean-square Adam gain. Other coordinates and the intercept retain independent gains. Use only if the paired axes have a common scale and a defensible rotational symmetry. Anisotropic noise can make sharing harmful. | O(d) updates with d + 1 − P second moments. |
| `probes` | Probe the logistic loss along the score path at −h, h and 2h, test quadratic consistency, then evaluate the bounded proposal. Reject nonpositive curvature, failed consistency or nondecrease. Undefined negative trials are unsupported. | Three extra objective evaluations plus the candidate check. |
| `pair_square` | Minimize the squared gap to a fixed target margin. Each eligible ordered positive-source and negative-source pair receives equal weight within its budget. The default divides total mass equally between within-source and cross-source pairs. No eligible pair for a positive budget causes refusal. | O(n + S²) for the score loss and derivative. Source pairs are processed in blocks. |

Source-based modes require two or more training sources. For pair ranking
use `within_mass=1` for within-source comparisons alone, `0` for cross-source
comparisons alone, or `None` for the row-pooled comparator. Excess margins
above the target still incur loss. This objective differs from empirical
AUC. The individual helpers `repair_direction`, `adaptive_repair`,
`protected_step`, `PlaneAdam`, `symmetric_probe` and `pair_square_loss`
are available for custom training loops. In a custom loop a curvature
estimate from sampled losses is heuristic. A passed probe does not establish
a quadratic between points. Recheck the real training loss after applying
any optimizer transformation.

## Replay and limits

Keep the fitted preprocessing and exact column order together with the
estimator. The standalone estimators support trusted local pickle or joblib
round trips in a compatible runtime. Do not load untrusted pickles. These
controls have no portable safe-bundle codec. Refuse export to a consumer
requiring that format. Treat fitted state, including prototypes and feature
pairs, as sensitive. To refit, supply the training source metadata and
declared measurement assumptions again.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
