---
title: Model choice and blending
nav_order: 23
parent: Opt-in controls
---

# Model choice and blending

Use [joint feature and classifier selection](USING.md#joint-feature-and-classifier-selection) for a bounded comparison of numeric inputs. Keep the full-input reference in every fit. Decide which units must stay together before fitting. The following example makes a single choice and replays its final fit without storing training rows.

```python
import json
import numpy as np
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.pipeline import JointViewClassifier, load_joint_view_bundle

rng = np.random.default_rng(42)
X = rng.normal(size=(120, 8))
y = np.arange(len(X)) % 2
X[:, 0] += y
groups = np.repeat(np.arange(12), 10)
model = JointViewClassifier(
    classifiers=("lr", "nb"),
    budgets=(3,),
    rankers=("anova",),
    cv=3,
    selection_rule=ComparisonRule("source_shift", moved_mass=0.1),
    stable_gaussian=True,
).fit(X[:90], y[:90], groups=groups[:90])
print(model.evidence_["comparison"], model.evidence_["rejected"])
saved = json.dumps(model.to_bundle(), allow_nan=False)
replay = load_joint_view_bundle(saved)
np.testing.assert_array_equal(
    replay.predict_proba(X[90:]), model.predict_proba(X[90:])
)
```

Every eligible classifier and view must supply genuine probabilities on all internal validation folds. The search permits up to 32 pairs. The fit cost includes one fit per pair per fold, ranking within those folds, and final refits. With `stable_gaussian=True`, the Gaussian naïve Bayes step subtracts each row's maximum joint log density before normalization. This can prevent a loss of precision when a column is constant within training. Nonfinite densities still fail. The option is off by default. Inspect the rejected candidates on each fit.

## Compare one candidate at a time

Pass a `ComparisonRule` to `selection_rule` with `blend=False` for a single model. The `stable_gain` rule also accepts [an equal blend with the reference](#keep-the-reference-in-the-prediction). The reference defaults to `lr/full` and must have complete predictions. Review training evidence separately from results on untouched data.

| Rule | Required information and interpretation |
| --- | --- |
| `source_shift` | Score balanced accuracy within each source, then subtract `moved_mass` times the observed range of gains from the mean gain. This conservative bound covers redistribution within those sources. |
| `omit_source` | Compare a narrower input of the same classifier against its full input after leaving each source out of the average in turn. This changes the evaluation weights without retraining. |
| `stable_gain` | Require an improvement in balanced accuracy over the chosen full input with no increase in Brier loss, both overall and after each fold omission. |
| `cycle` | Compare the reference and the two strongest challengers by signed fold wins. A tie for first place, too few finalists or excess cycle energy keeps the reference. |
| `outage` | Supply `outage_rate` and `fallback_penalty` in the same utility convention as the measured gain. The fallback needs its own approval and implementation. |
| `column_price` | Supply a nonnegative `column_price` to charge each column against mean training loss. This represents a linear width cost. Use measured resource costs separately when they differ. |

For the first two rules pass protected sources as `groups` or in a `FitResamplingContext`. Protected `site_ids` take precedence over context groups. Every source must contain all classes. Use this comparison only if the groups describe the sources in the question. A repeated-row identifier need not be a deployment source. A source previously unseen at training time falls outside the bound.

For simpler comparisons use `"mean"`, `"paired"` or `"paired_prefer_full"`. These accept the existing optional two-member blend. The functions `plateau_choice` and `switching_gap` in `tabnetics.classification.comparison` are separate diagnostics. A local quadratic on a symmetric log grid gives a bound for that interpolant. Per-row losses can quantify the maximum opportunity for switching, but the winning row labels cannot be used at inference.

### Require a stable gain over a fixed model

Use this rule when the current model uses all columns and you need
evidence before switching. For example, require a gain of more than
one percentage point over full-input logistic regression. All candidates
use the same training folds. The decision adds no classifier fits.

```python
import numpy as np
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.pipeline import JointViewClassifier

rng = np.random.default_rng(42)
X = rng.normal(size=(90, 50))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
model = JointViewClassifier(
    classifiers=("lr", "nb"), budgets=(4,), rankers=("anova",),
    selection_rule=ComparisonRule("stable_gain", reference="lr/full", margin=0.01),
    cv=3,
).fit(X, y)
decision = model.evidence_["comparison"]
print(model.weights_, decision["reason"], decision["trials"]["lr/anova:4"])
```

For each challenger the rule computes two gains on the pooled held-out
training rows. The first is its balanced accuracy minus the reference's.
The second is the reduction in mean Brier loss, summing squared errors
over all classes, including both binary columns. Each row has equal weight
for this loss. The rule repeats the calculation after dropping each
validation fold in turn, recomputing class recalls on the remaining rows.
All classes must remain. The full-input reference must be eligible.

Every accuracy gain must exceed `margin` and every loss reduction must
be nonnegative, with numerical tolerance `1e-12`. Among eligible choices
prefer the largest worst accuracy gain, then the largest worst loss
reduction, full input and finally lexical name. At each numerical tie-break,
compare all remaining candidates with the same best value. Gains within
`1e-12` of that value tie. If no challenger qualifies the
reference wins. The fitted evidence lists omissions in `folds` order.
The training fits overlap, so the check measures sensitivity to evidence
in one fold. It cannot provide a confidence bound or simulate a new site.
Compare the chosen rule and the fixed reference on fresh units.

### Keep the reference in the prediction

Set `blend="equal_reference"` to propose a compromise between a challenger
and your current model. The same `stable_gain` checks choose at most one
challenger. If none qualifies, the reference wins. Otherwise the proposal
averages the two probability vectors with equal weights. A half-weight
challenger can still change the winning class.

```python
import json
import numpy as np
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.pipeline import JointViewClassifier, load_joint_view_bundle

rng = np.random.default_rng(2029)
X = rng.normal(size=(90, 100))
y = np.arange(len(X)) % 2
X[:, 0] = y + rng.normal(scale=0.04, size=len(X))
model = JointViewClassifier(
    classifiers=("lr",), budgets=(1,), rankers=("anova",), cv=3,
    selection_rule=ComparisonRule("stable_gain", margin=0.01),
    blend="equal_reference",
).fit(X, y)
print(model.weights_, model.evidence_["equal_reference"])
print(model.evidence_.get("recall_guard"))
counts = model.evidence_["equal_reference"]["oof_by_class"]
for role in ("reference", "single", "mixture"):
    recall = np.divide(counts[role]["correct"], counts["support"])
    print(role, model.classes_, counts[role]["predicted"], recall)
query = rng.normal(size=(8, X.shape[1]))
saved = load_joint_view_bundle(json.dumps(model.to_bundle(), allow_nan=False))
np.testing.assert_array_equal(saved.predict_proba(query), model.predict_proba(query))
```

The evidence records the proposed mixture's training balanced accuracy,
mean Brier loss with equal row weights and fraction of rows whose largest
probability reaches `1 - 1e-12`. These are diagnostics. The ordinary
`blend=True` thresholds `min_gain` and `min_disagreement` apply only to
that separate search. Check `weights_` for the deployed choice.

### Protect class recall when blending

By default (`protect_recall=True`), both blend modes compare their proposed
mixture with the winning single classifier on the same out-of-fold
training rows. For each class, count how many rows of that class each
gets right. If **any** count falls below half the single classifier's
count, the single classifier wins. For example, four correct decisions
instead of ten trigger the veto. Five still qualify. There is no second
search for another mixture.

When a mixture is proposed, `evidence_["recall_guard"]` reports its
weights, class support, correct counts, vetoed class positions and any
classes at risk if only the first member refits. Class positions follow
`classes_`. A veto sets `evidence_["fallback"]` to `"class_recall_loss"`.
For an equal blend the single winner can be the challenger, so a veto
can leave the reference with **zero** weight.

The first chosen member must refit successfully. If its companion fails,
the first member gets weight one only if it passes the same check.
Otherwise fitting raises an error. Set `protect_recall=False` to skip
the veto and allow the earlier fallback to the first member.

**Check recall before adopting a blend.** In the equal blend's
`oof_by_class` table, `support` counts the training examples of each
class in `classes_` order. The other entries
count predictions and correct decisions on the held-out training folds
for the reference, the single winner and the proposed mixture. A model
can rank the minority class well and still rarely predict it. For example,
when two binary probabilities are .05 and .85, the mean is .45. The
mixture loses the second model's positive decision. The check cannot
recover a class the single classifier already misses, and the counts
can be unstable for rare classes. Compare with `blend=False` on independent
validation units. The same folds have already been used to choose the winner.

### Limit amplification of nearly constant measurements

Ordinary standardization divides each centered column by its training
standard deviation. A small difference between instruments can become
large relative to a nearly constant column. For measurements expressed
in **comparable units**, try `shrink_logistic_variance=True` and compare
the results on an independent source. Keep it off for mixed units. A
change in the units of one feature can otherwise rescale the others and
suppress a useful low-amplitude signal.

```python
import numpy as np
from sklearn.base import clone
from tabnetics.pipeline import JointViewClassifier

rng = np.random.default_rng(42)
X = rng.normal(size=(90, 12))
X[:, -1] *= 0.001
y = (X[:, 0] > 0).astype(int)
model = JointViewClassifier(
    classifiers=("lr",), budgets=(), cv=3, shrink_logistic_variance=True,
).fit(X, y)
print(model.evidence_["logistic_scaling"]["lr/full"])

# Demonstrate a training view dominated by one column's units.
mixed = X.copy()
mixed[:, 1] *= 1e6
guarded = clone(model).fit(mixed, y)
guard = guarded.evidence_["logistic_scaling"]["lr/full"]["guard"]
assert guard["action"] == "ordinary_scale"
np.testing.assert_allclose(guarded.predictor_.members[0].scale, mixed.std(axis=0))
```

After training-only imputation and column selection, each logistic fit
proposes the square root of the average of its column variance and the
mean variance in that view. With all columns constant it uses unit scales.
This changes the effective regularization of `lr` and `elastic_net_lr`.
It requires at least one of these classifiers and leaves the Gaussian
and discriminant fits alone. The bundle stores the resulting scales.
There is no estimate from new rows.

By default (`protect_scale=True`), the classifier checks the proposed divisors
inside every training fold and again in the final fit.

1. Divide the training standard deviation of each varying column by its
   proposed divisor. If the median is below 0.5, use ordinary standardization
   for the whole view. Do the same if there are no residual degrees of freedom.
2. Among columns with a ratio below 0.5, preserve the ordinary scale for
   strong class signals. The screen uses the one-way F threshold at
   0.05 divided by the number of varying columns. It uses only this fit's
   training labels. Treat it as a heuristic. Correlation, repeated rows and
   feature selection can all affect the result.
3. Use the pooled divisors for the remaining columns.

Look in the fitted member's `"guard"` entry for `"action"`,
`"proposed_median_scaled_sd"`, `"at_risk_columns"` and
`"protected_signal_columns"`. A whole-view fallback can leave the last
count at zero. Set `protect_scale=False` to use the original pooling
formula throughout. Neither setting enables pooling by itself.

**Check the scale of the fitted inputs.** For each deployed logistic
member with variance pooling, `evidence_["logistic_scaling"]` reports
the number of columns and constants after imputation. It also gives
the largest column's share of total variance before scaling and the
minimum, median and maximum training standard deviations of nonconstant
columns after scaling. These four summaries are `None` if every column
is constant. They stay out of the inference bundle.

If one column accounts for nearly all the variance and the median
scaled standard deviation is close to zero, most columns have little
influence under regularization. Check the original units. For example,
combining areas, lengths and ratios in one variance pool makes the
fit depend on the chosen length unit. Use ordinary standardization
for such inputs. The statistics alone cannot tell whether units match.

When only the **ordering within each row** is meaningful, the existing
`WithinSampleAssayTransformer` in `tabnetics.pipeline.preprocessing` offers
midrank percentiles (`mode="rank"`) or their normal scores
(`mode="quantile"`). Apply it to comparable columns in the same order
before training and before prediction. A joint bundle expects the same
transformed inputs and does not include this separate preprocessing.
Ranks discard absolute levels. Ties and changes in feature coverage
can also change the scores.

## Check the value of a view

`tabnetics.classification.view_budget` takes matched training summaries. `priced_view` returns the price intervals where each measured option is competitive. `view_interaction` checks whether a two-classifier by two-view contrast survives the supplied errors. `omission_margin` tests source deletion. `minimax_budget` randomizes between two widths under opposing preferences in two regimes. Record the realized draw and use it only if randomization is permitted. `compensate_channel` projects a dropped linear term onto a retained term and intercept. A small residual can still change a decision near a tie.

For aligned blocks, `tabnetics.multiomics.controls` provides five checks.

- `shrink_disagreement` moves paired scores together under a per-row penalty. A confident but wrong block can weaken the other.
- `SourceAgreement` checks pooled and within-source covariance. Unsupported sources and sign reversals prevent transfer.
- `disagreement_floor` bounds total variation when class probabilities are only partly observed. Align class identifiers before comparison.
- `local_assignment` checks one-row changes and swaps of two assignments. Larger cycles can improve a locally stable assignment.
- `retained_direction` normalizes the observed projection. A zero projection has no direction. The unavailable coordinates cannot be reconstructed this way.

## Fit a blend on aligned out-of-fold predictions

Use `tabnetics.pipeline.guarded_blend`. Each matrix has rows in common training order and columns in common class order. The small tables below represent predictions already made by models that excluded their corresponding rows.

```python
from tabnetics.pipeline.guarded_blend import fit_specialist_blend

oof = {
    "base": [[0.6, 0.4], [0.4, 0.6], [0.5, 0.5], [0.5, 0.5]],
    "a": [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.4, 0.6]],
    "b": [[0.7, 0.3], [0.3, 0.7], [0.9, 0.1], [0.1, 0.9]],
}
fit = fit_specialist_blend(
    oof, [0, 1, 0, 1], backup="base", availability={"a": 0.9, "b": 0.8},
    dependence="worst", steps=8,
)
query = {"base": [[0.4, 0.6]], "a": [[0.3, 0.7]]}
p = fit.predict_proba(query, unavailable=("b",))
assert abs(p.sum() - 1) < 1e-12
```

The backup is mandatory. Declare two or three optional members and their marginal uptimes. The search evaluates up to cubic work in `steps` after forming a small matrix of inner products. `availability_risk` evaluates a fixed set of corrections. The worst-case calculation assumes one common availability distribution. It does not cover outages selected by the outcome. A fixed joint uptime is supported for two specialists. At prediction, explicitly declare every absence. Its weight returns to the backup.

`fit_family_blend` compares equal family mass and fitted nonnegative family mass. Divide the original mass among copies of a duplicated member. `fit_pair_correction` redistributes probability only within disjoint class pairs, using the conditional probability of each pair's first class. `protect_margin` retains the reference winner on rows above a declared gap. This retains confident errors too.

The fitted blend records store numerical weights and identifiers. For JSON round trips use `dataclasses.asdict` and the matching `SpecialistBlend`, `FamilyBlend` or `PairCorrection` constructor. Retain the component predictors, class order, legal outages and conditional models separately.

## Check deployment costs

Use `tabnetics.auto_router.controls` on a development collection that excludes the target source. `segment_support` checks proximity to segments between nearby descriptors while retaining any existing veto. `commission_probe` charges extra work and applies a harm limit. `completion_bounds` bounds a partial ledger under explicit limits on missing entries. `affine_guard` discounts a linear gain by descriptor error. `burst_capacity` sizes a reserve against measured demand. These checks require comparable cost units and an explicit fallback. They leave the packaged router unchanged.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
