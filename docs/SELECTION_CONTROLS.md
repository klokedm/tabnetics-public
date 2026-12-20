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

Pass a `ComparisonRule` to `selection_rule` with `blend=False`. The reference defaults to `lr/full` and must have complete predictions. Review training evidence separately from results on untouched data.

| Rule | Required information and interpretation |
| --- | --- |
| `source_shift` | Score balanced accuracy within each source, then subtract `moved_mass` times the observed range of gains from the mean gain. This conservative bound covers redistribution within those sources. |
| `omit_source` | Compare a narrower input of the same classifier against its full input after leaving each source out of the average in turn. This changes the evaluation weights without retraining. |
| `cycle` | Compare the reference and the two strongest challengers by signed fold wins. A tie for first place, too few finalists or excess cycle energy keeps the reference. |
| `outage` | Supply `outage_rate` and `fallback_penalty` in the same utility convention as the measured gain. The fallback needs its own approval and implementation. |
| `column_price` | Supply a nonnegative `column_price` to charge each column against mean training loss. This represents a linear width cost. Use measured resource costs separately when they differ. |

For the first two rules pass protected sources as `groups` or in a `FitResamplingContext`. Protected `site_ids` take precedence over context groups. Every source must contain all classes. Use this comparison only if the groups describe the sources in the question. A repeated-row identifier need not be a deployment source. A source previously unseen at training time falls outside the bound.

For simpler comparisons use `"mean"`, `"paired"` or `"paired_prefer_full"`. These accept the existing optional two-member blend. The functions `plateau_choice` and `switching_gap` in `tabnetics.classification.comparison` are separate diagnostics. A local quadratic on a symmetric log grid gives a bound for that interpolant. Per-row losses can quantify the maximum opportunity for switching, but the winning row labels cannot be used at inference.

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
