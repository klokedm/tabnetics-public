---
title: Risk Control
nav_order: 4
---

# Conditional prediction sets and selective decisions

`RiskControlledDFFSClassifier` fits an optional policy around one portable
numeric logistic `DFFSClassifier`. It reserves raw calibration rows before
preprocessing, feature selection, tuning and classifier fitting. The fitted
child sees only the proper training partition. Its predictions must agree with
the safe logistic scorer on calibration rows. The scorer, class order and
thresholds are then fixed. Evaluation labels enter only `evaluate`.

## A complete fit and reload

The example uses generated data. Keep the final 100 rows aside for evaluation.

```python
import json

import numpy as np
from sklearn.datasets import make_classification
from tabnetics.pipeline import (
    DFFSClassifier,
    DFFSConfig,
    RiskControlledDFFSClassifier,
    RiskPolicy,
    load_safe_risk_bundle,
)

X, y = make_classification(
    n_samples=600, n_features=8, n_informative=6, n_redundant=0, random_state=4
)
config = DFFSConfig(
    fs_fraction=1.0,
    n_final_features=4,
    enabled_methods=("anova_f",),
    selection_strategy="legacy_voting",
    use_rank_prefilter=False,
    apply_cdf_transform=False,
    folding_method="none",
    stage2_ratio_augmentation_enabled=False,
    model_candidates=("lr",),
    include_elastic_net_model=False,
    include_rf_model=False,
    include_knn_model=False,
    include_svm_linear_model=False,
    include_dlda_model=False,
    include_nb_model=False,
)
policy = RiskPolicy(
    mode="prediction_set", alpha=0.1, min_stratum_size=10, random_state=7
)
model = RiskControlledDFFSClassifier(DFFSClassifier(config=config), policy=policy)
model.fit(X[:500], y[:500])
report = model.evaluate(X[500:], y[500:])
print(report["marginal"])

bundle = model.to_safe_bundle()
restored = load_safe_risk_bundle(json.dumps(bundle, allow_nan=False))
decision = restored.predict_selective(X[500:])
np.testing.assert_array_equal(
    decision.prediction_sets, model.predict_selective(X[500:]).prediction_sets
)
print(decision.classes[decision.prediction_sets[0]], decision.reasons[0])
```

The example leaves `assume_iid=False`, which requests empirical policies.
Unsupported model routes fail during fitting. Use strict feature alignment
and the portable median, scaler, positional selection and logistic route.
Existing split conformal, APS, RAPS, portfolios and ordinary DFFS behavior
are unchanged.

## Read the decision

- `predict` and `predict_proba` expose the ordinary fitted child.
  Use `predict_selective` to apply the policy.
- Each row of `prediction_sets` is a boolean mask in `classes` order.
  Accepted rows return their singleton label. An applied policy that returns
  zero or multiple classes abstains. The label is `None` and the reason
  identifies the cause.
- When `applied` is false, `labels` contains the ordinary decision and
  `abstained` is false. These fallback rows have an empty mask and status
  `not_available`. The fitted policy can apply to other rows in the batch.
- `calibration_` contains ordered class records, fitted score identity,
  training and calibration row digests, resolved split identity, resampling
  policy, threshold configuration, selected thresholds and reasons by
  stratum. A failed refit clears the previous result.

## Choose a policy before looking at outcomes

**Selective classification** uses `mode="selective"`. It stratifies by
the highest predicted probability, breaking ties in fitted class order.
It selects the lowest predeclared confidence threshold meeting
`target_risk` on at least `min_stratum_size` accepted calibration rows.
Acceptance includes equality. A lower score abstains. If no threshold
qualifies the ordinary decision applies.

With an explicitly assumed IID population, the unweighted label-independent
random holdout and fixed choices, the screen adds
`sqrt(log(S * K / confidence_delta) / (2 * n))` to the observed error
and caps it at one. Here `S` counts all calibrated group and predicted-class
combinations, `K` is the grid size and `n` counts accepted calibration rows
in the stratum. Conditional on the fixed scorer and stratum counts, the
one-sided Hoeffding bound and union bound cover selection across this family.
`iid_selective_risk` applies to the conditional error of accepted future
IID rows in qualified strata. It excludes fallbacks. Searching across
policies, model recipes or split seeds using the same calibration labels
invalidates this interpretation.

**Prediction sets** use `mode="prediction_set"`. For each possible true
class, sort its calibration scores `1 - p(true class)` and select the
one-based rank `ceil((n + 1) * (1 - alpha))`. If that rank exceeds the sample,
use the largest possible score of one. Include each candidate class whose
score is at most its threshold. If any class has insufficient support,
the entire serving group falls back. Under the same unweighted IID
conditions, `iid_mondrian_coverage` gives class and group conditional coverage
of at least `1 - alpha` for fresh observations in supported strata,
averaging over calibration and the next observation. This makes no
selective-error promise for singleton sets.

Both qualified statuses require `assume_iid=True` and the ordinary IID
resampling policy. The wrapper samples a label-blind permutation and
audits it with `resolve_assignment` because the general IID holdout
can auto-stratify. Other resampling policies use the named
`risk_calibration` holdout through `resolve_holdout`. Their policy metrics
remain empirical. A valid training split and at least two training classes
are required. An unseen target class at calibration or evaluation is an
error because it has no probability column.

## Protect patients independently of the serving group

An enforced boundary keeps a patient on one side of the raw split. A
serving group refines a class stratum. In this example each patient has
two observations from a single site.

```python
from tabnetics.pipeline import FitResamplingContext, ResamplingPolicy

def context(start, stop):
    rows = tuple(range(start, stop))
    return FitResamplingContext(
        n_rows=len(rows),
        row_ids=rows,
        patient_ids=tuple(i // 2 for i in rows),
        site_ids=tuple(i // 2 % 2 for i in rows),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)),
    )

grouped = RiskControlledDFFSClassifier(
    DFFSClassifier(config=config),
    policy=RiskPolicy(group_axis="site_ids", min_stratum_size=5),
)
grouped.fit(X[:500], y[:500], resampling_context=context(0, 500))
held_out = context(500, 600)
result = grouped.predict_selective(X[500:], groups=held_out.site_ids)
by_site = grouped.evaluate(X[500:], y[500:], evaluation_context=held_out)
print(by_site["fallback_counts"])
```

Use globally unique row IDs across fit and evaluation. The fitted wrapper
requires an evaluation context when the fit used one. It rejects repeated
row IDs and overlap on enforced boundaries. Repeated patients in the fit
require a patient boundary. Supported serving axes are `site_ids`,
`batch_ids` and `groups`. `cohort_ids` uses the context's `groups` vector.
An axis cannot also be its own enforced boundary. Missing calibration
group IDs are invalid. At inference missing, unknown or under-supported
groups produce explicit fallback reasons. There is no cross-group pooling.

When passing indexed frames or Series, keep the same unique, ordered,
type-preserving row IDs on features, responses and serving groups. Explicit
contexts must carry the same IDs. Without a context the fit uses the first
available index for its split digests and keeps hashed identities to reject
overlap. Such fits require indexed evaluation data or an explicit evaluation
context. Plain arrays are positional, so the caller must maintain their order. Masked arrays and contexts with sample
weights are unsupported in calibration and evaluation. Use ordinary missing
feature values where the underlying scorer supports imputation.

## Optional covariate shift

Use a separate label-free density ratio source trained on proper-training
covariates with an independently available target reference. Exclude calibration
and evaluation rows from fitting that source. Record its own artifact digest.
The expected ratio is target over source covariate density, with unchanged
conditional labels and target support inside source support. These assumptions
exclude label shift and arbitrary changes in the outcome mechanism.

Call `model.calibration_split(X_train, y_train, resampling_context=ctx)`
before fitting. Use its `train_indices` for the external source and obtain
positive finite ratios in exactly its `calibration_indices` order. If ratios
are a Series, its index must contain the corresponding original row IDs in
that order. Then call
`split.bind_ratios(ratios, estimator_sha256=digest, trained_without_labels=True, trained_without_evaluation_rows=True)`
and pass the returned `DensityRatioProvenance` as `density_ratio` to
`fit` on the same input and context. The flags are caller attestations.
The wrapper checks ordered row, feature schema, context and ratio digests.

Choose `clip_min`, `clip_max`, `minimum_overlap` and
`minimum_effective_sample_size` in advance. The diagnostics record the
fraction originally inside the clipping interval and the effective size
`sum(w)^2 / sum(w^2)` after clipping. Checks apply overall, within strata
and to each accepted subset used for selective scoring. Low overlap
causes fallback. Invalid ratios or mismatched provenance raise errors.
The selective screen uses weighted error. Weighted sets use a cumulative
mass threshold of `(1 - alpha) * (sum(w) + clip_max)`, reserving the
maximum clipped query mass at infinity. This can yield full sets.
Weighted policies are always empirical.

## Evaluate and store safely

`evaluate` reports marginal and per-stratum results. Coverage is the
fraction accepted by the policy among all evaluated rows. Set coverage
and mean set size use applied rows only. Selective risk uses accepted
rows only. Empty denominators return `None`. One-sided pointwise
Clopper–Pearson lower limits use `confidence_delta` and require fresh
independent IID evaluation for confidence interpretation. Treat them as
descriptive under dependence or shift. Worst recall uses represented
true classes. Paired harms count correct ordinary decisions lost by the
policy, including abstentions. Gains count corrected ordinary errors.

The JSON bundle retains no row-level scores, labels, group IDs or weights.
It includes fitted coefficients, aggregate metadata and hashed group keys
that can identify low-cardinality groups. Restrict its distribution.
The loader checks the child digest, model descriptor, class order, split
bindings, evidence and thresholds. Internal hashes establish consistency.
To detect a fully rewritten bundle, keep its `bundle["integrity"]["sha256"]`
in a trusted store and pass it to the loader as `expected_sha256`.
A reloaded inference model has no individual training identities.
Its `evaluate` requires the caller to establish evaluation separation,
as does fitting without explicit row IDs.

The design draws on [Tibshirani et al.](https://arxiv.org/abs/1904.06019)
for covariate-shift weighting and [Bates et al.](https://arxiv.org/abs/2101.02703)
for calibrating risk with an upper confidence bound.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
