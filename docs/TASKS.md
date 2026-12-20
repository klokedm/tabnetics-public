---
title: Regression and Survival
nav_order: 3
---

# Opt-in regression and right-censored survival

Use `TabneticsRegressor` for one numeric response and `TabneticsSurvival` for
a single event with right censoring. Both estimators support scikit-learn
cloning. `DFFSClassifier` retains its existing default route. The immutable
`tabnetics.pipeline.TASKS` registry describes outcome types, model names,
dependencies and metric directions. Select a task explicitly. A column of
zeros and ones cannot tell the library whether it represents class labels,
measurements or event indicators.

## Working example

```python
import json

import numpy as np
from tabnetics.pipeline import (
    FitResamplingContext,
    ResamplingPolicy,
    SurvivalTarget,
    TabneticsRegressor,
    TabneticsSurvival,
    evaluate_task,
    load_outcome_bundle,
    paired_comparison,
)

rng = np.random.default_rng(42)
X = rng.normal(size=(120, 8))
y = X[:, 2] + rng.normal(size=len(X))
context = FitResamplingContext(
    n_rows=len(X),
    groups=tuple(np.repeat(np.arange(12), 10)),
    policy=ResamplingPolicy(kind="group", enforced_boundaries=("groups",)),
)
cv = {"resampling_context": context, "n_splits": 3}
ridge = evaluate_task(TabneticsRegressor(k=4), X, y, **cv)
tree = evaluate_task(TabneticsRegressor("tree", max_depth=3), X, y, **cv)
delta = paired_comparison(tree, ridge, "rmse")
point = ridge.refit.predict(X[:2])

failure = rng.exponential(10 * np.exp(-y))
followup = rng.uniform(2, 20, len(X))
endpoint = SurvivalTarget(np.minimum(failure, followup), failure <= followup)
report = evaluate_task(
    TabneticsSurvival("cox", k=4), X, endpoint, horizon=3.0, **cv
)
saved = json.dumps(report.refit.to_safe_bundle(), allow_nan=False)
replay = load_outcome_bundle(json.loads(saved))
risk = replay.predict_risk(X[:2])
curves = replay.predict_survival_function(X[:2], times=[0, 3, 5])
np.testing.assert_array_equal(risk, report.refit.predict_risk(X[:2]))
```

## Input, fitting and evaluation

- Supply a dense numeric array or a DataFrame. For a typed `DatasetSchema`,
  use continuous, count, binary or ordinal predictors. Supply the original
  input format and column order at inference. Keep groups, site IDs, times
  and target columns outside the predictors. Sparse matrices, categorical
  predictors and metadata roles require separate preprocessing.
  Supply numeric missing predictors as NaN. Masked arrays for predictors,
  targets or predictions and masked sample weights are rejected before splitting.
- DataFrame indices and any labeled target or weight indices must match
  `context.row_ids` in order. With arrays, pass persistent IDs in the context
  if rows can move. Positional IDs alone cannot detect an unlabeled permutation.
  Standalone metrics check Series indices against the target, including
  their order and scalar types. An unlabeled target uses positional IDs.
- Pass one finite nonnegative weight vector via `sample_weight` or the context.
  Bind weights before defining supplied splits. Each training partition needs
  at least two positive-weight rows. Fit computes weighted column means from
  observed entries, imputes missing values, standardizes and optionally selects
  `k` raw predictors. A fully missing training column gets mean zero. Zero
  variance gets scale one. Ties in importance preserve source order.
- Use `ResamplingPolicy(kind="blocked_temporal")` with `timestamps` for ordered
  data. For supplied folds use the corresponding `regression_cv` or
  `survival_cv` scope. Class stratification and class coverage are unsupported.
  Each evaluation fold fits a clone with its training context. By default
  `evaluate_task` fits a fresh final estimator on the full input after scoring.
  Set `refit=False` to skip this step. Choose recipes and horizons in advance.
  Tuning requires separate training-only splits.
- `report.to_record()` contains split and inference fingerprints, schema
  lineage, fold scores and final fit metadata. `paired_comparison` requires
  matching tasks, endpoint values, horizons, row identities, weights and split
  plans. Positive improvement favors the first estimator. Serialize
  `TaskError.to_dict()` for an unsupported attempt and preserve schema or
  resampling errors. Never retry a failed protected split as IID.
- `to_safe_bundle()` exports a finite JSON inference payload and SHA-256
  digest. The loader checks allowed model states, schema selection, tree
  edges, dimensions and baseline steps. The digest detects corruption.
  Authenticity requires a trusted digest or a signed external record. Keep
  training configuration and evaluation results separately for reproduction.

## Regression

Use a finite real vector as target. Models are `ridge`, `elastic_net` and
`tree` (maximum depth 1–16). Selection ranks absolute weighted covariance
with the standardized inputs. Prediction returns one number per row.
MAE, MSE and RMSE are minimized. R² is maximized and undefined on a
constant held-out target over positive-weight rows, where the score is
recorded as `None`.

For split-conformal intervals, set `interval_coverage=0.9`, optionally
`calibration_fraction=0.2`, then call `predict_interval(X)` for lower and upper
columns. Every fit including final refit first reserves a disjoint
`regression_calibration` holdout. Only the remaining rows train the point
model. The radius is the absolute residual of rank
`ceil((m+1) * interval_coverage)` among the `m` calibration observations.
Insufficient calibration rows and weighted intervals raise errors. Marginal
coverage depends on exchangeability. Preserving group or time boundaries
alone does not ensure coverage under distribution shift.

### BeyondArena

Add `--include-regression` to `tabnetics.benchmarks.beyondarena_plan` to
include an explicit CPU profile. For an already materialized artifact use

```sh
python -m tabnetics.benchmarks.beyondarena_local \
  --artifact-root "$ARTIFACT_ROOT" --backend tabnetics-regression \
  --max-workers 4 --out-csv "$OUTPUT_DIR/regression.csv"
```

This profile fits Ridge under the supplied outer split and existing
training-only benchmark preprocessing. It records a training-context
fingerprint, numeric schema fingerprint and model digest. Preserve the
benchmark preprocessing separately when replaying a model built on encoded
columns. Unsupported task and metric combinations produce explicit skip rows.
Existing classification profiles and the schema smoke backend retain their
task boundaries.

## Survival

`SurvivalTarget(duration, event)` requires positive finite times and aligned
binary indicators. One denotes a failure and zero denotes right censoring.
Competing events, left truncation, interval censoring and time-varying
predictors are outside this model.

Both models use SciPy L-BFGS-B on the weighted negative Cox partial log
likelihood per unit event mass plus
`alpha * (l1_ratio * ||beta||₁ + (1 - l1_ratio) * ||beta||₂² / 2)`.
Use positive `alpha` and `l1_ratio` in [0, 1]. Weights have frequency semantics.
Breslow risk sets include everyone observed at the event time, including
same-time censorings. `cox` uses standardized features. `cox_quadratic`
also includes their individual squares and still assumes proportional
hazards. Screening uses the largest absolute unpenalized score at zero
across a feature's basis terms.

`predict` and `predict_risk` return log-relative hazards. Higher scores indicate
earlier predicted failure. `predict_survival_function(X, times)` returns one
row per subject and one column per strictly increasing nonnegative time.
Curves use the right-continuous Breslow cumulative hazard. They start at one
and hold their last observed step beyond the final training event.

- Weighted Harrell concordance is maximized. Comparable pairs have an
  observed earlier failure or an event tied with a censoring. Equal risk earns
  half credit and tied failure times are excluded.
- Supply a positive `horizon` in the same units as duration to add an IPCW
  Brier score, which is minimized. Each fold estimates the censoring survival
  function G using reverse Kaplan–Meier on training rows. Events leave before
  censorings at a tie. A failure at T ≤ t contributes S(t)²/G(T−), a subject
  observed past t contributes (1−S(t))²/G(t), and earlier censorings contribute
  zero. Average over total held-out weight. The estimate assumes independent
  censoring. Horizons outside training follow-up or with zero G(t) fail.
  Standalone `concordance_index` and `CensoringKM` live in `tabnetics.survival`.

## Validation scope

The working example checks the interface on synthetic data. To assess a
new application, reserve independent evaluation rows before choosing the
model, feature budget or survival horizon. Split repeated observations by
subject. Record the event definition, time origin, units and censoring
mechanism for each cohort. Comparable discrimination does not establish
calibration at a particular horizon.

The survival model uses the [Cox proportional hazards model](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x).
For the prediction error under censoring, see
[Graf and colleagues](https://doi.org/10.1002/%28SICI%291097-0258%2819990915%2F30%2918%3A17%2F18%3C2529%3A%3AAID-SIM274%3E3.0.CO%3B2-5).
See [Using Tabnetics](USING.md) for the classification pipeline and
[the code map](VALIDATION_LAYOUT.md) for benchmark entry points.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
