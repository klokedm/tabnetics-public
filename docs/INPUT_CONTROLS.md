---
title: Input checks and training rows
nav_order: 18
parent: Opt-in controls
---

# Training data controls

Use these optional functions **after fixing the training partition**. Recompute them for each inner training fold used for tuning. Keep evaluation rows, outcomes and calibration data outside the input arrays. The functions return local row indices, diagnostics or weighted training arrays. They never add an inference transform or change the default pipeline.

Use finite dense numeric data and aligned row vectors. Positions are zero-based. Named inputs with row indices must have unique, matching indices. Keep each declared identity consistent across the arrays. An ID based on equal feature values describes indistinguishable records only. Use actual patient or other unit IDs when the boundary is defined by those identities.

## Audit measurement and support

The functions in `tabnetics.pipeline.input_audit` leave the data intact.

| Function | What it checks | Limits and cost |
| --- | --- | --- |
| `resolution_components` | Counts connected components of closed measurement intervals. Touching and nested intervals stay connected. | Supply observed values and a nonnegative resolution radius per reading or one shared radius. Sorting costs O(n log n). Outward rounding can merge a very small gap. |
| `missing_direction` | Compares two missing rates under simultaneous adverse flag errors. Returns +1 for higher in the first source, −1 for higher in the second and zero when unresolved. | Supply missing counts, totals and error budgets. Equality is unresolved. Constant time after counting. |
| `alias_check` | Compares the residual variance of a linear fit with a declared noise floor on two separate training subsets. | Pass a two-column matrix and a boolean `confirm` vector separating whole units. At least three rows per subset are required. Insufficient variation yields `suspected=None`. Review the measurement semantics before dropping columns. Linear time. |
| `source_support` | Groups row mass by source, then reports effective counts and the smallest count after one source deletion. | Split a source's weight across its copies. Deletion is unresolved for a single source. Sorting IDs costs O(n log n), followed by linear scans. |
| `zero_variance_range` | Bounds weighted population variance over a continuous range of included zero mass. | Use raw readings where the zeros have ambiguous status. All-zero input yields `None`. Linear time. |

```python
from tabnetics.pipeline.input_audit import missing_direction, source_support

direction = missing_direction(4, 10, 1, 10, errors_a=2, errors_b=1)
assert direction == 0
report = source_support(["a", "a", "b"], sample_weight=[0.5, 0.5, 1])
assert report["effective"] == 2 and report["deletion_min"] == 1
```

## Allocate whole training components

Build a `FitResamplingContext` **for the legal training pool**. The functions in `tabnetics.pipeline.training_allocation` use the connected components of its enforced identity fields. They do not infer protected fields. Row costs, mass axes and inclusion probabilities have separate meanings and must be provided explicitly when relevant. The existing split validator remains responsible for the evaluation boundary.

```python
from tabnetics.pipeline.resampling import FitResamplingContext, ResamplingPolicy
from tabnetics.pipeline.training_allocation import midpoint_sample, embargo_mask

context = FitResamplingContext(
    6, groups=[0, 0, 1, 1, 2, 2],
    policy=ResamplingPolicy(kind="group", enforced_boundaries=("groups",)),
)
rows, cost = midpoint_sample(context, 0.5, costs=[1, 1, 2, 2, 1, 1], seed=7)
assert cost["spent"] <= 8
keep = embargo_mask(
    context, [1, 2, 3, 4, 5, 6], forward_error=1, horizon=2,
    first_evaluation=10, backward_error=1,
)
assert keep.tolist() == [True, True, True, True, False, False]
```

- `midpoint_sample` freezes seeded component order within each stratum. A component enters at its cumulative cost midpoint. Keep the seed, strata and costs fixed for nested prefixes. A global `cap` can truncate the prefix and leave budget unused. Inspect `uncapped`, `spent` and `removed`. Use a small set of strata. The implementation scans components once per stratum and sorts selected priorities.
- `repair_folds` starts from legal contiguous fold IDs. Each axis is a nonnegative row contribution to an equal-fold target. A move must lower the weighted squared error, respect each row's `allowed` destinations and preserve required class coverage. Supply `labels` when coverage is required. Each sweep evaluates components against folds and axes. Check `target_met` even after a local stop.
- `embargo_mask` keeps a component only if every latest measurement plus forward error and outcome horizon precedes the first evaluation time minus backward error. Use common numeric time units and finite release bounds. Equality fails. The linear scan compares the supplied machine numbers as exact fractions.
- `pattern_folds` uses a two-coordinate recording descriptor per component to break size ties by determinant gain. Each component examines all eligible folds after sorting by size. Verify class counts separately. This allocator declines policies requiring class coverage.
- `sample_unit_pairs` draws whole components independently and returns retained edge positions and inverse inclusion weights. Internal pairs use one inclusion probability and cross-component pairs use the product. Cost is linear in units and edges after grouping. Only totals over a fixed graph have this expectation. Fixed-size sampling needs its own joint probabilities.

Allocation and repair decline fixed or chronological plans. Apply timing checks as an additional restriction to the training side and handle an empty result explicitly.

## Balance original training mass

Use `tabnetics.pipeline.training_weights` with an estimator that honors `sample_weight`. Retain the original identities, input weights and resulting vector. The controls measure balance under declared assumptions and establish no causal effect.

- `exchange_mass` moves weight between eligible same-class units. Each row represents one unit. Supply desired totals in `target` and a nonnegative transfer penalty. Floors and ceilings constrain both endpoints. Each edge scans the declared axes.
- `view_mass` divides each unit's declared total among views in proportion to reliability, then among copies of each view. Repeat the declared reliability and unit total on each corresponding row. Exact duplicate losses have identical pooled influence. Grouping by unit and view costs O(n log n).
- `limit_concentration` interpolates a target vector toward uniform weights within one class. Supply a cap on the sum of squared weights in the original mass units. A cap below the uniform cost is infeasible. This linear scan preserves total mass. Another allocation at equal effective count may leave less imbalance.
- `match_mass` returns the adverse optimum on each proposed edge given its advantage, uncertainty radius and positive penalty. Zero means unmatched. The linear calculation precedes any reconciliation of shared donors.
- `repair_association` adjusts a positive two-class, two-source table while preserving both margins. The `floor_fraction` protects a fraction of each input weight. A structural zero is unsupported. Inspect the remaining cross-product defect. Cost is linear after identifying the four cells.

## Augment with traceable weights

All functions in `tabnetics.pipeline.training_augmentation` require original unit IDs. Resolve the training split **before** computing neighbors, prototypes, residuals or pilot coefficients. Supply disjoint pairs of local row indices to interpolation methods. Never split the resulting rows into new independent evaluation units.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from tabnetics.pipeline.training_augmentation import contract_pairs
from tabnetics.pipeline.training_weights import view_mass

X = np.array([[0.0], [0.2], [1.0], [1.0], [1.3]])
y = np.array([0, 0, 1, 1, 1])
units = [0, 1, 2, 2, 3]
w, info = view_mass(units, [0, 0, 0, 0, 0])
batch = contract_pairs(
    X, y, [[0, 1], [2, 4]], units=units,
    sample_weight=w, shrink=0.5, fraction=0.5,
)
charged = np.bincount(batch.ancestors.ravel(), weights=batch.debits.ravel())
np.testing.assert_allclose(charged, w)
model = LogisticRegression().fit(batch.X, batch.y, sample_weight=batch.sample_weight)
```

Each output row has two original positions in `ancestors` and corresponding contributions in `debits`. Use `batch.unit_ids[batch.ancestors]` to recover their original identities. Single-parent views repeat their ancestor with a zero second debit. The independent unit count stays fixed.

| Function | Constraint | Cost and failure mode |
| --- | --- | --- |
| `contract_pairs` | Redistributes equal portions of same-class pair mass around the original mean. | Linear in pair coordinates. Full replacement also checks within-class affine rank by matrix decomposition. Preserved rank alone cannot ensure preserved signal. |
| `quadratic_mix` | Bounds chord error for a supplied scalar quadratic logit matrix. Labels are class distributions in contiguous code order. | Dense matrix products cost O(d²) per edge. Use a soft-target estimator for mixed labels. The bound does not certify arbitrary nonlinear predictions. |
| `protected_jitter` | Adds opposite perturbations preserving one linear contrast in two columns. Both directions share a box limit. | Linear in rows for the contrast check. Zero directions are unsupported. Recheck invariance after any further transformation. |
| `prototype_mix` | Both endpoints must clear the squared-distance margin against all fixed rival means. | Each edge scans classes and coordinates. A rival observation may still lie at the midpoint. |
| `residual_orbit` | Generates four quarter-turns of an identified isotropic nuisance residual around the fixed signal. | Four views per row. Requires two observed residual coordinates and an explicit isotropy declaration. Avoid this transformation when orientation affects the label. |

These functions are stateless and training-only. Reproduce a run with the same ordered training data, metadata, proposals and parameters. Persist the fitted downstream model and any inference preprocessing separately. No training diagnostics, synthetic data or resampling context are required for prediction.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
