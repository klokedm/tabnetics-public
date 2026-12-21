---
title: Evaluation and replay
nav_order: 26
parent: Opt-in controls
---

# Evaluation and replay

Keep evaluation outcomes outside model selection. Match every comparison on the same observations, class order, weights and output scale. Use the independent sampling unit for uncertainty. Repeated folds and rows from the same source can be dependent.

## Have the inputs or predictions changed?

Compare two disjoint batches scored by the same frozen model. Reserve the reference before fitting, calibration and policy selection. No outcomes are needed. This example uses a fixed sigmoid score. In the new batch, one feature moves beyond its previous range and another is mostly missing.

```python
import numpy as np
from scipy.special import expit
from tabnetics.pipeline import assess_batch_shift

def score(x):
    p = expit(18 * x[:, 0])
    return np.column_stack((1 - p, p))

rng = np.random.default_rng(42)
reference = rng.uniform(-1, 1, (40, 2))
query = rng.uniform(-1, 1, (40, 2))
query[:, 0] += 3
query[:32, 1] = np.nan

report = assess_batch_shift(
    reference, query,
    reference_proba=score(reference), query_proba=score(query),
)
assert report["shift_detected"]
assert report["values"]["top"][0]["column"] == 0
assert report["missingness"]["top"][0]["column"] == 1
assert report["predictions"]["query"]["saturated"]
```

With a fitted classifier, supply its `predict_proba` outputs on each batch, or omit both to compare inputs alone. Keep numeric features and classes in the same order. Named input columns must be distinct nonempty strings. Indexed inputs and probabilities must agree on row order. Use distinct scalar row IDs across batches. Unnamed zero-based default indexes are treated as positions. Arrays carry no class or row identities. The caller must prevent overlap, duplicate units and changes of schema or preprocessing.

**Statistical tests.** For each column, pool its observed values and compare fractions below splits nearest the pooled quartiles. Keep tied values together. The same procedure applies to each probability column. Test the missing fraction on all rows separately. When recording depends on the value, a change in recording can also shift the observed distribution.

Sample independent units from a fixed distribution within each batch. If a tested distribution is the same across batches, the reference event count conditional on the pooled count and sample sizes has a hypergeometric distribution. Double the smaller inclusive tail and cap at one. Bonferroni divides `alpha` (default 0.05) equally among the two or three families, then across all declared columns in each family and all three quartile comparisons for values and probabilities. Even skipped columns and coincident cuts count toward this adjustment.

- `values`, `missingness` and optional `probabilities` report tested and flagged **column counts**, the minimum adjusted p-value and up to five flagged columns ordered by adjusted p-value then zero-based position. Fractions use the same event in both batches. Sorting costs O(p n log n) for p columns and n pooled rows, with columns processed in blocks.
- A comparison requires `min_samples` rows per batch (default 10), counting only observed measurements for a value test. `status` is `tested`, `partial` or `insufficient`. If no comparison can run, `shift_detected` is `None`. A `False` result means the tested columns had no rejection. Short batches, many columns, changes between cuts and changes in dependence can all hide drift.

**Descriptive warnings.** In each prediction summary, `dominant` indicates that one class received at least `collapse_fraction` of argmax decisions (default 0.95). Ties go to the first class in order. `saturated` uses the same fraction of rows with maximum probability at least `1 - 1e-12`. Both flags are `None` below the row minimum. Check both summaries since a model or population can be this concentrated even under stable conditions.

Control the error budget separately for repeated monitoring. Related rows require an independent analysis unit. Investigate alarms before acting. These checks cannot identify the cause of drift or detect a pure change in outcomes given fixed inputs. Evaluate fresh labels before revising a model or decision threshold.

## Where does the score come from?

A binary score can separate sources while failing to rank any two observations within a source. The example uses a constant score per source and different class frequencies.

```python
from tabnetics.validation.diagnostics import source_auc, selection_regret

y = [0, 0, 0, 1, 0, 1, 1, 1]
result = source_auc(y, [0.1] * 4 + [0.9] * 4, ["a"] * 4 + ["b"] * 4)
assert result["pooled"] > result["within"] == 0.5

report = selection_regret(
    {"full": 0.25, "small": 0.24, "other": 0.22, "failed": None},
    reference="full", selected="small", deployed_loss=0.26,
)
assert report["available_gain"] > 0 and report["realized_gain"] < 0
```

`tabnetics.validation.diagnostics` provides five separate checks.

- `source_auc` uses product weights for positive and negative pairs and half credit on ties. Compare the pooled score, within-source pair average, equal-source average and cross-source pairs. An unsupported comparison returns `None`. Sorting costs roughly O(n log n). The optional table needs quadratic storage in source count.
- `auc_interval` moves positive and negative scores to opposite endpoints. The extremes are attainable for independently variable intervals. Linked perturbations can make them conservative.
- `accuracy_sensitivity` bounds the difference in ordinary binary accuracy after a limited number of label flips. Balanced accuracy and multiclass loss require different calculations.
- `selection_regret` separates the best available retrospective gain, the loss from choosing a candidate and the loss from executing that choice. Include failures as `None`. The retrospective best requires evaluation labels and is unavailable for routing.
- `harm_tail` reports the largest matched loss increases, their row indices and a threshold check. Choose k in advance. Average repeated seeds per task before treating tasks as comparison units.

## Can inference do less work?

`tabnetics.pipeline.replay_checks` operates on trusted numerical parameters that have already been decoded. The following example permits an early exit only for a hard class label. The full probability calculation always evaluates both members.

```python
import numpy as np
from tabnetics.pipeline.replay_checks import LinearHead, linear_ensemble

features, classes = ("x",), ("left", "right")
heads = [
    LinearHead(features, classes, ((4.0,),), (0.0,)),
    LinearHead(features, classes, ((-1.0,),), (0.0,)),
]
args = dict(features=features, classes=classes)
X = [[-2.0], [0.0], [2.0]]
labels, steps = linear_ensemble(X, heads, [0.8, 0.2], output="labels", **args)
p, complete = linear_ensemble(X, heads, [0.8, 0.2], **args)
np.testing.assert_array_equal(labels, np.asarray(classes)[p.argmax(axis=1)])
assert steps.tolist() == [1, 2, 1] and complete.tolist() == [2, 2, 2]
```

All members must pass validation. For finite linear logits and convex weights, a strict lead larger than the maximum remaining mass and numerical allowance fixes the label. Ties need the remaining members. Measure elapsed time as well as member counts. A vectorized full pass can be cheaper for a small batch.

`transport_affine` converts an affine head between two `Coordinates` records. Feature order and the full input identity, including units, encoding, masks and fills, must match. `affine_swap` computes the signed change from exchanging two affine operations. `stored_correction` checks an additive correction against absolute rounding budgets. `reachable_leaves` traverses a binary tree under bounded errors. The left branch includes the threshold. Multiple uses of a feature can yield a conservative set of leaves. Worst-case work visits the full tree.

## Attribute a matched change

`tabnetics.validation.explanations` separates refit comparisons from fixed-score arithmetic.

```python
from math import isclose
from tabnetics.validation.explanations import crossed_effects, allocate_credit

effects = crossed_effects([[0.72, 0.74], [0.73, 0.78]])
assert isclose(effects["view"] + effects["head"], effects["total"])
credit = allocate_credit(effects["view"], [2, 1])
assert isclose(credit.sum(), effects["view"])
```

Rows represent old and new views, columns old and new heads. `crossed_effects` requires all four matched refits. It splits the change by averaging the two orders and reports their interaction separately. `allocate_credit` distributes one fixed effect by declared shares. Multiple copies of a feature should share its original mass.

`missing_paths` separates an observed linear contribution from the recording indicator and fill effect. `permutation_movement` compares movement under the same complete donor permutation. Estimate the proxy on training observations and restrict exchanges to legal units. `coalition_interval` keeps unresolved terms in the denominator of a fixed weighted game and bounds their contribution. The caller must specify admissible interventions and valid bounds. These summaries describe the supplied score and comparison. They do not establish causal effects.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
