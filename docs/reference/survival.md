---
title: Survival Analysis
nav_order: 11
parent: Reference
---

Single-event models, concordance and training-fold censoring estimates.

Package source: [`tabnetics.survival`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/survival)

## Package overview

Right-censored, single-event survival analysis.

## Stable exports

- `class CensoringKM` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/metrics.py#L77). Reverse Kaplan–Meier distribution learned exclusively on training rows.
- `class SurvivalTarget` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py#L134). Positive observed times with explicit 1=event and 0=right censored.
- `class TabneticsSurvival(OutcomeEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/survival.py#L28). Elastic-net Cox model on linear or per-feature quadratic terms.
- `def concordance_index(y, risk, *, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/metrics.py#L15). Harrell's C. A tied event precedes censoring at that time.

## Related modules

- `tabnetics.pipeline.survival` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/survival.py). Opt-in proportional hazards for an explicit right-censored endpoint.
- `tabnetics.pipeline.tasks` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/pipeline/tasks.py). Explicit task and metric contracts. Classification stays on DFFSClassifier.

## Module details

### `tabnetics.survival.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/__init__.py)

Right-censored, single-event survival analysis.

No top-level public symbols are exported directly from this module.

### `tabnetics.survival.cox`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/cox.py)

Weighted Breslow partial likelihood and elastic-net proportional hazards.

- `class RiskSets` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/cox.py#L9). Precompute tied failures once. Evaluate the loss in O(n p) without a risk matrix.

### `tabnetics.survival.metrics`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/metrics.py)

Weighted right-censored metrics with explicit train/test separation.

- `def concordance_index(y, risk, *, sample_weight = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/metrics.py#L15). Harrell's C. A tied event precedes censoring at that time.
- `def check_horizon(horizon)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/metrics.py#L66).
- `class CensoringKM` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/metrics.py#L77). Reverse Kaplan–Meier distribution learned exclusively on training rows.

### `tabnetics.survival.controls`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py)

Opt-in right-censored controls for tied times, borrowing and calibration.

- `class RiskTable` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L33).
- `def risk_table(y: SurvivalTarget, leaves = None, *, entry = None, sample_weight = None) -> RiskTable` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L41). Tabulate (entry, duration] risk mass by integer leaf and exact exit time.
- `class TieSpan` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L78).
- `def tie_span(y: SurvivalTarget, *, tolerance: float, entry = None, sample_weight = None) -> TieSpan` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L89). Bracket survival under all orders of recorded ties at the same time.
- `class Borrowing` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L109).
- `def pooled_hazard(at_risk, events, *, budget: float, cap: float | None = None) -> Borrowing` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L120). Greedily borrow mass in chronological order under a per-leaf L1 budget.
- `class CensorStress` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L195).
- `def censor_error(y: SurvivalTarget, censoring: CensoringKM, *, horizon: float, radius: float, budget: float, sample_weight = None) -> CensorStress` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L201). Screen a time on protected inner observations with an external radius.
- `def retime(hazards, *, fraction, censoring_support) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L235). Move a fraction of each second bin's failure mass to the first bin.
- `class Retiming` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L260).
- `def fit_retime(y: SurvivalTarget, hazards, times, censoring: CensoringKM, *, sample_weight = None) -> Retiming` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/controls.py#L272). Fit one forward fraction per pair on isolated calibration predictions.

### `tabnetics.survival.piecewise`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/piecewise.py)

A two-interval Cox model with a shared effect and a penalized change.

- `class Crossings` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/piecewise.py#L60).
- `def crossing(early, late, *, early_exposure: float, late_exposure: float) -> Crossings` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/piecewise.py#L68). Find opposing relative hazards and the cumulative exposure for a tie.
- `class PiecewiseCox(BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/survival/piecewise.py#L86). Right-censored Cox fit with a fixed change just after a landmark.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
