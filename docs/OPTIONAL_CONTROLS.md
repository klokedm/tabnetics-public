---
title: Opt-in controls
nav_order: 17
has_children: true
---

# Opt-in controls

Use a control to test a specific assumption about the data, the fit or a decision. For example, when a few training sources dominate an imputation, cap their combined influence and measure both the resulting weights and the error on independently masked observations. A tighter cap can increase error.

These options leave the standard training pipeline, classifier roster and routing policy unchanged. Most are small functions or scikit-learn estimators. Some accept predictions or summary tables from a model you fit separately. They do not automatically share training state, class order or splits.

## Choose a starting point

| Task | Guide |
| --- | --- |
| Identify duplicate units, allocate folds, reweight or augment training rows | [Input checks and training rows](INPUT_CONTROLS.md) |
| Limit donor influence, fill missing values or rescale numeric columns | [Imputation and scaling](NUMERIC_CONTROLS.md) |
| Encode categories and distributions, construct terms or compress a matrix | [Encoding and representation](REPRESENTATION_CONTROLS.md) |
| Screen columns and combine rankings across method families | [Screening and selection](FEATURE_CONTROLS.md) |
| Fit a decision function under explicit geometric or optimization assumptions | [Decision-only classifiers](CLASSIFIER_CONTROLS.md) |
| Compare feature budgets and classifiers or combine their predictions | [Model choice and blending](SELECTION_CONTROLS.md) |
| Fit numeric outcomes and compare time-dependent risks | [Regression and survival controls](OUTCOME_CONTROLS.md) |
| Choose [cross-fitting or a reserve](DECISION_CONTROLS.md#calibrate-a-joint-classifier), study prediction sets or price a decision | [Calibration and decisions](DECISION_CONTROLS.md) |
| [Check batches for shift](DIAGNOSTIC_CONTROLS.md#have-the-inputs-or-predictions-changed), separate source effects or verify numerical replay | [Evaluation and replay](DIAGNOSTIC_CONTROLS.md) |

## Start with a matched comparison

1. Decide what must stay together, such as repeated measurements from the same unit. Set aside complete units for evaluation before learning missing values, encodings, columns or thresholds. If deployment is chronological, enforce that order too.
2. Keep the current pipeline and a simple full-input fit. Compare the same splits, class weighting, feature budget and training cost. Change one assumption at a time. Include the cost of rejected candidates and any fallback.
3. For choices that use out-of-fold predictions, train each component afresh inside each inner training partition. Verify that every required row has one held-out prediction in the same class order. Fit a selected recipe anew on the permitted training data.
4. Reserve separate data for calibration and any subsequent fitted risk rule. Record the applicable assumptions, unsupported rows, interventions and intended action before inspecting evaluation outcomes.
5. Check the property and its practical value separately. Report the original metric, the matched change and the worst affected groups. Preserve missing or unsupported results. A diagnostic computed from evaluation labels must never become a serving rule.

## Save what the prediction requires

Use a documented bundle loader when one is available. The feature masks and joint numeric predictor have dedicated loaders. Other options can require a fitted estimator, training summaries, external cost tables, group definitions or explicit class and feature order. A table of diagnostics is insufficient for replay. Keep potentially identifying state private and load serialized Python objects only from a trusted source in a compatible environment.

See [Using Tabnetics](USING.md), [outcome types](TASKS.md) and [risk control](RISK_CONTROL.md) for the corresponding end-to-end workflows.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
