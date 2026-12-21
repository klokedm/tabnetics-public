---
title: Home
nav_order: 1
nav_exclude: false
---

# Tabnetics

A Python toolkit for **high-dimensional, low-sample-size (HDLSS)** tabular classification. Tabnetics grew out of the review paper [*Machine learning on small size samples: A synthetic knowledge synthesis*](https://doi.org/10.1177/00368504211029777), which provided the library's initial theoretical background for small-sample learning. The library combines distribution-aware preprocessing, portfolio-based feature selection, and game-theoretic method aggregation into a single pipeline designed for settings where `p >> n`.

**Homepage:** [tabnetics.org](https://tabnetics.org)

```bash
pip install tabnetics
```

Tabnetics 2.2 installs the classical pipeline and boosted-tree backends by default. Install `tabnetics[deep]` for PyTorch and the official TabM and RealMLP-TD backends. The `full` extra also includes the TabPFN comparator.

Leakage-safe training balancing is also opt-in: install
`pip install "tabnetics[balancing]"` and select one of `smote`,
`propensity_match`, `random_over`, or `random_under` through
`TrainingBalanceConfig`. The default remains `none`; validation/test rows are
never resampled. See the [usage guide](https://tabnetics.org/USING.html#training-class-balancing).

Licensed under [Apache 2.0](https://github.com/klokedm/tabnetics-public/blob/main/LICENSE).

Tabnetics depends on several third-party libraries with separate licenses and use terms. Those upstream terms still apply when you install or enable the related Tabnetics feature. Review [Third-party integrations and licenses](https://tabnetics.org/USING.html#third-party-integrations-and-licenses) before using the packaged dependencies or the `full` extra.

## Documentation map

- [Using Tabnetics](USING.md) for end-to-end usage, CSV workflows, benchmarks, multi-omics examples, and third-party integration/license notes.
- [Joint feature and classifier selection](USING.md#joint-feature-and-classifier-selection) for comparing reduced and full inputs on common training folds.
- [Regression and survival](TASKS.md) for numeric outcomes, right censoring, evaluation and model replay.
- [Risk control](RISK_CONTROL.md) for separate calibration rows, prediction sets and abstention.
- [Opt-in controls](OPTIONAL_CONTROLS.md) for the assumptions, costs and examples behind individual training and inference options.
- [Validation code map](VALIDATION_LAYOUT.md) for dataset loading, benchmark options and validation reports.
- [Auto Router](AUTO_ROUTER.md) for the default V25 router model, rationale, usage, and evidence summary.
- [Methods and References](BACKGROUND.md) for MNPO positioning, implemented methods, and literature anchors.
- [Benchmark Results](RESULTS.md) for validation summaries and dataset provenance.
- [Tabnetics Diakrino Results](TABENTICS_DIAKRINO_RESULTS.md) for the paired feature-ranking campaign and its scope.
- [Results Browser](results-browser.md) for interactive filtering, charts, and result tables backed by static browser-side data bundles.
- [Profile Config Browser](profile-configs.md) for the fixed settings, observed run-time variations, and seed sets behind each published profile.
- [Browser Data Guide](results-browser-data.md) for the campaign, family, and dataset catalog behind the browser filters.
- [How It Works](how-it-works.md) for the module-level flow across the library.
- [Reference](reference/index.md) for AST-derived package and API summaries.

**Contact:** [marko@tabnetics.org](mailto:marko@tabnetics.org) &ensp;|&ensp; **[Discussions](https://github.com/klokedm/tabnetics-public/discussions)**

## What's new in 2.2.1

Three safeguards now run by default when you choose the corresponding joint classifier options. `DFFSClassifier` keeps its eight default classifiers and selection rule. Plain `JointViewClassifier` fits still use ordinary scaling and a single model without calibration.

- **Probability calibration.** [Cross-fit the complete search](DECISION_CONTROLS.md#fit-the-final-classifier-on-all-training-units) to use all training rows in the final fit, or reserve independent calibration units. Cross-fitting uses `method="guarded"` to limit uncertain adjustments. Calibration preserves the fitted classifier's winning class. Probability thresholds and rankings can change.
- **Class recall.** [Both blend modes](SELECTION_CONTROLS.md#protect-class-recall-when-blending) keep the single winner if a proposed mixture loses more than half of its correct out-of-fold predictions in any class. An equal blend can therefore end up using only the challenger. Check `weights_` after fitting.
- **Logistic scaling.** If you request [variance pooling](SELECTION_CONTROLS.md#limit-amplification-of-nearly-constant-measurements), training folds check whether pooling would suppress most columns or a strong class signal. Use ordinary scaling for measurements in unrelated units.

Use [log scores](USING.md#ranking-when-probabilities-saturate) to inspect extreme predictions and [compare batches](DIAGNOSTIC_CONTROLS.md#have-the-inputs-or-predictions-changed) to check for shifts in inputs, missingness and predicted probabilities.

**Upgrading.** To reproduce earlier choices on refit, set `method="pooled"` on the cross-fitted wrapper and `protect_recall=False` or `protect_scale=False` on the joint estimator as applicable. Existing JSON bundles retain their fitted weights and scales. Check decisions, probability loss and ranking on independent data before deploying a refit.

## What's new in 2.2.0

Tabnetics now supports regression and right-censored survival alongside classification. Existing `DFFSClassifier` workflows keep the same default classifier list and selection rule. All new methods are opt-in.

- **Numeric and time-to-event outcomes.** Fit `TabneticsRegressor` or `TabneticsSurvival`, compare models on the same held-out groups and export supported predictors for replay. [Outcome guide](TASKS.md)
- **Classifier choice.** Try diagonal shrinkage or RBF kernel ridge, allocate a fixed search budget among eligible models and [compare classifiers on the same folds](USING.md#comparing-classifiers-on-the-same-folds). [JointViewClassifier](USING.md#joint-feature-and-classifier-selection) compares full and reduced inputs and can blend two models when their out-of-fold predictions support it.
- **Uncertainty and decisions.** Reserve calibration rows for [prediction sets or abstention](RISK_CONTROL.md). When review capacity is limited, [allocate reviews by expected savings](DECISION_CONTROLS.md#allocate-a-fixed-number-of-reviews) using your own error costs.
- **Training and inference checks.** The [opt-in guides](OPTIONAL_CONTROLS.md) cover missing values, correlated rankings, calibration, source effects and numerical replay. Each guide explains when the method applies and what it cannot guarantee.

This release also fixes parallel feature-selection reproducibility and keeps training callbacks and scoring caches out of saved classifiers. Recheck saved models and decision thresholds on representative inputs when upgrading.

## What's new in 2.1.0

The new methods are opt-in. The default feature selection and classifier settings stay the same.

- **Small feature budgets.** [Pair coverage](https://tabnetics.org/USING.html#pair-coverage) prioritizes columns that distinguish class pairs missed by earlier choices. Use `PairCoverageSelector` on its own, before correlation filtering or at the final feature cap. The guide also shows how to classify by rank and blend full and selected logistic models.
- **Binary ranking with missing values.** [Fit a ranking pipeline](https://tabnetics.org/USING.html#binary-ranking-with-missing-values) with `ObservedGaussianizer` and `HodgeRankClassifier`. Use `roc_auc_after_deletion` to see how much each evaluation row affects ROC AUC with scores held fixed. Fitted ranking pipelines retain training values and need the same access controls as the data.
- **SVC migration.** Probability-enabled SVCs now fit sigmoid calibration on out-of-fold margins. Direct SVCs keep their native label predictions. Probabilities, threshold decisions and soft votes can change on refit. [Review the migration guide](https://tabnetics.org/USING.html#svc-probabilities-and-migration) before upgrading saved models.

## What's new in 2.0.0

**Migration from 1.6.** The 2.0 API removes the Diakrino classifier, learned selectors, configuration fields and CLI flags. For existing Diakrino checkpoint workflows, install `tabnetics==1.6.0` in a separate environment and follow the 1.6 usage guide. Workflows using the official TabM or RealMLP-TD adapters should install the `deep` extra. [Tabnetics 1.6 usage guide](https://github.com/klokedm/tabnetics-public/blob/v1.6.0/USING.md)

**Classical pipeline.** The default pipeline can add up to ten mRMR-JMI features after core selection, subject to the feature cap. Set `DFFSConfig(fs_augmentation_ranker="")` to disable these additions. This release fixes Stage-2 scoring and tie-breaking, fold-local feature lineage and selector handling for string labels. D-vine fit reuse and lower-memory HSIC Lasso are available as opt-in configurations.

## What's new in 1.6.0

**Grouped feature correlation and cross-fitted stacking, both opt-in.** Tabnetics 1.6.0 adds a bounded-memory grouped-correlation prefilter for feature schemas with known correlated groups, preserving protected features and recording a reproducible fitted identity. It also adds cross-fitted, probability-validated stacking for eligible pipeline members, with a safe fixed-baseline fallback whenever the stacking contract cannot be met. Neither capability changes the production default profile: enable them explicitly through the relevant pipeline configuration and validate them for your data.

## What's new in 1.5.0

**Historical Diakrino sidecar.** Tabnetics 1.5.0 introduced Diakrino (from the Greek *διακρίνω*, “to discern”), a roughly 279M-parameter transformer. Its joint path used up to 256 support rows to rank chunks of up to 1,024 features. The 1.x package included the opt-in sidecar under `tabnetics.classification`. Gated weights were distributed separately. [Hugging Face model](https://huggingface.co/klokedm/tabnetics-diakrino)

Follow-up experiments compared its rankings with classical selectors in the same augmentation slot and tested recovery of planted signal in real HDLSS data. Neither experiment established a ranking advantage. The original integration and replay instructions now live in the 1.x archive. [Diakrino campaign results](TABENTICS_DIAKRINO_RESULTS.md)

**Pre-trained on EuroHPC MareNostrum 5.** Part of the model was pre-trained on the EuroHPC supercomputer MareNostrum 5 at the Barcelona Supercomputing Center; see [Acknowledgements](#acknowledgements).

## What's new in 1.1.0

**Packaged auto router, explicit opt-in.** Tabnetics ships the V25 calibrated score-router inside the package. Enable it with `DFFSConfig(auto_router_enabled=True)` to compute training-data descriptors, predict balanced accuracy and macro-F1 for supported candidate profiles, and apply its calibrated policy before the pipeline starts. No network download is required. The default remains off until V25 passes a frozen registered-holdout campaign.

**Router evidence published.** The V25 router was trained with 10-fold dataset-level CV on 57 training datasets and 513 policy groups, excluding the frozen holdout IDs and using only dataset-computable descriptors. Its calibrated policy improves mean balanced accuracy by **+0.0038** and macro-F1 by **+0.0053** versus the current default-like candidate on the training-CV policy groups, with **124 / 513** non-default selections and **264 / 513** policy-defaulted selections. The latest available frozen-router holdout evidence predates V25 and remains labeled as context rather than claimed V25 holdout validation.

**Results browser refreshed.** The public interactive browser now includes an Auto Router tab with the V25 policy summary, per-dataset out-of-fold deltas, candidate selection counts, and holdout status alongside the Val-18 through Val-21 benchmark bundle.

**Manual flags remain the default.** `DFFSConfig()` keeps the router off, so explicit method/config flags remain authoritative. Router experiments must opt in with `auto_router_enabled=True`.

## When to use Tabnetics

Tabnetics is built for tabular classification problems where the number of features greatly exceeds the number of samples:

- **Transcriptomics** — microarray and RNA-seq gene expression
- **Proteomics and metabolomics** — mass-spec feature matrices
- **Other HDLSS settings** — any structured tabular problem with `p >> n`

With few observations, a small change in the training rows can change both
the selected features and the winning classifier. The MNPO portfolio uses
pairwise preferences from several scoring rules to combine competing methods.
For a direct comparison, [joint selection](USING.md#joint-feature-and-classifier-selection)
keeps the full input available alongside reduced feature sets. Use
[risk control](RISK_CONTROL.md) to fit a selective decision or prediction set
on separate calibration rows.

For numeric responses and right-censored events, see the
[regression and survival guide](TASKS.md). These estimators use explicit
outcome types and evaluation metrics.

The [opt-in controls guide](OPTIONAL_CONTROLS.md) shows how to limit donor
influence, compare classifiers on common folds, handle missing inputs and
check a prediction after export. Each example uses an explicit choice.

**[Usage guide →](https://tabnetics.org/USING.html)** · **[Methods & references →](https://tabnetics.org/BACKGROUND.html)** · **[Benchmark results →](https://tabnetics.org/RESULTS.html)** · **[Tabnetics Diakrino results →](https://tabnetics.org/TABENTICS_DIAKRINO_RESULTS.html)** · **[Results browser →](https://tabnetics.org/results-browser.html)** · **[Announcements](https://github.com/klokedm/tabnetics-public/discussions/categories/announcements)**

## Benchmark results

The deprecated Val-18 through Val-21 campaigns recorded **57,217 successful runs** across **278 pipeline profiles**. Their primary HDLSS panel contains 63 datasets. After excluding one batch-label endpoint, the retrospective best profiles scored above, within and below the published reference bands on 29, 25 and 8 datasets respectively. The historical V21 default covered 58 eligible datasets with mean balanced accuracy 0.7806. These measurements predate the current feature-augmentation default. [Historical results](https://tabnetics.org/RESULTS.html) · [Results browser](https://tabnetics.org/results-browser.html)

## Auto router

The bundled V25 router is available as an opt-in method/config selector. When enabled, it chooses among supported, already-tested candidates using only descriptors available on a new dataset: sample and feature counts, class-balance statistics, feature-distribution summaries, complexity measures, and candidate action encodings. It does not use holdout labels, validation tiers, or dataset identity.

V25 remains opt-in. Its reported gains come from training-corpus out-of-fold predictions. The archived campaigns provide no independent V25 holdout result. See [Auto Router](https://tabnetics.org/AUTO_ROUTER.html) for the model card, evidence summary, opt-in flag, and direct inspection API.

## Key ideas

1. **Distribution-aware preprocessing.** Each feature is fitted to a parametric family (from 20+ candidates) using goodness-of-fit testing, bootstrap calibration, and L-moment prescreening. CDF-based transforms replace ad-hoc normalization.

2. **Portfolio feature selection.** Forty feature-selection paths are available overall, including 39 engineered selectors plus a random-baseline reference used in validation. The benchmark MNPO portfolios combine stability selectors, copula knockoffs, tree-based importance, mutual-information filters, IPSS, HSIC-Lasso, and more into a single robust HDLSS feature portfolio. MNPO builds pairwise preference matrices from multiple oracles (performance, stability, complexity, etc.) and solves for a Nash equilibrium via KL-regularized mirror descent. The multiplayer game framing draws conceptual inspiration from Wu et al.'s [*Multiplayer Nash Preference Optimization*](https://arxiv.org/abs/2509.23102), though the HDLSS adaptation is a distinct contribution with different players, oracles, and data regime (see [BACKGROUND.md](https://tabnetics.org/BACKGROUND.html) for details).

3. **Regime-aware classification.** An MNPO-based classifier oracle picks from regime-appropriate pools. The HDLSS extreme pool contains **35** candidates, including diagonal shrinkage, RBF kernel ridge, linear/GLM baselines, LDA/QDA families, bias-corrected HDLSS discriminants, PLS and sparse PLS variants, random-projection and random-Fourier lifts, nearest-subspace and spatial-median geometry, copula-style discriminants, confusion-pursuit, DWD / ECOC wrappers, and lightweight or full-fidelity deep-tabular models (TabM, RealMLP). The HDLSS moderate pool includes RBF SVM, GPC, KNN, and voting ensembles. Standard-regime routing can also unlock tree families such as RF, Extra Trees, XGBoost, LightGBM, and CatBoost. The base package includes the boosted-tree backends. The official TabM and RealMLP-TD adapters use the `deep` extra.

4. **Strict validation.** All learned preprocessing and selection is train-only. The HuggingFace bundle is the authoritative reproducibility mirror of the public upstream datasets used for validation. Synthetic fallback is not allowed for evidence-bearing runs.

## Quick start

The quick-start path assumes the recommended expanded install above, so the broader optional selector and backend surface is already available when you need it.

```python
from tabnetics.pipeline import DistributionFeatureSelectionPipeline, DFFSConfig

config = DFFSConfig(random_seed=42)
pipeline = DistributionFeatureSelectionPipeline(config)

result = pipeline.run(X, y, dataset_name="my_dataset", seed=42)

print(f"Accuracy: {result.accuracy:.3f}")
print(f"Selected features: {result.selected_features}")
```

The quick-start config uses the fixed manual defaults. To evaluate the packaged router, use `DFFSConfig(auto_router_enabled=True)`.

## Operational defaults

The packaged runtime currently follows the promoted post-review workflow:

- `auto_router_enabled=False` is the default; set it to `True` to let the V25 packaged score-router choose a supported method/config profile from the training split before DF/FS/classification runs.
- `df_stage_position="after_fs"` is the default, so distribution fitting runs on the feature space that actually survives selection.
- Evidence-bearing benchmark and validation runs treat the HuggingFace bundle as the authoritative reproducibility mirror of the public upstream datasets and default to `dataset_integrity_policy="error"`.
- Conformal prediction is opt-in and should be interpreted as an uncertainty layer (coverage, prediction-set size, singleton rate), not as a balanced-accuracy optimizer.
- Training balancing is default-off. When explicitly enabled, it is fitted only on each classifier-CV training fold and final-fit training rows; held-out prevalence is untouched.
- `multiomics_adapter="split_halves"` is a benchmark-time shortcut; real multi-omics studies should use explicit blocks with `tabnetics.multiomics`.

## Command line workflows

Editable installs expose installed wrappers, and every wrapper has the same packaged `python -m ...` equivalent:

```bash
tabnetics-benchmark --datasets leukemia_golub --seeds 11 23 37
tabnetics-validation-suite --dataset-sets fs_easy --seeds 11 23 37
```

The corresponding module entrypoints are:

- `python -m tabnetics.benchmarks.cli`
- `tabnetics-validation-plan` / `python -m tabnetics.validation.generate_plan` for replaying deprecated campaign plans
- `python -m tabnetics.validation.core.shard_runner`
- `python -m tabnetics.validation.suite`

## Selected literature anchors

The full methods table lives in [BACKGROUND.md](https://tabnetics.org/BACKGROUND.html). For a quick orientation, these are the main papers behind the current public positioning:

- Kokol. [*Machine learning on small size samples: A synthetic knowledge synthesis*](https://doi.org/10.1177/00368504211029777) — the original HDLSS review context behind the library.
- Freund & Schapire. [*Adaptive game playing using multiplicative weights*](https://doi.org/10.1006/game.1999.0738) — the mirror-descent / multiplicative-weights foundation used by the MNPO solver.
- Wu et al. [*Multiplayer Nash Preference Optimization*](https://arxiv.org/abs/2509.23102) — conceptual inspiration for the multiplayer Nash framing, not the solver implementation.
- Marron et al. [*Distance-Weighted Discrimination*](https://doi.org/10.1198/016214507000000677), Lê Cao et al. [*Sparse PLS discriminant analysis*](https://doi.org/10.1186/1471-2105-12-253), and Dietterich & Bakiri [*Error-Correcting Output Codes*](https://doi.org/10.1613/jair.105) — key anchors behind the expanded HDLSS classifier pool.
- Rahimi & Recht [*Random Features for Large-Scale Kernel Machines*](https://papers.neurips.cc/paper/3182-random-features-for-large-scale-kernel-machines), Hall et al. [*Median-Based Classifiers for High-Dimensional Data*](https://doi.org/10.1198/jasa.2009.tm08107), Tsuda [*Subspace classifier in the Hilbert space*](https://doi.org/10.1016/S0167-8655(99)00023-9), and Han et al. [*CODA*](https://jmlr.org/papers/v14/han13a.html) — the kernel, robust, subspace, and copula-style classifier families reflected in the current backend surface.
- Singh et al. [*DIABLO*](https://doi.org/10.1093/bioinformatics/bty1054) and Rohart et al. [*MINT*](https://doi.org/10.1186/s12859-017-1553-8) — the reference points for explicit multi-omics integration.
- Taquet et al. [*MAPIE: an open-source library for distribution-free uncertainty quantification*](https://arxiv.org/abs/2207.12274) — the conformal/UQ reference behind the classifier-side uncertainty outputs.

## Package structure

| Subpackage | Purpose |
|---|---|
| `tabnetics.auto_router` | Packaged V25 router model, dataset descriptor builder, and runtime profile application |
| `tabnetics.core` | MNPO game-theoretic primitives, sklearn compatibility layer, runtime configuration |
| `tabnetics.distribution` | Univariate distribution fitting (20+ families), bootstrap GOF, CDF-based transforms |
| `tabnetics.feature_selection` | Feature ranking, MNPO portfolio aggregation, copula knockoffs, stability selectors |
| `tabnetics.classification` | Regime-aware classifier pools, classical and specialist HDLSS backends, MNPO classifier oracle, and conformal helpers |
| `tabnetics.pipeline` | Classification, regression, survival, resampling, risk control and portable prediction |
| `tabnetics.survival` | Cox models, concordance and training-fold censoring estimates |
| `tabnetics.datasets` | Dataset registry, HuggingFace/OpenML loaders, meta-feature extraction |
| `tabnetics.domains` | Domain adapters (bioinformatics prefilters, face-domain projection) |
| `tabnetics.multiomics` | Multi-block PLS-DA (DIABLO-style) and MINT batch-correction integration |
| `tabnetics.benchmarks` | Benchmark runner, method-set profiles, SOTA comparison, gaming detection |
| `tabnetics.validation` | Validation campaign planner, shard execution, promotion gates |

## Feature selection methods

The `FeatureSelector` supports 40 methods out of the box, including 39 engineered selectors plus a random-baseline reference path:

| Category | Methods |
|---|---|
| **Stability selectors** | Lasso stability, subspace stability, decorrelated stability, cluster stability, TIGRESS |
| **Wrapper methods** | RFECV (SVM, RF, LR), Boruta |
| **Filter methods** | ANOVA F-test, mutual information, mRMR, JMI, CMIM, FCBF, Wilcoxon AUC |
| **Tree-based** | GBDT importance, TreeSHAP, random forest |
| **Knockoff methods** | Copula knockoff (D-vine, FDR-controlled via e-values), derandomized knockoffs |
| **Embedded** | OA-Elastic Net, Joint AUC+L1, HSIC-Lasso |
| **Other** | IPSS, k-TSP, OVA/ECOC wrappers, Rashomon importance |

Methods are aggregated via MNPO with configurable oracle presets (`minimal`, `perf_only`, `perf_complexity`, `full`, etc.).

The opt-in `fs_diversity_oracle_mode="categorical"` pipeline setting
(`FeatureSelector(diversity_oracle_mode="categorical")`, or
`OracleConfig(diversity_mode="categorical")`) uses class-aligned probabilities
through inner CV, diversity scoring, and portfolio extraction. Prediction
similarity is `1 - mean(total_variation)`; the diversity oracle combines
`0.4 * feature_overlap + 0.6 * prediction_similarity` as redundancy. Extraction
uses the existing overlap and `>0.90` similarity thresholds and backfill rule.
Class renaming only permutes probability columns; nominal labels have no numeric
distance. Classifiers without probabilities use one-hot predictions, and
regression retains its continuous correlation path. Fold classes absent from
training have zero columns; failed predictions have unavailable rows, not zero
probabilities. Pairwise valid-row counts and unavailable-pair counts are emitted
in oracle diagnostics; no common valid rows receives conservative similarity 1.

The benchmark CLI accepts `--fs-diversity-oracle-mode categorical`. Existing
defaults and all legacy modes are unchanged; legacy multiclass numeric-label
correlation/PID do **not** inherit this invariance guarantee. This corrects an
opt-in prediction-geometry path, not fold-local selector fitting, and is not a
validated performance/default promotion. To run the relevant CPU checks
from an installed source checkout, use
`python -m pytest -q tests/test_categorical_prediction_diversity.py tests/test_cv_multimodel.py`.

See [BACKGROUND.md](https://tabnetics.org/BACKGROUND.html) for the full list of implemented papers, [USING.md](https://tabnetics.org/USING.html) for detailed usage, and [RESULTS.md](https://tabnetics.org/RESULTS.html) for benchmark results.

## Installation

Recommended install for the quick-start and usage-guide examples:

```bash
pip install tabnetics
```

Install PyTorch and the official TabM and RealMLP-TD adapters with `pip install "tabnetics[deep]"`. For the TabPFN comparator, use the following command.

```bash
pip install "tabnetics[full]"
```

## Requirements

- Python >= 3.11
- Plain `tabnetics` provides the classical pipeline
- The `deep` extra installs the official neural backends. The `full` extra includes those backends and TabPFN.

## Acknowledgements

Part of the **Tabnetics Diakrino** model (see [Tabnetics Diakrino results](TABENTICS_DIAKRINO_RESULTS.md)) was pre-trained on the EuroHPC supercomputer **MareNostrum 5** within the scope of a EuroHPC Joint Undertaking project:

This work was granted access to the EuroHPC supercomputer MareNostrum 5, hosted by the Barcelona Supercomputing Center (BSC-CNS, Spain), through a EuroHPC AI Factory Fast Lane Access call (project EHPC-AIF-2026FL01-314, "Neural HDLSS Oracle for High-Dimensional Tabular AI"). Part of the Tabnetics Diakrino model was pre-trained on MareNostrum 5 within the scope of this EuroHPC project.

We acknowledge the EuroHPC Joint Undertaking and the Barcelona Supercomputing Center for the allocation and support.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
