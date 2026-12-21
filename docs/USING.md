---
title: Using Tabnetics
nav_order: 2
---

# Using Tabnetics

This guide covers practical usage of tabnetics — from running the full pipeline on your own data to configuring individual components.

For the ready-to-run setup used across this guide, install:

```bash
pip install tabnetics
```

The 2.2 base package provides the classical pipeline. Use `pip install "tabnetics[deep]"` for PyTorch and the official TabM and RealMLP-TD adapters. Use `pip install "tabnetics[full]"` for those adapters and the TabPFN comparator. In a source checkout, run `python -m pip install .` from the directory containing the package's `pyproject.toml`. Each integration has its own upstream terms. [Third-party integrations and licenses](#third-party-integrations-and-licenses)

Training-set balancing is a separate opt-in extra:

```bash
pip install "tabnetics[balancing]"
```

---

## Table of contents

- [Full pipeline](#full-pipeline)
- [Training-class balancing](#training-class-balancing)
- [Fitted estimator and bundles](#fitted-estimator-and-bundles)
- [Joint feature and classifier selection](#joint-feature-and-classifier-selection)
- [Prediction sets and selective decisions](RISK_CONTROL.md)
- [Opt-in controls for training and inference](OPTIONAL_CONTROLS.md)
- [Regression and right-censored survival](TASKS.md)
- [Auto router](#auto-router)
- [Third-party integrations and licenses](#third-party-integrations-and-licenses)
- [Your own CSV files](#your-own-csv-files)
- [Configuration](#configuration)
- [Standalone feature selection](#standalone-feature-selection)
- [Pair coverage](#pair-coverage)
- [Binary ranking with missing values](#binary-ranking-with-missing-values)
- [Standalone distribution fitting](#standalone-distribution-fitting)
- [Running benchmarks](#running-benchmarks)
- [Validation campaigns](#validation-campaigns)
- [Validation code map](VALIDATION_LAYOUT.md)
- [Datasets](#datasets)
- [Reproducibility and data source policy](#reproducibility-and-data-source-policy)
- [Uncertainty and conformal outputs](#uncertainty-and-conformal-outputs)
- [Oracle presets](#oracle-presets)
- [Feature selection methods](#feature-selection-methods)
- [Method profiles (benchmark)](#method-profiles)
- [Multi-omics](#multi-omics)

---

## Full pipeline

The main entry point is `DistributionFeatureSelectionPipeline`. It handles train/test splitting, distribution fitting, feature selection, and classification in a single leakage-safe call.

```python
from tabnetics.pipeline import DistributionFeatureSelectionPipeline, DFFSConfig
import numpy as np

# X: (n_samples, n_features) array
# y: (n_samples,) array of class labels

config = DFFSConfig(
    random_seed=42,
    test_size=0.20,
    n_final_features=50,
    n_jobs=4,
)

pipeline = DistributionFeatureSelectionPipeline(config)
result = pipeline.run(X, y, dataset_name="my_dataset")

print(f"Balanced accuracy: {result.balanced_accuracy:.3f}")
print(f"Model:             {result.model_name}")
print(f"Features selected: {result.selected_features_count}")
print(f"Feature indices:   {result.selected_feature_indices_original}")
```

This default config keeps the packaged V25 auto-router disabled. Set
`auto_router_enabled=True` only for a controlled router evaluation; when
enabled, it computes a training-only dataset descriptor, selects a supported
method/config candidate, then runs the delegated pipeline with the router
disabled to avoid recursion.

### Pre-split mode

If you manage your own splits (e.g., for nested cross-validation), use `run_pre_split()`:

```python
result = pipeline.run_pre_split(
    X_train, y_train, X_test, y_test,
    dataset_name="my_dataset",
    seed=42,
)
```

### Result object

`PipelineRunResult` contains:

| Field | Description |
|---|---|
| `accuracy` | Test-set accuracy |
| `balanced_accuracy` | Balanced accuracy (macro-averaged recall) |
| `macro_f1` | Macro F1 score |
| `hybrid_score` | Weighted combination of balanced accuracy and macro F1 |
| `roc_auc` | ROC AUC (binary or OvR multiclass) |
| `selected_features_count` | Number of features selected |
| `selected_feature_indices_original` | Indices into the original feature matrix |
| `model_name` | Name of the classifier chosen by the oracle |
| `distribution_summaries` | Per-feature distribution fit results |
| `fs_time_sec` | Feature selection wall time |
| `dist_time_sec` | Distribution fitting wall time |

### Current runtime defaults

The packaged defaults match the current benchmark/validation path:

- `auto_router_enabled=False` is the default; the V25 calibrated score-router is available only when explicitly enabled.
- `df_stage_position="after_fs"` is the promoted default, so the distribution-fitting stage operates on the selected feature space rather than the full raw matrix.
- Evidence-bearing benchmark and validation runs default to `allow_synthetic_fallback=False` and `dataset_integrity_policy="error"`.
- Conformal prediction remains opt-in and is interpreted as uncertainty output, not as a balanced-accuracy gain mechanism.

## Training-class balancing

Tabnetics exposes five deterministic training-balance modes through
`TrainingBalanceConfig`: `none` (the default), `smote`, `propensity_match`,
`random_over`, and `random_under`. Enabled balancing is applied independently
to each Stage-2 classifier-CV training fold and to the final classifier's
training rows. Validation and test rows are never resampled and retain their
natural class prevalence.

```python
from tabnetics.pipeline import DFFSConfig, TrainingBalanceConfig

config = DFFSConfig(
    random_seed=42,
    training_balance=TrainingBalanceConfig(
        method="random_under",
        random_state=42,
    ),
)
```

The bounded random methods use `sampling_strategy="auto"`:

- `random_over` duplicates minority rows without geometric interpolation. It
  rejects sample weights and does not retain an executable output row context,
  because duplicated source identifiers would no longer be unique.
- `random_under` samples without replacement and subsets row context and sample
  weights together. It may discard useful majority-class variation.
- `smote` synthesizes continuous feature rows and rejects sample weights.
- `propensity_match` is binary predictive-class matching on cross-fitted model
  scores. It is not a causal estimator and does not estimate a treatment effect.

All enabled modes currently require dense, finite, continuous features and an
IID or stratified resampling policy. They fail closed for rare or already
balanced class configurations that make the requested operation inapplicable;
Tabnetics never silently falls back to another balancing method. These methods
are opt-in candidates, not promoted defaults or performance guarantees.

## Fitted estimator and bundles

Use `DFFSClassifier` when you need a sklearn-compatible fitted object rather
than an evaluation result. Its `fit()` path resolves feature-selection and
classifier policy through training-only CV, then refits the chosen model on all
supplied rows. It does not create a holdout or report held-out metrics.

```python
from tabnetics.pipeline import DFFSClassifier, DFFSConfig

estimator = DFFSClassifier(
    config=DFFSConfig(random_seed=42),
    feature_alignment="strict",
)
estimator.fit(X_train, y_train, sample_weight=weights)
labels = estimator.predict(X_new)
probabilities = estimator.predict_proba(X_new)
selected_names = estimator.get_feature_names_out()
```

For DataFrame inputs, strict inference rejects missing, extra, reordered, and
dtype-incompatible columns. Set `feature_alignment="reorder"` only when the
same named, type-compatible columns have been reviewed and need an explicit
order restoration. The most recent compatibility decision is recorded in
`last_inference_schema_report_`.

`to_safe_bundle()` produces a versioned JSON-only bundle only for its current
allowlisted route: numeric input, median imputation, standard scaling,
positional feature selection, and sklearn `LogisticRegression`. Load it with
`load_safe_dffs_bundle()`. Other fitted routes, including generic/custom
estimators, Tabnetics Diakrino/native models, typed preprocessors, distribution transforms,
batch correction, folding, and ratio features fail closed rather than being
described as safe interchange.

```python
from tabnetics.pipeline import load_safe_dffs_bundle

safe_bundle = estimator.to_safe_bundle()
portable_model = load_safe_dffs_bundle(safe_bundle)
labels = portable_model.predict(X_new)
```

When you save a fitted `DFFSClassifier` or capture a legacy run bundle, the
standard selector keeps its learned columns and any feature cap. Its feature
scoring cache, training split callback and live row context stay out of the
saved model. The estimator's `fit_provenance_` and the run's resampling
metadata retain split fingerprints. Pass an explicit resampling context
again to refit with grouped or temporal boundaries.

Treat all fitted artifacts as sensitive. Some estimators, including nearest
neighbors and RBF kernel ridge, need training examples for prediction.
Fitted statistics, class names and feature names can also reveal information.

The older `DFFSReproducibleModel` bundle contains arbitrary pickle payloads.
Only load an artifact you trust in a compatible runtime.

```python
from tabnetics.pipeline.pipeline import load_df_fs_model_bundle

legacy = load_df_fs_model_bundle(
    "trusted-local-bundle.json",
    trusted_legacy_pickle=True,
)
```

Only use `trusted_legacy_pickle=True` for an artifact whose origin and contents
you explicitly trust.

## Auto router

The auto-router is an experimental opt-in entry point. It selects among supported candidates using descriptors computed directly from the training data, but remains disabled until frozen registered-holdout validation supports promotion.

```python
from tabnetics.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline

config = DFFSConfig(random_seed=42, n_jobs=4, auto_router_enabled=True)
result = DistributionFeatureSelectionPipeline(config).run(X, y, dataset_name="my_dataset")
```

The default keeps explicit/manual configuration:

```python
config = DFFSConfig(auto_router_enabled=False)
```

To inspect the router decision before running a full pipeline:

```python
from tabnetics.auto_router import predict_auto_router

decision = predict_auto_router(X_train, y_train)
print(decision.metadata["selected_candidate_id"])
print(decision.enabled_methods)
```

The V25 router predicts balanced accuracy and macro-F1 for 12 finite candidate profiles and applies a conservative calibrated policy. It uses only dataset-computable descriptors and candidate action encodings; it does not use holdout labels, validation tiers, or dataset identity.

## Third-party integrations and licenses

Tabnetics itself is licensed under Apache 2.0, but it depends on several upstream projects with their own licenses or terms. Installing Tabnetics or enabling the `full` extra does not relicense those projects: you still need to comply with the upstream terms for each library you install or activate.

This table covers the direct runtime dependencies declared for the shipped public install surface (the classical base, the `deep` adapters and the `full` comparator). It is not a full transitive dependency manifest for every wheel dependency; for redistribution or commercial deployment, review the exact upstream license text for the versions you ship.

| Library | Used for in Tabnetics | Surface | Audited upstream license / terms | Notes |
|---|---|---|---|---|
| [NumPy](https://pypi.org/project/numpy/) (`numpy`) | Core ndarray/matrix operations across the pipeline, selectors, backends, and validation code | Base package | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | PyPI metadata reflects the main BSD-3-Clause project license plus bundled permissive notices. |
| [pandas](https://pypi.org/project/pandas/) (`pandas`) | Dataset loaders, metadata tables, reporting, and artifact assembly | Base package | BSD 3-Clause License | PyPI metadata leads with BSD-3-Clause text. |
| [SciPy](https://pypi.org/project/scipy/) (`scipy`) | Statistical tests, optimization, sparse helpers, and MAT-file IO | Base package | BSD License | PyPI metadata marks SciPy as BSD-licensed. |
| [scikit-learn](https://pypi.org/project/scikit-learn/) (`scikit-learn`) | Estimator interface, preprocessing, CV, metrics, and many baseline models | Base package | BSD-3-Clause | Core runtime dependency. |
| [threadpoolctl](https://github.com/joblib/threadpoolctl) (`threadpoolctl`) | Worker-side thread caps for benchmark/runtime process control | Base package | BSD-3-Clause | Used in the benchmark runner to keep BLAS/OpenMP workers bounded. |
| [tqdm](https://pypi.org/project/tqdm/) (`tqdm`) | Progress bars in copula sampling and data-generation helpers exposed through shipped code paths | Base package | MPL-2.0 AND MIT | Mixed permissive/weak-copyleft metadata; preserve upstream notices if redistributing modified package files. |
| [Boruta](https://github.com/danielhomola/boruta_py) (`boruta`) | Boruta feature selection | Base package; `boruta` method | BSD 3 clause | Included in plain `tabnetics`. |
| [SHAP](https://pypi.org/project/shap/) (`shap`) | TreeSHAP values for the `treeshap` selector | Base package; `treeshap` method | MIT License | Included in plain `tabnetics`. |
| [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib/) (`pyvinecopulib`) | Vine-copula knockoff generation | Base package; `copula_knockoff` methods | MIT | Included in plain `tabnetics`. |
| [MAPIE](https://github.com/scikit-learn-contrib/MAPIE) (`mapie`) | Conformal prediction / uncertainty wrappers | Base package; conformal classifier outputs | BSD-3-Clause | Included in plain `tabnetics`. |
| [statsmodels](https://www.statsmodels.org/) (`statsmodels`) | BH / multiple-testing correction in prefiltering | Base package | BSD License | Included in plain `tabnetics`. |
| [datasets](https://github.com/huggingface/datasets) (`datasets`) | HuggingFace dataset bundle loading for benchmark/validation workflows | Base package | Apache 2.0 | Included in plain `tabnetics`. |
| [FLAML](https://github.com/microsoft/FLAML) (`flaml`) | AutoML classifier backend/oracle candidates | Base package; `classification_backend="flaml"` | MIT License | Included in plain `tabnetics`. |
| [Optuna](https://pypi.org/project/optuna/) (`optuna`) | Hyperparameter-search classifier backend/oracle candidates | Base package; `classification_backend="optuna"` | MIT License | Included in plain `tabnetics`. |
| [pytabkit](https://github.com/dholzmueller/pytabkit) (`pytabkit`) | Official TabM / RealMLP-TD sklearn-compatible backends | Optional `deep` or `full` extra | Apache-2.0 | Used by `tabm_official` and `realmlp_td`. |
| [PyTorch](https://pytorch.org/) (`torch`) | Runtime for the official `pytabkit` backends | Optional `deep` or `full` extra | BSD-3-Clause | Installed with pytabkit. |
| [LightGBM](https://github.com/microsoft/LightGBM) (`lightgbm`) | Gradient-boosted tree classifier candidate | Base package | MIT | Included in plain `tabnetics`. |
| [XGBoost](https://pypi.org/project/xgboost/) (`xgboost`) | Gradient-boosted tree classifier candidate | Base package | Apache-2.0 | Included in plain `tabnetics`. |
| [CatBoost](https://catboost.ai/) (`catboost`) | Gradient-boosted tree classifier candidate | Base package | Apache License, Version 2.0 | Included in plain `tabnetics`. |
| [TabPFN](https://pypi.org/project/tabpfn/) (`tabpfn`) | Foundation-model classifier candidate | `full` extra only; `tabpfn` classifier path | Prior Labs License (Apache 2.0 with additional attribution) | Kept opt-in in `tabnetics[full]`; upstream packaging terms add attribution obligations, and the default TabPFN-2.5 weights remain non-commercial. |

---

## Your own CSV files

For ad-hoc datasets, the simplest path is to load your CSV with `pandas`, keep metadata columns separate, and pass only numeric features into the pipeline. The examples below assume a label column plus a few metadata fields such as sample IDs, study IDs, or batch IDs.

### 1. Default settings

```python
import pandas as pd

from tabnetics.pipeline import DistributionFeatureSelectionPipeline, DFFSConfig

df = pd.read_csv("data/my_hdlss_dataset.csv")

label_col = "label"
metadata_cols = ["sample_id", "study_id", "batch_id"]
feature_cols = [c for c in df.columns if c not in metadata_cols + [label_col]]

X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
y = df[label_col].to_numpy()

pipeline = DistributionFeatureSelectionPipeline(DFFSConfig(random_seed=42))
result = pipeline.run(X, y, dataset_name="my_hdlss_dataset", seed=42)

print(f"Balanced accuracy: {result.balanced_accuracy:.3f}")
print(f"Selected features: {result.selected_features_count}")
```

This CSV example uses the fixed manual defaults. Add `auto_router_enabled=True` only when explicitly evaluating the packaged router.

### 2. Different profile + additional flags

If you want one of the benchmark method profiles on your own CSV, import the profile from `tabnetics.benchmarks.profiles` and layer extra flags on top of it:

```python
import pandas as pd

from tabnetics.benchmarks.profiles import FS_METHOD_SETS
from tabnetics.pipeline import DistributionFeatureSelectionPipeline, DFFSConfig

df = pd.read_csv("data/my_hdlss_dataset.csv")

label_col = "label"
metadata_cols = ["sample_id", "study_id", "batch_id"]
feature_cols = [c for c in df.columns if c not in metadata_cols + [label_col]]

X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
y = df[label_col].to_numpy()

profile_name = "mnpo_v14_core_plus_ipss"
config = DFFSConfig(
    random_seed=42,
    auto_router_enabled=False,
    enabled_methods=FS_METHOD_SETS[profile_name],
    n_final_features=75,
    prefilter_top_k=800,
    screening_enabled=True,
    screening_method="evalue",
    eval_models_enabled=True,
    df_stage_position="after_fs",
    max_dist_features=512,
)

pipeline = DistributionFeatureSelectionPipeline(config)
result = pipeline.run(X, y, dataset_name="my_hdlss_profiled_csv", seed=42)

print(f"Profile:           {profile_name}")
print(f"Chosen model:      {result.model_name}")
print(f"Balanced accuracy: {result.balanced_accuracy:.3f}")
```

### 3. Multi-omics correction on specific fields

For real multi-omics CSVs with explicit blocks such as transcriptomics, proteomics, or metabolomics, define the block columns yourself and fit the correction/integration step on the training split only. This keeps the workflow leakage-safe.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tabnetics.multiomics import MINTIntegrator
from tabnetics.pipeline import DistributionFeatureSelectionPipeline, DFFSConfig

df = pd.read_csv("data/my_multiomics_dataset.csv")

label_col = "label"
study_fields = ["study_id", "plate_id"]
transcript_cols = [c for c in df.columns if c.startswith("rna_")]
protein_cols = [c for c in df.columns if c.startswith("prot_")]
clinical_cols = ["age", "stage_code"]

y = df[label_col].to_numpy()
study_labels = (
    df[study_fields[0]].astype(str)
    + "__"
    + df[study_fields[1]].astype(str)
).to_numpy()

idx = np.arange(len(df))
train_idx, test_idx = train_test_split(
    idx,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

train_blocks = [
    (
        df.iloc[train_idx][transcript_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float),
        "transcriptomics",
    ),
    (
        df.iloc[train_idx][protein_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float),
        "proteomics",
    ),
]
test_blocks = [
    (
        df.iloc[test_idx][transcript_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float),
        "transcriptomics",
    ),
    (
        df.iloc[test_idx][protein_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float),
        "proteomics",
    ),
]

mint = MINTIntegrator(n_components=2)
mint.fit(train_blocks, y[train_idx], study_labels[train_idx])
Z_train = mint.transform(train_blocks, study_labels[train_idx])
Z_test = mint.transform(test_blocks, study_labels[test_idx])

X_train = np.hstack([
    Z_train,
    df.iloc[train_idx][clinical_cols]
    .apply(pd.to_numeric, errors="coerce")
    .to_numpy(dtype=float),
])
X_test = np.hstack([
    Z_test,
    df.iloc[test_idx][clinical_cols]
    .apply(pd.to_numeric, errors="coerce")
    .to_numpy(dtype=float),
])

pipeline = DistributionFeatureSelectionPipeline(DFFSConfig(random_seed=42))
result = pipeline.run_pre_split(
    X_train,
    y[train_idx],
    X_test,
    y[test_idx],
    dataset_name="my_multiomics_dataset",
    seed=42,
)

print(f"Balanced accuracy: {result.balanced_accuracy:.3f}")
```

If you want explicit multi-block integration without study/batch correction, replace `MINTIntegrator` with `MultiBlockPLSDA`.
If those block matrices contain missing values, impute them on the training split before calling `fit(...)` and `transform(...)`.

---

## Configuration

The following tables list common `DFFSConfig` settings. For the complete list
in your installed version, use `dataclasses.fields(DFFSConfig)`.

### Core

| Parameter | Default | Description |
|---|---|---|
| `random_seed` | `42` | Global random seed |
| `test_size` | `0.20` | Fraction held out for test |
| `n_final_features` | `50` | Target number of features after selection |
| `n_jobs` | `1` | Parallelism for FS methods and distribution fitting |
| `fs_fraction` | `0.40` | Fraction of training data used for feature selection |

### Distribution fitting

| Parameter | Default | Description |
|---|---|---|
| `dist_criterion` | `"simple"` | Criterion: `simple`, `cvm_p`, `ks_p`, `aic`, `bic`, `aicc`, `cv`, `cv_loglik`, `crps`, `mnpo_oracle` |
| `apply_cdf_transform` | `True` | Apply CDF transform after fitting |
| `df_stage_position` | `"after_fs"` | `before_fs` or `after_fs` |
| `max_dist_features` | `256` | Max features to distribution-fit (skip rest) |

### Prefilter (Tier 1)

| Parameter | Default | Description |
|---|---|---|
| `use_rank_prefilter` | `True` | Enable ranking before feature selection |
| `rank_prefilter_method` | `"mi_f_svm"` | Rank by mutual information, F-test and linear SVM scores or opt into [pair coverage](#pair-coverage) |
| `prefilter_top_k` | `600` | Keep top-k features from prefilter |
| `prefilter_strategies` | `("mi_ftest_blend","rf_importance","wsnr","bh_fdr")` | Prefilter scoring strategies |
| `batch_correction` | `"none"` | Batch correction: `none`, `combat`, `combat_seq`, `cdf_center`, `center_scale` |

### Screening (Tier 2)

| Parameter | Default | Description |
|---|---|---|
| `screening_enabled` | `True` | Enable interaction-aware screening |
| `screening_method` | `"evalue"` | Screening method: `stir`, `evalue`, `none` |

### Feature selection

| Parameter | Default | Description |
|---|---|---|
| `enabled_methods` | *7-method default stack* | Tuple of method keys to run |
| `fs_cap_ranking` | `"importance"` | Rank an over-budget selection by importance or opt into [pair coverage](#pair-coverage) |
| `fs_portfolio_size` | `5` | MNPO portfolio max candidates |
| `fs_oracle_weighting_mode` | `"banzhaf"` | Oracle weighting: `tritrust`, `uniform`, `shapley`, `banzhaf` |

### Classification

| Parameter | Default | Description |
|---|---|---|
| `model_candidates` | `("lr","svm_rbf","svm_linear","dlda","knn","rf","nb","elastic_net_lr")` | Requested classifier pool. The include flags can append more candidates. Exclusions take precedence. |
| `folding_method` | `"pls_da"` | Dimensionality reduction: `none`, `rff`, `tensor_sketch`, `pls_da` |
| `scaler_mode` | `"standard"` | Input scaling: `standard`, `robust`, `quantile` |
| `model_cv_enable_svc_probability` | `False` | Fit sigmoid calibration for the sklearn SVC candidates and enable soft voting in `vote_ensemble`. |
| `model_cv_allocation` | `"legacy"` | Choose `"eligible"` to apply the model budget after admission. |
| `model_cv_selection_rule` | `"mean"` | Choose `"paired"` to consider uncertainty in the fold-by-fold score differences. |
| `model_cv_paired_margin` | `0.0` | Minimum tie margin in units of the requested score, available with paired selection. |

#### Comparing classifiers on the same folds

The following configuration requests the ordinary numeric sklearn backend.
It fits the representation inside each classifier CV training split. This
can cost more than the default, which conditions on a representation
learned from the outer training rows.

```python
from tabnetics.pipeline import DFFSClassifier, DFFSConfig

config = DFFSConfig(
    model_candidates=("lr", "ridge", "rf", "dlda", "nb", "svm_rbf"),
    model_cv_runtime_max_candidates=4,
    model_cv_allocation="eligible",
    model_cv_selection_rule="paired",
    model_cv_representation_scope="fold_local",
)
model = DFFSClassifier(config=config, random_state=17)
```

With eligible allocation, unavailable dependencies, unsupported data,
classifiers without the required probability response and disallowed tree
models leave their slots available. If more models qualify than fit, the
first pass takes one per family in request order. Further passes fill
remaining slots. A failed trial consumes its slot and is recorded.

Both opt-ins require finite scores on all common CV folds. The paired rule
retains models whose mean deficit relative to the leader is at most one
standard error of their paired differences or the configured margin,
whichever is larger. It then prefers lower score dispersion, lower declared
cost, higher mean and finally the model name. The folds share training
rows, so this band is a heuristic. Assess the chosen model on separate data.

After fitting, inspect `model.fit_provenance_["classifier_selection"]` for
the eligible set, dropped models, training gaps, fold scores, paired choice
and fallback reason. If all scored models exceed the configured gap, the
fallback uses a fully scored model and reports no winning CV score.
If every trial fails, fitting raises an error. The corresponding benchmark
flags are `--stage2-allocation`, `--stage2-selection-rule`,
`--stage2-paired-margin` and `--stage2-representation-scope`.

#### Regularized CPU classifiers

For small, dense numeric datasets, try these two estimators individually
or include them explicitly in the candidate list. Both support nonnegative
sample weights, binary and multiclass labels and training-only scaling.
Every class needs positive training weight.

```python
from tabnetics.classification import (
    DiagonalShrinkageClassifier,
    RBFKernelRidgeClassifier,
)
from tabnetics.pipeline import DFFSClassifier, DFFSConfig

diagonal = DiagonalShrinkageClassifier(pooling=0.5).fit(X_train, y_train)
posterior = diagonal.predict_proba(X_test)  # columns follow diagonal.classes_
kernel = RBFKernelRidgeClassifier(alpha=1.0).fit(X_train, y_train)
predictions = kernel.predict(X_test)

search = DFFSClassifier(config=DFFSConfig(
    model_candidates=("lr", "diagonal_shrinkage", "rbf_kernel_ridge"),
    model_cv_allocation="eligible",
    model_cv_runtime_max_candidates=3,
    model_cv_representation_scope="fold_local",
), random_state=17)
```

The diagonal Gaussian model uses equal priors. Increasing `pooling` from zero
to one moves each class variance toward the pooled within-class variance.
A floor of `1e-6` applies in standardized units. These are fitted Gaussian
probabilities. Check calibration separately before using a decision threshold.

The RBF kernel model fits class-balanced ridge regression to indicator
columns. The default `gamma` is the reciprocal of the feature count.
It exposes decision scores and labels only. The dense kernel limits training
to 4,096 positive-weight rows. The backend checks the limit against the
whole input before fitting. **Keep the fitted kernel model private.**
It retains standardized training rows. Neither classifier is in the default
candidate list.

#### SVC probabilities and migration

By default, `svm_linear` and `svm_rbf` provide hard labels and decision margins.
The voting classifier uses hard votes. To request probabilities for these
candidates, set `DFFSConfig(model_cv_enable_svc_probability=True)` or use
`ClassificationConfig(enable_svc_probability=True)` in the nested configuration.
The switch does not force the selector to choose an SVC.

On IID data, each classifier fit uses `CalibratedClassifierCV` to fit sigmoid
calibration on out-of-fold margins. It uses two to five seeded stratified folds,
limited by the smallest class in that fit. The linear SVC fits its scaler inside
each fold. The SVC then refits on all rows supplied to that fit. An outer
validation or test row never enters this calibration. If a training partition
has fewer than two rows per class, the candidate cannot calibrate. Selection
can continue with other eligible candidates. Grouped and other non-IID pipeline
policies exclude these three candidates. Training-class balancing cannot be
combined with this switch. Of these three candidates, only `svm_rbf` supports
sample weights. It applies the corresponding weights to each SVC fit and to
calibration.

Direct SVCs keep their native `predict` and `decision_function` behavior.
`predict_proba` follows `classes_` order and its largest column can disagree
with the predicted label. The fitted descriptor records
`calibrated_classifier_cv:sigmoid` and `cross_validated_sigmoid`. A soft vote
uses the calibrated linear member, but the aggregate remains `score_derived`.

**Migrating saved models.** Refitting with the new calibrator can change
probabilities, threshold decisions and soft-vote labels. Revalidate thresholds
on separate validation data. Run trusted legacy pickle, joblib and
`DFFSReproducibleModel` artifacts in their original dependency environment.
Earlier probability-enabled SVCs retain their internal calibration
(`svc_internal_platt`) there. For a scikit-learn upgrade, refit from the training
data. Cross-version pickle loading is unsupported. SVCs are outside the
JSON-only safe bundle format. Never load an untrusted pickle.

#### Regime-aware classifier pools

The optional MNPO classifier backend filters the requested candidates by
regime. The pools include alias spellings and optional dependencies.
`regime_gating_enabled` separately controls a feature-selection policy.
Here `n` and `p` refer to the training matrix at classifier selection.

| Regime | Pool size | Key families |
|--------|:---------:|-------------|
| `hdlss_extreme` (n < 50 or p/n > 500) | 35 | LR, elastic-net LR, SVM-linear, BC-SVM, RP-ensemble, DLDA, shrinkage-LDA, NSC, PLS-DA, NB, DBDA, GQDA, SGLNN, RFF-LR, near-subspace, spatial-median-DA, copula-DA, CPDA, TabM, RealMLP, TabM-official\*, RealMLP-TD\* |
| `hdlss_moderate` (otherwise n < 200 and p/n > 50) | 36 | Includes SVM-RBF, GPC, KNN and vote-ensemble |
| `standard` (otherwise) | All available | Includes tree models, subject to eligibility checks |

\*The official adapters are available with `tabnetics[deep]` or `tabnetics[full]`.

**Dual implementations.** TabM and RealMLP each have two backends:
- `tabm` / `realmlp`: numpy-only approximations (zero extra deps, millisecond fit times on HDLSS data)
- `tabm_official` / `realmlp_td`: official PyTorch implementations from `pytabkit` (higher fidelity, requires PyTorch)

Both variants are in the regime pools. Request the implementations you want to compare explicitly.

### Opt-in features

| Parameter | Default | Description |
|---|---|---|
| `enable_ratio_features` | `False` | Construct log-ratio features (pairs of original features) |
| `regime_gating_enabled` | `False` | Route datasets to regime-appropriate profiles |
| `eval_models_enabled` | `True` | Multi-classifier evaluation proxy |

---

## Joint feature and classifier selection

When a short feature list might discard useful signal, compare it with
the full input on the same training splits. `JointViewClassifier` fits
each median imputer, feature ranking and classifier inside its training
fold. It gives each validation row one prediction per complete candidate.
It then learns the chosen columns and model parameters again on all
supplied rows. For the full input, training folds and the final fit both
use row-major numeric arrays so that scaling follows the same summation
order. Reserve an outer test set before you start.

The example holds out entire groups and exports a numerical predictor.
Each group has two observations per class.

```python
import json
import numpy as np
from tabnetics.pipeline import JointViewClassifier, load_joint_view_bundle

rng = np.random.default_rng(42)
groups = np.repeat(np.arange(36), 6)
y = np.tile([0, 1, 2, 0, 1, 2], 36)
X = rng.normal(size=(len(y), 40))
X[:, :4] += y[:, None]
X[::13, 8] = np.nan
train = groups < 30

model = JointViewClassifier(
    classifiers=("lr", "diagonal_shrinkage", "nb"),
    budgets=(8, 16),
    rankers=("anova", "pair_coverage"),
    cv=3,
    selection_rule="paired_prefer_full",
    blend=True,
    random_state=17,
)
model.fit(X[train], y[train], groups=groups[train])
print(model.weights_, model.evidence_["fallback"])
print(model.evidence_["full_view_preference"])
print(model.selected_columns_, model.evidence_["rejected"])
payload = json.dumps(model.to_bundle(), allow_nan=False)
restored = load_joint_view_bundle(payload)
np.testing.assert_allclose(
    restored.predict_proba(X[~train]), model.predict_proba(X[~train])
)
```

By default the classifier compares logistic regression, diagonal shrinkage
and Gaussian naive Bayes. The full view always competes. ANOVA and pair
coverage also propose 16 and 64 columns when those budgets reduce the
width. Set `budgets=()` for full input alone. The other supported models
are `elastic_net_lr` and `dlda`. DLDA is limited to 512 columns per view.
The search accepts at most 32 model and view combinations. Models that
only return margins, including `rbf_kernel_ridge`, cannot enter this
probability comparison.

For columns in comparable units, [logistic variance shrinkage](SELECTION_CONTROLS.md#limit-amplification-of-nearly-constant-measurements)
can limit the influence of nearly constant inputs when measurements shift.
Pooling is off by default. When you enable it, `protect_scale=True`
checks for suppressed training signals in each fit. Keep the standard
scaler for unrelated units.

Use dense numeric data and 2–20 folds. Named columns must appear in the
same order at inference. Keep indexed labels and group identifiers aligned.
Supply `groups` or a `resampling_context` with enforced boundaries. A custom
scoring plan must use `JOINT_VIEW_PURPOSE`, cover each validation row once
and include every class in each training partition. Sample weights and
forward temporal splits are unsupported.

The default `selection_rule="mean"` chooses the highest mean fold balanced
accuracy. The paired option uses the [same-fold rule](#comparing-classifiers-on-the-same-folds).

To require a gain over a fixed full-input model even after omitting any
one validation fold, use the [stable gain rule](SELECTION_CONTROLS.md#require-a-stable-gain-over-a-fixed-model)
with `blend=False`. It also checks for increases in Brier loss.
With that rule, [`blend="equal_reference"`](SELECTION_CONTROLS.md#keep-the-reference-in-the-prediction)
proposes equal weights for a qualifying challenger and the full model.
By default both blend modes [protect class recall](SELECTION_CONTROLS.md#protect-class-recall-when-blending)
by keeping the single winner when the proposed mixture loses more than
half its correct training decisions in any class. Inspect `weights_` for
the final choice.

To soften overconfident probabilities, wrap a joint classifier in
[`CalibratedJointViewClassifier`](DECISION_CONTROLS.md#calibrate-a-joint-classifier).
It reserves independent training units before selection and keeps the
fitted classifier's winning class. Measure the cost of the smaller fit
on a separate test set. To keep all training rows for the final fit,
[`CrossFittedJointViewClassifier`](DECISION_CONTROLS.md#fit-the-final-classifier-on-all-training-units)
estimates a probability map by repeating the search inside outer training
folds. The default `method="guarded"` limits the adjustment when its
benefit varies across training units or depends on a single fold.
Both wrappers use the dedicated calibrated bundle loader.

For unlabeled monitoring, [compare two batches](DIAGNOSTIC_CONTROLS.md#have-the-inputs-or-predictions-changed)
with `assess_batch_shift`. Reserve independent reference units outside
model fitting and calibration. The report separates tests of values,
missingness and probabilities from descriptive warnings about a dominant
class or saturated scores. It leaves the model and predictions unchanged.

Use `selection_rule="paired_prefer_full"` when you can afford all columns
and want to keep them in a close comparison. Start with the ordinary paired
winner. If its classifier on all columns completed every fold and lies
within one paired standard error of the highest mean score, use that full
view as the primary model. Otherwise keep the paired winner. A different
classifier's full view cannot replace it. A rejected view stays ineligible.
For example, if logistic regression on 16 features wins and full logistic
regression is competitive, the primary model uses all features.

`evidence_["paired"]["selected"]` reports the original choice,
`evidence_["full_view_preference"]` explains the comparison and
`evidence_["single"]` names the primary model before blending. This rule
can increase prediction cost and retain noisy inputs. Use independent
evaluation to decide whether it suits your data.

The optional `blend=True` search tests one companion at weights 0.25 and 0.5. At default
thresholds it must fall inside the paired band, disagree on at least 2% of
rows and correct at least one error. Mixing must reduce the class-balanced
mean squared distance to the one-hot label by at least 0.002, improve it
in a strict majority of folds and preserve or improve pooled balanced
accuracy. These checks guide selection. They do not guarantee calibration
or improvement on fresh data.

Inspect `evidence_["fold_columns"]`, `evidence_["fold_scores"]` and
`evidence_["comparisons"]` to see which choices survived. A failed primary
refit raises an error. If a companion cannot be refitted, the primary
gets weight one unless it fails the enabled recall check. In that case
the fit also raises an error. The bundle stores the final parameters, class and feature
order, weights and split fingerprint. Keep it private and verify its origin.

### Ranking when probabilities saturate

Two predictions can both round to probability one while the evidence for
the other class differs by orders of magnitude. `predict_log_proba(X)`
computes log probabilities directly from the fitted parameters.
`predict_log_odds(X)` compares each class with the combined probability
of all other classes. It can preserve a ranking even when the winning
log probability rounds to zero. Each method returns one column per entry
of `classes_`, including for binary tasks. The numerical bundle supports
the same calls.

For binary ROC AUC, pass the desired positive class column of log odds
and a matching binary target. For multiclass one-vs-rest AUC, evaluate
each column against its own binary target and average the AUCs. Log odds
are scores, so continue to use `predict_proba` for probability losses.
For a blend the log odds describe the mixed probabilities. To inspect
the unadjusted scores of a calibrated classifier, use `estimator_` or
the restored predictor's `base`.

These methods leave `predict` and `predict_proba` unchanged. Better score
resolution cannot correct a shifted decision threshold or restore a
ranking that was already tied in the fitted scores. Validate on a separate
source before relying on a ranking under changed measurement conditions.

### Compare full inputs, reduced inputs and blends

To isolate the effect of selection and blending, the benchmark helper
shares a single out-of-fold pass. This example continues with the training
rows above. It reports the shared runtime once and lists each final fit.

```python
from tabnetics.benchmarks.joint_views import fit_joint_profiles

profiles, seconds = fit_joint_profiles(
    model, X[train], y[train], groups=groups[train]
)
print(seconds["shared_oof"])
for name in ("full", "views", "blend", "views_blend"):
    print(name, profiles[name].weights_, seconds[name])
```

The `views` profiles can still choose the full matrix. The `blend` profiles
can still choose a single model. Require at least one usable reduced view
for this comparison. Use separate outer folds for comparing profiles and
keep a final test set untouched while choosing among them.

## Standalone feature selection

Use `FeatureSelector` directly when you only need feature selection without the full pipeline:

```python
from tabnetics.feature_selection import FeatureSelector

fs = FeatureSelector(
    random_state=42,
    selection_strategy="mnpo_portfolio",
    portfolio_size=6,
    n_folds=5,
    n_bootstrap_iterations=10,
)

X_selected, fs_result = fs.fit_transform(
    X_train, y_train, n_final_features=30, return_result_object=True
)

# Selected feature indices
print(fs_result.selected_feature_indices)

# Per-method results
for method, info in fs_result.method_results.items():
    print(f"{method}: {len(info.get('selected', []))} features")
```

### Configuring the MNPO oracle

```python
from tabnetics.feature_selection import OracleConfig

oracle = OracleConfig.from_preset("full")
# Presets: perf_only, perf_complexity, perf_complexity_stability, full, minimal_cvar

# Or customize:
oracle = OracleConfig(
    weighting_mode="banzhaf",
    diversity_mode="mi_redundancy",
    use_cvar=True,
    cvar_alpha=0.33,
)
```

---

## Pair coverage

When only a few columns can be kept, check whether several of them
distinguish the same classes. Pair coverage gives a feature less credit
for class pairs that earlier selections already separate. All the options
below are experimental and require explicit use. The base package suffices.

### Select columns and classify by rank

In this small training set the first two columns are identical. Both
distinguish class 0 from the rest. The third column distinguishes classes
1 and 2. Run the three examples in order.

```python
import numpy as np
from tabnetics.classification import RankPrototypeClassifier
from tabnetics.feature_selection import PairCoverageSelector

X = np.array([
    [0, 0, -2], [0, 0, 2],
    [1, 1, -1], [1, 1, -1],
    [1, 1,  1], [1, 1, 1],
])
y = np.repeat([0, 1, 2], 2)
query = np.array([[0, 0, 0], [1, 1, 1]])

selector = PairCoverageSelector(n_features=2).fit(X, y)
assert selector.uncapped_scores_.tolist() == [32, 32, 6]
assert selector.selection_order_.tolist() == [0, 2]
assert selector.marginal_gains_.tolist() == [18, 4]

model = RankPrototypeClassifier().fit(selector.transform(X), y)
selected_query = selector.transform(query)
assert model.predict(selected_query).tolist() == [0, 2]
assert model.certified_mask(selected_query).tolist() == [True, False]
```

`selection_order_` records the greedy choices. `get_support(indices=True)`
and `transform` preserve input column order. You can pass the transformed
data to any classifier. Compare `coverage_` and `coverage_upper_bound_` to
inspect the [training objective and its limits](https://tabnetics.org/BACKGROUND.html#pair-coverage).
With `p` columns and `C` classes, each greedy step costs up to `O(p C²)`.

The prototype model ranks each query against the fitted training columns.
It chooses the class with the smallest squared distance, breaking ties in
`classes_` order. `squared_distances` returns one column per class. For
binary classification a positive `decision_function` favors `classes_[1]`.
There is no `predict_proba`. A true `certified_mask` entry means the query
is strictly closer to the winning center than to every rival. A false entry
is inconclusive, as the second query illustrates. Neither value tells you
whether the predicted label is correct.

The fitted prototype stores the sorted training values for every fitted
column in `sorted_columns_`. Protect saved models as you would the training
data.

Both estimators require a finite, dense numeric matrix and a vector of
labels of one type covering at least two classes. Use the same column order
at prediction time. Fit any imputation on training rows only. Comparisons
use float64, so integer inputs must be in `[-2**53, 2**53]`.

### Choose the pipeline stage

Use the prefilter to narrow a wide input before correlation filtering.
Use the final cap to rerank the columns returned by feature selection
when there are too many. Here are two independent configurations.

```python
from tabnetics.pipeline import DFFSClassifier, DFFSConfig

early = DFFSConfig(
    use_rank_prefilter=True,
    rank_prefilter_method="pair_coverage",
    prefilter_top_k=200,
    model_cv_representation_scope="fold_local",
)
late = DFFSConfig(
    fs_cap_ranking="pair_coverage",
    fs_max_selected_features_cap=20,
    model_cv_representation_scope="fold_local",
)
estimator = DFFSClassifier(config=late)
```

Fit the chosen estimator with `estimator.fit(X_train, y_train)` on your own
training data. The early option runs only if the effective prefilter width
reduces the input. The late option changes the ranking only when the
selection exceeds the smaller of the absolute and training-row limits.
It fits on the feature-selection rows. Setting both options enables both
rankings. Neither adds a classifier to the portfolio. For numeric inputs,
`"fold_local"` refits the representation within each classifier CV fold.

Inspect `estimator.config_snapshot_["fs_cap_meta"]` after fitting.
When pair coverage trims the selection, `greedy_positions_pre_cap` indexes
the selector output. For original column IDs, use
`estimator.config_snapshot_["feature_budget"]["retained_indices_original"]`
where available. Later transforms can change the classifier input width.
The benchmark flags are `--rank-prefilter-method pair_coverage` and
`--fs-cap-ranking pair_coverage`. Version 2.1 also preserves custom
`--fs-max-selected-features-ratio` and `--fs-max-selected-features-cap`
when the benchmark clones a configuration. If you set either limit in a
previous run, check the realized feature counts before comparing results.

### Blend selected and full logistic models

If many weak signals matter together, hard selection can discard useful
columns. The standalone fitter below chooses how much weight to give the
selected model from out-of-fold predictions. It uses the six training rows
above as independent observations. Keep the final test rows out of this
plan. If observations share a subject or site, use a training context and
splits that respect those groups.

```python
from tabnetics.classification.pair_blend import BLEND_PURPOSE, fit_pair_blend
from tabnetics.pipeline.resampling import (
    FitResamplingContext, materialize_scoring_plan, resolve_cv,
)

context = FitResamplingContext(n_rows=len(y))
folds = resolve_cv(context, y, n_splits=2, seed=7, purpose=BLEND_PURPOSE)
plan = materialize_scoring_plan(
    context, y=y, purpose=BLEND_PURPOSE,
    index_pairs=folds.index_pairs(), expected_n_splits=2,
)
blend = fit_pair_blend(X, y, context=context, plan=plan, n_features=2, seed=7)
print(blend.score.weight, blend.classes_)
probabilities = blend.predict_proba(query)
assert probabilities.shape == (2, 3)
np.testing.assert_allclose(probabilities.sum(axis=1), 1)
```

Each row must occur in validation once and each training fold must contain
all classes. Supply at least two rows per class and, for the default fold
guard, at least two validation rows per fold. Sample weights are unsupported.
Each fold fits median imputation for NaNs, standardization and balanced L2
logistic regression separately for each model. The selected model ranks
after imputation and keeps at most `n_features` columns, further limited to
half the fold's training row count rounded down, with a minimum of one.

The fitter checks 17 selected-model weights from zero to one in steps of
1/16. Zero uses the full model alone. It rounds out-of-fold probabilities
to multiples of 1/4096 with ties to even. For each row the loss is the sum
of squared differences from the one-hot label. Among weights that pass the
guard, the fitter minimizes the mean of the per-class average losses.
Ties favor the smaller weight.

* Every guard limits the largest class loss after removing that class's
  lowest-loss row to the corresponding worst value for the full model.
* `guard="fold"` also requires the remaining loss in each validation fold
  to be no higher than the full model's after deleting any one row from
  both. `guard="class"` uses classes as blocks instead.
  `guard="worst"` skips this extra check.

These deletion checks hold the scored predictions fixed. Both models
refit on all training rows and blend their unrounded probabilities in
`blend.classes_` order. Assess these refits on separate data alongside
the full model. Track per-class recall and realized feature count as well
as aggregate accuracy.

If you already have out-of-fold probability matrices, call
`fit_blend_score(y, full, selected, deletion_groups=fold_ids)` from
`tabnetics.classification.pair_blend`. Align both matrices to the same
rows as `y` and order their columns by `np.unique(y)`. Pass one fold ID per
row to reproduce the fold guard. Omitting `deletion_groups` uses only the
worst-class guard. The returned `score.weight` is the selected-model weight.

---

## Binary ranking with missing values

Use `HodgeRankClassifier` to rank individual rows by comparing each one
with a fixed set of training rows, called anchors. The example uses
`ObservedGaussianizer` to put two continuous features on comparable scales
while preserving gaps in the second feature. Both components are opt-in
and available in the base package.

```python
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from tabnetics.classification import HodgeRankClassifier
from tabnetics.distribution import ObservedGaussianizer
from tabnetics.validation.auc import roc_auc_after_deletion

rng = np.random.default_rng(42)
X = rng.normal(size=(48, 2))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
X[::3, 1] = np.nan

model = make_pipeline(
    ObservedGaussianizer(),
    HodgeRankClassifier(max_pairs=128, max_anchors=16, random_state=7),
)
model.fit(X[:36], y[:36])
scores = model.decision_function(X[36:])
auc = roc_auc_score(y[36:], scores)
after = roc_auc_after_deletion(y[36:], scores, positive_label=model.classes_[1])
print(auc, np.nanmin(after), np.nanmax(after))
np.testing.assert_allclose(scores[:1], model.decision_function(X[36:37]))
```

Fit the pipeline inside each training fold. Supply dense numeric columns
in the same order at prediction time. Use `np.nan` for missing values.
`ObservedGaussianizer` drops columns with fewer than two distinct observed
training values. It maps each remaining feature's empirical midranks to
normal quantiles, clipping the cumulative probabilities to
`[0.001, 0.999]` by default. It estimates the mean and standard deviation
from observed training values alone. Set `fill_zero=True` to fill gaps
with zero after standardization if a downstream model needs finite inputs.

The classifier trains a shallow histogram gradient boosting model on both
orders of each sampled opposite-class pair. A missing coordinate on either
side leaves the corresponding comparison missing. Summary distances use
only coordinates observed on both sides. To supply your own pair model,
pass a cloneable `estimator` with row-wise `predict_proba` and support for
any missing values that reach it.

For each anchor, the score subtracts the estimated probability that the
anchor outranks the query from the probability of the reverse ordering.
`decision_function` averages those differences over anchors. Use this
score in `[-1, 1]` directly for ROC AUC with `classes_[1]` as positive.
`predict` assigns positive scores to that class and ties to `classes_[0]`.
The classifier provides no calibrated probabilities.

`after[i]` gives the ROC AUC with evaluation row `i` removed.
The calculation holds the other scores fixed and counts ties as half a win.
A deletion that removes the last member of either class gives `NaN`.
Use the range to check sensitivity to individual observations. It gives
no uncertainty estimate for refitting the model.

`max_pairs` limits the number of training pairs before reversal. A 128 MiB
limit on the pair feature matrix can reduce that number further. Inspect
`model[-1].n_pairs_` for the actual count. `max_anchors` limits the number
of training rows used at inference. `batch_size` limits comparisons per
prediction batch.

**Keep fitted models private.** The classifier stores training rows in
`anchors_` in the space it received. The fitted empirical distributions
also retain training values. Apply the same access controls to serialized
pipelines as to their training data.

---

## Standalone distribution fitting

Fit a single feature to the best parametric distribution:

```python
from tabnetics.distribution.selector import UnifiedDistributionSelectorV6

selector = UnifiedDistributionSelectorV6(robust_mode=True, n_jobs=1)
best_name, best_fit, all_fits = selector.select_best_distribution(
    data_column,          # 1-D numpy array
    criterion="simple",   # or cvm_p, ks_p, aic, bic, cv, crps, mnpo_oracle
)

print(f"Best distribution: {best_name}")
print(f"Parameters: {best_fit.params}")
print(f"KS p-value: {best_fit.ks_pvalue:.4f}")
```

Available criteria:

| Criterion | Description |
|---|---|
| `simple` | Fast prescreening with KS p-value and CVM ranking (default) |
| `cvm_p` | Cramér–von Mises p-value |
| `ks_p` | Kolmogorov–Smirnov p-value |
| `aic` / `bic` / `aicc` | Information criteria |
| `cv` / `cv_loglik` | Cross-validated log-likelihood |
| `crps` | Continuous ranked probability score |
| `mnpo_oracle` | Game-theoretic multi-criterion selection |

---

## Running benchmarks

### Command line

```bash
# Run on a specific dataset
tabnetics-benchmark --datasets leukemia_golub --seeds 11 23 37

# Run on a named dataset group
tabnetics-benchmark --dataset-sets fs_easy --max-workers 8

# Run with a specific method profile
tabnetics-benchmark --datasets leukemia_golub dlbcl_shipp \
    --fs-method-set mnpo_broad_stable \
    --seeds 42

# Full benchmark with distribution fitting diagnostics
tabnetics-benchmark --dataset-sets core \
    --dist-criterion simple \
    --df-stage-position after_fs \
    --compute-budget standard \
    --max-workers 16 \
    --seeds 11 23 37
```

### Key CLI flags

| Flag | Default | Description |
|---|---|---|
| `--datasets` | — | Space-separated dataset IDs |
| `--dataset-sets` | — | Named groups: `core`, `fs_easy`, `fs_medium`, `fs_hard`, `smoke` |
| `--seeds` | `11 23 37` | Random seeds for repeated runs |
| `--max-workers` | `1` | Parallel dataset workers |
| `--test-size` | `0.20` | Test split fraction |
| `--fs-method-set` | — | Named method profile (see [profiles](#method-profiles)) |
| `--dist-criterion` | `simple` | Distribution fitting criterion |
| `--df-stage-position` | `after_fs` | `before_fs` or `after_fs` |
| `--dataset-integrity-policy` | `error` | Fail, skip, or fallback when class-diversity sanity checks fail |
| `--compute-budget` | `standard` | `fast`, `standard`, `thorough` |
| `--prefilter-top-k` | `600` | Prefilter feature count |
| `--screening-enabled` | `False` | Enable Tier-2 screening |
| `--screening-method` | `none` | `stir`, `evalue`, `none` |
| `--eval-models-enabled` | `False` | Multi-classifier evaluation proxy |
| `--multiomics-adapter` | `none` | Benchmark-time shortcut for synthetic block construction (`split_halves`) |
| `--enable-classifier-conformal` | `False` | Turn on classifier-side conformal diagnostics |
| `--classifier-conformal-method` | `split` | `split`, `aps`, `raps`, or `cross` |
| `--task-timeout-sec` | `300` | Per-dataset timeout |
| `--quiet-worker-logs` | `False` | Suppress worker output |
| `--enable-nestedcv-audit` | `False` | Nested CV robustness audit |

### Programmatic

```python
from tabnetics.benchmarks.cli import main

# Equivalent to CLI invocation
import sys
sys.argv = ["tabnetics-benchmark", "--datasets", "leukemia_golub", "--seeds", "42"]
main()
```

Validation-catalog benchmark datasets are not allowed to silently fall back to synthetic proxies. When those datasets are selected, the benchmark CLI requires the authoritative HuggingFace bundle via `TABNETICS_HF_ORG` or `TABNETICS_HF_REPO_ID`. That bundle is an operational mirror of the public upstream datasets rather than a separate private corpus.

---

## Validation campaigns

Tabnetics ships three packaged validation surfaces:

- `tabnetics-validation-plan` / `python -m tabnetics.validation.generate_plan`
- `tabnetics-validation-shard` / `python -m tabnetics.validation.core.shard_runner`
- `tabnetics-validation-suite` / `python -m tabnetics.validation.suite`

Use the unified suite for a new small validation slice. Record the code revision, dataset set, configuration, seeds and outputs for each run.

```bash
export TABNETICS_HF_ORG=klokedm
export TABNETICS_HF_REPO_ID=klokedm/tabnetics-validation

tabnetics-validation-suite \
    --dataset-sets fs_easy \
    --seeds 11 23 37 \
    --dataset-integrity-policy error \
    --output-dir run_artifacts/validation/unified_suite
```

The numbered campaign plans are deprecated. To reconstruct an original plan, generate it with an explicit output tag so its plan and shard filenames match. The commands below illustrate historical Val-17 replay.

```bash
tabnetics-validation-plan --plan-kind validation17 --num-pods 4 --output-tag val17_replay
tabnetics-validation-shard \
    --shard-id 1 \
    --plan pod_validation/plan_4_val17_replay.json \
    --shards pod_validation/shards_4_val17_replay.json
```


---

## Datasets

Tabnetics ships with a registry of 70+ HDLSS benchmark datasets. Operationally, many validation-catalog runs are loaded through the HuggingFace bundle, but the underlying data come from public upstream sources such as OpenML, GEO, CuMiDa, UCSC Xena, public HuggingFace datasets, and Orange / University of Ljubljana (`biolab.si`) mirrors where applicable.

### Registry

```python
from tabnetics.datasets import CATALOG, DATASET_SETS

# List all registered datasets
for ds_id, spec in CATALOG.items():
    print(f"{ds_id}: {spec.display_name} ({spec.n_samples}×{spec.n_features}, {spec.n_classes} classes)")

# List named dataset groups
print(list(DATASET_SETS.keys()))
# ['all', 'smoke', 'core', 'extended', 'fs_all', 'fs_easy', 'fs_medium', ...]
```

### Dataset groups

| Group | Description |
|---|---|
| `smoke` | 3 datasets for quick sanity checks |
| `core` | All non-extended datasets |
| `extended` | Full catalog including CuMiDa and TCGA |
| `fs_easy` / `fs_medium` / `fs_hard` / `fs_very_hard` | FS pipeline datasets by difficulty tier |

### Example datasets

| ID | Name | Samples | Features | Classes |
|---|---|---|---|---|
| `leukemia_golub` | Leukemia (Golub) | 72 | 7,129 | 2 |
| `dlbcl_shipp` | DLBCL (Shipp) | 77 | 5,469 | 2 |
| `ovarian_petricoin` | Ovarian Cancer (Petricoin) | 253 | 15,154 | 2 |
| `srbct_khan` | SRBCT (Khan) | 83 | 2,308 | 4 |
| `prostate_singh` | Prostate Cancer (Singh) | 102 | 12,600 | 2 |
| `carcinom_11class` | Carcinom 11-class | 174 | 9,182 | 11 |
| `nci9_60_9class` | NCI9 | 60 | 9,712 | 9 |
| `gla_bra_180` | GLA-BRA-180 | 180 | 49,151 | 4 |

---

## Reproducibility and data source policy

The public Pages site reflects the packaged implementation, not earlier draft workflows. The operational rules to keep in mind are:

- `df_stage_position="after_fs"` is the current default in the packaged pipeline and benchmark CLI.
- Validation-catalog and evidence-bearing benchmark runs treat the HuggingFace bundle as the authoritative reproducibility mirror of the public upstream sources.
- The benchmark CLI and validation suite default to `--no-synthetic-fallback`; if you explicitly re-enable fallback for non-evidence workflows, do so knowingly and record the source policy in your artifacts.
- `dataset_integrity_policy="error"` is the default so mislabeled or collapsed class structures fail fast instead of silently contaminating results.
- The built-in `multiomics_adapter="split_halves"` is intended for benchmark-time stress tests; use explicit omics blocks with `MultiBlockPLSDA` or `MINTIntegrator` on real data.

If you are preparing a public benchmark or a paper-facing validation run, keep the HF bundle, no-synthetic-fallback, and integrity-error settings unchanged.

---

## Uncertainty and conformal outputs

Classifier-side conformal prediction is available as an opt-in diagnostic layer:

```bash
tabnetics-benchmark \
    --datasets leukemia_golub \
    --enable-classifier-conformal \
    --classifier-conformal-method aps \
    --classifier-conformal-output-sets
```

Interpret those outputs as uncertainty diagnostics:

- coverage and mean prediction-set size
- singleton rate / compactness of the prediction sets
- optional per-sample prediction sets when artifact size is acceptable

They are **not** expected to improve balanced accuracy. This follows the MAPIE interpretation in [Taquet et al. 2022](https://arxiv.org/abs/2207.12274): conformal wrappers calibrate prediction sets around a fixed base classifier. For singleton-oriented efficiency and reject-option interpretations, see [Wang, Sun & Dobriban 2025](https://doi.org/10.48550/arXiv.2509.24095) and [Hallberg Szabadváry et al. 2025](https://doi.org/10.1016/j.mlwa.2025.100664).

---

## Oracle presets

The MNPO oracle can be configured with presets via `OracleConfig.from_preset()`:

| Preset | Oracles | Use case |
|---|---|---|
| `perf_only` | Performance | Fastest; single-criterion selection |
| `perf_complexity` | Performance + Complexity | Prefer simpler feature sets |
| `perf_complexity_stability` | Performance + Complexity + Stability | Add bootstrap stability |
| `full` | Performance + Stability + Complexity + Robust + Diversity | Production default — all 5 oracles |
| `minimal_cvar` | Performance + CVaR | Tail-risk focus for small datasets |

---

## Feature selection methods

All 35+ methods in the registry, grouped by paradigm:

### Stability

| Key | Label |
|---|---|
| `stability_lasso` | Stability Selection (Lasso) |
| `stability_subsample` | Stability Selection (complementary subsampling) |
| `tigress_stability` | TIGRESS-style Stability Selection |
| `subspace_stability` | Subspace Stability Selection |
| `decorrelated_stability` | Decorrelated Stability Selection |
| `ipss` | IPSS-inspired path-stability heuristic; q-like cutoffs do not guarantee FDR control |
| `cluster_stability` | Cluster Stability Selection |

For threaded stability selection, the sparse classification fits and the
optional `linear_svc` fold scorer take turns using liblinear. Its native
random generator is shared within a process. Other bootstrap work and
regression fits can still run concurrently. Use separate processes if
you also run independent liblinear fits alongside these selectors.

### Wrapper

| Key | Label |
|---|---|
| `rfecv` | Recursive Feature Elimination |
| `boruta` | Boruta |
| `iterative_redundancy_pruning` | Iterative redundancy-pruning wrapper |
| `iterative_redundancy_pruning_bounded` | Iterative redundancy-pruning wrapper (runtime-bounded) |

### Filter

| Key | Label |
|---|---|
| `mutual_information` | Mutual Information |
| `anova_f` | ANOVA F-test |
| `chi_square` | Chi-Square univariate filter |
| `relieff` | ReliefF instance-based filter |
| `fcbf` | FCBF correlation-based filter |
| `cmim` | CMIM conditional MI filter |
| `hsic_lasso` | HSIC Lasso-style kernelized selection |
| `mrmr_jmi` | mRMR/JMI redundancy-aware selection |

### Embedded

| Key | Label |
|---|---|
| `gradient_boosting` | Gradient Boosting |
| `linear_svm` | Linear SVM |
| `treeshap` | TreeSHAP embedded selector |
| `oaenet` | OAENet adaptive elastic-net selector |
| `slce_centroid_encoder` | SLCE centroid-encoder selection |
| `group_sparse_lasso` | Group sparse lasso |

### Pairwise / AUC

| Key | Label |
|---|---|
| `wmw_auc` | WMW univariate AUC filter |
| `joint_auc_l1` | Joint AUC-aware L1 selector (binary only) |
| `ktsp` | k-TSP pairwise rank selection |

### Knockoff

| Key | Label |
|---|---|
| `copula_knockoff` | Copula knock-off selection |

### Multiclass

| Key | Label |
|---|---|
| `ova_ensemble` | OVA multiclass ensemble selection |
| `ecoc_class_aware` | ECOC class-aware decomposition selection |
| `joint_multiclass_support` | Joint multiclass shared-support selection |
| `dove_class_specific` | DOvE-style class-specific multiclass selection |
| `sparse_multinomial` | Sparse multinomial multiclass selection |
| `nearest_shrunken_centroid` | Nearest shrunken centroids multiclass selection |
| `class_pareto_front` | Class-specific Pareto-front multiclass selection |
| `sir_sdr` / `save_sdr` / `pfc_sdr` | Sufficient dimension reduction selectors |

---

## Method profiles

Named method sets for benchmark runs. Use with `--fs-method-set <profile>` on the CLI.

| Profile | Methods | Notes |
|---|---|---|
| `strict_plus_mrmr` | GB, SVM, MI, ANOVA, mRMR | 5-method baseline |
| `strict_plus_mrmr_auc` | Baseline + WMW AUC | 6-method |
| `mnpo_copula_extended` | Baseline + copula knockoff | Knockoff expansion |
| `mnpo_ipss_extended` | Baseline + IPSS | Stability expansion |
| `mnpo_broad_stable` | 14 production-safe methods | Adds Boruta, copula knockoff, decorrelated stability, ReliefF, stability lasso, RFECV, HSIC lasso |
| `mnpo_v14_core` | 15 methods | broad_stable + joint multiclass support |
| `mnpo_v14_core_plus_ipss` | 16 methods | v14_core + IPSS |
| `mnpo_broad_all` | 36 methods | Exhaustive — all non-deprecated selectors |

---

## TabArena pipeline profiles

Pipeline-level profiles for the [TabArena](https://arxiv.org/abs/2506.08828) general tabular benchmark.
Use with `--profile <name>` via `python -m experiments.benchmarking.tabarena_benchmark`.

| Profile | Classifier pool | Key settings | Best for |
|---|---|---|---|
| `hdlss` | LR, SVM-RBF, RF, KNN, elastic-net, NB | CDF transform on, HDLSS screening/folding active | HDLSS baseline (p >> n) |
| `general` | LR, SVM-RBF, RF, KNN, elastic-net, NB, XGBoost, LightGBM | CDF off, FLAML-backed MNPO hybrid selection, 10-candidate cap | Moderate general tabular |
| `general_full` (default) | 16 classifiers (full surface excl. TabPFN) | CDF off, FLAML-backed MNPO, no runtime cap, tritrust oracle k=3, ensemble, post-Val-17 FS defaults | Broad general tabular |
| `general_tabular` | 12 tree-weighted classifiers (RF, ExtraTrees, XGBoost, LightGBM, CatBoost, LR, elastic-net, SVM-linear, SVM-RBF, KNN, NB, copula-DA) | CDF off, legacy selection with FLAML tuning, no screening/folding, adaptive FS fraction by N/p ratio, no HDLSS machinery | N >> p datasets (many samples, few features) |

The `general_tabular` profile adapts feature selection by the sample-to-feature ratio:
- **N/p > 100 or p ≤ 20**: `fs_fraction=1.0` (keep all features through FS)
- **N/p > 10 or p ≤ 50**: `fs_fraction=0.90`
- **Otherwise**: `fs_fraction=0.50`

Prefilter is only activated when `p > 200` (with BH correction disabled per Val-18 P03 evidence). FS still uses the post-Val-17 Banzhaf-weighted defaults, while classifier selection now stays on the legacy FLAML path because the strongest MNPO-collapse evidence so far is HDLSS/small-sample specific rather than general-tabular. Classifier-side conformal uses APS (per Val-18 C07 evidence). Screening and folding are always off (these are HDLSS-specific). HDLSS-oriented classifiers (GPC, PLS-DA, NSC, vote\_ensemble, shrinkage\_LDA) are excluded in favour of tree ensembles plus `copula_da` as an extra generative family.

---

## Multi-omics

Tabnetics includes DIABLO-style multi-block PLS-DA and MINT batch correction for multi-omics integration:

```python
from tabnetics.multiomics import MultiBlockPLSDA

# X_blocks: list of arrays, one per omics layer
# y: shared class labels
model = MultiBlockPLSDA(n_components=3)
model.fit(X_blocks, y)
scores = model.transform(X_blocks)
```

For the full pipeline, `multiomics_adapter="split_halves"` is the built-in benchmark-style shortcut: it derives two blocks from the first and second half of the feature matrix. For real CSVs with named omics fields, prefer the explicit field-based pattern in [Your own CSV files](#your-own-csv-files) and build the blocks yourself with `MultiBlockPLSDA` or `MINTIntegrator`.

For the broader modeling context, see [Cai et al. 2022](https://doi.org/10.1016/j.isci.2022.103798), which reviews why multi-omics integration remains a meaningful lever for cancer classification even when small-sample settings make the engineering path harder.

See `tabnetics.multiomics` for full API.

---

## License

Apache 2.0 — see [LICENSE](https://github.com/klokedm/tabnetics-public/blob/main/LICENSE).

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
