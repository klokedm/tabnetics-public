"""Argument definitions for the packaged benchmark command."""

from __future__ import annotations

import argparse

from tabnetics.classification.backends import STAGE2_SCORERS
from tabnetics.datasets.benchmark_catalog import DATASET_SETS

from .profiles import FS_METHOD_SETS, MODEL_CANDIDATE_PROFILES


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Integrated DF+FS benchmark with SOTA comparison and ablations")

    parser.add_argument("--dataset-sets", nargs="+", default=[], help=f"Dataset sets: {sorted(DATASET_SETS.keys())}")
    parser.add_argument("--datasets", nargs="*", default=[], help="Explicit dataset IDs to include")
    parser.add_argument("--exclude-datasets", nargs="*", default=[], help="Dataset IDs to exclude")
    parser.add_argument(
        "--extended",
        action="store_true",
        default=False,
        help="Include extended datasets (CuMiDa expansion + UCSC Xena/TCGA). "
             "Equivalent to adding 'extended' to --dataset-sets.",
    )

    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    parser.add_argument("--max-workers", type=int, default=1, help="Parallel workers across dataset/seed tasks.")
    parser.add_argument(
        "--inner-n-jobs",
        type=str,
        default="auto",
        help=(
            "Inner parallelism (per-feature DF, per-method FS, classifier candidates). "
            "'auto' sets n_jobs=cpu_count//2 when max_workers==1, else 1. "
            "Use an integer to override (e.g. '4'). Use '-1' for all cores."
        ),
    )
    parser.add_argument(
        "--task-timeout-sec",
        type=float,
        default=300.0,
        help="Per dataset/seed/config timeout in seconds (hard-kills the worker process; 0 disables timeout).",
    )
    parser.add_argument(
        "--quiet-worker-logs",
        action="store_true",
        help="Suppress stdout/stderr from worker tasks to keep long runs monitorable.",
    )
    parser.add_argument(
        "--progress-heartbeat-sec",
        type=float,
        default=60.0,
        help="Heartbeat cadence in seconds for benchmark progress logs.",
    )
    parser.add_argument(
        "--progress-watchdog-sec",
        type=float,
        default=900.0,
        help="Warn when a dataset/seed task runs longer than this threshold (0 disables).",
    )
    parser.add_argument(
        "--progress-stall-watchdog-sec",
        type=float,
        default=1800.0,
        help=(
            "Warn and emit process wait-state diagnostics when tasks are running but no task "
            "completes for this threshold (0 disables)."
        ),
    )
    parser.add_argument(
        "--enable-shadow-evaluator",
        action="store_true",
        help="Run shadow evaluator pilot on a frozen dataset subset and emit concordance artifact.",
    )
    parser.add_argument(
        "--shadow-frozen-datasets",
        nargs="*",
        default=[],
        help="Frozen dataset IDs used by the shadow evaluator pilot.",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="Optional absolute cap on the train split size (Artificial HDLSS). 0 disables.",
    )
    parser.add_argument(
        "--n-final-features", type=int, default=None,
        help="Override the dataset-profile core feature count before augmentation and capping.",
    )
    parser.add_argument(
        "--fs-fraction",
        type=float,
        default=0.0,
        help="Override FS train-subset fraction in (0,1]; <=0 keeps dataset-profile default.",
    )

    parser.add_argument(
        "--enable-nestedcv-audit",
        action="store_true",
        help="Emit a protocol-audit overlay row with repeated nested CV on the strict-holdout training split when n_train is small.",
    )
    parser.add_argument(
        "--nestedcv-audit-all-configs",
        action="store_true",
        help="Run nested-CV audit for every ablation config (default: baseline config only).",
    )
    parser.add_argument(
        "--nestedcv-min-n-train",
        type=int,
        default=80,
        help="Trigger nested-CV audit when the strict-holdout n_train is below this threshold.",
    )
    parser.add_argument(
        "--nestedcv-outer-splits",
        type=int,
        default=3,
        help="Outer CV splits for nested-CV audit (auto-reduced when class counts are small).",
    )
    parser.add_argument(
        "--nestedcv-outer-repeats",
        type=int,
        default=2,
        help="Outer CV repeats for nested-CV audit (different shuffle seeds).",
    )
    parser.add_argument(
        "--nestedcv-min-train-per-class",
        type=int,
        default=2,
        help="Minimum per-class samples required in each outer-training fold; otherwise audit is skipped.",
    )
    parser.add_argument("--nestedcv-seed-stride", type=int, default=997, help="Seed stride applied per outer repeat.")
    parser.add_argument("--nestedcv-ci-level", type=float, default=0.95, help="Confidence interval level for nested-CV audit metrics.")

    parser.add_argument("--compute-budget", type=str, default="standard", choices=["fast", "standard", "thorough"])
    parser.add_argument(
        "--dist-criterion",
        type=str,
        default="simple",
        choices=["simple", "cvm_p", "ks_p", "aic", "bic", "aicc", "cv", "cv_loglik", "crps", "mnpo_oracle"],
    )
    parser.add_argument(
        "--df-family-set",
        type=str,
        default="v6",
        choices=["v6", "extended", "flex"],
        help="Distribution-family candidate library (opt-in).",
    )
    parser.add_argument(
        "--df-compute-ad",
        action="store_true",
        help="Compute Anderson-Darling statistic for DF fits (opt-in).",
    )
    parser.add_argument(
        "--df-ad-bootstrap-samples",
        type=int,
        default=0,
        help="If >0 and --df-compute-ad, estimate AD p-values via parametric bootstrap (per family).",
    )
    parser.add_argument(
        "--df-compute-qq-pp",
        action="store_true",
        help="Compute lightweight Q-Q / P-P diagnostics for DF fits (opt-in).",
    )
    parser.add_argument(
        "--df-compute-dip",
        dest="df_compute_dip",
        action="store_true",
        help="Enable cheap multimodality diagnostics (dip_stat + mode_count) during DF auditing (default: enabled).",
    )
    parser.add_argument(
        "--no-df-compute-dip",
        dest="df_compute_dip",
        action="store_false",
        help="Disable multimodality diagnostics and multimodal fallback routing in DF.",
    )
    parser.set_defaults(df_compute_dip=True)
    parser.add_argument(
        "--df-dip-hist-bins",
        type=int,
        default=40,
        help="Histogram bins used for mode_count when multimodality diagnostics are enabled.",
    )
    parser.add_argument(
        "--df-multimodal-fallback",
        type=str,
        default="gmm",
        choices=["none", "gmm", "rank_transform"],
        help="Fallback transform for multimodal DF features (default: gmm).",
    )
    parser.add_argument(
        "--df-interval-likelihood",
        action="store_true",
        help="Use randomized-PIT interval likelihood for heaped/integer-like features (opt-in).",
    )
    parser.add_argument(
        "--df-interval-delta-override",
        type=float,
        default=0.0,
        help="Optional override for the heaping delta used by interval likelihood (0 disables override).",
    )
    parser.add_argument(
        "--df-lmoment-prescreen",
        action="store_true",
        help="Limit fitted distribution candidates using L-moment ratio heuristics (opt-in).",
    )
    parser.add_argument(
        "--df-lmoment-prescreen-max-candidates",
        type=int,
        default=12,
        help="Max candidate families to fit when --df-lmoment-prescreen is enabled (0 disables cap).",
    )
    parser.add_argument(
        "--df-flex-distinct-gate",
        action="store_true",
        help="Skip scipy families with shape params unless the feature has enough distinct values (opt-in).",
    )
    parser.add_argument(
        "--df-flex-min-distinct",
        type=int,
        default=15,
        help="Minimum distinct values required by --df-flex-distinct-gate for >=3-param scipy families.",
    )
    parser.add_argument(
        "--df-flex-retention-margin",
        type=float,
        default=0.0,
        help="Simple-score margin a >=3-param family must beat the best simple family by (0 disables).",
    )
    parser.add_argument(
        "--df-estimator",
        type=str,
        default="mle",
        choices=["mle", "mps"],
        help="Parameter estimator for DF fitting (opt-in).",
    )
    parser.add_argument(
        "--df-mps-maxiter",
        type=int,
        default=250,
        help="Max iterations for MPS optimizer (used only when --df-estimator mps).",
    )
    parser.add_argument(
        "--df-mps-tol",
        type=float,
        default=1e-6,
        help="Optimizer tolerance for MPS (used only when --df-estimator mps).",
    )
    parser.add_argument(
        "--df-compute-crps",
        action="store_true",
        help="Compute MC CRPS diagnostic for DF fits (opt-in).",
    )
    parser.add_argument(
        "--df-crps-uq-decomposition",
        action="store_true",
        help="Compute CRPS-based aleatoric/epistemic uncertainty decomposition (opt-in).",
    )
    parser.add_argument(
        "--df-crps-mc-samples",
        type=int,
        default=96,
        help="Monte Carlo sample size per family for CRPS diagnostics.",
    )
    parser.add_argument(
        "--df-crps-data-subsample",
        type=int,
        default=256,
        help="Max n used from data per family for CRPS diagnostics.",
    )
    parser.add_argument(
        "--df-mnpo-include-crps",
        action="store_true",
        help="When --dist-criterion mnpo_oracle, include CRPS as an additional oracle (opt-in).",
    )
    parser.add_argument(
        "--df-mnpo-disable-tritrust",
        action="store_true",
        help="When --dist-criterion mnpo_oracle, disable TriTrust oracle weighting (opt-in).",
    )
    parser.add_argument(
        "--df-mnpo-include-preq",
        action="store_true",
        help="When --dist-criterion mnpo_oracle, include a cheap prequential/holdout predictive oracle (opt-in).",
    )
    parser.add_argument(
        "--df-preq-holdout-fraction",
        type=float,
        default=0.20,
        help="Holdout fraction used for the prequential predictive oracle (used only when --df-mnpo-include-preq is set).",
    )
    parser.add_argument(
        "--df-preq-min-train",
        type=int,
        default=20,
        help="Minimum train size for the prequential predictive oracle (used only when --df-mnpo-include-preq is set).",
    )
    parser.add_argument(
        "--df-preq-max-test-points",
        type=int,
        default=128,
        help="Max holdout points for the prequential predictive oracle (used only when --df-mnpo-include-preq is set).",
    )
    parser.add_argument(
        "--df-use-tail-risk-oracle",
        action="store_true",
        help="Deprecated no-op (T-DS3): DF tail-risk oracle was removed.",
    )
    parser.add_argument(
        "--df-tail-risk-alpha",
        type=float,
        default=0.33,
        help="Deprecated no-op (T-DS3).",
    )
    parser.add_argument(
        "--df-use-qre-smoothing",
        action="store_true",
        help="When --dist-criterion mnpo_oracle, enable QRE-style smoothing for scalar-oracle preferences (opt-in).",
    )
    parser.add_argument(
        "--df-qre-temperature-gamma",
        type=float,
        default=1.0,
        help="Gamma multiplier for DF QRE temperature (higher = smoother preferences).",
    )
    parser.add_argument(
        "--df-use-oracle-redundancy-penalty",
        action="store_true",
        help="When --dist-criterion mnpo_oracle, apply oracle-redundancy penalty to MNPO oracle weights (opt-in).",
    )
    parser.add_argument(
        "--df-compute-tremble-sensitivity",
        action="store_true",
        help="When --dist-criterion mnpo_oracle, compute tremble-sensitivity diagnostic (opt-in).",
    )
    parser.add_argument("--df-rejection-threshold", type=float, default=0.01)
    parser.add_argument("--df-confidence-margin", type=float, default=0.05)

    parser.add_argument("--max-dist-features", type=int, default=256)
    parser.add_argument(
        "--df-stage-position",
        type=str,
        default="after_fs",
        choices=["before_fs", "after_fs"],
        help="Apply DF before feature selection or, by default, only after FS selects the feature subset.",
    )
    parser.add_argument(
        "--enable-df-fastpath",
        action="store_true",
        help="Deprecated no-op (T-DS2): DF fast-path heuristic was removed.",
    )
    parser.add_argument(
        "--disable-df-fastpath",
        dest="enable_df_fastpath",
        action="store_false",
        help="Deprecated no-op (T-DS2).",
    )
    # Promotion (A6): revert fast-path default to disabled (Val-3 finding: fitting always wins).
    # Explicit --enable-df-fastpath required to opt-in.
    parser.set_defaults(enable_df_fastpath=False)
    parser.add_argument(
        "--df-fastpath-scope",
        type=str,
        default="none",
        choices=["all", "fs_only", "none"],
        help="Deprecated no-op (T-DS2).",
    )
    parser.add_argument(
        "--df-fastpath-trigger",
        type=str,
        default="small_n_or_low_unique",
        choices=[
            "small_n",
            "low_unique",
            "small_n_or_low_unique",
            "small_n_and_low_unique",
        ],
        help="Deprecated no-op (T-DS2).",
    )
    parser.add_argument("--df-fastpath-small-n-threshold", type=int, default=150, help="Deprecated no-op (T-DS2).")
    parser.add_argument(
        "--df-fastpath-unique-ratio-threshold",
        type=float,
        default=0.05,
        help="Deprecated no-op (T-DS2).",
    )
    parser.add_argument("--df-fastpath-n-unique-threshold", type=int, default=12, help="Deprecated no-op (T-DS2).")
    parser.add_argument("--cdf-min-gof-p", type=float, default=0.005)
    parser.add_argument("--cdf-max-confidence-set", type=int, default=8)
    parser.add_argument("--cdf-skip-heaped-features", action="store_true")
    parser.add_argument("--enable-cdf-block-gating-cv", action="store_true")
    parser.add_argument("--cdf-block-gating-n-blocks", type=int, default=4)
    parser.add_argument("--cdf-block-gating-min-block-size", type=int, default=8)
    parser.add_argument("--cdf-block-gating-cv-splits", type=int, default=2)
    parser.add_argument("--cdf-block-gating-max-blocks", type=int, default=6)
    parser.add_argument("--cdf-block-gating-time-budget-sec", type=float, default=12.0)
    parser.add_argument("--cdf-block-gating-min-improvement", type=float, default=0.0)
    parser.add_argument("--low-gof-threshold", type=float, default=0.01)
    parser.add_argument("--low-gof-weight", type=float, default=0.5)
    parser.add_argument("--stability-bootstrap", type=int, default=3)
    parser.add_argument("--prefilter-top-k", type=int, default=600)
    parser.add_argument(
        "--rank-prefilter-method",
        choices=("mi_f_svm", "pair_coverage"),
        default="mi_f_svm",
        help="Training-set ranking before correlation filtering when the rank prefilter reduces width.",
    )
    parser.add_argument(
        "--prefilter-adaptive-top-k",
        action="store_true",
        help="Scale prefilter top-k from expanded meta-feature complexity (T-R-405).",
    )
    parser.add_argument(
        "--prefilter-adaptive-top-k-scaling",
        type=float,
        default=0.5,
        help="Scaling factor used by adaptive prefilter top-k when enabled.",
    )
    parser.add_argument(
        "--prefilter-mi-weight",
        type=float,
        default=0.60,
        help="Tier-1 prefilter blend weight for mutual information (T-003).",
    )
    parser.add_argument(
        "--prefilter-f-weight",
        type=float,
        default=0.40,
        help="Tier-1 prefilter blend weight for ANOVA F-test (T-003).",
    )
    parser.add_argument(
        "--prefilter-union-enabled",
        action="store_true",
        help="Enable multi-strategy prefilter union (T-R-127; opt-in).",
    )
    parser.add_argument(
        "--prefilter-strategies",
        type=str,
        default="mi_ftest_blend",
        help=(
            "Comma/space-separated prefilter strategies used when union is enabled "
            "(supported: mi_ftest_blend, rf_importance, relieff_scores, wsnr, bh_fdr)."
        ),
    )
    parser.add_argument(
        "--prefilter-nondefault-budget-fraction",
        type=float,
        default=0.10,
        help="Per non-default strategy budget fraction under prefilter union (T-R-127).",
    )
    parser.add_argument(
        "--prefilter-wsnr-enabled",
        action="store_true",
        help="Enable WSNR binary prefilter strategy (T-R-172). Auto-enables prefilter union.",
    )
    # T-R-265: BH-adjusted t-test/ANOVA prefilter flag.
    parser.add_argument(
        "--prefilter-bh-ttest-enabled",
        dest="prefilter_bh_ttest_enabled",
        action="store_true",
        default=True,
        help="Enable BH-adjusted parametric filter in prefilter union (T-R-265; default=on).",
    )
    parser.add_argument(
        "--no-prefilter-bh-ttest",
        dest="prefilter_bh_ttest_enabled",
        action="store_false",
        help="Disable BH-adjusted parametric filter in prefilter union.",
    )
    parser.add_argument(
        "--prefilter-bh-ttest-alpha",
        "--bh-prefilter-alpha",
        dest="prefilter_bh_ttest_alpha",
        type=float,
        default=0.05,
        help="Alpha used by the BH-adjusted parametric prefilter (default: 0.05).",
    )
    # T-R-272: variance floor prefilter flags.
    parser.add_argument(
        "--prefilter-variance-floor-enabled",
        dest="prefilter_variance_floor_enabled",
        action="store_true",
        default=True,
        help="Enable near-constant feature removal before FS pipeline (T-R-272; default=on).",
    )
    parser.add_argument(
        "--no-prefilter-variance-floor",
        dest="prefilter_variance_floor_enabled",
        action="store_false",
        help="Disable variance floor prefilter.",
    )
    parser.add_argument(
        "--prefilter-variance-floor-threshold",
        dest="prefilter_variance_floor_threshold",
        type=float,
        default=1e-6,
        help="Variance threshold for near-constant removal (T-R-272; default 1e-6).",
    )
    parser.add_argument(
        "--prefilter-variance-floor-mode-freq",
        dest="prefilter_variance_floor_mode_freq",
        type=float,
        default=0.99,
        help="Mode frequency threshold for near-constant removal (T-R-272; default 0.99).",
    )
    parser.add_argument(
        "--disable-prefilter-rnaseq-transform",
        action="store_true",
        help="Disable RNA-seq log2(CPM+1)+TMM stabilization in prefilter scoring.",
    )
    parser.add_argument(
        "--force-prefilter-rnaseq-transform",
        action="store_true",
        help="Force RNA-seq transform regardless of auto-detection.",
    )
    parser.add_argument(
        "--enable-prefilter-rnaseq-nb-lrt",
        action="store_true",
        help="Enable RNA-seq Negative-Binomial LRT prefilter signal (domain-gated).",
    )
    parser.add_argument(
        "--prefilter-rnaseq-nb-lrt-alpha",
        type=float,
        default=0.10,
        help="BH-FDR alpha for RNA-seq NB-LRT prefilter signal.",
    )
    parser.add_argument(
        "--batch-correction",
        type=str,
        default="none",
        choices=[
            "none",
            "combat",
            "combat_seq",
            "combat-seq",
            "combatseq",
            "cdf_center",
            "center_scale",
            "center-scale",
            "centerscale",
        ],
        help="Optional train-fold-only batch correction mode (T-R-145/T-R-149).",
    )
    parser.add_argument(
        "--batch-correction-combat-prior-strength",
        type=float,
        default=8.0,
        help="Fixed shrinkage strength for the ComBat-style location/scale adjustment.",
    )
    parser.add_argument(
        "--batch-correction-cdf-n-quantiles",
        type=int,
        default=33,
        help="Number of quantiles used by cdf_center research mapping.",
    )
    parser.add_argument(
        "--batch-correction-cdf-clip-low",
        type=float,
        default=0.01,
        help="Lower quantile clip for cdf_center mapping.",
    )
    parser.add_argument(
        "--batch-correction-cdf-clip-high",
        type=float,
        default=0.99,
        help="Upper quantile clip for cdf_center mapping.",
    )
    parser.add_argument(
        "--batch-label-policy",
        type=str,
        default="none",
        choices=["none", "source", "kmeans2"],
        help=(
            "Batch-label source for train-fold batch correction: "
            "none (no labels), source (dataset-provided labels when available), "
            "kmeans2 (derive pseudo-batches via 2-means clustering)."
        ),
    )
    parser.add_argument(
        "--multiomics-adapter",
        type=str,
        default="none",
        choices=[
            "none",
            "split_halves",
            "metadata_blocks",
            "metadata",
            "metadata_block",
            "feature_metadata",
            "diablo_blocks",
        ],
        help=(
            "Optional benchmark-time multi-omics adapter that derives feature blocks "
            "from the same dataset before FS/classification."
        ),
    )
    parser.add_argument(
        "--multiomics-integrator",
        type=str,
        default="mb_plsda",
        choices=["mb_plsda", "mint", "mint_inductive"],
        help="Integrator used when --multiomics-adapter is enabled.",
    )
    parser.add_argument("--multiomics-study-key", choices=["batch_ids", "site_ids", "groups"], default="batch_ids",
                        help="Training and prediction study IDs for MINT-style centering.")
    parser.add_argument(
        "--multiomics-n-components",
        type=int,
        default=2,
        help="Latent component count for multi-omics integrators.",
    )
    parser.add_argument(
        "--meta-learning-selector",
        type=str,
        default="none",
        choices=["none", "decision_tree", "logistic", "flag_selector_v1"],
        help=(
            "Optional runtime profile selector trained on the records payload at "
            "--meta-learning-records-path (legacy Val-14/15 by default; Val-21 composite payload later)."
        ),
    )
    parser.add_argument(
        "--meta-learning-confidence-threshold",
        type=float,
        default=0.55,
        help="Fallback to v16_ref when meta-learning confidence is below this threshold.",
    )
    parser.add_argument(
        "--meta-learning-records-path",
        type=str,
        default="",
        help=(
            "Optional records payload for runtime meta-learning. "
            "Use this to point Val-21 placeholder profiles at the post-Val-20 composite selector artifact."
        ),
    )
    parser.add_argument(
        "--tier-classifier-mode",
        type=str,
        default="heuristic",
        choices=["heuristic", "learned"],
        help="Tier classifier used for meta-feature tier inference.",
    )
    parser.add_argument(
        "--tier-classifier-model-path",
        type=str,
        default="",
        help=(
            "Optional learned tier-classifier artifact path. "
            "Leave empty to use the default bundled model path once that artifact exists."
        ),
    )
    parser.add_argument(
        "--screening-enabled",
        action="store_true",
        help="Enable Tier-2 interaction-aware screening between prefilter and methods (T-004; opt-in).",
    )
    parser.add_argument(
        "--screening-method",
        type=str,
        default="none",
        choices=["none", "stir", "evalue"],
        help="Tier-2 screening method (used only when --screening-enabled is set).",
    )
    parser.add_argument(
        "--screening-pool-cap",
        type=int,
        default=2000,
        help="Max feature count screened by Tier-2 screening (safety cap).",
    )
    parser.add_argument("--screening-stir-n-neighbors", type=int, default=10)
    parser.add_argument("--screening-stir-n-iter", type=int, default=50)
    parser.add_argument("--screening-stir-keep-fraction", type=float, default=0.5)
    parser.add_argument("--screening-stir-min-features", type=int, default=20)
    parser.add_argument(
        "--screening-ebh-alpha", type=float,
        help="Report full-family e-BH discoveries at this alpha on original IID numeric training columns.",
    )
    parser.add_argument("--screening-evalue-alpha", type=float, default=0.20)
    parser.add_argument("--screening-evalue-min-features", type=int, default=20)
    parser.add_argument(
        "--eval-models-enabled",
        action="store_true",
        help="Enable multi-classifier evaluation proxy during fold scoring (T-001; opt-in).",
    )
    parser.add_argument(
        "--eval-models",
        type=str,
        default="lr_l2,linear_svc,rf_small",
        help="Comma/space-separated model keys used by the evaluation proxy (T-001).",
    )
    parser.add_argument(
        "--eval-aggregate",
        type=str,
        default="mean",
        choices=["mean", "min", "cvar"],
        help="Aggregation for multi-model fold scores (T-001).",
    )
    parser.add_argument(
        "--eval-cvar-alpha",
        type=float,
        default=0.33,
        help="CVaR alpha for --eval-aggregate cvar (T-001).",
    )
    parser.add_argument(
        "--tier-lockout-enabled",
        action="store_true",
        help="Enable easy-tier lockout policy (T-P3-002, opt-in).",
    )
    parser.add_argument(
        "--tier-lockout-tier",
        type=str,
        default="easy",
        choices=["easy", "medium", "hard", "very_hard"],
        help="Tier where lockout activates and routes to fallback methods.",
    )
    parser.add_argument(
        "--tier-lockout-difficulty-source",
        type=str,
        default="historical",
        choices=["historical", "meta_features"],
        help="Tier source used by lockout policy.",
    )
    parser.add_argument(
        "--tier-lockout-fallback-methods",
        type=str,
        default="",
        help="Fallback method stack for lockout; accepts FS preset name or comma/space-separated methods.",
    )
    parser.add_argument(
        "--tier-lockout-fallback-fs-method-set",
        type=str,
        default="",
        help="Fallback FS method-set name for lockout (used when --tier-lockout-fallback-methods is unset).",
    )
    parser.add_argument(
        "--tier-routing-enabled",
        action="store_true",
        help="Enable tier-conditional FS method routing (T-P3-005, opt-in).",
    )
    parser.add_argument(
        "--tier-routing-difficulty-classifier",
        type=str,
        default="meta_features",
        choices=["historical", "meta_features"],
        help="Tier source used by routing policy.",
    )
    parser.add_argument(
        "--tier-routing-table",
        type=str,
        default="",
        help=(
            "Tier routing table as JSON dict or ';'-separated pairs, e.g. "
            "'easy=strict_plus_mrmr;hard=mnpo_dove_sparse_multinomial_extended'."
        ),
    )
    parser.add_argument(
        "--regime-gating-enabled",
        action="store_true",
        help="Enable Val-12 regime-conditional FS gating (T-R-257/T-R-258/T-R-259).",
    )
    parser.add_argument(
        "--regime-gating-difficulty-source",
        type=str,
        default="historical",
        choices=["historical", "meta_features"],
        help="Tier source used by regime gate.",
    )
    parser.add_argument(
        "--regime-gating-target-tier",
        type=str,
        default="very_hard",
        choices=["easy", "medium", "hard", "very_hard"],
        help="Tier considered high-risk by regime gate.",
    )
    parser.add_argument(
        "--regime-gating-min-samples-per-class",
        type=float,
        default=7.0,
        help="Very-hard safeguard trigger: apply fallback when n/classes < threshold.",
    )
    parser.add_argument(
        "--regime-gating-use-expanded-features",
        action="store_true",
        help="Add Fisher F1 / N1 borderline checks to regime gating (T-R-404).",
    )
    parser.add_argument(
        "--regime-gating-min-fisher-f1",
        type=float,
        default=0.10,
        help="Expanded-feature regime gate threshold: fallback when Fisher F1 is below this value.",
    )
    parser.add_argument(
        "--regime-gating-max-n1-borderline",
        type=float,
        default=0.40,
        help="Expanded-feature regime gate threshold: fallback when N1 borderline is above this value.",
    )
    parser.add_argument(
        "--regime-gating-low-p-over-n-threshold",
        type=float,
        default=0.0,
        help=(
            "Low p/n trigger: bypass FS when p/n < threshold. "
            "Default is disabled (0.0); set >0 to re-enable."
        ),
    )
    parser.add_argument(
        "--regime-gating-simple-methods",
        type=str,
        default="",
        help="Simple fallback method stack (preset name or comma/space-separated list).",
    )
    parser.add_argument(
        "--regime-gating-simple-fs-method-set",
        type=str,
        default="strict_plus_mrmr",
        help="Fallback FS method-set used when --regime-gating-simple-methods is unset.",
    )
    parser.add_argument(
        "--regime-gating-very-hard-portfolio-max-methods",
        type=int,
        default=4,
        help="Very-hard safeguard cap for adaptive FS portfolio max methods.",
    )
    parser.add_argument(
        "--regime-gating-very-hard-copula-derandomize-runs",
        type=int,
        default=5,
        help="Very-hard safeguard override for copula derandomization runs.",
    )
    parser.add_argument(
        "--regime-gating-low-p-over-n-mode",
        type=str,
        default="fast_univariate_filter",
        choices=["all_features", "fast_univariate_filter"],
        help="Low p/n fallback behavior. 'fast_univariate_filter' (Val-13 default) applies "
             "ANOVA F-test and keeps top min(200, p/2) features. 'all_features' keeps all features.",
    )
    parser.add_argument(
        "--regime-gating-low-p-over-n-filter-max-k",
        type=int,
        default=200,
        help="Max features to keep when fast_univariate_filter mode is active (T-R-269).",
    )
    parser.add_argument(
        "--regime-gating-very-hard-min-classes",
        type=int,
        default=5,
        help="Gate 1 class-count qualifier: only trigger very-hard fallback when c >= this (T-R-270).",
    )
    # T-R-268: extreme multiclass gate CLI flags.
    parser.add_argument(
        "--regime-gating-extreme-multiclass-enabled",
        action="store_true",
        default=True,
        help="Enable Gate 3: extreme multiclass classifier recovery (T-R-268).",
    )
    parser.add_argument(
        "--no-regime-gating-extreme-multiclass",
        action="store_false",
        dest="regime_gating_extreme_multiclass_enabled",
        help="Disable Gate 3: extreme multiclass classifier recovery.",
    )
    parser.add_argument(
        "--regime-gating-extreme-multiclass-threshold",
        type=int,
        default=8,
        help="Gate 3 fires when class_count >= this threshold (T-R-268).",
    )
    parser.add_argument(
        "--regime-gating-extreme-multiclass-min-samples-per-class",
        type=float,
        default=11.0,
        help="Gate 3 guard: samples per class must be >= this for Gate 3 to fire (T-R-268).",
    )
    parser.add_argument(
        "--mnpo-performance-oracle-mode",
        type=str,
        default="single",
        choices=["single", "multi_model_oracles"],
        help="MNPO performance oracle construction mode (T-002; requires --eval-models-enabled for per-model oracles).",
    )
    parser.add_argument(
        "--folding-method",
        type=str,
        default="pls_da",
        choices=["none", "rff", "tensor_sketch", "pls_da"],
        help="A24/A23 folding stage applied after rank prefilter (default: pls_da with class-count guard).",
    )
    parser.add_argument(
        "--folding-n-components",
        type=int,
        default=512,
        help="Output dimensionality for A24 folding stage.",
    )
    parser.add_argument(
        "--folding-rff-gamma",
        type=float,
        default=None,
        help="RBF gamma for A24 RFF folding (used only when --folding-method rff). If unset, uses 1/n_features.",
    )
    parser.add_argument(
        "--folding-pls-components",
        type=int,
        default=32,
        help="A23 PLS-DA folding components (used only when --folding-method pls_da).",
    )
    parser.add_argument(
        "--disable-folding-pls-scale",
        action="store_true",
        help="Disable internal scaling in A23 PLS-DA folding.",
    )
    parser.add_argument(
        "--folding-pls-min-classes",
        type=int,
        default=5,
        help="Val-3 guardrail: minimum number of classes required to enable PLS-DA folding. "
             "Regressions observed at C<5 (e.g. -0.08 on TOX at C=4). Default: 5.",
    )
    parser.add_argument(
        "--folding-pls-min-n-per-class",
        type=int,
        default=3,
        help="Minimum samples per class required for PLS-DA folding.",
    )
    parser.add_argument(
        "--folding-pls-max-imbalance-ratio",
        type=float,
        default=6.0,
        help="Maximum class-count imbalance ratio allowed for PLS-DA folding.",
    )
    parser.add_argument(
        "--folding-prefilter-k",
        type=int,
        default=0,
        help="Optional rank-prefilter cap applied when folding is enabled (0 keeps --prefilter-top-k behavior).",
    )
    parser.add_argument(
        "--enable-face-domain-projection",
        action="store_true",
        help="Enable A21 Fisherfaces-style PCA->LDA projection on catalog-tagged face-domain datasets.",
    )
    parser.add_argument(
        "--enable-ratio-features",
        action="store_true",
        help="Enable RP-1 log-ratio feature generation stage (opt-in).",
    )
    parser.add_argument(
        "--ratio-pool-size",
        type=int,
        default=80,
        help="Max feature count in the screened pool used for ratio pairing (RP-1).",
    )
    parser.add_argument(
        "--ratio-selection-method",
        type=str,
        default="ktsp",
        choices=["ktsp", "correlation"],
        help="Pair selection heuristic used by the RP-1 ratio stage.",
    )
    parser.add_argument(
        "--ratio-max-pairs",
        type=int,
        default=12000,
        help="Hard cap on the number of candidate feature pairs scored during ratio pairing.",
    )
    parser.add_argument(
        "--max-ratio-features",
        type=int,
        default=30,
        help="Maximum number of ratio/log-ratio features appended by RP-1.",
    )
    parser.add_argument(
        "--ratio-epsilon",
        type=float,
        default=1e-6,
        help="Numerical stability constant added to numerator/denominator in log-ratio features.",
    )
    parser.add_argument(
        "--ratio-abs-value",
        action="store_true",
        help="Apply abs() to log-ratio features after construction (sign-invariant).",
    )
    parser.add_argument(
        "--ratio-allow-nonpositive",
        action="store_true",
        help="Allow ratio construction from non-positive features (may produce unstable ratios).",
    )
    parser.add_argument(
        "--selection-strategy",
        type=str,
        default="mnpo_portfolio",
        choices=["mnpo_portfolio", "legacy_voting"],
        help="FS aggregation regime used inside FeatureSelector.",
    )
    parser.add_argument(
        "--fs-portfolio-size",
        type=int,
        default=6,
        help="MNPO portfolio size (number of selector candidates participating in portfolio weighting).",
    )
    parser.add_argument(
        "--fs-portfolio-size-guard",
        type=str,
        default="none",
        choices=["none", "warn", "raise"],
        help="Guard against fs_portfolio_size < enabled method count (helps catch 'no-effect' additions).",
    )
    parser.add_argument(
        "--enable-fs-adaptive-portfolio-sizing",
        action="store_true",
        help="Enable bounded adaptive portfolio sizing (T-P3-009).",
    )
    parser.add_argument(
        "--fs-adaptive-size-min",
        type=int,
        default=None,
        help="Lower bound for adaptive portfolio size (used only when adaptive sizing is enabled).",
    )
    parser.add_argument(
        "--fs-adaptive-size-max",
        type=int,
        default=None,
        help="Upper bound for adaptive portfolio size (used only when adaptive sizing is enabled).",
    )
    parser.add_argument(
        "--adaptive-sizing-variance-penalty",
        "--fs-adaptive-sizing-variance-penalty",
        dest="fs_adaptive_sizing_variance_penalty",
        action="store_true",
        help="Enable variance penalty in adaptive MNPO portfolio sizing (Val-7 candidate toggle).",
    )
    parser.add_argument(
        "--adaptive-sizing-variance-penalty-strength",
        "--fs-adaptive-sizing-variance-penalty-strength",
        dest="fs_adaptive_sizing_variance_penalty_strength",
        type=float,
        default=0.5,
        help="Strength of adaptive portfolio-size variance penalty (Val-7 candidate toggle).",
    )
    # T-R-266: Pareto-front portfolio sizing CLI flag.
    parser.add_argument(
        "--enable-fs-pareto-portfolio-sizing",
        "--fs-pareto-portfolio-sizing-enabled",
        dest="fs_pareto_portfolio_sizing_enabled",
        action="store_true",
        help="Enable Pareto-front adaptive portfolio sizing (T-R-266; opt-in, replaces fixed min/max bounds).",
    )
    # T-R-271: stability-weighted portfolio aggregation CLI flag.
    parser.add_argument(
        "--fs-stability-weighted-aggregation-enabled",
        dest="fs_stability_weighted_aggregation_enabled",
        action="store_true",
        help="Enable stability-weighted portfolio aggregation (T-R-271; Kuncheva stability × Banzhaf weight).",
    )
    # VAL12_Suggestions: Post-FS feature count safety cap.
    parser.add_argument(
        "--fs-cap-ranking",
        choices=("importance", "pair_coverage"),
        default="importance",
        help="Ranking for over-budget selector outputs, fitted on the feature-selection rows.",
    )
    parser.add_argument(
        "--fs-max-selected-features-ratio",
        type=float,
        default=None,
        help="Post-FS safety cap: max selected features = n_train * ratio (default: 0.5).",
    )
    parser.add_argument(
        "--fs-max-selected-features-cap",
        type=int,
        default=None,
        help="Post-FS safety cap: absolute max selected features (default: 500).",
    )
    parser.add_argument(
        "--enable-fs-mnpo-paradigm-aware-prior",
        action="store_true",
        help="Enable paradigm-aware MNPO reference prior with interaction floor (T-R-128; opt-in).",
    )
    parser.add_argument(
        "--fs-mnpo-interaction-floor",
        type=float,
        default=0.12,
        help="Minimum reference-prior mass reserved for interaction-capable methods (T-R-128).",
    )
    parser.add_argument(
        "--enable-fs-rashomon",
        action="store_true",
        help="Enable post-selection Rashomon importance bounds (T-P3-011).",
    )
    parser.add_argument(
        "--fs-rashomon-max-models",
        type=int,
        default=12,
        help="Maximum candidate models used to estimate Rashomon importance bounds.",
    )
    parser.add_argument(
        "--fs-rashomon-score-tolerance",
        type=float,
        default=0.01,
        help="Score tolerance from best model to include in Rashomon set.",
    )
    parser.add_argument(
        "--fs-mnpo-consensus-exclude-methods",
        nargs="*",
        default=(),
        help="Optional method names to exclude from the MNPO candidate library when synthetic consensus candidates "
        "are present (helps avoid double-counting in portfolio-size experiments).",
    )
    parser.add_argument(
        "--fs-mnpo-consensus-exclude-protect-top-k",
        type=int,
        default=0,
        help="When >0, protect the top-k candidates (by MNPO equilibrium weight) from consensus-exclusion filtering.",
    )
    parser.add_argument(
        "--disable-fs-mnpo-legacy-consensus",
        action="store_true",
        help="Disable the synthetic `legacy_consensus` candidate in the MNPO candidate library (A8.1 diagnostic).",
    )
    parser.add_argument(
        "--disable-fs-mnpo-majority-consensus",
        action="store_true",
        help="Disable the synthetic `majority_consensus` candidate in the MNPO candidate library (A8.1 diagnostic).",
    )
    parser.add_argument("--enable-balanced-fs-subsample", action="store_true")
    parser.add_argument("--fs-min-per-class", type=int, default=2)
    parser.add_argument("--fs-augmentation-ranker", choices=("mrmr_jmi", "cluster_stability", "anova_f", "off"),
                        default="mrmr_jmi", help="Post-selection classical augmentation of the FS core (default on).")
    parser.add_argument("--fs-augmentation-budget", type=int, default=10)
    parser.add_argument("--fs-augmentation-positive-only", action="store_true",
                        help="Stop classical augmentation when the best remaining JMI score is nonpositive.")
    parser.add_argument(
        "--fs-method-timeout-sec",
        type=float,
        default=0.0,
        help="Per feature-selector method timeout in seconds (0 disables).",
    )
    parser.add_argument(
        "--fs-method-max-rss-mb",
        type=float,
        default=0.0,
        help="Per feature-selector method RSS limit in MiB (0 disables).",
    )
    parser.add_argument(
        "--fs-linear-svm-max-iter",
        type=int,
        default=10000,
        help="LinearSVC max_iter for feature-selector methods (liblinear convergence guard).",
    )
    parser.add_argument(
        "--fs-inner-cv-splits",
        type=int,
        default=3,
        help="Inner-CV split count used by the benchmark/runtime FS path (default benchmark setting: 3).",
    )
    parser.add_argument(
        "--fs-inner-cv-repeats",
        type=int,
        default=1,
        help="Inner-CV repeat count used by the benchmark/runtime FS path (default benchmark setting: 1).",
    )
    parser.add_argument(
        "--enable-fs-runtime-racing",
        action="store_true",
        help="Enable OP1.2 runtime-aware candidate racing before full MNPO candidate evaluation.",
    )
    parser.add_argument(
        "--fs-runtime-racing-proxy-splits",
        type=int,
        default=1,
        help="Number of inner-CV splits used for runtime-racing proxy scoring.",
    )
    parser.add_argument(
        "--fs-runtime-racing-keep-fraction",
        type=float,
        default=0.60,
        help="Fraction of candidates retained after runtime-racing proxy scoring.",
    )
    parser.add_argument(
        "--fs-runtime-racing-min-candidates",
        type=int,
        default=4,
        help="Minimum candidate count retained by runtime-racing.",
    )
    parser.add_argument(
        "--fs-runtime-racing-runtime-weight",
        type=float,
        default=0.15,
        help="Runtime penalty weight in runtime-racing proxy objective.",
    )
    parser.add_argument(
        "--fs-runtime-racing-mode",
        type=str,
        default="single_stage",
        choices=["single_stage", "successive_halving"],
        help="Racing policy: legacy single-stage or OP1.3 successive-halving elimination.",
    )
    parser.add_argument(
        "--fs-runtime-racing-stages",
        type=int,
        default=2,
        help="Number of elimination stages for OP1.3 successive-halving racing.",
    )
    parser.add_argument(
        "--fs-runtime-racing-confidence-bound",
        type=str,
        default="none",
        choices=["none", "hoeffding", "bernstein"],
        help="Confidence bound used for OP1.3 racing eliminations.",
    )
    parser.add_argument(
        "--fs-runtime-racing-delta",
        type=float,
        default=0.10,
        help="Tail probability (delta) used in OP1.3 confidence bounds.",
    )
    parser.add_argument(
        "--fs-diversity-oracle-mode",
        type=str,
        default="legacy_jaccard",
        choices=["legacy_jaccard", "mi_redundancy", "pid_mi", "complementarity", "categorical"],
    )
    parser.add_argument(
        "--fs-oracle-fit-mode", default="fixed_subset",
        choices=["fixed_subset", "fold_local"],
        help="Refit candidate selectors inside oracle folds; unsupported upstream fitted stages reject.",
    )
    parser.add_argument(
        "--fs-grouped-lasso-policy", default="strict", choices=["strict", "skip_nominal", "skip_unsupported_draws"],
        help="Allow grouped portfolios to omit Lasso for text targets or skip unsupported numeric Lasso draws.",
    )
    parser.add_argument("--fs-diversity-redundancy-weight", type=float, default=0.6)
    parser.add_argument("--fs-correlation-mode", choices=["legacy", "grouped"], default="legacy")
    parser.add_argument("--fs-correlation-threshold", type=float, default=0.9)
    parser.add_argument("--fs-correlation-block-size", type=int, default=256)
    parser.add_argument("--fs-correlation-min-representatives", type=int, default=2)
    parser.add_argument("--fs-correlation-min-class-count", type=int, default=2)
    parser.add_argument("--fs-correlation-protected-feature-ids", nargs="*", default=[])
    parser.add_argument("--grouped-feature-schema-manifest", default="", help="Required for grouped mode: supplied IDs bound to exact post-loader/post-cap matrix SHA-256.")
    parser.add_argument("--fs-diversity-complementarity-weight", type=float, default=0.35)
    parser.add_argument("--fs-performance-balanced-weight", type=float, default=0.6)
    parser.add_argument("--fs-performance-macro-f1-weight", type=float, default=0.4)
    parser.add_argument("--enable-fs-adaptive-imbalance-score", action="store_true")
    parser.add_argument("--fs-imbalance-ratio-trigger", type=float, default=1.75)
    parser.add_argument("--fs-imbalance-min-classes", type=int, default=3)
    parser.add_argument(
        "--fs-use-tail-risk-oracle",
        action="store_true",
        help="Deprecated no-op (T-DS3): FS tail-risk oracle was removed.",
    )
    parser.add_argument(
        "--fs-tail-risk-alpha",
        type=float,
        default=0.33,
        help="Deprecated no-op (T-DS3).",
    )
    parser.add_argument(
        "--fs-use-regret-oracle",
        action="store_true",
        help="Deprecated no-op (T-DS3): FS regret oracle was removed.",
    )
    parser.add_argument(
        "--fs-use-qre-smoothing",
        action="store_true",
        help="Enable QRE-style smoothing for scalar-oracle pairwise preferences in FS MNPO (opt-in).",
    )
    parser.add_argument(
        "--fs-use-cvar-oracle",
        action="store_true",
        help="Enable CVaR oracle over fold scores (T-R-181).",
    )
    parser.add_argument(
        "--fs-cvar-alpha",
        type=float,
        default=0.33,
        help="Tail mass alpha for the CVaR oracle (T-R-181).",
    )
    parser.add_argument(
        "--fs-qre-temperature-gamma",
        type=float,
        default=1.0,
        help="Gamma multiplier for FS QRE temperature (higher = smoother preferences).",
    )
    parser.add_argument(
        "--fs-use-oracle-redundancy-penalty",
        action="store_true",
        help="Enable oracle-redundancy penalty for FS MNPO oracle weights (opt-in).",
    )
    parser.add_argument(
        "--fs-compute-tremble-sensitivity",
        action="store_true",
        help="Compute tremble-sensitivity diagnostic for FS MNPO equilibrium (opt-in).",
    )
    parser.add_argument(
        "--fs-oracle-weighting-mode",
        type=str,
        default="tritrust",
        choices=["tritrust", "uniform", "shapley", "banzhaf"],
        help="Oracle weighting mode for MNPO payoff aggregation (T-R-184, T-R-251).",
    )
    parser.add_argument(
        "--fs-shapley-n-coalitions-max",
        type=int,
        default=4096,
        help="Maximum coalition count for exact Shapley oracle weights (T-R-184).",
    )
    parser.add_argument(
        "--shapley-bayesian-shrinkage",
        "--fs-shapley-bayesian-shrinkage",
        dest="fs_shapley_bayesian_shrinkage",
        action="store_true",
        help="Enable Bayesian shrinkage on Shapley oracle weights (Val-7 candidate toggle).",
    )
    parser.add_argument(
        "--shapley-bayesian-prior-strength",
        "--fs-shapley-bayesian-prior-strength",
        dest="fs_shapley_bayesian_prior_strength",
        type=float,
        default=8.0,
        help="Prior strength used by Shapley Bayesian shrinkage.",
    )
    parser.add_argument(
        "--fs-use-interaction-oracle",
        action="store_true",
        help="Enable interaction-density oracle in FS MNPO (T-R-142, opt-in).",
    )
    parser.add_argument(
        "--fs-interaction-oracle-min-n-train",
        type=int,
        default=150,
        help="Minimum n_train gate for interaction oracle activation.",
    )
    parser.add_argument(
        "--fs-interaction-oracle-pool-size-cap",
        type=int,
        default=64,
        help="Maximum per-candidate feature pool size used by interaction oracle.",
    )
    parser.add_argument(
        "--fs-interaction-oracle-pair-cap",
        type=int,
        default=20000,
        help="Maximum pair evaluations per candidate in interaction oracle.",
    )
    parser.add_argument(
        "--fs-use-ubayfs-oracle",
        action="store_true",
        help="Enable UBayFS Bayesian ensemble oracle (T-R-186).",
    )
    parser.add_argument(
        "--fs-ubayfs-n-bootstrap",
        type=int,
        default=32,
        help="Bootstrap rounds for UBayFS oracle posterior estimation.",
    )
    parser.add_argument(
        "--fs-ubayfs-min-n",
        type=int,
        default=100,
        help="Minimum sample size gate for UBayFS oracle activation.",
    )
    parser.add_argument(
        "--fs-ubayfs-prior-weight",
        type=float,
        default=0.0,
        help="Prior weight for UBayFS posterior blending (0=uninformative empirical only).",
    )
    parser.add_argument(
        "--fs-use-conformal-uq",
        action="store_true",
        help="Enable conformal-reliability oracle in FS MNPO (opt-in).",
    )
    parser.add_argument(
        "--fs-conformal-uq-alpha",
        type=float,
        default=0.10,
        help="Conformal alpha for FS conformal-reliability oracle.",
    )
    parser.add_argument(
        "--fs-conformal-uq-min-folds",
        type=int,
        default=5,
        help="Minimum successful folds required to apply FS conformal-reliability oracle.",
    )
    parser.add_argument(
        "--fs-fold-preference-mode",
        type=str,
        default="vote",
        choices=["vote", "logistic"],
        help="Pairwise fold comparison mode for repeated-CV FS oracles.",
    )
    parser.add_argument(
        "--fs-use-conformal-efficiency",
        action="store_true",
        help="Enable conformal-efficiency singleton-rate oracle in FS MNPO.",
    )
    parser.add_argument(
        "--fs-conformal-efficiency-method",
        type=str,
        default="split",
        choices=["split", "aps"],
        help="Conformal backend used by the FS efficiency oracle.",
    )
    parser.add_argument(
        "--fs-oracle-weight-js-shrinkage",
        action="store_true",
        help="Apply James-Stein shrinkage to Banzhaf FS oracle weights.",
    )
    parser.add_argument(
        "--fs-oracle-complexity-conditioning",
        action="store_true",
        help="Condition FS oracle weights on dataset complexity profile (T-R-406).",
    )
    parser.add_argument(
        "--fs-payoff-shrinkage-kappa",
        type=float,
        default=0.0,
        help="Shrink aggregated FS payoff matrices toward zero by variance-adaptive strength.",
    )
    parser.add_argument(
        "--fs-rank-aggregation-mode",
        type=str,
        default="none",
        choices=["none", "borda", "rra"],
    )
    parser.add_argument("--enable-fs-wrapper-refine", action="store_true")
    parser.add_argument("--fs-wrapper-refine-top-k", type=int, default=24)
    parser.add_argument("--fs-wrapper-refine-max-add", type=int, default=12)
    parser.add_argument("--fs-wrapper-refine-min-gain", type=float, default=1e-4)
    parser.add_argument("--fs-ova-negative-ratio", type=float, default=2.0)
    parser.add_argument(
        "--fs-ova-min-classes",
        type=int,
        default=5,
        help="Minimum number of classes required to run the OVA candidate generator (multiclass-only gating).",
    )
    parser.add_argument(
        "--fs-ova-min-pos-samples",
        type=int,
        default=2,
        help="Minimum number of positive samples required to include a class in OVA aggregation.",
    )
    parser.add_argument(
        "--fs-ova-class-weight-mode",
        type=str,
        default="uniform",
        choices=["uniform", "sqrt_pos", "pos", "log_pos", "inv_pos", "inv_sqrt_pos", "inv_log_pos"],
        help="Optional OVA aggregation weighting (opt-in).",
    )
    parser.add_argument(
        "--fs-ova-aggregation-mode",
        type=str,
        default="mean",
        choices=["mean", "p_norm"],
        help="OVA class-score aggregation across classes (opt-in).",
    )
    parser.add_argument(
        "--fs-ova-aggregation-p",
        type=float,
        default=4.0,
        help="p for OVA 'p_norm' aggregation (p>1 emphasizes class-specific peaks vs mean).",
    )
    parser.add_argument(
        "--fs-ova-linear-backend",
        type=str,
        default="linear_svm_l1",
        choices=["linear_svm_l1", "elastic_net_lr"],
        help="Linear model used inside the OVA selector for class-specific scoring.",
    )
    parser.add_argument(
        "--enable-fs-ova-calibration",
        action="store_true",
        help="Enable A29 probabilistic calibration weighting in OVA class-specific scoring.",
    )
    parser.add_argument(
        "--fs-ova-calibration-cv",
        type=int,
        default=3,
        help="Cross-validation folds used by OVA calibration (A29).",
    )
    parser.add_argument(
        "--fs-ecoc-min-classes",
        type=int,
        default=4,
        help="Minimum class count required to run ECOC class-aware selector.",
    )
    parser.add_argument(
        "--fs-ecoc-max-ovo-pairs",
        type=int,
        default=8,
        help="Maximum number of confusable class-pair (OVO) ECOC tasks.",
    )
    parser.add_argument(
        "--fs-ecoc-random-code-bits",
        type=int,
        default=4,
        help="Number of random ECOC dichotomy tasks.",
    )
    parser.add_argument(
        "--fs-ecoc-class-complexity-weight",
        type=float,
        default=1.0,
        help="Class-complexity weighting strength for ECOC task aggregation.",
    )
    parser.add_argument(
        "--disable-fs-ecoc-include-ova-tasks",
        action="store_true",
        help="Disable OVA tasks inside ECOC decomposition (OVO + random ECOC only).",
    )
    parser.add_argument(
        "--fs-ecoc-negative-ratio",
        type=float,
        default=2.0,
        help="Negative:positive cap ratio for ECOC one-vs-all tasks.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-min-classes",
        type=int,
        default=3,
        help="Minimum class count required to run the joint multinomial shared-support selector.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-max-features",
        type=int,
        default=256,
        help="Maximum prefiltered feature pool size for joint multinomial selector fitting.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-path-grid-size",
        type=int,
        default=6,
        help="Number of C values in the multinomial elastic-net path.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-min-c",
        type=float,
        default=0.05,
        help="Minimum C in the multinomial elastic-net path.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-max-c",
        type=float,
        default=1.6,
        help="Maximum C in the multinomial elastic-net path.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-l1-ratio",
        type=float,
        default=0.55,
        help="Elastic-net L1 ratio for the joint multinomial selector.",
    )
    parser.add_argument(
        "--fs-joint-multiclass-univariate-blend",
        type=float,
        default=0.20,
        help="Blend weight for MI/F-score relevance in final joint selector scores.",
    )
    parser.add_argument(
        "--fs-dove-min-classes",
        type=int,
        default=3,
        help="Minimum class count required to run A19 DOvE-style class-specific selector.",
    )
    parser.add_argument(
        "--fs-dove-max-pairs-per-class",
        type=int,
        default=4,
        help="Maximum one-vs-each class pairs evaluated per class in A19 selector.",
    )
    parser.add_argument(
        "--fs-dove-path-grid-size",
        type=int,
        default=5,
        help="Number of support-size scaling steps for A19 DOvE path search.",
    )
    parser.add_argument(
        "--fs-dove-specificity-weight",
        type=float,
        default=0.35,
        help="Class-specificity blend weight in A19 DOvE scoring.",
    )
    parser.add_argument(
        "--fs-dove-minority-boost",
        type=float,
        default=0.50,
        help="Inverse class-count weighting exponent for A19 DOvE class weighting.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-min-classes",
        type=int,
        default=3,
        help="Minimum class count required for A20 sparse multinomial selector.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-max-features",
        type=int,
        default=320,
        help="Maximum prefiltered pool size for A20 sparse multinomial fitting.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-path-grid-size",
        type=int,
        default=6,
        help="Number of C values in A20 sparse multinomial path.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-min-c",
        type=float,
        default=0.05,
        help="Minimum C in A20 sparse multinomial regularization path.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-max-c",
        type=float,
        default=1.6,
        help="Maximum C in A20 sparse multinomial regularization path.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-backend",
        type=str,
        default="mixed",
        choices=["l1", "elasticnet", "mixed"],
        help="Sparse multinomial backend mode for A20.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-l1-ratio",
        type=float,
        default=0.70,
        help="Elastic-net l1_ratio when A20 backend includes elastic-net.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-univariate-blend",
        type=float,
        default=0.20,
        help="Blend weight for MI/F relevance in A20 sparse multinomial scores.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-max-iter",
        type=int,
        default=5000,
        help="max_iter for A20 sparse multinomial logistic fits.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-screening-mode",
        type=str,
        default="none",
        choices=[
            "none",
            "prefilter_aggressive",
            "prefilter_balanced",
            "prefilter_conservative",
            "strong",
            "gap_safe",
            "slores",
        ],
        help=(
            "A20-R1 heuristic prefilter mode for sparse multinomial runtime containment. "
            "Use prefilter_aggressive/prefilter_balanced/prefilter_conservative. "
            "Legacy aliases strong/gap_safe/slores remain accepted (deprecated)."
        ),
    )
    parser.add_argument(
        "--fs-sparse-multinomial-screening-keep-fraction",
        type=float,
        default=1.0,
        help="Fraction of prefiltered features retained by A20-R1 screening.",
    )
    parser.add_argument(
        "--fs-sparse-multinomial-screening-min-features",
        type=int,
        default=64,
        help="Minimum retained features under A20-R1 screening.",
    )
    parser.add_argument(
        "--disable-fs-sparse-multinomial-screening-fallback-on-failure",
        action="store_true",
        help="Disable fallback to the unscreened pool when A20-R1 screened sparse path fails.",
    )
    parser.add_argument(
        "--fs-nsc-shrinkage-grid-size",
        type=int,
        default=6,
        help="Number of shrinkage deltas evaluated by A22 nearest shrunken centroids selector.",
    )
    parser.add_argument(
        "--fs-nsc-min-classes",
        type=int,
        default=3,
        help="Minimum class count required to run A22 nearest shrunken centroids selector.",
    )
    parser.add_argument(
        "--fs-nsc-thresholding-mode",
        type=str,
        default="soft",
        choices=["soft", "hard", "order", "auto"],
        help="A27 NSC thresholding variant: soft/hard/order or auto-search across all.",
    )
    parser.add_argument(
        "--fs-nsc-order-quantile",
        type=float,
        default=0.75,
        help="A27 NSC order-threshold quantile (used when mode is order or auto).",
    )
    parser.add_argument(
        "--enable-fs-nsc-deep-shrinkage-search",
        action="store_true",
        help="Enable A27 deep NSC shrinkage grid expansion with quantile-derived deltas.",
    )
    parser.add_argument(
        "--fs-class-pareto-min-classes",
        type=int,
        default=3,
        help="Minimum class count required for A28 class-specific Pareto selector.",
    )
    parser.add_argument(
        "--fs-class-pareto-top-per-class",
        type=int,
        default=64,
        help="Per-class candidate budget before A28 Pareto dominance filtering.",
    )
    parser.add_argument(
        "--fs-class-pareto-global-fraction",
        type=float,
        default=0.40,
        help="Additional global candidate fraction mixed into A28 candidate pool.",
    )
    parser.add_argument(
        "--fs-class-pareto-minority-boost",
        type=float,
        default=0.50,
        help="Minority-class weighting exponent used by A28 class-specific scoring.",
    )
    parser.add_argument(
        "--fs-class-pareto-kw-weight",
        type=float,
        default=0.25,
        help="Rank-based (KW-family) score weight in A28 class-specific relevance.",
    )
    parser.add_argument(
        "--fs-sdr-min-classes",
        type=int,
        default=3,
        help="Minimum class count required to run SDR selectors (SIR/SAVE/PFC).",
    )
    parser.add_argument(
        "--fs-sdr-prefilter-max-features",
        type=int,
        default=512,
        help="Max prefiltered candidate pool size used by SDR selectors.",
    )
    parser.add_argument(
        "--fs-sdr-n-components",
        type=int,
        default=3,
        help="Number of SDR directions used for feature scoring.",
    )
    parser.add_argument(
        "--fs-sdr-covariance-ridge",
        type=float,
        default=1e-3,
        help="Ridge regularization added to SDR covariance estimates.",
    )
    parser.add_argument(
        "--enable-fs-per-class-quota",
        action="store_true",
        help="Enable A26 per-class quota feature allocation overlay for class-specific selectors.",
    )
    parser.add_argument(
        "--disable-fs-per-class-quota",
        dest="enable_fs_per_class_quota",
        action="store_false",
        help="Disable A26 per-class quota feature allocation overlay.",
    )
    # Val-3 Promotion: enable per-class quota by default.
    parser.set_defaults(enable_fs_per_class_quota=True)
    parser.add_argument(
        "--fs-per-class-quota-min-per-class",
        type=int,
        default=1,
        help="Minimum selected features requested per class under A26 quota overlay.",
    )
    parser.add_argument(
        "--fs-per-class-quota-max-fraction",
        type=float,
        default=0.60,
        help="Maximum fraction of final selected features that can be quota-forced by A26.",
    )
    parser.add_argument(
        "--fs-hsic-lasso-alpha",
        type=float,
        default=0.01,
        help="A25 HSIC Lasso non-negative L1 regularization strength.",
    )
    parser.add_argument(
        "--fs-hsic-lasso-prefilter-max-features",
        type=int,
        default=128,
        help="Maximum prefiltered candidate count for A25 HSIC Lasso fitting.",
    )
    parser.add_argument(
        "--fs-hsic-lasso-feature-sigma",
        type=float,
        default=0.0,
        help="RBF sigma for A25 feature kernels (<=0 uses per-feature median heuristic).",
    )
    parser.add_argument(
        "--fs-hsic-lasso-target-sigma",
        type=float,
        default=0.0,
        help="RBF sigma for A25 regression target kernel (classification uses delta kernel).",
    )
    parser.add_argument(
        "--fs-hsic-lasso-relevance-blend",
        type=float,
        default=0.20,
        help="Blend weight for HSIC relevance in A25 combined ranking.",
    )
    parser.add_argument(
        "--fs-hsic-lasso-max-iter",
        type=int,
        default=4000,
        help="Maximum solver iterations for A25 HSIC Lasso fit.",
    )
    parser.add_argument(
        "--fs-hsic-lasso-preallocate-design",
        action="store_true",
        help="Fill one Fortran-order HSIC Lasso design and allow the solver to use it in place.",
    )
    parser.add_argument(
        "--enable-fs-mrmr-mi-redundancy",
        action="store_true",
        help="Enable MI-based mRMR redundancy penalty tiers (T-R-126; default uses legacy Pearson).",
    )
    parser.add_argument(
        "--fs-mrmr-mi-n-bins",
        type=int,
        default=8,
        help="Bin count for binned-MI redundancy estimation in mRMR/CMIM/FCBF.",
    )
    parser.add_argument(
        "--fs-mrmr-max-unique-pair-evaluations",
        type=int,
        default=0,
        help="Opt-in cap for ordered mRMR redundancy pairs; 0 preserves unlimited legacy behavior.",
    )
    parser.add_argument(
        "--fs-mrmr-max-runtime-seconds",
        type=float,
        default=0.0,
        help="Opt-in mRMR wall-clock cap in seconds; 0 preserves unlimited legacy behavior.",
    )
    parser.add_argument(
        "--fs-mrmr-budget-fallback-mode",
        choices=("empty", "relevance_only"),
        default="empty",
        help="On an opt-in mRMR cap breach, return no candidate or use explicit relevance-only fallback.",
    )
    parser.add_argument(
        "--fs-cmim-min-samples",
        type=int,
        default=60,
        help="Minimum samples required to activate CMIM selector.",
    )
    parser.add_argument(
        "--fs-cmim-n-bins",
        type=int,
        default=8,
        help="Bin count for CMIM conditional-MI estimation.",
    )
    parser.add_argument(
        "--fs-fcbf-n-bins",
        type=int,
        default=8,
        help="Bin count for FCBF symmetric-uncertainty estimation.",
    )
    parser.add_argument("--fs-ipss-path-grid-size", type=int, default=7)
    parser.add_argument("--fs-ipss-min-c", type=float, default=0.08)
    parser.add_argument("--fs-ipss-max-c", type=float, default=1.20)
    parser.add_argument("--fs-ipss-target-fdr", type=float, default=0.15)
    parser.add_argument("--fs-ipss-null-shuffle-rounds", type=int, default=1)
    parser.add_argument("--enable-fs-ipss-eats-threshold", action="store_true")
    parser.add_argument("--fs-ipss-eats-exclusion-quantile", type=float, default=0.90)
    parser.add_argument("--fs-ipss-eats-min-threshold", type=float, default=0.45)
    parser.add_argument(
        "--fs-ipss-importance-model",
        type=str,
        default="linear_svm",
        choices=["linear_svm", "gradient_boosting", "random_forest"],
    )
    parser.add_argument(
        "--fs-ipss-gate-min-classes",
        type=int,
        default=0,
        help="If >0, IPSS only runs when n_classes >= threshold (0 disables this gate).",
    )
    parser.add_argument(
        "--fs-ipss-gate-min-p-over-n",
        type=float,
        default=0.0,
        help="If >0, IPSS only runs when (p/n) >= threshold (0 disables this gate).",
    )
    parser.add_argument("--fs-cluster-corr-threshold", type=float, default=0.85)
    parser.add_argument("--fs-cluster-max-per-cluster", type=int, default=2)
    parser.add_argument("--fs-cluster-min-freq", type=float, default=0.55)
    parser.add_argument("--enable-fs-stability-loss-guided-validation", action="store_true")
    parser.add_argument("--fs-stability-validation-fraction", type=float, default=0.25)
    parser.add_argument("--fs-stability-validation-quantile", type=float, default=0.40)
    parser.add_argument("--fs-stability-validation-min-samples", type=int, default=6)
    parser.add_argument(
        "--fs-stability-threshold-method",
        type=str,
        default="fixed",
        choices=["fixed", "eats", "cpss"],
        help="Thresholding mode for stability selectors (fixed vs EATS vs CPSS-calibrated threshold).",
    )
    parser.add_argument(
        "--fs-stability-target-pfer",
        type=float,
        default=1.0,
        help="Target PFER budget used when --fs-stability-threshold-method cpss is active.",
    )
    parser.add_argument("--fs-copula-knockoff-draws", type=int, default=30)
    parser.add_argument("--fs-copula-alpha-kn", type=float, default=0.10)
    parser.add_argument("--fs-copula-alpha-ebh", type=float, default=0.20)
    parser.add_argument("--fs-copula-truncation-level", type=int, default=5)
    parser.add_argument(
        "--fs-copula-generator",
        type=str,
        default="copula",
        choices=["copula", "deepdrk"],
        help="Knockoff generator backend: copula (DTDCKe) or deepdrk (CPU-only low-rank residual sampler).",
    )
    parser.add_argument(
        "--fs-copula-deepdrk-latent-fraction",
        type=float,
        default=0.35,
        help="Latent rank fraction used by deepdrk knockoff generator.",
    )
    parser.add_argument(
        "--fs-copula-deepdrk-noise-scale",
        type=float,
        default=1.0,
        help="Residual noise scale used by deepdrk knockoff generator.",
    )
    parser.add_argument(
        "--fs-copula-derandomize-runs",
        type=int,
        default=5,
        help="Derandomized knockoff aggregation runs (K). Use 20 for T-R-110 experiments.",
    )
    parser.add_argument("--fs-copula-stabilizer-runs", type=int, default=1)
    parser.add_argument("--enable-fs-copula-stabilizer-ebh", action="store_true")
    parser.add_argument("--fs-copula-stabilizer-seed-stride", type=int, default=997)
    parser.add_argument("--fs-copula-reuse-fitted-vine", action="store_true",
                        help="Reuse exact D-vine preparation within each selector fit.")
    parser.add_argument(
        "--fs-importance-uq-enabled",
        action="store_true",
        help="Enable reporting-only feature-importance fold-variance diagnostics (T-P3-006).",
    )
    parser.add_argument(
        "--fs-importance-uq-min-cv-folds",
        type=int,
        default=3,
        help="Minimum successful folds required for importance-UQ reporting.",
    )
    parser.add_argument("--fs-decorrelated-stability-eps", type=float, default=1e-3)
    parser.add_argument(
        "--fs-decorrelated-stability-min-max-abs-corr",
        type=float,
        default=0.0,
        help="If >0, decorrelated stability is skipped when the prefiltered pool's max abs corr is below this threshold.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-pool-factor",
        type=float,
        default=2.5,
        help="Initial pool multiplier for iterative redundancy-pruning wrapper.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-max-rounds",
        type=int,
        default=32,
        help="Maximum feature-removal rounds for iterative redundancy-pruning wrapper.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-min-improvement",
        type=float,
        default=-0.002,
        help="Minimum accepted inner-CV score delta per pruning step.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-max-cumulative-loss",
        type=float,
        default=0.02,
        help="Stop iterative pruning once the cumulative score delta drops below -budget (sum of per-round deltas).",
    )
    parser.add_argument(
        "--fs-iterative-pruning-redundancy-weight",
        type=float,
        default=0.65,
        help="Redundancy-vs-relevance tradeoff in pruning priority (0..1).",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-prefilter-cap",
        type=int,
        default=220,
        help="Max prefilter pool size for runtime-bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-candidate-fraction",
        type=float,
        default=0.35,
        help="Per-round fraction of removal candidates evaluated in bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-min-candidates",
        type=int,
        default=4,
        help="Minimum per-round candidate removals evaluated in bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-max-evaluations",
        type=int,
        default=48,
        help="Maximum wrapper score evaluations in bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-max-runtime-seconds",
        type=float,
        default=30.0,
        help="Wall-clock time budget (seconds) for bounded iterative pruning.",
    )
    parser.add_argument(
        "--disable-fs-iterative-pruning-bounded-class-gating",
        action="store_true",
        help="Disable class-aware candidate-budget gating in bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-multiclass-scale",
        type=float,
        default=0.70,
        help="Candidate-budget multiplier when classes > 2 in bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-imbalance-trigger",
        type=float,
        default=2.5,
        help="Imbalance ratio threshold for additional candidate-budget downscaling in bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-imbalance-scale",
        type=float,
        default=0.75,
        help="Candidate-budget multiplier when imbalance threshold is exceeded in bounded iterative pruning.",
    )
    parser.add_argument(
        "--enable-fs-iterative-pruning-bounded-cpss-overlay",
        action="store_true",
        help="Enable A16 CPSS-style complementary-pairs stability overlay for bounded iterative pruning.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-cpss-pairs",
        type=int,
        default=4,
        help="Number of complementary pairs used by CPSS overlay.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-cpss-stability-threshold",
        type=float,
        default=0.60,
        help="Minimum CPSS support frequency for stable features.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-cpss-min-stable-features",
        type=int,
        default=2,
        help="Minimum stable-support size required before CPSS overlay can switch.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-cpss-min-jaccard",
        type=float,
        default=0.35,
        help="Minimum Jaccard overlap with base bounded support required for CPSS switch.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-bounded-cpss-max-score-drop",
        type=float,
        default=0.005,
        help="Maximum allowed wrapper-score drop when CPSS overlay switches support.",
    )
    parser.add_argument(
        "--enable-fs-iterative-pruning-class-pareto-prefilter",
        action="store_true",
        help="Enable A17 class-dominance-aware Pareto prefilter before iterative pruning wrappers.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-min-classes",
        type=int,
        default=3,
        help="Minimum number of classes required to activate A17 Pareto prefilter.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-top-per-class",
        type=int,
        default=64,
        help="Per-class candidate budget used by A17 Pareto prefilter before dominance ranking.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-global-fraction",
        type=float,
        default=0.40,
        help="Additional global candidate fraction mixed into A17 Pareto prefilter candidate pool.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-minority-boost",
        type=float,
        default=0.50,
        help="Minority-class weighting exponent for A17 Pareto prefilter class-specific scores.",
    )
    parser.add_argument(
        "--enable-fs-iterative-pruning-class-pareto-stability-gate",
        action="store_true",
        help="Enable A18 conservative stability gate on top of A17 class-Pareto prefilter.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-stability-subsamples",
        type=int,
        default=6,
        help="Number of stratified subsample rounds used by the A18 stability gate.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-stability-fraction",
        type=float,
        default=0.70,
        help="Subsample train fraction used by the A18 stability gate.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-stability-threshold",
        type=float,
        default=0.55,
        help="Support-frequency threshold for stable candidates in the A18 gate.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-stability-min-overlap",
        type=float,
        default=0.50,
        help="Minimum stable-overlap recall required to keep raw Pareto support in A18.",
    )
    parser.add_argument(
        "--fs-iterative-pruning-class-pareto-stability-min-stable-features",
        type=int,
        default=4,
        help="Minimum number of stable candidates required by the A18 gate.",
    )
    parser.add_argument(
        "--disable-fs-iterative-pruning-class-pareto-stability-fallback-on-failure",
        action="store_true",
        help="Disable A18 fallback-to-global-prefilter when the stability gate fails hard.",
    )
    parser.add_argument("--enable-diversity-oracle", action="store_true")
    parser.add_argument(
        "--disable-fs-stability-oracle",
        action="store_true",
        help="Disable the MNPO stability oracle for the benchmark/runtime FS path.",
    )
    parser.add_argument(
        "--disable-fs-complexity-oracle",
        action="store_true",
        help="Disable the MNPO complexity oracle for the benchmark/runtime FS path.",
    )
    parser.add_argument(
        "--disable-fs-robust-oracle",
        action="store_true",
        help="Disable the MNPO robust oracle for the benchmark/runtime FS path.",
    )
    parser.add_argument("--enable-hybrid-model-cv", action="store_true")
    parser.add_argument(
        "--model-cv-lr-max-iter",
        type=int,
        default=10000,
        help="max_iter for LogisticRegression model-candidate CV (lbfgs/saga).",
    )
    parser.add_argument("--model-cv-balanced-weight", type=float, default=0.6)
    parser.add_argument("--model-cv-macro-f1-weight", type=float, default=0.4)
    parser.add_argument(
        "--enable-model-cv-runtime-containment",
        action="store_true",
        help=(
            "Enable OP1.1 runtime-aware model-candidate containment for model-CV "
            "selection on high-p/multiclass/sparse-class regimes."
        ),
    )
    parser.add_argument(
        "--model-cv-runtime-max-candidates",
        type=int,
        default=0,
        help=(
            "Hard cap on model-CV candidates after containment prioritization "
            "(0 enables auto-cap based on data regime)."
        ),
    )
    parser.add_argument(
        "--model-cv-runtime-high-p-over-n-threshold",
        type=float,
        default=40.0,
        help="Auto-containment trigger: treat tasks with p/n >= threshold as high-p.",
    )
    parser.add_argument(
        "--model-cv-runtime-high-class-threshold",
        type=int,
        default=6,
        help="Auto-containment trigger: treat tasks with n_classes >= threshold as high-class-count.",
    )
    parser.add_argument(
        "--model-cv-runtime-min-class-count-threshold",
        type=int,
        default=12,
        help="Auto-containment trigger: treat tasks with min class count <= threshold as sparse-class.",
    )
    parser.add_argument(
        "--model-candidate-profile",
        type=str,
        default="default",
        choices=sorted(MODEL_CANDIDATE_PROFILES.keys()),
        help=(
            "Optional named downstream model-candidate profile. "
            "'a11_medium_mismatch' sets exactly: lr svm_rbf svm_linear dlda knn nb vote_ensemble."
        ),
    )
    parser.add_argument(
        "--model-candidates",
        nargs="+",
        default=[],
        choices=[
            "ebm",
            "tabdpt",
            "ridge",
            "hist_gradient_boosting",
            "ktsp_classifier",
            "golub_weighted_vote",
            "lr",
            "svm_rbf",
            "svm_linear",
            "dlda",
            "shrinkage_lda",
            "nsc",
            "pls_da_classifier",
            "gpc",
            "nb",
            "vote_ensemble",
            "rp_ensemble",
            "dbda",
            "gqda",
            "bc_svm_linear",
            "sglnn",
            "rff_lr",
            "near_subspace",
            "spatial_median_da",
            "copula_da",
            "cada_tent1",
            "cada_tent2",
            "cada_hinge2",
            "tabm",
            "realmlp",
            "cpda",
            "elastic_net_lr",
            "rf",
            "knn",
            "xgb",
            "lgbm",
            "extra_tree",
            "catboost",
            "tabpfn",
        ],
        help="Explicit model candidate set for CV selection (overrides include-* flags).",
    )
    parser.add_argument(
        "--classifier-selection-mode",
        type=str,
        default="legacy",
        choices=["legacy", "mnpo_hybrid", "tune_first"],
        help="Classifier selection regime: legacy model-CV, MNPO hybrid oracle selection, or tune-first MNPO.",
    )
    parser.add_argument(
        "--classifier-oracle-k",
        type=int,
        default=1,
        help="Top-k classifier families retained by MNPO classifier oracle (mnpo_hybrid mode).",
    )
    parser.add_argument(
        "--classifier-oracle-weighting-mode",
        type=str,
        default="tritrust",
        choices=["tritrust", "uniform", "banzhaf", "shapley"],
        help="Oracle weighting mode for classifier MNPO (mnpo_hybrid mode).",
    )
    parser.add_argument(
        "--disable-classifier-oracle-calibration",
        action="store_true",
        help="Disable Brier-based calibration oracle in mnpo_hybrid classifier selection.",
    )
    parser.add_argument(
        "--disable-classifier-oracle-worst-class",
        action="store_true",
        help="Disable worst-class-recall oracle in mnpo_hybrid classifier selection.",
    )
    parser.add_argument(
        "--disable-classifier-oracle-james-stein",
        action="store_true",
        help="Disable James-Stein shrinkage over classifier-oracle weights in mnpo_hybrid mode.",
    )
    parser.add_argument(
        "--enable-classifier-oracle-cvar",
        action="store_true",
        help="Add a CVaR fold-tail oracle to classifier MNPO scoring (opt-in).",
    )
    parser.add_argument(
        "--classifier-oracle-cvar-alpha",
        type=float,
        default=0.33,
        help="Tail mass alpha used by the classifier CVaR oracle.",
    )
    parser.add_argument(
        "--enable-classifier-oracle-dynamic-complexity",
        action="store_true",
        help="Use tuned-model complexity metrics instead of the static classifier prior.",
    )
    parser.add_argument(
        "--enable-calibration-reporting",
        action="store_true",
        help="Emit final-model ECE/Brier calibration metrics in benchmark output.",
    )
    parser.add_argument(
        "--enable-classifier-posthoc-calibration",
        action="store_true",
        help="Enable opt-in post-hoc probability calibration for the final classifier.",
    )
    parser.add_argument(
        "--classifier-posthoc-calibration-method",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "isotonic"],
        help="Post-hoc calibration method for the final classifier.",
    )
    parser.add_argument(
        "--classifier-posthoc-calibration-fraction",
        type=float,
        default=0.20,
        help="Training fraction reserved for post-hoc calibration when enabled.",
    )
    parser.add_argument(
        "--classifier-posthoc-calibration-min-calibration",
        type=int,
        default=20,
        help="Minimum calibration holdout size for post-hoc classifier calibration.",
    )
    parser.add_argument(
        "--disable-classifier-posthoc-calibration-refinement-stopping",
        action="store_true",
        help="Allow post-hoc calibration even when holdout calibration loss worsens.",
    )
    parser.add_argument(
        "--enable-classifier-oracle-portfolio-diversity",
        action="store_true",
        help="Apply greedy diversity filtering when extracting the top-k classifier portfolio.",
    )
    parser.add_argument(
        "--classifier-oracle-portfolio-overlap-threshold",
        type=float,
        default=0.75,
        help="OOF prediction-overlap threshold used by classifier portfolio diversity filtering.",
    )
    parser.add_argument(
        "--classifier-oracle-portfolio-corr-threshold",
        type=float,
        default=0.85,
        help="Correctness-correlation threshold used by classifier portfolio diversity filtering.",
    )
    parser.add_argument(
        "--disable-classifier-oracle-hoeffding-racing",
        action="store_true",
        help="Disable Hoeffding racing for classifier elimination in mnpo_hybrid mode.",
    )
    parser.add_argument(
        "--classifier-oracle-hoeffding-delta",
        type=float,
        default=0.10,
        help="Delta used by Hoeffding racing in mnpo_hybrid classifier selection.",
    )
    parser.add_argument(
        "--disable-classifier-oracle-bbc",
        action="store_true",
        help="Disable BBC bootstrap bias correction in classifier oracle scoring.",
    )
    parser.add_argument(
        "--classifier-oracle-bbc-bootstrap-rounds",
        type=int,
        default=200,
        help="Bootstrap rounds for BBC correction in classifier oracle scoring.",
    )
    parser.add_argument(
        "--classifier-oracle-bbc-ci-level",
        type=float,
        default=0.90,
        help="Confidence level for BBC interval reporting in classifier oracle scoring.",
    )
    parser.add_argument(
        "--enable-classifier-oracle-ensemble",
        action="store_true",
        help="Enable ensemble over MNPO top-k classifier families (mnpo_hybrid mode).",
    )
    parser.add_argument(
        "--classifier-oracle-ensemble-voting-mode",
        type=str,
        default="hard",
        choices=["hard", "soft"],
        help="Voting mode for MNPO classifier ensemble. 'soft' uses predict_proba with Nash weights (B2).",
    )
    parser.add_argument(
        "--enable-classifier-oracle-greedy-ensemble",
        action="store_true",
        help="Enable greedy ensemble selection with replacement (B1, Caruana 2004).",
    )
    parser.add_argument(
        "--classifier-oracle-greedy-ensemble-rounds",
        type=int,
        default=10,
        help="Maximum rounds of greedy model addition in ensemble selection (B1).",
    )
    parser.add_argument(
        "--enable-classifier-oracle-candidate-pruning",
        action="store_true",
        help="Enable leave-one-out marginal-contribution pruning of candidates before oracle game (B3).",
    )
    parser.add_argument(
        "--classifier-oracle-candidate-pruning-threshold",
        type=float,
        default=0.0,
        help="Marginal contribution threshold for candidate pruning; candidates below this are dropped (B3).",
    )
    parser.add_argument(
        "--enable-classifier-oracle-incumbent-early-stopping",
        action="store_true",
        help="Enable incumbent-based early stopping in Hoeffding racing (B8).",
    )
    parser.add_argument(
        "--classifier-oracle-behavior-profile",
        type=str,
        default="current",
        choices=["current", "val18_compat"],
        help=(
            "Classifier-oracle behavior profile. "
            "'current' enables the post-val-18 multiclass fixes; "
            "'val18_compat' emulates the val-18 tagged classifier-oracle behavior."
        ),
    )
    parser.add_argument(
        "--classifier-oracle-complexity-shrinkage",
        action="store_true",
        help="Scale classifier-oracle James-Stein shrinkage by dataset complexity (T-R-406).",
    )
    parser.add_argument(
        "--exclude-classifiers",
        nargs="+",
        default=[],
        help=(
            "Classifier families to remove from the candidate pool before regime gating. "
            "Accepts a space/comma-separated list."
        ),
    )
    parser.add_argument(
        "--classifier-regime-candidate-exclusions",
        nargs="+",
        default=[],
        help=(
            "Regime-specific classifier exclusions encoded as regime:family "
            "(for example: hdlss_moderate:tabpfn standard:tabpfn)."
        ),
    )
    parser.add_argument(
        "--classifier-complexity-prior-override",
        nargs="+",
        action="append",
        default=[],
        help=(
            "Override classifier complexity priors with family=value entries "
            "(for example: lr=0.75 svm_linear=0.85)."
        ),
    )
    parser.add_argument(
        "--disable-classifier-oracle-per-family-flaml",
        action="store_true",
        help="Disable per-family FLAML HPO dispatch in mnpo_hybrid mode.",
    )
    parser.add_argument(
        "--classification-backend",
        type=str,
        default="sklearn",
        choices=["sklearn", "flaml", "optuna"],
        help="Stage-2 classifier backend used after FS feature selection.",
    )
    parser.add_argument(
        "--flaml-time-budget",
        type=int,
        default=60,
        help="FLAML time budget in seconds (used only when --classification-backend flaml).",
    )
    parser.add_argument(
        "--optuna-time-budget",
        type=int,
        default=120,
        help="Optuna optimization timeout in seconds (used only when --classification-backend optuna).",
    )
    parser.add_argument(
        "--optuna-n-trials",
        type=int,
        default=25,
        help="Maximum Optuna trials (used only when --classification-backend optuna).",
    )
    parser.add_argument("--include-elastic-net-model", action="store_true")
    parser.add_argument("--include-rf-model", action="store_true")
    parser.add_argument("--include-knn-model", action="store_true")
    parser.add_argument("--include-svm-linear-model", action="store_true")
    parser.add_argument("--include-dlda-model", action="store_true")
    parser.add_argument("--include-nsc-model", action="store_true")
    parser.add_argument("--include-pls-da-model", action="store_true")
    parser.add_argument("--include-gpc-model", action="store_true")
    parser.add_argument("--include-nb-model", action="store_true")
    parser.add_argument("--include-vote-ensemble-model", action="store_true")
    parser.add_argument("--include-rp-ensemble-model", action="store_true")
    parser.add_argument("--include-dbda-model", action="store_true")
    parser.add_argument("--include-gqda-model", action="store_true")
    parser.add_argument("--include-bc-svm-linear-model", action="store_true")
    parser.add_argument("--include-sglnn-model", action="store_true")
    parser.add_argument("--include-xgb-model", action="store_true")
    parser.add_argument("--include-lgbm-model", action="store_true")
    parser.add_argument("--include-extra-tree-model", action="store_true")
    parser.add_argument("--include-catboost-model", action="store_true")
    parser.add_argument("--include-tabpfn-model", action="store_true")
    parser.add_argument(
        "--enable-stage2-ratio-augmentation",
        action="store_true",
        help="Enable post-FS ratio feature augmentation for final classifier training.",
    )
    parser.add_argument(
        "--stage2-ratio-max-features",
        type=int,
        default=16,
        help="Maximum number of post-FS ratio features appended in stage-2 augmentation.",
    )
    parser.add_argument(
        "--stage2-ratio-selection-method",
        type=str,
        default="correlation",
        choices=["correlation", "ktsp"],
        help="Pair scoring heuristic for stage-2 ratio augmentation.",
    )
    parser.add_argument(
        "--stage2-ratio-epsilon",
        type=float,
        default=1e-6,
        help="Numerical epsilon used in stage-2 ratio construction.",
    )
    parser.add_argument(
        "--enable-classifier-conformal",
        action="store_true",
        help="Enable split-conformal prediction-set diagnostics for the selected Stage-2 classifier.",
    )
    parser.add_argument(
        "--classifier-conformal-alpha",
        type=float,
        default=0.10,
        help="Conformal alpha (target miscoverage) for classifier prediction sets.",
    )
    parser.add_argument(
        "--classifier-conformal-calibration-fraction",
        type=float,
        default=0.25,
        help="Calibration split fraction used by split-conformal diagnostics.",
    )
    parser.add_argument(
        "--classifier-conformal-min-calibration",
        type=int,
        default=20,
        help="Minimum calibration samples required to apply classifier conformal diagnostics.",
    )
    parser.add_argument(
        "--classifier-conformal-output-sets",
        action="store_true",
        help="Emit per-sample conformal prediction sets in run artifacts (can increase artifact size).",
    )
    parser.add_argument(
        "--classifier-conformal-method",
        type=str,
        default="split",
        choices=["split", "aps", "raps", "cross"],
        help="Conformal method for classifier diagnostics (split baseline or MAPIE-style aps/raps/cross).",
    )
    parser.add_argument(
        "--stage2-representation-scope", choices=("conditional", "fold_local"), default="conditional",
        help="Learn numeric features on outer training rows (conditional) or refit them inside each sklearn classifier CV fold.",
    )
    parser.add_argument(
        "--stage2-allocation", choices=("legacy", "eligible"), default="legacy",
        help="Apply the candidate limit before admission or to eligible models by family.",
    )
    parser.add_argument(
        "--stage2-selection-rule", choices=("mean", "paired"), default="mean",
        help="Choose the highest mean or a stable candidate within one paired standard error.",
    )
    parser.add_argument(
        "--stage2-paired-margin", type=float, default=0.0,
        help="Minimum practical tie band in units of the classifier CV score.",
    )
    parser.add_argument(
        "--stage2-scoring", choices=STAGE2_SCORERS, default="balanced_accuracy",
        help=("Ordinary sklearn classifier CV objective. Probability objectives require native "
              "or calibrated probabilities. ROC AUC uses macro one-vs-rest for multiclass; "
              "negative Brier uses the unscaled multiclass sum and standard binary Brier."),
    )
    parser.add_argument(
        "--stage2-max-train-test-gap",
        type=float,
        default=0.0,
        help=(
            "Maximum allowed train-test balanced-accuracy gap for classifier candidates. "
            "Candidates exceeding this gap are rejected. 0.0 = disabled (T-R-246)."
        ),
    )
    parser.add_argument(
        "--stage2-tree-complexity-penalty-enabled",
        action="store_true",
        help="Enable soft score penalty for tree-based classifier candidates proportional to their train-test gap (T-R-246).",
    )
    parser.add_argument(
        "--stage2-tree-complexity-penalty-strength",
        type=float,
        default=0.1,
        help="Strength multiplier for the tree-model complexity penalty (T-R-246).",
    )
    parser.add_argument(
        "--use-sota-matched-classifiers",
        action="store_true",
        help=(
            "For each dataset, run an additional published-protocol classifier "
            "profile. Result provenance labels it exact, family_proxy, or "
            "unavailable; family proxies are not paper reproductions. The normal "
            "baseline config is always run as well."
        ),
    )

    parser.add_argument(
        "--enable-maqc-pairing",
        action="store_true",
        help="Enable MAQC-II style selector+classifier pairing search (baseline config only unless --maqc-pairing-all-configs is set).",
    )
    parser.add_argument(
        "--maqc-fs-method-sets",
        nargs="+",
        default=[],
        choices=sorted(FS_METHOD_SETS.keys()),
        help="FS method presets to consider when --enable-maqc-pairing is active (default: strict_plus_mrmr, mnpo_rankagg_extended, mnpo_ova_extended).",
    )
    parser.add_argument(
        "--maqc-pairing-all-configs",
        action="store_true",
        help="Apply MAQC pairing search to every ablation config (default: baseline config only).",
    )
    parser.add_argument(
        "--maqc-pairing-min-improvement",
        type=float,
        default=0.0,
        help="Minimum absolute model-CV score improvement required to switch away from the configured selector.",
    )
    parser.add_argument(
        "--maqc-pairing-min-improvement-se-mult",
        type=float,
        default=0.0,
        help="If >0, also require improvement >= (mult * combined CV standard error) before switching selectors.",
    )

    parser.add_argument("--ablation-profile", type=str, default="core", choices=["none", "core", "full"])

    parser.add_argument(
        "--emit-summary",
        action="store_true",
        help="Emit a compact per-run JSON summary capturing FS method preset, portfolio, oracle weights, DF families, diagnostics and runtime breakdowns.",
    )
    parser.add_argument(
        "--summary-dir",
        type=str,
        default="",
        help="Directory for per-run summary JSONs (default: alongside other outputs in the run directory).",
    )

    parser.add_argument("--disable-df-robust", action="store_true")
    parser.add_argument("--disable-df-lrt", action="store_true")
    parser.add_argument("--disable-support-filter", action="store_true")
    parser.add_argument("--disable-cdf-transform", action="store_true")
    parser.add_argument("--disable-cdf-reliability-gate", action="store_true")
    parser.add_argument("--disable-low-gof-downweight", action="store_true")
    parser.add_argument("--disable-rank-prefilter", action="store_true")
    parser.add_argument(
        "--disable-prefilter",
        dest="disable_rank_prefilter",
        action="store_true",
        help="Disable the rank prefilter stage (alias for --disable-rank-prefilter).",
    )
    parser.add_argument(
        "--enable-prefilter",
        dest="disable_rank_prefilter",
        action="store_false",
        help="Force-enable the rank prefilter stage.",
    )
    parser.add_argument("--enable-df-cv", action="store_true")
    parser.add_argument("--enable-dist-stability-weight", action="store_true")
    parser.add_argument(
        "--fs-method-set",
        type=str,
        default="mnpo_class_pareto_extended",
        choices=sorted(FS_METHOD_SETS.keys()),
        help="Preset FS stack for the baseline configuration.",
    )

    parser.add_argument(
        "--allow-synthetic-fallback",
        dest="allow_synthetic_fallback",
        action="store_true",
        help="Enable synthetic fallback when real dataset loading fails.",
    )
    parser.add_argument(
        "--no-synthetic-fallback",
        dest="allow_synthetic_fallback",
        action="store_false",
        help="Fail when synthetic fallback is disabled.",
    )
    parser.set_defaults(allow_synthetic_fallback=False)
    parser.add_argument(
        "--dataset-integrity-policy",
        type=str,
        default="error",
        choices=["fallback", "skip", "error"],
        help=(
            "Policy when a loaded dataset fails class-diversity sanity checks "
            "(n_classes/min class count)."
        ),
    )
    parser.add_argument(
        "--dataset-min-classes",
        type=int,
        default=2,
        help="Minimum required number of classes after dataset loading.",
    )
    parser.add_argument(
        "--dataset-min-class-count",
        type=int,
        default=1,
        help="Minimum required samples per class after dataset loading.",
    )

    parser.add_argument("--synthetic-sample-cap", type=int, default=2500)
    parser.add_argument("--synthetic-feature-cap", type=int, default=10000)

    parser.add_argument("--output-dir", type=str, default="run_artifacts/validation/df_fs_benchmark")
    return parser
