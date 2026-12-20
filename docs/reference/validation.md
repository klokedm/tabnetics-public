---
title: Validation
nav_order: 10
parent: Reference
---

ROC AUC sensitivity, validation suites and historical replay of deprecated numbered campaigns.

Package source: [`tabnetics.validation`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/validation)

## Package overview

Run validation suites with ``tabnetics-validation-suite``. The campaign job builders, ``tabnetics-validation-plan``, and ``tabnetics-validation-shard`` support historical replay of deprecated numbered campaigns. Evidence-bearing validation uses the HuggingFace mirror of public upstream datasets and defaults to ``dataset_integrity_policy="error"``.

## Documented symbols

- `CORE_PROJECT_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L91). Module-level constant exported by the package surface.
- `REPO_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L92). Module-level constant exported by the package surface.
- `DEFAULT_MAX_PODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L104). Module-level constant exported by the package surface.
- `VALIDATION_SEEDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L105). Module-level constant exported by the package surface.
- `DEPRECATED_VALIDATION_EXCLUSIONS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L108). Module-level constant exported by the package surface.
- `def build_jobs_legacy(*, include_feature_smoke: bool = True, include_validation_suite: bool = True) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L694).
- `def build_jobs_validation1(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L928). Validation-1: full-catalog 5-seed runs for baseline + single-feature toggles.
- `def build_jobs_validation4(*, dataset_shards: int = 6) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1163). Validation-4: 3-profile decomposition + PLS-DA guardrail on 6 pods.
- `def build_jobs_validation5(*, dataset_shards: int = 6, val4_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1340). Validation-5: baseline anchor vs complete B+C+D candidate on 6 pods.
- `def build_jobs_validation6(*, dataset_shards: int = 6, val5_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1491). Validation-6: two-profile signal check on the 67-dataset Val-5 catalog.
- `def build_jobs_validation7(*, dataset_shards: int = 6, val6_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1694). Validation-7: classifier upgrade + continuous shrinkage on the 67-dataset catalog.
- `def build_jobs_validation8(*, dataset_shards: int = 6, val7_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1902). Validation-8: all approved fixes + Stage-2 classifier support on 67 datasets.
- `def build_jobs_validation9(*, dataset_shards: int = 6, val8_root: Optional[Path] = None, runtime_profile: str = 'full') -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L2104). Validation-9: comprehensive full-stack run with classifier selection A/B.
- `def build_jobs_validation10(*, dataset_shards: int = 6, val9_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L2371). Validation-10: simple-vs-MNPO usage across all pipeline stages.
- `def build_jobs_validation11(*, dataset_shards: int = 4, val10_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L2652). Validation-11 v2: 2×2 factorial stage decomposition + extensions.
- `def build_jobs_validation12(*, dataset_shards: int = 6, val11_root: Optional[Path] = None, val10_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L3309). Validation-12: regime-conditional gating comparison.
- `def build_jobs_validation13(*, dataset_shards: int = 8, val12_root: Optional[Path] = None, val11_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L3735). Validation-13: gate fixes + profile expansion + ablation + FS-fraction sweep.
- `VALIDATION14_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4375). Module-level constant exported by the package surface.
- `VALIDATION14_ACTIVATION_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4414). Module-level constant exported by the package surface.
- `VALIDATION14_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4424). Module-level constant exported by the package surface.
- `def build_jobs_validation14(*, dataset_shards: int = 6, val13_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4876). Validation-14 full matrix (20 profiles x 35 datasets x 9 seeds).
- `def build_jobs_validation14_activation_smoke(*, dataset_shards: int = 6, val13_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4893). Validation-14 activation smoke (same profiles, 6 datasets, single seed).
- `VALIDATION15_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4932). Module-level constant exported by the package surface.
- `VALIDATION15_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4934). Module-level constant exported by the package surface.
- `def build_jobs_validation15(*, dataset_shards: int = 6, val14_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5272). Validation-15 focused matrix (9 profiles x 35 datasets x 9 seeds).
- `VALIDATION16_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5302). Module-level constant exported by the package surface.
- `VALIDATION16_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5334). Module-level constant exported by the package surface.
- `VALIDATION17_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5349). Module-level constant exported by the package surface.
- `VALIDATION17_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5351). Module-level constant exported by the package surface.
- `def build_jobs_validation16(*, dataset_shards: int = 9, val15_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5668). Validation-16 focused matrix (11 profiles x 64 datasets x 9 seeds).
- `def build_jobs_validation17(*, dataset_shards: int = 9, val15_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5685). Validation-17 focused matrix: Val-16 profile rerun on the packaged after-FS default.
- `VAL18_FULL64` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5731). Module-level constant exported by the package surface.
- `VAL18_DIAG24` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5733). Module-level constant exported by the package surface.
- `VAL18_SINGLETON_METHODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5761). Module-level constant exported by the package surface.
- `VAL18_CLASSIFIER_UNIVERSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5804). Module-level constant exported by the package surface.
- `VAL19_ADDED_CLASSIFIERS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5840). Module-level constant exported by the package surface.
- `VAL19_HDLSS_EXTREME_OLD` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5850). Module-level constant exported by the package surface.
- `VAL19_HDLSS_EXTREME_NEW` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5866). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_OLD` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5868). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_NEW` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5889). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_CPU_OLD` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5894). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_CPU_NEW` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5897). Module-level constant exported by the package surface.
- `TABARENA_DEFAULT_OFFICIAL_FOLDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6181). Module-level constant exported by the package surface.
- `VALIDATION18_ANCHORS_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6302). Module-level constant exported by the package surface.
- `def build_jobs_validation18_anchors(*, dataset_shards: int = 9, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6314). Val-18 Family A: 8 anchor/control profiles x 64 datasets x 9 seeds.
- `VALIDATION18_SINGLETONS_PROFILE_IDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6408). Module-level constant exported by the package surface.
- `def build_jobs_validation18_singletons(*, dataset_shards: int = 9, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6415). Val-18 Family M: 39 methods x 2 variants (raw/scaffold) x 64 datasets x 5 seeds.
- `VALIDATION18_MNPO_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6518). Module-level constant exported by the package surface.
- `def build_jobs_validation18_mnpo(*, dataset_shards: int = 9, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6549). Val-18 Family N: MNPO/oracle profiles x 64 datasets x 5 seeds.
- `VALIDATION18_STAGE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6715). Module-level constant exported by the package surface.
- `def build_jobs_validation18_stage(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6762). Val-18 Families D+P+S(D/P): stage/scaffold matrix x 24 diagnostic datasets x 5 seeds.
- `VALIDATION18_CLASSIFIERS_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6991). Module-level constant exported by the package surface.
- `def build_jobs_validation18_classifiers(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7025). Val-18 Family C + S04: CPU classifier sweep plus TabPFN-only reruns.
- `VALIDATION19_CLASSIFIERS_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7236). Module-level constant exported by the package surface.
- `def build_jobs_validation19_classifiers(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7300). Val-19 required surface: 7 singleton diagnostics + 4 pool reruns + 2 oracle-compat controls.
- `VALIDATION20_ENSEMBLE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7464). Module-level constant exported by the package surface.
- `VALIDATION20_ORACLE_DIAGNOSTIC_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7509). Module-level constant exported by the package surface.
- `VALIDATION20_EXTENSION_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7554). Module-level constant exported by the package surface.
- `def build_jobs_validation20_ensemble(*, dataset_shards: int = 7, val17_root: Optional[Path] = None, include_oracle_diagnostics: bool = True) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7559). Val-20 extension lane: Family E + classifier-MNPO diagnostics on DIAG24.
- `VAL20_CORE_CLASSIFIER_POOL` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7775). Module-level constant exported by the package surface.
- `VAL20_EXPANDED_CLASSIFIER_POOL` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7786). Module-level constant exported by the package surface.
- `VAL20_EXPANDED_CLASSIFIER_POOL_NO_TABPFN` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7787). Module-level constant exported by the package surface.
- `VAL20_CUSTOM_FLAML_FAMILIES` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7791). Module-level constant exported by the package surface.
- `VALIDATION20_BRIDGE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7812). Module-level constant exported by the package surface.
- `VALIDATION20_FLAML_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7857). Module-level constant exported by the package surface.
- `VALIDATION20_TUNE_FIRST_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7897). Module-level constant exported by the package surface.
- `VALIDATION20_TABPFN_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7956). Module-level constant exported by the package surface.
- `VALIDATION20_PIPELINE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7980). Module-level constant exported by the package surface.
- `VALIDATION20_LR_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8025). Module-level constant exported by the package surface.
- `VALIDATION20_WAVE1_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8049). Module-level constant exported by the package surface.
- `VALIDATION20_WAVE2_RESERVED_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8063). Module-level constant exported by the package surface.
- `VALIDATION20_WAVE3_RESERVED_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8082). Module-level constant exported by the package surface.
- `VALIDATION20_TABARENA_W1_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8118). Module-level constant exported by the package surface.
- `VALIDATION20_TABARENA_W2_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8137). Module-level constant exported by the package surface.
- `VALIDATION20_TABARENA_W3_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8164). Module-level constant exported by the package surface.
- `def build_jobs_validation20_tabarena_w1(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8192). Val-20 TabArena Wave 1: probe refresh vs competitive challenger.
- `def build_jobs_validation20_tabarena_w2(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8245). Val-20 TabArena Wave 2: full-catalog refresh and challengers.
- `def build_jobs_validation20_tabarena_w3(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8309). Val-20 TabArena Wave 3: final chase between the top candidates and baseline.
- `def build_jobs_validation20_wave1(*, dataset_shards: int = 8, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8372). Val-20 Wave 1: the currently runnable main-validation Val-20 lane.
- `VALIDATION18_CLS_ORACLE_WT_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8920). Module-level constant exported by the package surface.
- `def build_jobs_validation18_cls_oracle_wt(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8936). Val-18 Family W: classifier-oracle weighting sweep on DIAG24.
- `def build_jobs_validation13_clf_oracle(*, dataset_shards: int = 4, val12_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9056). Validation-13 classifier oracle comparison — standalone 2×2 factorial.
- `VAL21_RV_HOLDOUT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9466). Module-level constant exported by the package surface.
- `VAL21_SPEC_TEMPLATE_PATH` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9481). Module-level constant exported by the package surface.
- `VALIDATION21_PHASE1_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9483). Module-level constant exported by the package surface.
- `def build_jobs_validation21_phase1(*, dataset_shards: int = 8, val17_root: Optional[Path] = None, spec_path: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9730).
- `def build_jobs_validation21_phase2(*, dataset_shards: int = 4, val17_root: Optional[Path] = None, spec_path: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9754).
- `def main() -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9828).
- `class Job` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L10).
- `class BenchmarkProfile` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L18).
- `class TabArenaPlanProfile` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L28).
- `VALIDATION20_TABARENA_PLAN_KINDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L46). Module-level constant exported by the package surface.
- `VALIDATION21_PLAN_KINDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L52). Module-level constant exported by the package surface.
- `FS_BASE_METHODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L101). Module-level constant exported by the package surface.
- `class AblationConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L110).
- `def extract_meta_features(X: np.ndarray, y: np.ndarray) -> Dict[str, float]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L119). Extract dataset meta-features useful for tier assignment / analysis.
- `CATALOG` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L213). Module-level constant exported by the package surface.
- `DATASET_SETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L214). Module-level constant exported by the package surface.
- `COMPONENT_DEFAULTS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L231). Module-level constant exported by the package surface.
- `NOOP_COMPONENTS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L257). Module-level constant exported by the package surface.
- `def load_feature_selection_dataset(spec: ValidationDatasetSpec, seed: int, allow_synthetic_fallback: bool, sample_cap: int, feature_cap: int, source_policy: Optional[str] = None, class_integrity_policy: str = 'error', class_min_classes: int = 2, class_min_class_count: int = 1, require_hf_source: bool = False) -> LoadedTabularDataset` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L276). Bind the suite catalog, checkout and injectable source readers for this call.
- `def resolve_dataset_ids(catalog: Dict[str, ValidationDatasetSpec], dataset_sets: Sequence[str], explicit_ids: Sequence[str], exclude_ids: Sequence[str], pipelines: Sequence[str], max_datasets: Optional[int]) -> List[str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L934).
- `def build_ablation_configs(profile: str, base_components: Dict[str, bool], pipelines: Sequence[str], constrained_components: Optional[Sequence[str]] = None) -> List[AblationConfig]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L983).
- `def run_validation_suite(args: argparse.Namespace) -> Path` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L1080).
- `def build_arg_parser() -> argparse.ArgumentParser` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite_cli.py#L32).
- `def roc_auc_after_deletion(y_true, y_score, *, positive_label = 1) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/auc.py#L16). Return ROC AUC after dropping each row in turn, holding scores fixed.
- `def summarize_panel(cells: Sequence[Mapping], *, datasets: Sequence[str], seeds: Sequence[int], profiles: Sequence[str], control: str, pools: Mapping[str, Sequence[str]] | None = None, harm_tail_size: int | None = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/classifier_regret.py#L129). Compare predeclared decisions and, separately, optimistic hindsight scores.
- `METRICS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L34). Module-level constant exported by the package surface.
- `def utility(scores)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L37). Fixed utility in both base predictions and measured paired outcomes.
- `def source_folds(cases, n_folds)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L73). Exact source folds, independent of input row ordering or observed scores.
- `def fit_guard_router(cases, actions, features, *, frozen_source_ids, output: Path, n_folds = 4, minimum_support = 3)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L192). Fit on development cases only, save and reload a privately trusted artifact.
- `def route_record(router, descriptor)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L258). Runtime evidence without outcome lookups or raw source identifiers.
- `def score_decision(decision, case)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L278). Join independently frozen decisions to complete paired score records.
- `def panel_report(records)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L363).
- `def source_auc(y_true, scores, sources, *, positive_label = 1, sample_weight = None, pair_matrix = False) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L51). Decompose binary AUC by source, with optional positive × negative source tables.
- `def auc_interval(y_true, lower, upper, *, positive_label = 1, sample_weight = None) -> tuple[float, float]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L103). Extrema for independent score intervals. Linked errors give only outer bounds.
- `def accuracy_sensitivity(y_true, candidate, reference, *, max_flips: int) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L120). Attainable difference of ordinary accuracies after up to k binary label flips.
- `def selection_regret(losses: Mapping[str, float | None], *, reference: str, selected: str, deployed_loss: float) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L140). Decompose retrospective opportunity, selection and execution on one matched panel.
- `def harm_tail(loss_increase, *, k: int) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L173). Worst k matched units by loss increase, with the independent threshold sum.
- `def crossed_effects(values)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L16). Split a change between view and head using all four matched refits.
- `def allocate_credit(effect, shares)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L33). Distribute one fixed signed block effect with nonnegative prior shares.
- `def missing_paths(values, missing, *, coefficient, indicator, fill, baseline, fill_error)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L39). Split a linear contribution into value and recording paths for one field.
- `def permutation_movement(values, proxy, donors, *, coefficient)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L74). Mean squared movements under the same complete donor permutation.
- `def coalition_interval(effects, weights, *, lower, upper)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L103). Bound a fixed legal game with None for unresolved effects.

## Related modules

- `tabnetics.validation.core.shard_runner` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/core/shard_runner.py). Replay a single shard from a deprecated validation campaign using the plan and shard artifacts emitted by ``tabnetics-validation-plan``.
- `tabnetics.validation.suite_reports` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite_reports.py). Validation-suite CSVs, dataset manifest, failures and metadata.
- `tabnetics.validation.suite_summary` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite_summary.py). Dataset, configuration and domain aggregates for validation-suite rows.
- `tabnetics.validation.plan_balancing` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_balancing.py). Weighted dataset partitioning and shard placement for historical validation jobs.
- `tabnetics.validation.plan_serialization` - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_serialization.py). Serialize version 1 validation plans, shard assignments and human-readable work splits.

## Module details

### `tabnetics.validation.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/__init__.py)

Run validation suites with ``tabnetics-validation-suite``. The campaign job builders, ``tabnetics-validation-plan``, and ``tabnetics-validation-shard`` support historical replay of deprecated numbered campaigns. Evidence-bearing validation uses the HuggingFace mirror of public upstream datasets and defaults to ``dataset_integrity_policy="error"``.

No top-level public symbols are exported directly from this module.

### `tabnetics.validation.generate_plan`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py)

Generate sharded validation plans with ``tabnetics-validation-plan`` for historical replay of deprecated campaigns.

- `CORE_PROJECT_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L91). Module-level constant exported by the package surface.
- `REPO_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L92). Module-level constant exported by the package surface.
- `DEFAULT_MAX_PODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L104). Module-level constant exported by the package surface.
- `VALIDATION_SEEDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L105). Module-level constant exported by the package surface.
- `DEPRECATED_VALIDATION_EXCLUSIONS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L108). Module-level constant exported by the package surface.
- `def build_jobs_legacy(*, include_feature_smoke: bool = True, include_validation_suite: bool = True) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L694).
- `def build_jobs_validation1(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L928). Validation-1: full-catalog 5-seed runs for baseline + single-feature toggles.
- `def build_jobs_validation4(*, dataset_shards: int = 6) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1163). Validation-4: 3-profile decomposition + PLS-DA guardrail on 6 pods.
- `def build_jobs_validation5(*, dataset_shards: int = 6, val4_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1340). Validation-5: baseline anchor vs complete B+C+D candidate on 6 pods.
- `def build_jobs_validation6(*, dataset_shards: int = 6, val5_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1491). Validation-6: two-profile signal check on the 67-dataset Val-5 catalog.
- `def build_jobs_validation7(*, dataset_shards: int = 6, val6_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1694). Validation-7: classifier upgrade + continuous shrinkage on the 67-dataset catalog.
- `def build_jobs_validation8(*, dataset_shards: int = 6, val7_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L1902). Validation-8: all approved fixes + Stage-2 classifier support on 67 datasets.
- `def build_jobs_validation9(*, dataset_shards: int = 6, val8_root: Optional[Path] = None, runtime_profile: str = 'full') -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L2104). Validation-9: comprehensive full-stack run with classifier selection A/B.
- `def build_jobs_validation10(*, dataset_shards: int = 6, val9_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L2371). Validation-10: simple-vs-MNPO usage across all pipeline stages.
- `def build_jobs_validation11(*, dataset_shards: int = 4, val10_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L2652). Validation-11 v2: 2×2 factorial stage decomposition + extensions.
- `def build_jobs_validation12(*, dataset_shards: int = 6, val11_root: Optional[Path] = None, val10_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L3309). Validation-12: regime-conditional gating comparison.
- `def build_jobs_validation13(*, dataset_shards: int = 8, val12_root: Optional[Path] = None, val11_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L3735). Validation-13: gate fixes + profile expansion + ablation + FS-fraction sweep.
- `VALIDATION14_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4375). Module-level constant exported by the package surface.
- `VALIDATION14_ACTIVATION_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4414). Module-level constant exported by the package surface.
- `VALIDATION14_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4424). Module-level constant exported by the package surface.
- `def build_jobs_validation14(*, dataset_shards: int = 6, val13_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4876). Validation-14 full matrix (20 profiles x 35 datasets x 9 seeds).
- `def build_jobs_validation14_activation_smoke(*, dataset_shards: int = 6, val13_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4893). Validation-14 activation smoke (same profiles, 6 datasets, single seed).
- `VALIDATION15_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4932). Module-level constant exported by the package surface.
- `VALIDATION15_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L4934). Module-level constant exported by the package surface.
- `def build_jobs_validation15(*, dataset_shards: int = 6, val14_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5272). Validation-15 focused matrix (9 profiles x 35 datasets x 9 seeds).
- `VALIDATION16_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5302). Module-level constant exported by the package surface.
- `VALIDATION16_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5334). Module-level constant exported by the package surface.
- `VALIDATION17_DATASETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5349). Module-level constant exported by the package surface.
- `VALIDATION17_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5351). Module-level constant exported by the package surface.
- `def build_jobs_validation16(*, dataset_shards: int = 9, val15_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5668). Validation-16 focused matrix (11 profiles x 64 datasets x 9 seeds).
- `def build_jobs_validation17(*, dataset_shards: int = 9, val15_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5685). Validation-17 focused matrix: Val-16 profile rerun on the packaged after-FS default.
- `VAL18_FULL64` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5731). Module-level constant exported by the package surface.
- `VAL18_DIAG24` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5733). Module-level constant exported by the package surface.
- `VAL18_SINGLETON_METHODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5761). Module-level constant exported by the package surface.
- `VAL18_CLASSIFIER_UNIVERSE` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5804). Module-level constant exported by the package surface.
- `VAL19_ADDED_CLASSIFIERS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5840). Module-level constant exported by the package surface.
- `VAL19_HDLSS_EXTREME_OLD` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5850). Module-level constant exported by the package surface.
- `VAL19_HDLSS_EXTREME_NEW` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5866). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_OLD` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5868). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_NEW` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5889). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_CPU_OLD` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5894). Module-level constant exported by the package surface.
- `VAL19_HDLSS_MODERATE_CPU_NEW` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L5897). Module-level constant exported by the package surface.
- `TABARENA_DEFAULT_OFFICIAL_FOLDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6181). Module-level constant exported by the package surface.
- `VALIDATION18_ANCHORS_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6302). Module-level constant exported by the package surface.
- `def build_jobs_validation18_anchors(*, dataset_shards: int = 9, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6314). Val-18 Family A: 8 anchor/control profiles x 64 datasets x 9 seeds.
- `VALIDATION18_SINGLETONS_PROFILE_IDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6408). Module-level constant exported by the package surface.
- `def build_jobs_validation18_singletons(*, dataset_shards: int = 9, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6415). Val-18 Family M: 39 methods x 2 variants (raw/scaffold) x 64 datasets x 5 seeds.
- `VALIDATION18_MNPO_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6518). Module-level constant exported by the package surface.
- `def build_jobs_validation18_mnpo(*, dataset_shards: int = 9, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6549). Val-18 Family N: MNPO/oracle profiles x 64 datasets x 5 seeds.
- `VALIDATION18_STAGE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6715). Module-level constant exported by the package surface.
- `def build_jobs_validation18_stage(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6762). Val-18 Families D+P+S(D/P): stage/scaffold matrix x 24 diagnostic datasets x 5 seeds.
- `VALIDATION18_CLASSIFIERS_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L6991). Module-level constant exported by the package surface.
- `def build_jobs_validation18_classifiers(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7025). Val-18 Family C + S04: CPU classifier sweep plus TabPFN-only reruns.
- `VALIDATION19_CLASSIFIERS_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7236). Module-level constant exported by the package surface.
- `def build_jobs_validation19_classifiers(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7300). Val-19 required surface: 7 singleton diagnostics + 4 pool reruns + 2 oracle-compat controls.
- `VALIDATION20_ENSEMBLE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7464). Module-level constant exported by the package surface.
- `VALIDATION20_ORACLE_DIAGNOSTIC_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7509). Module-level constant exported by the package surface.
- `VALIDATION20_EXTENSION_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7554). Module-level constant exported by the package surface.
- `def build_jobs_validation20_ensemble(*, dataset_shards: int = 7, val17_root: Optional[Path] = None, include_oracle_diagnostics: bool = True) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7559). Val-20 extension lane: Family E + classifier-MNPO diagnostics on DIAG24.
- `VAL20_CORE_CLASSIFIER_POOL` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7775). Module-level constant exported by the package surface.
- `VAL20_EXPANDED_CLASSIFIER_POOL` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7786). Module-level constant exported by the package surface.
- `VAL20_EXPANDED_CLASSIFIER_POOL_NO_TABPFN` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7787). Module-level constant exported by the package surface.
- `VAL20_CUSTOM_FLAML_FAMILIES` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7791). Module-level constant exported by the package surface.
- `VALIDATION20_BRIDGE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7812). Module-level constant exported by the package surface.
- `VALIDATION20_FLAML_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7857). Module-level constant exported by the package surface.
- `VALIDATION20_TUNE_FIRST_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7897). Module-level constant exported by the package surface.
- `VALIDATION20_TABPFN_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7956). Module-level constant exported by the package surface.
- `VALIDATION20_PIPELINE_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L7980). Module-level constant exported by the package surface.
- `VALIDATION20_LR_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8025). Module-level constant exported by the package surface.
- `VALIDATION20_WAVE1_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8049). Module-level constant exported by the package surface.
- `VALIDATION20_WAVE2_RESERVED_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8063). Module-level constant exported by the package surface.
- `VALIDATION20_WAVE3_RESERVED_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8082). Module-level constant exported by the package surface.
- `VALIDATION20_TABARENA_W1_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8118). Module-level constant exported by the package surface.
- `VALIDATION20_TABARENA_W2_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8137). Module-level constant exported by the package surface.
- `VALIDATION20_TABARENA_W3_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8164). Module-level constant exported by the package surface.
- `def build_jobs_validation20_tabarena_w1(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8192). Val-20 TabArena Wave 1: probe refresh vs competitive challenger.
- `def build_jobs_validation20_tabarena_w2(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8245). Val-20 TabArena Wave 2: full-catalog refresh and challengers.
- `def build_jobs_validation20_tabarena_w3(*, dataset_shards: int = 8) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8309). Val-20 TabArena Wave 3: final chase between the top candidates and baseline.
- `def build_jobs_validation20_wave1(*, dataset_shards: int = 8, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8372). Val-20 Wave 1: the currently runnable main-validation Val-20 lane.
- `VALIDATION18_CLS_ORACLE_WT_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8920). Module-level constant exported by the package surface.
- `def build_jobs_validation18_cls_oracle_wt(*, dataset_shards: int = 7, val17_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L8936). Val-18 Family W: classifier-oracle weighting sweep on DIAG24.
- `def build_jobs_validation13_clf_oracle(*, dataset_shards: int = 4, val12_root: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9056). Validation-13 classifier oracle comparison — standalone 2×2 factorial.
- `VAL21_RV_HOLDOUT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9466). Module-level constant exported by the package surface.
- `VAL21_SPEC_TEMPLATE_PATH` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9481). Module-level constant exported by the package surface.
- `VALIDATION21_PHASE1_PROFILE_MANIFEST` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9483). Module-level constant exported by the package surface.
- `def build_jobs_validation21_phase1(*, dataset_shards: int = 8, val17_root: Optional[Path] = None, spec_path: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9730).
- `def build_jobs_validation21_phase2(*, dataset_shards: int = 4, val17_root: Optional[Path] = None, spec_path: Optional[Path] = None) -> List[Job]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9754).
- `def main() -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/generate_plan.py#L9828).

### `tabnetics.validation.plan_models`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py)

Immutable records shared by campaign builders, shard placement and serialization.

- `class Job` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L10).
- `class BenchmarkProfile` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L18).
- `class TabArenaPlanProfile` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L28).
- `VALIDATION20_TABARENA_PLAN_KINDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L46). Module-level constant exported by the package surface.
- `VALIDATION21_PLAN_KINDS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/plan_models.py#L52). Module-level constant exported by the package surface.

### `tabnetics.validation.suite`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py)

Unified validation suite for FS, DF, and integrated pipeline benchmarks, backing ``tabnetics-validation-suite`` while enforcing the packaged dataset-integrity defaults and the HuggingFace public-source mirror workflow for evidence-bearing validation datasets.

- `REPO_ROOT` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L98). Module-level constant exported by the package surface.
- `FS_BASE_METHODS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L101). Module-level constant exported by the package surface.
- `class AblationConfig` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L110).
- `def extract_meta_features(X: np.ndarray, y: np.ndarray) -> Dict[str, float]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L119). Extract dataset meta-features useful for tier assignment / analysis.
- `CATALOG` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L213). Module-level constant exported by the package surface.
- `DATASET_SETS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L214). Module-level constant exported by the package surface.
- `COMPONENT_DEFAULTS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L231). Module-level constant exported by the package surface.
- `NOOP_COMPONENTS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L257). Module-level constant exported by the package surface.
- `def load_feature_selection_dataset(spec: ValidationDatasetSpec, seed: int, allow_synthetic_fallback: bool, sample_cap: int, feature_cap: int, source_policy: Optional[str] = None, class_integrity_policy: str = 'error', class_min_classes: int = 2, class_min_class_count: int = 1, require_hf_source: bool = False) -> LoadedTabularDataset` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L276). Bind the suite catalog, checkout and injectable source readers for this call.
- `def resolve_dataset_ids(catalog: Dict[str, ValidationDatasetSpec], dataset_sets: Sequence[str], explicit_ids: Sequence[str], exclude_ids: Sequence[str], pipelines: Sequence[str], max_datasets: Optional[int]) -> List[str]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L934).
- `def build_ablation_configs(profile: str, base_components: Dict[str, bool], pipelines: Sequence[str], constrained_components: Optional[Sequence[str]] = None) -> List[AblationConfig]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L983).
- `def run_validation_suite(args: argparse.Namespace) -> Path` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L1080).
- `def main() -> None` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite.py#L1435).

### `tabnetics.validation.suite_cli`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite_cli.py)

Argument definitions and dataset listing for tabnetics-validation-suite.

- `def build_arg_parser() -> argparse.ArgumentParser` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/suite_cli.py#L32).

### `tabnetics.validation.auc`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/auc.py)

Sensitivity of binary ROC AUC to individual observations.

- `def roc_auc_after_deletion(y_true, y_score, *, positive_label = 1) -> np.ndarray` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/auc.py#L16). Return ROC AUC after dropping each row in turn, holding scores fixed.

### `tabnetics.validation.classifier_regret`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/classifier_regret.py)

Paired classifier comparisons after training and prediction are complete.

- `def summarize_panel(cells: Sequence[Mapping], *, datasets: Sequence[str], seeds: Sequence[int], profiles: Sequence[str], control: str, pools: Mapping[str, Sequence[str]] | None = None, harm_tail_size: int | None = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/classifier_regret.py#L129). Compare predeclared decisions and, separately, optimistic hindsight scores.

### `tabnetics.validation.router_guard`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py)

Research-only source-group cross-fitting with the actual runtime router.

- `METRICS` (constant) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L34). Module-level constant exported by the package surface.
- `def utility(scores)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L37). Fixed utility in both base predictions and measured paired outcomes.
- `def source_folds(cases, n_folds)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L73). Exact source folds, independent of input row ordering or observed scores.
- `def fit_guard_router(cases, actions, features, *, frozen_source_ids, output: Path, n_folds = 4, minimum_support = 3)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L192). Fit on development cases only, save and reload a privately trusted artifact.
- `def route_record(router, descriptor)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L258). Runtime evidence without outcome lookups or raw source identifiers.
- `def score_decision(decision, case)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L278). Join independently frozen decisions to complete paired score records.
- `def panel_report(records)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/router_guard.py#L363).

### `tabnetics.validation.diagnostics`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py)

Opt-in diagnostics on fixed, aligned evaluation predictions.

- `def source_auc(y_true, scores, sources, *, positive_label = 1, sample_weight = None, pair_matrix = False) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L51). Decompose binary AUC by source, with optional positive × negative source tables.
- `def auc_interval(y_true, lower, upper, *, positive_label = 1, sample_weight = None) -> tuple[float, float]` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L103). Extrema for independent score intervals. Linked errors give only outer bounds.
- `def accuracy_sensitivity(y_true, candidate, reference, *, max_flips: int) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L120). Attainable difference of ordinary accuracies after up to k binary label flips.
- `def selection_regret(losses: Mapping[str, float | None], *, reference: str, selected: str, deployed_loss: float) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L140). Decompose retrospective opportunity, selection and execution on one matched panel.
- `def harm_tail(loss_increase, *, k: int) -> dict` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/diagnostics.py#L173). Worst k matched units by loss increase, with the independent threshold sum.

### `tabnetics.validation.explanations`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py)

Post-fit accounting on aligned, compatible evaluations of a fixed target.

- `def crossed_effects(values)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L16). Split a change between view and head using all four matched refits.
- `def allocate_credit(effect, shares)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L33). Distribute one fixed signed block effect with nonnegative prior shares.
- `def missing_paths(values, missing, *, coefficient, indicator, fill, baseline, fill_error)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L39). Split a linear contribution into value and recording paths for one field.
- `def permutation_movement(values, proxy, donors, *, coefficient)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L74). Mean squared movements under the same complete donor permutation.
- `def coalition_interval(effects, weights, *, lower, upper)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/validation/explanations.py#L103). Bound a fixed legal game with None for unresolved effects.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
