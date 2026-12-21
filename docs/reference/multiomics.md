---
title: Multi-omics
nav_order: 8
parent: Reference
---

Explicit multi-block integration helpers for DIABLO-style PLS and MINT batch-correction workflows.

Package source: [`tabnetics.multiomics`](https://github.com/klokedm/tabnetics-public/tree/main/src/tabnetics/multiomics)

## Package overview

Optional multi-omics integration helpers centered on DIABLO-style multi-block PLS and MINT-style study-aware integration in the sense of [Singh et al. 2019](https://doi.org/10.1093/bioinformatics/bty1054) and [Rohart et al. 2017](https://doi.org/10.1186/s12859-017-1553-8).

## Documented symbols

- `class MultiBlockPLSDA` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/integration.py#L28). Supervised multi-block PLS-DA (DIABLO-style).
- `class MINTIntegrator` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/integration.py#L272). MINT-style study-aware multi-block integrator.
- `class CooperativeRidgeClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/cooperative.py#L21). Joint additive block predictions with a pairwise agreement penalty.
- `def shrink_disagreement(a, b, *, penalty)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L23). Project aligned score matrices. Supply one nonnegative penalty per row.
- `class SourceAgreement` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L41). Pooled versus within-source covariance for one scalar pair in training.
- `def disagreement_floor(a, b, *, left_classes, right_classes)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L100). Lower bound on TV over completions of two nonnegative class-floor matrices.
- `def local_assignment(costs, assignment, *, left_ids, right_ids, error: float, null_cost: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L116). Audit the supplied matches against one-row changes and two-row swaps.
- `def retained_direction(observed, *, full_norm = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L174). Normalize retained coordinates and optionally price known training loss.

## Module details

### `tabnetics.multiomics.__init__`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/__init__.py)

Optional multi-omics integration helpers centered on DIABLO-style multi-block PLS and MINT-style study-aware integration in the sense of [Singh et al. 2019](https://doi.org/10.1093/bioinformatics/bty1054) and [Rohart et al. 2017](https://doi.org/10.1186/s12859-017-1553-8).

No top-level public symbols are exported directly from this module.

### `tabnetics.multiomics.integration`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/integration.py)

DIABLO/MINT-style multi-omics integration (VAL12_Suggestions §4.1).

- `class MultiBlockPLSDA` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/integration.py#L28). Supervised multi-block PLS-DA (DIABLO-style).
- `class MINTIntegrator` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/integration.py#L272). MINT-style study-aware multi-block integrator.

### `tabnetics.multiomics.cooperative`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/cooperative.py)

Opt-in cooperative ridge scores for binary, multi-view classification.

- `class CooperativeRidgeClassifier(ClassifierMixin, BaseEstimator)` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/cooperative.py#L21). Joint additive block predictions with a pairwise agreement penalty.

### `tabnetics.multiomics.controls`

[Source file](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py)

Opt-in diagnostics on explicitly aligned blocks and partial score exports.

- `def shrink_disagreement(a, b, *, penalty)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L23). Project aligned score matrices. Supply one nonnegative penalty per row.
- `class SourceAgreement` (class) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L41). Pooled versus within-source covariance for one scalar pair in training.
- `def disagreement_floor(a, b, *, left_classes, right_classes)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L100). Lower bound on TV over completions of two nonnegative class-floor matrices.
- `def local_assignment(costs, assignment, *, left_ids, right_ids, error: float, null_cost: float)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L116). Audit the supplied matches against one-row changes and two-row swaps.
- `def retained_direction(observed, *, full_norm = None)` (function) - [Source](https://github.com/klokedm/tabnetics-public/blob/main/src/tabnetics/multiomics/controls.py#L174). Normalize retained coordinates and optionally price known training loss.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
