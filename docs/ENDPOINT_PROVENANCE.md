---
title: Endpoint Provenance
nav_order: 13
---

# Corrected GSE44861 tissue endpoint

`T-307-ENDPOINT-PROVENANCE` separates the historical
`cumida_colorectal_gse44861` artifact from the new, **unbenchmarked**
`cumida_colorectal_gse44861_tissue_v1` artifact. The pinned historical labels
encode microarray batch A/B (75/36), not disease. Historical scores retain their
original provenance limitations; none becomes a score for the corrected endpoint.

The corrected procurement command requires explicit local source and output paths:

```bash
python scripts/data_generation/procure_extended_datasets.py \
  --corrected-colorectal-source /path/to/GSE44861_series_matrix.txt.gz \
  --corrected-output-root /path/to/new-artifacts
```

Only the independently recovered public GSE44861/GPL3921 source with gzip SHA256
`83591abbb5dab0ee1e7cc2f86430fe13d33f2db36e403343b878974ee79fbfd9` is admitted.
The parser validates the exact ordered sample IDs against the expression table,
unique probe/sample IDs, platform, dimensions and finite float32 values. It scans
each sample's normalized keys across every characteristics row: tissue fields
occur in different rows for different samples. Each sample must have exactly one
`tissue`, `case_id` and `microarray batch`; duplicate, conflicting, absent, empty
or unknown required values reject. There is no title, cardinality or row-index
fallback.

The explicit map is `adjacent nontumor -> 0`, `tumor -> 1`, producing 55/56
specimens. Adjacent nontumor tissue is not a claim about healthy individuals.
The source contains 63 case IDs: 48 appear twice and 15 once. Of the repeated
cases, 47 contain both tissue types; case `12385` has two tumor-labeled specimens
(`GSM1092951` and `GSM1092952`). These source labels are preserved, not inferred
or corrected. Repeated cases must not be described as 48 cross-tissue pairs.
Future patient
generalization validation must keep each `case_ids` group intact in **both outer
and inner splits**. Batch/study generalization requires its own explicit protocol;
batch labels are retained as metadata and are not the disease target.

The fresh versioned directory contains its named NPZ, original gzipped source,
and `provenance.json`. NPZ arrays use numeric/Unicode dtypes, never Python objects:
`X`, `y`, `tissue_labels`, `sample_ids`, `feature_ids`, `case_ids`, `batch_ids`,
and `retained_column_mask`. Probe IDs remain provider probe identifiers, not
inferred gene symbols. The original ordered matrix is retained without row or
column rearrangement, imputation or feature dropping. All source feature cells
were observed finite; any future missing/infinite source is rejected. The mask is
therefore all true.

Provenance records the endpoint/map, source and conversion-code hashes, runtime
versions, exact array/schema/group fingerprints and NPZ hash. It is written last
by atomic rename and serves as the completion marker. Consumers must require it
and verify artifact hashes; an interrupted directory without it is incomplete.
An existing target directory always rejects, including incomplete directories;
there is no overwrite or force option. Corrected CLI flags cannot combine with
legacy procurement flags. Legacy colorectal procurement is quarantined before
network access, existing-file reuse or `--force` deletion. Other GEO procurement
behavior is unchanged and requires its own endpoint review.

No corrected dataset is published, catalog-aliased or automatically admitted to
benchmark comparisons by this command. New scores require frozen corrected
source/endpoint/schema/group identities and an approved patient-aware evaluation
plan. Existing legacy scores or literature bands must not be inherited.

---

> Documentation and webpages on this site are generated from authoritative internal sources using a combination of deterministic rules and generative AI. Errors are possible. Please report issues via [GitHub Discussions](https://github.com/klokedm/tabnetics-public/discussions) or email [marko@tabnetics.org](mailto:marko@tabnetics.org).
