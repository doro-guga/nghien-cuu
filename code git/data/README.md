# Data inputs

The repository contains code and aggregate reference results. Expression matrices,
sample-level clinical tables, sample manifests, predictions, model checkpoints and
preprocessing caches remain local and are ignored by Git. Place your verified
files in the layout below, or edit the JSON configuration paths. Paths in
`configs/*.json` resolve relative to the configuration file, not the shell's
working directory.

```text
data/
  raw/
    GSE183635_TEP_Count_Matrix.csv
    clinical_metadata.csv
    geo_metadata.csv
  local/
    X_train_lung2.csv
    X_test_lung2.csv
    y_train_lung2.csv
    y_test_lung2.csv
  verified/
    audit/
      sample_manifest_train.csv
      sample_manifest_test.csv
      source_files_sha256.csv
    ensembl_to_symbol.csv
```

## Counts and labels

The saved primary split contains 728 training rows (416 NSCLC, 312 controls) and
183 test rows (105 NSCLC, 78 controls). NSCLC is `1`; an asymptomatic control is
`0`. Preserve the original row order. Do not generate another random split when
trying to reproduce the reference results.

| File | Contract |
| --- | --- |
| `X_train_lung2.csv` | Samples in rows, genes in columns; finite nonnegative integer **raw counts**. |
| `X_test_lung2.csv` | Same gene names and column order as training; finite nonnegative integer raw counts. |
| `y_train_lung2.csv` | Exactly one column, `cancer_type`; binary labels in the count-row order. |
| `y_test_lung2.csv` | Same label schema, aligned to the test count rows. |

The historical loader removes one leading CSV index column only when its name
starts with `Unnamed`. Count matrices otherwise have no sample-ID column. Do not
add IDs as a numeric feature. Log counts, normalized expression, VST matrices,
ANOVA-selected panels and standardized exports are not valid inputs to the
DESeq2/raw-count entry points. A file named `X_train.csv` elsewhere in the research
workspace may contain a transformed or selected matrix; its name alone does not
establish the required contract.

## Verified identity and symbol mapping for nested CV

`nested-v6` uses training data only, plus these identity-verification artifacts:

| File | Fields actually consumed |
| --- | --- |
| `audit/sample_manifest_train.csv` | `row_in_split`, `sample_id`, `y`; complete contiguous zero-based order, unique nonmissing sample IDs, labels matching `cancer_type`. |
| `audit/source_files_sha256.csv` | `source`, `sha256`; rows named `X_train` and `y_train` must match the exact input bytes. A historical `path` column is informational and may be replaced by a local relative path. |
| `ensembl_to_symbol.csv` | Nonmissing `column`, `symbol`; the frozen mapping used in the completed run. |

The loader attaches sample IDs from the verified manifest and applies the frozen
symbol map. Repeated symbols receive the original disambiguating suffix. It does
not issue a new annotation-service request. Re-saving a CSV can change its byte
hash even when parsed values appear equal: recover the verified original file or
perform and document a new identity audit; do not edit a hash just to bypass the
check.

The full manifests used by site/clinical workflows contain further fields:
`raw_id`, `gsm`, `institution`, `clinical_group`, `clinical_type`, `geo_group`,
`stage`, `age`, `sex`, `label_conflict`, `eligible_site`, `eligible_symptomatic`,
and conservative repeat-library screening fields. Keep these fields when moving
a verified run. The `patient_id` field in the historical manifests is an inferred
sample stem, and `patient_id_verified` is false. It is not independent evidence of
patient identity.

## Public-source files for the complete identity/site/clinical workflow

The source cohort is [GSE183635](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE183635).
The secondary cohort is [GSE68086](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE68086).
Use the supplementary clinical table from In 't Veld et al. cited in the
manuscript, together with the saved GEO annotation export.

| Config field | Required structure | Original workspace-relative source |
| --- | --- | --- |
| `raw_count_csv` | CSV with genes as the index/rows and raw samples as columns. The loader transposes it. | `GSE183635_TEP_Count_Matrix.csv` |
| `clinical_metadata_csv` | Semicolon-delimited CSV, comma decimal notation; columns `Sample ID`, `Group`, `Stage`, `Sex`, `Age`, `Sample-supplying institution`. | `python_desque2_lung/Binary/data/datagse68086/1-s2.0-S1535610822003701-mmc3.csv` |
| `geo_metadata_csv` | CSV keyed by `Sample_title`; uses `GSM`, `char_patient group`, `char_classification group`. | `python_desque2_lung/Binary/ensemble/output_reports/geo_metadata_GSE183635/samples_all_metadata.csv` |

The raw and original split gene universes must have the same size and order.
The original identity audit uses unchanged Ensembl anchors to propose sample
matches, then requires exact all-gene raw-count equality. It rejects ambiguous
IDs and unresolved row matches. One explicit, uniquely checked alias resolves a
missing sequencing suffix in the source matrix; it is not fuzzy matching.

The loader retains original primary labels. A clinical/GEO definition conflict
excludes a sample from new site/clinical analyses rather than silently relabeling
the primary split. The source data have related sequencing libraries; the
published sensitivity analyses and site exclusion are described in
[`../docs/data_provenance.md`](../docs/data_provenance.md).

## Local source-run root for frozen-score revision statistics

`frozen-stats --input-root` expects the original saved v4 run layout, rather than
the aggregate-only `results/reference` directory:

```text
LOCAL_V4_RUN/
  audit/sample_manifest_train.csv
  audit/sample_manifest_test.csv
  prepared/X_test_best_scaled.csv
  heldout_predictions.csv
  k_selection_record.json
  revision_v4/
    symptomatic_control_all_333/
      all_333_symptomatic_control_predictions.csv
      known_library_relationships.csv
    site_holdout/
      site_holdout_predictions.csv
      verified_manifest.csv
      site_holdout_metrics.csv
```

`heldout_predictions.csv` has `y_true`, `y_prob`, `y_pred`; the prepared test export
has a first index column containing sample IDs and a `label` column. These are
used to prove score/manifest order before attaching identities. The clinical
file has the frozen threshold, probabilities and primary-overlap flags. The site
file has `sample_id`, `y_true`, and `p_TEP-VOTE`, `p_LGBM`, `p_LR`, `p_TREE-VOTE`.
The original site metrics preserve the development-derived thresholds under
`youden`, `spec_90`, `spec_95`. Original source site predictions have 434 rows;
final statistics remove the prespecified related held-out library to give 433.

These local score inputs are not distributed as code or aggregate reference
tables. Recomputing statistics does not refit a model, but it does perform the
documented bootstrap. The original `clinical` branch in the v4 notebook only
reported a limitation and stage results; the later frozen-control add-on and
final-statistics workflow provide the symptomatic analysis. Do not use the early
limitation text as the final clinical result.

## Commands after installing the package

Run from the repository root:

```powershell
tepvote check-inputs --config configs/nested_v6.json
tepvote verify-reference --reference-dir results/reference
tepvote nested-v6 --config configs/nested_v6.json
tepvote summarize-nested --run-dir PATH_TO_COMPLETED_V6_RUN --output runs/new_nested_summary
tepvote frozen-stats --input-root PATH_TO_LOCAL_V4_RUN --output runs/new_frozen_statistics
```

`check-inputs` and `verify-reference` do not fit models. `nested-v6` starts the
expensive fresh-fit workflow. Choose a new output directory for a new analysis;
do not overwrite the saved reference run.

The JSON examples intentionally contain no personal absolute paths. If the
original research workspace is available, you may point the configuration at
those original verified files directly instead of copying large matrices into
the repository. Raw data preparation and dataset access remain explicit; this
repository does not automatically download or reannotate them.
