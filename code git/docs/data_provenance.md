# Data and result provenance

## Which version supplies each result?

| Analysis | Saved source | Meaning |
| --- | --- | --- |
| Final primary nested CV | `python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver6/nested_cv_only/run_20261201_201147_529751` | Fresh nested-only run, seeds 42, 1, 2, legacy scoring/partition schedule and inner-only thresholds. |
| Primary held-out test, ablation, computational cost, raw SHAP aggregates | `python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver4/report_ver_4` | Frozen primary-model analyses; not replaced by the nested-only v6 run. |
| Final institution-13 and symptomatic summaries | `python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver4/revision_v4/final_validation_audit` | Prespecified library/overlap exclusions and bootstrap/Wilson calculations from frozen per-sample scores. |
| Stage sensitivity | `python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver4/revision_v4/clinical/primary_test_stage_sensitivity.csv` | Original held-out test cases, frozen threshold and exact Clopper–Pearson intervals. |
| Frozen metadata-only and genes-plus-metadata results | `python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver2/report_ver_2/confounder_R2_3` | Earlier separately fitted metadata analyses. They were not all refitted by the revised identity loader. |

Paths above are relative to the original research workspace. The similarly named
`python_desque2_lung/TEP_VOTE_PYDESEQ2_CVver2` directory contains an earlier metadata
run with different thresholds/results. It must not silently replace the
`Binary/data/...` source in this table.

`results/reference/manifest.json` lists the selected aggregates, source-relative
paths, source and destination checksums, transformations and analysis scope.
Hashing these retained files now establishes what was copied; it does not create
a missing fit-time source-code binding. The sanitized v6 provenance retains
recorded source/input hashes and analysis settings while replacing personal
absolute paths with portable locations.

## Raw counts versus prepared matrices

DESeq2 differential expression, training-specific size-factor quantities and VST
parameters are fitted from raw nonnegative integer counts. VST, selected-feature
and scaled matrices are outputs. Using one of them as a raw-count input changes
the procedure even when its filename resembles the count split. Original sample
order and the frozen gene-name map are part of the input contract.

The identity loader verifies the historical split against the original matrix
using unchanged Ensembl anchors and exact all-gene equality. Public metadata are
joined by normalized identifiers, with one explicitly checked alias for a source
name missing a sequencing suffix. Ambiguous matches are errors. The alias-linked
NSCLC record contributes to the complete institution-count table, but the older
descriptive/metadata-logistic analyses used 727 linked training rows. The
genes-plus-metadata ensembles used all 728 rows and coded that record's
institution as missing/`Unknown`, with age imputation and a missing sex category.
These are different analysis populations/codings, not one interchangeable table.

See [`../data/README.md`](../data/README.md) for file schemas and local layout.

## Nested-CV estimators and historical differences

The final seed-42 Table 11 is the mean and sample SD of five outer-fold metrics:
TEP-VOTE AUC **95.86 ± 1.32%**. Pooling the seed-42 outer-fold probabilities first
gives a different estimator, approximately **96.0814%** AUC. The reported repeated
result, **96.05 ± 0.05%**, is the mean and sample SD of one separately pooled OOF
AUC for each seed, 42, 1 and 2. It is neither a confidence interval nor the SD of
the 15 individual fold AUCs.

The initial v4 threshold-revision implementation also changed the inner seed
schedule and per-fit RNG handling, resulting in different OOF probabilities,
selected feature counts and AUCs (96.04% mean-fold and 95.89 ± 0.25% repeated pooled
AUC). Those are historical results. They are not the final nested reference.
Threshold recalibration alone cannot change AUC when probabilities are fixed.

The completed v6 run preserves the legacy scoring procedure, uses inner seeds
`base_seed + outer_fold`, performs extra calibration fits after outer scoring
fits, and restores RNG state after calibration. Its thresholds use only inner
OOF predictions from the corresponding outer-training partition. Its provenance
declares fresh fits. This nested-only workflow does not refit the final primary
test model, site comparison, clinical analysis or SHAP models.

The seed-42 outer gene counts are 217, 194, 196, 223, 211; nominal selected k values
are 200, 215, 220, 200, 223, with effective counts 200, 194, 196, 200, 211. The fixed
nested grid is 10, 15, ..., 220, 223. Across repeated seeds, three outer-training
sets retained more than 223 genes (up to 264); the grid was not expanded in those
sets. The full-training selected k of 218 retains all 201 filtered genes.

CV is stratified by the sample representation, not grouped by independently
verified patients. The known related-library checks and held-out sensitivity
analyses do not establish patient-grouped CV or absence of all possible leakage.

## Final site-held-out and clinical cohorts

Institution-13 evaluation contains **433 = 165 NSCLC + 268 controls**, with
**475 = 355 NSCLC + 120 controls** used for development. The original saved
evaluation scores contain 434 rows before exclusion of the related L180
evaluation library. Removing that evaluation row leaves development membership
and every development-derived threshold unchanged. The related development
library remains at institution 4. A clinical/GEO label-conflict control and a
record without a known institution are excluded from the site protocol.

Final site AUCs are 92.21% for TEP-VOTE, 89.53% for LightGBM, 89.96% for logistic
regression and 90.82% for TREE-VOTE. All three AUC differences use the same
**2,000 paired, class-stratified percentile bootstrap resamples**, seed 42. The
logistic-regression difference interval includes zero. These intervals are
unadjusted and the comparison concerns one held-out site.

The ROC-derived sensitivities at fixed specificity and their paired differences
use **10,000** paired stratified resamples, seed 42. Sensitivity is the maximum
empirical TPR at FPR no greater than 0.10 or 0.05. All comparator sensitivity-
difference intervals include zero. These descriptive ROC summaries differ from
operating points obtained with thresholds chosen in advance on development
data; the latter may achieve different specificities in the held-out site.

The symptomatic source has 333 records: 307 from eight symptomatic groups and
26 former-sarcoma records. Two pulmonary-hypertension `-seq2` constituents already
represented by merged libraries are removed, along with one distinct record
shared with the primary test set and having conflicting clinical/GEO group
labels. Final symptomatic **N = 304**, **TN = 210**, **FP = 94**, specificity
**69.1%**, Wilson 95% CI **63.7–74.0%**. Former sarcoma is reported separately.
Pulmonary hypertension has 69 records (35 TN, 34 FP), specificity 50.7% and Wilson
95% CI 39.2–62.2%. The two EPI-016 source records differ in age, sex and source
annotation and are retained. Known library relationships are deduplicated, but
independent patient identity is not verified for every record; confidence
intervals are reported at the available record level.

Two primary-test sensitivity analyses are separate: excluding three test
libraries from cross-split related-library pairs leaves 180 records and AUC
96.09%; excluding the label-conflict control alone leaves 182 records and AUC
96.22%. Neither analysis refits the model. The bundled aggregate CSV omits the
individual removed-sample IDs; the locally retained full exclusion audit contains
the identities.

The early-stage result is 4/5 stage I–II cases correctly identified, sensitivity
80.0%, with exact Clopper–Pearson 95% CI approximately 28.36–99.49%. It is too
small to establish early-detection or screening performance.

## Secondary cohort provenance remains distinct

GSE68086 was modeled separately, not by transferring the GSE183635 trained
model. Several saved secondary folders contain different runs. In the current
workspace, the non-`backo` secondary aggregate has TEP-VOTE AUC 90.1515% and k209;
the `backo/TEP_VOTE_PYDESEQ2_CVGSE68086` aggregate has AUC 87.1212% and k292.
Neither value equals the manuscript's 87.88% point estimate. The notebook named
`dat ver 3.ipynb` points to yet another secondary output directory. A run name
containing `Verfinal` alone does not authenticate which results were reported.

Accordingly, the public reference set does not label any of these conflicting
secondary tables as the final manuscript Table 9. The historical source remains
available as archived code; exact secondary run/source reconciliation must
precede a claim of reproducing the reported Table 9 values. Organizing code for
Git does not resolve or conceal this discrepancy, and no secondary models were
refitted while preparing this repository.

## What the bundled tables do and do not prove

The reference tables contain aggregate metrics, fold-level summaries,
hyperparameters and gene-level aggregates. They do not contain raw expression,
per-record probability arrays, individual sample-ID lists, patient manifests,
model objects or pickle caches. The v6 pooled-per-seed export drops the historical
`thr` column because that cell contains a full vector of per-record thresholds;
the per-fold threshold table is retained separately.

Raw SHAP aggregates are from the frozen primary interpretation analysis. AUC
weights used for a final consensus heatmap must come from the selected nested-CV
version. The v4-initial weighted heatmap is not silently published as the final
v6-weighted heatmap. Interpretation uses a fixed 201-gene panel selected on the
full training partition and is not itself a fully nested gene-discovery
validation. Model attribution, post-selection gene-logistic associations and
cross-fold rank stability do not establish biological causality or clinical
biomarker validity.

The Git preparation copies/checks retained results; it does not rerun training,
bootstrap calculations, preprocessing, metadata models or manuscript PDF builds.
