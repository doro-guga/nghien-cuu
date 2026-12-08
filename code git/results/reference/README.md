# Aggregate reference results

These tables were exported from saved completed analyses on 2026-12-07. They are
reference outputs for checking code organization and estimator definitions; no
model was fitted and no bootstrap rerun during export.

| Directory | Source and scope |
| --- | --- |
| `nested_v6/` | Final primary nested-only run: seed-42 five-fold metrics, three separately pooled seeds, selected feature counts and fold thresholds. |
| `primary_v4/` | Frozen primary held-out results, ablations, optimizer/sensitivity benchmarks, computational cost and gene-level raw/statistical aggregates. Initial-v4 nested results and weighted SHAP heatmaps are excluded. |
| `revision_final/` | Final 433-record institution-13 evaluation; 2,000 paired AUC resamples and 10,000 fixed-specificity sensitivity resamples; 304-record symptomatic Wilson summaries and separate exclusion sensitivities. |
| `clinical/` | Frozen primary-test stage sensitivity with exact Clopper-Pearson intervals. |
| `metadata_frozen/` | Separately fitted legacy metadata summaries from the `Binary/data/...CVver2` source; these are not new v4/v6 metadata refits. |

`manifest.json` provides each source-relative path, source hash, destination hash
and any export transformation. The two main transformations are dropping the
per-record threshold-vector column from pooled nested metrics and dropping the
excluded sample-ID list from primary exclusion summaries. Personal absolute
paths are sanitized in the provenance/config export. Raw count matrices, sample
manifests, per-record scores, model objects and preprocessing caches are absent.

From the repository root, verify the bytes with:

```powershell
tepvote verify-reference --reference-dir results/reference
```

The final nested TEP-VOTE mean-fold AUC is 95.86 +/- 1.32%; the mean and sample SD
of three separately pooled OOF AUCs is 96.05 +/- 0.05%. The primary held-out AUC
is 96.20%. Institution 13 uses 165 NSCLC cases and 268 controls after exclusion of
the related evaluation library; the 475 development records remain unchanged.
The 304 symptomatic records yield 210 TN and 94 FP, with 69.1% specificity
(Wilson 95% CI 63.7-74.0). Patient independence is not verified for every record,
and CV remains sample-based rather than patient-grouped.

No saved secondary table is presented as the final manuscript Table 9: retained
secondary folders have different point estimates and require source/run
reconciliation. See [data provenance](../../docs/data_provenance.md) for the exact
scope, statistical caveats and input contracts.
