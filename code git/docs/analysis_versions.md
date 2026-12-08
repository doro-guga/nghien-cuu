# Analysis versions and manuscript mapping

## Final nested CV: v6

Source run, relative to the original workspace:

`python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver6/nested_cv_only/run_20261201_201147_529751`

The exported `source_nested_cell.py`, `source_base_cell.py`, `run_provenance.json`, fold metrics, k choices and pooled metrics identify the executed analysis. The original `dat ver 6.ipynb` does not contain this final nested-only cell; running that notebook from top to bottom is not a way to reproduce final Table 11.

The active `nested.py` preserves the executed numerical loops. It uses the original inner split seed (`base seed + outer fold`) and original scoring-fit RNG behavior. Additional inner-OOF threshold-calibration fits occur after outer scoring fits, within a context that restores Python, NumPy and Torch RNG state. Thus the threshold correction does not itself change the scoring probabilities. Each outer-validation observation receives the threshold calibrated only from its outer-training data.

For TEP-VOTE, the reference mean outer-fold AUC is 95.86% (SD 1.32 percentage points); the three-seed pooled AUC summary is 96.05% (SD 0.05). The seed-42 pooled AUC, approximately 96.08%, is not the five-fold mean. Do not substitute it into Table 11.

The initial v4 revision nested results (96.04%, and 95.89% across three seeds) used a different seed schedule. They remain historical sources. They must not replace final v6 summaries, fold metrics or figure labels.

Seed-42 selected k: 200, 215, 220, 200, 223. Effective k after the outer representation limit: 200, 194, 196, 200, 211. The fixed candidate grid is derived from seed-42 outer representations, then reused across seeds. Some repeated-seed outer sets have more genes than that grid's upper endpoint; the organized code preserves this executed design. No claim of patient-grouped CV or expanded-grid reanalysis is made.

## Primary test and institution 13: v4 scores

The primary 183-library test includes 105 NSCLC and 78 controls. Its frozen TEP-VOTE AUC is 96.202686%, with TN=73, FP=5, FN=13 and TP=92 at the saved threshold (approximately 0.492005). These held-out results are separate from final nested CV.

Institution 13 originally contains 434 evaluation libraries (166 NSCLC, 268 controls). TR2544 is excluded only from evaluation, giving 433 (165 NSCLC, 268 controls). Its paired L180 library TR919 remains in the institution-4 development cohort. Development counts and thresholds therefore remain based on the 475-library development set. This is a different partition from the primary random split, where TR919 is in test and TR2544 is in training.

`site` reproduces the development protocol, exports the original and filtered evaluation scores, and calculates fixed-threshold metrics. `frozen-stats` reproduces final revision tables from the saved scores, including paired confidence intervals. The latter does not depend on a refit matching historical probabilities exactly.

## Symptomatic controls and exclusions

The clinical source contains 333 libraries: 307 across eight symptomatic groups and 26 former-sarcoma libraries. Exclude:

| Library | Reason |
|---|---|
| Vumc-P-PH-001-010-TR1505-seq2 | Additional sequencing library; retain the parent library |
| Vumc-P-PH-001-034-TR1512-seq2 | Additional sequencing library; retain the parent library |
| Vumc-P-PH-001-024-TR1414 | Already present in the primary test; clinical/GEO group disagreement |

The remaining symptomatic eight-group total is 304: TN=210, FP=94, specificity 69.1%, Wilson 95% CI approximately 63.7–74.0%. Pulmonary hypertension contains 69 libraries: TN=35, FP=34, specificity 50.7%. Former sarcoma (26) is separate. These counts describe libraries and do not prove independent patients.

The frozen-statistics module also audits the seven NSCLC library pairs, removes the three affected primary-test libraries for a sensitivity analysis, and separately excludes the discordantly labelled control from primary-test scoring. All exclusions are evaluated against explicit manifests, not inferred from CSV row positions alone.

## Bootstrap and metric definitions

All final institution-13 AUC differences use 2,000 paired, class-stratified bootstrap resamples with seed 42. Sensitivities at empirical ROC specificity 90%/95%, including their differences, use 10,000 paired stratified resamples. This distinction is intentional. Deployment-threshold metrics and empirical ROC fixed-specificity sensitivities are different quantities.

Wilson intervals describe symptomatic-group specificity. Balanced accuracy is recomputed from unrounded sensitivity and specificity (equivalently from the confusion matrix), not averaged from rounded displayed percentages.

## Source boundaries

| Manuscript component | Organized source / reference |
|---|---|
| Table 11, nested ROC/confusion plots, repeated-seed summary | `nested.py`; `results/reference/nested_v6/` |
| Primary held-out metrics and ablations | Preserved v4 engine / original frozen v4 artifacts |
| Institution 13 final threshold tables and AUC comparisons | `frozen_stats.py`; final-revision reference tables |
| Symptomatic specificity, Wilson CI and exclusions | Clinical addon plus `frozen_stats.py` |
| Metadata regressions and age/sex descriptions | Historical v4/ver2 artifacts and archived code; not silently rerun here |
| SHAP/gene ranking and exploratory visualizations | Preserved engine and historical notebooks; see inventory |

Gene-ranking weights and figures should always be traced to their actual source run. Organization does not recalculate the gene panel, heatmap, regression analyses or manuscript. Editorial scripts are retained only as historical material or inventoried exclusions; they are not active package commands.

The source engine uses SVM C=0.1. It has not been changed to a different manuscript-table value during packaging. The frozen symbol map is reused and all scientific fitting functions are preserved; only entry points, paths and orchestration are organized.
