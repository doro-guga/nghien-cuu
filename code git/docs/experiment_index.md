# Finding code by purpose

Use the maintained commands in the root README for final primary-cohort work.
The archive preserves the broader experiment history without presenting it as
one interchangeable pipeline. `source_inventory.csv` contains the exact path,
category, disposition and hashes for every discovered source.

| Purpose | Location | Status |
|---|---|---|
| Final nested CV with inner-only thresholds | `src/tepvote/nested.py` | Active; numerical loop from executed v6 source export |
| Normalization, differential expression, VST, ANOVA ranking and nine-model ensemble | `src/tepvote/engine.py` | Preserved numerical functions; configured through explicit entry points |
| Sample matching, alias handling and annotation audit | `src/tepvote/data_loading.py`, matching definitions in `engine.py` | Lightweight loader copy plus shared-namespace engine implementation |
| Institution 13, final evaluation exclusion | `src/tepvote/workflows.py` and engine site helpers | Active; evaluation-only TR2544 exclusion |
| Frozen clinical scoring and symptomatic specificity | Engine clinical333 addon and `workflows.py` | Active; separate 304-library final summary |
| Paired bootstrap, Wilson intervals, duplicate-library sensitivity analyses | `src/tepvote/frozen_stats.py` | Active; original final revision statistics source |
| Secondary GSE68086 TEP-VOTE experiments | `archive/workspace/python_desque2_lung/Binary/ensemble/dat ver 3.ipynb` and nearby history | Historical; exact final manuscript result provenance remains unresolved |
| Earlier primary TEP-VOTE implementations | `archive/workspace/python_desque2_lung/Binary/ensemble/dat ver 1.ipynb`, `dat ver 2.ipynb`, `dat ver 4.ipynb` | Historical; version 2 has different fitting/configuration choices |
| Metadata, age/sex and genes-plus-metadata experiments | Later cells of archived `dat ver 4.ipynb` | Historical analyses with their own populations and masks |
| General cancer classifiers and ensemble comparisons | `archive/workspace/python_desque2/Binary/` | Earlier experiments, not final NSCLC nine-model estimator |
| Earlier NSCLC single-model experiments | `archive/workspace/python_desque2_lung/Binary/model/` | Historical classifiers, tuning and visualization |
| Graph attention feature selection | `archive/workspace/Matlab Code/` | MATLAB experiments, separate from final TEP-VOTE |
| Earlier preprocessing copies | `archive/workspace/code and data/temp/` | Distinct sources retained; identical copies map through the inventory |

The primary engine also preserves historical ablation, hyperparameter-sensitivity,
timing, rank-stability and optional SHAP reporting functions. These run as part of
the corresponding configured primary workflow; the nested-only command does not
run them or update manuscript figures.

The broader archive can import experiment-only libraries such as Optuna,
scikit-optimize, Hyperopt, TensorFlow, torch-geometric, DESlib, PySwarms,
NetworkX, GEOparse, GSEApy and matplotlib-venn. Those imports are not requirements
of the maintained package. No common tested environment is claimed for all
historical notebooks. Install the dependencies for a particular experiment only
after reading its source and replacing literal path placeholders.

Editorial/manuscript replacement utilities, generated scratch-cell exports and
an empty notebook are inventoried with reasons rather than included as active
analysis code. Archived notebooks have no saved execution output and should be
read as source history, not executed with an unattended Run All.
