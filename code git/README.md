# TEP-VOTE

Code for platelet RNA classification of non-small-cell lung cancer (NSCLC), with the final nested cross-validation analysis and the frozen-score revision analyses.

The active Python package is in `src/tepvote`. Original experiments are preserved in `archive`; they are not imported by the package. Source inventories and hashes identify where the organized code came from. The original workspace files were not changed.

## Which analysis to use

| Purpose | Entry point | Source of the reference result |
|---|---|---|
| Final nested CV / Table 11 | `tepvote nested-v6` | Completed v6 nested-only run, 1 December 2026 |
| Primary held-out workflow | `tepvote primary-v4` | Historical v4 primary workflow; its nested tables are historical |
| Institution 13 evaluation | `tepvote site` | v4 development protocol, with TR2544 excluded from evaluation |
| Symptomatic control scoring | `tepvote clinical` | v4 frozen primary model and 333-record clinical source |
| Final exclusions, Wilson intervals, paired bootstrap tables | `tepvote frozen-stats` | Saved v4 scores, sample manifests and annotations |
| Inspect existing nested results | `tepvote summarize-nested` | Saved fold and pooled CSVs; no model fitting |
| Check bundled reference tables | `tepvote verify-reference` | Aggregate CSV checksums; no model fitting |

The notebook named `dat ver 6.ipynb` in the source workspace contains v4 code. The completed v6 run's exported `source_nested_cell.py` is the authority for the active nested runner here. See [analysis versions](docs/analysis_versions.md) before reproducing manuscript numbers.

## Install

Use a separate Python environment (Python 3.11 or later).

```sh
python -m venv .venv
# Activate .venv using the command appropriate for your shell.
python -m pip install -e ".[dev]"
tepvote --help
tepvote verify-reference
python -m pytest
```

The base install supports saved-result inspection, input validation and frozen-score statistics. Training requires the additional model libraries:

```sh
python -m pip install -r requirements-training.txt
python -m pip install -e . --no-deps
```

`requirements-training.txt` records the versions logged by the completed v6 run where available. It is not a platform-specific lock file. Device and library changes can affect fresh numerical fits. Optional SHAP/UMAP/annotation tools are listed separately in `requirements-explain.txt`. Training uses the saved gene-symbol mapping, so it does not need a new annotation lookup.

## Prepare inputs

Raw counts, individual sample annotations, predictions, fitted models and large caches are not bundled. Input directories and fresh outputs are ignored by Git. See [data/README.md](data/README.md) for formats and [data provenance](docs/data_provenance.md) for dependencies.

For the existing workspace, this helper copies the four split files and the small verified v4 identity/mapping files into the ignored input directories:

```sh
python scripts/import_workspace.py --workspace ".." --copy-splits
```

Add `--copy-metadata` for clinical/GEO annotations. Copying the full source count matrix requires the explicit `--copy-raw-matrix` option. Existing differing files are never overwritten. Another user should prepare their own matching inputs and edit the JSON configurations accordingly.

Paths in `configs/*.json` resolve relative to each configuration file, rather than to the terminal's current directory. The supplied configurations use CPU, seed 42, and the original `svm_C=0.1`. The nested configuration repeats seeds 42, 1 and 2.

```sh
tepvote check-inputs --config configs/nested_v6.json
tepvote nested-v6 --config configs/nested_v6.json
```

Nested training is expensive and starts fresh fits. Each run creates a new timestamped output directory. Input fingerprints and sample order are verified before fitting. The other fitting workflows require a new empty output directory; change `out_dir` to repeat them.

```sh
tepvote primary-v4 --config configs/primary_v4.json
tepvote site --config configs/site13.json
tepvote clinical --config configs/clinical.json --bundle runs/primary_v4/primary_bundle.joblib
```

The clinical command expects the bundle produced locally by the primary command and the same configured device (CPU by default). Gene-name mapping, model order and vote weights travel with that bundle. Loading a GPU-produced serialized model on a CPU-only host is not supported by this wrapper. The final frozen-score calculations instead use the original artifact directory layout and do not fit models:

```sh
tepvote frozen-stats --input-root "/path/to/TEP_VOTE_PYDESEQ2_CVver4" --output runs/final_statistics
tepvote summarize-nested --run-dir "/path/to/completed/v6/run" --output runs/nested_summary
```

Jupyter examples in [notebooks](notebooks) provide separate inspection, nested-CV and primary/site/clinical steps. They are new guides; historical notebooks remain in the archive with their outputs removed.

## Repository layout

```text
src/tepvote/        Active engine, v6 runner, validation and frozen statistics
configs/           Portable workflow configurations
notebooks/         Clean Jupyter entry points
scripts/           Input staging and repository checks
tests/             Input/provenance/statistics/reporting checks
results/reference/ Aggregate reference tables and checksum manifest
data/              Input contracts; local inputs are ignored
docs/              Analysis versions, source inventory and provenance
archive/           Historical source, with notebook outputs stripped
```

## Interpretation and scope

Final nested Table 11 uses the mean and sample SD across five outer folds at seed 42. The repeated result uses the mean and sample SD of separately pooled out-of-fold metrics across three seeds. These are different estimators. Fold-specific thresholds come only from the corresponding outer-training data; AUC uses continuous scores.

The final institution 13 cohort has 433 libraries (165 NSCLC, 268 controls), after evaluation-only exclusion of TR2544. The final symptomatic cohort has 304 libraries after removal of two `-seq2` repeats and one primary-test overlap; the 26 former-sarcoma libraries are reported separately. Library counts do not establish patient independence. The preserved nested splits are sample-level, not patient-grouped. See the provenance documents for the exact exclusions and analysis boundaries.

The bundled reference CSVs are existing results, not outputs of a fresh run of this reorganized package. Numerical training was not repeated while assembling the repository. Packaging checks and lightweight statistical tests do not establish identical fresh model predictions.

No redistribution license has been selected in this preparation. The author should choose an appropriate license before publishing. No remote or upload is configured by this repository.

On Windows, use `git config core.longpaths true` inside a new clone if the historical archive exceeds the default path-length limit. The prepared local repository already has this setting.
