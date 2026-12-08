# Historical source archive

This directory preserves the distinct research sources found in the original
workspace. It contains **129 source files**; the complete
inventory accounts for **197 discovered sources**, including duplicate
references and excluded temporary/editorial utilities. The maintained execution
interface is under `src/tepvote`; these archived files are reference sources,
not interchangeable paper-reproduction entry points.

## Finding a source

`../docs/source_inventory.csv` maps every discovered source to its category,
original file SHA256, original code SHA256, archive location, and disposition.
For notebooks the code hash covers joined code-cell sources. Duplicate notebook
copies are removed only when the complete ordered cell-type/source structure is
identical; differing explanatory markdown remains preserved. The original file
hash still distinguishes notebooks with different saved outputs.

The `workspace/` subtree retains the original relative folders:

| Folder | Interpretation |
| --- | --- |
| `python_desque2_lung/Binary/ensemble` | TEP-VOTE notebook history, metadata studies, earlier ensemble experiments, and frozen-score analysis sources. |
| `python_desque2_lung/Binary/data/.../source_*.py` | Source exports from the completed v6 nested-only run; the exported code is the direct provenance reference for that run. |
| `python_desque2_lung/Binary/model` | Earlier standalone classifiers and optimization/visualization studies. |
| `python_desque2` | Earlier general cancer classification, feature selection, deep learning, and ensemble experiments. |
| `code and data/temp` | Earlier preprocessing/classifier experiments, retained where source differs. |
| `Matlab Code` | Earlier graph-attention feature-selection experiments, unrelated to the final nine-model TEP-VOTE estimator. |

## What changed in the archive copies

- Notebook execution counts and all outputs were cleared; widget, machine,
  cell execution, and other original notebook metadata/attachments were omitted.
- Notebook kernels are described generically as Python 3.
- Absolute original workspace prefixes became `<WORKSPACE>`. Other historical
  workstation paths became `<LOCAL_PATH>`. Path placeholders are **literal
  reference tokens**, not automatically expanded environment variables.
- Source functions, fitting logic, seeds, hyperparameters, annotations, and cell
  order otherwise remain as found. No historical algorithm was upgraded.
- Original files were not modified. Data matrices, model weights, pickles,
  binary caches, and notebook output images are not included.

## Reading the version history correctly

`dat ver 4.ipynb` includes a later cell that overrides the base `nested_k_cv`
definition. Its first reviewer-revision nested procedure changed inner split
seeding in addition to threshold calibration. The completed v6 source export
preserves legacy probability-scoring fits and calibrates outer thresholds from
inner OOF predictions after scoring fits with RNG restoration. The final
manuscript nested results must use the completed v6 run, not whichever function
was defined most recently in an interactive historical notebook.

The on-disk `dat ver 6.ipynb` was a source copy of the v4 notebook and did not
save the executed nested-only cell. It may map to `dat ver 4.ipynb` as a duplicate
in the inventory. This does not mean the completed v6 run is absent: its exact
`source_nested_cell.py` and `source_base_cell.py` exports are preserved separately.

Metadata-only and genes-plus-metadata studies retain their own historical
masking and fit procedures; they must not be represented as a newly rerun v6
analysis. A secondary-cohort notebook can also point to a different `backo/`
result tree; consult result provenance before assigning it to a published table.

## Executing archived files

Historical notebooks can contain automatic dependency installation, network
metadata retrieval, expensive model fits, and unguarded top-level writes. Do not
use Run All in this archive as the reproduction workflow. Input paths contain
placeholders and may refer to data/outputs omitted from this code repository.
Install dependencies explicitly and use the documented maintained commands.

Temporary cell exports (`.datv4_*`, `.run_cell*`, `.check_cell*`), hidden notebook
build helpers, empty placeholder notebooks, and one-off manuscript/letter/markup
editing utilities are inventoried but excluded from archive copies. Their
original SHA256 and reasons remain in the inventory; this directory contains no
automatic manuscript replacement workflow.

Static credential-pattern scanning found 0 source files requiring
exclusion. This check runs on source text only and does not emit credential values.
No scientific analysis, package installation, or network request was executed
while producing this archive.
