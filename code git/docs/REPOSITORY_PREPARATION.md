# Repository preparation

This repository was assembled from the existing local research workspace. It contains an active package, explicit workflow commands, portable configuration examples, clean tutorial notebooks, aggregate reference results, and an inventory/archive of historical source.

The original notebooks, datasets, cached results, LaTeX manuscript and reviewer letter are outside the repository and were not edited. Notebook outputs are removed from archived copies, and local machine paths are replaced where necessary. Hashes refer to original source bytes before sanitization; destination hashes describe the organized files.

The full source scan, archive coverage and numerical-function preservation checks are recorded in the inventory/provenance files. Tests exercise validation, summary definitions, exact tie handling in the bootstrap implementation, Wilson specificity and balanced-accuracy arithmetic. They do not train the model ensemble or rerun the final bootstrap on study data.

Before publishing, review the archived historical code as well as the active package. Supply a license appropriate to the authors' rights and the sources. Data and model artifacts are deliberately separate, so another user must prepare the documented inputs to train or reproduce sample-level analyses.

Run checks from the repository root:

```sh
python scripts/check_repository.py
python -m pytest
tepvote verify-reference
git status --short
```

Git was initialized locally on branch `main`, with `core.longpaths=true` for the historical Windows paths. Files remain unstaged. No commit, remote configuration or push is part of preparation.
