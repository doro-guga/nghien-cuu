"""Summarize saved nested results without refitting any model."""
from __future__ import annotations

import json
from pathlib import Path


def summarize_nested(run_dir: str | Path, output_dir: str | Path) -> dict:
    import numpy as np
    import pandas as pd
    from .io import require_empty_output

    run_dir = Path(run_dir).resolve()
    folds = pd.read_csv(run_dir / "nested_fold_metrics.csv")
    pooled = pd.read_csv(run_dir / "nested_pooled_per_seed.csv")
    columns = ["Acc", "Sens", "Spec", "Prec", "F1", "AUC", "BalAcc", "MCC", "AUPRC"]
    if not {"seed", "fold", "model", *columns} <= set(folds) or not {"seed", "model", *columns} <= set(pooled):
        raise ValueError("Missing required nested metric columns")
    if folds.duplicated(["seed", "fold", "model"]).any() or pooled.duplicated(["seed", "model"]).any():
        raise ValueError("Duplicate fold or pooled result rows")
    if not np.isfinite(folds[columns].to_numpy()).all() or not np.isfinite(pooled[columns].to_numpy()).all():
        raise ValueError("Nonfinite saved metrics")
    for (seed, model), frame in folds.groupby(["seed", "model"]):
        if sorted(frame.fold.tolist()) != [1, 2, 3, 4, 5]:
            raise ValueError(f"Incomplete five-fold result for {seed}/{model}")
    expected = set(zip(folds.seed, folds.model))
    if expected != set(zip(pooled.seed, pooled.model)) or 42 not in set(folds.seed):
        raise ValueError("Pooled and fold result populations differ, or seed42 is absent")
    def mean_sd(frame):
        result = frame.groupby("model", sort=False)[columns].agg(["mean", "std"])
        result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
        return result.reset_index()
    main = mean_sd(folds.loc[folds.seed == 42])
    repeated = mean_sd(pooled)
    out = require_empty_output(output_dir)
    main.to_csv(out / "table11_seed42_fold_mean_sd.csv", index=False)
    repeated.to_csv(out / "repeated_pooled_mean_sd.csv", index=False)
    result = {"seed42_estimator": "mean and sample SD over five outer folds", "repeated_estimator": "mean and sample SD of separately pooled OOF metrics over seeds", "seeds": sorted(int(x) for x in pooled.seed.unique()), "models": list(main.model)}
    (out / "summary_definition.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def verify_reference(root: str | Path) -> dict:
    """Verify checksums of the bundled aggregate tables."""
    from .io import file_sha256

    root = Path(root).resolve()
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    entries = manifest.get("files", manifest)
    if isinstance(entries, dict):
        entries = [dict(value, file=key) if isinstance(value, dict) else {"file": key, "sha256": value} for key, value in entries.items()]
    if not entries:
        raise ValueError("Reference manifest has no files")
    verified = []
    for entry in entries:
        name = entry.get("file", entry.get("destination", entry.get("path")))
        if not name:
            raise ValueError("Manifest entry has no file path")
        target = (root / name).resolve()
        if root not in target.parents:
            raise ValueError("Reference manifest path escapes its directory")
        expected = entry.get("sha256", entry.get("destination_sha256"))
        if not expected or file_sha256(target) != expected:
            raise ValueError(f"Reference checksum mismatch: {name}")
        verified.append(name)
    return {"status": "verified", "files": len(verified), "directory": str(root)}
