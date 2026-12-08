"""Input checks used before expensive model fitting; no model imports."""
from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_empty_output(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a new empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_nested_inputs(data_dir: str | Path, input_run_root: str | Path) -> dict:
    import numpy as np
    import pandas as pd

    data_dir, input_run_root = Path(data_dir), Path(input_run_root)
    paths = {
        "X_train": data_dir / "X_train_lung2.csv",
        "y_train": data_dir / "y_train_lung2.csv",
        "manifest": input_run_root / "audit/sample_manifest_train.csv",
        "source_audit": input_run_root / "audit/source_files_sha256.csv",
        "symbol_map": input_run_root / "ensembl_to_symbol.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    audit = pd.read_csv(paths["source_audit"]).set_index("source")
    for key in ("X_train", "y_train"):
        if key not in audit.index or str(audit.loc[key, "sha256"]) != hashes[key]:
            raise ValueError(f"{key} does not match the verified input fingerprint")
    manifest = pd.read_csv(paths["manifest"])
    required = {"row_in_split", "y", "sample_id"}
    if not required <= set(manifest):
        raise ValueError(f"Manifest requires {sorted(required)}")
    if not manifest.sample_id.notna().all() or not manifest.sample_id.is_unique:
        raise ValueError("Manifest sample IDs must be nonmissing and unique")
    if not np.array_equal(manifest.row_in_split.to_numpy(), np.arange(len(manifest))):
        raise ValueError("Manifest row order is not contiguous zero-based input order")
    labels = pd.read_csv(paths["y_train"])
    if labels.columns.tolist() != ["cancer_type"]:
        raise ValueError("Labels must have exactly one column named cancer_type")
    y = pd.to_numeric(labels.iloc[:, 0], errors="raise").to_numpy()
    if not np.isin(y, [0, 1]).all() or len(y) != len(manifest) or not np.array_equal(y, manifest.y):
        raise ValueError("Label order differs from the verified manifest")
    # Stream the count matrix to avoid allocating the full public count universe.
    count_rows = 0
    n_columns = None
    for chunk in pd.read_csv(paths["X_train"], chunksize=64):
        # Match the historical loader's treatment of a CSV index column.
        if str(chunk.columns[0]).startswith("Unnamed"):
            chunk = chunk.iloc[:, 1:]
        if n_columns is None:
            n_columns = chunk.shape[1]
            if n_columns == 0 or not chunk.columns.is_unique:
                raise ValueError("Count matrix needs uniquely named gene columns")
        values = chunk.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
            raise ValueError("Input must contain finite nonnegative integer raw counts, not VST/log values")
        count_rows += len(chunk)
    if count_rows != len(manifest):
        raise ValueError("Count rows and manifest length differ")
    mapping = pd.read_csv(paths["symbol_map"], dtype=str)
    if not {"column", "symbol"} <= set(mapping) or mapping[["column", "symbol"]].isna().any().any():
        raise ValueError("Frozen symbol map requires nonmissing column and symbol fields")
    return {"status": "valid", "samples": len(y), "cases": int(y.sum()), "controls": int((y == 0).sum()), "genes": n_columns, "sha256": hashes}
