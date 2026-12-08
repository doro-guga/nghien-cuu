"""Stage existing local research inputs into ignored directories; never fit models."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def copy_checked(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        if not destination.is_file() or sha256(source) != sha256(destination):
            raise FileExistsError(f"Refusing to replace a differing input: {destination}")
        return "unchanged"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if sha256(source) != sha256(destination):
        raise IOError(f"Copied input hash differs: {destination}")
    return "copied"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--copy-splits", action="store_true", help="Copy four raw-count/label splits plus frozen training manifest and symbol map")
    parser.add_argument("--copy-metadata", action="store_true")
    parser.add_argument("--copy-raw-matrix", action="store_true", help="Copy the large original source count matrix")
    args = parser.parse_args(argv)
    if not any((args.copy_splits, args.copy_metadata, args.copy_raw_matrix)):
        parser.error("Select at least one --copy-* operation")
    workspace, repository = args.workspace.resolve(), args.repository.resolve()
    data = workspace / "python_desque2_lung/Binary/data"
    original_run = data / "TEP_VOTE_PYDESEQ2_CVver4"
    pairs = []
    if args.copy_splits:
        pairs += [(data / name, repository / "data/local" / name) for name in
                  ("X_train_lung2.csv", "X_test_lung2.csv", "y_train_lung2.csv", "y_test_lung2.csv")]
        pairs += [(original_run / name, repository / "data/verified" / name) for name in
                  ("audit/sample_manifest_train.csv", "audit/sample_manifest_test.csv",
                   "audit/source_files_sha256.csv", "ensembl_to_symbol.csv")]
    if args.copy_metadata:
        pairs += [(data / "datagse68086/1-s2.0-S1535610822003701-mmc3.csv", repository / "data/raw/clinical_metadata.csv"),
                  (workspace / "python_desque2_lung/Binary/ensemble/output_reports/geo_metadata_GSE183635/samples_all_metadata.csv", repository / "data/raw/geo_metadata.csv")]
    if args.copy_raw_matrix:
        pairs.append((workspace / "GSE183635_TEP_Count_Matrix.csv", repository / "data/raw/GSE183635_TEP_Count_Matrix.csv"))
    # Check every source before copying any part of the requested group.
    missing = [str(source) for source, _ in pairs if not source.is_file()]
    if missing:
        raise FileNotFoundError("Missing source inputs:\n" + "\n".join(missing))
    for source, destination in pairs:
        print(f"{copy_checked(source, destination)}: {destination.relative_to(repository)}")
    print("Local input directories are ignored by Git. No training was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
