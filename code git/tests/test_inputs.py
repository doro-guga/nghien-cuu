import json
from pathlib import Path

import pandas as pd
import pytest

from tepvote.config import load_config
from tepvote.io import file_sha256, require_empty_output, validate_nested_inputs


def inputs(tmp_path, counts=None):
    data, verified = tmp_path / "data", tmp_path / "verified"
    data.mkdir()
    (verified / "audit").mkdir(parents=True)
    (counts if counts is not None else pd.DataFrame({"gene_A": [0, 3], "gene_B": [7, 4]})).to_csv(data / "X_train_lung2.csv", index=False)
    pd.DataFrame({"cancer_type": [0, 1]}).to_csv(data / "y_train_lung2.csv", index=False)
    pd.DataFrame({"row_in_split": [0, 1], "sample_id": ["A", "B"], "y": [0, 1]}).to_csv(verified / "audit/sample_manifest_train.csv", index=False)
    pd.DataFrame({"source": ["X_train", "y_train"], "sha256": [file_sha256(data / "X_train_lung2.csv"), file_sha256(data / "y_train_lung2.csv")]}).to_csv(verified / "audit/source_files_sha256.csv", index=False)
    pd.DataFrame({"column": ["gene_A", "gene_B"], "symbol": ["A", "B"]}).to_csv(verified / "ensembl_to_symbol.csv", index=False)
    return data, verified


def test_verified_inputs_and_changed_counts(tmp_path):
    data, verified = inputs(tmp_path)
    assert validate_nested_inputs(data, verified)["samples"] == 2
    with (data / "X_train_lung2.csv").open("a") as stream:
        stream.write("1,1\n")
    with pytest.raises(ValueError, match="fingerprint"):
        validate_nested_inputs(data, verified)


def test_transformed_values_are_rejected_even_with_matching_hash(tmp_path):
    data, verified = inputs(tmp_path, pd.DataFrame({"gene_A": [0.5, 3], "gene_B": [7, 4]}))
    with pytest.raises(ValueError, match="raw counts"):
        validate_nested_inputs(data, verified)


def test_manifest_reordering_is_rejected(tmp_path):
    data, verified = inputs(tmp_path)
    path = verified / "audit/sample_manifest_train.csv"
    manifest = pd.read_csv(path)
    manifest.loc[:, "sample_id"] = "duplicate"
    manifest.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        validate_nested_inputs(data, verified)


def test_config_paths_are_relative_to_config(tmp_path, monkeypatch):
    directory = tmp_path / "configs"
    directory.mkdir()
    path = directory / "nested.json"
    path.write_text(json.dumps({"data_dir": "../data", "seeds": [42, 1, 2]}))
    monkeypatch.chdir(tmp_path.parent)
    assert Path(load_config(path)["data_dir"]) == tmp_path / "data"
    path.write_text(json.dumps({"seeds": [1, 42]}))
    with pytest.raises(ValueError, match="start with 42"):
        load_config(path)


def test_existing_results_are_not_overwritten(tmp_path):
    out = require_empty_output(tmp_path / "result")
    (out / "saved.csv").write_text("old result")
    with pytest.raises(FileExistsError):
        require_empty_output(out)
