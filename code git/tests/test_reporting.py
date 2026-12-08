import json

import pandas as pd
import pytest

from tepvote.io import file_sha256
from tepvote.reporting import summarize_nested, verify_reference


def saved_run(tmp_path):
    metrics = ["Acc", "Sens", "Spec", "Prec", "F1", "AUC", "BalAcc", "MCC", "AUPRC"]
    rows = [{"seed": seed, "fold": fold, "model": "TEP-VOTE", **dict.fromkeys(metrics, fold + seed)}
            for seed in (42, 1, 2) for fold in range(1, 6)]
    folds = pd.DataFrame(rows)
    pooled = pd.DataFrame([{"seed": seed, "model": "TEP-VOTE", **dict.fromkeys(metrics, seed + 100)} for seed in (42, 1, 2)])
    folds.to_csv(tmp_path / "nested_fold_metrics.csv", index=False)
    pooled.to_csv(tmp_path / "nested_pooled_per_seed.csv", index=False)
    return folds


def test_fold_mean_and_repeated_pooled_summary_are_distinct(tmp_path):
    saved_run(tmp_path)
    out = tmp_path / "summary"
    summarize_nested(tmp_path, out)
    assert pd.read_csv(out / "table11_seed42_fold_mean_sd.csv").AUC_mean.iloc[0] == 45
    assert pd.read_csv(out / "repeated_pooled_mean_sd.csv").AUC_mean.iloc[0] == 115


def test_incomplete_fold_run_is_not_summarized(tmp_path):
    folds = saved_run(tmp_path)
    folds.iloc[1:].to_csv(tmp_path / "nested_fold_metrics.csv", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_nested(tmp_path, tmp_path / "summary")


def test_reference_modified_csv_is_detected(tmp_path):
    table = tmp_path / "table.csv"
    table.write_text("value\n1\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": [{"file": "table.csv", "sha256": file_sha256(table)}]}))
    assert verify_reference(tmp_path)["files"] == 1
    table.write_text("value\n2\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_reference(tmp_path)
