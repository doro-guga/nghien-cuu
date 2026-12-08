"""Exercise process boundaries without importing or fitting model libraries."""
import json
from types import SimpleNamespace

import joblib
import pandas as pd

from tepvote import workflows
from tepvote.frozen_stats import GROUP_ORDER, SEQ2_IDS, CONFLICT_ID


def test_primary_bundle_retains_gene_renames_and_vote_weights(tmp_path, monkeypatch):
    data = {"model_column_renames": {"ENSG1": "GENE1"}}
    cfg = SimpleNamespace(out_dir=str(tmp_path))
    engine = SimpleNamespace(PRIMARY_BUNDLE={"rep": "frozen"}, MODEL_NAMES=["SVM"], WEIGHTS=[2.0], DEVICE="cpu")
    engine.main = lambda: None
    monkeypatch.setattr(workflows, "_prepare", lambda values: (engine, cfg, data))
    workflows.run_primary_v4({})
    bundle = joblib.load(tmp_path / "primary_bundle.joblib")
    assert bundle["model_column_renames"] == data["model_column_renames"]
    assert bundle["model_names"] == ["SVM"] and bundle["weights"] == [2.0]


def test_clinical_process_restores_frozen_gene_mapping_before_scoring(tmp_path, monkeypatch):
    # The new process's identity loader has original Ensembl names. Clinical
    # scoring must restore the primary fit's symbol renames and vote weights.
    bundle = {"model_column_renames": {"ENSG1": "GENE1"}, "model_names": ["SVM"], "weights": [2.0], "device": "cpu"}
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    data = {}
    engine = SimpleNamespace(MODEL_NAMES=["SVM"], WEIGHTS=[1.0], DEVICE="cpu")
    def score():
        assert data["model_column_renames"] == bundle["model_column_renames"]
        assert engine.WEIGHTS == [2.0]
        rows = [{"sample_id": f"S{i}", "clinical_group": GROUP_ORDER[i % len(GROUP_ORDER)], "p_TEP_VOTE": 0.2, "frozen_threshold": 0.5} for i in range(304)]
        rows += [{"sample_id": f"F{i}", "clinical_group": "Former sarcoma", "p_TEP_VOTE": 0.3, "frozen_threshold": 0.5} for i in range(26)]
        rows += [{"sample_id": name, "clinical_group": "Pulmonary hypertension", "p_TEP_VOTE": 0.8, "frozen_threshold": 0.5} for name in (*SEQ2_IDS, CONFLICT_ID)]
        return pd.DataFrame(rows), None, None
    engine.run_symptomatic_clinical333_v4 = score
    monkeypatch.setattr(workflows, "_prepare", lambda values: (engine, SimpleNamespace(out_dir=str(tmp_path)), data))
    assert workflows.run_clinical({}, path)["symptomatic_N"] == 304
    table = pd.read_csv(tmp_path / "symptomatic_specificity_wilson.csv")
    all_symptomatic = table.loc[table.group.eq("All symptomatic groups")].iloc[0]
    assert all_symptomatic.N == 304 and all_symptomatic.TN == 304


def test_site_evaluation_exclusion_keeps_all_development_thresholds(tmp_path, monkeypatch):
    cfg = SimpleNamespace(out_dir=str(tmp_path))
    names = ["TEP-VOTE", "LGBM", "LR", "TREE-VOTE"]
    rules = {name: {"youden": 0.5, "spec_90": 0.6, "spec_95": 0.7} for name in names}
    def evaluate(data, output):
        output.mkdir()
        records = pd.DataFrame({"sample_id": ["MGH-NSCLC-L180-TR2544"] + [f"S{i}" for i in range(433)],
                                "y_true": [1] * 166 + [0] * 268})
        for name in names:
            records[f"p_{name}"] = records.y_true * 0.8 + 0.1
        records.to_csv(output / "site_holdout_predictions.csv", index=False)
        return {"threshold_rules": rules}
    engine = SimpleNamespace(run_site_holdout=evaluate)
    monkeypatch.setattr(workflows, "_prepare", lambda values: (engine, cfg, {}))
    workflows.run_site({})
    metrics = pd.read_csv(tmp_path / "site_final433/site13_metrics.csv")
    assert len(metrics) == 12
    assert metrics.N.eq(433).all() and metrics.n_cases.eq(165).all()
    thresholds = json.loads((tmp_path / "site_final433/thresholds.json").read_text())
    assert thresholds["models"] == rules
