"""Explicit orchestration for the original v4 primary/site workflows."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .io import require_empty_output


def _prepare(values):
    from . import engine
    from .config import configure_engine

    cfg = configure_engine(engine, values)
    out = require_empty_output(cfg.out_dir)
    engine.DATA_V4 = None
    engine.seed_everything(cfg.seed)
    mapping = values.get("symbol_map")
    if not mapping:
        verified = Path(values.get("input_run_root", Path(cfg.data_dir) / "verified"))
        mapping = verified / "ensembl_to_symbol.csv"
    mapping = Path(mapping)
    if not mapping.is_file():
        raise FileNotFoundError("Supply the frozen ensembl_to_symbol.csv using symbol_map; no live annotation query is made")
    shutil.copy2(mapping, out / "ensembl_to_symbol.csv")
    data = engine.load_revision_data(cfg)
    return engine, cfg, data


def run_primary_v4(values):
    """Historical full v4 workflow; its nested outputs are not final v6 Table11."""
    engine, cfg, data = _prepare(values)
    engine.DATA_V4 = data
    engine.main()
    import joblib
    bundle = dict(engine.PRIMARY_BUNDLE)
    # These lived only in notebook globals. Persist them with the frozen models
    # so clinical scoring in another process uses the same names and weights.
    bundle["model_column_renames"] = dict(data.get("model_column_renames", {}))
    bundle["model_names"] = list(engine.MODEL_NAMES)
    bundle["weights"] = list(engine.WEIGHTS)
    bundle["device"] = str(engine.DEVICE)
    bundle["bundle_format_version"] = 1
    joblib.dump(bundle, Path(cfg.out_dir) / "primary_bundle.joblib")
    return {"workflow": "primary-v4", "output": cfg.out_dir,
            "nested_warning": "Historical v4 inner seed schedule; use nested-v6 for final Table11"}


def run_site(values):
    """Fit site13 development models with the historical algorithm.

    Evaluation exclusion is applied after fitting, matching the frozen-score
    revision: TR2544 was never part of development, so dropping it must not
    change model fitting or threshold estimation.
    """
    engine, cfg, data = _prepare(values)
    result = engine.run_site_holdout(data, Path(cfg.out_dir) / "site_original434")
    import pandas as pd
    from .frozen_stats import _metric_row

    original = pd.read_csv(Path(cfg.out_dir) / "site_original434/site_holdout_predictions.csv")
    drop_id = "MGH-NSCLC-L180-TR2544"
    drop = original.sample_id.eq(drop_id)
    if int(drop.sum()) != 1:
        raise ValueError("Expected exactly one TR2544 evaluation record")
    final = original.loc[~drop].copy()
    if len(final) != 433 or int(final.y_true.sum()) != 165:
        raise ValueError("Site13 final cohort must contain 165 cases and 268 controls")
    out = Path(cfg.out_dir) / "site_final433"
    out.mkdir()
    final.to_csv(out / "site13_predictions.csv", index=False)
    rows = [_metric_row(final.y_true.to_numpy(int), final[f"p_{name}"].to_numpy(float), threshold, name, rule)
            for name, rules in result["threshold_rules"].items() for rule, threshold in rules.items()]
    pd.DataFrame(rows).to_csv(out / "site13_metrics.csv", index=False)
    (out / "thresholds.json").write_text(json.dumps({
        "source": "development-only five-fold OOF; unchanged by evaluation exclusion",
        "models": {name: {rule: float(threshold) for rule, threshold in rules.items()}
                   for name, rules in result["threshold_rules"].items()},
    }, indent=2), encoding="utf8")
    (out / "exclusions.json").write_text(json.dumps({"excluded_evaluation_id": drop_id,
        "development_unchanged": True, "evaluation_N": 433, "cases": 165, "controls": 268}, indent=2), encoding="utf8")
    return {"workflow": "site", "output": str(out), "bootstrap": "Use frozen-stats on the frozen v4 artifact tree to recreate all final CI tables"}


def run_clinical(values, bundle_path):
    engine, cfg, data = _prepare(values)
    import joblib
    engine.DATA_V4 = data
    engine.PRIMARY_BUNDLE = joblib.load(bundle_path)
    bundle = engine.PRIMARY_BUNDLE
    if not {"model_column_renames", "model_names", "weights", "device"} <= set(bundle):
        raise ValueError("Use the bundle exported by primary-v4; frozen naming and weight metadata are required")
    if bundle["model_names"] != list(engine.MODEL_NAMES):
        raise ValueError("Frozen bundle model order differs from this engine")
    if bundle["device"] != str(engine.DEVICE):
        raise ValueError("Clinical device must match the frozen bundle's device; use the same device as primary-v4")
    import numpy as np
    weights = np.asarray(bundle["weights"], dtype=float)
    if weights.shape != (len(engine.MODEL_NAMES),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Frozen bundle has invalid vote weights")
    data["model_column_renames"] = dict(bundle["model_column_renames"])
    engine.WEIGHTS = weights.tolist()
    records, groups, summary = engine.run_symptomatic_clinical333_v4()
    from .frozen_stats import SEQ2_IDS, CONFLICT_ID, GROUP_ALIASES, GROUP_ORDER, _specificity_row
    excluded = set(SEQ2_IDS) | {CONFLICT_ID}
    retained = records.loc[~records.sample_id.isin(excluded)].copy()
    retained["group"] = retained.clinical_group.str.strip().str.casefold().map(GROUP_ALIASES)
    if retained.group.isna().any() or len(retained) != 330:
        raise ValueError("Expected 330 mapped retained records, including former sarcoma")
    symptomatic = retained.loc[retained.group.isin(GROUP_ORDER)]
    if len(symptomatic) != 304:
        raise ValueError("Expected 304 retained symptomatic records")
    threshold = float(records.frozen_threshold.iloc[0])
    rows = [_specificity_row(symptomatic.loc[symptomatic.group.eq(group)], group, threshold) for group in GROUP_ORDER]
    rows += [_specificity_row(symptomatic, "All symptomatic groups", threshold),
             _specificity_row(retained.loc[retained.group.eq("Former sarcoma")], "Former sarcoma", threshold)]
    import pandas as pd
    pd.DataFrame(rows).to_csv(Path(cfg.out_dir) / "symptomatic_specificity_wilson.csv", index=False)
    return {"workflow": "clinical", "output": cfg.out_dir, "symptomatic_N": 304,
            "patient_independence_verified": False}


def run_frozen_stats(input_root, output):
    from .frozen_stats import compute_final_statistics
    out = require_empty_output(output)
    result = compute_final_statistics(Path(input_root))
    for name, frame in result["tables"].items():
        frame.to_csv(out / f"{name}.csv", index=False)
    (out / "values.json").write_text(json.dumps(result["values"], indent=2), encoding="utf8")
    (out / "checks.json").write_text(json.dumps(result["checks"], indent=2), encoding="utf8")
    return {"workflow": "frozen-stats", "output": str(out), "checks": len(result["checks"]),
            "auc_bootstrap_resamples": 2000, "sensitivity_bootstrap_resamples": 10000}
