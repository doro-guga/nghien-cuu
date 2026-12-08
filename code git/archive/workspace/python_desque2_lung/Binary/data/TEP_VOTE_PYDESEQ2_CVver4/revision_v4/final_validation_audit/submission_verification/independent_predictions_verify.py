"""Independent frozen-prediction audit for submission items 2--6.

Run from any directory: python <this file>
Never imports final_revision_stats.py or calls its statistical engines.
Every bootstrap AUC is calculated by sklearn on explicitly resampled rows.
Only files alongside this script are written. No training or refitting occurs.
"""
from __future__ import annotations

import ast
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)


OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2]
REPO = DATA.parents[3]
ENGINE = REPO / "python_desque2_lung/Binary/ensemble/final_revision_stats.py"
MODEL = ["TEP-VOTE", "LGBM", "LR", "TREE-VOTE"]
RULE = ["youden", "spec_90", "spec_95"]
B, SEED = 2000, 42
START = time.perf_counter()
LOG, CHECKS, INPUTS = [], [], {}


def log(message):
    text = str(message)
    LOG.append(text)
    print(text, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(path):
    path = path.resolve()
    if path not in INPUTS:
        INPUTS[path] = {"path": str(path), "sha256_before": sha(path), "bytes": path.stat().st_size}
    return path


def read(relative):
    return pd.read_csv(register(DATA / relative), encoding="utf-8-sig")


def check(name, passed, detail):
    CHECKS.append({"check": name, "passed": bool(passed), "detail": str(detail)})
    log(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def binary(values):
    x = pd.to_numeric(values).to_numpy()
    need(np.isin(x, [0, 1]).all(), "Nonbinary/missing label")
    return x.astype(int)


def probs(values):
    x = pd.to_numeric(values).to_numpy(float)
    need(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all(), "Invalid probabilities")
    return x


def stem(identifier):
    return re.sub(r"[-_]tr\d+$", "", str(identifier).strip().casefold())


def site(identifier):
    return re.sub(r"^(?:institute|institution|site)\s*[-_ ]*", "", str(identifier).strip().casefold())


def metrics(y, score, threshold, model, rule, scenario):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    auc = float(roc_auc_score(y, score))
    return {
        "scenario": scenario, "variant": model, "threshold_rule": rule,
        "threshold": float(threshold), "N": len(y), "n_cases": int(y.sum()),
        "n_controls": int((y == 0).sum()), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Acc": 100 * accuracy_score(y, pred), "Sens": 100 * recall_score(y, pred),
        "Spec": 100 * recall_score(y, pred, pos_label=0),
        "Prec": 100 * precision_score(y, pred, zero_division=0),
        "F1": 100 * f1_score(y, pred, zero_division=0), "AUC": 100 * auc,
        "AUC_pct": 100 * auc, "AUC_fraction": auc,
        "BalAcc": 100 * balanced_accuracy_score(y, pred),
        "FPR": 100 * fp / (tn + fp), "FNR": 100 * fn / (tp + fn),
        "NPV": 100 * tn / (tn + fn) if tn + fn else 0.0,
        "MCC": float(matthews_corrcoef(y, pred)),
        "AUPRC": 100 * average_precision_score(y, score),
    }


def compare_table(actual, expected, keys, values, label):
    merged = actual.merge(expected, on=keys, suffixes=("_direct", "_previous"), how="outer", indicator=True)
    membership = merged._merge.eq("both").all()
    check(label + "_row_membership", membership, f"direct={len(actual)}; prior={len(expected)}")
    max_difference = 0.0
    passed = membership
    for col in values:
        if col in actual and col in expected:
            a = merged[col + "_direct"].to_numpy(float)
            b = merged[col + "_previous"].to_numpy(float)
            difference = np.max(np.abs(a - b))
            max_difference = max(max_difference, float(difference))
            passed = passed and np.allclose(a, b, atol=1e-10, rtol=0)
    check(label + "_numeric_agreement", passed, f"maximum absolute difference={max_difference:.14g}")


def run():
    log("Independent submission verification: frozen original predictions; no model/threshold refit")
    log("UTC start: " + datetime.now(timezone.utc).isoformat())
    log("Command: " + str(Path(sys.executable)) + " " + str(Path(__file__).resolve()))
    log("Python " + sys.version.replace("\n", " "))
    log(f"numpy={np.__version__}; pandas={pd.__version__}; scipy={scipy.__version__}; sklearn={sklearn.__version__}")

    # Read source only for a frozen list of pair stems and the stated RNG inventory.
    # AST literal extraction does not execute or import any source engine.
    source_path = register(ENGINE)
    source_text = source_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source_text)
    literals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"PAIR_STEMS", "SITE_EXCLUSION", "CONFLICT_ID"}:
                    literals[target.id] = ast.literal_eval(node.value)
    need(len(literals) == 3, "Cannot locate source inventory constants")
    inventory = {"source": str(source_path), "sha256": sha(source_path), "literal_constants": literals,
                 "statistical_source_imported": False,
                 "rng_schedule": "np.random.default_rng(42); per replicate concatenate rng.choice(positive_indices,n_positive) then rng.choice(negative_indices,n_negative); batches of 256; shared indices across four models",
                 "AUC_implementation": "sklearn.metrics.roc_auc_score(y[indices], probabilities[indices]) for every replicate and model"}
    check("source_rng_choice_inventory", "rng.choice(pos, np_)" in source_text and "rng.choice(neg, nn)" in source_text,
          "Current inventory uses positive then negative explicit choice draws; not multinomial draws")

    train = read("audit/sample_manifest_train.csv").sort_values("row_in_split").reset_index(drop=True)
    test = read("audit/sample_manifest_test.csv").sort_values("row_in_split").reset_index(drop=True)
    pred = read("heldout_predictions.csv")
    prepared = read("prepared/X_test_best_scaled.csv")
    for label, frame in [("train", train), ("test", test)]:
        need(frame.sample_id.is_unique and frame.raw_id.is_unique, f"Duplicate {label} IDs")
        check(label + "_manifest_order", frame.row_in_split.tolist() == list(range(len(frame))), f"N={len(frame)}")
        check(label + "_manifest_split", frame.original_split.eq(label).all(), "Original split field matches source filename")
    check("primary_sizes_and_disjoint_ids", len(train) == 728 and len(test) == 183 and not set(train.sample_id) & set(test.sample_id),
          f"train={len(train)}, test={len(test)}; shared sample IDs={len(set(train.sample_id) & set(test.sample_id))}")
    need(len(pred) == len(test) == len(prepared), "Prediction, test-manifest, prepared index lengths differ")
    check("prepared_test_id_order", prepared.iloc[:, 0].astype(str).tolist() == test.sample_id.astype(str).tolist(), "Prepared X_test index equals ordered test sample IDs")
    y = binary(pred.y_true)
    score = probs(pred.y_prob)
    check("primary_label_order", np.array_equal(y, binary(test.y)) and np.array_equal(y, binary(prepared.label)), "Prediction/test manifest/prepared labels match position by position")
    need(CHECKS[-1]["passed"] and CHECKS[-2]["passed"], "Cannot safely attach sample identities to frozen primary predictions")
    primary = test[["sample_id", "raw_id", "gsm", "row_in_split", "clinical_group", "geo_group"]].copy()
    primary["y_true"], primary["y_prob"] = y, score
    primary.to_csv(OUT / "primary_predictions_identity_verified.csv", index=False)

    # Independently discover all repeated conservative stems among original NSCLC rows.
    full = pd.concat([train, test], ignore_index=True)
    need(full.sample_id.is_unique, "Duplicate full-manifest sample IDs")
    cases = full.loc[full.y.eq(1)].copy()
    cases["patient_stem"] = cases.sample_id.map(stem)
    repeated = cases.loc[cases.patient_stem.duplicated(keep=False)].copy()
    discovered = set(repeated.patient_stem)
    check("seven_pair_stems_independently_discovered", discovered == {x.casefold() for x in literals["PAIR_STEMS"]},
          "; ".join(sorted(discovered)))
    check("fourteen_libraries_two_per_stem", len(repeated) == 14 and repeated.groupby("patient_stem").size().eq(2).all(), f"repeated NSCLC library rows={len(repeated)}")
    split_counts = repeated.groupby("patient_stem").original_split.nunique()
    cross_stems = set(split_counts[split_counts.eq(2)].index)
    repeated["cross_split_pair"] = repeated.patient_stem.isin(cross_stems)
    repeated["excluded_test_sensitivity"] = repeated.cross_split_pair & repeated.original_split.eq("test")
    pair_cols = ["patient_stem", "sample_id", "raw_id", "gsm", "original_split", "row_in_split", "institution", "y",
                 "patient_id", "patient_id_verified", "patient_id_method", "cross_split_pair", "excluded_test_sensitivity"]
    pair_rows = repeated[pair_cols].sort_values(["patient_stem", "original_split", "sample_id"]).reset_index(drop=True)
    pair_rows.to_csv(OUT / "independent_nsclc_library_pairs_14rows.csv", index=False)
    log("All 14 actual paired-library rows:\n" + pair_rows.to_csv(index=False))
    cross_ids = set(repeated.loc[repeated.excluded_test_sensitivity, "sample_id"])
    expected_cross = {"MGH-NSCLC-L126-TR717", "MGH-NSCLC-L180-TR919", "Vumc-NSCLC-207-TR981"}
    check("three_cross_split_test_exclusions", len(cross_stems) == 3 and cross_ids == expected_cross, "; ".join(sorted(cross_ids)))

    conflict = literals["CONFLICT_ID"]
    conflict_row = test.loc[test.sample_id.eq(conflict)]
    check("PH024_primary_identity", len(conflict_row) == 1 and conflict_row.iloc[0].gsm == "GSM5566106" and int(conflict_row.iloc[0].y) == 0,
          conflict_row[["sample_id", "raw_id", "gsm", "clinical_group", "geo_group", "y", "original_label_vs_clinical_conflict"]].to_json(orient="records"))
    scenarios = [("baseline", set()), ("exclude_cross_split", cross_ids), ("exclude_conflicting_control", {conflict})]
    primary_rows, exclusions = [], []
    for name, excluded in scenarios:
        keep = ~primary.sample_id.isin(excluded)
        yy, ss = primary.loc[keep, "y_true"].to_numpy(int), primary.loc[keep, "y_prob"].to_numpy(float)
        value = float(roc_auc_score(yy, ss))
        row = {"scenario": name, "N": len(yy), "n_cases": int(yy.sum()), "n_controls": int((yy == 0).sum()),
               "AUC": value, "AUC_pct": value * 100, "removed_N": len(excluded), "removed_sample_ids": ";".join(sorted(excluded)),
               "model_refit": False, "threshold_refit": False}
        primary_rows.append(row)
        log("Primary direct AUC: " + json.dumps(row))
        for sid in sorted(excluded):
            exclusions.append({"analysis": name, "sample_id": sid, "reason": "test library in conservative cross-split NSCLC stem pair" if name == "exclude_cross_split" else "separate clinical/GEO control-definition-conflict sensitivity"})
    primary_results = pd.DataFrame(primary_rows)
    primary_results.to_csv(OUT / "independent_primary_test_exclusion_auc.csv", index=False)
    check("primary_separate_sensitivity_Ns", primary_results.N.tolist() == [183, 180, 182], "Baseline 183; cross-split exclusions 180; PH024-only exclusion 182")
    expected_auc = [96.20273037542662, 96.09126984126985, 96.21514814814815]
    # Exact values are independently checked against saved reports below; rounded manuscript claims are prespecified here.
    check("primary_manuscript_rounded_AUCs", np.round(primary_results.AUC_pct.to_numpy(), 2).tolist() == [96.20, 96.09, 96.22], str(primary_results.AUC_pct.tolist()))
    compare_table(primary_results, read("revision_v4/final_validation_audit/primary_test_exclusion_auc.csv"), ["scenario"],
                  ["N", "n_cases", "n_controls", "AUC", "AUC_pct", "removed_N"], "primary_prior_final")

    site_pred = read("revision_v4/site_holdout/site_holdout_predictions.csv")
    manifest = read("revision_v4/site_holdout/verified_manifest.csv")
    stored = read("revision_v4/site_holdout/site_holdout_metrics.csv")
    need(site_pred.sample_id.is_unique and manifest.sample_id.is_unique, "Duplicate site IDs")
    evaluation = manifest.loc[manifest.institution.map(site).eq("13")].copy()
    development = manifest.loc[~manifest.institution.map(site).eq("13")].copy()
    check("site13_original_id_membership", set(site_pred.sample_id) == set(evaluation.sample_id), f"prediction N={len(site_pred)}; manifest site13 N={len(evaluation)}")
    joined = site_pred.merge(evaluation[["sample_id", "y", "gsm", "institution", "patient_id_verified"]], on="sample_id", validate="one_to_one", how="left", sort=False)
    check("site13_original_labels", np.array_equal(binary(joined.y_true), binary(joined.y)), "All original heldout labels equal verified manifest")
    need(CHECKS[-1]["passed"] and CHECKS[-2]["passed"], "Site predictions cannot be safely linked to manifest")
    sid = literals["SITE_EXCLUSION"]
    l180 = manifest.loc[manifest.sample_id.isin([sid, "MGH-NSCLC-L180-TR919"])].copy()
    l180.to_csv(OUT / "independent_site_L180_membership.csv", index=False)
    check("L180_site_development_membership", sid in set(evaluation.sample_id) and "MGH-NSCLC-L180-TR919" in set(development.sample_id)
          and development.loc[development.sample_id.eq("MGH-NSCLC-L180-TR919"), "institution"].map(site).eq("4").all(),
          l180[["sample_id", "gsm", "institution", "y"]].to_json(orient="records"))
    check("PH024_absent_site_manifest", conflict not in set(manifest.sample_id), "PH024 is absent from the original site analysis")
    filtered = joined.loc[~joined.sample_id.eq(sid)].reset_index(drop=True)
    sy = binary(filtered.y_true)
    check("site13_final_sample_counts", (len(joined), len(filtered), int(sy.sum()), int((sy == 0).sum())) == (434, 433, 165, 268), "Original 434; exclude TR2544 only -> 433=165 cases+268 controls")
    check("site_development_unchanged", (len(development), int(development.y.sum()), int(development.y.eq(0).sum())) == (475, 355, 120)
          and sid not in set(development.sample_id), "Original development membership retained: 475=355 cases+120 controls")
    overlap = set(filtered.sample_id.map(stem)) & set(development.sample_id.map(stem))
    check("no_remaining_conservative_cross_site_stem", not overlap, f"remaining overlapping stems={sorted(overlap)}")
    filtered.to_csv(OUT / "independent_site13_predictions_433.csv", index=False)
    development.sample_id.to_csv(OUT / "independent_site_development_ids_475.csv", index=False)
    exclusions.append({"analysis": "site13_holdout", "sample_id": sid, "reason": "exclude evaluation library only; L180 TR919 retained in Institute 4 development"})
    pd.DataFrame(exclusions).to_csv(OUT / "independent_excluded_ids.csv", index=False)
    site_rows = []
    source_rows = []
    for name in MODEL:
        for rule in RULE:
            original = stored.loc[stored.variant.eq(name) & stored.threshold_rule.eq(rule)]
            need(len(original) == 1, f"Ambiguous original threshold {name}/{rule}")
            threshold = float(original.iloc[0].threshold)
            source_rows.append(metrics(binary(joined.y_true), probs(joined["p_" + name]), threshold, name, rule, "original434"))
            site_rows.append(metrics(sy, probs(filtered["p_" + name]), threshold, name, rule, "exclude_TR2544_433"))
    site_results = pd.DataFrame(site_rows)
    pd.DataFrame(source_rows).to_csv(OUT / "independent_original_site434_metrics.csv", index=False)
    site_results.to_csv(OUT / "independent_site433_metrics_all12.csv", index=False)
    numeric = ["threshold", "N", "n_cases", "n_controls", "TP", "TN", "FP", "FN", "Acc", "Sens", "Spec", "Prec", "F1", "AUC", "BalAcc", "FPR", "FNR", "NPV", "MCC", "AUPRC"]
    compare_table(pd.DataFrame(source_rows), stored, ["variant", "threshold_rule"], numeric, "original_site434_saved_metrics")
    compare_table(site_results, read("revision_v4/final_validation_audit/site13_metrics.csv"), ["variant", "threshold_rule"], numeric, "filtered_site433_prior_final")
    point_auc = np.array([roc_auc_score(sy, probs(filtered["p_" + m])) for m in MODEL])
    log("Direct site433 AUC percentages: " + json.dumps(dict(zip(MODEL, (100 * point_auc).tolist()))))
    check("site433_manuscript_rounded_AUCs", np.round(100 * point_auc, 2).tolist() == [92.21, 89.53, 89.96, 90.82], str((100 * point_auc).tolist()))

    # Reproduce the source RNG scheduling, but independently compute ALL AUCs
    # by physically indexing rows and calling sklearn. No weighted helper.
    positive, negative = np.flatnonzero(sy == 1), np.flatnonzero(sy == 0)
    rng = np.random.default_rng(SEED)
    sampled_indices = np.empty((B, len(sy)), dtype=np.int64)
    bootstrap_auc = np.empty((B, len(MODEL)), dtype=float)
    matrix = np.column_stack([probs(filtered["p_" + m]) for m in MODEL])
    bootstrap_start = time.perf_counter()
    for start in range(0, B, 256):
        size = min(256, B - start)
        for b in range(size):
            r = start + b
            indices = np.concatenate((rng.choice(positive, len(positive)), rng.choice(negative, len(negative))))
            sampled_indices[r] = indices
            for mi in range(len(MODEL)):
                bootstrap_auc[r, mi] = roc_auc_score(sy[indices], matrix[indices, mi])
        log(f"Explicit-index paired sklearn AUC bootstrap: {start + size}/{B}; elapsed={time.perf_counter() - bootstrap_start:.2f}s")
    np.savez_compressed(OUT / "explicit_paired_bootstrap_indices_and_auc.npz", indices=sampled_indices, auc=bootstrap_auc, sample_ids=filtered.sample_id.to_numpy(str), models=np.array(MODEL))
    pd.DataFrame(bootstrap_auc, columns=MODEL).rename_axis("replicate_zero_based").to_csv(OUT / "independent_bootstrap_auc_2000.csv")
    check("bootstrap_class_counts_and_pairing", np.all(sy[sampled_indices].sum(axis=1) == len(positive)), f"All {B} shared index samples retain {len(positive)} cases and {len(negative)} controls")
    delta_rows = []
    for mi, model in enumerate(MODEL[1:], 1):
        low, high = np.percentile(bootstrap_auc[:, 0] - bootstrap_auc[:, mi], [2.5, 97.5], method="linear")
        delta = point_auc[0] - point_auc[mi]
        row = {"comparator": model, "N": len(sy), "n_cases": len(positive), "n_controls": len(negative), "delta_auc": delta,
               "ci_low": low, "ci_high": high, "delta_pp": 100 * delta, "ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
               "B": B, "seed": SEED, "method": "paired stratified percentile bootstrap; explicit indices; sklearn AUC on each replicate",
               "multiplicity_adjusted": False}
        delta_rows.append(row)
        log("Direct paired AUC contrast: " + json.dumps(row))
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(OUT / "independent_site433_auc_differences.csv", index=False)
    compare_table(deltas, read("revision_v4/final_validation_audit/site13_auc_differences.csv"), ["comparator"],
                  ["N", "n_cases", "n_controls", "delta_auc", "ci_low", "ci_high", "delta_pp", "ci_low_pp", "ci_high_pp", "B", "seed"], "direct_explicit_bootstrap_prior_final")
    check("all_AUC_CIs_common_B_seed", deltas.B.eq(2000).all() and deltas.seed.eq(42).all(), "All three percentile 95% CIs use the same 2,000 paired stratified samples, seed 42")
    lr = deltas.loc[deltas.comparator.eq("LR")].iloc[0]
    check("TEP_minus_LR_CI_includes_zero", lr.ci_low < 0 < lr.ci_high, f"{lr.delta_pp:.10f} pp ({lr.ci_low_pp:.10f}, {lr.ci_high_pp:.10f})")

    for path, info in INPUTS.items():
        info["sha256_after"] = sha(path)
        info["unchanged"] = info["sha256_before"] == info["sha256_after"]
    check("all_original_inputs_unchanged", all(x["unchanged"] for x in INPUTS.values()), f"SHA256 before/after identical for {len(INPUTS)} source/comparison inputs")
    input_frame = pd.DataFrame(INPUTS.values())
    input_frame.to_csv(OUT / "prediction_audit_input_sha256.csv", index=False)
    pd.DataFrame(CHECKS).to_csv(OUT / "prediction_audit_checks.csv", index=False)
    inventory.update({"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                      "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
                      "B": B, "seed": SEED, "percentiles": [2.5, 97.5], "percentile_method": "linear", "total_sklearn_bootstrap_AUC_calls": B * len(MODEL),
                      "script_sha256": sha(Path(__file__)), "sample_order": "Original site_holdout_predictions.csv order; remove only TR2544; reset 0-based index",
                      "first_three_explicit_indices": sampled_indices[:3].tolist(),
                      "all_explicit_indices_saved": "explicit_paired_bootstrap_indices_and_auc.npz"})
    (OUT / "prediction_audit_provenance.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    passed = all(row["passed"] for row in CHECKS)
    elapsed = time.perf_counter() - START
    report = ["# Independent original-prediction submission audit", "", f"Overall status: {'PASS' if passed else 'FAIL'} ({sum(x['passed'] for x in CHECKS)}/{len(CHECKS)} checks). Runtime: {elapsed:.2f} seconds.", "",
              "Scope: submission numerical items 2--6. Original per-sample frozen scores and manifests were read directly. No model, preprocessing, threshold, or DESeq2 refit was performed. No source engine was imported or executed. Outputs are limited to this submission_verification directory.", "",
              "## Primary sensitivities", "", primary_results.to_markdown(index=False), "",
              "The two exclusions are separate sensitivity analyses. The PH024 row is identified by sample ID and GSM5566106. Clinical/GEO fields identify the existing definition conflict; these saved artifacts alone do not independently resolve which clinical annotation is correct.", "",
              "## Seven actual NSCLC conservative-stem pairs (14 library rows)", "", pair_rows.to_markdown(index=False), "",
              "These are conservative sample-stem relationships in the original manifests, not independently verified patient identities; patient_id_verified is retained in the evidence table. Three pairs cross the original split, and only their test libraries TR717/TR919/TR981 are removed for the N=180 sensitivity.", "",
              "## Site holdout", "", "Original site13 evaluation N=434. Only MGH-NSCLC-L180-TR2544 is removed from evaluation: final N=433 (165 cases, 268 controls). MGH-NSCLC-L180-TR919 remains in Institute 4 development. Development remains N=475 (355 cases, 120 controls). No conservative stem overlaps remain between evaluation and development.", "",
              site_results.loc[site_results.threshold_rule.eq("youden"), ["variant", "N", "n_cases", "n_controls", "AUC_pct"]].to_markdown(index=False), "",
              "All 12 model/threshold-rule rows, including confusion counts, balanced accuracy and all saved metrics, are independently reconstructed using original stored thresholds in independent_site433_metrics_all12.csv. The original N=434 metrics are separately checked against the original source metrics.", "",
              "## Paired explicit-index bootstrap", "", deltas.to_markdown(index=False), "",
              "Every one of the 8,000 bootstrap AUC evaluations uses sklearn.metrics.roc_auc_score on explicitly repeated sampled rows. Replicates use 165 case and 268 control draws with replacement, shared across models. The RNG is numpy.default_rng(42), case draw then control draw for each replicate, matching the observed current source schedule in batches of 256. Percentiles are 2.5 and 97.5 using linear interpolation. There is no multiple-comparison adjustment. The 2,000 full index arrays and all AUCs are saved for replay. The current source does not use multinomial RNG draws; none were substituted.", "",
              "## Evidence limits", "", "This audit verifies saved-score calculations, identity/order linkage within the available artifacts, prespecified exclusions, frozen thresholds, and numerical agreement. It does not independently authenticate source clinical diagnoses or patient identities, reconstruct unavailable fit-time source hashes, rerun training, or establish absence of all possible leakage beyond the explicitly inspected sample/library relationships. It does not validate historical bootstrap implementations or fixed-specificity sensitivity intervals (not part of numerical items 2--6). Prior final CSVs are comparison targets only; primary metrics and all three CIs were calculated from original per-sample scores first.", "",
              "## Reproducibility", "", "Command: `python independent_predictions_verify.py` (from this folder or use its absolute path). See prediction_audit_actual_run.log for actual run output, prediction_audit_input_sha256.csv for before/after source hashes, prediction_audit_provenance.json for versions/RNG/index order, and prediction_audit_checks.csv for individual PASS/FAIL results."]
    (OUT / "INDEPENDENT_PREDICTION_AUDIT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    log(f"OVERALL {'PASS' if passed else 'FAIL'}: {sum(x['passed'] for x in CHECKS)}/{len(CHECKS)} checks; elapsed={elapsed:.2f}s")
    (OUT / "prediction_audit_actual_run.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except Exception:
        import traceback
        log(traceback.format_exc())
        (OUT / "prediction_audit_actual_run.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
        raise
