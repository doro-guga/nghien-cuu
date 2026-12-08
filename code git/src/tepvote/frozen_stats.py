"""Frozen-score revision calculations for GSE183635; no training or file writes.

All ID exclusions are prespecified from the library/clinical annotation audit.
Bootstrap samples are stratified by the true class and paired across models.
The weighted implementation preserves score ties exactly and is checked against
scikit-learn on the source data and representative resamples.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    average_precision_score, confusion_matrix, matthews_corrcoef,
    roc_auc_score, roc_curve,
)

MODEL_NAMES = ("TEP-VOTE", "LGBM", "LR", "TREE-VOTE")
RULES = ("youden", "spec_90", "spec_95")
PH_PARENTS = ("Vumc-P-PH-001-010-TR1505", "Vumc-P-PH-001-034-TR1512")
SEQ2_IDS = tuple(x + "-seq2" for x in PH_PARENTS)
CONFLICT_ID = "Vumc-P-PH-001-024-TR1414"
SITE_EXCLUSION = "MGH-NSCLC-L180-TR2544"
PAIR_STEMS = (
    "MGH-NSCLC-L126", "MGH-NSCLC-L180", "NKI-NSCLC-3658",
    "NKI-NSCLC-4147", "Vumc-NSCLC-068", "Vumc-NSCLC-207", "Vumc-NSCLC-361",
)
EXPECTED_PRIMARY_TEST_EXCLUSIONS = {
    "MGH-NSCLC-L126-TR717", "MGH-NSCLC-L180-TR919", "Vumc-NSCLC-207-TR981",
}
GROUP_ORDER = (
    "Angina pectoris", "Bowel disease", "Epilepsy", "Hematuria",
    "Multiple sclerosis", "Pancreatic diseases", "Pulmonary hypertension", "nSTEMI",
)
GROUP_ALIASES = {
    "medically-intractable epilepsy": "Epilepsy", "epilepsy": "Epilepsy",
    "pulmonary hypertension": "Pulmonary hypertension", "angina pectoris": "Angina pectoris",
    "bowel disease": "Bowel disease", "hematuria": "Hematuria",
    "multiple sclerosis": "Multiple sclerosis", "pancreatic diseases": "Pancreatic diseases",
    "nstemi": "nSTEMI", "former sarcoma": "Former sarcoma",
}


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _bool_series(series: pd.Series, label: str) -> pd.Series:
    values = series.astype(str).str.strip().str.casefold()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    _require(values.isin(mapping).all(), f"Invalid/missing boolean values in {label}")
    return values.map(mapping).astype(bool)


def _check_unique(frame: pd.DataFrame, column: str, label: str):
    _require(column in frame, f"{label} lacks {column}")
    _require(frame[column].notna().all(), f"{label}.{column} contains missing values")
    _require(frame[column].astype(str).str.strip().ne("").all(), f"{label}.{column} contains empty IDs")
    _require(frame[column].is_unique, f"{label}.{column} contains duplicate IDs")


def _labels(series, label):
    x = np.asarray(pd.to_numeric(series, errors="raise"), dtype=float)
    _require(np.isfinite(x).all() and np.isin(x, [0, 1]).all(), f"Invalid binary labels: {label}")
    return x.astype(int)


def _probabilities(series, label):
    x = np.asarray(pd.to_numeric(series, errors="raise"), dtype=float)
    _require(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all(), f"Invalid probabilities: {label}")
    return x


def _stem(identifier):
    return re.sub(r"[-_]tr\d+$", "", str(identifier).strip().casefold())


def _site(identifier):
    return re.sub(r"^(?:institute|institution|site)\s*[-_ ]*", "", str(identifier).strip().casefold())


def _wilson(k: int, n: int):
    _require(n > 0 and 0 <= k <= n, "Wilson CI requires 0 <= successes <= positive N")
    z = float(norm.ppf(0.975))
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return float(100 * max(0, center - half)), float(100 * min(1, center + half))


def _specificity_row(frame, group, threshold):
    pred = frame["p_TEP_VOTE"].to_numpy(float) >= threshold
    fp, n = int(pred.sum()), int(len(frame))
    tn = n - fp
    lo, hi = _wilson(tn, n)
    return {
        "group": group, "N": n, "TN": tn, "FP": fp,
        "specificity_pct": float(100 * tn / n), "ci_low_pct": lo, "ci_high_pct": hi,
        "threshold": float(threshold), "ci_method": "Wilson score, two-sided 95%",
        "verified_independent_patient_count": None,
    }


def _metric_row(y, p, threshold, model, rule):
    predicted = p >= threshold
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y, predicted, labels=[0, 1]).ravel()]
    ncase, ncontrol = tp + fn, tn + fp
    sens, spec = tp / ncase, tn / ncontrol
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    auc = float(roc_auc_score(y, p))
    return {
        "variant": model, "threshold_rule": rule, "threshold": float(threshold),
        "N": int(len(y)), "n_cases": ncase, "n_controls": ncontrol,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Acc": float(100 * (tp + tn) / len(y)), "Sens": float(100 * sens),
        "Spec": float(100 * spec), "Prec": float(100 * prec), "F1": float(100 * f1),
        "AUC": 100 * auc, "AUC_pct": 100 * auc, "AUC_fraction": auc,
        "BalAcc": float(50 * (sens + spec)), "FPR": float(100 * (1 - spec)),
        "FNR": float(100 * (1 - sens)), "NPV": float(100 * tn / (tn + fn)) if tn + fn else 0.0,
        "MCC": float(matthews_corrcoef(y, predicted)),
        "AUPRC": float(100 * average_precision_score(y, p)),
    }


def _ordered_groups(y, p):
    order = np.argsort(-np.asarray(p), kind="stable")
    sorted_scores = np.asarray(p)[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(sorted_scores) != 0)]
    return order, starts, np.asarray(y)[order].astype(bool)


def _weighted_statistics(weights, descriptor, ncase, ncontrol):
    """Exact tie-group ROC/AUC from integer bootstrap multiplicities."""
    order, starts, is_positive = descriptor
    w = weights[:, order]
    positive = np.add.reduceat(w * is_positive, starts, axis=1)
    negative = np.add.reduceat(w * ~is_positive, starts, axis=1)
    cumulative_positive = np.cumsum(positive, axis=1)
    cumulative_negative = np.cumsum(negative, axis=1)
    auc = np.sum(positive * (ncontrol - cumulative_negative + 0.5 * negative), axis=1) / (ncase * ncontrol)
    sensitivities = np.empty((len(weights), 2), float)
    for j, specificity in enumerate((0.90, 0.95)):
        accepted = cumulative_negative / ncontrol <= (1 - specificity) + 1e-12
        sensitivities[:, j] = np.max(np.where(accepted, cumulative_positive / ncase, 0.0), axis=1)
    return auc, sensitivities


def _roc_sensitivity(y, p, specificity):
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    return float(tpr[fpr <= 1 - specificity + 1e-12].max())


def _paired_bootstrap(y, predictions, B_auc, B_sens, seed, progress):
    """Share paired stratified index samples; process modest chunks in memory.

    The first B_auc samples provide AUC differences, and all B_sens samples
    provide empirical-ROC sensitivity. Integer multiplicities are equivalent
    to explicitly repeating sampled observations, including all score ties.
    """
    _require(isinstance(B_auc, int) and B_auc > 0 and isinstance(B_sens, int) and B_sens > 0,
             "Bootstrap iteration counts must be positive integers")
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    np_, nn = len(pos), len(neg)
    total = max(B_auc, B_sens)
    descriptors = [_ordered_groups(y, predictions[n]) for n in MODEL_NAMES]
    auc_samples = np.empty((B_auc, len(MODEL_NAMES)))
    sens_samples = np.empty((B_sens, len(MODEL_NAMES), 2))
    ones = np.ones((1, len(y)), dtype=np.int64)
    for mi, name in enumerate(MODEL_NAMES):
        a, s = _weighted_statistics(ones, descriptors[mi], np_, nn)
        _require(np.isclose(a[0], roc_auc_score(y, predictions[name]), atol=1e-12), f"Weighted AUC validation failed: {name}")
        for j, sp in enumerate((0.90, 0.95)):
            _require(np.isclose(s[0, j], _roc_sensitivity(y, predictions[name], sp), atol=1e-12),
                     f"Weighted ROC validation failed: {name}/{sp}")
    rng = np.random.default_rng(seed)
    for start in range(0, total, 256):
        size = min(256, total - start)
        weights = np.empty((size, len(y)), dtype=np.int64)
        first_indices = []
        for b in range(size):
            indices = np.r_[rng.choice(pos, np_), rng.choice(neg, nn)]
            weights[b] = np.bincount(indices, minlength=len(y))
            if start == 0 and b < 3:
                first_indices.append(indices)
        for mi, name in enumerate(MODEL_NAMES):
            a, s = _weighted_statistics(weights, descriptors[mi], np_, nn)
            if start == 0:
                for b, indices in enumerate(first_indices):
                    _require(np.isclose(a[b], roc_auc_score(y[indices], predictions[name][indices]), atol=1e-12),
                             f"Resampled weighted AUC validation failed: {name}")
                    for j, sp in enumerate((0.90, 0.95)):
                        explicit = _roc_sensitivity(y[indices], predictions[name][indices], sp)
                        _require(np.isclose(s[b, j], explicit, atol=1e-12), f"Resampled ROC validation failed: {name}/{sp}")
            count_auc = min(size, max(0, B_auc - start))
            count_sens = min(size, max(0, B_sens - start))
            if count_auc:
                auc_samples[start:start + count_auc, mi] = a[:count_auc]
            if count_sens:
                sens_samples[start:start + count_sens, mi] = s[:count_sens]
        if progress and (start == 0 or start + size == total or (start // 256 + 1) % 10 == 0):
            progress(f"Paired stratified bootstrap: {start + size:,}/{total:,}")
    return auc_samples, sens_samples


def compute_final_statistics(data_root: Path, progress: Callable | None = print,
                             *, auc_boot_B: int = 2000, sensitivity_boot_B: int = 10000,
                             seed: int = 42) -> dict:
    """Calculate final revision tables, reading source artifacts without edits.

    Non-default B values are provided for validation only; production reports
    must use 2,000 AUC and 10,000 fixed-specificity sensitivity resamples.
    """
    root = Path(data_root).resolve()
    inputs, checks, exclusions, flows = [], [], [], []

    def read(relative, columns=None):
        path = root / relative
        _require(path.is_file(), f"Required input not found: {path}")
        inputs.append(path)
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if columns:
            _require(set(columns).issubset(frame.columns), f"{path.name} lacks columns {set(columns) - set(frame.columns)}")
        return frame

    def checked(name, condition, detail):
        _require(condition, f"{name}: {detail}")
        checks.append({"name": name, "passed": True, "detail": str(detail)})

    train = read("audit/sample_manifest_train.csv", ("sample_id", "raw_id", "gsm", "y", "row_in_split"))
    test = read("audit/sample_manifest_test.csv", ("sample_id", "raw_id", "gsm", "y", "row_in_split"))
    for name, manifest in (("train", train), ("test", test)):
        _check_unique(manifest, "sample_id", name)
        _check_unique(manifest, "raw_id", name)
        checked(f"{name}_row_order", sorted(manifest.row_in_split.tolist()) == list(range(len(manifest))), "row_in_split is a complete zero-based permutation")
        manifest.sort_values("row_in_split", inplace=True, ignore_index=True)
        _labels(manifest.y, name)
    checked("primary_manifest_sizes", len(train) == 728 and len(test) == 183, f"train={len(train)}, test={len(test)}")
    checked("primary_sample_ids_disjoint", not set(train.sample_id) & set(test.sample_id), "No identical sample IDs across primary train/test")
    full = pd.concat([train, test], ignore_index=True)
    _check_unique(full, "sample_id", "pooled primary")

    # Primary predictions have no IDs: prove order before attaching labels/IDs.
    primary = read("heldout_predictions.csv", ("y_true", "y_prob", "y_pred"))
    prepared = read("prepared/X_test_best_scaled.csv", ("label",))
    checked("primary_score_lengths", len(primary) == len(test) == len(prepared), "Predictions, test manifest and prepared rows have equal lengths")
    checked("primary_score_id_order", prepared.iloc[:, 0].astype(str).tolist() == test.sample_id.astype(str).tolist(), "Prepared-test index equals sorted test-manifest IDs exactly")
    py = _labels(primary.y_true, "primary predictions")
    pp = _probabilities(primary.y_prob, "primary predictions")
    checked("primary_score_label_order", np.array_equal(py, _labels(test.y, "test manifest")) and np.array_equal(py, _labels(prepared.label, "prepared test")), "All three label vectors agree exactly")
    primary = pd.DataFrame({"sample_id": test.sample_id, "gsm": test.gsm, "y_true": py, "y_prob": pp})

    records = read("revision_v4/symptomatic_control_all_333/all_333_symptomatic_control_predictions.csv",
                   ("sample_id", "raw_id", "clinical_group", "geo_group", "library_role", "in_primary_training", "in_primary_test", "y_true_control", "p_TEP_VOTE", "frozen_threshold", "predicted_NSCLC"))
    _check_unique(records, "sample_id", "clinical333")
    _check_unique(records, "raw_id", "clinical333")
    checked("clinical333_source_count", len(records) == 333, f"Clinical source has {len(records)} records")
    checked("clinical333_all_controls", (_labels(records.y_true_control, "clinical source") == 0).all(), "All clinical disease-control labels equal zero")
    records["p_TEP_VOTE"] = _probabilities(records.p_TEP_VOTE, "clinical source")
    thresholds = pd.to_numeric(records.frozen_threshold, errors="raise").to_numpy(float)
    checked("clinical_frozen_threshold_unique", np.isfinite(thresholds).all() and np.unique(thresholds).size == 1, "One finite frozen threshold for every clinical record")
    clinical_threshold = float(thresholds[0])
    k_path = root / "k_selection_record.json"
    _require(k_path.is_file(), f"Required threshold record missing: {k_path}")
    inputs.append(k_path)
    selected = json.loads(k_path.read_text(encoding="utf-8-sig"))
    checked("clinical_threshold_matches_primary", np.isclose(clinical_threshold, float(selected["threshold"]), atol=1e-14, rtol=0), "Clinical threshold equals primary training threshold")
    checked("primary_predictions_match_frozen_threshold", np.array_equal(_labels(read("heldout_predictions.csv").y_pred, "primary predicted labels"), (pp >= clinical_threshold).astype(int)), "Primary y_pred matches frozen threshold")
    checked("clinical_predictions_match_frozen_threshold", np.array_equal(_labels(records.predicted_NSCLC, "clinical predicted labels"), (records.p_TEP_VOTE.to_numpy() >= clinical_threshold).astype(int)), "Clinical y_pred matches frozen threshold")
    for label, manifest in (("training", train), ("test", test)):
        flag = _bool_series(records[f"in_primary_{label}"], f"in_primary_{label}")
        actual = records.sample_id.isin(set(manifest.sample_id)) | records.raw_id.isin(set(manifest.raw_id))
        checked(f"clinical_{label}_overlap_flags", np.array_equal(flag, actual), "Stored overlap flags equal verified primary IDs/raw IDs")
        records[f"in_primary_{label}"] = flag

    relationships = read("revision_v4/symptomatic_control_all_333/known_library_relationships.csv",
                         ("sample_id", "constituent_sample_id", "merged_raw_id", "constituent_raw_id"))
    checked("clinical_known_library_relationships", set(relationships.sample_id) == set(PH_PARENTS) and set(relationships.constituent_sample_id) == set(SEQ2_IDS), "Both merged parents and their seq2 constituent IDs are documented")
    for _, row in relationships.iterrows():
        parent = records.loc[records.sample_id.eq(row.sample_id)]
        constituent = records.loc[records.sample_id.eq(row.constituent_sample_id)]
        checked(f"library_{row.sample_id}", len(parent) == len(constituent) == 1 and parent.iloc[0].raw_id == row.merged_raw_id and constituent.iloc[0].raw_id == row.constituent_raw_id, "Parent/constituent raw IDs match the source relationship table")
    checked("clinical_seq2_flags", set(records.loc[records.library_role.eq("constituent_seq2"), "sample_id"]) == set(SEQ2_IDS), "Only the two prespecified seq2 constituent records are flagged")
    checked("clinical_primary_overlap_identity", set(records.loc[records.in_primary_test, "sample_id"]) == {CONFLICT_ID} and not records.in_primary_training.any(), "PH024 is the only primary overlap; none overlap training")
    records["group"] = records.clinical_group.astype(str).str.strip().str.casefold().map(GROUP_ALIASES)
    checked("clinical_group_names", records.group.notna().all() and set(records.group) == set(GROUP_ORDER) | {"Former sarcoma"}, "Nine clinical groups mapped explicitly")
    removed_clinical = set(SEQ2_IDS) | {CONFLICT_ID}
    checked("clinical_exclusion_ids_exist", removed_clinical.issubset(set(records.sample_id)), "Three distinct prespecified clinical exclusions exist")
    for sid in sorted(removed_clinical):
        row = records.loc[records.sample_id.eq(sid)].iloc[0]
        exclusions.append({"analysis": "symptomatic_validation", "sample_id": sid, "raw_id": row.raw_id,
                           "reason": "constituent_seq2_replaced_by_merged_parent" if sid in SEQ2_IDS else "primary_test_overlap_and_clinical_GEO_label_conflict"})
    clean = records.loc[~records.sample_id.isin(removed_clinical)].copy()
    symptomatic = clean.loc[clean.group.ne("Former sarcoma")].copy()
    sarcoma = clean.loc[clean.group.eq("Former sarcoma")].copy()
    checked("clinical_final_membership", not clean.in_primary_training.any() and not clean.in_primary_test.any() and not clean.library_role.eq("constituent_seq2").any(), "Clean disease-control records have no primary overlap or known seq2 constituents")
    checked("clinical_final_sizes", len(symptomatic) == 304 and len(sarcoma) == 26 and len(clean) == 330, f"symptomatic={len(symptomatic)}; former sarcoma={len(sarcoma)}; combined={len(clean)}")
    epi = records.loc[records.group.eq("Epilepsy") & records.sample_id.str.contains("EPI-016", case=False)]
    checked("epi016_retained", len(epi) == 2 and set(epi.sample_id).issubset(set(symptomatic.sample_id)), "Both clinically distinct EPI016 records retained")
    group_rows = [_specificity_row(symptomatic.loc[symptomatic.group.eq(g)], g, clinical_threshold) for g in GROUP_ORDER]
    pooled_row = _specificity_row(symptomatic, "All symptomatic groups", clinical_threshold)
    sarcoma_row = _specificity_row(sarcoma, "Former sarcoma", clinical_threshold)
    pah_row = next(row for row in group_rows if row["group"] == "Pulmonary hypertension")
    checked("clinical_group_count_sums", sum(row["N"] for row in group_rows) == pooled_row["N"] and sum(row["TN"] for row in group_rows) == pooled_row["TN"] and sum(row["FP"] for row in group_rows) == pooled_row["FP"], "Eight group counts sum to the pooled counts")
    flows += [
        {"analysis": "symptomatic_validation", "stage": "all_clinical_source_records", "N": len(records), "excluded_at_stage": 0},
        {"analysis": "symptomatic_validation", "stage": "eight_groups_before_exclusions", "N": int(records.group.ne("Former sarcoma").sum()), "excluded_at_stage": len(sarcoma)},
        {"analysis": "symptomatic_validation", "stage": "eight_groups_after_dedup_and_overlap_removal", "N": len(symptomatic), "excluded_at_stage": len(removed_clinical)},
        {"analysis": "former_sarcoma_separate", "stage": "reported_separately", "N": len(sarcoma), "excluded_at_stage": 0},
    ]

    # Pair membership is audited from the preserved primary split.
    pair_rows, cross_ids = [], set()
    stems = full.sample_id.map(_stem)
    for stem in PAIR_STEMS:
        members = full.loc[stems.eq(stem.casefold())]
        checked(f"nsclc_pair_{stem}", len(members) == 2 and (members.y.to_numpy() == 1).all(), "Exactly two NSCLC libraries in the original primary split")
        train_ids = members.loc[members.original_split.eq("train"), "sample_id"].tolist()
        test_ids = members.loc[members.original_split.eq("test"), "sample_id"].tolist()
        cross = bool(train_ids and test_ids)
        if cross:
            cross_ids.update(test_ids)
        for _, member in members.iterrows():
            pair_rows.append({"patient_stem": stem, "sample_id": member.sample_id, "original_split": member.original_split,
                              "row_in_split": int(member.row_in_split), "gsm": str(member.gsm), "cross_split_pair": cross,
                              "remove_from_test_sensitivity": cross and member.original_split == "test"})
    checked("nsclc_cross_split_pairs", cross_ids == EXPECTED_PRIMARY_TEST_EXCLUSIONS, "Three cross-split pairs contribute test libraries TR717/TR919/TR981")

    def primary_row(frame, scenario, removed):
        yy, prob = frame.y_true.to_numpy(int), frame.y_prob.to_numpy(float)
        _require(len(np.unique(yy)) == 2, f"Primary exclusion scenario lacks both classes: {scenario}")
        auc = float(roc_auc_score(yy, prob))
        row = {"scenario": scenario, "N": int(len(frame)), "n_cases": int((yy == 1).sum()), "n_controls": int((yy == 0).sum()),
               "AUC": auc, "AUC_pct": 100 * auc, "removed_N": len(removed), "removed_sample_ids": ";".join(sorted(removed)),
               "model_refit": False, "threshold_refit": False}
        flows.append({"analysis": scenario, "stage": "evaluation_after_exclusion", "N": row["N"], "n_cases": row["n_cases"], "n_controls": row["n_controls"], "excluded_at_stage": len(removed)})
        for sid in sorted(removed):
            member = test.loc[test.sample_id.eq(sid)].iloc[0]
            exclusions.append({"analysis": scenario, "sample_id": sid, "raw_id": member.raw_id, "gsm": member.gsm,
                               "reason": "test_library_of_cross_split_NSCLC_pair" if scenario == "exclude_cross_split" else "clinical_GEO_control_definition_conflict"})
        return row

    baseline = primary_row(primary, "baseline", set())
    cross_result = primary_row(primary.loc[~primary.sample_id.isin(cross_ids)], "exclude_cross_split", cross_ids)
    checked("conflicting_control_test_identity", CONFLICT_ID in set(test.sample_id) and test.loc[test.sample_id.eq(CONFLICT_ID), "gsm"].iloc[0] == "GSM5566106", "PH024/TR1414 is GSM5566106 in the primary test")
    conflict_result = primary_row(primary.loc[~primary.sample_id.eq(CONFLICT_ID)], "exclude_conflicting_control", {CONFLICT_ID})
    checked("primary_exclusion_scenario_sizes", cross_result["N"] == 180 and conflict_result["N"] == 182, "Separate primary sensitivity cohorts retain 180 and 182 records")
    conflict_clinical_p = float(records.loc[records.sample_id.eq(CONFLICT_ID), "p_TEP_VOTE"].iloc[0])
    conflict_primary_p = float(primary.loc[primary.sample_id.eq(CONFLICT_ID), "y_prob"].iloc[0])
    checked("conflicting_control_same_frozen_score", np.isclose(conflict_clinical_p, conflict_primary_p, rtol=0, atol=1e-14), "The same PH024 record has the same clinical and primary frozen score")

    # Site holdout: preserve development membership and every stored threshold.
    site_predictions = read("revision_v4/site_holdout/site_holdout_predictions.csv", ("sample_id", "y_true", *[f"p_{n}" for n in MODEL_NAMES]))
    site_manifest = read("revision_v4/site_holdout/verified_manifest.csv", ("sample_id", "y", "institution"))
    site_metrics_old = read("revision_v4/site_holdout/site_holdout_metrics.csv", ("variant", "threshold_rule", "threshold", "TP", "TN", "FP", "FN", "AUC"))
    _check_unique(site_predictions, "sample_id", "site predictions")
    _check_unique(site_manifest, "sample_id", "site manifest")
    site_members = site_manifest.loc[site_manifest.institution.map(_site).eq("13")]
    development = site_manifest.loc[~site_manifest.institution.map(_site).eq("13")]
    checked("site13_saved_membership", set(site_predictions.sample_id) == set(site_members.sample_id), "Saved evaluation IDs equal the original site13 manifest exactly")
    joined = site_predictions.merge(site_members[["sample_id", "y"]], on="sample_id", how="left", validate="one_to_one", sort=False)
    sy_old = _labels(joined.y_true, "site predictions")
    checked("site13_saved_labels", np.array_equal(sy_old, _labels(joined.y, "site manifest")), "Site prediction labels match the verified manifest")
    old_probs = {n: _probabilities(joined[f"p_{n}"], f"site {n}") for n in MODEL_NAMES}
    checked("site13_original_sizes", len(joined) == 434 and len(development) == 475, f"original site={len(joined)}; development={len(development)}")
    old_thresholds = {}
    for name in MODEL_NAMES:
        for rule in RULES:
            matched = site_metrics_old.loc[site_metrics_old.variant.eq(name) & site_metrics_old.threshold_rule.eq(rule)]
            checked(f"site13_threshold_{name}_{rule}", len(matched) == 1 and np.isfinite(float(matched.iloc[0].threshold)), "Exactly one finite stored threshold for this model/rule")
            threshold = float(matched.iloc[0].threshold)
            old_thresholds[name, rule] = threshold
            reproduced = _metric_row(sy_old, old_probs[name], threshold, name, rule)
            original = matched.iloc[0]
            checked(f"site13_source_metrics_{name}_{rule}", all(reproduced[k] == int(original[k]) for k in ("TP", "TN", "FP", "FN")) and np.isclose(reproduced["AUC"], float(original.AUC), atol=1e-9), "Stored counts and AUC reproduced from source scores and threshold")
    checked("l180_source_membership", SITE_EXCLUSION in set(site_members.sample_id) and "MGH-NSCLC-L180-TR919" in set(development.sample_id), "TR2544 is held out and TR919 remains development")
    filtered = joined.loc[~joined.sample_id.eq(SITE_EXCLUSION)].drop(columns="y").reset_index(drop=True)
    sy = filtered.y_true.to_numpy(int)
    probs = {n: filtered[f"p_{n}"].to_numpy(float) for n in MODEL_NAMES}
    checked("site13_final_sizes", len(filtered) == 433 and int(sy.sum()) == 165 and int((sy == 0).sum()) == 268, "Filtered site13 contains 433=165 NSCLC+268 controls")
    checked("site13_development_unchanged", len(development) == 475 and int(development.y.sum()) == 355 and int((development.y == 0).sum()) == 120 and SITE_EXCLUSION not in set(development.sample_id), "Development is unchanged at 475=355+120; excluded library was not moved there")
    checked("site13_no_remaining_cross_site_stems", not set(filtered.sample_id.map(_stem)) & set(development.sample_id.map(_stem)), "No remaining conservative patient-stem overlap across site evaluation/development")
    checked("site13_conflicting_control_absent", CONFLICT_ID not in set(site_manifest.sample_id), "PH024 is absent from the site analysis")
    exclusions.append({"analysis": "site13_holdout", "sample_id": SITE_EXCLUSION,
                       "gsm": str(site_members.loc[site_members.sample_id.eq(SITE_EXCLUSION), "gsm"].iloc[0]),
                       "reason": "L180_related_library_TR919_in_development"})
    site_rows = [_metric_row(sy, probs[n], old_thresholds[n, rule], n, rule) for n in MODEL_NAMES for rule in RULES]
    flows += [
        {"analysis": "site13_holdout", "stage": "original_evaluation", "N": len(joined), "n_cases": int(sy_old.sum()), "n_controls": int((sy_old == 0).sum()), "excluded_at_stage": 0},
        {"analysis": "site13_holdout", "stage": "evaluation_after_L180_removal", "N": len(filtered), "n_cases": int(sy.sum()), "n_controls": int((sy == 0).sum()), "excluded_at_stage": 1},
        {"analysis": "site13_holdout", "stage": "development_unchanged", "N": len(development), "n_cases": int(development.y.sum()), "n_controls": int((development.y == 0).sum()), "excluded_at_stage": 0},
    ]

    if progress:
        progress("Computing paired AUC and fixed-specificity sensitivity intervals from frozen site13 scores...")
    boot_auc, boot_sens = _paired_bootstrap(sy, probs, auc_boot_B, sensitivity_boot_B, seed, progress)
    delta_rows, roc_rows = [], []
    point_auc = {n: float(roc_auc_score(sy, probs[n])) for n in MODEL_NAMES}
    for mi, name in enumerate(MODEL_NAMES[1:], 1):
        delta = point_auc["TEP-VOTE"] - point_auc[name]
        lo, hi = np.percentile(boot_auc[:, 0] - boot_auc[:, mi], [2.5, 97.5])
        delta_rows.append({"comparator": name, "N": len(filtered), "n_cases": int(sy.sum()), "n_controls": int((sy == 0).sum()),
                           "delta_auc": float(delta), "ci_low": float(lo), "ci_high": float(hi),
                           "delta_pp": float(100 * delta), "ci_low_pp": float(100 * lo), "ci_high_pp": float(100 * hi),
                           "B": int(auc_boot_B), "seed": int(seed), "method": "paired stratified percentile bootstrap", "multiplicity_adjusted": False})
    for mi, name in enumerate(MODEL_NAMES):
        for j, specificity in enumerate((0.90, 0.95)):
            point = _roc_sensitivity(sy, probs[name], specificity)
            lo, hi = np.percentile(boot_sens[:, mi, j], [2.5, 97.5])
            diff = _roc_sensitivity(sy, probs["TEP-VOTE"], specificity) - point
            dlo, dhi = np.percentile(boot_sens[:, 0, j] - boot_sens[:, mi, j], [2.5, 97.5])
            roc_rows.append({"model": name, "specificity_target": specificity, "N": len(filtered),
                             "sensitivity_pct": float(100 * point), "ci_low_pct": float(100 * lo), "ci_high_pct": float(100 * hi),
                             "delta_pp": float(100 * diff), "delta_ci_low_pp": float(100 * dlo), "delta_ci_high_pp": float(100 * dhi),
                             "difference_ci_contains_zero": bool(dlo <= 0 <= dhi), "B": int(sensitivity_boot_B), "seed": int(seed),
                             "method": "paired stratified percentile bootstrap", "roc_convention": "maximum empirical TPR at FPR <= 1-specificity"})
    checks.append({"name": "weighted_bootstrap_validation", "passed": True, "detail": "Weighted tie-group AUC/ROC match scikit-learn on source data and first three paired resamples for all four models"})
    site_model_values = {n: {"AUC_pct": 100 * point_auc[n], **{rule: next(row for row in site_rows if row["variant"] == n and row["threshold_rule"] == rule) for rule in RULES}} for n in MODEL_NAMES}
    primary_values = {"baseline": baseline, "exclude_cross_split": cross_result, "exclude_conflicting_control": conflict_result}
    tables = {
        "cohort_flow": pd.DataFrame(flows), "sample_exclusions": pd.DataFrame(exclusions),
        "nsclc_library_pairs": pd.DataFrame(pair_rows),
        "symptomatic_specificity_wilson": pd.DataFrame(group_rows + [pooled_row, sarcoma_row]),
        "site13_predictions_filtered": filtered, "site13_metrics": pd.DataFrame(site_rows),
        "site13_auc_differences": pd.DataFrame(delta_rows), "site13_fixed_specificity": pd.DataFrame(roc_rows),
        "primary_test_exclusion_auc": pd.DataFrame([baseline, cross_result, conflict_result]),
    }
    values = {
        "symptomatic": pooled_row, "pah": pah_row, "former_sarcoma": sarcoma_row, "symptomatic_groups": group_rows,
        "clinical_frozen_threshold": clinical_threshold, "clinical_source_N": len(records),
        "clinical_removed_sample_ids": sorted(removed_clinical), "clinical_retained_merged_parents": list(PH_PARENTS),
        "nsclc_pair_count": len(PAIR_STEMS), "nsclc_cross_split_pair_count": len(cross_ids),
        "nsclc_test_excluded_ids": sorted(cross_ids), "primary": primary_values,
        "site13": {"N": len(filtered), "n_cases": int(sy.sum()), "n_controls": int((sy == 0).sum()),
                   "development_N": len(development), "development_cases": int(development.y.sum()),
                   "development_controls": int((development.y == 0).sum()), "removed_sample_id": SITE_EXCLUSION,
                   "models": site_model_values, "auc_differences": {row["comparator"]: row for row in delta_rows},
                   "fixed_specificity": roc_rows,
                   "all_fixed_specificity_difference_cis_include_zero": all(row["difference_ci_contains_zero"] for row in roc_rows if row["model"] != "TEP-VOTE")},
        "bootstrap": {"auc_B": auc_boot_B, "sensitivity_B": sensitivity_boot_B, "seed": seed,
                      "pairing": "shared resampled indices across all four models", "stratified_by": "y_true",
                      "ci_method": "percentile", "ci_percentiles": [2.5, 97.5],
                      "roc_sensitivity_convention": "maximum empirical TPR with FPR <= 1-specificity"},
    }
    return {"tables": tables, "values": values, "checks": checks, "input_paths": list(dict.fromkeys(inputs))}
