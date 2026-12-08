# TEP-VOTE dat ver 4 add-on: frozen symptomatic-control extraction and scoring
# Paste into a new notebook cell AFTER run_dat_ver4() has completed successfully
# in this same live kernel. This does not refit preprocessing, models, or threshold.

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import beta as _sym_beta


def _sym_cp_interval(successes, total, alpha=0.05):
    """Two-sided exact Clopper-Pearson interval, returned as percentages."""
    successes, total = int(successes), int(total)
    if total <= 0:
        return (np.nan, np.nan)
    lo = 0.0 if successes == 0 else float(_sym_beta.ppf(alpha / 2, successes, total - successes + 1))
    hi = 1.0 if successes == total else float(_sym_beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return 100.0 * lo, 100.0 * hi


def _sym_specificity_row(y_true, y_prob, threshold, group_type, group_name):
    """Summarize controls only; positive calls are false positives."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) != len(y_prob) or not np.isin(y_true, [0]).all():
        raise ValueError("Symptomatic-control specificity requires aligned all-control labels (y=0).")
    predicted_positive = y_prob >= float(threshold)
    fp = int(predicted_positive.sum())
    tn = int((~predicted_positive).sum())
    n = fp + tn
    spec_lo, spec_hi = _sym_cp_interval(tn, n)
    fpr_lo, fpr_hi = 100.0 - spec_hi, 100.0 - spec_lo
    return {
        "group_type": group_type,
        "group": str(group_name),
        "n_controls": n,
        "TN": tn,
        "FP": fp,
        "specificity_%": 100.0 * tn / n if n else np.nan,
        "specificity_95CI_lo_%": spec_lo,
        "specificity_95CI_hi_%": spec_hi,
        "false_positive_rate_%": 100.0 * fp / n if n else np.nan,
        "false_positive_rate_95CI_lo_%": fpr_lo,
        "false_positive_rate_95CI_hi_%": fpr_hi,
        "frozen_threshold": float(threshold),
    }


def run_symptomatic_frozen_validation_v4(output_dir=None):
    """Extract eligible raw symptomatic controls and score them with the frozen v4 model."""
    required_globals = ["DATA_V4", "PRIMARY_BUNDLE", "CFG", "MODEL_NAMES", "WEIGHTS", "soft_vote", "apply_vst"]
    missing_globals = [name for name in required_globals if name not in globals()]
    if missing_globals:
        raise RuntimeError(
            "Run the full run_dat_ver4() driver successfully in this kernel first; "
            f"missing: {missing_globals}"
        )

    data = DATA_V4
    bundle = PRIMARY_BUNDLE
    raw_counts = data.get("raw_counts")
    manifest = data.get("raw_manifest")
    if raw_counts is None or manifest is None or not isinstance(manifest, pd.DataFrame):
        raise RuntimeError("DATA_V4 is missing its verified raw counts or raw sample manifest.")
    if not isinstance(raw_counts, pd.DataFrame) or not raw_counts.index.is_unique:
        raise ValueError("Raw counts must be a DataFrame with unique raw sample IDs as its index.")
    if "eligible_symptomatic" not in manifest or "clinical_type" not in manifest:
        raise ValueError("The verified raw manifest lacks symptomatic-control eligibility fields.")

    models = bundle.get("models")
    rep = bundle.get("rep")
    model_names = list(MODEL_NAMES)
    if not isinstance(models, dict) or rep is None:
        raise RuntimeError("PRIMARY_BUNDLE lacks the completed fitted models or primary representation.")
    if any(name not in models for name in model_names):
        raise RuntimeError("PRIMARY_BUNDLE does not contain every frozen model in MODEL_NAMES.")
    if len(model_names) != len(WEIGHTS) or not np.isfinite(np.asarray(WEIGHTS, dtype=float)).all():
        raise ValueError("Frozen ensemble model names and weights are invalid or misaligned.")
    if "norm" not in rep or "genes" not in rep or "scaler" not in rep:
        raise RuntimeError("PRIMARY_BUNDLE representation lacks the frozen norm, genes, or scaler.")
    k = int(bundle.get("k", 0))
    genes = list(rep["genes"])
    if k < 1 or k > len(genes):
        raise ValueError(f"Invalid frozen feature count k={k} for {len(genes)} ranked genes.")
    feature_names = list(bundle.get("feature_names", genes[:k]))
    if feature_names != genes[:k]:
        raise ValueError("Frozen feature names do not match the first k ranked primary genes.")
    rules = bundle.get("threshold_rules", {}).get("TEP-VOTE", {})
    if "youden" not in rules:
        raise RuntimeError("No frozen primary Youden threshold in PRIMARY_BUNDLE; refusing to invent a threshold.")
    threshold = float(rules["youden"])
    if not np.isfinite(threshold):
        raise ValueError("Frozen primary threshold is not finite.")

    out = Path(output_dir or Path(CFG.out_dir) / "revision_v4" / "symptomatic_frozen")
    out.mkdir(parents=True, exist_ok=True)

    # Include every source-manifest symptomatic row in the flow audit. Rows with
    # conflicting clinical/GEO annotations were already marked ineligible by v4.
    m = manifest.reset_index(drop=True).copy()
    clinical_symptomatic = m["clinical_type"].astype(str).eq("symptomatic_non_cancer")
    candidates = m.loc[clinical_symptomatic].copy()
    if candidates.empty:
        raise RuntimeError("No symptomatic non-cancer rows were found in the verified source manifest.")
    candidates["addon_exclusion_reason"] = ""
    eligible = candidates["eligible_symptomatic"].fillna(False).astype(bool)
    candidates.loc[~eligible, "addon_exclusion_reason"] = "not_eligible_in_v4_source_audit"
    eligible_rows = candidates.loc[eligible].copy()

    if "raw_id" not in candidates or "sample_id" not in candidates or "patient_id" not in candidates:
        raise ValueError("Symptomatic manifest rows require raw_id, sample_id, and patient_id for provenance checks.")
    raw_ids = eligible_rows["raw_id"].astype(str)
    missing_raw = sorted(set(raw_ids) - set(raw_counts.index.astype(str)))
    if missing_raw:
        raise ValueError(f"Eligible symptomatic raw IDs are missing from DATA_V4 raw counts: {missing_raw[:10]}")
    if raw_ids.duplicated().any():
        raise ValueError("Eligible symptomatic rows contain duplicate raw IDs.")

    # Do not reuse any canonical sample or possible patient stem from the primary
    # train/test cohort. patient_id is a conservative inferred stem, not a verified ID.
    primary_parts = [data.get("manifest_train"), data.get("manifest_test")]
    primary_frames = [x.reset_index(drop=True) for x in primary_parts if isinstance(x, pd.DataFrame)]
    if len(primary_frames) != 2:
        raise RuntimeError("DATA_V4 must contain both verified primary partition manifests.")
    primary = pd.concat(primary_frames, ignore_index=True)
    primary_sample_ids = set(primary["sample_id"].dropna().astype(str).str.casefold())
    primary_stems = set(primary["patient_id"].dropna().astype(str).str.strip().str.casefold())
    eligible_rows["_sample_key"] = eligible_rows["sample_id"].astype(str).str.casefold()
    eligible_rows["_patient_key"] = eligible_rows["patient_id"].astype(str).str.strip().str.casefold()
    hit_primary_id = eligible_rows["_sample_key"].isin(primary_sample_ids)
    hit_primary_stem = eligible_rows["_patient_key"].isin(primary_stems)
    candidates.loc[eligible_rows.index[hit_primary_id], "addon_exclusion_reason"] = "sample_id_overlaps_primary_split"
    candidates.loc[eligible_rows.index[hit_primary_stem], "addon_exclusion_reason"] = "possible_patient_stem_overlaps_primary_split"
    excluded_primary = hit_primary_id | hit_primary_stem
    remaining = eligible_rows.loc[~excluded_primary].copy()

    # Two symptomatic rows share the same inferred stem in this source. Exclude all
    # rows with a repeated stem rather than count presumed repeat samples as independent.
    repeated_stem = remaining["patient_id"].astype(str).str.strip().str.casefold().duplicated(keep=False)
    repeat_indices = remaining.index[repeated_stem]
    candidates.loc[repeat_indices, "addon_exclusion_reason"] = "repeated_inferred_patient_stem_excluded_conservatively"
    remaining = remaining.loc[~repeated_stem].copy()

    # Exact all-gene count-profile duplicates are screened within the candidates and
    # against primary samples. Hashes only identify possible matches; full equality
    # confirms a duplicate before excluding it.
    raw_by_id = raw_counts.copy()
    raw_by_id.index = raw_by_id.index.astype(str)
    candidate_counts = raw_by_id.loc[remaining["raw_id"].astype(str)]
    dup_candidate = candidate_counts.duplicated(keep=False)
    dup_indices = remaining.index[dup_candidate.to_numpy()]
    candidates.loc[dup_indices, "addon_exclusion_reason"] = "duplicate_full_count_profile_excluded"
    remaining = remaining.loc[~dup_candidate.to_numpy()].copy()

    primary_raw_ids = set(primary.get("raw_id", pd.Series(dtype=str)).dropna().astype(str))
    primary_raw_ids &= set(raw_by_id.index)
    if primary_raw_ids and len(remaining):
        primary_counts = raw_by_id.loc[sorted(primary_raw_ids)]
        primary_hashes = {}
        for pid, row in primary_counts.iterrows():
            h = hashlib.sha256(np.ascontiguousarray(row.to_numpy(dtype=np.int64)).view(np.uint8)).digest()
            primary_hashes.setdefault(h, []).append(row.to_numpy(dtype=np.int64))
        candidate_counts = raw_by_id.loc[remaining["raw_id"].astype(str)]
        candidate_hashes = []
        for _, row in candidate_counts.iterrows():
            candidate_hashes.append(hashlib.sha256(np.ascontiguousarray(row.to_numpy(dtype=np.int64)).view(np.uint8)).digest())
        primary_profile_hits = []
        for index, h in zip(remaining.index, candidate_hashes):
            row = raw_by_id.loc[str(remaining.loc[index, "raw_id"])].to_numpy(dtype=np.int64)
            same = h in primary_hashes and any(np.array_equal(row, prior) for prior in primary_hashes[h])
            primary_profile_hits.append(bool(same))
            if same:
                candidates.loc[index, "addon_exclusion_reason"] = "exact_full_count_profile_overlaps_primary_split"
        remaining = remaining.loc[~np.asarray(primary_profile_hits, dtype=bool)].copy()

    scored = remaining.drop(columns=[c for c in ("_sample_key", "_patient_key") if c in remaining]).copy().reset_index(drop=True)
    if scored.empty:
        raise RuntimeError("All symptomatic candidates were excluded by the source/identity checks; inspect the audit CSV.")

    # Map raw Ensembl columns to the exact model columns used by the frozen v4
    # representation, including any display-name renaming already applied in main().
    raw_to_model = data.get("raw_to_model_columns", {})
    renames = data.get("model_column_renames", {})
    if not raw_to_model:
        raise RuntimeError("DATA_V4 lacks the verified raw-to-model gene-column mapping.")
    mapped_cols = {}
    for raw_gene, model_gene in raw_to_model.items():
        final_name = renames.get(model_gene, model_gene)
        if raw_gene in raw_by_id.columns:
            if final_name in mapped_cols.values():
                raise ValueError(f"Non-unique raw-to-model mapping after renaming: {final_name}")
            mapped_cols[raw_gene] = final_name
    norm_cols = list(rep["norm"].get("cols", []))
    missing_norm = sorted(set(norm_cols) - set(mapped_cols.values()))
    if missing_norm:
        raise ValueError(f"Verified mapping does not cover {len(missing_norm)} frozen normalization columns; examples: {missing_norm[:10]}")
    selected_raw = raw_by_id.loc[scored["raw_id"].astype(str)]
    mapped = pd.DataFrame(
        {model: selected_raw[raw_gene].to_numpy() for raw_gene, model in mapped_cols.items()},
        index=selected_raw.index,
    )
    if not mapped.columns.is_unique:
        raise ValueError("Mapped symptomatic count matrix has duplicate model columns.")
    missing_genes = sorted(set(norm_cols) - set(mapped.columns))
    if missing_genes:
        raise ValueError(f"Symptomatic counts are missing frozen normalization genes: {missing_genes[:10]}")

    # Apply the already-fitted primary training normalization, VST trend, scaler,
    # gene ranking, and k. Transform the full ranked panel before truncating because
    # the frozen scaler was fitted on all ranked genes.
    vst = apply_vst(mapped, rep["norm"])
    if not set(genes).issubset(vst.columns):
        raise ValueError("Frozen ranked genes are not all present after applying the stored VST parameters.")
    scaled_all = rep["scaler"].transform(vst.loc[:, genes].to_numpy(dtype=float))
    X_symptomatic = scaled_all[:, :k]
    if X_symptomatic.shape[1] != k or not np.isfinite(X_symptomatic).all():
        raise ValueError("Frozen symptomatic feature matrix has an unexpected width or nonfinite values.")

    per_model = {}
    for name in model_names:
        per_model[name] = np.asarray(models[name].predict_proba(X_symptomatic)[:, 1], dtype=float)
        if len(per_model[name]) != len(scored) or not np.isfinite(per_model[name]).all():
            raise ValueError(f"Frozen model {name} returned invalid symptomatic probabilities.")
    p_vote = np.asarray(soft_vote([per_model[name] for name in model_names], WEIGHTS), dtype=float)
    if len(p_vote) != len(scored) or not np.isfinite(p_vote).all() or ((p_vote < 0) | (p_vote > 1)).any():
        raise ValueError("Frozen TEP-VOTE probabilities are invalid.")

    y_controls = np.zeros(len(scored), dtype=int)
    pred_pos = p_vote >= threshold
    prediction_table = scored[[c for c in ["raw_id", "sample_id", "clinical_group", "institution", "gsm", "stage"] if c in scored]].copy()
    prediction_table["y_true_control"] = 0
    prediction_table["p_TEP_VOTE"] = p_vote
    prediction_table["frozen_threshold"] = threshold
    prediction_table["predicted_NSCLC"] = pred_pos.astype(int)
    prediction_table["false_positive"] = pred_pos.astype(int)
    prediction_table.to_csv(out / "symptomatic_frozen_predictions.csv", index=False)

    # Preserve the extracted raw counts for scored samples and a full inclusion/exclusion audit.
    selected_counts = selected_raw.copy()
    selected_counts.index.name = "raw_id"
    selected_counts.to_csv(out / "symptomatic_controls_counts_scored.csv")
    candidates.to_csv(out / "symptomatic_extraction_audit.csv", index=False)
    flow = {
        "analysis": "frozen symptomatic non-cancer control scoring",
        "primary_model_refit": False,
        "preprocessing_refit": False,
        "threshold_refit": False,
        "threshold_source": "PRIMARY_BUNDLE TEP-VOTE Youden threshold selected using primary training data",
        "threshold": threshold,
        "n_symptomatic_in_verified_raw_manifest": int(len(candidates)),
        "n_source_eligible_before_overlap_checks": int(eligible.sum()),
        "n_excluded_source_conflict_or_ineligible": int((~eligible).sum()),
        "n_excluded_primary_sample_or_stem_overlap": int(excluded_primary.sum()),
        "n_excluded_repeated_inferred_stems": int(len(repeat_indices)),
        "n_excluded_exact_count_duplicates": int(len(dup_indices)),
        "n_scored": int(len(scored)),
        "inferred_patient_stems_are_not_verified_patient_ids": True,
        "interpretation": "Additional frozen same-source control evaluation; not independent external clinical validation.",
        "outputs": [
            "symptomatic_extraction_audit.csv",
            "symptomatic_controls_counts_scored.csv",
            "symptomatic_frozen_predictions.csv",
            "symptomatic_frozen_specificity_overall.csv",
            "symptomatic_frozen_specificity_by_group.csv",
            "symptomatic_frozen_specificity_by_institution.csv",
            "symptomatic_frozen_summary.json",
        ],
    }
    summary = _sym_specificity_row(y_controls, p_vote, threshold, "overall", "all scored symptomatic controls")
    overall = pd.DataFrame([summary])
    by_group = pd.DataFrame([
        _sym_specificity_row(np.zeros(len(ix), dtype=int), p_vote[ix.to_numpy()], threshold, "clinical_group", group)
        for group, ix in scored.groupby("clinical_group", dropna=False).groups.items()
    ])
    by_institution = pd.DataFrame([
        _sym_specificity_row(np.zeros(len(ix), dtype=int), p_vote[ix.to_numpy()], threshold, "institution", group)
        for group, ix in scored.groupby("institution", dropna=False).groups.items()
    ])
    overall.to_csv(out / "symptomatic_frozen_specificity_overall.csv", index=False)
    by_group.to_csv(out / "symptomatic_frozen_specificity_by_group.csv", index=False)
    by_institution.to_csv(out / "symptomatic_frozen_specificity_by_institution.csv", index=False)
    flow["overall_result"] = summary
    (out / "symptomatic_frozen_summary.json").write_text(json.dumps(flow, indent=2, default=str), encoding="utf-8")

    print("Frozen symptomatic-control scoring complete.")
    print(f"Scored {len(scored)} controls; frozen threshold={threshold:.6g}.")
    print(f"Specificity={summary['specificity_%']:.2f}% "
          f"(exact 95% CI {summary['specificity_95CI_lo_%']:.2f}–{summary['specificity_95CI_hi_%']:.2f}); "
          f"FPR={summary['false_positive_rate_%']:.2f}% "
          f"(exact 95% CI {summary['false_positive_rate_95CI_lo_%']:.2f}–{summary['false_positive_rate_95CI_hi_%']:.2f}).")
    print("Saved extraction audit, raw counts, predictions, and specificity tables to:", out)
    return {
        "flow": flow,
        "overall": overall,
        "by_group": by_group,
        "by_institution": by_institution,
        "predictions": prediction_table,
        "output_dir": str(out),
    }


# Explicitly run this cell only after run_dat_ver4() has completed successfully.
symptomatic_results_v4 = run_symptomatic_frozen_validation_v4()
