"""Verify existing nested-CV artifacts without fitting any model.

Only trusted, project-generated pickle caches are read.  This module never
executes notebook cells, loads fitted learners, or modifies input artifacts.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _digest(value):
    return hashlib.sha256(
        json.dumps(_plain(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _source_block(source, function_name):
    match = re.search(
        rf"(?ms)^def {re.escape(function_name)}\([^\n]*.*?(?=^def |^class |\Z)",
        source,
    )
    return match.group(0) if match else ""


def audit_nested_results(data_root: Path, notebook_path: Path) -> dict:
    """Check cache/report consistency and recorded fold isolation for all seeds.

    Gene-count exports currently cover the base seed only.  For repeat folds,
    the available gene count is identifiable from selected/effective counts
    only when the selection was capped.  Unknown counts remain null rather
    than being fabricated or loading large preprocessing/model pickles.
    """
    root, notebook_path = Path(data_root), Path(notebook_path)
    checks, inputs = [], []

    def require(condition, name, detail):
        if not bool(condition):
            raise ValueError(f"Nested-CV audit failed [{name}]: {detail}")
        checks.append({"name": f"nested.{name}", "passed": True, "detail": str(detail)})

    def path(relative):
        result = root / relative
        if not result.is_file():
            raise FileNotFoundError(f"Nested-CV input missing: {result}")
        inputs.append(result)
        return result

    manifest = pd.read_csv(path("audit/sample_manifest_train.csv"))
    required = {"sample_id", "row_in_split", "y"}
    require(required.issubset(manifest.columns), "manifest_columns", str(required))
    manifest = manifest.sort_values("row_in_split").reset_index(drop=True)
    ids = manifest.sample_id.astype(str).tolist()
    labels = pd.to_numeric(manifest.y, errors="raise").to_numpy(int)
    n = len(ids)
    require(n == 728 and len(set(ids)) == n, "training_ids", "728 unique training sample IDs")
    require(np.array_equal(manifest.row_in_split.to_numpy(), np.arange(n)),
            "training_order", "row_in_split is contiguous and zero based")
    require(set(np.unique(labels)) == {0, 1}, "labels", "binary training labels")
    prepared_path = path("prepared/X_train_best_scaled.csv")
    header = pd.read_csv(prepared_path, nrows=0).columns.tolist()
    require("label" in header, "prepared_label_column", "prepared training labels present")
    prepared = pd.read_csv(prepared_path, usecols=[header[0], "label"])
    require(prepared.iloc[:, 0].astype(str).tolist() == ids,
            "prepared_ids", "prepared training index exactly matches manifest order")
    require(np.array_equal(pd.to_numeric(prepared.label).to_numpy(int), labels),
            "prepared_labels", "prepared training labels match manifest")
    id_index = {sample_id: i for i, sample_id in enumerate(ids)}
    id_set = set(ids)

    genes = pd.read_csv(path("deg_genes_per_fold.csv"))
    require({"seed", "fold", "n_after_var_filter"}.issubset(genes.columns),
            "gene_columns", "seed/fold/retained count available")
    require(not genes.duplicated(["seed", "fold"]).any(),
            "gene_keys", "one gene-count export per available seed/fold")
    gene_counts = {(int(r.seed), int(r.fold)): int(r.n_after_var_filter)
                   for r in genes.itertuples()}
    base_choices = pd.read_csv(path("nested_k_choices.csv"))
    repeat_choices = pd.read_csv(path("report_ver_4/nested_k_choices_repeat_seeds.csv"))
    fold_report = pd.read_csv(path("report_ver_4/table_cv_per_fold.csv"))
    seed_report = pd.read_csv(path("report_ver_4/table_repeated_nested_cv_per_seed.csv"))
    saved_json = json.loads(path("report_ver_4/nested_threshold_audit.json").read_text(encoding="utf-8"))

    k_rows, auc_rows, cache_records = [], [], []
    expected_names = ["SVM", "XGB", "LGBM", "LR", "RF", "ET", "CB", "GB", "MLP"]
    expected_format = "dat_ver_4_nested_thresholds_v1"
    fingerprints = set()

    for seed, suffix in [(42, ""), (1, "_s1"), (2, "_s2")]:
        cache_path = path(f"nested_k_cache_v4{suffix}.pkl")
        with cache_path.open("rb") as stream:
            cache = pickle.load(stream)
        require(isinstance(cache, dict) and {"key", "oof", "chosen", "thresholds", "audit"}.issubset(cache),
                f"cache_{seed}_structure", "versioned cache with OOF/chosen/thresholds/audit")
        key, audit = cache["key"], cache["audit"]
        require(key.get("format") == expected_format,
                f"cache_{seed}_format", expected_format)
        require(int(key.get("config", {}).get("seed", -1)) == seed,
                f"cache_{seed}_seed", f"cache config seed={seed}")
        require(key.get("inner_full") is True and int(key.get("inner_splits", -1)) == 3,
                f"cache_{seed}_inner_config", "three inner splits with inner_full=True")
        require(audit.get("format") == "dat_ver_4_threshold_audit_v1",
                f"cache_{seed}_audit_format", "threshold audit v1")
        require(_digest(audit.get("key")) == _digest(key),
                f"cache_{seed}_audit_key", "audit and cache key agree")
        require(audit.get("data_fingerprint") == key.get("data"),
                f"cache_{seed}_fingerprint", "audit/cache data fingerprints agree")
        fingerprints.add(str(key.get("data")))
        if seed == 42:
            require(_digest(saved_json) == _digest(audit),
                    "base_json_cache", "saved JSON threshold audit exactly matches cache")

        names = list(audit.get("ensemble_model_names", []))
        weights = np.asarray(audit.get("weights", []), dtype=float)
        require(names == expected_names and list(key.get("model_names", [])) == names,
                f"cache_{seed}_ensemble", "nine published constituents, excluding LDA/ANN")
        require(weights.shape == (9,) and np.isfinite(weights).all() and (weights >= 0).all() and weights.sum() > 0,
                f"cache_{seed}_weights", "finite nonnegative nine-model ensemble weights")
        require(np.array_equal(weights, np.asarray(key.get("weights"), float)),
                f"cache_{seed}_weights_key", "audit weights equal cache-key weights")
        probabilities = []
        for name in names:
            require(name in cache["oof"], f"cache_{seed}_score_{name}", "required OOF scores present")
            score = np.asarray(cache["oof"][name], dtype=float)
            require(score.shape == (n,) and np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(),
                    f"cache_{seed}_score_range_{name}", "728 finite probabilities in [0,1]")
            probabilities.append(score)
        vote = np.average(np.vstack(probabilities), axis=0, weights=weights)
        pooled_auc = float(100 * roc_auc_score(labels, vote))

        chosen = cache["chosen"].copy().sort_values("fold").reset_index(drop=True)
        require(chosen.fold.tolist() == [1, 2, 3, 4, 5],
                f"cache_{seed}_chosen_folds", "five unique selected-k rows")
        exported = base_choices if seed == 42 else repeat_choices.loc[repeat_choices.seed == seed]
        exported = exported.sort_values("fold").reset_index(drop=True)
        require(len(exported) == 5, f"cache_{seed}_chosen_export_rows", "five CSV rows for this seed")
        for column in ["fold", "k_selected", "k_effective"]:
            require(np.array_equal(chosen[column].to_numpy(int), exported[column].to_numpy(int)),
                    f"cache_{seed}_chosen_{column}", f"cache and exported CSV agree on {column}")
        require(np.allclose(chosen.inner_auc.to_numpy(float), exported.inner_auc.to_numpy(float), atol=1e-12, rtol=0),
                f"cache_{seed}_inner_auc", "cache/export selected inner AUC values agree")

        outer_audits = sorted(audit.get("folds", []), key=lambda item: int(item["outer_fold"]))
        require([int(item["outer_fold"]) for item in outer_audits] == [1, 2, 3, 4, 5],
                f"cache_{seed}_outer_audit", "five complete outer fold audit records")
        validation_ids, fold_aucs = [], []
        for entry in outer_audits:
            fold = int(entry["outer_fold"])
            train_ids = list(map(str, entry.get("outer_train_row_ids", [])))
            val_ids = list(map(str, entry.get("outer_validation_row_ids", [])))
            train_set, val_set = set(train_ids), set(val_ids)
            prefix = f"seed{seed}_fold{fold}"
            require(len(train_set) == len(train_ids) and len(val_set) == len(val_ids) and
                    not train_set.intersection(val_set) and train_set.union(val_set) == id_set,
                    f"{prefix}_outer_isolation", "disjoint outer train/validation exhaust training cohort")
            require(list(map(str, entry.get("sample_ids", []))) == train_ids,
                    f"{prefix}_calibration_ids", "inner calibration ID order equals outer-training order")
            outer_n = len(train_ids)
            require(int(entry.get("n_inner_oof", -1)) == outer_n,
                    f"{prefix}_inner_n", "one inner OOF calibration score per outer-training sample")
            splits = entry.get("inner_splits", [])
            require(len(splits) == 3, f"{prefix}_inner_splits", "three recorded inner partitions")
            inner_validation = []
            for j, split in enumerate(splits, 1):
                tr = [int(x) for x in split.get("train_indices", [])]
                va = [int(x) for x in split.get("validation_indices", [])]
                tr_set, va_set = set(tr), set(va)
                require(len(tr_set) == len(tr) and len(va_set) == len(va) and
                        not tr_set.intersection(va_set) and tr_set.union(va_set) == set(range(outer_n)),
                        f"{prefix}_inner{j}_isolation", "inner train/validation disjoint, confined to outer train")
                inner_validation.extend(va)
            require(Counter(inner_validation) == Counter(range(outer_n)),
                    f"{prefix}_inner_coverage", "every outer-training row is inner validation exactly once")
            fit_records = entry.get("fit_records", [])
            fit_keys = [(int(rec["inner_fold"]), str(rec["model"])) for rec in fit_records]
            audit_models = list(audit.get("model_names", []))
            require(len(fit_keys) == len(set(fit_keys)) and
                    set(fit_keys) == {(j, name) for j in range(1, 4) for name in audit_models},
                    f"{prefix}_fit_record_coverage", "each fitted threshold model has three unique inner fit records")
            for rec in fit_records:
                split = splits[int(rec["inner_fold"]) - 1]
                require(rec.get("train_indices") == split["train_indices"] and
                        rec.get("validation_indices") == split["validation_indices"],
                        f"{prefix}_{rec['model']}_fit{rec['inner_fold']}", "calibration fit uses recorded inner-only indices")

            selection = chosen.loc[chosen.fold == fold].iloc[0]
            nominal, effective = int(selection.k_selected), int(selection.k_effective)
            require(int(entry.get("k_nominal", -1)) == nominal and
                    int(entry.get("k_effective_outer", -1)) == effective,
                    f"{prefix}_k_audit", "selected/effective k agree between audit and cache table")
            require(effective > 0 and effective <= nominal,
                    f"{prefix}_k_valid", "effective k is positive and does not exceed nominal k")
            available = gene_counts.get((seed, fold))
            if available is not None:
                require(effective == min(nominal, available),
                        f"{prefix}_gene_cap", "effective k=min(selected k, exported retained genes)")
                available_source = "deg_genes_per_fold.csv"
            elif effective < nominal:
                available, available_source = effective, "inferred_exactly_from_capped_selection"
            else:
                available_source = "not_exported_for_repeat_seed; at_least_k_effective"
            val_pos = np.array([id_index[x] for x in val_ids], dtype=int)
            fold_auc = float(100 * roc_auc_score(labels[val_pos], vote[val_pos]))
            fold_aucs.append(fold_auc)
            for name, vector in cache["thresholds"].items():
                vector = np.asarray(vector, dtype=float)
                threshold = float(entry["rules"][name]["youden"])
                require(vector.shape == (n,) and np.isfinite(vector).all() and
                        np.allclose(vector[val_pos], threshold, atol=1e-14, rtol=0),
                        f"{prefix}_{name}_threshold", "outer-validation threshold is the recorded inner-OOF threshold")
            validation_ids.extend(val_ids)
            k_rows.append({"seed": seed, "fold": fold, "retained_genes": available,
                           "retained_genes_source": available_source,
                           "retained_genes_lower_bound": effective,
                           "k_nominal": nominal, "k_effective": effective,
                           "capped": effective < nominal,
                           "inner_auc_pct": 100 * float(selection.inner_auc),
                           "outer_validation_n": len(val_ids), "outer_auc_pct": fold_auc})

        require(Counter(validation_ids) == Counter(ids),
                f"cache_{seed}_outer_coverage", "all 728 training samples are outer validation exactly once")
        comparison = seed_report.loc[seed_report.seed == seed]
        require(len(comparison) == 1 and np.isclose(float(comparison.iloc[0].AUC), pooled_auc, atol=1e-10, rtol=0),
                f"cache_{seed}_pooled_auc", "reconstructed nine-model OOF AUC equals repeated-seed report")
        if seed == 42:
            reports = fold_report.loc[fold_report.Model == "TEP-VOTE"].sort_values("Fold")
            require(reports.Fold.tolist() == [0, 1, 2, 3, 4] and
                    np.allclose(reports.AUC.to_numpy(float), fold_aucs, atol=1e-10, rtol=0),
                    "base_fold_auc", "five reconstructed AUCs match reported zero-based folds")
        auc_rows.append({"seed": seed, "pooled_auc_pct": pooled_auc,
                         "mean_fold_auc_pct": float(np.mean(fold_aucs)),
                         "sd_fold_auc_pct": float(np.std(fold_aucs, ddof=1)),
                         "n_training": n, "n_outer_validation_assignments": len(validation_ids),
                         "n_outer_folds": 5, "n_inner_splits": 15})
        cache_records.append({"seed": seed, "path": str(cache_path), "format": key["format"],
                              "data_fingerprint": key["data"], "key_sha256": _digest(key)})

    require(len(fingerprints) == 1, "repeat_data_fingerprints", "all three caches use identical training data fingerprint")
    k_table = pd.DataFrame(k_rows)
    auc_table = pd.DataFrame(auc_rows)
    base_k = k_table.loc[k_table.seed == 42].sort_values("fold")
    require(base_k.retained_genes.notna().all(), "base_gene_counts", "retained genes exported for all five base folds")

    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook source missing: {notebook_path}")
    inputs.append(notebook_path)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    sources = ["".join(cell.get("source", [])) for cell in notebook.get("cells", [])
               if cell.get("cell_type") == "code"]
    legacy_source = next((s for s in sources if "def inner_select_k(" in s and "class Config:" in s), "")
    new_source = next((s for s in sources if "def v4_rng_scope(" in s and "def build_inner_splits(" in s), "")
    require(bool(legacy_source) and bool(new_source), "notebook_implementations", "legacy and new nested definitions located")
    legacy_block = _source_block(legacy_source, "nested_k_cv")
    new_block = _source_block(new_source, "nested_k_cv")
    split_block = _source_block(new_source, "build_inner_splits")
    legacy_seed = bool(re.search(r"random_state\s*=\s*CFG\.seed\s*\+\s*f\b", legacy_block))
    new_seed = bool(re.search(r'int\(_v4_cfg\("seed",\s*42\)\)\s*\+\s*f,\s*r,\s*f', new_block)
                    and re.search(r"random_state\s*=\s*int\(seed\)\s*\+\s*int\(outer_id\)", split_block))
    fit_seed = "with v4_rng_scope(_v4_fit_seed(" in new_block
    require(legacy_seed and new_seed and fit_seed, "source_seed_provenance",
            "legacy inner seed=base+fold; new inner seed=base+2*fold; explicit per-fit RNG scopes")
    code_provenance = {
        "legacy_inner_split_seed": "base_seed + outer_fold",
        "new_inner_split_seed": "base_seed + 2 * outer_fold",
        "per_fit_rng_scope_present": fit_seed,
        "legacy_nested_source_sha256": hashlib.sha256(legacy_block.encode()).hexdigest(),
        "new_nested_source_sha256": hashlib.sha256(new_block.encode()).hexdigest(),
        "new_inner_split_source_sha256": hashlib.sha256(split_block.encode()).hexdigest(),
        "cache_contains_source_code_hash": False,
        "qualification": "Artifact checks establish recorded partition/score consistency; the historical cache does not contain the source hash at fit time.",
    }
    legacy_nominal = None
    legacy_root = root.parent / "TEP_VOTE_PYDESEQ2_CVver2"
    if (legacy_root / "nested_k_choices.csv").is_file():
        legacy_path = legacy_root / "nested_k_choices.csv"
        old_choices = pd.read_csv(legacy_path).sort_values("fold")
        if "k_selected" in old_choices and len(old_choices) == 5:
            legacy_nominal = old_choices.k_selected.astype(int).tolist()
            inputs.append(legacy_path)

    mean_fold = float(auc_table.loc[auc_table.seed == 42, "mean_fold_auc_pct"].iloc[0])
    sd_fold = float(auc_table.loc[auc_table.seed == 42, "sd_fold_auc_pct"].iloc[0])
    mean_pooled = float(auc_table.pooled_auc_pct.mean())
    sd_pooled = float(auc_table.pooled_auc_pct.std(ddof=1))
    letter = (
        f"The revised estimates (mean fold-wise AUC, 95.86% to {mean_fold:.2f}%; "
        f"three-seed pooled-OOF AUC, 96.05 +/- 0.05% to {mean_pooled:.2f} +/- {sd_pooled:.2f}%) "
        "come from fresh nested-CV fits using updated inner partitions and deterministic seeds for individual model fits. "
        "These refits produce new out-of-fold probability scores; threshold recalibration alone cannot change AUC."
    )
    values = {
        "nominal_k": base_k.k_nominal.astype(int).tolist(),
        "effective_k": base_k.k_effective.astype(int).tolist(),
        "retained_genes": base_k.retained_genes.astype(int).tolist(),
        "mean_fold_auc_pct": mean_fold, "sd_fold_auc_pct": sd_fold,
        "mean_pooled_auc_pct": mean_pooled, "sd_pooled_auc_pct": sd_pooled,
        "seeds": auc_table.seed.astype(int).tolist(),
        "pooled_auc_by_seed_pct": {str(int(r.seed)): float(r.pooled_auc_pct) for r in auc_table.itertuples()},
        "capped_selections": int(k_table.capped.sum()),
        "capped_seed_folds": k_table.loc[k_table.capped, ["seed", "fold"]].astype(int).to_dict("records"),
        "legacy_nominal_k": legacy_nominal, "code_provenance": code_provenance,
        "cache_records": cache_records, "letter_explanation": letter,
        "retained_gene_note": "Repeat retained-gene counts are null unless exported or identifiable exactly from a capped selection.",
    }
    return {"tables": {"nested_k_provenance": k_table, "nested_auc_provenance": auc_table},
            "values": {"nested": values}, "checks": checks,
            "input_paths": list(dict.fromkeys(inputs))}
