"""Current read-only verification of saved nested-CV artifacts; never fit models.

Only project-generated trusted pickle caches are read. Notebook cells are parsed
as data and are never executed. Writes are limited to this script's directory.
The resulting verification log is current evidence, not a historical run log.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import pickle
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


WORKSPACE = Path.cwd().resolve()
OUT = Path(__file__).resolve().parent
NEW = WORKSPACE / "python_desque2_lung/Binary/data/TEP_VOTE_PYDESEQ2_CVver4"
OLD = WORKSPACE / "python_desque2_lung/TEP_VOTE_PYDESEQ2_CVver2"
OLD_ALT = NEW.parent / "TEP_VOTE_PYDESEQ2_CVver2"
ENS = WORKSPACE / "python_desque2_lung/Binary/ensemble"
START = datetime.now(timezone.utc).isoformat()
inputs: dict[Path, dict] = {}
checks: list[dict] = []


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_obj(value):
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def record(path):
    path = Path(path).resolve()
    if path not in inputs:
        stat = path.stat()
        inputs[path] = {"path": str(path.relative_to(WORKSPACE)), "sha256_before": digest_bytes(path.read_bytes()),
                        "bytes": stat.st_size, "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                        "mtime_interpretation": "file metadata only; not proof of fitting or execution date"}
    return path


def read_json(path):
    return json.loads(record(path).read_text(encoding="utf-8"))


def read_csv(path, **kwargs):
    return pd.read_csv(record(path), **kwargs)


def read_cache(path):
    return pickle.loads(record(path).read_bytes())


def check(name, passed, detail):
    checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})
    if not passed:
        raise AssertionError(f"{name}: {detail}")


def function(source, name):
    lines = source.splitlines(keepends=True)
    node = next(n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    start = min([node.lineno] + [n.lineno for n in node.decorator_list])
    return "".join(lines[start - 1:node.end_lineno])


def output_text(cell):
    return "\n".join("".join(o.get("text", [])) + "".join(o.get("data", {}).get("text/plain", []))
                     for o in cell.get("outputs", []))


def source(cell):
    return "".join(cell.get("source", []))


def probability_hash(a):
    return digest_bytes(np.asarray(a, dtype="<f8").tobytes())


def prepared_labels(root):
    p = root / "prepared/X_train_best_scaled.csv"
    header = pd.read_csv(record(p), nrows=0).columns
    df = pd.read_csv(p, usecols=[header[0], "label"])
    return df.iloc[:, 0].astype(str).tolist(), df.label.to_numpy(int)


def splits_for(y, seed, n=3):
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def splits_equal(saved, expected):
    return len(saved) == len(expected) and all(
        a["train_indices"] == tr.tolist() and a["validation_indices"] == va.tolist()
        for a, (tr, va) in zip(saved, expected))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    new_nb = read_json(ENS / "dat ver 4.ipynb")
    old_nb = read_json(ENS / "dat ver 1.ipynb")
    legacy_cell = next(i for i, c in enumerate(new_nb["cells"]) if "def inner_select_k(" in source(c) and "class Config:" in source(c))
    new_cell = next(i for i, c in enumerate(new_nb["cells"]) if "def v4_rng_scope(" in source(c))
    driver_cell = next(i for i, c in enumerate(new_nb["cells"]) if source(c).strip() == "results_v4 = run_dat_ver4()")
    old_run_cell = next(i for i, c in enumerate(old_nb["cells"]) if "def nested_k_cv(" in source(c))
    legacy_source = source(new_nb["cells"][legacy_cell])
    new_source = source(new_nb["cells"][new_cell])
    old_run_source = source(old_nb["cells"][old_run_cell])
    new_text, old_text = output_text(new_nb["cells"][driver_cell]), output_text(old_nb["cells"][old_run_cell])
    functions = {
        "legacy_nested_k_cv": function(legacy_source, "nested_k_cv"),
        "legacy_inner_select_k": function(legacy_source, "inner_select_k"),
        "new_nested_k_cv": function(new_source, "nested_k_cv"),
        "new_build_inner_splits": function(new_source, "build_inner_splits"),
        "new_inner_select_k": function(new_source, "_inner_select_k_v4"),
        "new_rng_scope": function(new_source, "v4_rng_scope"),
        "new_fit_seed": function(new_source, "_v4_fit_seed"),
        "legacy_executed_notebook_nested_k_cv": function(old_run_source, "nested_k_cv"),
    }
    check("legacy_definition_matches_legacy_executed_notebook",
          ast.dump(ast.parse(functions["legacy_nested_k_cv"]), include_attributes=False) ==
          ast.dump(ast.parse(functions["legacy_executed_notebook_nested_k_cv"]), include_attributes=False),
          "Legacy nested function AST in current notebook matches dat ver 1 retained execution source")
    check("legacy_source_seed", "random_state=CFG.seed + f" in functions["legacy_nested_k_cv"], "retained legacy source uses base_seed + outer_fold")
    check("new_source_seed", "int(_v4_cfg(\"seed\", 42)) + f, r, f" in functions["new_nested_k_cv"] and
          "random_state=int(seed) + int(outer_id)" in functions["new_build_inner_splits"],
          "caller passes base+fold and helper adds outer_id=fold, giving base+2*fold")
    check("new_rng_control_source", "with v4_rng_scope(_v4_fit_seed(" in functions["new_nested_k_cv"] and
          "with v4_rng_scope(_v4_fit_seed(" in functions["new_inner_select_k"], "current source controls outer and k-selection fit RNG states")

    for name, text in functions.items():
        (OUT / f"source_{name}.txt").write_text(text, encoding="utf-8")
    (OUT / "source_nested_diff.txt").write_text("".join(difflib.unified_diff(
        functions["legacy_nested_k_cv"].splitlines(True), functions["new_nested_k_cv"].splitlines(True),
        fromfile="retained_legacy_nested_k_cv", tofile="retained_v4_nested_k_cv")), encoding="utf-8")

    ids, labels = prepared_labels(NEW)
    old_ids, old_labels = prepared_labels(OLD)
    new_prepared = read_csv(NEW / "prepared/X_train_best_scaled.csv", index_col=0)
    old_prepared = read_csv(OLD / "prepared/X_train_best_scaled.csv", index_col=0)
    check("legacy_numeric_row_index", old_ids == list(map(str, range(728))), "legacy prepared export retains numeric row indices rather than sample IDs")
    check("same_prepared_rows_exact", new_prepared.columns.equals(old_prepared.columns) and
          np.array_equal(new_prepared.to_numpy(), old_prepared.to_numpy()) and
          not new_prepared.duplicated().any() and not old_prepared.duplicated().any(),
          "all 728 rows of the 201-feature-plus-label prepared matrices match exactly and are unique; this maps legacy numeric row positions to new sample IDs")
    check("same_labels", np.array_equal(labels, old_labels), "new and legacy prepared labels match exactly")
    check("training_size", len(ids) == len(set(ids)) == 728 and Counter(labels) == {1: 416, 0: 312}, "728 unique IDs; 416 cases, 312 controls")
    manifest = read_csv(NEW / "audit/sample_manifest_train.csv").sort_values("row_in_split")
    check("manifest_alignment", manifest.sample_id.astype(str).tolist() == ids and np.array_equal(manifest.y.to_numpy(int), labels),
          "new manifest matches prepared training ID/label order")
    index_by_id = {v: i for i, v in enumerate(ids)}
    k_base = read_csv(NEW / "nested_k_choices.csv")
    k_repeat = read_csv(NEW / "report_ver_4/nested_k_choices_repeat_seeds.csv")
    k_old_base = read_csv(OLD / "nested_k_choices.csv")
    k_old_repeat = read_csv(OLD / "report_ver_2/nested_k_choices_repeat_seeds.csv")
    genes = read_csv(NEW / "deg_genes_per_fold.csv")
    counts = {(int(r.seed), int(r.fold)): int(r.n_after_var_filter) for r in genes.itertuples()}
    selections, score_rows, split_rows, auc_rows, score_cmp, cache_inventory = [], [], [], [], [], []
    new_probabilities, old_probabilities = {}, {}

    for seed, suffix in [(42, ""), (1, "_s1"), (2, "_s2")]:
        new_cache = read_cache(NEW / f"nested_k_cache_v4{suffix}.pkl")
        old_cache = read_cache(OLD / f"nested_k_cache{suffix}.pkl")
        alt_path = OLD_ALT / f"nested_k_cache{suffix}.pkl"
        alt_same = None
        if alt_path.is_file():
            alt_same = digest_bytes(record(alt_path).read_bytes()) == digest_bytes(record(OLD / f"nested_k_cache{suffix}.pkl").read_bytes())
        cache_inventory.append({"seed": seed, "new_top_keys": list(new_cache), "legacy_top_keys": list(old_cache),
                                "new_key": new_cache["key"], "legacy_key": old_cache["key"],
                                "legacy_alternative_same_sha256": alt_same,
                                "legacy_has_actual_inner_split_arrays": False,
                                "fit_time_source_hash_present": False})
        check(f"seed{seed}_new_seed", new_cache["key"]["config"]["seed"] == seed, "saved config seed agrees with cache suffix")
        check(f"seed{seed}_legacy_seed", old_cache["key"][0][0] == seed, "legacy cache signature seed agrees with suffix")
        names = new_cache["audit"]["ensemble_model_names"]
        weights = np.asarray(new_cache["audit"]["weights"], float)
        check(f"seed{seed}_ensemble", names == ["SVM", "XGB", "LGBM", "LR", "RF", "ET", "CB", "GB", "MLP"] and np.array_equal(weights, np.ones(9)), "published nine-model equal-weight vote")
        p_new = np.average(np.vstack([new_cache["oof"][n] for n in names]), weights=weights, axis=0)
        p_old = np.average(np.vstack([old_cache["oof"][n] for n in names]), weights=weights, axis=0)
        new_probabilities[seed], old_probabilities[seed] = p_new, p_old
        for name in names + ["TEP-VOTE"]:
            pn = p_new if name == "TEP-VOTE" else np.asarray(new_cache["oof"][name])
            po = p_old if name == "TEP-VOTE" else np.asarray(old_cache["oof"][name])
            check(f"seed{seed}_{name}_valid_probabilities", pn.shape == po.shape == (728,) and np.isfinite(pn).all() and np.isfinite(po).all() and
                  ((pn >= 0) & (pn <= 1) & (po >= 0) & (po <= 1)).all(), "728 finite [0,1] probabilities in both cache versions")
            score_cmp.append({"seed": seed, "model": name, "n_changed_exact": int(np.count_nonzero(pn != po)),
                              "max_absolute_difference": float(np.max(np.abs(pn - po))), "mean_absolute_difference": float(np.mean(np.abs(pn - po))),
                              "new_probability_sha256_float64le": probability_hash(pn), "legacy_probability_sha256_float64le": probability_hash(po)})
        check(f"seed{seed}_vote_changed", not np.array_equal(p_new, p_old), "actual cached probability vectors differ; AUC change is not solely a classification-threshold change")
        chosen = new_cache["chosen"].sort_values("fold").reset_index(drop=True)
        old_chosen = old_cache["chosen"].sort_values("fold").reset_index(drop=True)
        exported = (k_base if seed == 42 else k_repeat.loc[k_repeat.seed == seed]).sort_values("fold").reset_index(drop=True)
        old_exported = (k_old_base if seed == 42 else k_old_repeat.loc[k_old_repeat.seed == seed]).sort_values("fold").reset_index(drop=True)
        check(f"seed{seed}_k_csv", chosen[["fold", "k_selected", "k_effective"]].equals(exported[["fold", "k_selected", "k_effective"]]) and
              np.allclose(chosen.inner_auc, exported.inner_auc, atol=1e-12, rtol=0), "new chosen k/effective k and inner AUC equal CSV export")
        check(f"seed{seed}_legacy_k_csv", old_chosen[["fold", "k_selected"]].equals(old_exported[["fold", "k_selected"]]) and
              np.allclose(old_chosen.inner_auc, old_exported.inner_auc, atol=1e-12, rtol=0), "legacy chosen k and inner AUC equal CSV export")
        expected_outer = splits_for(labels, seed, 5)
        fold_aucs, old_fold_aucs, all_val = [], [], []
        for audit in sorted(new_cache["audit"]["folds"], key=lambda a: a["outer_fold"]):
            fold = int(audit["outer_fold"])
            tr = np.array([index_by_id[v] for v in audit["outer_train_row_ids"]])
            va = np.array([index_by_id[v] for v in audit["outer_validation_row_ids"]])
            check(f"seed{seed}_fold{fold}_outer_indices", np.array_equal(tr, expected_outer[fold - 1][0]) and np.array_equal(va, expected_outer[fold - 1][1]),
                  "actual new saved IDs exactly match outer StratifiedKFold(base_seed)")
            all_val.extend(va.tolist())
            saved = audit["inner_splits"]
            reconstructed_new = splits_for(labels[tr], seed + 2 * fold)
            hypothetical_legacy = splits_for(labels[tr], seed + fold)
            new_match = splits_equal(saved, reconstructed_new)
            old_match = splits_equal(saved, hypothetical_legacy)
            check(f"seed{seed}_fold{fold}_inner_seed", new_match and not old_match,
                  "saved inner split arrays exactly match base+2*fold, and do not match legacy-source base+fold")
            check(f"seed{seed}_fold{fold}_inner_partition", Counter(i for a in saved for i in a["validation_indices"]) == Counter(range(len(tr))) and
                  all(not (set(a["train_indices"]) & set(a["validation_indices"])) and
                      set(a["train_indices"]) | set(a["validation_indices"]) == set(range(len(tr))) for a in saved),
                  "disjoint inner partitions cover outer-training rows once in validation")
            check(f"seed{seed}_fold{fold}_fit_records", all(
                r["train_indices"] == saved[r["inner_fold"] - 1]["train_indices"] and
                r["validation_indices"] == saved[r["inner_fold"] - 1]["validation_indices"] for r in audit["fit_records"]),
                "saved calibration fit records agree with actual saved inner split arrays; these records omit fit seeds/source hashes")
            ch, old_ch = chosen.iloc[fold - 1], old_chosen.iloc[fold - 1]
            scores = {int(k): float(v) for k, v in audit["inner_selection_scores"].items()}
            selected = min(k for k, v in scores.items() if v >= max(scores.values()) - 1e-12)
            check(f"seed{seed}_fold{fold}_selection_argmax", selected == int(ch.k_selected) == int(audit["k_nominal"]) and
                  np.isclose(scores[selected], ch.inner_auc, atol=1e-12, rtol=0), "saved selected k is smallest tied maximizer of actual saved inner-selection scores")
            check(f"seed{seed}_fold{fold}_effective_k", int(ch.k_effective) == int(audit["k_effective_outer"]) <= selected, "cache chosen and audit effective k agree")
            if (seed, fold) in counts:
                check(f"seed{seed}_fold{fold}_cap", int(ch.k_effective) == min(selected, counts[seed, fold]), "effective k equals min(nominal k, retained outer genes)")
            new_auc, old_auc = float(100 * roc_auc_score(labels[va], p_new[va])), float(100 * roc_auc_score(labels[va], p_old[va]))
            fold_aucs.append(new_auc); old_fold_aucs.append(old_auc)
            selections.append({"seed": seed, "fold": fold, "new_k_nominal": selected, "new_k_effective": int(ch.k_effective),
                               "new_inner_auc": float(ch.inner_auc), "legacy_k_nominal": int(old_ch.k_selected),
                               "legacy_inner_auc": float(old_ch.inner_auc), "retained_outer_genes_exported": counts.get((seed, fold)),
                               "new_outer_auc_pct": new_auc, "legacy_outer_auc_pct_reconstructed": old_auc})
            for k, value in scores.items():
                score_rows.append({"seed": seed, "fold": fold, "k_nominal": k, "inner_auc": value, "selected": k == selected})
            for j, (part, (_, newva), (_, oldva)) in enumerate(zip(saved, reconstructed_new, hypothetical_legacy), 1):
                newids = [audit["outer_train_row_ids"][i] for i in part["validation_indices"]]
                oldids = [audit["outer_train_row_ids"][i] for i in oldva]
                split_rows.append({"seed": seed, "outer_fold": fold, "inner_fold": j, "new_actual_inner_seed_matching": seed + 2 * fold,
                                   "legacy_source_inner_seed": seed + fold, "actual_new_validation_ids_sha256": digest_obj(newids),
                                   "regenerated_new_ids_sha256": digest_obj([audit["outer_train_row_ids"][i] for i in newva]),
                                   "hypothetical_legacy_ids_sha256": digest_obj(oldids), "new_vs_legacy_validation_set_symmetric_difference": len(set(newids) ^ set(oldids)),
                                   "legacy_split_ids_were_saved": False})
        check(f"seed{seed}_all_outer_ids", Counter(all_val) == Counter(range(728)), "all saved new outer-validation assignments cover 728 rows exactly once")
        for version, root, p, folds in [("new", NEW, p_new, fold_aucs), ("legacy", OLD, p_old, old_fold_aucs)]:
            report_dir = "report_ver_4" if version == "new" else "report_ver_2"
            seed_report = read_csv(root / report_dir / "table_repeated_nested_cv_per_seed.csv")
            pooled = float(100 * roc_auc_score(labels, p))
            check(f"seed{seed}_{version}_pooled_report", np.isclose(seed_report.loc[seed_report.seed == seed, "AUC"].iloc[0], pooled, atol=1e-10, rtol=0),
                  "nine-model AUC recomputed from actual saved OOF probabilities matches per-seed CSV")
            if seed == 42:
                report = read_csv(root / report_dir / "table_cv_per_fold.csv")
                reported = report.loc[report.Model == "TEP-VOTE"].sort_values("Fold")
                check(f"{version}_fold_auc_report", np.allclose(reported.AUC.to_numpy(), folds, atol=1e-10, rtol=0),
                      "five AUCs reconstructed using current saved new outer IDs match legacy/new report respectively; legacy IDs are not independently retained")
            auc_rows.append({"version": version, "seed": seed, "pooled_auc_pct": pooled, "mean_fold_auc_pct": float(np.mean(folds)),
                             "sd_fold_auc_pct": float(np.std(folds, ddof=1)), "outer_ids_source": "actual_new_saved_ids"})

    selected_df, auc_df = pd.DataFrame(selections), pd.DataFrame(auc_rows)
    check("expected_base_k_nominal", selected_df.loc[selected_df.seed == 42, "new_k_nominal"].tolist() == [220, 90, 190, 223, 170], "new base-seed nominal selections verified from pickle/CSV/score argmax")
    check("expected_base_k_effective", selected_df.loc[selected_df.seed == 42, "new_k_effective"].tolist() == [217, 90, 190, 223, 170], "new base-seed effective selections verified from pickle/CSV/audit/retained gene counts")
    summary = {}
    for version, root, text in [("new", NEW, new_text), ("legacy", OLD, old_text)]:
        a = auc_df.loc[auc_df.version == version]
        b = a.loc[a.seed == 42].iloc[0]
        rep_dir = "report_ver_4" if version == "new" else "report_ver_2"
        saved = read_csv(root / rep_dir / "table_repeated_nested_cv_summary.csv", index_col=0)
        mu, sd = float(a.pooled_auc_pct.mean()), float(a.pooled_auc_pct.std(ddof=1))
        check(f"{version}_repeated_summary", np.isclose(saved.loc["mean", "AUC"], mu, atol=1e-10, rtol=0) and
              np.isclose(saved.loc["SD", "AUC"], sd, atol=1e-10, rtol=0), "actual cache-derived repeated-seed mean/sample SD match exported summary")
        check(f"{version}_executed_output_fold_auc", f"{b.mean_fold_auc_pct:.2f} ± {b.sd_fold_auc_pct:.2f}" in text,
              "retained executed notebook output contains reconstructed base-seed fold AUC mean/SD")
        summary[version] = {"base_mean_fold_auc_pct": float(b.mean_fold_auc_pct), "base_sd_fold_auc_pct": float(b.sd_fold_auc_pct),
                            "pooled_auc_by_seed_pct": {str(int(r.seed)): float(r.pooled_auc_pct) for r in a.itertuples()},
                            "mean_pooled_auc_pct": mu, "sample_sd_pooled_auc_pct": sd}
    new_k_pattern = r"(?m)^\s*([1-5])\s+(\d+)\s+(\d+)\s+(0\.\d+)\s*$"
    displayed = [tuple(map(int, m[:3])) for m in re.findall(new_k_pattern, new_text)][:5]
    expected = [(int(r.fold), int(r.new_k_nominal), int(r.new_k_effective)) for r in selected_df.loc[selected_df.seed == 42].itertuples()]
    check("new_executed_output_selected_k", displayed == expected, "saved driver output displays exact new base-seed nominal/effective k table")
    old_logged = [(int(a), int(b)) for a, b in re.findall(r"outer fold ([1-5]): inner CV picked k=(\d+)", old_text)][:5]
    check("legacy_executed_output_selected_k", old_logged == [(i, k) for i, k in enumerate([200, 215, 220, 200, 223], 1)], "actual legacy run output logs all five selected k values")
    for seed in [42, 1, 2]:
        check(f"new_output_seed{seed}_auc", re.search(rf"(?m)^\s*{seed}\s+[^\n]*\b{summary['new']['pooled_auc_by_seed_pct'][str(seed)]:.3f}\b", new_text) is not None,
              "retained notebook repeated table contains actual cache-derived AUC rounded to three decimals")
    check("new_output_repeated_mean_sd", f"{summary['new']['mean_pooled_auc_pct']:.3f}" in new_text and f"{summary['new']['sample_sd_pooled_auc_pct']:.3f}" in new_text,
          "retained new driver transcript contains cache-derived repeated mean/SD")

    evidence = []
    for label, nb, ci, text in [("new", new_nb, driver_cell, new_text), ("legacy", old_nb, old_run_cell, old_text)]:
        c = nb["cells"][ci]
        evidence.append(f"=== {label}: zero-based cell {ci}; execution_count={c.get('execution_count')}; cell metadata={c.get('metadata')} ===\n")
        lines = text.splitlines()
        keep = set()
        patterns = ["Phase 3:", "k_selected", "k chosen per", "nested-k (honest)", "Repeated nested-k", "Runs averaged:", "NESTED-k 5-FOLD CV", "TEP-VOTE             ", "Loaded cached", "Resuming sweep:", "outer fold "]
        for i, line in enumerate(lines):
            if any(pattern in line for pattern in patterns):
                keep.update(range(max(0, i - 1), min(len(lines), i + (11 if "Runs averaged:" in line else 7 if "k_selected" in line else 2))))
        evidence.extend(f"output line {i + 1}: {lines[i]}\n" for i in sorted(keep))
        evidence.append("\n")
    (OUT / "notebook_execution_evidence.txt").write_text("".join(evidence), encoding="utf-8")
    notebook_evidence = {"new_notebook": str((ENS / "dat ver 4.ipynb").relative_to(WORKSPACE)), "new_driver_cell_zero_based": driver_cell,
                         "new_driver_execution_count": new_nb["cells"][driver_cell].get("execution_count"),
                         "new_definition_cells_zero_based": [legacy_cell, new_cell],
                         "legacy_notebook": str((ENS / "dat ver 1.ipynb").relative_to(WORKSPACE)), "legacy_run_cell_zero_based": old_run_cell,
                         "legacy_run_execution_count": old_nb["cells"][old_run_cell].get("execution_count"),
                         "new_full_run_plaintext_sha256": digest_bytes(new_text.encode()), "legacy_full_run_plaintext_sha256": digest_bytes(old_text.encode()),
                         "timestamp_qualification": "Outputs retain clock times and execution counts, but no dated execution metadata or immutable run-to-source binding.",
                         "resume_evidence": [l for l in new_text.splitlines() if "Loaded cached" in l or "Resuming sweep:" in l]}

    roots = [str(NEW.relative_to(WORKSPACE)), str(OLD.relative_to(WORKSPACE)), str(ENS.relative_to(WORKSPACE))]
    history_cmd = ["rg", "--files", *roots, "-g", "*.log", "-g", "*changelog*", "-g", "*CHANGELOG*", "-g", "*runlog*", "-g", "*run_log*", "-g", "*history*", "-g", "*History*", "-g", "!**/submission_verification/**"]
    proc = subprocess.run(history_cmd, cwd=WORKSPACE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    search = {"generated_at_utc": START, "scope_roots": roots, "command": history_cmd, "exit_code": proc.returncode,
              "stdout": proc.stdout, "stderr": proc.stderr, "repository_checks": "not run; excluded by latest user direction",
              "qualification": "Narrow filename-pattern search, not an exhaustive claim about every workspace file. Notebook retained outputs are the available historical execution transcript; this report is a new verification log."}

    letter = (
        "The revised saved nested-CV outputs contain different selected feature counts and out-of-fold probabilities, yielding a mean fold-wise AUC of 96.04% (previously 95.86%) and a three-seed pooled-OOF AUC of 95.89 ± 0.25% (previously 96.05 ± 0.05%). "
        "The retained implementation changes the inner-partition seed schedule and adds deterministic per-fit seeding, which are consistent with the changed predictions; the artifacts do not isolate each change's contribution, and threshold recalibration alone cannot change probability-based AUC."
    )
    result = {"generated_at_utc": START, "scope": "Read-only verification of trusted saved cache/notebook artifacts; no notebook cells executed, no models fitted, no active manuscript/letter files edited.",
              "summary": summary, "notebook_evidence": notebook_evidence, "current_source_sha256": {name: digest_bytes(s.encode()) for name, s in functions.items()},
              "source_hash_qualification": "These hashes were computed now from retained notebook source. Neither new nor legacy caches contain fit-time source code hashes; hashes do not establish historical code identity.",
              "cache_inventory": cache_inventory, "checks_passed": len(checks), "checks_failed": 0,
              "legacy_split_qualification": "Actual new split ID/index arrays are saved and verified against base+2*fold. Legacy caches omit inner/outer split arrays; legacy base+fold is verified from retained source only, and hypothetical legacy splits are regenerated solely for comparison. Legacy prepared exports have numeric indices; their 728 unique 201-feature-plus-label rows match the new prepared export exactly in order, providing the row-to-sample mapping rather than direct legacy sample-ID fields.",
              "causal_qualification": "Changed OOF probability arrays are directly proven. Current source changes and matching actual new splits support consistency with changed fits, but no controlled ablation or fit-time source binding isolates a causal contribution. Driver logs resumed preprocessing/sweep; do not claim every model was freshly fitted.",
              "safe_two_sentence_letter": letter,
              "verification_environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}}
    for name, df in [("nested_selected_k_evidence", selected_df), ("nested_inner_selection_scores", pd.DataFrame(score_rows)),
                     ("nested_auc_recomputed", auc_df), ("nested_probability_comparison", pd.DataFrame(score_cmp)),
                     ("nested_split_seed_evidence", pd.DataFrame(split_rows))]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "nested_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "nested_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT / "nested_history_search.json").write_text(json.dumps(search, indent=2), encoding="utf-8")
    (OUT / "safe_letter_wording.txt").write_text(letter + "\n", encoding="utf-8")
    for p, entry in inputs.items():
        entry["sha256_after"] = digest_bytes(p.read_bytes())
        entry["unchanged_during_verification"] = entry["sha256_before"] == entry["sha256_after"]
        if not entry["unchanged_during_verification"]:
            raise AssertionError(f"Input changed during verification: {p}")
    inventory = pd.DataFrame(inputs.values()).sort_values("path")
    inventory.to_csv(OUT / "nested_input_sha256.csv", index=False)
    lines = ["# Nested-CV submission verification", "", f"Generated UTC: {START}", "", result["scope"], "",
             f"All {len(checks)} substantive checks passed; all {len(inputs)} input files retained identical before/after SHA256 hashes.", "",
             "## Directly verified", "", "- Base seed 42 nominal k: 220, 90, 190, 223, 170; effective k: 217, 90, 190, 223, 170.",
             "- Cache chosen tables match CSV exports and the smallest tied maximizers of saved inner-selection scores. The base values also match actual retained driver output (dat ver 4.ipynb zero-based cell 25, execution 33).",
             "- Saved new outer/inner IDs and indices are disjoint, cover the intended samples, and exactly reproduce the new seed schedule base + 2 × outer fold for all 15 outer folds. They do not reproduce the retained legacy source schedule base + outer fold.",
             "- Actual new and legacy probability arrays differ; both versions' AUCs reconstruct from the cached nine-model equal-weight vote and the same ordered labels. Legacy prepared rows have numeric indices, but all 728 unique 201-feature-plus-label rows match the new ID-indexed export exactly in order, supporting the row-to-sample mapping.", "",
             "| Saved version | Seed42 mean fold AUC (%) | Seed42 SD | Three-seed pooled AUC mean (%) | Sample SD |", "|---|---:|---:|---:|---:|"]
    for v in ["legacy", "new"]:
        a = summary[v]
        lines.append(f"| {v} | {a['base_mean_fold_auc_pct']:.10f} | {a['base_sd_fold_auc_pct']:.10f} | {a['mean_pooled_auc_pct']:.10f} | {a['sample_sd_pooled_auc_pct']:.10f} |")
    lines += ["", "Actual per-seed pooled AUC values and full probability/split hashes are in the companion CSV files.", "", "## Historical evidence and limits", "",
              "- Retained dat ver 1.ipynb zero-based cell 0 (execution 3) logs five legacy selected k values 200, 215, 220, 200, 223 and fold-specific elapsed seconds. Its nested function AST matches the legacy definition retained in dat ver 4.ipynb.",
              "- Retained dat ver 4.ipynb zero-based cell 25 (execution 33) contains the new k table, repeated-seed result table, nested fold summary, clock-time messages, and resumed preprocessing/sweep messages. The excerpt file preserves those actual output lines with line numbers.",
              "- Notebook cells have empty metadata dictionaries for the inspected execution cells. Clock times/execution counts do not supply a calendar date, immutable code binding, or proof of a fully cold-cache run.",
              "- The narrow rg filename search and its actual output are preserved in nested_history_search.json. Repository/citation/DOI checks are excluded by latest user direction.",
              "- " + result["source_hash_qualification"], "- " + result["legacy_split_qualification"], "- " + result["causal_qualification"],
              "- File modification times in the inventory are metadata, never evidence that training occurred at that time.", "", "## Safe two-sentence reviewer wording", "", letter, "",
              "## Reproduce this current verification", "", "Run the standalone verify_nested_artifacts.py from the project workspace. It reads saved trusted project caches, parses notebook JSON, regenerates split indices and AUC statistics, and writes only this verification directory. It never executes notebook source or calls any fit method.", ""]
    (OUT / "nested_verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    log = {"verification_started_utc": START, "verification_finished_utc": datetime.now(timezone.utc).isoformat(),
           "status": "PASS", "checks_passed": len(checks), "input_files_hashed": len(inputs), "all_input_sha256_unchanged": True,
           "model_fit_calls": 0, "notebook_cells_executed": 0, "active_documents_written": 0,
           "script_sha256": digest_bytes(Path(__file__).read_bytes()),
           "interpretation": "This is the current verification execution log, not a reconstructed historical model-training log."}
    (OUT / "nested_verification_execution_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "checks": len(checks), "inputs_hashed_unchanged": len(inputs), "summary": summary, "report": str(OUT / "nested_verification_report.md")}, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
