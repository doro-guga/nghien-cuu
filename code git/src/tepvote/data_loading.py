"""Sample identity and source-annotation audit extracted from the executed v4 notebook.

Definitions only: no counts are read and no output directories are created until
load_revision_data(CFG) is explicitly called by the notebook execution cell.
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd


_V4_EXPLICIT_SAMPLE_ALIASES = {
    # The raw public matrix omits the terminal sequencing-run suffix. Both the
    # clinical table and GEO give the full ID; the patient's stem is unique.
    "nki-nsclc-107-270": "nki-nsclc-107-270-tr725",
}
_V4_NON_CANCER_CLINICAL_GROUPS = {
    "pancreatic diseases", "bowel disease", "medically-intractable epilepsy",
    "hematuria", "multiple sclerosis", "nstemi", "pulmonary hypertension",
    "angina pectoris", "former sarcoma",
}


def _v4_clean_sample_id(value):
    value = re.sub(r"^countMatrix\.", "", str(value).strip(), flags=re.I)
    return re.sub(r"^\d+-", "", value).strip()


def _v4_sample_key(value):
    return _v4_clean_sample_id(value).casefold()


def _v4_group_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def _v4_clinical_type(group):
    value = _v4_group_text(group)
    compact = re.sub(r"[^a-z0-9]", "", value)
    if not value:
        return "unknown"
    if compact in {"asymptomaticcontrol", "asymptomaticcontrols"}:
        return "asymptomatic_control"
    if compact == "nonsmallcelllungcancer":
        return "nsclc"
    if value in _V4_NON_CANCER_CLINICAL_GROUPS:
        return "symptomatic_non_cancer"
    return "other_cancer"


def _v4_geo_type(group, classification):
    value = _v4_group_text(group)
    compact = re.sub(r"[^a-z0-9]", "", value)
    if compact in {"asymptomaticcontrol", "asymptomaticcontrols"}:
        return "asymptomatic_control"
    if compact == "nonsmallcelllungcancer":
        return "nsclc"
    if _v4_group_text(classification) == "nonmalignant":
        return "symptomatic_non_cancer"
    if _v4_group_text(classification) == "malignant":
        return "other_cancer"
    return "unknown"


def _v4_patient_stem(value):
    """Conservative repeat-sample screen; this is NOT a supplied patient ID."""
    return re.sub(r"[-_]tr\d+$", "", _v4_sample_key(value), flags=re.I)


def _v4_source_path(cfg, attribute, candidates, *, required=True):
    explicit = getattr(cfg, attribute, None)
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = Path(cfg.project_root) / path
        if not path.is_file():
            raise FileNotFoundError(f"Configured {attribute} does not exist: {path}")
        return path.resolve()
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return path.resolve()
    if required:
        choices = "\n".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Set CFG.{attribute}; no source file found among:\n{choices}")
    return None


def _v4_file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _v4_checked_integer_counts(frame, label):
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"{label}: duplicate row or gene identifiers")
    array = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{label}: missing or nonfinite counts")
    if (array < 0).any() or not np.equal(array, np.rint(array)).all():
        raise ValueError(f"{label}: input must contain nonnegative integer counts")
    if array.max(initial=0) >= 2**53:
        raise ValueError(f"{label}: counts exceed exact float64-integer checking range")
    return frame.astype(np.int64)


def _v4_read_existing_counts(path, label):
    frame = pd.read_csv(path, low_memory=False)
    if len(frame.columns) and str(frame.columns[0]).startswith("Unnamed"):
        frame = frame.drop(columns=frame.columns[0])
    frame.columns = frame.columns.astype(str)
    return _v4_checked_integer_counts(frame, label)


def _v4_read_binary_labels(path, expected_length):
    frame = pd.read_csv(path)
    if list(frame.columns) != ["cancer_type"]:
        raise ValueError(f"{path}: expected the single cancer_type column")
    if len(frame) != expected_length or frame["cancer_type"].isna().any():
        raise ValueError(f"{path}: labels are missing or do not align with count rows")
    values = pd.to_numeric(frame["cancer_type"], errors="raise").to_numpy()
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"{path}: labels must be binary 0/1")
    return values.astype(int)


def _v4_unique_keyed_table(frame, id_column, label):
    if id_column not in frame:
        raise ValueError(f"{label}: missing {id_column!r}")
    frame = frame.copy()
    frame[id_column] = frame[id_column].fillna("").astype(str).str.strip()
    if frame[id_column].eq("").any():
        raise ValueError(f"{label}: empty identifiers require source adjudication")
    frame["_join_key"] = frame[id_column].map(_v4_sample_key)
    duplicates = frame["_join_key"].duplicated(keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, id_column].tolist()[:10]
        raise ValueError(f"{label}: ambiguous normalized IDs; not dropping duplicates: {examples}")
    return frame.set_index("_join_key", drop=False)


def _v4_build_raw_manifest(raw_counts, clinical, geo, cfg):
    rows = []
    aliases = []
    raw_keys = pd.Index([_v4_sample_key(name) for name in raw_counts.index])
    if not raw_keys.is_unique:
        raise ValueError("Raw sample IDs are ambiguous after prefix normalization")
    for raw_id, raw_key in zip(raw_counts.index, raw_keys):
        key = raw_key
        alias_note = ""
        if key in _V4_EXPLICIT_SAMPLE_ALIASES:
            target = _V4_EXPLICIT_SAMPLE_ALIASES[key]
            if key in clinical.index or target not in clinical.index:
                raise ValueError(f"Explicit sample alias no longer matches source metadata: {raw_id}")
            if target in raw_keys:
                raise ValueError(f"Both alias and full ID occur in raw counts: {raw_id}")
            # A unique stem in BOTH metadata tables is a requirement, not fuzzy matching.
            matches = [k for k in clinical.index if _v4_patient_stem(k) == key]
            if matches != [target]:
                raise ValueError(f"Sample-stem alias is not unique: {raw_id}: {matches}")
            key = target
            alias_note = "explicit_unique_patient_stem_alias"
            aliases.append({"raw_id": raw_id, "raw_key": raw_key, "resolved_key": key,
                            "reason": alias_note})
        c = clinical.loc[key] if key in clinical.index else None
        g = geo.loc[key] if key in geo.index else None
        clinical_group = str(c["Group"]).strip() if c is not None and pd.notna(c["Group"]) else ""
        geo_group = str(g.get("char_patient group", "")).strip() if g is not None else ""
        geo_classification = str(g.get("char_classification group", "")).strip() if g is not None else ""
        clinical_type = _v4_clinical_type(clinical_group)
        geo_type = _v4_geo_type(geo_group, geo_classification)
        conflict = clinical_type != "unknown" and geo_type != "unknown" and clinical_type != geo_type
        inst = str(c.get("Sample-supplying institution", "")).strip() if c is not None else ""
        if inst.casefold() in {"", "nan", "n.a.", "na", "unknown"}:
            inst = "Unknown"
        canonical = str(c["Sample ID"]).strip() if c is not None else _v4_clean_sample_id(raw_id)
        stage = str(c.get("Stage", "")).strip() if c is not None else ""
        if stage.casefold() in {"", "nan", "n.a.", "na"}:
            stage = "Unknown"
        age = pd.to_numeric(str(c.get("Age", "")).replace(",", "."), errors="coerce") if c is not None else np.nan
        sex = str(c.get("Sex", "")).strip() if c is not None else "Unknown"
        if sex.casefold() in {"", "nan", "n.a.", "na"}:
            sex = "Unknown"
        rows.append({
            "raw_id": str(raw_id), "sample_id": canonical,
            "canonical_sample_id": canonical, "sample_key": key,
            "raw_sample_key": raw_key, "alias_note": alias_note,
            "clinical_group": clinical_group, "geo_group": geo_group,
            "clinical_type": clinical_type, "geo_type": geo_type,
            "geo_classification": geo_classification,
            "gsm": str(g.get("GSM", "")) if g is not None else "",
            "institution": inst, "stage": stage, "age": age, "sex": sex,
            "label_conflict": bool(conflict), "clinical_metadata_missing": c is None,
            "geo_metadata_missing": g is None,
            "patient_id": _v4_patient_stem(canonical),
            "patient_id_verified": False,
            "patient_id_method": "conservative sample stem; no independently supplied patient ID",
        })
    manifest = pd.DataFrame(rows).set_index("raw_id", drop=False)
    if not manifest["sample_id"].is_unique:
        raise ValueError("Resolved raw samples map to duplicate canonical IDs")
    policy = getattr(cfg, "clinical_conflict_policy", "exclude_from_new_analyses")
    if policy not in {"exclude_from_new_analyses", "error"}:
        raise ValueError("clinical_conflict_policy must be 'exclude_from_new_analyses' or 'error'; no silent relabelling")
    if policy == "error" and manifest["label_conflict"].any():
        raise ValueError("Conflicting GEO/source clinical annotations need adjudication; choose the documented exclusion policy to proceed")
    clean = ~manifest["label_conflict"] & ~manifest["clinical_metadata_missing"]
    manifest["eligible_site"] = clean & manifest["institution"].ne("Unknown") & manifest["clinical_type"].isin(["nsclc", "asymptomatic_control"])
    manifest["eligible_symptomatic"] = clean & manifest["clinical_type"].eq("symptomatic_non_cancer")
    return manifest, pd.DataFrame(aliases)


def _v4_match_original_partition(X, y, label, raw_counts, raw_manifest, anchor_positions, audit_dir, cfg):
    """Hash only to propose a match; exact ALL-gene equality accepts the match."""
    # Hash columns have identical numeric names in both frames to avoid names
    # influencing pandas' row hashes. All unchanged ENSG anchors are used.
    raw_anchor = pd.DataFrame(raw_counts.iloc[:, anchor_positions].to_numpy(dtype=np.int64))
    model_anchor = pd.DataFrame(X.iloc[:, anchor_positions].to_numpy(dtype=np.int64))
    raw_hash = pd.util.hash_pandas_object(raw_anchor, index=False).to_numpy()
    model_hash = pd.util.hash_pandas_object(model_anchor, index=False).to_numpy()
    lookup = {}
    for i, token in enumerate(raw_hash):
        lookup.setdefault(int(token), []).append(i)
    row_indices = []
    issues = []
    raw_array = raw_counts.to_numpy(dtype=np.int64)
    model_array = X.to_numpy(dtype=np.int64)
    for i, token in enumerate(model_hash):
        candidates = lookup.get(int(token), [])
        exact = [j for j in candidates if np.array_equal(model_array[i], raw_array[j])]
        if len(exact) != 1:
            issues.append({"original_split": label, "row_in_split": i,
                           "hash_candidates": len(candidates), "exact_full_count_matches": len(exact)})
        else:
            row_indices.append(exact[0])
    if issues:
        pd.DataFrame(issues).to_csv(audit_dir / f"identity_errors_{label}.csv", index=False)
        raise ValueError(f"{label}: {len(issues)} unresolved/ambiguous sample identities; see audit CSV")
    raw_ids = raw_counts.index.take(row_indices)
    if not raw_ids.is_unique:
        raise ValueError(f"{label}: duplicate biological sample profiles in the original split")
    aligned = raw_manifest.loc[raw_ids].reset_index(drop=True).copy()
    aligned.insert(0, "original_split", label)
    aligned.insert(1, "row_in_split", np.arange(len(aligned)))
    aligned["y"] = np.asarray(y, dtype=int)
    expected = aligned["clinical_type"].map({"nsclc": 1, "asymptomatic_control": 0})
    aligned["original_label_vs_clinical_conflict"] = expected.isna() | expected.ne(aligned["y"])
    aligned["label_conflict"] = aligned["label_conflict"] | aligned["original_label_vs_clinical_conflict"]
    aligned["eligible_site"] &= ~aligned["label_conflict"]
    aligned["eligible_symptomatic"] &= ~aligned["label_conflict"]
    if aligned["clinical_metadata_missing"].any() and not getattr(cfg, "allow_unmatched_clinical_metadata", False):
        aligned.loc[aligned["clinical_metadata_missing"]].to_csv(audit_dir / f"unmatched_metadata_{label}.csv", index=False)
        raise ValueError(f"{label}: missing clinical metadata; resolve identifiers or explicitly allow exclusion in CFG")
    return aligned


def load_revision_data(cfg):
    """Load counts, validate original row identities, and write a transparent audit.

    No original labels/rows are removed or altered. Clinical conflicts and unknown
    institutions are excluded only from NEW site/subgroup experiments, with
    reasons preserved in the manifest. Full-count positional gene mapping is
    accepted only after unchanged ENSG anchors and all original numeric values
    verify the mapping. There is no annotation API or network request.
    """
    root = Path(cfg.project_root).expanduser().resolve()
    data_dir = Path(cfg.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    data_dir = data_dir.resolve()
    raw_file = _v4_source_path(cfg, "raw_count_csv", [root / "GSE183635_TEP_Count_Matrix.csv", data_dir / "GSE183635_TEP_Count_Matrix.csv"])
    clinical_file = _v4_source_path(cfg, "clinical_metadata_csv", [data_dir / "datagse68086" / "1-s2.0-S1535610822003701-mmc3.csv"])
    geo_file = _v4_source_path(cfg, "geo_metadata_csv", [root / "python_desque2_lung" / "Binary" / "ensemble" / "output_reports" / "geo_metadata_GSE183635" / "samples_all_metadata.csv"])
    audit_dir = Path(cfg.out_dir) / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "X_train": data_dir / "X_train_lung2.csv", "X_test": data_dir / "X_test_lung2.csv",
        "y_train": data_dir / "y_train_lung2.csv", "y_test": data_dir / "y_test_lung2.csv",
        "raw_counts": raw_file, "clinical_metadata": clinical_file, "geo_metadata": geo_file,
    }
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}: {path}")
    X_train = _v4_read_existing_counts(files["X_train"], "original training partition")
    X_test = _v4_read_existing_counts(files["X_test"], "original test partition")
    if not X_train.columns.equals(X_test.columns):
        raise ValueError("Original training and test gene names/order differ")
    y_train = _v4_read_binary_labels(files["y_train"], len(X_train))
    y_test = _v4_read_binary_labels(files["y_test"], len(X_test))
    raw = pd.read_csv(raw_file, index_col=0, low_memory=False)
    raw.index = raw.index.astype(str)
    raw.columns = raw.columns.astype(str)
    raw_counts = _v4_checked_integer_counts(raw.T, "public raw-count matrix")
    if len(raw_counts.columns) != len(X_train.columns):
        raise ValueError("Raw and original gene universes differ; supply a verified full gene mapping rather than guessing")
    anchor_positions = []
    for j, (raw_gene, model_gene) in enumerate(zip(raw_counts.columns, X_train.columns)):
        if re.fullmatch(r"ENSG\d+(?:\.\d+)?", model_gene):
            if raw_gene != model_gene:
                raise ValueError(f"Gene order mismatch at ENSG anchor {model_gene}: raw={raw_gene}, column={j}")
            anchor_positions.append(j)
    minimum_anchors = int(getattr(cfg, "minimum_identity_gene_anchors", 50))
    if len(anchor_positions) < minimum_anchors:
        raise ValueError(f"Only {len(anchor_positions)} unchanged ENSG anchors; require {minimum_anchors} before attempting positional mapping")
    raw_to_model_columns = dict(zip(raw_counts.columns, X_train.columns))
    if len(set(raw_to_model_columns.values())) != len(raw_to_model_columns):
        raise ValueError("Raw-to-model gene mapping is not one-to-one")
    clinical = pd.read_csv(clinical_file, sep=";", decimal=",", dtype=str, encoding="utf-8-sig")
    clinical.columns = clinical.columns.str.strip()
    required = {"Sample ID", "Group", "Stage", "Sex", "Age", "Sample-supplying institution"}
    if not required.issubset(clinical.columns):
        raise ValueError(f"Clinical metadata is missing {sorted(required.difference(clinical.columns))}")
    clinical = _v4_unique_keyed_table(clinical, "Sample ID", "source clinical metadata")
    geo = pd.read_csv(geo_file, dtype=str, encoding="utf-8-sig")
    geo = _v4_unique_keyed_table(geo, "Sample_title", "saved GEO metadata")
    raw_manifest, aliases = _v4_build_raw_manifest(raw_counts, clinical, geo, cfg)
    manifest_train = _v4_match_original_partition(X_train, y_train, "train", raw_counts, raw_manifest, anchor_positions, audit_dir, cfg)
    manifest_test = _v4_match_original_partition(X_test, y_test, "test", raw_counts, raw_manifest, anchor_positions, audit_dir, cfg)
    overlap = set(manifest_train["sample_id"]) & set(manifest_test["sample_id"])
    if overlap:
        raise ValueError(f"Original sample IDs overlap between train and test: {sorted(overlap)[:10]}")
    pooled = pd.concat([manifest_train, manifest_test], ignore_index=True)
    pooled.to_csv(audit_dir / "sample_manifest_original_partitions.csv", index=False)
    manifest_train.to_csv(audit_dir / "sample_manifest_train.csv", index=False)
    manifest_test.to_csv(audit_dir / "sample_manifest_test.csv", index=False)
    raw_manifest.to_csv(audit_dir / "sample_manifest_all_raw.csv", index=False)
    aliases.to_csv(audit_dir / "explicit_sample_aliases.csv", index=False)
    raw_manifest.loc[raw_manifest["label_conflict"]].to_csv(audit_dir / "clinical_annotation_conflicts.csv", index=False)
    raw_manifest.loc[raw_manifest["institution"].eq("Unknown")].to_csv(audit_dir / "unknown_institutions.csv", index=False)
    raw_manifest.loc[raw_manifest["clinical_metadata_missing"] | raw_manifest["geo_metadata_missing"]].to_csv(audit_dir / "missing_source_metadata.csv", index=False)
    mapping = pd.DataFrame({"raw_ensembl_id": list(raw_to_model_columns), "model_column": list(raw_to_model_columns.values())})
    mapping["mapping_verification"] = "unchanged ENSG anchors + exact all-gene count equality in every original sample"
    mapping.to_csv(audit_dir / "verified_raw_to_model_gene_columns.csv", index=False)
    # Screen repeated patient stems, but never represent these inferred stems as
    # independent proof of patient identity. The source tables do not supply a
    # separate patient-level linkage field.
    repeated = raw_manifest.loc[raw_manifest["patient_id"].duplicated(keep=False)]
    repeated.to_csv(audit_dir / "possible_repeated_patient_stems.csv", index=False)
    patient_overlap = set(manifest_train["patient_id"]) & set(manifest_test["patient_id"])
    pd.DataFrame({"possible_patient_id": sorted(patient_overlap)}).to_csv(audit_dir / "possible_original_cross_split_patient_overlap.csv", index=False)
    # Existing random partitions contain a few duplicated sample stems. The
    # original threshold-correction run must retain its exact 728/183 rows;
    # new site/subgroup analyses must use the audit file to exclude or group
    # these possible repeats. Do not silently claim patient-level independence.
    if patient_overlap and getattr(cfg, "reject_possible_original_patient_overlap", False):
        raise ValueError("Possible repeated patient stems cross the original split; see audit CSV and adjudicate before fitting")
    source_records = [{"source": name, "path": str(path.resolve()), "sha256": _v4_file_sha256(path)} for name, path in files.items()]
    pd.DataFrame(source_records).to_csv(audit_dir / "source_files_sha256.csv", index=False)
    fingerprint = hashlib.sha256(json.dumps(source_records, sort_keys=True).encode("utf-8")).hexdigest()
    summary = {
        "n_original_train": len(X_train), "n_original_test": len(X_test),
        "n_raw_samples": len(raw_counts), "n_genes": len(X_train.columns),
        "n_unchanged_ensembl_anchors": len(anchor_positions),
        "all_original_counts_exactly_verified": True,
        "original_labels_preserved": True,
        "n_primary_annotation_conflicts": int(pooled["label_conflict"].sum()),
        "n_primary_unknown_institutions": int(pooled["institution"].eq("Unknown").sum()),
        "n_primary_eligible_site": int(pooled["eligible_site"].sum()),
        "n_possible_patient_stem_overlap": len(patient_overlap),
        "patient_ids_are_inferred_stems_only": True,
        "clinical_conflict_policy": getattr(cfg, "clinical_conflict_policy", "exclude_from_new_analyses"),
        "source_fingerprint": fingerprint,
    }
    (audit_dir / "data_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "raw_counts": raw_counts,
        "manifest_train": manifest_train, "manifest_test": manifest_test,
        "metadata_all": clinical.reset_index(drop=True),
        "raw_to_model_columns": raw_to_model_columns,
        "raw_manifest": raw_manifest,
        "raw_file": raw_file, "source_files": source_records,
        "data_fingerprint": fingerprint, "audit_summary": summary,
    }
