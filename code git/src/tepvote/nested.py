"""Portable extraction of the completed v6 nested-only run.

The numerical loops, seed schedule, fold definitions and RNG restoration are
preserved. Paths and code loading are explicit; importing this module never
trains a model. See docs/reproducibility.md for the original source hash.
"""
from __future__ import annotations
import contextlib
import hashlib
import importlib.metadata as md
import json
import random
import sys
from datetime import datetime
from pathlib import Path

UPSTREAM_SHA256 = "452eeed82536d54ea3e5a58f734c9c7355f9268b12e8b871c39a61aafd4b0166"

def _v6_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def _v6_preserve_rng():
    """Prevent additional calibration fits from changing scoring RNG."""
    state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        N6["CFG"].seed,
    )
    cuda_state = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None
    )
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        N6["CFG"].seed = state[3]


def _v6_training_data():
    files = {
        "X_train": DATA_DIR / "X_train_lung2.csv",
        "y_train": DATA_DIR / "y_train_lung2.csv",
        "manifest": V4_DIR / "audit/sample_manifest_train.csv",
        "source_audit": V4_DIR / "audit/source_files_sha256.csv",
        "symbol_map": V4_DIR / "ensembl_to_symbol.csv",
    }

    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    hashes = {name: _v6_sha(path) for name, path in files.items()}

    # Confirm that the frozen identity manifest applies to these inputs.
    audit = pd.read_csv(files["source_audit"]).set_index("source")
    for name in ("X_train", "y_train"):
        if hashes[name] != str(audit.loc[name, "sha256"]):
            raise ValueError(
                f"{name} differs from the identity-verified v4 input"
            )

    X = N6["_v4_read_existing_counts"](
        files["X_train"], "training counts"
    )
    y = N6["_v4_read_binary_labels"](files["y_train"], len(X))
    manifest = pd.read_csv(files["manifest"])

    if (
        len(manifest) != len(X)
        or not np.array_equal(
            manifest["row_in_split"].to_numpy(), np.arange(len(X))
        )
        or not np.array_equal(manifest["y"].to_numpy(int), y)
        or manifest["sample_id"].isna().any()
        or not manifest["sample_id"].is_unique
    ):
        raise ValueError("Training manifest/order/labels do not match")

    X.index = manifest["sample_id"].astype(str).to_numpy()

    # Reproduce main()'s rename using the frozen mapping.
    # No new MyGene/network query.
    mapping = pd.read_csv(files["symbol_map"], dtype=str)
    if mapping[["column", "symbol"]].isna().any().any():
        raise ValueError("Frozen symbol map contains missing entries")

    id2sym = dict(zip(mapping["column"], mapping["symbol"]))
    symbol_counts = pd.Series(id2sym).value_counts()
    renames = {
        key: f"{value}_{key}" if symbol_counts[value] > 1 else value
        for key, value in id2sym.items()
    }

    X = X.rename(columns=renames)
    if not X.columns.is_unique:
        raise ValueError("Duplicate gene names after frozen renaming")

    return X, y, hashes


def _v6_metrics(y, p, threshold):
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite OOF probabilities")

    result = N6["metrics_at"](y, p, threshold)
    tn, fp, fn, tp = N6["confusion_matrix"](
        y, (p >= threshold).astype(int), labels=[0, 1]
    ).ravel()

    return {
        **result,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def _v6_mean_sd(frame, metrics):
    result = frame.groupby("model", sort=False)[metrics].agg(
        ["mean", "std"]
    )
    result.columns = [
        f"{metric}_{stat}" for metric, stat in result.columns
    ]
    return result.reset_index()


def _v6_run():
    if (
        not SEEDS
        or SEEDS[0] != 42
        or len(set(SEEDS)) != len(SEEDS)
    ):
        raise ValueError(
            "SEEDS must start with 42 and contain no duplicates"
        )

    X, y, hashes = _v6_training_data()

    run_dir = (
        OUT_ROOT
        / "nested_cv_only"
        / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    cfg = N6["CFG"]
    cfg.out_dir = str(run_dir)
    cfg.resume = False
    cfg.inner_full = True
    cfg.n_splits = 5
    cfg.inner_splits = 3

    names = list(N6["FIT_ALL"])
    vote_names = list(N6["MODEL_NAMES"])
    models = names + ["TEP-VOTE"]
    metrics = list(N6["CV_COLS"])

    provenance = {
        "status": "running",
        "seeds": list(SEEDS),
        "source_module": str(Path(__file__).resolve()),
        "upstream_nested_source_sha256": UPSTREAM_SHA256,
        "base_source_sha256": hashlib.sha256(
            _base.encode("utf-8")
        ).hexdigest(),
        "input_sha256": hashes,
        "config": vars(cfg).copy(),
        "python": sys.version,
        "device": str(N6["DEVICE"]),
        "fresh_fits": True,
        "inner_seed_rule": "base_seed + outer_fold",
        "scoring_fit_seed_rule": (
            "legacy CFG.seed; no per-model/per-k reseeding"
        ),
        "threshold_rule": (
            "Youden on inner OOF; calibration after outer fitting; "
            "RNG state restored afterward"
        ),
        "grid_policy": (
            "One grid derived from seed-42 outer representations, "
            "then reused across all seeds"
        ),
        "cv_unit": "sample representation; not patient-grouped",
        "versions": {},
    }

    for package in (
        "numpy", "pandas", "scikit-learn", "imbalanced-learn",
        "pydeseq2", "torch", "xgboost", "lightgbm", "catboost",
    ):
        provenance["versions"][package] = md.version(package)

    (run_dir / "source_engine.py").write_text(
        _base, encoding="utf-8"
    )
    if _v6_cell_source:
        (run_dir / "source_nested_runner.py").write_text(
            _v6_cell_source, encoding="utf-8"
        )
        provenance["nested_cell_sha256"] = hashlib.sha256(
            _v6_cell_source.encode("utf-8")
        ).hexdigest()

    def save_json(path, value):
        path.write_text(
            json.dumps(value, indent=2, default=str),
            encoding="utf-8",
        )

    save_json(run_dir / "run_provenance.json", provenance)

    fold_rows = []
    pooled_rows = []
    choices = []
    threshold_rows = []
    diagnostic_rows = []
    k_grid = None

    print("Training data:", X.shape)
    print("Class counts:", np.unique(y, return_counts=True))
    print("Output:", run_dir, flush=True)

    try:
        with _v6_preserve_rng():
            for seed in SEEDS:
                cfg.seed = int(seed)
                N6["seed_everything"](seed)

                # full=False: no full-training/test representation.
                reps, _, _, folds = N6["get_preprocessing"](
                    X, y, None, seed, False
                )

                if k_grid is None:
                    max_k = min(
                        cfg.sfs_max,
                        max(len(rep["genes"]) for rep in reps.values()),
                    )
                    candidates = sorted(
                        set(
                            range(
                                max(1, cfg.sfs_start),
                                max_k + 1,
                                cfg.sfs_step,
                            )
                        )
                        | {max_k}
                    )
                    k_grid = sorted(
                        set(
                            candidates[
                                ::max(1, cfg.inner_k_stride)
                            ]
                        )
                        | {candidates[-1]}
                    )
                    provenance["k_grid"] = k_grid
                    save_json(
                        run_dir / "run_provenance.json", provenance
                    )
                    print("Fixed k grid:", k_grid, flush=True)

                oof = {
                    name: np.full(len(y), np.nan)
                    for name in models
                }
                thresholds = {
                    name: np.full(len(y), np.nan)
                    for name in models
                }
                assignments = np.zeros(len(y), dtype=int)
                split_audit = []

                for fold, (tr, va) in enumerate(folds, 1):
                    print(
                        f"\nSeed {seed}, outer fold {fold}/5: "
                        "building inner representations and selecting k",
                        flush=True,
                    )
                    rep = reps[fold]
                    y_outer_train = y[tr]

                    # Restore the OLD inner-fold seed rule.
                    inner = list(
                        N6["StratifiedKFold"](
                            cfg.inner_splits,
                            shuffle=True,
                            random_state=int(seed) + fold,
                        ).split(
                            np.zeros(len(tr)), y_outer_train
                        )
                    )

                    splits = []
                    for ia, ib in inner:
                        inner_rep = N6["build_representation"](
                            X.iloc[tr[ia]],
                            y_outer_train[ia],
                            [X.iloc[tr[ib]]],
                        )
                        splits.append(
                            (
                                inner_rep["Xtr"],
                                inner_rep["Xo"][0],
                                ia,
                                ib,
                            )
                        )

                    # Original proxy fitting/seed behavior.
                    k_selected, scores = N6["inner_select_k"](
                        y_outer_train,
                        splits,
                        k_grid,
                        cfg.inner_models,
                    )
                    k_effective = min(
                        k_selected, rep["Xtr"].shape[1]
                    )

                    # ------------------------------------------------
                    # OUTER SCORING FITS: original fitting behavior.
                    # No v4 derived per-fit seed schedule here.
                    # ------------------------------------------------
                    for name, fit in N6["FIT_ALL"].items():
                        model = fit(
                            rep["Xtr"][:, :k_effective],
                            y_outer_train,
                        )
                        oof[name][va] = model.predict_proba(
                            rep["Xo"][0][:, :k_effective]
                        )[:, 1]

                    oof["TEP-VOTE"][va] = N6["soft_vote"](
                        [
                            oof[name][va]
                            for name in vote_names
                        ],
                        N6["WEIGHTS"],
                    )

                    # ------------------------------------------------
                    # INNER-ONLY THRESHOLD CALIBRATION.
                    # Additional fits happen AFTER outer scoring.
                    # All RNG/CFG.seed changes are restored.
                    # ------------------------------------------------
                    with _v6_preserve_rng():
                        cfg.seed = int(seed) + 10000 + fold
                        N6["seed_everything"](cfg.seed)

                        inner_oof = {
                            name: np.full(len(tr), np.nan)
                            for name in models
                        }

                        for Xa, Xb, ia, ib in splits:
                            ki = min(k_selected, Xa.shape[1])
                            for name, fit in N6["FIT_ALL"].items():
                                model = fit(
                                    Xa[:, :ki],
                                    y_outer_train[ia],
                                )
                                inner_oof[name][ib] = (
                                    model.predict_proba(
                                        Xb[:, :ki]
                                    )[:, 1]
                                )

                        inner_oof["TEP-VOTE"] = N6["soft_vote"](
                            [
                                inner_oof[name]
                                for name in vote_names
                            ],
                            N6["WEIGHTS"],
                        )

                        fold_thresholds = {}
                        for name in models:
                            if not np.isfinite(
                                inner_oof[name]
                            ).all():
                                raise ValueError(
                                    "Incomplete inner OOF: "
                                    f"{seed}/{fold}/{name}"
                                )
                            fold_thresholds[name] = float(
                                N6["youden_threshold"](
                                    y_outer_train,
                                    inner_oof[name],
                                )
                            )

                    assignments[va] = fold

                    for name in models:
                        threshold = fold_thresholds[name]
                        thresholds[name][va] = threshold

                        fold_rows.append(
                            {
                                "seed": seed,
                                "fold": fold,
                                "model": name,
                                **_v6_metrics(
                                    y[va],
                                    oof[name][va],
                                    threshold,
                                ),
                            }
                        )
                        threshold_rows.append(
                            {
                                "seed": seed,
                                "fold": fold,
                                "model": name,
                                "threshold": threshold,
                                "n_calibration": len(tr),
                            }
                        )

                    choices.append(
                        {
                            "seed": seed,
                            "fold": fold,
                            "k_selected": int(k_selected),
                            "k_effective": int(k_effective),
                            "n_outer_genes": len(rep["genes"]),
                            "grid_covers_outer_genes": (
                                len(rep["genes"]) <= k_grid[-1]
                            ),
                            "inner_proxy_auc": float(
                                scores[k_selected]
                            ),
                        }
                    )

                    split_audit.append(
                        {
                            "fold": fold,
                            "outer_train_indices": tr.tolist(),
                            "outer_validation_indices": va.tolist(),
                            "inner_splits_global": [
                                {
                                    "train": tr[ia].tolist(),
                                    "validation": tr[ib].tolist(),
                                }
                                for ia, ib in inner
                            ],
                            "inner_selection_scores": {
                                str(k): float(value)
                                for k, value in scores.items()
                            },
                            "inner_retained_gene_counts": [
                                split[0].shape[1]
                                for split in splits
                            ],
                        }
                    )

                    # Save completed fold results as the run progresses.
                    pd.DataFrame(fold_rows).to_csv(
                        run_dir / "nested_fold_metrics.csv",
                        index=False,
                    )
                    pd.DataFrame(choices).to_csv(
                        run_dir / "nested_k_choices.csv",
                        index=False,
                    )
                    pd.DataFrame(threshold_rows).to_csv(
                        run_dir / "nested_thresholds.csv",
                        index=False,
                    )

                    print(
                        f"  selected k={k_selected}; "
                        f"effective k={k_effective}; "
                        "inner-only thresholds complete",
                        flush=True,
                    )

                if (assignments == 0).any():
                    raise ValueError(
                        "Some training rows have no outer prediction"
                    )

                predictions = pd.DataFrame(
                    {
                        "sample_id": X.index,
                        "y": y,
                        "outer_fold": assignments,
                    }
                )

                for name in models:
                    p = oof[name]
                    corrected_threshold = thresholds[name]

                    predictions[f"p_{name}"] = p
                    predictions[f"threshold_{name}"] = (
                        corrected_threshold
                    )
                    predictions[f"class_{name}"] = (
                        p >= corrected_threshold
                    ).astype(int)

                    corrected_metrics = _v6_metrics(
                        y, p, corrected_threshold
                    )
                    pooled_rows.append(
                        {
                            "seed": seed,
                            "model": name,
                            **corrected_metrics,
                        }
                    )

                    # Diagnostic ONLY: the old LOFO threshold rule.
                    # Both rules use EXACTLY the same probabilities.
                    # These old-rule metrics are not primary results.
                    old_threshold = np.empty(len(y))
                    for tr, va in folds:
                        old_threshold[va] = N6[
                            "youden_threshold"
                        ](y[tr], p[tr])

                    old_metrics = _v6_metrics(
                        y, p, old_threshold
                    )
                    assert (
                        old_metrics["AUC"]
                        == corrected_metrics["AUC"]
                    )

                    diagnostic_rows.extend(
                        [
                            {
                                "seed": seed,
                                "model": name,
                                "rule": (
                                    "legacy_LOFO_diagnostic_only"
                                ),
                                **old_metrics,
                            },
                            {
                                "seed": seed,
                                "model": name,
                                "rule": "inner_only_primary",
                                **corrected_metrics,
                            },
                        ]
                    )

                predictions.to_csv(
                    run_dir / f"nested_oof_seed{seed}.csv",
                    index=False,
                )
                save_json(
                    run_dir
                    / f"nested_split_audit_seed{seed}.json",
                    split_audit,
                )
                pd.DataFrame(pooled_rows).to_csv(
                    run_dir / "nested_pooled_per_seed.csv",
                    index=False,
                )
                pd.DataFrame(diagnostic_rows).to_csv(
                    run_dir
                    / "diagnostic_threshold_only_same_OOF.csv",
                    index=False,
                )

        fold_df = pd.DataFrame(fold_rows)
        pooled_df = pd.DataFrame(pooled_rows)

        main_summary = _v6_mean_sd(
            fold_df[fold_df["seed"] == 42],
            metrics,
        )
        main_summary.to_csv(
            run_dir / "table11_seed42_fold_mean_sd.csv",
            index=False,
        )

        repeated_summary = _v6_mean_sd(
            pooled_df, metrics
        )
        repeated_summary.to_csv(
            run_dir / "repeated_pooled_mean_sd.csv",
            index=False,
        )

        provenance["status"] = "complete"
        save_json(
            run_dir / "run_provenance.json", provenance
        )

        print(
            "\nTEP-VOTE: seed-42 mean/SD over five outer folds"
        )
        print(
            fold_df[
                (fold_df["seed"] == 42)
                & (fold_df["model"] == "TEP-VOTE")
            ][metrics]
            .agg(["mean", "std"])
            .round(4)
            .to_string()
        )

        print("\nTEP-VOTE: pooled OOF metrics per seed")
        print(
            pooled_df[
                pooled_df["model"] == "TEP-VOTE"
            ][["seed"] + metrics]
            .round(4)
            .to_string(index=False)
        )

        print("\nTEP-VOTE: repeated pooled mean/SD")
        print(
            repeated_summary[
                repeated_summary["model"] == "TEP-VOTE"
            ].round(4).to_string(index=False)
        )

        print("\nFinished:", run_dir)

        return {
            "run_dir": run_dir,
            "fold_metrics": fold_df,
            "pooled_metrics": pooled_df,
            "main_summary": main_summary,
            "repeated_summary": repeated_summary,
        }

    except Exception as exc:
        provenance.update(
            status="failed",
            error=repr(exc),
        )
        save_json(
            run_dir / "run_provenance.json", provenance
        )
        raise


def run_nested(values: dict, *, input_run_root=None, seeds=None):
    """Run fresh v6 nested CV into a new timestamped directory.

    Input manifests and frozen symbol mapping must match the count files.
    Package imports are deferred until this explicit training entry point.
    """
    global N6, np, pd, torch, DATA_DIR, V4_DIR, OUT_ROOT, SEEDS
    global _base, _v6_cell_source
    from . import engine
    from .config import configure_engine
    from .io import validate_nested_inputs

    cfg = configure_engine(engine, values)
    DATA_DIR = Path(cfg.data_dir).resolve()
    V4_DIR = Path(input_run_root or values.get("input_run_root", DATA_DIR / "verified")).resolve()
    OUT_ROOT = Path(cfg.out_dir).resolve()
    SEEDS = tuple(seeds or values.get("seeds", (42, 1, 2)))
    if not SEEDS or SEEDS[0] != 42 or len(set(SEEDS)) != len(SEEDS):
        raise ValueError("Seeds must start with 42 and contain no duplicates")
    if any(type(seed) is not int or seed < 0 for seed in SEEDS):
        raise ValueError("Seeds must be nonnegative integers")
    validate_nested_inputs(DATA_DIR, V4_DIR)
    N6 = engine.__dict__
    np, pd, torch = engine.np, engine.pd, engine.torch
    _base = Path(engine.__file__).read_text(encoding="utf8")
    _v6_cell_source = Path(__file__).read_text(encoding="utf8")
    return _v6_run()
