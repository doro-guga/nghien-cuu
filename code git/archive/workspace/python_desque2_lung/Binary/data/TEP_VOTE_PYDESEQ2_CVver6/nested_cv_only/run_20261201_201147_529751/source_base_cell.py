# -*- coding: utf-8 -*-
"""
TEP-VOTE v2  |  nested, leakage-free, VST-normalised, fully nested-k version
===========================================================================
Changes vs the previous script (reviewer-driven, items 6-18):
  6  inner_full=True by default: DESeq2 + ANOVA are rebuilt inside every inner split (true nested-k).
     With inner_full=False the CV is only "k-only nested" and the Methods must say so.
  7  CV columns of the optimizer / weight / K studies are labelled NON-NESTED (genes chosen on the full
     training set). Only held-out test numbers from those studies are unbiased.
  8  K sweep starts at 10 (step 5) so the sweep covers the 15-gene interpretable panel as well as ~200.
  9  Test metrics are never computed during the sweep; best_k is written to k_selection_record.json
     BEFORE any test prediction is made. best_k_override is blocked unless allow_k_override=True.
 10  Top-15 per-gene table: train AUC columns are labelled SELECTION-BIASED; test columns are the honest ones.
 11  Logistic-regression cell: ML fit with separation/convergence checks, bootstrap-ridge fallback with CIs.
 12  metrics_at adds FPR, FNR, NPV, MCC, AUPRC.
 13  Bootstrap CIs for every metric (+ Wilson CIs for sensitivity / specificity) for all models on test.
 14  Holm + Bonferroni on DeLong p-values; exact McNemar tests with Holm/Bonferroni.
 15  Repeated nested-k CV over several seeds (run_repeats / repeat_seeds) -> mean +- SD over runs.
 16  Optimizer study adds Adadelta, Adamax, Adagrad; hyper-parameters dumped to CSV (no tuning is done).
 17  Confusion-matrix tables for ALL models (test + nested OOF) and a feasibility check for old reported numbers.
 18  Signed SHAP beeswarm plots + SHAP-vs-ANOVA rank agreement + collinearity-based SHAP limitation text.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys


def ensure(pkgs):
    for mod, pip_name in pkgs:
        if importlib.util.find_spec(mod) is None:
            print(f"Installing {pip_name} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


ensure([("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
        ("imblearn", "imbalanced-learn"), ("xgboost", "xgboost"), ("lightgbm", "lightgbm"),
        ("catboost", "catboost"), ("pydeseq2", "pydeseq2"), ("shap", "shap"),
        ("seaborn", "seaborn"), ("matplotlib", "matplotlib"), ("joblib", "joblib"),
        ("tqdm", "tqdm"), ("mygene", "mygene"), ("torch", "torch"), ("statsmodels", "statsmodels")])

os.environ["SCIPY_ARRAY_API"] = "1"   # before sklearn / scipy imports

import itertools
import json
import logging
import pickle
import platform
import random
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime

import joblib
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy import stats
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from xgboost import XGBClassifier

try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False

matplotlib.use("Agg")                        # figures are saved to disk, not shown
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ══════════════════════════════════════════════════════════════════════════
# [1] CONFIG
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class Config:
    seed: int = 42
    n_splits: int = 5

    # preprocessing / DEG
    zero_frac: float = 0.50
    var_min: float = 0.10
    deg_padj: float = 0.05
    deg_lfc: float = 0.8
    deg_max: int | None = None

    # k sweep (final model). [8] wide sweep, defined BEFORE looking at any test result
    sfs_start: int = 10
    sfs_step: int = 1
    sfs_max: int = 250
    best_k_override: int | None = None   # [9] blocked unless allow_k_override=True
    allow_k_override: bool = False
    smote_k: int = 3
    resume: bool = True
    report_ks: tuple = (10, 15, 20, 25, 50, 75, 100, 125, 150, 175, 200, 250)   # K values with test reporting

    # nested-k CV
    inner_splits: int = 3
    inner_k_stride: int = 5                       # every 2nd candidate (= every 10th k with step 5)
    inner_models: tuple = ("SVM", "LR", "LGBM", "ET")
    inner_full: bool = True                       # [6] True = DESeq2/ANOVA rebuilt in every inner split

    # [15] repeated nested CV: extra seeds on top of `seed` (total runs = 1 + len(repeat_seeds))
    run_repeats: bool = True
    repeat_seeds: tuple = (1, 2)

    # models
    # dat ver 4 revision controls
    revision_version: str = "dat_ver_4_threshold_site_clinical_v1"
    project_root: str = r"<WORKSPACE>"
    specificity_targets: tuple = (0.90, 0.95)
    site_holdout: str = "13"
    clinical_conflict_policy: str = "exclude_from_new_analyses"
    allow_unmatched_clinical_metadata: bool = False
    allow_possible_original_patient_overlap: bool = False
    minimum_identity_gene_anchors: int = 50
    run_site_holdout: bool = True
    # No independent symptomatic non-cancer cohort is available; write a limitation and, if possible, run stage-only analysis.
    run_clinical_validation: bool = True
    published_svm_C: float = 0.1

    svm_C: float = 0.1
    svm_gamma: str = "scale"
    xgb_n_est: int = 300; xgb_depth: int = 4; xgb_lr: float = 0.05; xgb_early_stop: int = 20
    lgbm_n_est: int = 300; lgbm_depth: int = 4; lgbm_lr: float = 0.05; lgbm_early_stop: int = 20
    lr_C: float = 1.0; lr_max_iter: int = 2000
    rf_n_est: int = 300; rf_depth: int | None = None; rf_min_leaf: int = 1
    et_n_est: int = 300; et_depth: int | None = None
    cb_iterations: int = 300; cb_depth: int = 4; cb_lr: float = 0.05; cb_early_stop: int = 20
    gb_n_est: int = 200; gb_depth: int = 3; gb_lr: float = 0.05
    dl_hidden: tuple = (512, 256, 128)
    dl_dropout: tuple = (0.3, 0.3, 0.2)
    dl_lr: float = 1e-3; dl_epochs: int = 100; dl_batch: int = 32
    dl_early_stop: int = 15; dl_weight_decay: float = 1e-4

    # soft-vote weights: SVM XGB LGBM LR RF ET CB GB MLP
    w_svm: float = 1.0; w_xgb: float = 1.0; w_lgbm: float = 1.0; w_lr: float = 1.0
    w_rf: float = 1.0; w_et: float = 1.0; w_cb: float = 1.0; w_gb: float = 1.0; w_mlp: float = 1.0

    train_csv: str = "VotingClassifier_v3_trainver3.csv"
    test_csv: str = "VotingClassifier_v3_testver3.csv"

    # reporting
    cons_thr: float = 0.60
    boot_B: int = 2000
    opt_seeds: tuple = (0, 1, 2)
    n_random_w: int = 200
    var_grid: tuple = (0.0, 0.05, 0.10, 0.25, 0.50)
    padj_grid: tuple = (0.001, 0.01, 0.05, 0.10)
    beeswarm_models: tuple = ("XGB", "LR")        # [18]
    top_n_genes: int = 15

    run_ablation: bool = True
    run_shap: bool = True
    run_optimizer: bool = True
    run_stability: bool = True
    run_timing: bool = True
    run_sensitivity: bool = True
    run_top15: bool = True

    data_dir: str = os.environ.get("TEP_DATA_DIR", (
        r"<LOCAL_PATH>"
        r"\Gene Expression Omnibus (GEO) Dataset GSE68086"
        r"\python_desque2_lung\Binary\data"))
    out_dir: str = ""


CFG = Config()
CFG.out_dir = os.path.join(CFG.data_dir, "TEP_VOTE_PYDESEQ2_CVver6")
BASE_SEED = CFG.seed
if not np.isclose(CFG.svm_C, CFG.published_svm_C):
    raise ValueError("SVM C provenance mismatch: reconcile code, saved model, and manuscript before running")
REP_DIR = os.path.join(CFG.out_dir, "report_ver_6")
RUN_OPTIONAL_POSTRUN_SECTIONS = False  # Set True only to run the inherited supplementary analyses below.
MODEL_NAMES = ["SVM", "XGB", "LGBM", "LR", "RF", "ET", "CB", "GB", "MLP"]
WEIGHTS = [CFG.w_svm, CFG.w_xgb, CFG.w_lgbm, CFG.w_lr, CFG.w_rf, CFG.w_et, CFG.w_cb, CFG.w_gb, CFG.w_mlp]
DISPLAY = {"SVM": "SVM", "XGB": "XGBoost", "LGBM": "LightGBM", "LR": "Logistic Regression",
           "RF": "Random Forest", "ET": "Extra Trees", "CB": "CatBoost", "GB": "Gradient Boosting",
           "MLP": "Deep MLP", "LDA": "LDA", "ANN": "ANN", "TEP-VOTE": "TEP-VOTE"}
TABLE_ORDER = ["MLP", "XGB", "SVM", "CB", "LGBM", "GB", "LR", "ET", "RF", "LDA", "ANN", "TEP-VOTE"]
METRIC_COLS = ["Acc", "Sens", "Spec", "Prec", "F1", "AUC"]
EXTRA_COLS = ["BalAcc", "FPR", "FNR", "NPV", "MCC", "AUPRC"]          # [12] MCC is on the -1..1 scale
CV_COLS = METRIC_COLS + ["BalAcc", "MCC", "AUPRC"]
BOOT_KEYS = ["Acc", "Sens", "Spec", "Prec", "NPV", "F1", "AUC", "AUPRC", "BalAcc", "MCC", "FPR", "FNR"]
ABL = {"imbalance": True}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log = logging.getLogger("tepvote")

# [17] numbers from the OLD manuscript tables to test for arithmetic feasibility (edit / extend freely)
LEGACY_REPORTED = {"TEP-VOTE (old Table 5)": {"Sens": 89.32, "Spec": 96.87, "Acc": 92.55}}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_versions(path):
    import importlib.metadata as md
    pk = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "catboost",
          "pydeseq2", "shap", "torch", "statsmodels", "matplotlib", "seaborn"]
    lines = [f"python {platform.python_version()} | {platform.platform()}"]
    for p in pk:
        try:
            lines.append(f"{p}=={md.version(p)}")
        except Exception:
            lines.append(f"{p}: not found")
    open(path, "w").write("\n".join(lines))
    print("\n".join(lines))


def dump_hyperparameters(path):
    """[16] every hyper-parameter is fixed (NO tuning is performed). This file documents that."""
    d = {k: str(v) for k, v in asdict(CFG).items() if k not in ("data_dir", "out_dir", "project_root")}
    pd.Series(d, name="value").to_csv(path)


# ══════════════════════════════════════════════════════════════════════════
# [2] NORMALISATION + DESEQ2 + VST + FEATURE REPRESENTATION
# ══════════════════════════════════════════════════════════════════════════
def fit_norm(train_counts: pd.DataFrame):
    keep = train_counts.columns[(train_counts == 0).mean(axis=0) <= CFG.zero_frac]
    c = train_counts[keep]
    log_gm = np.log(c.where(c > 0)).mean(axis=0, skipna=True)
    return {"cols": list(keep), "log_gm": log_gm}


def vst_closed_form(q, a0, a1):
    return np.log2((1.0 + a1 + 2.0 * a0 * q + 2.0 * np.sqrt(a0 * q * (1.0 + a1 + a0 * q))) / (4.0 * a0))


def apply_vst(counts: pd.DataFrame, norm) -> pd.DataFrame:
    c = counts[norm["cols"]]
    lr = np.log(c.where(c > 0)).sub(norm["log_gm"], axis=1)
    sf = np.exp(lr.median(axis=1, skipna=True))
    q = c.div(sf, axis=0).to_numpy(float)
    a0, a1 = norm["trend"]
    return pd.DataFrame(vst_closed_form(q, a0, a1), index=c.index, columns=c.columns)


def _trend_coeffs(dds):
    tc = getattr(dds, "uns", {}).get("trend_coeffs", None)
    if tc is None:
        raise RuntimeError("PyDESeq2 did not store uns['trend_coeffs'] (dispersion trend not 'parametric', "
                           "or an incompatible pydeseq2 version). Try: pip install -U pydeseq2")
    try:
        a0, a1 = float(tc["a0"]), float(tc["a1"])
    except Exception:
        arr = np.asarray(tc, float).ravel()
        a0, a1 = float(arr[0]), float(arr[1])
    if not (np.isfinite(a0) and np.isfinite(a1) and a0 > 0):
        raise RuntimeError(f"Invalid dispersion-trend coefficients a0={a0}, a1={a1}")
    return a0, a1


def run_deseq2(counts_df: pd.DataFrame, labels: np.ndarray):
    for n in ["pydeseq2", "pydeseq2.dds", "pydeseq2.ds"]:
        logging.getLogger(n).setLevel(logging.WARNING)
    counts = counts_df.astype(int).copy()
    counts.index = [f"s{i}" for i in range(len(counts))]
    counts = counts.loc[:, counts.sum(axis=0) > 0]
    meta = pd.DataFrame({"condition": pd.Categorical(np.where(labels == 1, "cancer", "control"),
                                                      categories=["control", "cancer"])},
                        index=counts.index)
    dds = DeseqDataSet(counts=counts, metadata=meta, design="~ condition", refit_cooks=True, quiet=True)
    dds.deseq2()
    a0, a1 = _trend_coeffs(dds)
    log.info(f"dispersion trend: a0={a0:.5f}, a1={a1:.5f}")
    st = DeseqStats(dds, contrast=["condition", "cancer", "control"], quiet=True)
    st.summary()
    return st.results_df.dropna(subset=["padj", "log2FoldChange"]), (a0, a1)


def select_deg(res, padj=None, lfc=None, max_genes="cfg"):
    padj = CFG.deg_padj if padj is None else padj
    lfc = CFG.deg_lfc if lfc is None else lfc
    max_genes = CFG.deg_max if max_genes == "cfg" else max_genes
    sig = res[(res["padj"] < padj) & (res["log2FoldChange"].abs() > lfc)].sort_values("padj")
    g = sig.index.tolist()
    return g[:max_genes] if max_genes else g


def build_representation(train_counts, y, other_counts, use_deg=True, rank_by="anova", deg=None):
    norm = fit_norm(train_counts)
    if deg is None:
        deg = run_deseq2(train_counts[norm["cols"]].reset_index(drop=True), y)
    res, trend = deg
    norm["trend"] = trend
    Ltr = apply_vst(train_counts, norm)
    Lo = [apply_vst(c, norm) for c in other_counts]
    genes = [g for g in select_deg(res) if g in Ltr.columns] if use_deg else list(Ltr.columns)
    var = Ltr[genes].var(ddof=1)
    genes = [g for g in genes if var[g] >= CFG.var_min]
    if not genes:
        raise RuntimeError("No genes left after DEG + variance filter")
    Xg = Ltr[genes].to_numpy(float)
    F, _ = f_classif(Xg, y)
    F = np.nan_to_num(F)
    order = np.argsort(-F, kind="stable") if rank_by == "anova" else np.arange(len(genes))
    genes = [genes[i] for i in order]
    sc = StandardScaler().fit(Xg[:, order])
    return {"genes": genes, "Xtr": sc.transform(Xg[:, order]),
            "Xo": [sc.transform(L[genes].to_numpy(float)) for L in Lo],
            "scaler": sc, "norm": norm, "res": res, "trend": trend, "F": pd.Series(F[order], index=genes)}


def make_sig(seed, n):
    return (seed, CFG.n_splits, CFG.zero_frac, CFG.var_min, CFG.deg_padj, CFG.deg_lfc, CFG.deg_max, n, "vst_v1")


def get_preprocessing(X_train, y_tr, X_test, seed, full):
    """Per-fold DESeq2 + VST + ANOVA ordering for one seed (cached). full=True also fits the full-training rep."""
    folds_idx = list(StratifiedKFold(n_splits=CFG.n_splits, shuffle=True, random_state=seed).split(X_train, y_tr))
    sig = make_sig(seed, len(y_tr))
    path = os.path.join(CFG.out_dir, "prep_cache.pkl" if seed == BASE_SEED else f"prep_cache_s{seed}.pkl")
    if CFG.resume and os.path.exists(path):
        c = pickle.load(open(path, "rb"))
        if c.get("sig") == sig and (not full or c.get("rep") is not None):
            log.info(f"Loaded cached preprocessing (seed {seed})")
            return c["reps"], c["rep"], c["deg_rec"], folds_idx
    reps, deg_rec = {}, []
    for f, (tr, va) in enumerate(folds_idx, 1):
        t0 = time.time()
        reps[f] = build_representation(X_train.iloc[tr], y_tr[tr], [X_train.iloc[va]])
        n_deg = len(select_deg(reps[f]["res"]))
        deg_rec.append({"seed": seed, "fold": f, "n_deg": n_deg, "n_after_var_filter": len(reps[f]["genes"]),
                        "vst_a0": reps[f]["trend"][0], "vst_a1": reps[f]["trend"][1],
                        "genes": ",".join(reps[f]["genes"])})
        print(f"  seed {seed} fold {f}: {n_deg} DEGs -> {len(reps[f]['genes'])} after variance filter ({time.time() - t0:.0f}s)")
    rep = build_representation(X_train, y_tr, [X_test]) if full else None
    pickle.dump({"sig": sig, "reps": reps, "rep": rep, "deg_rec": deg_rec}, open(path, "wb"))
    return reps, rep, deg_rec, folds_idx


# ══════════════════════════════════════════════════════════════════════════
# [3] METRICS + MODEL FACTORIES
# ══════════════════════════════════════════════════════════════════════════
def soft_vote(probs, weights):
    w = np.asarray(weights, float); w = w / w.sum()
    return sum(p * wi for p, wi in zip(probs, w))


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.isfinite(thr)
    return float(thr[ok][np.argmax((tpr - fpr)[ok])])


def lofo_thresholds(y, p, folds_idx):
    """Threshold for outer fold f is fitted on the OOF predictions of the OTHER folds."""
    vec, per = np.zeros(len(y)), []
    for f, (_, va) in enumerate(folds_idx):
        others = np.concatenate([folds_idx[j][1] for j in range(len(folds_idx)) if j != f])
        t = youden_threshold(y[others], p[others])
        vec[va] = t; per.append(t)
    return vec, per


def metrics_at(y, p, thr):
    """[12] adds FPR, FNR, NPV, MCC (-1..1), AUPRC (%). thr may be scalar or per-sample vector."""
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return {"Acc": 100 * (tp + tn) / (tp + tn + fp + fn), "Sens": 100 * sens, "Spec": 100 * spec,
            "Prec": 100 * prec, "F1": 100 * 2 * tp / max(2 * tp + fp + fn, 1),
            "AUC": 100 * roc_auc_score(y, p), "BalAcc": 50 * (sens + spec),
            "FPR": 100 * (1 - spec), "FNR": 100 * (1 - sens), "NPV": 100 * npv, "MCC": mcc,
            "AUPRC": 100 * average_precision_score(y, p),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn, "thr": thr}


def _smote(X, y):
    if not ABL["imbalance"]:
        return X, y
    return SMOTE(k_neighbors=CFG.smote_k, random_state=CFG.seed).fit_resample(X, y)


def _split(X, y, frac=0.15):
    return train_test_split(X, y, test_size=frac, stratify=y, random_state=CFG.seed)


def _smote_split(X, y):
    Xs, Xv, ys, yv = _split(X, y)
    Xs, ys = _smote(Xs, ys)
    return Xs, ys, Xv, yv


def fit_svm(X, y):
    Xs, ys = _smote(X, y)
    return SVC(kernel="rbf", C=CFG.svm_C, gamma=CFG.svm_gamma, probability=True,
               random_state=CFG.seed).fit(Xs, ys)


def fit_xgb(X, y):
    Xs, Xv, ys, yv = _split(X, y)
    spw = float((ys == 0).sum() / max((ys == 1).sum(), 1)) if ABL["imbalance"] else 1.0
    m = XGBClassifier(n_estimators=CFG.xgb_n_est, max_depth=CFG.xgb_depth, learning_rate=CFG.xgb_lr,
                      scale_pos_weight=spw, eval_metric="logloss",
                      early_stopping_rounds=CFG.xgb_early_stop, random_state=CFG.seed, n_jobs=-1)
    return m.fit(Xs, ys, eval_set=[(Xv, yv)], verbose=False)


def fit_lgbm(X, y):
    Xs, Xv, ys, yv = _split(X, y)
    m = LGBMClassifier(n_estimators=CFG.lgbm_n_est, max_depth=CFG.lgbm_depth, learning_rate=CFG.lgbm_lr,
                       is_unbalance=ABL["imbalance"], random_state=CFG.seed, n_jobs=-1, verbose=-1)
    return m.fit(Xs, ys, eval_set=[(Xv, yv)],
                 callbacks=[lgb.early_stopping(CFG.lgbm_early_stop, verbose=False), lgb.log_evaluation(-1)])


def fit_lr(X, y):
    Xs, ys = _smote(X, y)
    return LogisticRegression(solver="liblinear", penalty="l2", C=CFG.lr_C, max_iter=CFG.lr_max_iter,
                              random_state=CFG.seed).fit(Xs, ys)


def fit_rf(X, y):
    Xs, ys = _smote(X, y)
    return RandomForestClassifier(n_estimators=CFG.rf_n_est, max_depth=CFG.rf_depth,
                                  min_samples_leaf=CFG.rf_min_leaf, random_state=CFG.seed,
                                  n_jobs=-1).fit(Xs, ys)


def fit_et(X, y):
    Xs, ys = _smote(X, y)
    return ExtraTreesClassifier(n_estimators=CFG.et_n_est, max_depth=CFG.et_depth,
                                random_state=CFG.seed, n_jobs=-1).fit(Xs, ys)


def fit_cb(X, y):
    Xs, Xv, ys, yv = _split(X, y)
    m = CatBoostClassifier(iterations=CFG.cb_iterations, depth=CFG.cb_depth, learning_rate=CFG.cb_lr,
                           auto_class_weights="Balanced" if ABL["imbalance"] else None,
                           eval_metric="AUC", early_stopping_rounds=CFG.cb_early_stop,
                           random_seed=CFG.seed, verbose=False, thread_count=-1)
    return m.fit(Xs, ys, eval_set=(Xv, yv))


def fit_gb(X, y):
    Xs, ys = _smote(X, y)
    return GradientBoostingClassifier(n_estimators=CFG.gb_n_est, max_depth=CFG.gb_depth,
                                      learning_rate=CFG.gb_lr, random_state=CFG.seed).fit(Xs, ys)


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        layers, prev = [], in_dim
        for h, dr in zip(hidden, dropout):
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dr)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(1)


def _adam(params):
    return torch.optim.Adam(params, lr=CFG.dl_lr, weight_decay=CFG.dl_weight_decay)


class MLPWrapper:
    def __init__(self, in_dim):
        self.in_dim, self.model = in_dim, None

    def fit(self, X, y, Xv_np, yv, pos_weight, make_opt=None, seed=None):
        torch.manual_seed(CFG.seed if seed is None else seed)
        self.model = _MLP(self.in_dim, CFG.dl_hidden, CFG.dl_dropout).to(DEVICE)
        opt = (make_opt or _adam)(self.model.parameters())
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE))
        Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        yt = torch.tensor(y, dtype=torch.float32, device=DEVICE)
        Xv = torch.tensor(Xv_np, dtype=torch.float32, device=DEVICE)
        loader = DataLoader(TensorDataset(Xt, yt), batch_size=CFG.dl_batch, shuffle=True)
        best, pat, state = -float("inf"), 0, None
        for _ in range(CFG.dl_epochs):
            self.model.train()
            for xb, yb in loader:
                if len(xb) < 2:
                    continue
                opt.zero_grad()
                crit(self.model.net(xb).squeeze(1), yb).backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                vp = self.model(Xv).cpu().numpy()
            try:
                va = roc_auc_score(yv, vp)
            except Exception:
                va = 0.0
            if va > best:
                best, pat = va, 0
                state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                pat += 1
                if pat >= CFG.dl_early_stop:
                    break
        if state is None:
            raise RuntimeError("MLP checkpoint was not created")
        self.model.load_state_dict(state)
        return self

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            p = self.model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        return np.column_stack([1 - p, p])


def fit_mlp(X, y, make_opt=None, seed=None):
    Xs, ys, Xv, yv = _smote_split(X, y)
    pw = float((ys == 0).sum() / max((ys == 1).sum(), 1)) if ABL["imbalance"] else 1.0
    return MLPWrapper(X.shape[1]).fit(Xs, ys, Xv, yv, pw, make_opt, seed)


def fit_lda(X, y):
    Xs, ys = _smote(X, y)
    return LinearDiscriminantAnalysis().fit(Xs, ys)


def fit_ann(X, y, solver="adam", seed=None):
    Xs, ys = _smote(X, y)
    return MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", solver=solver, alpha=1e-3,
                         batch_size=64, learning_rate_init=0.01, max_iter=800,
                         random_state=CFG.seed if seed is None else seed).fit(Xs, ys)


FIT_FNS = {"SVM": fit_svm, "XGB": fit_xgb, "LGBM": fit_lgbm, "LR": fit_lr, "RF": fit_rf,
           "ET": fit_et, "CB": fit_cb, "GB": fit_gb, "MLP": fit_mlp}
FIT_ALL = {**FIT_FNS, "LDA": fit_lda, "ANN": fit_ann}


def fit_all(X, y):
    return {n: FIT_FNS[n](X, y) for n in MODEL_NAMES}


def oof_nested(reps, y, folds_idx, k, fit_fns=None):
    """OOF probabilities where each fold uses ITS OWN gene list / normalisation, at a FIXED k."""
    fit_fns = fit_fns or FIT_FNS
    oof = {n: np.full(len(y), np.nan) for n in fit_fns}
    for f, (tr, va) in enumerate(folds_idx, 1):
        r = reps[f]; kk = min(k, r["Xtr"].shape[1])
        for n, fn in fit_fns.items():
            oof[n][va] = fn(r["Xtr"][:, :kk], y[tr]).predict_proba(r["Xo"][0][:, :kk])[:, 1]
    return oof


def oof_fixed(X, y, folds_idx, fit_fns=None):
    """OOF on one fixed matrix. NON-NESTED: X's genes were chosen using all training labels [7]."""
    fit_fns = fit_fns or FIT_FNS
    oof = {n: np.full(len(y), np.nan) for n in fit_fns}
    for tr, va in folds_idx:
        for n, fn in fit_fns.items():
            oof[n][va] = fn(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return oof


# ── nested-k: k is selected INSIDE each outer training fold ─────────────
def inner_select_k(y_o, splits, k_grid, models):
    scores = {}
    for k in k_grid:
        oofk = {n: np.full(len(y_o), np.nan) for n in models}
        for Xa, Xb, ia, ib in splits:
            kk = min(k, Xa.shape[1])
            for n in models:
                oofk[n][ib] = FIT_FNS[n](Xa[:, :kk], y_o[ia]).predict_proba(Xb[:, :kk])[:, 1]
        p = soft_vote([oofk[n] for n in models], [1.0] * len(models))
        scores[k] = roc_auc_score(y_o, p)
    top = max(scores.values())
    return min(k for k, v in scores.items() if v >= top - 1e-12), scores


def nested_k_cv(X_train, y, folds_idx, reps, k_grid, cache_path, sig):
    """Outer fold: pick k by inner CV on that fold's training samples only, refit, predict the outer fold.
    inner_full=True  -> DESeq2 + ANOVA are rebuilt on every inner-train split (fully nested; no outer-fold
                        information, including the outer fold's gene ranking, reaches the inner validation data).
    inner_full=False -> only k is nested; the outer fold's gene ranking is reused (state this in Methods)."""
    key = (sig, "nk_v2", CFG.inner_splits, CFG.inner_k_stride, tuple(CFG.inner_models),
           CFG.inner_full, tuple(k_grid))
    if CFG.resume and os.path.exists(cache_path):
        c = pickle.load(open(cache_path, "rb"))
        if c.get("key") == key:
            log.info("Loaded cached nested-k CV")
            return c["oof"], c["chosen"]
    oof = {n: np.full(len(y), np.nan) for n in FIT_ALL}
    chosen = []
    for f, (tr, va) in enumerate(folds_idx, 1):
        t0 = time.time()
        r, y_o = reps[f], y[tr]
        inner = list(StratifiedKFold(CFG.inner_splits, shuffle=True, random_state=CFG.seed + f)
                     .split(np.zeros(len(tr)), y_o))
        splits = []
        for ia, ib in inner:
            if CFG.inner_full:
                ri = build_representation(X_train.iloc[tr[ia]], y_o[ia], [X_train.iloc[tr[ib]]])
                splits.append((ri["Xtr"], ri["Xo"][0], ia, ib))
            else:
                splits.append((r["Xtr"][ia], r["Xtr"][ib], ia, ib))
        k_star, sc = inner_select_k(y_o, splits, k_grid, CFG.inner_models)
        kk = min(k_star, r["Xtr"].shape[1])
        for n, fn in FIT_ALL.items():
            oof[n][va] = fn(r["Xtr"][:, :kk], y_o).predict_proba(r["Xo"][0][:, :kk])[:, 1]
        chosen.append({"fold": f, "k_selected": k_star, "inner_auc": sc[k_star]})
        print(f"  outer fold {f}: inner CV picked k={k_star} (inner AUC {sc[k_star]:.4f}) [{time.time() - t0:.0f}s]")
    chosen = pd.DataFrame(chosen)
    pickle.dump({"key": key, "oof": oof, "chosen": chosen}, open(cache_path, "wb"))
    return oof, chosen


def repeated_nested_cv(X_train, y_tr, k_grid, base_oof, base_folds):
    """[15] Repeat the full nested-k CV with different seeds (new folds, new inner splits, new model seeds)."""
    seeds = (BASE_SEED,) + tuple(s for s in CFG.repeat_seeds if s != BASE_SEED)
    rows, per_seed_chosen = [], []
    for s in seeds:
        if s == BASE_SEED:
            oof, folds_s, chosen = base_oof, base_folds, None
        else:
            old = CFG.seed
            CFG.seed = s; seed_everything(s)
            try:
                reps_s, _, _, folds_s = get_preprocessing(X_train, y_tr, None, s, False)
                oof, chosen = nested_k_cv(X_train, y_tr, folds_s, reps_s, k_grid,
                                          os.path.join(CFG.out_dir, f"nested_k_cache_s{s}.pkl"),
                                          make_sig(s, len(y_tr)))
            finally:
                CFG.seed = old; seed_everything(old)
        p = soft_vote([oof[n] for n in MODEL_NAMES], WEIGHTS)
        thr_vec, _ = lofo_thresholds(y_tr, p, folds_s)
        m = metrics_at(y_tr, p, thr_vec)
        rows.append({"seed": s, **{c: m[c] for c in CV_COLS}})
        if chosen is not None:
            per_seed_chosen.append(chosen.assign(seed=s))
    df = pd.DataFrame(rows).set_index("seed")
    summ = pd.DataFrame({"mean": df.mean(), "SD": df.std(ddof=1)}).T if len(df) > 1 else df.copy()
    return df, summ, (pd.concat(per_seed_chosen) if per_seed_chosen else None)


# ══════════════════════════════════════════════════════════════════════════
# [4] STATS: bootstrap CI + DeLong + Wilson + McNemar
# ══════════════════════════════════════════════════════════════════════════
def bootstrap_auc_ci(y_true, y_score, B=2000, seed=42):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    aucs = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def bootstrap_metric_ci(y, p, thr, B=2000, seed=42):
    """[13] Stratified bootstrap percentile CIs for every metric at a FIXED threshold (taken from training)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = metrics_at(y[idx], p[idx], thr)
        draws.append([m[k] for k in BOOT_KEYS])
    lo, hi = np.percentile(np.asarray(draws, float), [2.5, 97.5], axis=0)
    return {k: (lo[i], hi[i]) for i, k in enumerate(BOOT_KEYS)}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar_exact(y, yhat1, yhat2):
    c1, c2 = (yhat1 == y), (yhat2 == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    n = b + c
    return b, c, (1.0 if n == 0 else float(stats.binomtest(min(b, c), n, 0.5).pvalue))


def delong_roc_test(y_true, p1, p2):
    y_true, p1, p2 = np.asarray(y_true), np.asarray(p1), np.asarray(p2)
    pos, neg = y_true == 1, y_true == 0
    m, n = pos.sum(), neg.sum()

    def comp(p):
        x, y = p[pos], p[neg]
        psi = (x[:, None] > y[None, :]).astype(float) + 0.5 * (x[:, None] == y[None, :])
        return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)

    a1, v10_1, v01_1 = comp(p1)
    a2, v10_2, v01_2 = comp(p2)
    cov = np.cov(np.vstack([v10_1, v10_2]), ddof=1) / m + np.cov(np.vstack([v01_1, v01_2]), ddof=1) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return a1, a2, np.nan, np.nan
    z = (a1 - a2) / np.sqrt(var)
    return a1, a2, z, 2 * stats.norm.sf(abs(z))


def feasible_rate(pct, n, tol=0.006):
    """[17] Can `pct` (rounded to 2 dp) be produced by ANY integer count out of n?"""
    return any(abs(100 * k / n - pct) <= tol for k in range(n + 1))


def check_legacy(y, reported):
    n_pos, n_neg, n = int((y == 1).sum()), int((y == 0).sum()), len(y)
    print(f"\n[CHECK] test set here: n={n} ({n_pos} positive / {n_neg} negative)")
    for model, d in reported.items():
        for key, den, lab in (("Sens", n_pos, "positives"), ("Spec", n_neg, "negatives"), ("Acc", n, "all samples")):
            if key in d:
                ok = feasible_rate(d[key], den)
                print(f"  {model:26s} {key:4s}={d[key]:6.2f}%  out of {den:4d} {lab}: "
                      f"{'feasible' if ok else 'IMPOSSIBLE with this test set -> regenerate this table'}")


# ══════════════════════════════════════════════════════════════════════════
# [5] SHAP helpers
# ══════════════════════════════════════════════════════════════════════════
TREE_MODELS, LINEAR_MODELS, KERNEL_MODELS = {"XGB", "LGBM", "RF", "ET", "CB", "GB"}, {"LR"}, {"SVM", "MLP"}


def _pos_signed(sv, nf):
    """Signed SHAP matrix (n_samples x nf) for the positive class, whatever shape SHAP returns."""
    sv = sv.values if hasattr(sv, "values") else sv
    if isinstance(sv, list) and len(sv) == 2:
        sv = np.asarray(sv[1])
    else:
        sv = np.asarray(sv)
        if sv.ndim == 3 and sv.shape[0] == 2 and sv.shape[-1] == nf:
            sv = sv[1]
        elif sv.ndim == 3 and sv.shape[-1] == 2 and sv.shape[1] == nf:
            sv = sv[:, :, 1]
        elif not (sv.ndim == 2 and sv.shape[-1] == nf):
            raise ValueError(f"Unexpected SHAP shape {sv.shape}")
    return sv.astype(float)


def _pos_shap(sv, nf):
    return np.abs(_pos_signed(sv, nf)).mean(axis=0)


def _raw_shap(name, model, X_bg, X_eval):
    if name in TREE_MODELS:
        return shap.TreeExplainer(model).shap_values(X_eval), X_eval
    if name in LINEAR_MODELS:
        masker = shap.maskers.Independent(X_bg, max_samples=100)
        return shap.LinearExplainer(model, masker).shap_values(X_eval), X_eval
    rng = np.random.default_rng(0)
    bg = shap.kmeans(X_bg[rng.choice(len(X_bg), min(40, len(X_bg)), replace=False)], 10)
    ev = X_eval[rng.choice(len(X_eval), min(60, len(X_eval)), replace=False)]
    ex = shap.KernelExplainer(lambda x: model.predict_proba(x)[:, 1], bg)
    sv = np.asarray(ex.shap_values(ev, nsamples=100, silent=True))
    if sv.ndim == 3:
        sv = sv[0]
    return sv, ev


def shap_importance(name, model, X_bg, X_eval, nf):
    sv, _ = _raw_shap(name, model, X_bg, X_eval)
    return _pos_shap(sv, nf)


def cv_shap(X, y, names, folds_idx):
    per_fold = []
    for k, (tr, va) in enumerate(tqdm(folds_idx, desc="SHAP folds")):
        d = {}
        for n in MODEL_NAMES:
            try:
                d[n] = shap_importance(n, FIT_FNS[n](X[tr], y[tr]), X[tr], X[va], X.shape[1])
            except Exception as e:
                print(f"[WARN] fold {k} {n}: {e} -> zeros")
                d[n] = np.zeros(X.shape[1])
        per_fold.append(pd.DataFrame(d, index=names))
    return sum(per_fold) / len(per_fold), per_fold


def shap_beeswarm(models, X_bg, X_eval, names):
    """[18] Signed SHAP summary (beeswarm) for the chosen models on the held-out set + direction table."""
    nf = len(names)
    for n in CFG.beeswarm_models:
        if n not in models:
            continue
        try:
            sv_raw, X_used = _raw_shap(n, models[n], X_bg, X_eval)
            sv = _pos_signed(sv_raw, nf)
            plt.figure(figsize=(8, 7))
            shap.summary_plot(sv, X_used, feature_names=list(names), max_display=20, show=False)
            plt.title(f"SHAP summary, {DISPLAY[n]} (held-out test; positive = toward NSCLC)")
            plt.tight_layout()
            plt.savefig(os.path.join(REP_DIR, f"shap_beeswarm_{n}.png"), dpi=300, bbox_inches="tight")
            plt.savefig(os.path.join(REP_DIR, f"shap_beeswarm_{n}.pdf"), bbox_inches="tight"); plt.close()
            ma = np.abs(sv).mean(axis=0)
            rho = [spearmanr(X_used[:, j], sv[:, j])[0] if np.std(sv[:, j]) > 0 else np.nan for j in range(nf)]
            d = pd.DataFrame({"gene": names, "mean_abs_shap": ma, "spearman_value_vs_shap": rho})
            d["direction"] = np.where(d["spearman_value_vs_shap"] > 0, "higher expr -> NSCLC", "higher expr -> control")
            d.sort_values("mean_abs_shap", ascending=False).to_csv(
                os.path.join(REP_DIR, f"shap_direction_{n}.csv"), index=False)
        except Exception as e:
            print(f"[WARN] beeswarm {n} failed: {e}")


def norm_cols(df):
    out = df.copy()
    for c in out.columns:
        lo, hi = out[c].min(), out[c].max()
        out[c] = 0.0 if hi == lo else (out[c] - lo) / (hi - lo)
    return out


def rank01(df):
    return df.rank(method="average").sub(1).div(len(df) - 1)


def weight_by_auc(norm_imp, auc_per_model, floor=0.5):
    aucs = pd.Series(auc_per_model, dtype=float)
    rng_ = aucs.max() - aucs.min()
    scaled = pd.Series(1.0, index=aucs.index) if rng_ < 1e-9 else floor + (1 - floor) * (aucs - aucs.min()) / rng_
    w = norm_imp.copy()
    for col in w.columns:
        w[col] = w[col] * scaled.get(col, 1.0)
    return norm_cols(w)


def plot_consensus_heatmap(norm_imp, top_n=30, save_path=None,
                           title="Performance-Weighted Gene Consensus\n(Weights based on nested-k CV AUC)"):
    df = norm_imp.copy()
    if top_n is not None:
        df = df.loc[df.mean(axis=1).sort_values(ascending=False).head(top_n).index]
    plt.figure(figsize=(1.3 * df.shape[1] + 3, 0.35 * df.shape[0] + 2))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="YlGnBu", cbar_kws={"label": "Normalized Importance"},
                linewidths=0.4, linecolor="white")
    plt.title(title); plt.xlabel("Model Name (Weighted by AUC)"); plt.ylabel("Gene Name"); plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    return df


def plot_cm(ax, y_true, p, thr, title):
    cm = confusion_matrix(y_true, (p >= thr).astype(int), labels=[0, 1])
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)", ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"]); ax.set_title(title)


def roc_pr_all(preds, y, title, stem):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    cmap = plt.get_cmap("tab20")
    for i, n in enumerate(TABLE_ORDER):
        p, vote = preds[n], n == "TEP-VOTE"
        kw = dict(color="black" if vote else cmap(i), lw=3 if vote else 1.4, ls="-" if vote or i % 2 == 0 else "--")
        fpr, tpr, _ = roc_curve(y, p); a1.plot(fpr, tpr, label=f"{DISPLAY[n]} ({roc_auc_score(y, p):.3f})", **kw)
        pr, rc, _ = precision_recall_curve(y, p); a2.plot(rc, pr, label=f"{DISPLAY[n]} ({average_precision_score(y, p):.3f})", **kw)
    a1.plot([0, 1], [0, 1], color="gray", ls=":"); a2.axhline(float(np.mean(y)), color="gray", ls=":")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC: {title}")
    a2.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall: {title}")
    a1.legend(loc="lower right", fontsize=7); a2.legend(loc="lower left", fontsize=7)
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(REP_DIR, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(REP_DIR, f"{stem}.pdf")); plt.close(fig)


def latex_rows(df, cols):
    for name, r in df.iterrows():
        print(f"{name:22s} & " + " & ".join(f"{r[c]:.2f}" for c in cols) + " \\\\")


def confusion_table(y, preds, thrs):
    """[17] TP/TN/FP/FN for every model, with denominators checked."""
    rows = {}
    for n in TABLE_ORDER:
        m = metrics_at(y, preds[n], thrs[n])
        rows[DISPLAY[n]] = {k: int(m[k]) for k in ("TP", "TN", "FP", "FN")}
    df = pd.DataFrame(rows).T
    df["n_pos"], df["n_neg"] = int((y == 1).sum()), int((y == 0).sum())
    assert ((df["TP"] + df["FN"]) == df["n_pos"]).all() and ((df["TN"] + df["FP"]) == df["n_neg"]).all()
    return df


# ══════════════════════════════════════════════════════════════════════════
# [6] TOP-15 GENE ANALYSIS (DE table, per-gene ROC, correlation, logistic regression)
# ══════════════════════════════════════════════════════════════════════════
def fit_logit_with_fallback(Ztr, y, B=500, seed=0):
    """[11] Unpenalised ML logistic regression if it converges without separation; otherwise
    ridge logistic regression with bootstrap CIs (statsmodels' fit_regularized has no conf_int)."""
    Xm = sm.add_constant(Ztr)
    fit, ok = None, False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            fit = sm.Logit(y, Xm).fit(disp=0, maxiter=200)
            sep = any("separation" in str(x.message).lower() for x in w)
            ok = bool(fit.mle_retvals.get("converged", True)) and not sep and bool(np.all(np.isfinite(fit.bse)))
        except Exception as e:
            print(f"[WARN] ML logistic fit failed: {e}")
    if ok:
        ci = fit.conf_int()
        tab = pd.DataFrame({"OR_per_SD": np.exp(fit.params), "CI_low": np.exp(ci[0]), "CI_high": np.exp(ci[1]),
                            "p_value": fit.pvalues}).drop(index="const")
        return tab, (lambda Z: np.asarray(fit.predict(sm.add_constant(Z, has_constant="add")))), \
            "unpenalised ML logistic regression", Xm
    print("[WARN] ML fit unusable (separation / non-convergence) -> ridge logistic + bootstrap CIs")
    A = Ztr.to_numpy(float)
    lr = LogisticRegression(penalty="l2", C=1.0, max_iter=5000).fit(A, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        boots.append(LogisticRegression(penalty="l2", C=1.0, max_iter=5000).fit(A[i], y[i]).coef_[0])
    boots = np.asarray(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    pv = np.maximum(2 * np.minimum((boots > 0).mean(0), (boots < 0).mean(0)), 1.0 / len(boots))
    tab = pd.DataFrame({"OR_per_SD": np.exp(lr.coef_[0]), "CI_low": np.exp(lo), "CI_high": np.exp(hi),
                        "p_value": pv}, index=Ztr.columns)
    return tab, (lambda Z: lr.predict_proba(np.asarray(Z, float))[:, 1]), \
        "ridge logistic regression (bootstrap CIs, approximate p)", Xm


def top15_analysis():
    out, rep_dir, B = CFG.out_dir, REP_DIR, CFG.boot_B
    prep = pickle.load(open(os.path.join(out, "prep_cache.pkl"), "rb"))
    res_full = prep["rep"]["res"]
    npz = np.load(os.path.join(out, "prepared", "ranked_full.npz"), allow_pickle=True)
    genes_all = list(npz["genes"])
    Vtr, Vte = pd.DataFrame(npz["Xtr_vst"], columns=genes_all), pd.DataFrame(npz["Xte_vst"], columns=genes_all)
    y_tr, y_te = npz["y_tr"].astype(int), npz["y_te"].astype(int)
    cons = pd.read_csv(os.path.join(rep_dir, "shap_consensus_genes.csv"), index_col=0)
    TOP_N = CFG.top_n_genes
    top = [g for g in cons.index if g in Vtr.columns][:TOP_N]
    if len(top) < TOP_N:
        w = pd.read_csv(os.path.join(rep_dir, "shap_weighted_importance.csv"), index_col=0).mean(axis=1)
        top += [g for g in w.sort_values(ascending=False).index if g not in top and g in Vtr.columns][:TOP_N - len(top)]
    print(f"\n{len(top)} top genes:", top)
    rng = np.random.default_rng(42)

    def boot_auc(y, s):
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); a = []
        for _ in range(B):
            i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            a.append(roc_auc_score(y[i], s[i]))
        return np.percentile(a, [2.5, 97.5])

    def youden(y, s):
        f, t, th = roc_curve(y, s); ok = np.isfinite(th)
        return th[ok][np.argmax((t - f)[ok])]

    def sens_spec(y, s, thr):
        p = s >= thr
        return 100 * (p & (y == 1)).sum() / (y == 1).sum(), 100 * (~p & (y == 0)).sum() / (y == 0).sum()

    rows = []
    for g in top:
        r = res_full.loc[g]
        sgn = 1 if r["log2FoldChange"] > 0 else -1
        s_tr, s_te = sgn * Vtr[g].to_numpy(), sgn * Vte[g].to_numpy()
        thr = youden(y_tr, s_tr)
        a_tr, a_te = roc_auc_score(y_tr, s_tr), roc_auc_score(y_te, s_te)
        lo_tr, hi_tr = boot_auc(y_tr, s_tr); lo_te, hi_te = boot_auc(y_te, s_te)
        se_te, sp_te = sens_spec(y_te, s_te, thr)
        rho, _ = spearmanr(Vte[g], y_te)
        p_mw = mannwhitneyu(Vte.loc[y_te == 1, g], Vte.loc[y_te == 0, g], alternative="two-sided").pvalue
        rows.append({"Gene": g, "Direction": "Up in NSCLC" if sgn > 0 else "Down in NSCLC",
                     "baseMean": r["baseMean"], "log2FC": r["log2FoldChange"], "lfcSE": r["lfcSE"],
                     "p_value": r["pvalue"], "padj_FDR": r["padj"],
                     # [10] genes were chosen using the TRAINING labels -> train columns are optimistic
                     "AUC_train_SELBIASED": a_tr, "AUC_train_SELBIASED_CI": f"{lo_tr:.3f}-{hi_tr:.3f}",
                     "AUC_test": a_te, "AUC_test_CI": f"{lo_te:.3f}-{hi_te:.3f}",
                     "Sens_test_%": se_te, "Spec_test_%": sp_te,
                     "Spearman_rho_test_vs_label": rho, "MannWhitney_p_test": p_mw})
    de = pd.DataFrame(rows).set_index("Gene")
    de["MannWhitney_FDR_test"] = multipletests(de["MannWhitney_p_test"], method="fdr_bh")[1]
    de.to_csv(os.path.join(rep_dir, "top15_DE_ROC_table.csv"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n===== TOP-15: DE + per-gene ROC =====\n"
          "NOTE: genes were selected with training labels -> report the TEST columns; *_train_SELBIASED are optimistic.")
    print(de.round(4).to_string())

    C = Vtr[top].corr(method="spearman"); C.to_csv(os.path.join(rep_dir, "top15_spearman_corr.csv"))
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(C, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=.3, cbar_kws={"label": "Spearman rho"})
    plt.title("Spearman correlation of the top-15 consensus genes (training VST)")
    plt.tight_layout(); plt.savefig(os.path.join(rep_dir, "top15_corr_heatmap.png"), dpi=300); plt.close()
    iu = np.triu_indices(len(top), 1)
    absC = np.abs(C.values)
    n_coll = int(((absC - np.eye(len(top))) >= 0.7).any(axis=1).sum())
    print(f"\nMedian |rho| between genes: {np.median(absC[iu]):.2f} | max |rho|: {absC[iu].max():.2f} | "
          f"genes with |rho|>=0.7 to another top gene: {n_coll}/{len(top)}")

    mu, sd = Vtr[top].mean(), Vtr[top].std(ddof=1)
    Ztr, Zte = (Vtr[top] - mu) / sd, (Vte[top] - mu) / sd
    orr, predict, method, Xm = fit_logit_with_fallback(Ztr, y_tr)
    orr["VIF"] = [variance_inflation_factor(Xm.values, i + 1) for i in range(len(top))]
    orr["FDR"] = multipletests(orr["p_value"].fillna(1.0), method="fdr_bh")[1]
    orr.to_csv(os.path.join(rep_dir, "top15_multivariable_logistic.csv"))
    p_te_lr = np.asarray(predict(Zte)); p_tr_lr = np.asarray(predict(Ztr))
    lo, hi = boot_auc(y_te, p_te_lr)
    print(f"\n===== MULTIVARIABLE LOGISTIC REGRESSION ({method}) =====\n"
          "NOTE: predictors were chosen with training labels -> ORs / p-values are post-selection (descriptive).")
    print(orr.round(4).to_string())
    print(f"15-gene logistic model: train AUC {roc_auc_score(y_tr, p_tr_lr):.4f} (optimistic) | "
          f"test AUC {roc_auc_score(y_te, p_te_lr):.4f} (95% CI {lo:.3f}-{hi:.3f})")

    o = orr.sort_values("OR_per_SD"); fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(o) + 1.8))
    ax.errorbar(o["OR_per_SD"], range(len(o)), xerr=[o["OR_per_SD"] - o["CI_low"], o["CI_high"] - o["OR_per_SD"]],
                fmt="s", color="black", capsize=3)
    ax.axvline(1, color="gray", ls="--"); ax.set_xscale("log"); ax.set_yticks(range(len(o))); ax.set_yticklabels(o.index)
    ax.set(xlabel="Adjusted odds ratio per 1 SD (95% CI, log scale)", title="Multivariable logistic regression, top-15 genes")
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(rep_dir, "top15_forest_OR.png"), dpi=300); plt.close(fig)

    # [18] SHAP limitation paragraph with the numbers filled in
    txt = (f"SHAP importance is a property of the fitted model, not a causal effect. Among the {len(top)} consensus genes, "
           f"{n_coll} have |Spearman rho| >= 0.7 with at least one other consensus gene (median pairwise |rho| = "
           f"{np.median(absC[iu]):.2f}), so credit can be split arbitrarily between correlated genes and the ranking of "
           f"individual genes should be read with caution. Importances were computed on cross-validation folds of a "
           f"gene set chosen with the full training labels, tree and kernel explainers use different baselines, and "
           f"KernelSHAP is approximate. Stability across folds is reported in stability_shap_rank.csv.")
    open(os.path.join(rep_dir, "shap_limitations_text.txt"), "w").write(txt)
    print("\nSaved top-15 outputs and shap_limitations_text.txt to", rep_dir)


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    seed_everything(CFG.seed)
    os.makedirs(CFG.out_dir, exist_ok=True); os.makedirs(REP_DIR, exist_ok=True)
    log.info(f"PyTorch MLP device: {DEVICE}")
    print_versions(os.path.join(REP_DIR, "software_versions.txt"))
    dump_hyperparameters(os.path.join(REP_DIR, "hyperparameters_fixed_no_tuning.csv"))
    print(f"\nCV design: inner_full={CFG.inner_full} -> "
          f"{'fully nested (DESeq2+ANOVA+k inside every inner split)' if CFG.inner_full else 'k-only nesting; say so in Methods'}")

    if CFG.best_k_override and not CFG.allow_k_override:
        raise ValueError("best_k_override is blocked: choosing k by hand after seeing any test output is leakage. "
                         "Set CFG.allow_k_override=True only if you will disclose it in the paper.")

    # ── load ────────────────────────────────────────────────────────────
    # dat ver 4 verified load
    global DATA_V4
    DATA_V4 = globals().get("DATA_V4") or load_revision_data(CFG)
    X_train = DATA_V4["X_train"].copy(); X_test = DATA_V4["X_test"].copy()
    X_train.index = DATA_V4["manifest_train"]["sample_id"].astype(str).to_numpy()
    X_test.index = DATA_V4["manifest_test"]["sample_id"].astype(str).to_numpy()
    y_train = pd.DataFrame({"cancer_type": np.asarray(DATA_V4["y_train"], dtype=int)})
    y_test = pd.DataFrame({"cancer_type": np.asarray(DATA_V4["y_test"], dtype=int)})
    assert X_train.columns.equals(X_test.columns) and X_train.columns.is_unique
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    y_tr = y_train["cancer_type"].to_numpy(int); y_te = y_test["cancer_type"].to_numpy(int)
    for n, f in [("train", X_train), ("test", X_test)]:
        if not np.isfinite(f.to_numpy(float)).all():
            raise ValueError(f"{n} contains NaN/inf")
    print("Shapes:", X_train.shape, X_test.shape, "| train labels", np.unique(y_tr, return_counts=True),
          "| test labels", np.unique(y_te, return_counts=True))
    check_legacy(y_te, LEGACY_REPORTED)                                  # [17]

    ens = [c for c in X_train.columns if str(c).startswith("ENSG")]
    model_column_renames = {}
    if ens:
        map_csv = os.path.join(CFG.out_dir, "ensembl_to_symbol.csv")
        try:
            if os.path.exists(map_csv):
                m = pd.read_csv(map_csv); id2sym = dict(zip(m["column"], m["symbol"]))
            else:
                import mygene
                strip = {c: str(c).split(".")[0] for c in ens}
                res = mygene.MyGeneInfo().querymany(sorted(set(strip.values())), scopes="ensembl.gene",
                                                    fields="symbol", species="human", verbose=False)
                sym = {}
                for r in res:
                    if not r.get("notfound") and r.get("symbol") and r["query"] not in sym:
                        sym[r["query"]] = r["symbol"]
                id2sym = {c: sym.get(strip[c], c) for c in ens}
                pd.DataFrame({"column": list(id2sym), "symbol": list(id2sym.values())}).to_csv(map_csv, index=False)
            cnt = pd.Series(id2sym).value_counts()
            id2sym = {k: (f"{v}_{k}" if cnt[v] > 1 else v) for k, v in id2sym.items()}
            model_column_renames = dict(id2sym)
            X_train, X_test = X_train.rename(columns=id2sym), X_test.rename(columns=id2sym)
        except Exception as e:
            print(f"[WARN] Ensembl->symbol mapping skipped: {e}")

    DATA_V4["model_column_renames"] = model_column_renames

    sig = make_sig(CFG.seed, len(y_tr))

    # ── Phase 1 ─────────────────────────────────────────────────────────
    print("\n=== Phase 1: per-fold preprocessing (norm -> PyDESeq2 -> VST -> var filter -> ANOVA order) ===")
    reps, rep, deg_rec, folds_idx = get_preprocessing(X_train, y_tr, X_test, CFG.seed, True)
    pd.DataFrame(deg_rec).to_csv(os.path.join(CFG.out_dir, "deg_genes_per_fold.csv"), index=False)

    # ── Phase 2: k sweep with pooled OOF ONLY (no test predictions yet) [8][9] ──
    max_k = min(CFG.sfs_max, max(len(r["genes"]) for r in reps.values()))
    cands = set(range(max(1, CFG.sfs_start), max_k + 1, CFG.sfs_step)) | {max_k}
    if CFG.best_k_override:
        log.warning(f"best_k_override={CFG.best_k_override} IS USED. Disclose this in the manuscript.")
        cands.add(int(CFG.best_k_override))
    cands = sorted(cands)
    train_out = os.path.join(CFG.out_dir, CFG.train_csv)
    test_out = os.path.join(CFG.out_dir, CFG.test_csv)
    cache_path = os.path.join(CFG.out_dir, "oof_cache.pkl")
    cv_cache, test_cache = {}, {}
    if CFG.resume and os.path.exists(cache_path):
        c = pickle.load(open(cache_path, "rb"))
        if c.get("sig") == sig:
            cv_cache, test_cache = c["oof"], c.get("test", {})
            log.info(f"Resuming sweep: {len(set(cands) & set(cv_cache))}/{len(cands)} k-values already done")

    def _fmt(m):
        return {"ACC": m["Acc"], "Recall": m["Sens"], "Precision": m["Prec"], "Sp": m["Spec"],
                "Sn": m["Sens"], "f1_Score": m["F1"], "AUC": m["AUC"]}

    def save_train_sweep():
        rtr = []
        for k_ in sorted(cv_cache):
            oof_ = cv_cache[k_]
            vote_ = soft_vote([oof_[n] for n in MODEL_NAMES], WEIGHTS)
            thr_ = youden_threshold(y_tr, vote_)
            rtr.append({"Gene": rep["genes"][:min(k_, len(rep["genes"]))], "n_features": k_,
                        **{a: f"{b:.2f}%" for a, b in _fmt(metrics_at(y_tr, vote_, thr_)).items()},
                        **{f"AUC_{n}": f"{100 * roc_auc_score(y_tr, oof_[n]):.2f}%" for n in MODEL_NAMES}})
        pd.DataFrame(rtr).to_csv(train_out, index=False)

    print(f"\n=== Phase 2: k sweep over {len(cands)} values {cands[0]}..{cands[-1]} (OOF only, no test access) ===")
    for k in tqdm(cands, desc="k sweep"):
        if k not in cv_cache:
            cv_cache[k] = oof_nested(reps, y_tr, folds_idx, k)
        pickle.dump({"sig": sig, "oof": cv_cache, "test": test_cache}, open(cache_path, "wb"))
        save_train_sweep()

    cv_rows, fold_rows = [], []
    for k in sorted(cv_cache):
        oof = cv_cache[k]; vote = soft_vote([oof[n] for n in MODEL_NAMES], WEIGHTS)
        thr = youden_threshold(y_tr, vote); m = metrics_at(y_tr, vote, thr)
        cv_rows.append({"n_features": k, "threshold_oof": thr, **{c: m[c] for c in METRIC_COLS},
                        **{f"AUC_{n}": roc_auc_score(y_tr, oof[n]) for n in MODEL_NAMES}})
        for f, (_, va) in enumerate(folds_idx, 1):
            fm = metrics_at(y_tr[va], vote[va], 0.5)
            fold_rows.append({"n_features": k, "fold": f, **{c: fm[c] for c in METRIC_COLS}})
    cv_df = pd.DataFrame(cv_rows); cv_df.to_csv(os.path.join(CFG.out_dir, "pydeseq2_anova_oof_cv.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(CFG.out_dir, "pydeseq2_anova_cv_per_fold.csv"), index=False)
    best_k = int(CFG.best_k_override) if CFG.best_k_override else int(
        cv_df.sort_values(["AUC", "n_features"], ascending=[False, True]).iloc[0]["n_features"])
    oof_best = cv_cache[best_k]
    p_tr = soft_vote([oof_best[n] for n in MODEL_NAMES], WEIGHTS)
    best_thr = youden_threshold(y_tr, p_tr)
    json.dump({"best_k": best_k, "rule": "override" if CFG.best_k_override else "max pooled OOF AUC, ties -> smaller k",
               "candidates": cands, "chosen_at": datetime.now().isoformat(timespec="seconds"),
               "threshold": best_thr, "test_predictions_made_before_this_point": False},
              open(os.path.join(CFG.out_dir, "k_selection_record.json"), "w"), indent=2)
    print(f"\nSelected k={best_k} (recorded BEFORE any test prediction) | pooled OOF AUC at selected k="
          f"{roc_auc_score(y_tr, p_tr):.4f} (selection-biased, NOT the CV figure to report) | Youden thr={best_thr:.4f}")

    # reporting-only test sweep, run AFTER k is locked
    Ks_report = sorted({k for k in cands if k in CFG.report_ks} | {best_k})
    for k in Ks_report:
        if k not in test_cache:
            kk = min(k, rep["Xtr"].shape[1])
            mods = fit_all(rep["Xtr"][:, :kk], y_tr)
            test_cache[k] = {n: mods[n].predict_proba(rep["Xo"][0][:, :kk])[:, 1] for n in MODEL_NAMES}
            del mods
    pickle.dump({"sig": sig, "oof": cv_cache, "test": test_cache}, open(cache_path, "wb"))
    rte = []
    for k_ in Ks_report:
        pv_ = soft_vote([test_cache[k_][n] for n in MODEL_NAMES], WEIGHTS)
        thr_ = youden_threshold(y_tr, soft_vote([cv_cache[k_][n] for n in MODEL_NAMES], WEIGHTS))
        rte.append({"Gene": rep["genes"][:min(k_, len(rep["genes"]))], "n_features": k_,
                    **{a: f"{b:.2f}%" for a, b in _fmt(metrics_at(y_te, pv_, thr_)).items()},
                    **{f"AUC_{n}": f"{100 * roc_auc_score(y_te, test_cache[k_][n]):.2f}%" for n in MODEL_NAMES}})
    pd.DataFrame(rte).to_csv(test_out, index=False)

    # ── Phase 3: nested-k CV = the honest CV estimate ───────────────────
    k_grid = sorted(set(cands[::max(1, CFG.inner_k_stride)]) | {cands[-1]})
    print(f"\n=== Phase 3: nested-k CV (inner {CFG.inner_splits}-fold over k in {k_grid}, "
          f"proxy models {list(CFG.inner_models)}, inner_full={CFG.inner_full}) ===")
    oof_nk, chosen_df, thr_nk, threshold_audit = nested_k_cv(
        X_train, y_tr, folds_idx, reps, k_grid,
        os.path.join(CFG.out_dir, "nested_k_cache_v4.pkl"), sig)
    oof_nk = dict(oof_nk)
    oof_nk["TEP-VOTE"] = soft_vote([oof_nk[n] for n in MODEL_NAMES], WEIGHTS)
    p_nk = oof_nk["TEP-VOTE"]
    pd.DataFrame(threshold_audit["threshold_rows"]).to_csv(os.path.join(REP_DIR, "nested_threshold_audit.csv"), index=False)
    json.dump(threshold_audit, open(os.path.join(REP_DIR, "nested_threshold_audit.json"), "w"), indent=2, default=str)
    chosen_df.to_csv(os.path.join(CFG.out_dir, "nested_k_choices.csv"), index=False)
    print(chosen_df.to_string(index=False))
    print(f"k chosen per outer fold: mean={chosen_df['k_selected'].mean():.1f}, "
          f"SD={chosen_df['k_selected'].std(ddof=1):.1f}, range={chosen_df['k_selected'].min()}-{chosen_df['k_selected'].max()}")
    print(f"TEP-VOTE OOF AUC | pooled at best k (biased): {roc_auc_score(y_tr, p_tr):.4f} | "
          f"nested-k (honest): {roc_auc_score(y_tr, p_nk):.4f}")

    # [15] repeated nested CV with different seeds
    if CFG.run_repeats:
        print(f"\n=== Repeated nested-k CV: seeds {(BASE_SEED,) + tuple(CFG.repeat_seeds)} ===")
        df_rep, df_rep_sum, ch_rep = repeated_nested_cv(X_train, y_tr, k_grid, oof_nk, folds_idx, base_thresholds=thr_nk, base_audit=threshold_audit)
        df_rep.to_csv(os.path.join(REP_DIR, "table_repeated_nested_cv_per_seed.csv"))
        df_rep_sum.to_csv(os.path.join(REP_DIR, "table_repeated_nested_cv_summary.csv"))
        if ch_rep is not None:
            ch_rep.to_csv(os.path.join(REP_DIR, "nested_k_choices_repeat_seeds.csv"), index=False)
        print(f"Runs averaged: {len(df_rep)}\n", df_rep.round(3).to_string(), "\n", df_rep_sum.round(3).to_string())

    # ── Final: full-training representation, ONE evaluation on test ─────
    print("\n=== Final held-out evaluation ===")
    res_full = rep["res"]
    kf = min(best_k, len(rep["genes"]))
    Xf_tr, Xf_te = rep["Xtr"][:, :kf], rep["Xo"][0][:, :kf]
    feature_names = rep["genes"][:kf]
    pd.DataFrame({"Rank": range(1, kf + 1), "Selected_Gene": feature_names}).to_csv(
        os.path.join(CFG.out_dir, "anova_selected_genes.csv"), index=False)
    pd.DataFrame({"Gene": rep["F"].index, "F_score": rep["F"].values}).to_csv(
        os.path.join(CFG.out_dir, "anova_f_test_gene_scores.csv"), index=False)
    print(f"{len(select_deg(res_full))} DEGs on full training -> {len(rep['genes'])} after variance filter -> using top {kf}")

    prep_dir = os.path.join(CFG.out_dir, "prepared"); os.makedirs(prep_dir, exist_ok=True)
    Ltr_all = apply_vst(X_train, rep["norm"])
    Lte_all = apply_vst(X_test, rep["norm"])

    def _save(arr, cols, index, y, name):
        df = pd.DataFrame(arr, columns=cols, index=index); df["label"] = y
        df.to_csv(os.path.join(prep_dir, name))

    _save(Xf_tr, feature_names, X_train.index, y_tr, "X_train_best_scaled.csv")
    _save(Xf_te, feature_names, X_test.index, y_te, "X_test_best_scaled.csv")
    _save(Ltr_all[feature_names].to_numpy(), feature_names, X_train.index, y_tr, "X_train_best_vst.csv")
    _save(Lte_all[feature_names].to_numpy(), feature_names, X_test.index, y_te, "X_test_best_vst.csv")
    np.savez_compressed(os.path.join(prep_dir, "ranked_full.npz"),
                        genes=np.array(rep["genes"]), best_k=kf,
                        Xtr_scaled=rep["Xtr"], Xte_scaled=rep["Xo"][0],
                        Xtr_vst=Ltr_all[rep["genes"]].to_numpy(),
                        Xte_vst=Lte_all[rep["genes"]].to_numpy(),
                        y_tr=y_tr, y_te=y_te)

    final_models = fit_all(Xf_tr, y_tr)
    p_test_models = {n: m.predict_proba(Xf_te)[:, 1] for n, m in final_models.items()}
    p_te = soft_vote([p_test_models[n] for n in MODEL_NAMES], WEIGHTS)
    tm = metrics_at(y_te, p_te, best_thr)
    print("Held-out confusion matrix:\n", confusion_matrix(y_te, (p_te >= best_thr).astype(int)))
    print({k: round(float(v), 3) for k, v in tm.items() if k in METRIC_COLS + EXTRA_COLS})
    pd.DataFrame({"y_true": y_te, "y_prob": p_te, "y_pred": (p_te >= best_thr).astype(int)}).to_csv(
        os.path.join(CFG.out_dir, "heldout_predictions.csv"), index=False)
    pd.DataFrame([{"n_features": kf, "threshold": best_thr, **{c: tm[c] for c in METRIC_COLS + EXTRA_COLS},
                   **{f"AUC_{n}": roc_auc_score(y_te, p_test_models[n]) for n in MODEL_NAMES}}]).to_csv(
        os.path.join(CFG.out_dir, "pydeseq2_anova_final_heldout.csv"), index=False)

    ens_dir = os.path.join(CFG.out_dir, "saved_ensemble"); os.makedirs(ens_dir, exist_ok=True)
    for n, mdl in final_models.items():
        if n == "MLP":
            torch.save({"state_dict": mdl.model.state_dict(), "in_dim": mdl.in_dim,
                        "hidden": CFG.dl_hidden, "dropout": CFG.dl_dropout}, os.path.join(ens_dir, "mlp_state.pt"))
        else:
            joblib.dump(mdl, os.path.join(ens_dir, f"{n.lower()}_model.pkl"))
    pickle.dump({"norm": rep["norm"], "genes_ranked": rep["genes"], "scaler": rep["scaler"], "k": kf,
                 "weights": WEIGHTS, "model_names": MODEL_NAMES, "threshold": best_thr},
                open(os.path.join(ens_dir, "ensemble_meta.pkl"), "wb"))

    # ══ REPORT A: main table ═════════════════════════════════════════
    oof_pool, test_all = dict(oof_best), dict(p_test_models)
    base = oof_nested(reps, y_tr, folds_idx, best_k, {"LDA": fit_lda, "ANN": fit_ann})
    for n in ("LDA", "ANN"):
        oof_pool[n] = base[n]; test_all[n] = FIT_ALL[n](Xf_tr, y_tr).predict_proba(Xf_te)[:, 1]
    oof_pool["TEP-VOTE"], test_all["TEP-VOTE"] = p_tr, p_te
    thr_all = {n: youden_threshold(y_tr, oof_pool[n]) for n in oof_pool}
    main_rows = {DISPLAY[n]: metrics_at(y_te, test_all[n], thr_all[n]) for n in TABLE_ORDER}
    df_main = pd.DataFrame(main_rows).T
    df_main.to_csv(os.path.join(REP_DIR, "table_main_results.csv"))
    print(f"\n===== MAIN RESULTS (held-out, k={kf}, per-model pooled-OOF Youden threshold) =====")
    print(df_main[METRIC_COLS + EXTRA_COLS + ["TP", "TN", "FP", "FN"]].astype(float).round(2).to_string())
    latex_rows(df_main.astype(float), METRIC_COLS)

    # [17] confusion matrices for ALL models (answers R2 #1)
    cm_test = confusion_table(y_te, test_all, thr_all)
    cm_train = confusion_table(y_tr, oof_nk, thr_nk)
    cm_test.to_csv(os.path.join(REP_DIR, "table_confusion_all_models_test.csv"))
    cm_train.to_csv(os.path.join(REP_DIR, "table_confusion_all_models_nestedOOF.csv"))
    print("\n===== CONFUSION COUNTS, ALL MODELS (test) =====\n", cm_test.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    series = [(y_tr, p_nk, "Train (5-fold nested-k OOF)", "tab:blue", "--"), (y_te, p_te, "Test", "tab:orange", "-")]
    for y_, p_, lab, c_, ls in series:
        fpr, tpr, _ = roc_curve(y_, p_)
        ax1.plot(fpr, tpr, color=c_, ls=ls, lw=2, label=f"{lab} (AUC = {roc_auc_score(y_, p_):.3f})")
        pr_, rc_, _ = precision_recall_curve(y_, p_)
        ax2.plot(rc_, pr_, color=c_, ls=ls, lw=2, label=f"{lab} (AUCpr = {average_precision_score(y_, p_):.3f})")
    ax1.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC curve ({kf} genes)")
    ax2.axhline(float(np.mean(y_te)), color="gray", ls=":", lw=1, label="Test prevalence")
    ax2.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall curve ({kf} genes)")
    ax1.legend(loc="lower right"); ax2.legend(loc="lower left"); ax1.grid(alpha=0.3); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CFG.out_dir, "best_n_roc_pr.png"), dpi=300)
    fig.savefig(os.path.join(CFG.out_dir, "best_n_roc_pr.pdf")); plt.close(fig)

    fig_cm, (c1, c2) = plt.subplots(1, 2, figsize=(10, 4.5))
    plot_cm(c1, y_tr, p_nk, thr_nk["TEP-VOTE"], "Train (5-fold nested-k OOF)")
    plot_cm(c2, y_te, p_te, best_thr, f"Test, {kf} genes")
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(CFG.out_dir, "best_n_confusion_matrix.png"), dpi=300)
    fig_cm.savefig(os.path.join(CFG.out_dir, "best_n_confusion_matrix.pdf")); plt.close(fig_cm)

    rows_cv = []
    for fi, (_, va) in enumerate(folds_idx, 1):
        m_ = metrics_at(y_tr[va], p_nk[va], thr_nk["TEP-VOTE"][va[0]])
        rows_cv.append({"Fold": fi, "k_selected": int(chosen_df.loc[chosen_df["fold"] == fi, "k_selected"].iloc[0]),
                        "ACC": m_["Acc"] / 100, "Sensitivity": m_["Sens"] / 100,
                        "Specificity": m_["Spec"] / 100, "Precision": m_["Prec"] / 100, "F1": m_["F1"] / 100,
                        "BalAcc": m_["BalAcc"] / 100, "MCC": m_["MCC"], "AUC": m_["AUC"] / 100,
                        "AUCpr": average_precision_score(y_tr[va], p_nk[va])})
    df_cvb = pd.DataFrame(rows_cv).set_index("Fold")
    cols_ms = [c for c in df_cvb.columns if c != "k_selected"]
    mu_, sd_ = df_cvb[cols_ms].mean(), df_cvb[cols_ms].std(ddof=1)
    df_cvb.to_csv(os.path.join(CFG.out_dir, "best_n_train_per_fold.csv"))
    pd.DataFrame({"Metric": cols_ms,
                  "Mean ± SD": [f"{mu_[m]:.4f} ± {sd_[m]:.4f}" for m in cols_ms]}).to_csv(
        os.path.join(CFG.out_dir, "best_n_train_mean_sd.csv"), index=False)

    # ══ REPORT B: CV mean ± SD (nested-k OOF) ═══════════════════════
    cv_ms, cv_f = {}, {}
    for n in TABLE_ORDER:
        d = pd.DataFrame([{c: metrics_at(y_tr[va], oof_nk[n][va], thr_nk[n][va[0]])[c] for c in CV_COLS}
                          for _, va in folds_idx])
        cv_f[DISPLAY[n]] = d
        cv_ms[DISPLAY[n]] = {c: f"{d[c].mean():.2f} ± {d[c].std(ddof=1):.2f}" for c in CV_COLS}
    df_cv_ms = pd.DataFrame(cv_ms).T
    df_cv_ms.to_csv(os.path.join(REP_DIR, "table_cv_mean_sd.csv"))
    pd.concat(cv_f, names=["Model", "Fold"]).to_csv(os.path.join(REP_DIR, "table_cv_per_fold.csv"))
    print("\n===== NESTED-k 5-FOLD CV (mean ± SD over folds; MCC on -1..1 scale) =====\n", df_cv_ms.to_string())

    # ══ REPORT C: CIs for every metric + DeLong/McNemar with multiplicity control [13][14] ═══
    yhat_te = {n: (test_all[n] >= thr_all[n]).astype(int) for n in TABLE_ORDER}
    rows = []
    for n in TABLE_ORDER:
        m = metrics_at(y_te, test_all[n], thr_all[n])
        ci = bootstrap_metric_ci(y_te, test_all[n], thr_all[n], CFG.boot_B)
        row = {"Model": DISPLAY[n], "threshold": thr_all[n]}
        for k in BOOT_KEYS:
            row[k] = m[k]; row[k + "_lo"], row[k + "_hi"] = ci[k]
        row["Sens_Wilson_lo"], row["Sens_Wilson_hi"] = wilson_ci(int(m["TP"]), int(m["TP"] + m["FN"]))
        row["Spec_Wilson_lo"], row["Spec_Wilson_hi"] = wilson_ci(int(m["TN"]), int(m["TN"] + m["FP"]))
        if n != "TEP-VOTE":
            a_v, a_m, z, pv = delong_roc_test(y_te, test_all["TEP-VOTE"], test_all[n])
            b, c, pm = mcnemar_exact(y_te, yhat_te["TEP-VOTE"], yhat_te[n])
            row.update({"dAUC_vs_vote": a_v - a_m, "DeLong_z": z, "DeLong_p": pv,
                        "McNemar_b(vote right, model wrong)": b, "McNemar_c(vote wrong, model right)": c,
                        "McNemar_p": pm})
        rows.append(row)
    df_ci = pd.DataFrame(rows).set_index("Model")
    for col in ("DeLong_p", "McNemar_p"):
        mask = df_ci[col].notna()
        if mask.any():
            df_ci.loc[mask, col + "_Holm"] = multipletests(df_ci.loc[mask, col], method="holm")[1]
            df_ci.loc[mask, col + "_Bonferroni"] = multipletests(df_ci.loc[mask, col], method="bonferroni")[1]
    df_ci.to_csv(os.path.join(REP_DIR, "table_test_metric_CIs_and_tests.csv"))
    keep = ["AUC", "AUC_lo", "AUC_hi", "dAUC_vs_vote", "DeLong_p", "DeLong_p_Holm", "DeLong_p_Bonferroni",
            "McNemar_p", "McNemar_p_Holm", "McNemar_p_Bonferroni"]
    df_ci[[c for c in keep if c in df_ci.columns]].to_csv(os.path.join(REP_DIR, "table_delong.csv"))
    print("\n===== TEST: AUC CI + DeLong/McNemar vs TEP-VOTE (Holm / Bonferroni adjusted) =====")
    print(df_ci[[c for c in keep if c in df_ci.columns]].round(4).to_string())

    # ══ REPORT D: ablations (TEST numbers only are unbiased [7]) ═════
    if CFG.run_ablation:
        def run_variant(label, Xa, Xb, imbalance=True):
            log.info(f"Ablation: {label} ({Xa.shape[1]} features)")
            ABL["imbalance"] = imbalance
            try:
                oof = oof_fixed(Xa, y_tr, folds_idx)          # NON-NESTED; used ONLY to set the threshold
                thr = youden_threshold(y_tr, soft_vote([oof[n] for n in MODEL_NAMES], WEIGHTS))
                mods = fit_all(Xa, y_tr)
                p = soft_vote([mods[n].predict_proba(Xb)[:, 1] for n in MODEL_NAMES], WEIGHTS)
            finally:
                ABL["imbalance"] = True
            m = metrics_at(y_te, p, thr); m["n_features"] = Xa.shape[1]
            _, _, _, pdl = delong_roc_test(y_te, p_te, p)
            m["dAUC_vs_full"] = 100 * (roc_auc_score(y_te, p_te) - roc_auc_score(y_te, p)); m["DeLong_p"] = pdl
            return m

        abl = {}
        deg_full = (res_full, rep["trend"])
        rep_nodeg = build_representation(X_train, y_tr, [X_test], use_deg=False, deg=deg_full)
        rep_nopadj = build_representation(X_train, y_tr, [X_test], rank_by="padj", deg=deg_full)
        k_nd, k_np = min(best_k, len(rep_nodeg["genes"])), min(best_k, len(rep_nopadj["genes"]))
        abl["Without DEG filtering"] = run_variant("no DEG", rep_nodeg["Xtr"][:, :k_nd], rep_nodeg["Xo"][0][:, :k_nd])
        abl["Without ANOVA F-test ranking"] = run_variant("no ANOVA (padj order)", rep_nopadj["Xtr"][:, :k_np], rep_nopadj["Xo"][0][:, :k_np])
        abl["Without rank-guided SFS"] = run_variant("no SFS (all DEGs)", rep["Xtr"], rep["Xo"][0])
        abl["Without imbalance handling"] = run_variant("no imbalance handling", Xf_tr, Xf_te, imbalance=False)
        abl["TEP-VOTE (full)"] = {**main_rows["TEP-VOTE"], "n_features": kf, "dAUC_vs_full": 0.0, "DeLong_p": np.nan}
        df_abl = pd.DataFrame(abl).T
        pv = df_abl["DeLong_p"].astype(float); msk = pv.notna()
        df_abl.loc[msk, "DeLong_p_Holm"] = multipletests(pv[msk], method="holm")[1]
        df_abl.to_csv(os.path.join(REP_DIR, "table_ablation.csv"))
        print("\n===== ABLATION (held-out TEST only; thresholds come from non-nested OOF) =====")
        print(df_abl[["n_features", "Acc", "F1", "AUC", "AUPRC", "Sens", "Spec", "dAUC_vs_full", "DeLong_p",
                      "DeLong_p_Holm"]].astype(float).round(4).to_string())
        latex_rows(df_abl.astype({"Acc": float, "F1": float, "AUC": float}), ["Acc", "F1", "AUC"])

    # ══ REPORT E: SHAP consensus (+ beeswarm, SHAP-vs-ANOVA agreement) [18] ═════
    raw_imp, shap_folds = None, None
    if CFG.run_shap and SHAP_OK:
        raw_imp, shap_folds = cv_shap(Xf_tr, y_tr, feature_names, folds_idx)
        raw_imp = raw_imp[MODEL_NAMES]; raw_imp.to_csv(os.path.join(REP_DIR, "shap_raw_importance.csv"))
        auc_pm = {n: roc_auc_score(y_tr, oof_nk[n]) for n in MODEL_NAMES}
        weighted_imp = weight_by_auc(norm_cols(raw_imp), auc_pm)
        weighted_imp.to_csv(os.path.join(REP_DIR, "shap_weighted_importance.csv"))
        plot_consensus_heatmap(weighted_imp, 30, os.path.join(REP_DIR, "shap_consensus_heatmap_top30.png"))
        plot_consensus_heatmap(weighted_imp, 15, os.path.join(REP_DIR, "shap_consensus_heatmap_top15.png"))
        show_m = [m for m in ["XGB", "MLP", "RF", "SVM", "LR", "ET", "CB"] if m in weighted_imp.columns]
        plot_consensus_heatmap(weighted_imp[show_m], 15, os.path.join(REP_DIR, "shap_consensus_heatmap_subset.png"))
        shap_beeswarm(final_models, Xf_tr, Xf_te, feature_names)                      # signed plots
        # what does SHAP add over plain univariate ranking?
        F_al = rep["F"].reindex(raw_imp.index)
        agree = {DISPLAY[n]: spearmanr(raw_imp[n], F_al)[0] for n in MODEL_NAMES}
        mean_imp = norm_cols(raw_imp).mean(axis=1)
        agree["Consensus (mean normalised SHAP)"] = spearmanr(mean_imp, F_al)[0]
        top_s, top_f = set(mean_imp.nlargest(CFG.top_n_genes).index), set(F_al.nlargest(CFG.top_n_genes).index)
        df_ag = pd.Series(agree, name="Spearman_with_ANOVA_F").to_frame()
        df_ag.loc[f"Jaccard top-{CFG.top_n_genes} (SHAP vs ANOVA)"] = len(top_s & top_f) / len(top_s | top_f)
        df_ag.to_csv(os.path.join(REP_DIR, "shap_vs_anova_rank_agreement.csv"))
        print("\n===== SHAP vs ANOVA-F rank agreement =====\n", df_ag.round(3).to_string())
        R = rank01(raw_imp); keep_g = (R > CFG.cons_thr).all(axis=1)
        A = pd.Series({n: np.mean([roc_auc_score(y_tr[va], oof_nk[n][va]) for _, va in folds_idx]) for n in MODEL_NAMES})
        weighted = norm_cols(raw_imp).mul(A, axis=1); S = weighted.sum(axis=1)
        cons = weighted.loc[keep_g].assign(S_g=S[keep_g]).sort_values("S_g", ascending=False)
        cons.rename(columns=DISPLAY).to_csv(os.path.join(REP_DIR, "shap_consensus_genes.csv"))
        print(f"\nConsensus genes (R>{CFG.cons_thr} in all {len(MODEL_NAMES)} models): {int(keep_g.sum())}")
        print(cons.head(15).rename(columns=DISPLAY).round(2).to_string())
        if len(cons):
            top = cons.head(15).drop(columns="S_g").rename(columns=DISPLAY)
            plt.figure(figsize=(1.2 * top.shape[1] + 3, 0.42 * len(top) + 2))
            sns.heatmap(top, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.4, linecolor="white",
                        cbar_kws={"label": "Normalized importance × CV AUC"})
            plt.title("Top 15 consensus genes (ordered by $S_g$)"); plt.tight_layout()
            plt.savefig(os.path.join(REP_DIR, "shap_consensus_top15.png"), dpi=300, bbox_inches="tight"); plt.close()
        ref = set(R.index[keep_g])
        rows = [{"Threshold": t, "n_consensus_genes": len(s := set(R.index[(R > t).all(axis=1)])),
                 f"Jaccard vs {CFG.cons_thr}": len(s & ref) / max(len(s | ref), 1), "kept": len(s & ref)}
                for t in [0.5, 0.6, 0.7, 0.8, 0.9]]
        pd.DataFrame(rows).set_index("Threshold").to_csv(os.path.join(REP_DIR, "sensitivity_consensus_threshold.csv"))
        print("\n===== CONSENSUS THRESHOLD SENSITIVITY =====\n", pd.DataFrame(rows).round(3).to_string(index=False))
    elif CFG.run_shap:
        log.warning("shap not installed -> SHAP sections skipped")

    # ══ Stability ═════════════════════════════════════════════════════
    if CFG.run_stability:
        pairs = list(itertools.combinations(range(len(folds_idx)), 2))
        jac = lambda a, b: len(a & b) / len(a | b) if (a | b) else np.nan
        if shap_folds is not None:
            ref_genes = raw_imp.index[(rank01(raw_imp) > CFG.cons_thr).all(axis=1)].tolist(); NR = max(len(ref_genes), 1)
            R_f = [rank01(d[MODEL_NAMES]) for d in shap_folds]; M_f = [r.mean(axis=1) for r in R_f]
            topN = [set(m.nlargest(NR).index) for m in M_f]
            strict = [set(r.index[(r > CFG.cons_thr).all(axis=1)]) for r in R_f]
            rows = [{"Item": DISPLAY[n],
                     "Spearman": f"{np.mean(v := [spearmanr(shap_folds[i][n], shap_folds[j][n])[0] for i, j in pairs]):.3f} ± {np.std(v, ddof=1):.3f}",
                     f"Jaccard top-{NR}": f"{np.mean(w := [jac(set(shap_folds[i][n].nlargest(NR).index), set(shap_folds[j][n].nlargest(NR).index)) for i, j in pairs]):.3f} ± {np.std(w, ddof=1):.3f}"}
                    for n in MODEL_NAMES]
            v = [spearmanr(M_f[i], M_f[j])[0] for i, j in pairs]; w = [jac(topN[i], topN[j]) for i, j in pairs]
            rows.append({"Item": "Consensus score", "Spearman": f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}",
                         f"Jaccard top-{NR}": f"{np.mean(w):.3f} ± {np.std(w, ddof=1):.3f}"})
            df_st = pd.DataFrame(rows).set_index("Item"); df_st.to_csv(os.path.join(REP_DIR, "stability_shap_rank.csv"))
            print("\n===== SHAP STABILITY ACROSS FOLDS =====\n", df_st.to_string())
            rec = pd.DataFrame({f"in_fold_top{NR}": [sum(g in s for s in topN) for g in ref_genes],
                                "in_fold_strict": [sum(g in s for s in strict) for g in ref_genes]}, index=ref_genes)
            rec.to_csv(os.path.join(REP_DIR, "stability_gene_recurrence.csv"))
            print(f"Recurrence of {len(ref_genes)} consensus genes (5 folds):\n", rec.describe().loc[["mean"]].round(2).to_string())
        sel = [set(reps[f]["genes"][:min(best_k, len(reps[f]["genes"]))]) for f in range(1, len(folds_idx) + 1)]
        rho = []
        for i, j in pairs:
            common = reps[i + 1]["F"].index.intersection(reps[j + 1]["F"].index)
            if len(common) > 2:
                rho.append(spearmanr(reps[i + 1]["F"][common], reps[j + 1]["F"][common])[0])
        jf = [jac(sel[i], sel[j]) for i, j in pairs]
        print(f"\nANOVA consistency: F Spearman {np.mean(rho):.3f} ± {np.std(rho, ddof=1):.3f} | "
              f"top-{best_k} gene Jaccard {np.mean(jf):.3f} ± {np.std(jf, ddof=1):.3f}")
        pd.Series(feature_names).map(lambda g: sum(g in s for s in sel)).rename("n_folds_selected").to_frame().assign(
            gene=feature_names).to_csv(os.path.join(REP_DIR, "stability_anova_recurrence.csv"), index=False)

    # ══ Optimizer comparison [16] (CV column is NON-NESTED [7]; use TEST columns) ═════
    if CFG.run_optimizer:
        OPTS = {"Adam (L2=1e-4) [used]": _adam,
                "AdamW (wd=1e-4)": lambda p: torch.optim.AdamW(p, lr=CFG.dl_lr, weight_decay=1e-4),
                "AdamW (wd=1e-2)": lambda p: torch.optim.AdamW(p, lr=CFG.dl_lr, weight_decay=1e-2),
                "Adamax": lambda p: torch.optim.Adamax(p, lr=2e-3, weight_decay=CFG.dl_weight_decay),
                "Adadelta": lambda p: torch.optim.Adadelta(p, lr=1.0, weight_decay=CFG.dl_weight_decay),
                "Adagrad": lambda p: torch.optim.Adagrad(p, lr=1e-2, weight_decay=CFG.dl_weight_decay),
                "SGD + momentum 0.9": lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9, weight_decay=CFG.dl_weight_decay),
                "RMSprop": lambda p: torch.optim.RMSprop(p, lr=CFG.dl_lr, weight_decay=CFG.dl_weight_decay)}
        rows = []
        for oname, mk in OPTS.items():
            for sd in CFG.opt_seeds:
                log.info(f"Optimizer {oname} | seed {sd}")
                oof = np.zeros(len(y_tr))
                for tr, va in folds_idx:
                    oof[va] = fit_mlp(Xf_tr[tr], y_tr[tr], mk, sd).predict_proba(Xf_tr[va])[:, 1]
                pt = fit_mlp(Xf_tr, y_tr, mk, sd).predict_proba(Xf_te)[:, 1]
                rows.append({"Model": "MLP (PyTorch)", "Optimizer": oname, "Seed": sd,
                             "CV_AUC_nonnested": roc_auc_score(y_tr, oof),
                             "Test_AUC": roc_auc_score(y_te, pt), "Test_AUPRC": average_precision_score(y_te, pt)})
        for solver in ["adam", "sgd", "lbfgs"]:
            for sd in CFG.opt_seeds:
                oof = np.zeros(len(y_tr))
                for tr, va in folds_idx:
                    oof[va] = fit_ann(Xf_tr[tr], y_tr[tr], solver, sd).predict_proba(Xf_tr[va])[:, 1]
                pt = fit_ann(Xf_tr, y_tr, solver, sd).predict_proba(Xf_te)[:, 1]
                rows.append({"Model": "ANN (sklearn)", "Optimizer": solver, "Seed": sd,
                             "CV_AUC_nonnested": roc_auc_score(y_tr, oof),
                             "Test_AUC": roc_auc_score(y_te, pt), "Test_AUPRC": average_precision_score(y_te, pt)})
        raw = pd.DataFrame(rows); raw.to_csv(os.path.join(REP_DIR, "optimizer_raw.csv"), index=False)
        g = raw.groupby(["Model", "Optimizer"], sort=False)[["CV_AUC_nonnested", "Test_AUC", "Test_AUPRC"]]
        df_opt = (100 * g.mean()).join(100 * g.std(ddof=1), rsuffix="_SD"); df_opt.to_csv(os.path.join(REP_DIR, "optimizer_summary.csv"))
        print("\n===== OPTIMIZER COMPARISON (%) -- CV_AUC_nonnested is selection-biased, report Test columns =====\n",
              df_opt.round(2).to_string())

    roc_pr_all(test_all, y_te, f"held-out test, k={kf}", "roc_pr_all_methods_test")
    roc_pr_all(oof_nk, y_tr, "nested-k OOF (k chosen per outer fold)", "roc_pr_all_methods_train_oof")

    # ══ Computational complexity ══════════════════════════════════════
    if CFG.run_timing:
        _ = fit_mlp(Xf_tr[:60], y_tr[:60])
        rows, ft, it = [], {}, {}
        for n in [m for m in TABLE_ORDER if m != "TEP-VOTE"]:
            a, b = [], []
            for _ in range(3):
                t0 = time.perf_counter(); mdl = FIT_ALL[n](Xf_tr, y_tr); a.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); mdl.predict_proba(Xf_te); b.append(time.perf_counter() - t0)
            ft[n], it[n] = float(np.median(a)), float(np.median(b))
            rows.append({"Model": DISPLAY[n], "Train (s)": ft[n], "Inference (ms/sample)": 1000 * it[n] / len(Xf_te)})
        vf, vi = sum(ft[n] for n in MODEL_NAMES), sum(it[n] for n in MODEL_NAMES)
        rows.append({"Model": "TEP-VOTE (9 learners)", "Train (s)": vf, "Inference (ms/sample)": 1000 * vi / len(Xf_te)})
        df_cx = pd.DataFrame(rows).set_index("Model")
        df_cx["Train vs LDA (x)"] = df_cx["Train (s)"] / df_cx.loc["LDA", "Train (s)"]
        df_cx.to_csv(os.path.join(REP_DIR, "table_complexity.csv"))
        print(f"\n===== COMPLEXITY ({platform.processor() or platform.machine()}, {os.cpu_count()} CPUs, MLP on {DEVICE}) =====")
        print(df_cx.round(4).to_string())

    # ══ Sensitivity ═══════════════════════════════════════════════════
    if CFG.run_sensitivity:
        Ks = sorted(k for k in cv_cache if k in CFG.report_ks or k == best_k)
        rows = []
        for k in Ks:
            pt = soft_vote([test_cache[k][n] for n in MODEL_NAMES], WEIGHTS)
            pv = soft_vote([cv_cache[k][n] for n in MODEL_NAMES], WEIGHTS)
            m = metrics_at(y_te, pt, youden_threshold(y_tr, pv))
            rows.append({"K": k, "Pooled OOF AUC (%, non-nested)": 100 * roc_auc_score(y_tr, pv),
                         "Test AUC (%)": m["AUC"], "Test BalAcc (%)": m["BalAcc"], "Test MCC": m["MCC"]})
        df_K = pd.DataFrame(rows).set_index("K"); df_K.to_csv(os.path.join(REP_DIR, "sensitivity_K.csv"))
        print("\n===== SENSITIVITY: FEATURE COUNT K (includes the 15-gene panel) =====\n", df_K.round(3).to_string())
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(cv_df["n_features"], cv_df["AUC"], label="Pooled OOF (non-nested)")
        ax.plot(df_K.index, df_K["Test AUC (%)"], "o-", label="Test")
        ax.axvline(best_k, color="gray", ls=":"); ax.set(xlabel="K", ylabel="AUC (%)"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(REP_DIR, "sensitivity_K.png"), dpi=300); plt.close(fig)

        oof_auc = pd.Series({n: roc_auc_score(y_tr, oof_best[n]) for n in MODEL_NAMES})

        def eval_w(w):
            po = soft_vote([oof_best[n] for n in MODEL_NAMES], list(w)); pt = soft_vote([p_test_models[n] for n in MODEL_NAMES], list(w))
            m = metrics_at(y_te, pt, youden_threshold(y_tr, po))
            return {"CV_AUC_nonnested": 100 * roc_auc_score(y_tr, po), "Test_AUC": m["AUC"], "Test_AUPRC": m["AUPRC"],
                    "F1": m["F1"], "Sens": m["Sens"], "Spec": m["Spec"]}

        schemes = {"Equal (current)": np.ones(9), "OOF-AUC weighted": oof_auc.values,
                   "(OOF-AUC - 0.5) weighted": (oof_auc - 0.5).clip(lower=1e-6).values,
                   "Top-3 by OOF AUC": oof_auc.rank(ascending=False).le(3).astype(float).values,
                   "Tree models only": np.array([n in TREE_MODELS for n in MODEL_NAMES], float)}
        for i, n in enumerate(MODEL_NAMES):
            w = np.ones(9); w[i] = 0; schemes[f"Drop {DISPLAY[n]}"] = w
        df_w = pd.DataFrame({k: eval_w(v) for k, v in schemes.items()}).T
        rng = np.random.default_rng(0)
        rnd = pd.DataFrame([eval_w(rng.dirichlet(np.ones(9))) for _ in range(CFG.n_random_w)])
        df_w.loc[f"Random Dirichlet (n={CFG.n_random_w}) mean"] = rnd.mean(); df_w.loc["Random Dirichlet SD"] = rnd.std(ddof=1)
        df_w.loc["Random Dirichlet min"] = rnd.min()
        df_w.to_csv(os.path.join(REP_DIR, "sensitivity_voting_weights.csv"))
        print("\n===== SENSITIVITY: VOTING WEIGHTS (%) (CV column non-nested) =====\n", df_w.round(2).to_string())

        Ltr_f, Lte_f = apply_vst(X_train, rep["norm"]), apply_vst(X_test, rep["norm"])

        def run_setting(genes, label):
            genes = [g for g in genes if g in Ltr_f.columns]
            if len(genes) < 5:
                return None
            Xa, Xb = Ltr_f[genes].to_numpy(float), Lte_f[genes].to_numpy(float)
            F, _ = f_classif(Xa, y_tr); o = np.argsort(-np.nan_to_num(F), kind="stable")
            sc = StandardScaler().fit(Xa[:, o]); k_use = min(best_k, len(genes))
            Xa_s, Xb_s = sc.transform(Xa[:, o])[:, :k_use], sc.transform(Xb[:, o])[:, :k_use]
            mods = fit_all(Xa_s, y_tr)
            p = soft_vote([mods[n].predict_proba(Xb_s)[:, 1] for n in MODEL_NAMES], WEIGHTS)
            return {"Setting": label, "n_genes_in": len(genes), "n_genes_used": k_use,
                    "Test_AUC": 100 * roc_auc_score(y_te, p), "Test_AUPRC": 100 * average_precision_score(y_te, p)}

        deg_all = select_deg(res_full)
        var_f = Ltr_f.var(ddof=1)
        rows = [r for v in CFG.var_grid if (r := run_setting([g for g in deg_all if var_f[g] >= v], f"var >= {v}"))]
        df_var = pd.DataFrame(rows).set_index("Setting"); df_var.to_csv(os.path.join(REP_DIR, "sensitivity_variance_cutoff.csv"))
        print("\n===== SENSITIVITY: VARIANCE CUTOFF =====\n", df_var.round(2).to_string())
        rows = [r for t in CFG.padj_grid
                if (r := run_setting([g for g in select_deg(res_full, padj=t) if var_f.get(g, 0) >= CFG.var_min], f"padj < {t}"))]
        df_padj = pd.DataFrame(rows).set_index("Setting"); df_padj.to_csv(os.path.join(REP_DIR, "sensitivity_padj.csv"))
        print("\n===== SENSITIVITY: padj CUTOFF =====\n", df_padj.round(2).to_string())

    # ══ Top-15 gene statistics [10][11] ═══════════════════════════════
    if CFG.run_top15 and raw_imp is not None:
        top15_analysis()

    global PRIMARY_BUNDLE
    primary_rules = threshold_rules(y_tr, p_tr)
    primary_rules["youden"] = float(best_thr)  # preserve the existing primary operating point
    PRIMARY_BUNDLE = {"rep": rep, "models": final_models, "models_all": final_models, "k": int(kf), "feature_names": list(feature_names), "threshold_rules": {"TEP-VOTE": primary_rules}, "test_probs": test_all, "y_test": y_te, "oof_nk": oof_nk, "outer_thresholds": thr_nk, "threshold_audit": threshold_audit, "svm_C": float(CFG.svm_C), "revision_version": CFG.revision_version}
    log.info(f"Done. Results in {CFG.out_dir}")
# No automatic execution: call run_dat_ver4() from the driver cell after review.
