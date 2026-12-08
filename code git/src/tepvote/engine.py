"""Compatibility engine extracted from the study's version-4 notebook.

Numerical function bodies retain their exact original source. Final-paper
nested CV uses tep vote's version-6 workflow (tepvote.nested); main() remains
historical version 4 and is never executed on import. See
``docs/core_engine_provenance.json`` for source hashes and transformations.

No package installation, fitting, directory creation, notebook driver or
annotation request runs on import. Configure paths explicitly before analysis.
"""
from __future__ import annotations

import os
from pathlib import Path
os.environ.setdefault("SCIPY_ARRAY_API", "1")


import os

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
    project_root: str = os.environ.get("TEP_PROJECT_ROOT", ".")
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

    data_dir: str = os.environ.get("TEP_DATA_DIR", "data")
    out_dir: str = os.environ.get("TEP_OUTPUT_DIR", "outputs/primary_v4")


MODEL_NAMES = ["SVM", "XGB", "LGBM", "LR", "RF", "ET", "CB", "GB", "MLP"]

DISPLAY = {"SVM": "SVM", "XGB": "XGBoost", "LGBM": "LightGBM", "LR": "Logistic Regression",
           "RF": "Random Forest", "ET": "Extra Trees", "CB": "CatBoost", "GB": "Gradient Boosting",
           "MLP": "Deep MLP", "LDA": "LDA", "ANN": "ANN", "TEP-VOTE": "TEP-VOTE"}

TABLE_ORDER = ["MLP", "XGB", "SVM", "CB", "LGBM", "GB", "LR", "ET", "RF", "LDA", "ANN", "TEP-VOTE"]

METRIC_COLS = ["Acc", "Sens", "Spec", "Prec", "F1", "AUC"]

EXTRA_COLS = ["BalAcc", "FPR", "FNR", "NPV", "MCC", "AUPRC"]          # [12] MCC is on the -1..1 scale

CV_COLS = METRIC_COLS + ["BalAcc", "MCC", "AUPRC"]

BOOT_KEYS = ["Acc", "Sens", "Spec", "Prec", "NPV", "F1", "AUC", "AUPRC", "BalAcc", "MCC", "FPR", "FNR"]

ABL = {"imbalance": True}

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

# Preserve original fitting algorithms before v4 threshold overrides.
nested_k_cv_legacy = nested_k_cv
repeated_nested_cv_legacy = repeated_nested_cv


# --- Original notebook cell 3: definitions and constants only ---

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

# --- Original notebook cell 5: definitions and constants only ---

import contextlib

import copy

import hashlib

import importlib.metadata as _v4_metadata

import json

import os

import random

from pathlib import Path

def _v4_cfg(name, default=None):
    cfg = globals().get("CFG", None)
    return getattr(cfg, name, default) if cfg is not None else default

def _v4_jsonable(value):
    if isinstance(value, dict):
        return {str(k): _v4_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_v4_jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value

def specificity_rule_name(target):
    """Stable rule label, including non-integer targets."""
    return f"spec_{100.0 * float(target):g}"

def _threshold_candidates(p):
    p = np.asarray(p, dtype=float)
    finite = p[np.isfinite(p)]
    if finite.size == 0:
        return np.asarray([0.5], dtype=float)
    # The first candidate predicts no positives.  nextafter avoids a score
    # equal to the maximum being classified positive by the >= rule.
    hi = np.nextafter(float(np.max(finite)), np.inf)
    return np.r_[hi, np.unique(finite)[::-1]]

def _threshold_counts(y, p, threshold):
    yh = np.asarray(p, dtype=float) >= float(threshold)
    yy = np.asarray(y, dtype=int)
    tn = int(np.sum((yy == 0) & ~yh)); fp = int(np.sum((yy == 0) & yh))
    fn = int(np.sum((yy == 1) & ~yh)); tp = int(np.sum((yy == 1) & yh))
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return tn, fp, fn, tp, sens, spec

def _youden_threshold_v4(y, p):
    yy, pp = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    ok = np.isfinite(pp) & np.isfinite(yy)
    yy, pp = yy[ok], pp[ok]
    if yy.size == 0 or np.unique(yy).size < 2:
        return 0.5
    rows = []
    for t in _threshold_candidates(pp):
        *_, sens, spec = _threshold_counts(yy, pp, t)
        rows.append((sens - (1.0 - spec), sens, spec, float(t)))
    # Match ROC/Youden behavior while resolving ties conservatively: maximize
    # Youden, then sensitivity, then specificity, then choose the higher cut.
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]), reverse=True)
    return float(rows[0][3])

def _specificity_threshold_v4(y, p, target):
    """Choose a fixed-specificity threshold from training OOF negatives only.

    The target is a prespecified specificity (for example 0.95). The
    threshold is the target quantile of negative-class OOF probabilities,
    nudged upward because predictions use p >= threshold. Positive-class
    outcomes are not used to choose this operating point.
    """
    yy, pp = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    ok = np.isfinite(pp) & np.isfinite(yy)
    yy, pp = yy[ok], pp[ok]
    neg = pp[yy == 0]
    if neg.size == 0:
        return float(np.nextafter(np.max(pp) if pp.size else 0.5, np.inf))
    target = float(target)
    if not (0.0 < target <= 1.0):
        raise ValueError(f"specificity target must be in (0,1], got {target}")
    q = float(np.quantile(neg, target))
    return float(np.nextafter(q, np.inf))

def threshold_rules(y, p):
    """Return training-only Youden and configured high-specificity thresholds."""
    out = {"youden": _youden_threshold_v4(y, p)}
    targets = tuple(_v4_cfg("specificity_targets", (0.90, 0.95)) or ())
    for target in targets:
        target = float(target)
        if not (0.0 < target <= 1.0):
            raise ValueError(f"specificity target must be in (0,1], got {target}")
        out[specificity_rule_name(target)] = _specificity_threshold_v4(y, p, target)
    return out

@contextlib.contextmanager
def v4_rng_scope(seed=None):
    """Isolate model fitting so calibration fits cannot perturb outer fits."""
    old_seed = getattr(globals().get("CFG", None), "seed", None)
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch_state_cuda = None
    tmod = globals().get("torch", None)
    if tmod is not None:
        torch_state = tmod.get_rng_state()
        if tmod.cuda.is_available():
            torch_state_cuda = tmod.cuda.get_rng_state_all()
    try:
        if seed is not None:
            seed = int(seed) & 0x7FFFFFFF
            if "seed_everything" in globals():
                seed_everything(seed)
            else:
                random.seed(seed); np.random.seed(seed)
                if tmod is not None:
                    tmod.manual_seed(seed)
            if globals().get("CFG", None) is not None:
                CFG.seed = seed
        yield
    finally:
        random.setstate(py_state); np.random.set_state(np_state)
        if tmod is not None and torch_state is not None:
            tmod.set_rng_state(torch_state)
            if torch_state_cuda is not None:
                tmod.cuda.set_rng_state_all(torch_state_cuda)
        if old_seed is not None and globals().get("CFG", None) is not None:
            CFG.seed = old_seed

def _v4_data_fingerprint(X, y):
    h = hashlib.sha256()
    h.update(str(tuple(X.shape)).encode())
    h.update("\0".join(map(str, X.columns)).encode())
    h.update("\0".join(map(str, X.index)).encode())
    h.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    h.update(np.asarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()

def _v4_versions():
    names = ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "catboost", "pydeseq2", "torch")
    out = {}
    for name in names:
        try: out[name] = _v4_metadata.version(name)
        except Exception: out[name] = "unknown"
    return out

def _v4_cache_key(X, y, sig, k_grid):
    cfg = getattr(globals().get("CFG", None), "__dict__", {})
    return {
        "format": "dat_ver_4_nested_thresholds_v1",
        "data": _v4_data_fingerprint(X, y),
        "sig": _v4_jsonable(sig),
        "config": _v4_jsonable(cfg),
        "inner_splits": int(_v4_cfg("inner_splits", 3)),
        "inner_k_stride": int(_v4_cfg("inner_k_stride", 5)),
        "inner_models": list(_v4_cfg("inner_models", ("SVM", "LR", "LGBM", "ET"))),
        "inner_full": bool(_v4_cfg("inner_full", True)),
        "k_grid": [int(k) for k in k_grid],
        "model_names": list(globals().get("MODEL_NAMES", ())),
        "weights": [float(x) for x in globals().get("WEIGHTS", ())],
        "specificity_targets": list(_v4_cfg("specificity_targets", (0.90, 0.95)) or ()),
        "versions": _v4_versions(),
    }

def _v4_fit_seed(base, *parts):
    s = int(base) & 0x7FFFFFFF
    for p in parts:
        s = (s * 1000003 + int(p) + 97) & 0x7FFFFFFF
    return s

def build_inner_splits(X_outer, y_outer, seed, outer_rep=None, outer_id=0):
    """Build inner representations and index maps for one outer training set.

    Returns ``(splits, records)``. Each split is ``(Xa, Xb, ia, ib)``;
    ``Xa``/``Xb`` are represented using DESeq2/VST/ANOVA fitted on ``ia``
    only when ``CFG.inner_full`` is true. This is deliberately a helper and
    does not write or read caches.
    """
    yy = np.asarray(y_outer, dtype=int)
    inner = list(StratifiedKFold(int(_v4_cfg("inner_splits", 3)), shuffle=True,
                                 random_state=int(seed) + int(outer_id)).split(np.zeros(len(yy)), yy))
    splits, records = [], []
    for j, (ia, ib) in enumerate(inner, 1):
        if bool(_v4_cfg("inner_full", True)):
            ri = build_representation(X_outer.iloc[ia], yy[ia], [X_outer.iloc[ib]])
            Xa, Xb = ri["Xtr"], ri["Xo"][0]
        else:
            if outer_rep is None:
                raise ValueError("outer_rep is required when inner_full=False")
            Xa, Xb = outer_rep["Xtr"][ia], outer_rep["Xtr"][ib]
        splits.append((Xa, Xb, np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)))
        records.append({"inner_fold": j, "train_indices": ia.tolist(), "validation_indices": ib.tolist(),
                        "n_train": int(len(ia)), "n_validation": int(len(ib))})
    return splits, records

def _inner_select_k_v4(y_o, splits, k_grid, models, seed):
    scores = {}
    for k in k_grid:
        oofk = {n: np.full(len(y_o), np.nan) for n in models}
        for j, (Xa, Xb, ia, ib) in enumerate(splits, 1):
            kk = min(int(k), Xa.shape[1])
            for mi, n in enumerate(models):
                fn = FIT_FNS[n]
                with v4_rng_scope(_v4_fit_seed(seed, 11, j, mi, int(k))):
                    mdl = fn(Xa[:, :kk], np.asarray(y_o)[ia])
                    oofk[n][ib] = mdl.predict_proba(Xb[:, :kk])[:, 1]
        p = soft_vote([oofk[n] for n in models], [1.0] * len(models))
        scores[int(k)] = float(roc_auc_score(y_o, p))
    top = max(scores.values())
    chosen = min(k for k, v in scores.items() if v >= top - 1e-12)
    return int(chosen), scores

def inner_thresholds(splits, y_o, k, fit_fns=None, seed=None, outer_fold=None, sample_ids=None, ensemble_names=None, ensemble_weights=None):
    """Fit inner OOF models at ``k`` and calibrate every threshold rule."""
    fit_fns = fit_fns or FIT_ALL
    yy = np.asarray(y_o, dtype=int)
    names = list(fit_fns)
    oof = {n: np.full(len(yy), np.nan) for n in names}
    fit_records = []
    base = int(_v4_cfg("seed", 42) if seed is None else seed)
    for j, (Xa, Xb, ia, ib) in enumerate(splits, 1):
        kk = min(int(k), Xa.shape[1])
        for mi, n in enumerate(names):
            with v4_rng_scope(_v4_fit_seed(base, 23, int(outer_fold or 0), j, mi, int(k))):
                mdl = fit_fns[n](Xa[:, :kk], yy[ia])
                oof[n][ib] = mdl.predict_proba(Xb[:, :kk])[:, 1]
            fit_records.append({"outer_fold": outer_fold, "inner_fold": j, "model": n,
                                "k_nominal": int(k), "k_effective": int(kk),
                                "train_indices": ia.tolist(), "validation_indices": ib.tolist()})
    vote_names = list(ensemble_names or names)
    vote_weights = list(ensemble_weights or [1.0] * len(vote_names))
    missing = [n for n in vote_names if n not in oof]
    if missing:
        raise KeyError(f"ensemble models missing from inner OOF: {missing}")
    vote = soft_vote([oof[n] for n in vote_names], vote_weights)
    oof["TEP-VOTE"] = vote
    rules = {n: threshold_rules(yy, oof[n]) for n in oof}
    audit = {"outer_fold": outer_fold, "k_nominal": int(k),
             "k_effective_by_inner_fold": [int(min(int(k), s[0].shape[1])) for s in splits],
             "sample_ids": None if sample_ids is None else [str(x) for x in sample_ids],
             "inner_splits": [{"train_indices": s[2].tolist(), "validation_indices": s[3].tolist()} for s in splits],
             "rules": rules, "fit_records": fit_records,
             "n_inner_oof": int(len(yy))}
    return rules, audit

def _v4_threshold_vector(n, folds_idx, fold_rules, name, default=0.5):
    out = np.full(n, float(default), dtype=float)
    for (_, va), rules in zip(folds_idx, fold_rules):
        out[va] = float(rules[name]["youden"])
    return out

def threshold_vectors_from_audit(y_length, folds_idx, audit_bundle, model_names=None):
    """Materialize per-sample vectors for Youden and configured specificity rules.

    This consumes only the inner calibration records in ``audit_bundle`` and
    is useful for writing an audit CSV or evaluating each operating point.
    It never computes thresholds from outer-validation probabilities.
    """
    names = list(model_names or audit_bundle.get("model_names", []))
    names = names + (["TEP-VOTE"] if "TEP-VOTE" not in names else [])
    out = {}
    for name in names:
        rule_names = set()
        for fold in audit_bundle.get("folds", []):
            rule_names.update(fold.get("rules", {}).get(name, {}).keys())
        for rule in sorted(rule_names):
            vec = np.full(int(y_length), np.nan, dtype=float)
            for (_, va), fold in zip(folds_idx, audit_bundle.get("folds", [])):
                rec = fold.get("rules", {}).get(name, {})
                if rule in rec:
                    vec[np.asarray(va, dtype=int)] = float(rec[rule])
            out[f"{name}:{rule}"] = vec
    return out

def nested_k_cv(X_train, y, folds_idx, reps, k_grid, cache_path, sig):
    """Leakage-free nested-k CV with inner-only threshold calibration.

    Returns ``(oof, chosen_df, thresholds_by_model, audit_bundle)``. The
    threshold vectors are per-sample vectors aligned to ``y`` and contain the
    Youden threshold for each outer fold; high-specificity rules are in the
    audit bundle. Legacy cache files are rejected by the versioned key.
    """
    y = np.asarray(y, dtype=int); k_grid = sorted({int(k) for k in k_grid if int(k) > 0})
    if not k_grid: raise ValueError("k_grid is empty")
    key = _v4_cache_key(X_train, y, sig, k_grid)
    path = Path(cache_path)
    if bool(_v4_cfg("resume", True)) and path.exists():
        try:
            c = pickle.load(open(path, "rb"))
            if c.get("key") == key and all(x in c for x in ("oof", "chosen", "thresholds", "audit")):
                return c["oof"], c["chosen"], c["thresholds"], c["audit"]
        except Exception:
            pass
    oof = {n: np.full(len(y), np.nan) for n in FIT_ALL}
    fold_rules, audit_rows, chosen_rows = [], [], []
    all_audit = []
    for f, (tr, va) in enumerate(folds_idx, 1):
        t0 = time.time() if "time" in globals() else None
        r, y_o = reps[f], y[tr]
        splits, split_records = build_inner_splits(X_train.iloc[tr].reset_index(drop=True), y_o,
                                                    int(_v4_cfg("seed", 42)) + f, r, f)
        k_star, scores = _inner_select_k_v4(y_o, splits, k_grid,
                                            tuple(_v4_cfg("inner_models", ("SVM", "LR", "LGBM", "ET"))),
                                            _v4_cfg("seed", 42) + f)
        rules, inner_audit = inner_thresholds(splits, y_o, k_star, FIT_ALL,
                                              _v4_cfg("seed", 42) + f, f,
                                              X_train.index.to_numpy()[tr] if hasattr(X_train, "index") else None,
                                              ensemble_names=MODEL_NAMES, ensemble_weights=WEIGHTS)
        kk = min(k_star, r["Xtr"].shape[1])
        for mi, (n, fn) in enumerate(FIT_ALL.items()):
            with v4_rng_scope(_v4_fit_seed(_v4_cfg("seed", 42), 41, f, mi, k_star)):
                mdl = fn(r["Xtr"][:, :kk], y_o)
                oof[n][va] = mdl.predict_proba(r["Xo"][0][:, :kk])[:, 1]
        vote = soft_vote([oof[n][va] for n in MODEL_NAMES], WEIGHTS)
        fold_rules.append(rules)
        sid = [str(x) for x in X_train.index.to_numpy()[tr]] if hasattr(X_train, "index") else [str(x) for x in tr]
        inner_audit["outer_train_row_ids"] = sid
        inner_audit["outer_validation_row_ids"] = [str(x) for x in X_train.index.to_numpy()[va]] if hasattr(X_train, "index") else [str(x) for x in va]
        inner_audit["inner_selection_scores"] = {str(k): float(v) for k, v in scores.items()}
        inner_audit["k_effective_outer"] = int(kk)
        all_audit.append(inner_audit)
        chosen_rows.append({"fold": f, "k_selected": int(k_star), "k_effective": int(kk), "inner_auc": float(scores[k_star])})
        for name, rr in rules.items():
            row = {"fold": f, "model": name, "k_selected": int(k_star), "k_effective": int(kk), **rr}
            audit_rows.append(row)
    # Build exact per-sample Youden vectors for all fitted models and the
    # published nine-model vote. Every value comes from the corresponding
    # inner OOF calibration, never from an outer validation prediction.
    thresholds = {n: _v4_threshold_vector(len(y), folds_idx, fold_rules, n) for n in FIT_ALL}
    if "TEP-VOTE" not in fold_rules[0]:
        raise RuntimeError("inner threshold audit lacks TEP-VOTE calibration")
    thresholds["TEP-VOTE"] = _v4_threshold_vector(len(y), folds_idx, fold_rules, "TEP-VOTE")
    p_vote = soft_vote([oof[n] for n in MODEL_NAMES], WEIGHTS)
    chosen = pd.DataFrame(chosen_rows)
    audit = {"format": "dat_ver_4_threshold_audit_v1", "folds": all_audit,
             "threshold_rows": audit_rows, "model_names": list(FIT_ALL),
             "ensemble_model_names": list(MODEL_NAMES), "weights": list(WEIGHTS),
             "data_fingerprint": _v4_data_fingerprint(X_train, y), "key": key}
    payload = {"key": key, "oof": oof, "chosen": chosen, "thresholds": thresholds, "audit": audit}
    path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(payload, open(path, "wb"))
    return oof, chosen, thresholds, audit

def repeated_nested_cv(X_train, y_tr, k_grid, base_oof, base_folds, base_thresholds=None, base_audit=None):
    """Repeated nested-k summary using thresholds returned by ``nested_k_cv``."""
    seeds = (BASE_SEED,) + tuple(s for s in _v4_cfg("repeat_seeds", (1, 2)) if s != BASE_SEED)
    rows, per_seed_chosen = [], []
    for s in seeds:
        if s == BASE_SEED:
            oof, folds_s, chosen = base_oof, base_folds, None
            th = base_thresholds
        else:
            old = CFG.seed
            try:
                with v4_rng_scope(s):
                    reps_s, _, _, folds_s = get_preprocessing(X_train, y_tr, None, s, False)
                    oof, chosen, th, audit_s = nested_k_cv(X_train, y_tr, folds_s, reps_s, k_grid,
                                                            os.path.join(CFG.out_dir, f"nested_k_cache_v4_s{s}.pkl"),
                                                            make_sig(s, len(y_tr)))
            finally:
                CFG.seed = old
        p = soft_vote([oof[n] for n in MODEL_NAMES], WEIGHTS)
        thr_vec = th["TEP-VOTE"] if isinstance(th, dict) and "TEP-VOTE" in th else np.full(len(y_tr), 0.5)
        m = metrics_at(y_tr, p, thr_vec)
        rows.append({"seed": s, **{c: m[c] for c in CV_COLS}})
        if chosen is not None: per_seed_chosen.append(chosen.assign(seed=s))
    df = pd.DataFrame(rows).set_index("seed")
    summ = pd.DataFrame({"mean": df.mean(), "SD": df.std(ddof=1)}).T if len(df) > 1 else df.copy()
    return df, summ, (pd.concat(per_seed_chosen) if per_seed_chosen else None)

# --- Original notebook cell 7: definitions and constants only ---

from pathlib import Path

import hashlib, json, re

from typing import Any, Mapping, Sequence

import numpy as np

import pandas as pd

def _cfg(k, d=None):
    return getattr(CFG, k, d)

def _csv(df, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)

def _thr(y, p):
    """Training-only threshold rules, including configured 90/95% specificity."""
    f = globals().get("threshold_rules")
    if callable(f):
        return {str(k): float(v) for k, v in f(np.asarray(y), np.asarray(p)).items()}
    from sklearn.metrics import roc_curve
    y, p = np.asarray(y, int), np.asarray(p, float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    fpr, tpr, thresholds = roc_curve(y, p)
    q = np.isfinite(thresholds)
    out = {"youden": float(thresholds[q][np.argmax((tpr - fpr)[q])])}
    for target in tuple(_cfg("specificity_targets", (0.90, 0.95))):
        vals = []
        for z in np.unique(p):
            pred = p >= z
            neg, pos = y == 0, y == 1
            spec = ((~pred) & neg).sum() / max(neg.sum(), 1)
            sens = (pred & pos).sum() / max(pos.sum(), 1)
            if spec + 1e-12 >= float(target):
                vals.append((sens, spec, float(z)))
        name = f"spec_{int(round(100 * float(target)))}"
        out[name] = max(vals, key=lambda x: (x[0], x[1], x[2]))[2] if vals else float(np.nextafter(p.max(), np.inf))
    return out

def _vote(pr, names=None):
    names = list(names or MODEL_NAMES)
    w = [WEIGHTS[list(MODEL_NAMES).index(n)] for n in names]
    return np.asarray(soft_vote([pr[n] for n in names], w), float)

def _probs(models, X):
    return {n: np.asarray(m.predict_proba(X)[:, 1], float) for n, m in models.items()}

def _exact(k, n):
    if not n:
        return (np.nan, np.nan)
    from scipy.stats import beta
    a = 0.05
    return (100 * (0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)),
            100 * (1 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)))

def _rates(y, p, t):
    """Counts plus exact Clopper-Pearson intervals for sensitivity/specificity."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    z = p >= t
    neg, pos = y == 0, y == 1
    tn, fp = int(((~z) & neg).sum()), int((z & neg).sum())
    fn, tp = int(((~z) & pos).sum()), int((z & pos).sum())
    sl, sh = _exact(tp, tp + fn)
    nl, nh = _exact(tn, tn + fp)
    return {
        "n": len(y), "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "sensitivity_%": 100 * tp / max(tp + fn, 1),
        "sensitivity_lo_%": sl, "sensitivity_hi_%": sh,
        "specificity_%": 100 * tn / max(tn + fp, 1),
        "specificity_lo_%": nl, "specificity_hi_%": nh,
        "threshold": float(t),
    }

def paired_auc_difference_ci(y, p1, p2, B=None, seed=42):
    from sklearn.metrics import roc_auc_score
    y, p1, p2 = np.asarray(y, int), np.asarray(p1, float), np.asarray(p2, float)
    if len(np.unique(y)) < 2:
        raise ValueError("AUC requires both classes")
    B = int(B or _cfg("boot_B", 2000))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = np.empty(B)
    for i in range(B):
        j = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d[i] = roc_auc_score(y[j], p1[j]) - roc_auc_score(y[j], p2[j])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta_auc": float(roc_auc_score(y, p1) - roc_auc_score(y, p2)),
            "delta_auc_lo": float(lo), "delta_auc_hi": float(hi),
            "bootstrap_B": B, "bootstrap_seed": int(seed)}

def _fingerprint(X, y, ids, tag):
    h = hashlib.sha256()
    h.update(str(tag).encode())
    h.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    h.update(np.asarray(y, int).tobytes())
    h.update("\n".join(map(str, ids)).encode())
    return h.hexdigest()[:20]

def _oof(X, y, reps, folds, k, names):
    out = {n: np.full(len(y), np.nan) for n in names}
    for f, (tr, va) in enumerate(folds, 1):
        r = reps[f]
        kk = min(int(k), r["Xtr"].shape[1])
        for n in names:
            fn = FIT_FNS[n] if n in FIT_FNS else FIT_ALL[n]
            out[n][va] = fn(r["Xtr"][:, :kk], y[tr]).predict_proba(r["Xo"][0][:, :kk])[:, 1]
    return out

def _all_oof(y, reps, folds, names):
    out = {n: np.full(len(y), np.nan) for n in names}
    for f, (tr, va) in enumerate(folds, 1):
        r = reps[f]
        for n in names:
            fn = FIT_FNS[n] if n in FIT_FNS else FIT_ALL[n]
            out[n][va] = fn(r["Xtr"], y[tr]).predict_proba(r["Xo"][0])[:, 1]
    return out

def _metrics(y, p, rules, name):
    rows = []
    for rule, t in rules.items():
        m = metrics_at(y, p, t)
        ci = _rates(y, p, t)
        row = {"variant": name, "threshold_rule": rule, "threshold": float(t)}
        row.update({k: float(v) for k, v in m.items() if k != "thr"})
        row.update({k: float(v) for k, v in ci.items()
                    if k in {"sensitivity_lo_%", "sensitivity_hi_%", "specificity_lo_%", "specificity_hi_%"}})
        rows.append(row)
    return rows

def evaluate_revision_partition(X_dev, y_dev, X_eval, y_eval, eval_ids, output_dir, seed=None, tag="site13"):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    Xd, Xe = X_dev.reset_index(drop=True), X_eval.reset_index(drop=True)
    yd, ye = np.asarray(y_dev, int), np.asarray(y_eval, int)
    if len(np.unique(yd)) < 2 or len(np.unique(ye)) < 2:
        raise ValueError("Both partitions need both classes")
    seed = int(_cfg("seed", 42) if seed is None else seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds = list(StratifiedKFold(int(_cfg("n_splits", 5)), shuffle=True, random_state=seed).split(Xd, yd))
    reps = {f: build_representation(Xd.iloc[tr], yd[tr], [Xd.iloc[va]]) for f, (tr, va) in enumerate(folds, 1)}
    stride = max(1, int(_cfg("inner_k_stride", 5)))
    mx = min(int(_cfg("sfs_max", 250)), max(len(r["genes"]) for r in reps.values()))
    ks = sorted(set(range(max(1, int(_cfg("sfs_start", 10))), mx + 1, stride)) | {mx})
    scores, candidates = {}, {}
    for k in ks:
        candidates[k] = _oof(Xd, yd, reps, folds, k, MODEL_NAMES)
        scores[k] = roc_auc_score(yd, _vote(candidates[k]))
    best = min(k for k, v in scores.items() if v >= max(scores.values()) - 1e-12)
    oof, pv = candidates[best], _vote(candidates[best])
    rules = {n: _thr(yd, oof[n]) for n in MODEL_NAMES}
    rules["TEP-VOTE"] = _thr(yd, pv)
    all_oof = _all_oof(yd, reps, folds, MODEL_NAMES)
    allvote = _vote(all_oof)
    allrules = {n: _thr(yd, all_oof[n]) for n in MODEL_NAMES}
    allrules["TEP-VOTE"] = _thr(yd, allvote)
    selection = {
        "tag": tag, "seed": seed,
        "fingerprint": _fingerprint(Xd, yd, eval_ids, tag),
        "nominal_best_k": int(best),
        "effective_fold_genes": {str(f): len(reps[f]["genes"]) for f in reps},
        "candidate_auc": {str(k): float(v) for k, v in scores.items()},
        "thresholds": {"TEP-VOTE": rules["TEP-VOTE"], "LGBM": allrules["LGBM"], "LR": allrules["LR"]},
        "threshold_source": "development-only five-fold OOF; evaluation rows never used",
        "k_grid_stride": stride,
    }
    (out / "selection_and_thresholds.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    rep = build_representation(Xd, yd, [Xe])
    ke = min(best, len(rep["genes"]))
    xt, xe = rep["Xtr"][:, :ke], rep["Xo"][0][:, :ke]
    models = fit_all(xt, yd)
    pr = _probs(models, xe)
    pvte = _vote(pr)
    base = {n: FIT_FNS[n](rep["Xtr"], yd) for n in ("LGBM", "LR")}
    pb = _probs(base, rep["Xo"][0])
    allmodels = fit_all(rep["Xtr"], yd)
    pa = _probs(allmodels, rep["Xo"][0])
    trees = [n for n in MODEL_NAMES if n in {"XGB", "LGBM", "RF", "ET", "CB", "GB"}]
    pt = _vote(pa, trees)
    ev = {"TEP-VOTE": pvte, "LGBM": pb["LGBM"], "LR": pb["LR"], "TREE-VOTE": pt}
    er = {"TEP-VOTE": rules["TEP-VOTE"], "LGBM": allrules["LGBM"],
          "LR": allrules["LR"], "TREE-VOTE": _thr(yd, _vote(all_oof, trees))}
    rows = sum((_metrics(ye, p, er[n], n) for n, p in ev.items()), [])
    delta = paired_auc_difference_ci(ye, pvte, pb["LGBM"], seed=seed)
    _csv(pd.DataFrame(rows), out / "site_holdout_metrics.csv")
    _csv(pd.DataFrame([delta]), out / "paired_auc_TEPVOTE_minus_LGBM.csv")
    _csv(pd.DataFrame({"sample_id": list(eval_ids), "y_true": ye,
                       **{f"p_{n}": p for n, p in ev.items()}}), out / "site_holdout_predictions.csv")
    return {"rep": rep, "models": models, "models_all": allmodels, "models_baseline": base,
            "k": int(ke), "nominal_k": int(best), "feature_names": rep["genes"][:ke],
            "threshold_rules": er, "oof_probs": {"TEP-VOTE": pv, "LGBM": all_oof["LGBM"], "LR": all_oof["LR"]},
            "test_probs": ev, "y_eval": ye, "eval_ids": list(eval_ids), "selection": selection,
            "metrics": pd.DataFrame(rows), "paired_auc": delta}

def _site_key(value):
    s = str(value).strip().casefold()
    s = re.sub(r"^(?:institute|institution|site)\s*[-_ ]*", "", s)
    return s.strip()

def run_site_holdout(data, output_dir=None):
    m = data.get("manifest")
    if m is None:
        m = pd.concat([data["manifest_train"], data["manifest_test"]], ignore_index=True)
    m = m.reset_index(drop=True)
    X = pd.concat([data["X_train"], data["X_test"]], ignore_index=True)
    y = np.r_[data["y_train"], data["y_test"]]
    if len(m) != len(X):
        raise ValueError("manifest/X alignment failure")
    eligible = m.get("eligible_site", m["institution"].notna()).fillna(False).astype(bool).to_numpy()
    requested = str(_cfg("site_holdout", "13"))
    requested_key = _site_key(requested)
    inst = m["institution"].fillna("").astype(str).str.strip()
    hold = eligible & inst.map(_site_key).eq(requested_key).to_numpy()
    if not hold.any():
        available = sorted(inst[eligible].drop_duplicates().tolist())
        raise ValueError(f"site_holdout={requested!r} did not match eligible institutions. Available: {available}")
    if len(np.unique(y[hold])) < 2 or len(np.unique(y[eligible & ~hold])) < 2:
        raise ValueError("site partitions must contain both classes")
    site_label = inst[hold].mode().iloc[0]
    out = Path(output_dir or Path(_cfg("out_dir", ".")) / "revision_v4/site_holdout")
    out.mkdir(parents=True, exist_ok=True)
    dev = eligible & ~hold
    _csv(pd.DataFrame([
        {"partition": "development", "n": int(dev.sum()), "NSCLC": int(y[dev].sum()), "controls": int((y[dev] == 0).sum())},
        {"partition": "held_out", "n": int(hold.sum()), "NSCLC": int(y[hold].sum()), "controls": int((y[hold] == 0).sum()), "institution": site_label},
    ]), out / "sample_counts.csv")
    _csv(m.loc[eligible].assign(y=y[eligible]), out / "verified_manifest.csv")
    return evaluate_revision_partition(X.loc[dev], y[dev], X.loc[hold], y[hold],
                                       m.loc[hold, "sample_id"].astype(str).tolist(), out, tag=site_label)

def _raw_model(data, rows):
    """Map raw-count columns to the exact model representation names."""
    mp = data.get("raw_to_model_columns", {})
    if not mp:
        return rows.copy()
    raw_columns = {str(c): c for c in rows.columns}
    d = pd.DataFrame({model: rows[raw_columns[raw]] for raw, model in mp.items() if str(raw) in raw_columns})
    renames = data.get("model_column_renames", {})
    if renames:
        d = d.rename(columns=renames)
    if d.shape[1] < 100:
        raise ValueError("too few raw genes map to model genes")
    return d

def _stage_band(value):
    """Group stage strings robustly, including IA/IIIB and Unicode dash ranges."""
    s = str(value).strip().upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    s = re.sub(r"\bSTAGE\b", " ", s)
    tokens = re.findall(r"(?<![A-Z0-9])(IV|III|II|I|[1-4])(?:[A-D])?(?![A-Z])", s)
    roman = {"1": 1, "I": 1, "2": 2, "II": 2, "3": 3, "III": 3, "4": 4, "IV": 4}
    levels = [roman[t] for t in tokens]
    if not levels:
        return "other_or_unknown"
    if max(levels) >= 3:
        return "late_III_IV"
    return "early_I_II"

def run_clinical_validation(data, primary_bundle, output_dir=None):
    """Record the symptomatic-control limitation and optionally report test-stage sensitivity.

    The current dataset does not contain an independent symptomatic non-cancer control cohort.
    This function deliberately does not fit or score a symptomatic-control analysis.
    """
    out = Path(output_dir or Path(_cfg("out_dir", ".")) / "revision_v4/clinical")
    out.mkdir(parents=True, exist_ok=True)
    rm = data.get("raw_manifest")
    if rm is None:
        rm = pd.DataFrame()
    else:
        rm = rm.reset_index(drop=True)

    # Audit availability only; never use these rows to create a performance estimate.
    n_symptomatic = 0
    if len(rm):
        if "clinical_type" in rm:
            n_symptomatic = int(rm["clinical_type"].eq("symptomatic_non_cancer").sum())
        elif "clinical_group" in rm:
            n_symptomatic = int(rm["clinical_group"].astype(str).str.contains("symptomatic", case=False, na=False).sum())
        elif "Group" in rm:
            n_symptomatic = int(rm["Group"].astype(str).str.contains("symptomatic", case=False, na=False).sum())

    limitation = {
        "status": "unavailable",
        "n_independent_symptomatic_controls": n_symptomatic,
        "analysis_performed": False,
        "reason": (
            "No independent symptomatic non-cancer control cohort is available for this study."
            if n_symptomatic == 0 else
            "Symptomatic-like rows were detected, but symptomatic-control evaluation is disabled for this revision and is not reported."
        ),
        "reviewer_request": "Reviewer 2.3 requested frozen symptomatic-control evaluation if such controls are available.",
        "manuscript_action": "State this as a limitation and avoid claiming that clinical triage has been validated on symptomatic controls.",
        "symptomatic_outputs_written": [],
    }
    (out / "clinical_validation_limitation.json").write_text(
        json.dumps(limitation, indent=2), encoding="utf-8"
    )
    (out / "clinical_validation_limitation.txt").write_text(
        "Symptomatic-control validation was not performed. The available study data do not contain "
        "an independent symptomatic non-cancer control cohort. The manuscript should state this as "
        "a limitation and should not claim symptomatic-triage validation.\n",
        encoding="utf-8",
    )

    # Stage analysis is separate from symptomatic-control validation and is run only when the
    # primary held-out test predictions and stage annotations are aligned and available.
    stage = pd.DataFrame()
    mt = data.get("manifest_test")
    y_test = np.asarray(primary_bundle.get("y_test", []), int)
    test_probs = primary_bundle.get("test_probs", {})
    p_test = np.asarray(
        test_probs.get("TEP-VOTE") if isinstance(test_probs, dict) else test_probs,
        float,
    )
    rules = primary_bundle.get("threshold_rules", {})
    tr = rules.get("TEP-VOTE", rules) if isinstance(rules, dict) else {}
    threshold = tr.get("youden") if isinstance(tr, dict) else None
    if threshold is None and isinstance(tr, dict) and tr:
        threshold = next(iter(tr.values()))

    if (
        mt is not None
        and ("stage" in mt or "Stage" in mt)
        and len(y_test) == len(p_test) == len(mt)
        and threshold is not None
    ):
        sc = "stage" if "stage" in mt else "Stage"
        temp = mt.reset_index(drop=True).assign(y=y_test, p=p_test)
        stage_rows = []
        for band, d in temp.assign(stage_band=temp[sc].map(_stage_band)).groupby("stage_band", dropna=False):
            d = d[d.y == 1]
            if len(d):
                rr = _rates(np.ones(len(d), int), d.p.to_numpy(), float(threshold))
                stage_rows.append({
                    "stage_band": str(band),
                    "n_cases": int(len(d)),
                    "sensitivity_%": rr["sensitivity_%"],
                    "sensitivity_lo_%": rr["sensitivity_lo_%"],
                    "sensitivity_hi_%": rr["sensitivity_hi_%"],
                    "threshold": float(threshold),
                })
        stage = pd.DataFrame(stage_rows)
        if len(stage):
            _csv(stage, out / "primary_test_stage_sensitivity.csv")
    else:
        (out / "stage_analysis_status.txt").write_text(
            "Stage sensitivity was not calculated because aligned stage annotations and primary "
            "held-out predictions were not available.\n",
            encoding="utf-8",
        )

    return {
        "status": limitation["status"],
        "n_symptomatic": n_symptomatic,
        "specificity": pd.DataFrame(),
        "auc": pd.DataFrame(),
        "stage": stage,
        "predictions": pd.DataFrame(),
        "limitation": limitation,
    }

def revision_claims_check():
    return pd.DataFrame([
        ("R2.1", "site-held-out institution", "required"),
        ("R2.1", "report the single held-out site and seed as a limitation", "manuscript note"),
        ("Data audit", "inspect possible cross-split patient-stem overlap and report outcome", "pending run/review"),
        ("R2.2", "filtered-gene LightGBM baseline", "required"),
        ("R2.2", "one prespecified high-specificity point", "recommended"),
        ("R2.3/R6.3", "inner-CV thresholds", "required"),
        ("R2.3", "symptomatic controls unavailable; state limitation and avoid symptomatic-triage claim", "manuscript note"),
        ("R2.3", "early-stage sensitivity with confidence intervals when stage data permit", "conditional"),
        ("R6.1", "reframe NSCLC-specific wording", "required"),
        ("R6.2", "revise complexity/contribution claims", "required"),
        ("Editor", "Declarations subheadings", "required"),
        ("R5", "no additional work per user", "none"),
    ], columns=["source", "item", "status"])

# --- Original notebook cell 29: definitions and constants only ---

from pathlib import Path

import json

import re

import numpy as np

import pandas as pd

def run_symptomatic_clinical333_v4():
    """
    Score all 333 disease-control records listed in the clinical metadata.

    Clinical Group is the source for control labels. Every selected record
    receives y_true_control=0. GEO disagreement, primary-test overlap,
    repeated profiles, and library relationships are recorded as audit flags;
    no source record is removed from this 333-record evaluation.
    """
    required = [
        "DATA_V4", "PRIMARY_BUNDLE", "CFG",
        "MODEL_NAMES", "WEIGHTS", "apply_vst", "soft_vote",
    ]
    missing = [name for name in required if name not in globals()]
    if missing:
        raise RuntimeError(
            "Run run_dat_ver4() successfully in this kernel first. "
            f"Missing: {missing}"
        )

    data = DATA_V4
    bundle = PRIMARY_BUNDLE

    def key(value):
        """Normalize an ID prefix while retaining the sample identifier."""
        value = re.sub(
            r"^countMatrix\.", "", str(value).strip(),
            flags=re.IGNORECASE,
        )
        return re.sub(r"^\d+-", "", value).casefold()

    def normalized(value):
        return re.sub(r"\s+", " ", str(value).strip()).casefold()

    # These nine clinical groups sum to 333 records. Former sarcoma is included.
    expected_group_counts = {
        "multiple sclerosis": 86,
        "pulmonary hypertension": 72,
        "pancreatic diseases": 50,
        "medically-intractable epilepsy": 44,
        "former sarcoma": 26,
        "angina pectoris": 26,
        "nstemi": 15,
        "bowel disease": 9,
        "hematuria": 5,
    }
    clinical_groups = set(expected_group_counts)

    # GEO sometimes uses a slightly different name for the same clinical group.
    # This is only an audit flag; it does not decide whether a record is included.
    geo_symptomatic_groups = clinical_groups | {
        "pancreatic disease",
        "epilepsy",
    }

    paths = {
        item["source"]: Path(item["path"])
        for item in data["source_files"]
    }
    for name in ("clinical_metadata", "geo_metadata"):
        if name not in paths or not paths[name].is_file():
            raise FileNotFoundError(f"Missing {name} source file: {paths.get(name)}")

    clinical = pd.read_csv(
        paths["clinical_metadata"],
        sep=";",
        decimal=",",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    clinical.columns = clinical.columns.str.strip()

    geo = pd.read_csv(
        paths["geo_metadata"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    geo.columns = geo.columns.str.strip()

    required_clinical = {"Sample ID", "Group"}
    required_geo = {"Sample_title", "GSM", "char_patient group"}
    if not required_clinical.issubset(clinical.columns):
        raise ValueError(
            f"Clinical metadata is missing columns: "
            f"{sorted(required_clinical - set(clinical.columns))}"
        )
    if not required_geo.issubset(geo.columns):
        raise ValueError(
            f"GEO metadata is missing columns: "
            f"{sorted(required_geo - set(geo.columns))}"
        )

    clinical["_key"] = clinical["Sample ID"].map(key)
    geo["_key"] = geo["Sample_title"].map(key)

    if clinical["_key"].eq("").any() or clinical["_key"].duplicated().any():
        raise ValueError("Clinical sample IDs are empty or ambiguous after normalization.")
    if geo["_key"].eq("").any() or geo["_key"].duplicated().any():
        raise ValueError("GEO sample IDs are empty or ambiguous after normalization.")

    geo_by_key = geo.set_index("_key", drop=False)

    raw = data["raw_counts"]
    manifest = data["raw_manifest"].reset_index(drop=True).copy()

    if not raw.index.is_unique:
        raise ValueError("Raw-count sample IDs are not unique.")
    if "raw_id" not in manifest or "sample_id" not in manifest:
        raise ValueError("The raw manifest must contain raw_id and sample_id.")
    if not manifest["raw_id"].is_unique:
        raise ValueError("Raw-manifest raw_id values are not unique.")
    if list(raw.index.astype(str)) != manifest["raw_id"].astype(str).tolist():
        raise ValueError("Raw-count and manifest ordering disagree.")

    by_raw = manifest.set_index("raw_id", drop=False)

    # Build an exact normalized-ID lookup. Do not silently overwrite collisions.
    raw_lookup = {}
    for sample_id, raw_id in zip(manifest["sample_id"], manifest["raw_id"]):
        sample_key = key(sample_id)
        if not sample_key:
            continue
        if sample_key in raw_lookup and raw_lookup[sample_key] != raw_id:
            raise ValueError(f"Ambiguous raw-count match for sample ID: {sample_id}")
        raw_lookup[sample_key] = str(raw_id)

    # Two raw-matrix IDs are shortened. Resolve them only through these explicit,
    # source-checked aliases; all other rows use normalized sample-ID matching.
    ph_pairs = [
        {
            "raw_id": "countMatrix.320-10",
            "sample_id": "Vumc-P-PH-001-010-TR1505",
            "gsm": "GSM5566135",
            "source": "Blood_Platelets_10",
            "seq2_gsm": "GSM5565886",
        },
        {
            "raw_id": "countMatrix.327-34",
            "sample_id": "Vumc-P-PH-001-034-TR1512",
            "gsm": "GSM5566136",
            "source": "Blood_Platelets_34",
            "seq2_gsm": "GSM5565900",
        },
    ]

    ph_parent_keys = set()
    relationship_rows = []

    if len(clinical) != len(raw) or len(geo) != len(raw):
        raise ValueError(
            "Cannot verify the two shortened raw IDs: the source tables and "
            "raw matrix have different row counts."
        )

    for item in ph_pairs:
        raw_id = item["raw_id"]
        parent_key = key(item["sample_id"])
        child_key = key(item["sample_id"] + "-seq2")

        if raw_id not in raw.index:
            raise ValueError(f"Expected shortened raw ID is missing: {raw_id}")

        # Verify the source-table position for this known shortened identifier.
        position = raw.index.get_loc(raw_id)
        clinical_id_at_position = key(clinical.iloc[position]["Sample ID"])
        geo_id_at_position = key(geo.iloc[position]["Sample_title"])
        if (
            clinical_id_at_position != parent_key
            or geo_id_at_position != parent_key
        ):
            raise ValueError(
                f"Source metadata did not verify the shortened raw ID {raw_id}."
            )

        if parent_key not in geo_by_key.index or child_key not in geo_by_key.index:
            raise ValueError(f"Missing GEO parent/constituent metadata for {parent_key}")

        parent_geo = geo_by_key.loc[parent_key]
        child_geo = geo_by_key.loc[child_key]
        description = str(parent_geo.get("Sample_description", "")).casefold()

        if (
            str(parent_geo["GSM"]) != item["gsm"]
            or str(parent_geo.get("Sample_source_name_ch1", "")) != item["source"]
            or str(child_geo["GSM"]) != item["seq2_gsm"]
            or "merg" not in description
            or child_key not in description
            or child_key not in raw_lookup
        ):
            raise ValueError(
                f"GEO metadata did not verify the parent/constituent relationship "
                f"for {parent_key}."
            )

        if parent_key in raw_lookup and raw_lookup[parent_key] != raw_id:
            raise ValueError(f"Short-ID alias collides with another sample: {parent_key}")

        raw_lookup[parent_key] = raw_id
        ph_parent_keys.add(parent_key)

        relationship_rows.append({
            "sample_id": item["sample_id"],
            "merged_raw_id": raw_id,
            "constituent_sample_id": item["sample_id"] + "-seq2",
            "constituent_raw_id": raw_lookup[child_key],
            "merged_GSM": item["gsm"],
            "constituent_GSM": item["seq2_gsm"],
            "relationship": "GEO identifies the seq2 library as part of the merged sample",
        })

    # Select symptomatic controls by the clinical table's Group and Sample ID.
    source = clinical.loc[
        clinical["Group"].map(normalized).isin(clinical_groups)
    ].copy()

    actual_group_counts = source["Group"].map(normalized).value_counts().to_dict()
    if actual_group_counts != expected_group_counts:
        raise ValueError(
            "The clinical ID/group selection did not match the expected 333 records. "
            f"Observed counts: {actual_group_counts}"
        )

    if len(source) != 333:
        raise ValueError(f"Expected 333 clinical records, found {len(source)}.")

    records = []
    for _, clinical_row in source.iterrows():
        sample_key = clinical_row["_key"]

        if sample_key not in geo_by_key.index:
            raise ValueError(f"No GEO metadata matched clinical ID {clinical_row['Sample ID']!r}.")
        if sample_key not in raw_lookup:
            raise ValueError(f"No raw-count sample ID matched {clinical_row['Sample ID']!r}.")

        geo_row = geo_by_key.loc[sample_key]
        raw_id = raw_lookup[sample_key]
        row = by_raw.loc[raw_id].to_dict()

        parent_key = re.sub(r"-seq2$", "", sample_key)
        is_known_pair = parent_key in ph_parent_keys
        is_constituent = is_known_pair and sample_key.endswith("-seq2")

        row.update({
            "raw_id": raw_id,
            "sample_id": clinical_row["Sample ID"],
            "clinical_group": clinical_row["Group"],
            "geo_group": geo_row["char_patient group"],
            "gsm": geo_row["GSM"],
            "geo_source_name": geo_row.get("Sample_source_name_ch1", ""),
            "institution": clinical_row.get("Sample-supplying institution", ""),
            "age": clinical_row.get("Age", ""),
            "sex": clinical_row.get("Sex", ""),
            "clinical_GEO_group_disagreement": (
                normalized(geo_row["char_patient group"])
                not in geo_symptomatic_groups
            ),
            "library_role": (
                "constituent_seq2" if is_constituent
                else "merged_parent" if is_known_pair
                else "single_record"
            ),
            "patient_identity_verified": False,
        })
        records.append(row)

    records = pd.DataFrame(records).reset_index(drop=True)

    for column in ("raw_id", "sample_id", "gsm"):
        if not records[column].is_unique:
            raise ValueError(f"Matched symptomatic records have duplicate {column} values.")

    # Keep overlap information as audit flags. Do not remove any of the 333 rows.
    train = data["manifest_train"].reset_index(drop=True)
    test = data["manifest_test"].reset_index(drop=True)

    train_keys = set(train["sample_id"].map(key))
    test_keys = set(test["sample_id"].map(key))
    train_gsms = {
        str(value) for value in train["gsm"].fillna("").tolist()
        if str(value).strip()
    }
    test_gsms = {
        str(value) for value in test["gsm"].fillna("").tolist()
        if str(value).strip()
    }

    records["in_primary_training"] = (
        records["sample_id"].map(key).isin(train_keys)
        | records["gsm"].astype(str).isin(train_gsms)
    )
    records["in_primary_test"] = (
        records["sample_id"].map(key).isin(test_keys)
        | records["gsm"].astype(str).isin(test_gsms)
    )

    # This flag is informative; it does not exclude a record from scoring.
    counts = raw.loc[records["raw_id"].astype(str)]
    records["exact_count_profile_repeated"] = counts.duplicated(
        keep=False
    ).to_numpy()

    # Use the existing frozen normalization, features, models, and threshold.
    # No preprocessing, model fitting, or threshold selection is repeated.
    rep = bundle["rep"]
    genes = list(rep["genes"])
    k = int(bundle["k"])
    models = bundle["models"]
    model_names = list(MODEL_NAMES)
    weights = np.asarray(WEIGHTS, dtype=float)

    if not 1 <= k <= len(genes):
        raise ValueError("Invalid frozen feature count.")
    if list(bundle.get("feature_names", genes[:k])) != genes[:k]:
        raise ValueError("Frozen feature names disagree with the ranked genes.")
    if any(name not in models for name in model_names):
        raise ValueError("A frozen ensemble model is missing.")
    if (
        len(weights) != len(model_names)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid ensemble weights.")

    raw_to_model = data["raw_to_model_columns"]
    renames = data.get("model_column_renames", {})
    mapped_columns = {
        raw_gene: renames.get(model_gene, model_gene)
        for raw_gene, model_gene in raw_to_model.items()
        if raw_gene in counts.columns
    }

    if len(set(mapped_columns.values())) != len(mapped_columns):
        raise ValueError("Raw-to-model gene mapping is not one-to-one.")

    mapped = counts.loc[:, list(mapped_columns)].rename(columns=mapped_columns)
    missing_norm_genes = set(rep["norm"]["cols"]) - set(mapped.columns)
    if missing_norm_genes:
        raise ValueError(
            f"Missing {len(missing_norm_genes)} genes needed for frozen normalization."
        )

    vst = apply_vst(mapped, rep["norm"])
    missing_ranked_genes = set(genes) - set(vst.columns)
    if missing_ranked_genes:
        raise ValueError(
            f"Missing {len(missing_ranked_genes)} frozen ranked genes after normalization."
        )

    X = rep["scaler"].transform(
        vst.loc[:, genes].to_numpy(dtype=float)
    )[:, :k]

    if X.shape != (333, k) or not np.isfinite(X).all():
        raise ValueError(f"Unexpected or nonfinite feature matrix: {X.shape}")

    probabilities = [
        np.asarray(models[name].predict_proba(X)[:, 1], dtype=float)
        for name in model_names
    ]
    p = np.asarray(soft_vote(probabilities, weights.tolist()), dtype=float)
    threshold = float(bundle["threshold_rules"]["TEP-VOTE"]["youden"])

    if (
        len(p) != 333
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or not np.isfinite(threshold)
    ):
        raise ValueError("Invalid frozen probabilities or threshold.")

    # All nine clinical disease groups are symptomatic-control rows (class 0).
    records["y_true_control"] = 0
    records["p_TEP_VOTE"] = p
    records["frozen_threshold"] = threshold
    records["predicted_NSCLC"] = (p >= threshold).astype(int)

    def summarize(frame):
        n = len(frame)
        fp = int(frame["predicted_NSCLC"].sum())
        tn = n - fp
        return {
            "n_source_records": n,
            "TN": tn,
            "FP": fp,
            "specificity_%": 100.0 * tn / n if n else np.nan,
            "false_positive_rate_%": 100.0 * fp / n if n else np.nan,
            "frozen_threshold": threshold,
            "note": (
                "Descriptive record-level result; includes related library "
                "records and any primary-test overlap. Independent patient "
                "identities are unverified."
            ),
        }

    overall = summarize(records)

    group_rows = []
    for group, frame in records.groupby("clinical_group", sort=True):
        row = summarize(frame)
        row["clinical_group"] = str(group)
        row["primary_test_overlap_records"] = int(frame["in_primary_test"].sum())
        row["constituent_library_records"] = int(
            frame["library_role"].eq("constituent_seq2").sum()
        )
        group_rows.append(row)

    group_results = pd.DataFrame(group_rows)

    # Include a direct audit of which clinical IDs were matched and scored.
    audit_columns = [
        "sample_id",
        "raw_id",
        "clinical_group",
        "geo_group",
        "clinical_GEO_group_disagreement",
        "library_role",
        "in_primary_training",
        "in_primary_test",
        "exact_count_profile_repeated",
        "y_true_control",
        "p_TEP_VOTE",
        "frozen_threshold",
        "predicted_NSCLC",
    ]
    audit = records[audit_columns].copy()

    output = (
        Path(CFG.out_dir)
        / "revision_v4"
        / "symptomatic_control_all_333"
    )
    output.mkdir(parents=True, exist_ok=True)

    audit.to_csv(output / "all_333_symptomatic_control_predictions.csv", index=False)
    group_results.to_csv(output / "specificity_by_clinical_group.csv", index=False)
    pd.DataFrame([overall]).to_csv(output / "overall_specificity.csv", index=False)
    pd.DataFrame(relationship_rows).to_csv(
        output / "known_library_relationships.csv", index=False
    )

    summary = {
        "test_cohort": "All clinical-table records in the nine symptomatic disease groups",
        "clinical_source_records": int(len(records)),
        "unique_sample_ids": int(records["sample_id"].nunique()),
        "group_counts": {
            str(group): int(count)
            for group, count in records["clinical_group"].value_counts().items()
        },
        "primary_training_overlap_records": int(records["in_primary_training"].sum()),
        "primary_test_overlap_records": int(records["in_primary_test"].sum()),
        "constituent_library_records": int(
            records["library_role"].eq("constituent_seq2").sum()
        ),
        "exact_duplicate_profile_records": int(
            records["exact_count_profile_repeated"].sum()
        ),
        "verified_independent_patient_count": None,
        "preprocessing_refit": False,
        "model_refit": False,
        "threshold_refit": False,
        "overall_descriptive_result": overall,
        "output_directory": str(output),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("Clinical symptomatic-control records scored:", len(records))
    print("Unique clinical sample IDs:", records["sample_id"].nunique())
    print("\nClinical groups:")
    print(
        records["clinical_group"]
        .value_counts()
        .rename_axis("clinical_group")
        .to_string()
    )
    print("\nPrimary-test overlap records:", int(records["in_primary_test"].sum()))
    print("Constituent sequencing-library records:", int(
        records["library_role"].eq("constituent_seq2").sum()
    ))
    print(f"Frozen threshold: {threshold:.6f}")
    print(
        f"All-333 descriptive specificity: "
        f"{overall['specificity_%']:.2f}% "
        f"(TN={overall['TN']}, FP={overall['FP']})"
    )
    print("Independent patient count remains unverified.")
    print("Saved to:", output)

    return records, group_results, summary

# Inert state: no paths are created and no model is fitted on import.
CFG = None
BASE_SEED = 42
REP_DIR = None
WEIGHTS = [1.0] * len(MODEL_NAMES)
DEVICE = torch.device("cpu")
RUN_OPTIONAL_POSTRUN_SECTIONS = False
DATA_V4 = None
PRIMARY_BUNDLE = None
log = logging.getLogger("tepvote")


def configure(cfg=None, *, device="cpu"):
    """Bind portable run state without reading data, seeding or fitting models.

    Relative data/output paths resolve against cfg.project_root. CPU is the
    default recorded for the completed nested-v6 run; selecting CUDA can change
    reproducibility. State left by an earlier workflow is cleared explicitly.
    """
    global CFG, BASE_SEED, REP_DIR, WEIGHTS, DEVICE, ABL
    global DATA_V4, PRIMARY_BUNDLE
    if cfg is None:
        cfg = Config()
    if not isinstance(cfg, Config):
        raise TypeError("cfg must be an engine.Config instance")
    if device not in {"cpu", "cuda", "auto"}:
        raise ValueError("device must be cpu, cuda, or auto")
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if not np.isclose(cfg.svm_C, cfg.published_svm_C):
        raise ValueError("SVM C provenance mismatch: reconcile configuration with the reported analyses")
    project = Path(cfg.project_root).expanduser().resolve()
    cfg.project_root = str(project)
    for name in ("data_dir", "out_dir"):
        value = getattr(cfg, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"cfg.{name} must be a nonempty path string")
        path = Path(value).expanduser()
        setattr(cfg, name, str((project / path).resolve() if not path.is_absolute() else path.resolve()))
    CFG = cfg
    BASE_SEED = int(cfg.seed)
    REP_DIR = str(Path(cfg.out_dir) / "report_ver_4")
    WEIGHTS = [cfg.w_svm, cfg.w_xgb, cfg.w_lgbm, cfg.w_lr, cfg.w_rf,
               cfg.w_et, cfg.w_cb, cfg.w_gb, cfg.w_mlp]
    DEVICE = torch.device(selected)
    ABL = {"imbalance": True}
    DATA_V4 = None
    PRIMARY_BUNDLE = None
    matplotlib.use("Agg")
    return cfg
