# ============================================================
# Ensemble Method — STACKING v2 (Upgraded)
# Improvements:
#   1. New base models: CatBoost, HistGradientBoosting, MLP, KNN
#   2. Probability calibration on all base models
#   3. Combined MCC + AUROC objective (0.6 / 0.4 weighted)
#   4. Extended meta-learner choices: Ridge, CatBoost
#   5. Honest nested-CV threshold evaluation
# ============================================================

import numpy as np
import pandas as pd
import optuna
import warnings

from sklearn.linear_model        import LogisticRegression, RidgeClassifier
from sklearn.ensemble            import (RandomForestClassifier,
                                         ExtraTreesClassifier,
                                         HistGradientBoostingClassifier)
from sklearn.svm                 import SVC
from sklearn.neural_network      import MLPClassifier
from sklearn.neighbors           import KNeighborsClassifier
from sklearn.preprocessing       import StandardScaler
from sklearn.pipeline            import Pipeline
from sklearn.calibration         import CalibratedClassifierCV
from sklearn.model_selection     import StratifiedKFold, cross_val_predict
from sklearn.metrics             import roc_auc_score, matthews_corrcoef

import xgboost  as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ────────────────────────────────────────────────────────────
# 1. Load Data
# ────────────────────────────────────────────────────────────
BASE = r"<WORKSPACE>\python_desque2\Binary\data\ranked rf"

def load_numeric_features(filepath):
    df = pd.read_csv(filepath, low_memory=False)
    return df.select_dtypes(include=[np.number]).values.astype(float)

X_train = load_numeric_features(f"{BASE}\\X_train_rF_DEG_train.csv")
X_test  = load_numeric_features(f"{BASE}\\X_test_rF_DEG_train.csv")
y_train = pd.read_csv(f"{BASE}\\y_train_rF_DEG_train.csv", low_memory=False)["cancer_type"].values.astype(int)
y_test  = pd.read_csv(f"{BASE}\\y_test_rF_DEG_train.csv",  low_memory=False)["cancer_type"].values.astype(int)

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"y_train distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")

CV       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
CV_INNER = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)   # for threshold calibration


# ────────────────────────────────────────────────────────────
# 2. Build Base Models (with probability calibration)
# ────────────────────────────────────────────────────────────
def build_base_models(trial):
    """
    Returns a dict of calibrated base models.
    Calibration wraps each estimator in CalibratedClassifierCV (isotonic regression,
    3-fold inner CV), which corrects raw probability outputs and generally improves
    meta-learner quality.
    """

    def calibrate(est):
        return CalibratedClassifierCV(est, method="isotonic", cv=3)

    # ── Gradient Boosting family ────────────────────────────
    xgb_raw = xgb.XGBClassifier(
        n_estimators     = trial.suggest_int(  "xgb_n_est",      100, 400, step=50),
        learning_rate    = trial.suggest_float("xgb_lr",         0.01, 0.2,  log=True),
        max_depth        = trial.suggest_int(  "xgb_depth",      3, 9),
        subsample        = trial.suggest_float("xgb_sub",        0.5, 1.0),
        colsample_bytree = trial.suggest_float("xgb_col",        0.5, 1.0),
        reg_alpha        = trial.suggest_float("xgb_alpha",      1e-4, 10.0, log=True),
        reg_lambda       = trial.suggest_float("xgb_lambda",     1e-4, 10.0, log=True),
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )

    lgb_raw = lgb.LGBMClassifier(
        n_estimators      = trial.suggest_int(  "lgb_n_est",     100, 400, step=50),
        learning_rate     = trial.suggest_float("lgb_lr",        0.01, 0.2,  log=True),
        max_depth         = trial.suggest_int(  "lgb_depth",     3, 9),
        num_leaves        = trial.suggest_int(  "lgb_leaves",    20, 150),
        subsample         = trial.suggest_float("lgb_sub",       0.5, 1.0),
        min_child_samples = trial.suggest_int(  "lgb_min_child", 5, 50),
        random_state=42, n_jobs=-1, verbose=-1,
    )

    # NEW ── HistGradientBoosting (sklearn's fast GBDT) ──────
    hgb_raw = HistGradientBoostingClassifier(
        max_iter        = trial.suggest_int(  "hgb_iter",      100, 400, step=50),
        learning_rate   = trial.suggest_float("hgb_lr",        0.01, 0.2, log=True),
        max_depth       = trial.suggest_int(  "hgb_depth",     3, 9),
        min_samples_leaf= trial.suggest_int(  "hgb_min_leaf",  5, 50),
        random_state=42,
    )

    # NEW ── CatBoost ─────────────────────────────────────────
    cat_raw = CatBoostClassifier(
        iterations    = trial.suggest_int(  "cat_iter",   100, 400, step=50),
        learning_rate = trial.suggest_float("cat_lr",     0.01, 0.2, log=True),
        depth         = trial.suggest_int(  "cat_depth",  3, 9),
        l2_leaf_reg   = trial.suggest_float("cat_l2",     1e-4, 10.0, log=True),
        random_seed=42, verbose=0,
    )

    # ── Tree ensembles ──────────────────────────────────────
    rf_raw = RandomForestClassifier(
        n_estimators      = trial.suggest_int(  "rf_n_est",    100, 400, step=50),
        max_depth         = trial.suggest_int(  "rf_depth",    3, 20),
        min_samples_split = trial.suggest_int(  "rf_min_split",2, 20),
        min_samples_leaf  = trial.suggest_int(  "rf_min_leaf", 1, 10),
        max_features      = trial.suggest_categorical("rf_feat", ["sqrt", "log2"]),
        random_state=42, n_jobs=-1,
    )

    et_raw = ExtraTreesClassifier(
        n_estimators      = trial.suggest_int(  "et_n_est",    100, 400, step=50),
        max_depth         = trial.suggest_int(  "et_depth",    3, 20),
        min_samples_split = trial.suggest_int(  "et_min_split",2, 20),
        min_samples_leaf  = trial.suggest_int(  "et_min_leaf", 1, 10),
        max_features      = trial.suggest_categorical("et_feat", ["sqrt", "log2"]),
        random_state=42, n_jobs=-1,
    )

    # ── Linear / kernel ────────────────────────────────────
    lr_raw = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C      = trial.suggest_float("lr_C",     1e-3, 100.0, log=True),
            solver = trial.suggest_categorical("lr_solver", ["lbfgs", "saga"]),
            max_iter=2000, random_state=42, n_jobs=-1,
        )),
    ])

    svm_raw = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            C     = trial.suggest_float("svm_C",     1e-2, 100.0, log=True),
            gamma = trial.suggest_float("svm_gamma", 1e-4, 1.0,   log=True),
            kernel="rbf", probability=True, random_state=42,
        )),
    ])

    # NEW ── MLP ──────────────────────────────────────────────
    mlp_raw = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes = trial.suggest_categorical(
                "mlp_layers", [(128,64), (256,128), (128,64,32), (64,32)]),
            activation  = trial.suggest_categorical("mlp_act", ["relu", "tanh"]),
            alpha       = trial.suggest_float("mlp_alpha", 1e-5, 1e-1, log=True),
            learning_rate_init = trial.suggest_float("mlp_lr", 1e-4, 1e-2, log=True),
            max_iter=500, random_state=42, early_stopping=True,
        )),
    ])

    # NEW ── KNN ──────────────────────────────────────────────
    knn_raw = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(
            n_neighbors = trial.suggest_int("knn_k", 3, 21, step=2),
            weights     = trial.suggest_categorical("knn_w", ["uniform", "distance"]),
            metric      = trial.suggest_categorical("knn_m", ["euclidean", "cosine"]),
            n_jobs=-1,
        )),
    ])

    # Wrap everything in isotonic calibration
    return {
        "XGBoost"            : calibrate(xgb_raw),
        "LightGBM"           : calibrate(lgb_raw),
        "HistGradBoost"      : calibrate(hgb_raw),
        "CatBoost"           : calibrate(cat_raw),
        "RandomForest"       : calibrate(rf_raw),
        "ExtraTrees"         : calibrate(et_raw),
        "LogisticRegression" : calibrate(lr_raw),
        "SVM_RBF"            : calibrate(svm_raw),
        "MLP"                : calibrate(mlp_raw),
        "KNN"                : calibrate(knn_raw),
    }


# ────────────────────────────────────────────────────────────
# 3. Build Meta-Learner
#    NEW options: Ridge, CatBoost (alongside XGBoost / LogReg)
# ────────────────────────────────────────────────────────────
def build_meta_learner(trial):
    meta_type = trial.suggest_categorical(
        "meta_type", ["xgboost", "catboost", "logreg", "ridge"]
    )

    if meta_type == "xgboost":
        return xgb.XGBClassifier(
            n_estimators  = trial.suggest_int(  "meta_xgb_n_est", 50, 200, step=50),
            learning_rate = trial.suggest_float("meta_xgb_lr",    0.01, 0.3, log=True),
            max_depth     = trial.suggest_int(  "meta_xgb_depth", 2, 5),
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
    elif meta_type == "catboost":
        return CatBoostClassifier(
            iterations    = trial.suggest_int(  "meta_cat_iter",  50, 200, step=50),
            learning_rate = trial.suggest_float("meta_cat_lr",    0.01, 0.3, log=True),
            depth         = trial.suggest_int(  "meta_cat_depth", 2, 5),
            random_seed=42, verbose=0,
        )
    elif meta_type == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=trial.suggest_float("meta_lr_C", 1e-3, 100.0, log=True),
                max_iter=2000, random_state=42,
            )),
        ])
    else:  # ridge
        return Pipeline([
            ("scaler", StandardScaler()),
            # RidgeClassifier doesn't support predict_proba; wrap with calibration
            ("clf", CalibratedClassifierCV(
                RidgeClassifier(alpha=trial.suggest_float("meta_ridge_alpha", 1e-2, 100.0, log=True)),
                method="isotonic", cv=3,
            )),
        ])


# ────────────────────────────────────────────────────────────
# 4. Combined Objective: 0.6 × MCC + 0.4 × AUROC
# ────────────────────────────────────────────────────────────
def combined_score(y_true, proba):
    """
    Sweep thresholds to maximise MCC, then combine with AUROC.
    Returns a scalar in [-1, 1] (higher is better).
    """
    best_mcc = max(
        matthews_corrcoef(y_true, (proba >= t).astype(int))
        for t in np.linspace(0.2, 0.8, 61)
    )
    auroc = roc_auc_score(y_true, proba)
    return 0.6 * best_mcc + 0.4 * auroc


# ────────────────────────────────────────────────────────────
# 5. Optuna Objective
# ────────────────────────────────────────────────────────────
def objective(trial):
    base_models  = build_base_models(trial)
    meta_learner = build_meta_learner(trial)
    n_base = len(base_models)

    # ── OOF predictions from base models ──────────────────
    oof_meta = np.zeros((X_train.shape[0], n_base))
    for i, (name, model) in enumerate(base_models.items()):
        oof_meta[:, i] = cross_val_predict(
            model, X_train, y_train, cv=CV, method="predict_proba"
        )[:, 1]

    # ── Meta-learner OOF predictions ──────────────────────
    meta_oof = cross_val_predict(
        meta_learner, oof_meta, y_train, cv=CV, method="predict_proba"
    )[:, 1]

    return combined_score(y_train, meta_oof)


# ────────────────────────────────────────────────────────────
# 6. Run Optimization
# ────────────────────────────────────────────────────────────
print("Starting Stacking Ensemble Optimization (v2)...")

study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
)
study.optimize(objective, n_trials=50, show_progress_bar=True)

print(f"\n🏆 Best OOF Combined Score (0.6×MCC + 0.4×AUROC): {study.best_value:.4f}")
print("Best Parameters:")
for k, v in sorted(study.best_params.items()):
    print(f"  {k:35s} = {v}")


# ────────────────────────────────────────────────────────────
# 7. Rebuild Final Models from Best Params
# ────────────────────────────────────────────────────────────
best = study.best_params

def calibrate(est):
    return CalibratedClassifierCV(est, method="isotonic", cv=3)

FINAL_BASE = {
    "XGBoost": calibrate(xgb.XGBClassifier(
        n_estimators=best["xgb_n_est"], learning_rate=best["xgb_lr"],
        max_depth=best["xgb_depth"], subsample=best["xgb_sub"],
        colsample_bytree=best["xgb_col"], reg_alpha=best["xgb_alpha"],
        reg_lambda=best["xgb_lambda"], eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )),
    "LightGBM": calibrate(lgb.LGBMClassifier(
        n_estimators=best["lgb_n_est"], learning_rate=best["lgb_lr"],
        max_depth=best["lgb_depth"], num_leaves=best["lgb_leaves"],
        subsample=best["lgb_sub"], min_child_samples=best["lgb_min_child"],
        random_state=42, n_jobs=-1, verbose=-1,
    )),
    "HistGradBoost": calibrate(HistGradientBoostingClassifier(
        max_iter=best["hgb_iter"], learning_rate=best["hgb_lr"],
        max_depth=best["hgb_depth"], min_samples_leaf=best["hgb_min_leaf"],
        random_state=42,
    )),
    "CatBoost": calibrate(CatBoostClassifier(
        iterations=best["cat_iter"], learning_rate=best["cat_lr"],
        depth=best["cat_depth"], l2_leaf_reg=best["cat_l2"],
        random_seed=42, verbose=0,
    )),
    "RandomForest": calibrate(RandomForestClassifier(
        n_estimators=best["rf_n_est"], max_depth=best["rf_depth"],
        min_samples_split=best["rf_min_split"], min_samples_leaf=best["rf_min_leaf"],
        max_features=best["rf_feat"], random_state=42, n_jobs=-1,
    )),
    "ExtraTrees": calibrate(ExtraTreesClassifier(
        n_estimators=best["et_n_est"], max_depth=best["et_depth"],
        min_samples_split=best["et_min_split"], min_samples_leaf=best["et_min_leaf"],
        max_features=best["et_feat"], random_state=42, n_jobs=-1,
    )),
    "LogisticRegression": calibrate(Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=best["lr_C"], solver=best["lr_solver"],
                                    max_iter=2000, random_state=42, n_jobs=-1)),
    ])),
    "SVM_RBF": calibrate(Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(C=best["svm_C"], gamma=best["svm_gamma"],
                    kernel="rbf", probability=True, random_state=42)),
    ])),
    "MLP": calibrate(Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=best["mlp_layers"], activation=best["mlp_act"],
            alpha=best["mlp_alpha"], learning_rate_init=best["mlp_lr"],
            max_iter=500, random_state=42, early_stopping=True,
        )),
    ])),
    "KNN": calibrate(Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(
            n_neighbors=best["knn_k"], weights=best["knn_w"],
            metric=best["knn_m"], n_jobs=-1,
        )),
    ])),
}

# Meta-learner
if best["meta_type"] == "xgboost":
    FINAL_META = xgb.XGBClassifier(
        n_estimators=best["meta_xgb_n_est"], learning_rate=best["meta_xgb_lr"],
        max_depth=best["meta_xgb_depth"], eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
elif best["meta_type"] == "catboost":
    FINAL_META = CatBoostClassifier(
        iterations=best["meta_cat_iter"], learning_rate=best["meta_cat_lr"],
        depth=best["meta_cat_depth"], random_seed=42, verbose=0,
    )
elif best["meta_type"] == "logreg":
    FINAL_META = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=best["meta_lr_C"], max_iter=2000, random_state=42)),
    ])
else:  # ridge
    FINAL_META = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            RidgeClassifier(alpha=best["meta_ridge_alpha"]),
            method="isotonic", cv=3,
        )),
    ])


# ────────────────────────────────────────────────────────────
# 8. Build Meta-Features & Train
# ────────────────────────────────────────────────────────────
n_base      = len(FINAL_BASE)
oof_meta_X  = np.zeros((X_train.shape[0], n_base))
test_meta_X = np.zeros((X_test.shape[0],  n_base))

print("\nBuilding meta-features...")
for i, (name, model) in enumerate(FINAL_BASE.items()):
    oof_meta_X[:, i] = cross_val_predict(
        model, X_train, y_train, cv=CV, method="predict_proba"
    )[:, 1]
    model.fit(X_train, y_train)
    test_meta_X[:, i] = model.predict_proba(X_test)[:, 1]
    print(f"  ✔ {name}")

FINAL_META.fit(oof_meta_X, y_train)
meta_test_proba = FINAL_META.predict_proba(test_meta_X)[:, 1]

# ── Honest threshold calibration via nested inner-CV on OOF ───────────────
# We tune threshold on OOF predictions from a *fresh* inner CV,
# avoiding any look-ahead into the test set.
meta_oof_proba = cross_val_predict(
    FINAL_META, oof_meta_X, y_train, cv=CV_INNER, method="predict_proba"
)[:, 1]

best_thr, best_mcc = 0.5, -1.0
for t in np.linspace(0.1, 0.9, 81):
    mcc = matthews_corrcoef(y_train, (meta_oof_proba >= t).astype(int))
    if mcc > best_mcc:
        best_mcc, best_thr = mcc, t

y_pred = (meta_test_proba >= best_thr).astype(int)


# ────────────────────────────────────────────────────────────
# 9. Results
# ────────────────────────────────────────────────────────────
from sklearn.metrics import classification_report

print("\n" + "="*60)
print("  STACKING ENSEMBLE v2 — FINAL RESULTS")
print("="*60)
print(f"  Meta-Learner         : {best['meta_type']}")
print(f"  Decision Threshold   : {best_thr:.2f}")
print(f"  Test AUROC           : {roc_auc_score(y_test, meta_test_proba):.4f}")
print(f"  Test MCC             : {matthews_corrcoef(y_test, y_pred):.4f}")
print("="*60)
print(classification_report(y_test, y_pred, digits=6))
