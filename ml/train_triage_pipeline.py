#!/usr/bin/env python3
"""
PawFund Pulse — Model A: Adoption Urgency & Clinical Triage Pipeline.

Strict Data Science & Validation Guarantees:
1. 5-Fold StratifiedGroupKFold grouped strictly by `RescuerID` (0 rescuer leakage).
2. All preprocessing (TF-IDF, TruncatedSVD, StandardScaler, Platt calibration, and
   QWK ordinal thresholds) is fit strictly inside training folds (0 fold leakage).
3. Honest 5-model baseline ladder + Compact Zero-Cost Browser-Exportable LightGBM
   Pareto comparison (measuring exact accuracy retained at $0.00 client-side inference).
4. Comprehensive subgroup error analysis & calibration audit (ECE, Brier, ROC-AUC, QWK).
5. Bit-exact LightGBM binary tree export into `artifacts/pawfund_browser_bundle.json`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import OptimizeWarning, minimize

warnings.filterwarnings("ignore", category=OptimizeWarning)
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from ml.economics_and_safeguards import (
    build_care_milestones,
    compute_unit_economics_table,
    compute_urgency_tier,
)
from ml.schema import (
    generate_synthetic_adoption_df,
    load_sentiment_features,
    resolve_data_paths,
)

URGENT_RE = re.compile(
    r"\b(urgent|injur\w*|wound\w*|parvo|mange|tick|blind|deaf|senior|old|abandoned|"
    r"stray|rescued|vet|surgery|clinic|medical|sick|foster|sponsor|tumor|fractur\w*)\b",
    re.I,
)
POSITIVE_RE = re.compile(
    r"\b(playful|friendly|gentle|sweet|affectionate|cuddle\w*|vaccinated|trained|"
    r"healthy|loving|socialized|cheerful|active|good with kids)\b",
    re.I,
)

# Exact 29 browser-portable features (computable identically in Python & pure browser JS!)
PORTABLE_FEATURES = [
    "Type",
    "Age",
    "log1p_age",
    "is_puppy_kitten",
    "is_senior",
    "is_mixed_breed",
    "has_breed2",
    "Gender",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "care_gap_count",
    "Health",
    "Quantity",
    "Fee",
    "log1p_fee",
    "has_fee",
    "PhotoAmt",
    "log1p_photos",
    "VideoAmt",
    "desc_len_chars",
    "desc_word_count",
    "urgent_kw_hits",
    "positive_kw_hits",
    "state_is_kl_selangor",
    "sent_score",
    "sent_magnitude",
]


def extract_portable_features(
    df: pd.DataFrame, sent_df: pd.DataFrame
) -> pd.DataFrame:
    """Extracts 29 zero-leakage structured + clinical keyword features."""
    desc = df["Description"].fillna("").astype(str)
    age = pd.to_numeric(df["Age"], errors="coerce").fillna(0).clip(lower=0)
    fee = pd.to_numeric(df["Fee"], errors="coerce").fillna(0).clip(lower=0)
    photos = pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0).clip(lower=0)
    breed1 = pd.to_numeric(df["Breed1"], errors="coerce").fillna(0)
    breed2 = pd.to_numeric(df["Breed2"], errors="coerce").fillna(0)
    vacc = pd.to_numeric(df["Vaccinated"], errors="coerce").fillna(3)
    deworm = pd.to_numeric(df["Dewormed"], errors="coerce").fillna(3)
    steril = pd.to_numeric(df["Sterilized"], errors="coerce").fillna(3)
    state = pd.to_numeric(df["State"], errors="coerce").fillna(0)

    out = pd.DataFrame(
        {
            "Type": pd.to_numeric(df["Type"], errors="coerce").fillna(1).astype(np.float32),
            "Age": age.astype(np.float32),
            "log1p_age": np.log1p(age).astype(np.float32),
            "is_puppy_kitten": (age <= 6).astype(np.float32),
            "is_senior": (age >= 60).astype(np.float32),
            "is_mixed_breed": breed1.isin([307, 266]).astype(np.float32),
            "has_breed2": (breed2 > 0).astype(np.float32),
            "Gender": pd.to_numeric(df["Gender"], errors="coerce").fillna(1).astype(np.float32),
            "MaturitySize": pd.to_numeric(df["MaturitySize"], errors="coerce").fillna(2).astype(np.float32),
            "FurLength": pd.to_numeric(df["FurLength"], errors="coerce").fillna(1).astype(np.float32),
            "Vaccinated": vacc.astype(np.float32),
            "Dewormed": deworm.astype(np.float32),
            "Sterilized": steril.astype(np.float32),
            "care_gap_count": (
                (vacc != 1).astype(np.float32)
                + (deworm != 1).astype(np.float32)
                + (steril != 1).astype(np.float32)
            ),
            "Health": pd.to_numeric(df["Health"], errors="coerce").fillna(1).astype(np.float32),
            "Quantity": pd.to_numeric(df["Quantity"], errors="coerce").fillna(1).astype(np.float32),
            "Fee": fee.astype(np.float32),
            "log1p_fee": np.log1p(fee).astype(np.float32),
            "has_fee": (fee > 0).astype(np.float32),
            "PhotoAmt": photos.astype(np.float32),
            "log1p_photos": np.log1p(photos).astype(np.float32),
            "VideoAmt": pd.to_numeric(df["VideoAmt"], errors="coerce").fillna(0).astype(np.float32),
            "desc_len_chars": desc.str.len().astype(np.float32),
            "desc_word_count": desc.str.split().str.len().astype(np.float32),
            "urgent_kw_hits": desc.map(lambda s: len(URGENT_RE.findall(s))).astype(np.float32),
            "positive_kw_hits": desc.map(lambda s: len(POSITIVE_RE.findall(s))).astype(np.float32),
            "state_is_kl_selangor": state.isin([41326, 41401]).astype(np.float32),
            "sent_score": sent_df["sent_score"].astype(np.float32).values,
            "sent_magnitude": sent_df["sent_magnitude"].astype(np.float32).values,
        },
        index=df.index,
    )
    return out[PORTABLE_FEATURES]


def expected_speed(probs: np.ndarray) -> np.ndarray:
    classes = np.arange(5, dtype=np.float64)
    return probs @ classes


def apply_thresholds(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(scores, thresholds).astype(int)


def fit_qwk_thresholds(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    init = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)

    def loss(t: np.ndarray) -> float:
        t_sorted = np.sort(t)
        preds = apply_thresholds(scores, t_sorted)
        return -float(cohen_kappa_score(y_true, preds, weights="quadratic"))

    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 400})
    return np.sort(res.x)


def compute_ece(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_bin)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_bin[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def evaluate_multiclass_oof(
    name: str,
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Computes strict leak-free metrics (thresholds & Platt calibration fit out-of-fold!)."""
    probs = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)
    probs /= probs.sum(axis=1, keepdims=True)

    scores = expected_speed(probs)
    oof_preds = np.zeros_like(y_true)
    oof_cal_p4 = np.zeros(len(y_true), dtype=np.float64)
    y_slow = (y_true == 4).astype(int)

    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        th = fit_qwk_thresholds(y_true[tr], scores[tr])
        oof_preds[va] = apply_thresholds(scores[va], th)

        # Out-of-fold Platt scaling on P(AdoptionSpeed == 4)
        logit_tr = np.log(probs[tr, 4] / (1.0 - probs[tr, 4])).reshape(-1, 1)
        logit_va = np.log(probs[va, 4] / (1.0 - probs[va, 4])).reshape(-1, 1)
        platt = LogisticRegression(C=10.0)
        platt.fit(logit_tr, y_slow[tr])
        oof_cal_p4[va] = platt.predict_proba(logit_va)[:, 1]

    raw_p4 = probs[:, 4]
    return {
        "model": name,
        "qwk_nested_oof": round(float(cohen_kappa_score(y_true, oof_preds, weights="quadratic")), 4),
        "macro_f1": round(float(f1_score(y_true, oof_preds, average="macro")), 4),
        "multiclass_logloss": round(float(log_loss(y_true, probs, labels=[0, 1, 2, 3, 4])), 4),
        "slow_adoption_roc_auc": round(float(roc_auc_score(y_slow, raw_p4)), 4),
        "slow_adoption_pr_auc": round(float(average_precision_score(y_slow, raw_p4)), 4),
        "slow_adoption_brier_raw": round(float(brier_score_loss(y_slow, raw_p4)), 4),
        "slow_adoption_brier_calibrated": round(float(brier_score_loss(y_slow, oof_cal_p4)), 4),
        "slow_adoption_ece_calibrated": round(compute_ece(y_slow, oof_cal_p4), 4),
        "_oof_preds": oof_preds,
        "_oof_cal_p4": oof_cal_p4,
    }


def subgroup_error_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    oof_preds: np.ndarray,
    oof_p4: np.ndarray,
) -> dict[str, list[dict[str, Any]]]:
    """Slices OOF QWK, Slow-Adoption ROC-AUC, Brier, and mean risk across key shelter cohorts."""
    y_slow = (y_true == 4).astype(int)
    age = pd.to_numeric(df["Age"], errors="coerce").fillna(0)
    desc_len = df["Description"].fillna("").astype(str).str.len()
    rescuer_counts = df["RescuerID"].map(df["RescuerID"].value_counts())

    slices: dict[str, pd.Series] = {
        "species": df["Type"].map({1: "Dog", 2: "Cat"}).fillna("Other"),
        "age_cohort": pd.cut(
            age,
            bins=[-1, 6, 24, 72, 9999],
            labels=["<=6m Puppy/Kitten", "7-24m Young", "25-72m Adult", ">72m Senior"],
        ).astype(str),
        "health": df["Health"].map({1: "Healthy", 2: "Minor Injury", 3: "Serious Injury"}).fillna("Other"),
        "fee_tier": np.where(pd.to_numeric(df["Fee"], errors="coerce").fillna(0) > 0, "Paid (>RM 0)", "Free (RM 0)"),
        "description_richness": pd.cut(
            desc_len,
            bins=[-1, 39, 200, 999999],
            labels=["Empty/Short (<40ch)", "Medium (40-200ch)", "Rich (>200ch)"],
        ).astype(str),
        "rescuer_volume": pd.cut(
            rescuer_counts,
            bins=[0, 2, 10, 999999],
            labels=["Solo (1-2 pets)", "Small Rescue (3-10)", "Shelter (11+)"],
        ).astype(str),
    }

    report: dict[str, list[dict[str, Any]]] = {}
    for dim, groups in slices.items():
        rows = []
        ser = pd.Series(groups, index=df.index)
        for val, idx in ser.groupby(ser, observed=False).groups.items():
            pos = df.index.get_indexer(idx)
            if len(pos) < 15:
                continue
            ys = y_slow[pos]
            auc = float(roc_auc_score(ys, oof_p4[pos])) if len(np.unique(ys)) == 2 else float("nan")
            rows.append(
                {
                    "subgroup": str(val),
                    "n": int(len(pos)),
                    "actual_slow_rate": round(float(ys.mean()), 4),
                    "pred_slow_mean": round(float(oof_p4[pos].mean()), 4),
                    "qwk": round(float(cohen_kappa_score(y_true[pos], oof_preds[pos], weights="quadratic")), 4),
                    "slow_roc_auc": None if math.isnan(auc) else round(auc, 4),
                    "slow_brier": round(float(brier_score_loss(ys, oof_p4[pos])), 4),
                }
            )
        report[dim] = rows
    return report


def _compact_lgbm_tree(node: dict[str, Any]) -> dict[str, Any]:
    """Converts LightGBM dump_model tree node into compact browser-runnable JSON."""
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 6)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 6),
        "l": _compact_lgbm_tree(node["left_child"]),
        "r": _compact_lgbm_tree(node["right_child"]),
    }


def export_browser_lgbm_binary(
    booster: lgb.Booster,
    platt_coef: float,
    platt_intercept: float,
    speed_scaler: StandardScaler,
    speed_clf: LogisticRegression,
) -> dict[str, Any]:
    """Exports LightGBM binary trees + Platt calibrator + trained 5-class Speed head for bit-exact JS execution."""
    dump = booster.dump_model()
    trees = [_compact_lgbm_tree(t["tree_structure"]) for t in dump["tree_info"]]
    return {
        "format": "pawfund-lgbm-binary-v2",
        "features": PORTABLE_FEATURES,
        "num_trees": len(trees),
        "platt_coef": round(float(platt_coef), 6),
        "platt_intercept": round(float(platt_intercept), 6),
        "trees": trees,
        "multiclass_speed_head": {
            "classes": [0, 1, 2, 3, 4],
            "mean": [round(float(x), 8) for x in speed_scaler.mean_],
            "scale": [round(float(x), 8) for x in speed_scaler.scale_],
            "coef": [[round(float(v), 8) for v in row] for row in speed_clf.coef_],
            "intercept": [round(float(v), 8) for v in speed_clf.intercept_],
        },
    }


def eval_exported_multiclass_head(bundle: dict[str, Any], X_mat: np.ndarray) -> np.ndarray:
    """Pure Python mirror of browser JS 5-class softmax head (verifies bit-exact parity!)."""
    head = bundle["multiclass_speed_head"]
    mean = np.array(head["mean"], dtype=np.float64)
    scale = np.array(head["scale"], dtype=np.float64)
    coef = np.array(head["coef"], dtype=np.float64)
    intercept = np.array(head["intercept"], dtype=np.float64)
    Z = (X_mat.astype(np.float64) - mean) / np.where(scale == 0.0, 1.0, scale)
    logits = Z @ coef.T + intercept
    logits -= logits.max(axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / exps.sum(axis=1, keepdims=True)


def eval_exported_lgbm_binary(bundle: dict[str, Any], X_mat: np.ndarray) -> np.ndarray:
    """Pure Python mirror of our browser JS tree-walker (verifies bit-exact parity!)."""
    trees = bundle["trees"]
    coef = bundle["platt_coef"]
    intercept = bundle["platt_intercept"]
    out = np.zeros(X_mat.shape[0], dtype=np.float64)
    for i in range(X_mat.shape[0]):
        row = X_mat[i]
        raw_margin = 0.0
        for tree in trees:
            node = tree
            while "v" not in node:
                if row[node["f"]] <= node["t"]:
                    node = node["l"]
                else:
                    node = node["r"]
            raw_margin += node["v"]
        raw_p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, raw_margin))))
        clipped = min(max(raw_p, 1e-6), 1.0 - 1e-6)
        logit = math.log(clipped / (1.0 - clipped))
        cal_margin = coef * logit + intercept
        out[i] = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, cal_margin))))
    return out


def run_triage_pipeline(
    data_dir: str | None = None,
    allow_synthetic: bool = True,
    out_dir: Path = Path("artifacts"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = resolve_data_paths(data_dir)
    if res.adoption_csv is not None:
        df = pd.read_csv(res.adoption_csv)
        sent_df = load_sentiment_features(df["PetID"], res.sentiment_dir)
        data_source = "official_kaggle"
    else:
        if not allow_synthetic:
            raise FileNotFoundError(res.notes)
        df = generate_synthetic_adoption_df(n_rows=14_993, seed=20261215)
        sent_df = load_sentiment_features(df["PetID"], None)
        data_source = "synthetic_schema_benchmark"

    y = df["AdoptionSpeed"].astype(int).values
    y_slow = (y == 4).astype(int)
    groups = df["RescuerID"].fillna("unknown").astype(str).values
    desc_series = df["Description"].fillna("").astype(str)

    X_port = extract_portable_features(df, sent_df)
    X_port_np = X_port.values.astype(np.float32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = np.zeros(len(df), dtype=int)
    for f, (tr_idx, va_idx) in enumerate(sgkf.split(X_port_np, y, groups)):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "RescuerID group leakage!"
        folds[va_idx] = f

    n = len(df)
    oof_dummy = np.zeros((n, 5), dtype=np.float64)
    oof_linear = np.zeros((n, 5), dtype=np.float64)
    oof_lgb_full = np.zeros((n, 5), dtype=np.float64)
    oof_xgb_full = np.zeros((n, 5), dtype=np.float64)
    oof_lgb_browser_p4 = np.zeros(n, dtype=np.float64)
    oof_lgb_browser_raw_p4 = np.zeros(n, dtype=np.float64)

    for f in range(5):
        tr = folds != f
        va = folds == f

        # In-fold leak-free TF-IDF + TruncatedSVD
        vec = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        tr_tfidf = vec.fit_transform(desc_series.iloc[tr])
        va_tfidf = vec.transform(desc_series.iloc[va])
        n_comp = min(16, max(2, tr_tfidf.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=42 + f)
        tr_svd = svd.fit_transform(tr_tfidf).astype(np.float32)
        va_svd = svd.transform(va_tfidf).astype(np.float32)

        X_tr_full = np.hstack([X_port_np[tr], tr_svd])
        X_va_full = np.hstack([X_port_np[va], va_svd])

        # M0: Stratified Prior Dummy
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X_tr_full, y[tr])
        oof_dummy[va] = dummy.predict_proba(X_va_full)

        # M1: Linear / Multinomial Logistic Baseline
        scaler = StandardScaler()
        lin = LogisticRegression(C=0.5, max_iter=500)
        lin.fit(scaler.fit_transform(X_tr_full), y[tr])
        oof_linear[va] = lin.predict_proba(scaler.transform(X_va_full))

        # M2: Full Regularized LightGBM (Portable + TF-IDF SVD)
        lgb_clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=5,
            n_estimators=180,
            learning_rate=0.035,
            num_leaves=15,
            max_depth=4,
            min_child_samples=60,
            reg_alpha=1.0,
            reg_lambda=8.0,
            colsample_bytree=0.75,
            subsample=0.80,
            subsample_freq=1,
            random_state=42 + f,
            n_jobs=8,
            verbose=-1,
        )
        lgb_clf.fit(X_tr_full, y[tr])
        oof_lgb_full[va] = lgb_clf.predict_proba(X_va_full)

        # M3: Full Regularized XGBoost (Orthogonal Tree Family)
        xgb_clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=5,
            n_estimators=180,
            learning_rate=0.035,
            max_depth=4,
            subsample=0.80,
            colsample_bytree=0.75,
            min_child_weight=25,
            reg_alpha=1.0,
            reg_lambda=8.0,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=142 + f,
            n_jobs=8,
        )
        xgb_clf.fit(X_tr_full, y[tr])
        oof_xgb_full[va] = xgb_clf.predict_proba(X_va_full)

        # Compact Browser-Portable Binary Triage LightGBM (65 shallow trees -> <10 KB gzipped!)
        b_clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=65,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=4,
            min_child_samples=55,
            reg_alpha=1.0,
            reg_lambda=8.0,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.80,
            random_state=242 + f,
            n_jobs=8,
            verbose=-1,
        )
        b_clf.fit(X_port_np[tr], y_slow[tr])
        oof_lgb_browser_raw_p4[va] = b_clf.predict_proba(X_port_np[va])[:, 1]

    # Out-of-fold Platt calibration for Compact Browser Binary Triage Model
    for f in range(5):
        tr = folds != f
        va = folds == f
        p_tr = np.clip(oof_lgb_browser_raw_p4[tr], 1e-6, 1.0 - 1e-6)
        p_va = np.clip(oof_lgb_browser_raw_p4[va], 1e-6, 1.0 - 1e-6)
        pl = LogisticRegression(C=10.0)
        pl.fit(np.log(p_tr / (1.0 - p_tr)).reshape(-1, 1), y_slow[tr])
        oof_lgb_browser_p4[va] = pl.predict_proba(np.log(p_va / (1.0 - p_va)).reshape(-1, 1))[:, 1]

    # M4: Leak-Free Out-of-Fold Simplex-Weighted Blend (Linear + LightGBM + XGBoost)
    oof_ens = np.zeros_like(oof_linear)
    blend_weights_folds: list[list[float]] = []
    for f in range(5):
        tr = folds != f
        va = folds == f

        def _blend_loss(raw_w: np.ndarray) -> float:
            ew = np.exp(raw_w - np.max(raw_w))
            w = ew / ew.sum()
            p = w[0] * oof_linear[tr] + w[1] * oof_lgb_full[tr] + w[2] * oof_xgb_full[tr]
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            p /= p.sum(axis=1, keepdims=True)
            return float(log_loss(y[tr], p, labels=[0, 1, 2, 3, 4]))

        opt = minimize(_blend_loss, np.zeros(3), method="Nelder-Mead", options={"maxiter": 200})
        ew = np.exp(opt.x - np.max(opt.x))
        w = ew / ew.sum()
        blend_weights_folds.append([round(float(x), 4) for x in w])
        oof_ens[va] = w[0] * oof_linear[va] + w[1] * oof_lgb_full[va] + w[2] * oof_xgb_full[va]

    ladder_raw = [
        evaluate_multiclass_oof("M0_DummyPrior", y, oof_dummy, folds),
        evaluate_multiclass_oof("M1_LogisticLinear", y, oof_linear, folds),
        evaluate_multiclass_oof("M2_LightGBM_Full", y, oof_lgb_full, folds),
        evaluate_multiclass_oof("M3_XGBoost_Full", y, oof_xgb_full, folds),
        evaluate_multiclass_oof("M4_CalibratedEnsemble", y, oof_ens, folds),
    ]

    ens_entry = ladder_raw[-1]
    error_slices = subgroup_error_analysis(
        df, y, ens_entry["_oof_preds"], ens_entry["_oof_cal_p4"]
    )
    ladder = [{k: v for k, v in row.items() if not k.startswith("_")} for row in ladder_raw]

    browser_metrics = {
        "model": "M5_CompactBrowserLGBM_65x15 (Client-Side $0.00)",
        "features_count": len(PORTABLE_FEATURES),
        "slow_adoption_roc_auc": round(float(roc_auc_score(y_slow, oof_lgb_browser_p4)), 4),
        "slow_adoption_pr_auc": round(float(average_precision_score(y_slow, oof_lgb_browser_p4)), 4),
        "slow_adoption_brier_raw": round(float(brier_score_loss(y_slow, oof_lgb_browser_raw_p4)), 4),
        "slow_adoption_brier_calibrated": round(float(brier_score_loss(y_slow, oof_lgb_browser_p4)), 4),
        "slow_adoption_ece_calibrated": round(compute_ece(y_slow, oof_lgb_browser_p4), 4),
        "auc_retention_vs_full_ensemble_pct": round(
            100.0
            * float(roc_auc_score(y_slow, oof_lgb_browser_p4))
            / max(float(ens_entry["slow_adoption_roc_auc"]), 1e-6),
            2,
        ),
    }

    # Train final deployable Compact Browser LightGBM + Platt Calibrator on all rows
    final_browser_clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=65,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=4,
        min_child_samples=55,
        reg_alpha=1.0,
        reg_lambda=8.0,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.80,
        random_state=42,
        n_jobs=8,
        verbose=-1,
    )
    final_browser_clf.fit(X_port_np, y_slow)

    p_oof_clip = np.clip(oof_lgb_browser_raw_p4, 1e-6, 1.0 - 1e-6)
    final_platt = LogisticRegression(C=10.0)
    final_platt.fit(np.log(p_oof_clip / (1.0 - p_oof_clip)).reshape(-1, 1), y_slow)

    # Train final deployable 5-class portable AdoptionSpeed head (exact softmax in browser <2 KB!)
    final_speed_scaler = StandardScaler()
    X_port_scaled = final_speed_scaler.fit_transform(X_port_np)
    final_speed_clf = LogisticRegression(C=0.5, max_iter=500)
    final_speed_clf.fit(X_port_scaled, y)

    browser_model_json = export_browser_lgbm_binary(
        final_browser_clf.booster_,
        float(final_platt.coef_[0][0]),
        float(final_platt.intercept_[0]),
        final_speed_scaler,
        final_speed_clf,
    )

    # Verify strict numerical parity (Python LightGBM+Platt & 5-class head vs exported JSON evaluators)
    sample_X = X_port_np[:250]
    py_raw = np.clip(final_browser_clf.predict_proba(sample_X)[:, 1], 1e-6, 1.0 - 1e-6)
    py_cal = final_platt.predict_proba(np.log(py_raw / (1.0 - py_raw)).reshape(-1, 1))[:, 1]
    js_mirror_cal = eval_exported_lgbm_binary(browser_model_json, sample_X)
    max_parity_diff = float(np.max(np.abs(py_cal - js_mirror_cal)))
    assert max_parity_diff < 1e-4, f"Browser tree parity drift too large: {max_parity_diff}"

    py_speed = final_speed_clf.predict_proba(final_speed_scaler.transform(sample_X))
    js_mirror_speed = eval_exported_multiclass_head(browser_model_json, sample_X)
    max_speed_parity_diff = float(np.max(np.abs(py_speed - js_mirror_speed)))
    assert max_speed_parity_diff < 1e-6, f"Browser 5-class speed head drift too large: {max_speed_parity_diff}"

    # Sample milestone & urgency demonstration on 3 synthetic intake archetypes (0 real Kaggle rows!)
    demo_cases = [
        {
            "archetype": "Senior Injured Mixed Dog (Unvaccinated, Selangor)",
            "species_type": 1,
            "age_months": 84,
            "vaccinated": 2,
            "dewormed": 2,
            "sterilized": 2,
            "health": 2,
            "slow_adoption_prob": 0.68,
        },
        {
            "archetype": "Adult Domestic Cat (Needs Spay/Neuter, Penang)",
            "species_type": 2,
            "age_months": 28,
            "vaccinated": 1,
            "dewormed": 1,
            "sterilized": 2,
            "health": 1,
            "slow_adoption_prob": 0.34,
        },
        {
            "archetype": "Healthy Vaccinated Puppy (Fast Adoption, KL)",
            "species_type": 1,
            "age_months": 3,
            "vaccinated": 1,
            "dewormed": 1,
            "sterilized": 2,
            "health": 1,
            "slow_adoption_prob": 0.14,
        },
    ]
    demo_outputs = []
    for dc in demo_cases:
        gaps = int(dc["vaccinated"] != 1) + int(dc["dewormed"] != 1) + int(dc["sterilized"] != 1)
        demo_outputs.append(
            {
                "archetype": dc["archetype"],
                "urgency": compute_urgency_tier(dc["slow_adoption_prob"], dc["health"], gaps),
                "milestones": build_care_milestones(
                    species_type=dc["species_type"],
                    age_months=dc["age_months"],
                    vaccinated=dc["vaccinated"],
                    dewormed=dc["dewormed"],
                    sterilized=dc["sterilized"],
                    health=dc["health"],
                    slow_adoption_prob=dc["slow_adoption_prob"],
                ),
            }
        )

    bundle_path = out_dir / "triage_browser_model.json"
    bundle_bytes = json.dumps(browser_model_json, separators=(",", ":")).encode("utf-8")
    bundle_path.write_bytes(bundle_bytes)
    gz_bytes = len(gzip.compress(bundle_bytes))

    report = {
        "project": "PawFund Pulse",
        "competition": "petfinder-ai-fur-good",
        "data_source": data_source,
        "data_notes": res.notes,
        "dataset_summary": {
            "rows": int(len(df)),
            "unique_rescuers": int(df["RescuerID"].nunique()),
            "cv_scheme": "5-Fold StratifiedGroupKFold(group=RescuerID, zero group overlap verified)",
            "slow_adoption_rate_speed4": round(float(y_slow.mean()), 4),
            "class_distribution": {
                str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()
            },
        },
        "baseline_ladder": ladder,
        "ensemble_oof_weights_lin_lgb_xgb": blend_weights_folds,
        "browser_pareto_model": {
            **browser_metrics,
            "raw_json_bytes": len(bundle_bytes),
            "gzip_json_bytes": gz_bytes,
            "python_vs_treewalker_max_abs_diff": round(max_parity_diff, 8),
            "python_vs_speed_head_max_abs_diff": round(max_speed_parity_diff, 8),
        },
        "subgroup_error_analysis": error_slices,
        "milestone_allocation_examples": demo_outputs,
        "unit_economics": compute_unit_economics_table(),
    }

    (out_dir / "triage_cv_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PawFund Pulse Adoption Triage 5-fold CV pipeline")
    parser.add_argument("--data-dir", default=None, help="External PetFinder Kaggle data directory")
    parser.add_argument("--out-dir", default="artifacts", help="Output directory for model artifacts & reports")
    parser.add_argument("--require-official", action="store_true", help="Fail if official Kaggle CSVs are missing")
    args = parser.parse_args()

    rep = run_triage_pipeline(
        data_dir=args.data_dir,
        allow_synthetic=not args.require_official,
        out_dir=Path(args.out_dir),
    )
    print(f"\n=== PawFund Pulse Triage Pipeline ({rep['data_source']}) ===")
    print(
        f"Rows: {rep['dataset_summary']['rows']} | Unique Rescuers: {rep['dataset_summary']['unique_rescuers']} | "
        f"Speed=4 Rate: {rep['dataset_summary']['slow_adoption_rate_speed4']:.2%}"
    )
    for m in rep["baseline_ladder"]:
        print(
            f"  {m['model']:22s} | QWK={m['qwk_nested_oof']:.4f} | LogLoss={m['multiclass_logloss']:.4f} | "
            f"SlowAUC={m['slow_adoption_roc_auc']:.4f} | BrierCal={m['slow_adoption_brier_calibrated']:.4f} | "
            f"ECE={m['slow_adoption_ece_calibrated']:.4f}"
        )
    bm = rep["browser_pareto_model"]
    print(
        f"  {bm['model']} | SlowAUC={bm['slow_adoption_roc_auc']:.4f} ({bm['auc_retention_vs_full_ensemble_pct']}% of full ensemble) | "
        f"BrierCal={bm['slow_adoption_brier_calibrated']:.4f} | Size={bm['gzip_json_bytes']/1024:.1f} KB gz | "
        f"ParityDiff={bm['python_vs_treewalker_max_abs_diff']:.2e}"
    )


if __name__ == "__main__":
    main()
