"""
06_ml_benchmark_and_validation.py
Stage 3: Multi-Algorithm Machine Learning Benchmark, Strict Nested LOCO CV,
Cross-Platform (Microarray -> RNA-seq) Blind Validation, Negative-Control HC Leakage Audit,
SHAP Interpretability, Calibration / Brier Score, Decision Curve Analysis (DCA),
and Grey-Zone / Longitudinal Clinical Stress-Testing (HE_US, Benralizumab, Mepolizumab, EGPA).

Also exports frozen Bulk classifiers (k-TSP, M3-Rank ElasticNet, M3-Rank XGBoost, M2-HCA ElasticNet)
to results/ml/frozen_bulk_models.pkl for Stage 4 scRNA-seq pseudobulk blind transfer!
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
PROC_T2 = ROOT / "data" / "processed" / "track2_eos_intrinsic"
ML_DIR = ROOT / "results" / "ml"
ML_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact Disjoint k-Top Scoring Pairs (k-TSP) Platform-Free Classifier
# ---------------------------------------------------------------------------
class KTSPClassifier(BaseEstimator, ClassifierMixin):
    """
    Platform-invariant k-Top Scoring Pairs (k-TSP) classifier (Tan et al., Bioinformatics 2005).
    Relies strictly on within-sample pairwise ordering (x_i > x_j), requiring NO cross-sample
    normalization, NO healthy controls, and immune to Microarray <-> RNA-seq <-> scRNA-seq scaling.
    """

    def __init__(self, k_pairs: int = 12, max_pool: int = 80):
        self.k_pairs = k_pairs
        self.max_pool = max_pool
        self.pairs_: list[tuple[int, int, float]] = []
        self.pair_names_: list[tuple[str, str, float]] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        feature_names: list[str] | None = None,
        X_hc_ref: np.ndarray | None = None,
        hc_plat_ref: np.ndarray | None = None,
        max_hc_plat_drift: float = 0.18,
    ) -> "KTSPClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        n, p = X.shape
        if sample_weight is None:
            w = np.ones(n, dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)

        w0 = w[y == 0]
        w1 = w[y == 1]
        w0 = w0 / (w0.sum() + 1e-12)
        w1 = w1 / (w1.sum() + 1e-12)
        X0 = X[y == 0]
        X1 = X[y == 1]

        pool = np.arange(p) if p <= self.max_pool else np.arange(self.max_pool)

        # Optional HC cross-platform invariance audit (ensures pair ordering does not drift between Array & RNA-seq HCs!)
        check_hc = X_hc_ref is not None and hc_plat_ref is not None and len(np.unique(hc_plat_ref)) >= 2
        if check_hc:
            u_plats = np.unique(hc_plat_ref)
            Xh_a = X_hc_ref[hc_plat_ref == u_plats[0]][:, pool]
            Xh_b = X_hc_ref[hc_plat_ref == u_plats[1]][:, pool]

        cand_pairs: list[tuple[float, float, int, int]] = []
        P = len(pool)
        X1p = X1[:, pool]
        X0p = X0[:, pool]
        for a in range(P):
            gt1 = (X1p[:, a : a + 1] > X1p).astype(np.float64)
            gt0 = (X0p[:, a : a + 1] > X0p).astype(np.float64)
            p1 = w1 @ gt1
            p0 = w0 @ gt0
            delta = p1 - p0
            if check_hc:
                ha = np.mean(Xh_a[:, a : a + 1] > Xh_a, axis=0)
                hb = np.mean(Xh_b[:, a : a + 1] > Xh_b, axis=0)
                hc_drift = np.abs(ha - hb)
            else:
                hc_drift = np.zeros(P)
            margin = np.mean(X1p[:, a : a + 1] - X1p, axis=0) - np.mean(X0p[:, a : a + 1] - X0p, axis=0)
            for b in range(P):
                if a == b:
                    continue
                if delta[b] > 0.12 and hc_drift[b] <= max_hc_plat_drift:
                    # Penalize any residual HC platform drift slightly
                    adj_score = float(delta[b] - 0.35 * hc_drift[b])
                    cand_pairs.append((adj_score, float(delta[b]), int(pool[a]), int(pool[b])))

        cand_pairs.sort(key=lambda t: (t[0], t[1]), reverse=True)

        used: set[int] = set()
        self.pairs_ = []
        self.pair_names_ = []
        for _, raw_delta, gi, gj in cand_pairs:
            if gi in used or gj in used:
                continue
            used.add(gi)
            used.add(gj)
            self.pairs_.append((gi, gj, raw_delta))
            if feature_names is not None:
                self.pair_names_.append((feature_names[gi], feature_names[gj], round(raw_delta, 4)))
            if len(self.pairs_) >= self.k_pairs:
                break
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if not self.pairs_:
            p1 = np.full(X.shape[0], 0.5)
            return np.column_stack([1.0 - p1, p1])
        votes = np.zeros(X.shape[0], dtype=np.float64)
        wsum = 0.0
        for gi, gj, sc_val in self.pairs_:
            votes += sc_val * (X[:, gi] > X[:, gj]).astype(np.float64)
            wsum += sc_val
        p1 = np.clip(votes / (wsum + 1e-12), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# 2. Study-Balanced Weights & In-Fold Leak-Free Feature Selection
# ---------------------------------------------------------------------------
def compute_study_balanced_weights(y: np.ndarray, studies: np.ndarray) -> np.ndarray:
    n = len(y)
    w = np.ones(n, dtype=np.float64)
    for arm_val in (0, 1):
        arm_st = np.unique(studies[y == arm_val])
        if len(arm_st) == 0:
            continue
        for st in arm_st:
            mk = (y == arm_val) & (studies == st)
            w[mk] = 1.0 / (len(arm_st) * mk.sum())
    return w * (n / (w.sum() + 1e-12))


def infold_select_features(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    studies_tr: np.ndarray,
    top_k: int = 30,
) -> np.ndarray:
    """
    Strictly leak-free in-fold feature selection: computes study-averaged standardized effect
    difference between Neoplastic and Reactive training cohorts + cross-study sign consistency,
    selecting balanced top_k/2 Neoplastic-up and top_k/2 Reactive-up features.
    """
    r_studies = np.unique(studies_tr[y_tr == 0])
    n_studies = np.unique(studies_tr[y_tr == 1])
    r_means = np.vstack([np.mean(X_tr[studies_tr == st], axis=0) for st in r_studies])
    n_means = np.vstack([np.mean(X_tr[studies_tr == st], axis=0) for st in n_studies])

    mu_r = np.mean(r_means, axis=0)
    mu_n = np.mean(n_means, axis=0)
    sd_r = np.std(r_means, axis=0) + 0.25
    sd_n = np.std(n_means, axis=0) + 0.25
    diff = mu_n - mu_r
    t_eff = diff / np.sqrt(sd_r ** 2 + sd_n ** 2)

    # Require cross-study pairwise consistency
    pair_up = np.mean([(n_means[i] > r_means[j]) for i in range(len(n_studies)) for j in range(len(r_studies))], axis=0)
    cons = np.where(diff >= 0, pair_up, 1.0 - pair_up)
    score = t_eff * (cons >= 0.70)

    half = top_k // 2
    pos_idx = np.argsort(score)[::-1][:half]
    neg_idx = np.argsort(score)[:half]
    return np.unique(np.concatenate([pos_idx, neg_idx]))


def build_models() -> dict[str, Any]:
    return {
        "LASSO": lambda: LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.25, max_iter=1000, random_state=42),
        "Ridge": lambda: LogisticRegression(l1_ratio=0.0, solver="lbfgs", C=0.25, max_iter=1000, random_state=42),
        "ElasticNet": lambda: LogisticRegression(l1_ratio=0.5, solver="saga", C=0.25, max_iter=1500, random_state=42),
        "LogisticReg": lambda: LogisticRegression(l1_ratio=0.0, solver="lbfgs", C=2.0, max_iter=1000, random_state=42),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=4, n_jobs=-1, random_state=42),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, min_child_samples=10, verbose=-1, random_state=42, n_jobs=-1,
        ),
        "RBF_SVM": lambda: SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
    }


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 500) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    if not aucs:
        return np.nan, np.nan
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def compute_dca(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decision Curve Analysis: Net Benefit of model vs Treat-All across threshold probabilities."""
    n = float(len(y_true))
    prev = float(np.mean(y_true))
    nb_model = []
    nb_all = []
    for pt in thresholds:
        pred = y_prob >= pt
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        w = pt / (1.0 - pt)
        nb_model.append((tp / n) - (fp / n) * w)
        nb_all.append(prev - (1.0 - prev) * w)
    return np.array(nb_model), np.array(nb_all)


# ---------------------------------------------------------------------------
# 3. Load Additional External Non-HC & Track 2 Cohorts
# ---------------------------------------------------------------------------
def load_cohort(proc_dir: Path, gse: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    ep = proc_dir / f"{gse}_expr.csv.gz"
    mp = proc_dir / f"{gse}_meta.csv"
    if not ep.exists() or not mp.exists():
        return None
    expr = pd.read_csv(ep, index_col=0)
    meta = pd.read_csv(mp)
    meta["sample_id"] = meta["sample_id"].astype(str)
    expr.columns = [str(c) for c in expr.columns]
    valid = [c for c in expr.columns if c in set(meta["sample_id"])]
    expr = expr[valid]
    meta = meta.drop_duplicates("sample_id").set_index("sample_id").loc[valid].reset_index()
    return expr, meta


def to_rank_panel(expr: pd.DataFrame, panel_genes: list[str]) -> np.ndarray:
    """Compute within-sample percentile rank over ALL expressed genes, then slice panel_genes."""
    ranks = expr.rank(axis=0, pct=True)
    sub = ranks.reindex(panel_genes).fillna(0.5)
    return sub.T.to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Main Benchmark & Validation Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    npz = np.load(PROC_T1 / "unified_hc_discovery_matrices.npz", allow_pickle=True)
    genes = [str(g) for g in npz["genes"].tolist()]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    X_raw = np.nan_to_num(npz["X_raw"].astype(np.float64), nan=0.0)
    X_combat = np.nan_to_num(npz["X_combat"].astype(np.float64), nan=0.0)
    X_hca = np.nan_to_num(npz["X_hca"].astype(np.float64), nan=0.0)
    X_rnk = np.nan_to_num(npz["X_rnk"].astype(np.float64), nan=0.0)
    M_all = pd.read_csv(PROC_T1 / "unified_hc_discovery_meta.csv")
    M_all["is_hc"] = M_all["is_hc"].astype(bool)

    core_df = pd.read_csv(ML_DIR / "core_gene_panel_annotated.csv").sort_values("mrmr_rank")
    core_panel = core_df["gene"].tolist()
    core_idx = np.array([gene_to_idx[g] for g in core_panel], dtype=int)

    hc_mask = M_all["is_hc"].to_numpy(dtype=bool)
    dis_mask = ~hc_mask
    y_dis = (M_all.loc[dis_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_dis = M_all.loc[dis_mask, "study_id"].to_numpy()
    plat_dis = M_all.loc[dis_mask, "platform_type"].to_numpy()

    y_hc_arm = (M_all.loc[hc_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_hc = M_all.loc[hc_mask, "study_id"].to_numpy()
    plat_hc = M_all.loc[hc_mask, "platform_type"].to_numpy()
    unique_studies = sorted(np.unique(studies_dis))

    def infold_platform_invariant_mask(tr_studies_set: set[str], max_rank_drift: float = 0.10) -> np.ndarray:
        """Identify genes whose within-sample rank is conserved between Microarray and RNA-seq training HCs."""
        hc_tr = np.isin(studies_hc, list(tr_studies_set))
        hc_arr = hc_tr & (plat_hc == "microarray")
        hc_rna = hc_tr & (plat_hc == "rnaseq")
        if hc_arr.sum() < 5 or hc_rna.sum() < 5:
            return np.ones(X_rnk.shape[1], dtype=bool)
        drift = np.abs(np.mean(X_rnk[hc_mask][hc_arr], axis=0) - np.mean(X_rnk[hc_mask][hc_rna], axis=0))
        return drift <= max_rank_drift

    print(f"=== Stage 3 ML Benchmark on {len(unique_studies)} HC-Anchored Studies (Disease n={len(y_dis)}, HC n={len(y_hc_arm)}) ===", flush=True)

    # -----------------------------------------------------------------------
    # A. Strict Leak-Free Nested LOCO CV across ALL 9 Algorithms on M2 (HC-Anchored)
    #    + Platform-Free M3 (Rank) & k-TSP + Ablation on M0 (Raw) & M1 (ComBat)
    # -----------------------------------------------------------------------
    model_factories = build_models()
    bench_rows = []
    loco_probs_store: dict[str, np.ndarray] = {}
    loco_hc_probs_store: dict[str, np.ndarray] = {}

    # 1) M2 HC-Anchored Z across 8 ML algorithms (strictly nested in-fold top-30 feature selection!)
    for mname, factory in model_factories.items():
        dis_preds = np.full(len(y_dis), np.nan)
        hc_preds = np.full(len(y_hc_arm), np.nan)
        for st in unique_studies:
            tr = studies_dis != st
            te = studies_dis == st
            te_h = studies_hc == st
            sel = infold_select_features(X_hca[dis_mask][tr], y_dis[tr], studies_dis[tr], top_k=30)
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_hca[dis_mask][tr][:, sel])
            Xte = sc.transform(X_hca[dis_mask][te][:, sel])
            w_tr = compute_study_balanced_weights(y_dis[tr], studies_dis[tr])
            clf = factory()
            clf.fit(Xtr, y_dis[tr], sample_weight=w_tr)
            dis_preds[te] = clf.predict_proba(Xte)[:, 1]
            if te_h.any():
                hc_preds[te_h] = clf.predict_proba(sc.transform(X_hca[hc_mask][te_h][:, sel]))[:, 1]

        auc = roc_auc_score(y_dis, dis_preds)
        ci_lo, ci_hi = bootstrap_auc_ci(y_dis, dis_preds)
        auprc = average_precision_score(y_dis, dis_preds)
        bacc = balanced_accuracy_score(y_dis, (dis_preds >= 0.5).astype(int))
        sens = float(np.mean(dis_preds[y_dis == 1] >= 0.5))
        spec = float(np.mean(dis_preds[y_dis == 0] < 0.5))
        brier = brier_score_loss(y_dis, dis_preds)
        hc_auc = roc_auc_score(y_hc_arm, hc_preds)

        key = f"M2_HCA | {mname}"
        loco_probs_store[key] = dis_preds
        loco_hc_probs_store[key] = hc_preds
        bench_rows.append({
            "Representation": "M2_HC_Anchored_Z",
            "Algorithm": mname,
            "LOCO_AUROC": round(float(auc), 4),
            "AUROC_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "LOCO_AUPRC": round(float(auprc), 4),
            "Balanced_Acc": round(float(bacc), 4),
            "Sensitivity_Neo": round(sens, 4),
            "Specificity_Reac": round(spec, 4),
            "Brier_Score": round(float(brier), 4),
            "HC_NegCtrl_AUROC": round(float(hc_auc), 4),
        })

    # 2) Platform-Free k-TSP (Nested LOCO: candidate pool chosen strictly via M2 HC-Anchored training fold + HC platform-invariance filter!)
    ktsp_dis = np.full(len(y_dis), np.nan)
    ktsp_hc = np.full(len(y_hc_arm), np.nan)
    for st in unique_studies:
        tr = studies_dis != st
        te = studies_dis == st
        te_h = studies_hc == st
        tr_h = studies_hc != st
        # Select biologically discriminative pool via M2 HCA (zero platform bias!) + enforce HC pair invariance
        sel = infold_select_features(X_hca[dis_mask][tr], y_dis[tr], studies_dis[tr], top_k=80)
        w_tr = compute_study_balanced_weights(y_dis[tr], studies_dis[tr])
        ktsp = KTSPClassifier(k_pairs=12, max_pool=80)
        ktsp.fit(
            X_raw[dis_mask][tr][:, sel],
            y_dis[tr],
            sample_weight=w_tr,
            X_hc_ref=X_raw[hc_mask][tr_h][:, sel],
            hc_plat_ref=plat_hc[tr_h],
            max_hc_plat_drift=0.16,
        )
        ktsp_dis[te] = ktsp.predict_proba(X_raw[dis_mask][te][:, sel])[:, 1]
        if te_h.any():
            ktsp_hc[te_h] = ktsp.predict_proba(X_raw[hc_mask][te_h][:, sel])[:, 1]

    auc_k = roc_auc_score(y_dis, ktsp_dis)
    ci_lo, ci_hi = bootstrap_auc_ci(y_dis, ktsp_dis)
    loco_probs_store["M3_RankFree | k-TSP"] = ktsp_dis
    loco_hc_probs_store["M3_RankFree | k-TSP"] = ktsp_hc
    bench_rows.append({
        "Representation": "M3_PlatformFree",
        "Algorithm": "k-TSP (12 pairs)",
        "LOCO_AUROC": round(float(auc_k), 4),
        "AUROC_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "LOCO_AUPRC": round(float(average_precision_score(y_dis, ktsp_dis)), 4),
        "Balanced_Acc": round(float(balanced_accuracy_score(y_dis, (ktsp_dis >= 0.5).astype(int))), 4),
        "Sensitivity_Neo": round(float(np.mean(ktsp_dis[y_dis == 1] >= 0.5)), 4),
        "Specificity_Reac": round(float(np.mean(ktsp_dis[y_dis == 0] < 0.5)), 4),
        "Brier_Score": round(float(brier_score_loss(y_dis, ktsp_dis)), 4),
        "HC_NegCtrl_AUROC": round(float(roc_auc_score(y_hc_arm, ktsp_hc)), 4),
    })

    # 3) M3 Within-Sample Rank (ElasticNet & XGBoost — HC-platform-invariant features selected via M2 HCA!)
    for mname in ("ElasticNet", "XGBoost"):
        dis_preds = np.full(len(y_dis), np.nan)
        hc_preds = np.full(len(y_hc_arm), np.nan)
        for st in unique_studies:
            tr = studies_dis != st
            te = studies_dis == st
            te_h = studies_hc == st
            inv_mask = infold_platform_invariant_mask(set(studies_dis[tr]), max_rank_drift=0.08)
            inv_idx = np.where(inv_mask)[0]
            sel_sub = infold_select_features(X_hca[dis_mask][tr][:, inv_idx], y_dis[tr], studies_dis[tr], top_k=30)
            sel = inv_idx[sel_sub]
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_rnk[dis_mask][tr][:, sel])
            Xte = sc.transform(X_rnk[dis_mask][te][:, sel])
            w_tr = compute_study_balanced_weights(y_dis[tr], studies_dis[tr])
            clf = model_factories[mname]()
            clf.fit(Xtr, y_dis[tr], sample_weight=w_tr)
            dis_preds[te] = clf.predict_proba(Xte)[:, 1]
            if te_h.any():
                hc_preds[te_h] = clf.predict_proba(sc.transform(X_rnk[hc_mask][te_h][:, sel]))[:, 1]
        auc = roc_auc_score(y_dis, dis_preds)
        ci_lo, ci_hi = bootstrap_auc_ci(y_dis, dis_preds)
        key = f"M3_Rank | {mname}"
        loco_probs_store[key] = dis_preds
        loco_hc_probs_store[key] = hc_preds
        bench_rows.append({
            "Representation": "M3_WithinSample_Rank",
            "Algorithm": mname,
            "LOCO_AUROC": round(float(auc), 4),
            "AUROC_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "LOCO_AUPRC": round(float(average_precision_score(y_dis, dis_preds)), 4),
            "Balanced_Acc": round(float(balanced_accuracy_score(y_dis, (dis_preds >= 0.5).astype(int))), 4),
            "Sensitivity_Neo": round(float(np.mean(dis_preds[y_dis == 1] >= 0.5)), 4),
            "Specificity_Reac": round(float(np.mean(dis_preds[y_dis == 0] < 0.5)), 4),
            "Brier_Score": round(float(brier_score_loss(y_dis, dis_preds)), 4),
            "HC_NegCtrl_AUROC": round(float(roc_auc_score(y_hc_arm, hc_preds)), 4),
        })

    # 4) Ablation Baseline: M0 (Raw) & M1 (ComBat) ElasticNet under identical Nested LOCO!
    for rcode, mat in [("M0_Raw_log2", X_raw), ("M1_ComBat_EB", X_combat)]:
        dis_preds = np.full(len(y_dis), np.nan)
        hc_preds = np.full(len(y_hc_arm), np.nan)
        for st in unique_studies:
            tr = studies_dis != st
            te = studies_dis == st
            te_h = studies_hc == st
            sel = infold_select_features(mat[dis_mask][tr], y_dis[tr], studies_dis[tr], top_k=30)
            sc = StandardScaler()
            Xtr = sc.fit_transform(mat[dis_mask][tr][:, sel])
            Xte = sc.transform(mat[dis_mask][te][:, sel])
            w_tr = compute_study_balanced_weights(y_dis[tr], studies_dis[tr])
            clf = model_factories["ElasticNet"]()
            clf.fit(Xtr, y_dis[tr], sample_weight=w_tr)
            dis_preds[te] = clf.predict_proba(Xte)[:, 1]
            if te_h.any():
                hc_preds[te_h] = clf.predict_proba(sc.transform(mat[hc_mask][te_h][:, sel]))[:, 1]
        auc = roc_auc_score(y_dis, dis_preds)
        ci_lo, ci_hi = bootstrap_auc_ci(y_dis, dis_preds)
        loco_probs_store[f"{rcode} | ElasticNet"] = dis_preds
        loco_hc_probs_store[f"{rcode} | ElasticNet"] = hc_preds
        bench_rows.append({
            "Representation": rcode,
            "Algorithm": "ElasticNet (Ablation)",
            "LOCO_AUROC": round(float(auc), 4),
            "AUROC_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "LOCO_AUPRC": round(float(average_precision_score(y_dis, dis_preds)), 4),
            "Balanced_Acc": round(float(balanced_accuracy_score(y_dis, (dis_preds >= 0.5).astype(int))), 4),
            "Sensitivity_Neo": round(float(np.mean(dis_preds[y_dis == 1] >= 0.5)), 4),
            "Specificity_Reac": round(float(np.mean(dis_preds[y_dis == 0] < 0.5)), 4),
            "Brier_Score": round(float(brier_score_loss(y_dis, dis_preds)), 4),
            "HC_NegCtrl_AUROC": round(float(roc_auc_score(y_hc_arm, hc_preds)), 4),
        })

    bench_df = pd.DataFrame(bench_rows).sort_values("LOCO_AUROC", ascending=False)
    bench_df.to_csv(ML_DIR / "ml_nested_loco_benchmark.csv", index=False)
    print("\n=== Strict Leak-Free Nested LOCO Benchmark (9 Algorithms + M0/M1/M2/M3 Ablation) ===", flush=True)
    print(bench_df.to_string(index=False), flush=True)

    # Per-cohort held-out performance summary for M2 ElasticNet, M2 XGBoost, and k-TSP
    per_cohort_rows = []
    for st in unique_studies:
        mk_d = studies_dis == st
        mk_h = studies_hc == st
        true_arm = "neoplastic" if y_dis[mk_d][0] == 1 else "reactive"
        for mkey in ["M2_HCA | ElasticNet", "M2_HCA | XGBoost", "M3_Rank | ElasticNet", "M3_RankFree | k-TSP"]:
            pd_st = loco_probs_store[mkey][mk_d]
            ph_st = loco_hc_probs_store[mkey][mk_h]
            acc_d = float(np.mean((pd_st >= 0.5) == (true_arm == "neoplastic")))
            # Within-study separation of Disease vs Study-Matched HC (should be high in neoplastic, low in reactive!)
            per_cohort_rows.append({
                "study_id": st,
                "true_arm": true_arm,
                "n_disease": int(mk_d.sum()),
                "n_hc": int(mk_h.sum()),
                "model": mkey,
                "mean_prob_disease": round(float(np.mean(pd_st)), 4),
                "mean_prob_hc": round(float(np.mean(ph_st)), 4),
                "cohort_classification_acc": round(acc_d, 4),
            })
    per_cohort_df = pd.DataFrame(per_cohort_rows)
    per_cohort_df.to_csv(ML_DIR / "loco_per_cohort_performance.csv", index=False)

    # -----------------------------------------------------------------------
    # B. Cross-Platform Blind Validation: Train Strictly on Microarray -> Test on RNA-seq
    # -----------------------------------------------------------------------
    arr_tr = plat_dis == "microarray"
    rna_te = plat_dis == "rnaseq"
    print(f"\n=== Strict Cross-Platform Blind Validation: Microarray Train (n={arr_tr.sum()}) -> RNA-seq Blind Test ===", flush=True)

    # Load ALL RNA-seq external cohorts (4 Reactive HC-anchored + 2 Neoplastic non-HC: GSE300470 MF, GSE254098 inv16 AML-M4Eo)
    # Plus non-HC Microarray cohorts: GSE123750 (Pediatric Asthma), GSE159514 (MF Granulocytes)
    ext_cohorts_spec = [
        ("GSE207751", PROC_T1, "reactive", "rnaseq"),
        ("GSE313156", PROC_T1, "reactive", "rnaseq"),
        ("GSE137338", PROC_T1, "reactive", "rnaseq"),
        ("GSE325135", PROC_T1, "reactive", "rnaseq"),
        ("GSE160369", PROC_T1, "reactive", "rnaseq"),
        ("GSE148725", PROC_T1, "reactive", "rnaseq"),
        ("GSE334345", PROC_T1, "reactive", "rnaseq"),
        ("GSE300470", PROC_T1, "neoplastic", "rnaseq"),
        ("GSE254098", PROC_T1, "neoplastic", "rnaseq"),
        ("GSE123750", PROC_T1, "reactive", "microarray"),
        ("GSE159514", PROC_T1, "neoplastic", "microarray"),
    ]

    # Fit Microarray-ONLY platform-free models (k-TSP + M3-Rank ElasticNet + M3-Rank XGBoost) using in-array M2 HCA features!
    sel_arr = infold_select_features(X_hca[dis_mask][arr_tr], y_dis[arr_tr], studies_dis[arr_tr], top_k=50)
    sel_arr_genes = [genes[i] for i in sel_arr]
    w_arr = compute_study_balanced_weights(y_dis[arr_tr], studies_dis[arr_tr])

    sc_arr_rnk = StandardScaler()
    X_arr_rnk_tr = sc_arr_rnk.fit_transform(X_rnk[dis_mask][arr_tr][:, sel_arr])
    enet_arr = model_factories["ElasticNet"]().fit(X_arr_rnk_tr, y_dis[arr_tr], sample_weight=w_arr)
    xgb_arr = model_factories["XGBoost"]().fit(X_arr_rnk_tr, y_dis[arr_tr], sample_weight=w_arr)
    ktsp_arr = KTSPClassifier(k_pairs=12, max_pool=50).fit(
        X_raw[dis_mask][arr_tr][:, sel_arr], y_dis[arr_tr], sample_weight=w_arr, feature_names=sel_arr_genes
    )

    xp_records = []
    rna_y_true_all, rna_p_enet, rna_p_xgb, rna_p_ktsp = [], [], [], []
    nonhc_y_true, nonhc_p_enet, nonhc_p_xgb, nonhc_p_ktsp = [], [], [], []

    for gse, pdir, arm, ptype in ext_cohorts_spec:
        loaded = load_cohort(pdir, gse)
        if loaded is None:
            continue
        e_df, m_df = loaded
        # Active disease subset (pre-treatment for biologics / helminths)
        if gse == "GSE148725":
            active = m_df["group_std"] == "reactive_pre_benralizumab"
        elif gse == "GSE334345":
            active = m_df["group_std"] == "reactive_pre_mepolizumab"
        else:
            active = m_df["group_std"].isin(["reactive", "neoplastic"])
        m_sub = m_df.loc[active]
        if m_sub.empty:
            continue
        e_sub = e_df[m_sub["sample_id"].tolist()]
        X_te_rnk = sc_arr_rnk.transform(to_rank_panel(e_sub, sel_arr_genes))
        X_te_raw = e_sub.reindex(sel_arr_genes).fillna(0.0).T.to_numpy(dtype=np.float64)

        p_e = enet_arr.predict_proba(X_te_rnk)[:, 1]
        p_x = xgb_arr.predict_proba(X_te_rnk)[:, 1]
        p_k = ktsp_arr.predict_proba(X_te_raw)[:, 1]
        y_t = np.full(len(m_sub), 1 if arm == "neoplastic" else 0, dtype=int)

        if ptype == "rnaseq":
            rna_y_true_all.append(y_t)
            rna_p_enet.append(p_e)
            rna_p_xgb.append(p_x)
            rna_p_ktsp.append(p_k)
        if gse in ("GSE123750", "GSE159514", "GSE300470", "GSE254098", "GSE148725", "GSE334345"):
            nonhc_y_true.append(y_t)
            nonhc_p_enet.append(p_e)
            nonhc_p_xgb.append(p_x)
            nonhc_p_ktsp.append(p_k)

        xp_records.append({
            "study_id": gse,
            "true_arm": arm,
            "platform": ptype,
            "n_samples": len(m_sub),
            "ArrayTrained_RankENet_meanP": round(float(np.mean(p_e)), 4),
            "ArrayTrained_RankENet_Acc": round(float(np.mean((p_e >= 0.5) == y_t)), 4),
            "ArrayTrained_RankXGB_meanP": round(float(np.mean(p_x)), 4),
            "ArrayTrained_RankXGB_Acc": round(float(np.mean((p_x >= 0.5) == y_t)), 4),
            "ArrayTrained_kTSP_meanP": round(float(np.mean(p_k)), 4),
            "ArrayTrained_kTSP_Acc": round(float(np.mean((p_k >= 0.5) == y_t)), 4),
        })

    xp_df = pd.DataFrame(xp_records)
    xp_df.to_csv(ML_DIR / "cross_platform_and_external_validation.csv", index=False)
    print(xp_df.to_string(index=False), flush=True)

    y_rna = np.concatenate(rna_y_true_all)
    xp_summary = {
        "Microarray_to_RNAseq_Blind_n": int(len(y_rna)),
        "Microarray_to_RNAseq_RankElasticNet_AUROC": round(float(roc_auc_score(y_rna, np.concatenate(rna_p_enet))), 4),
        "Microarray_to_RNAseq_RankXGBoost_AUROC": round(float(roc_auc_score(y_rna, np.concatenate(rna_p_xgb))), 4),
        "Microarray_to_RNAseq_kTSP_AUROC": round(float(roc_auc_score(y_rna, np.concatenate(rna_p_ktsp))), 4),
        "All_NonHC_External_n": int(len(np.concatenate(nonhc_y_true))),
        "All_NonHC_External_RankElasticNet_AUROC": round(float(roc_auc_score(np.concatenate(nonhc_y_true), np.concatenate(nonhc_p_enet))), 4),
        "All_NonHC_External_RankXGBoost_AUROC": round(float(roc_auc_score(np.concatenate(nonhc_y_true), np.concatenate(nonhc_p_xgb))), 4),
        "All_NonHC_External_kTSP_AUROC": round(float(roc_auc_score(np.concatenate(nonhc_y_true), np.concatenate(nonhc_p_ktsp))), 4),
    }
    (ML_DIR / "cross_platform_summary.json").write_text(json.dumps(xp_summary, indent=2), encoding="utf-8")
    print("\nCross-Platform & Non-HC External Blind Summary:", json.dumps(xp_summary, indent=2), flush=True)

    # -----------------------------------------------------------------------
    # C. Fit Frozen Clinical Models on Locked 24-Gene Core Panel + SHAP + Save Bundle
    # -----------------------------------------------------------------------
    w_all = compute_study_balanced_weights(y_dis, studies_dis)
    sc_hca_core = StandardScaler()
    X_hca_core = sc_hca_core.fit_transform(X_hca[dis_mask][:, core_idx])
    frozen_enet_hca = model_factories["ElasticNet"]().fit(X_hca_core, y_dis, sample_weight=w_all)
    frozen_xgb_hca = model_factories["XGBoost"]().fit(X_hca_core, y_dis, sample_weight=w_all)

    # Platform-free k-TSP on HC-platform-invariant robust Meta-DE pool (12 disjoint gene pairs!)
    inv_all = infold_platform_invariant_mask(set(unique_studies), max_rank_drift=0.10)
    inv_all_idx = np.where(inv_all)[0]
    ktsp_pool_sub = infold_select_features(X_hca[dis_mask][:, inv_all_idx], y_dis, studies_dis, top_k=80)
    ktsp_pool_idx = inv_all_idx[ktsp_pool_sub]
    ktsp_pool_genes = [genes[i] for i in ktsp_pool_idx]

    # Also build platform-invariant Rank-ElasticNet panel (for scRNA pseudobulk / non-HC external clinical transfer!)
    rnk_pool_sub = infold_select_features(X_hca[dis_mask][:, inv_all_idx], y_dis, studies_dis, top_k=30)
    rnk_panel_idx = inv_all_idx[rnk_pool_sub]
    rnk_panel_genes = [genes[i] for i in rnk_panel_idx]
    sc_rnk_core = StandardScaler()
    X_rnk_core = sc_rnk_core.fit_transform(X_rnk[dis_mask][:, rnk_panel_idx])
    frozen_enet_rnk = model_factories["ElasticNet"]().fit(X_rnk_core, y_dis, sample_weight=w_all)
    frozen_xgb_rnk = model_factories["XGBoost"]().fit(X_rnk_core, y_dis, sample_weight=w_all)

    frozen_ktsp_core = KTSPClassifier(k_pairs=12, max_pool=len(ktsp_pool_genes)).fit(
        X_raw[dis_mask][:, ktsp_pool_idx],
        y_dis,
        sample_weight=w_all,
        feature_names=ktsp_pool_genes,
        X_hc_ref=X_raw[hc_mask][:, ktsp_pool_idx],
        hc_plat_ref=plat_hc,
        max_hc_plat_drift=0.16,
    )
    ktsp_pairs_df = pd.DataFrame(frozen_ktsp_core.pair_names_, columns=["Gene_Higher_in_Neoplastic", "Gene_Higher_in_Reactive", "Pair_Score_Delta"])
    ktsp_pairs_df.to_csv(ML_DIR / "ktsp_clinical_gene_pairs.csv", index=False)
    print("\n=== Clinical Platform-Free HC-Invariant k-TSP Disjoint Gene Pairs ===", flush=True)
    print(ktsp_pairs_df.to_string(index=False), flush=True)

    # Save frozen model bundle for Stage 4 scRNA-seq Pseudobulk blind transfer
    bundle = {
        "core_panel": core_panel,
        "rnk_panel_genes": rnk_panel_genes,
        "ktsp_pool_genes": ktsp_pool_genes,
        "sc_hca_core": sc_hca_core,
        "frozen_enet_hca": frozen_enet_hca,
        "frozen_xgb_hca": frozen_xgb_hca,
        "sc_rnk_core": sc_rnk_core,
        "frozen_enet_rnk": frozen_enet_rnk,
        "frozen_xgb_rnk": frozen_xgb_rnk,
        "frozen_ktsp_core": frozen_ktsp_core,
        "ktsp_pair_names": frozen_ktsp_core.pair_names_,
    }
    with open(ML_DIR / "frozen_bulk_models.pkl", "wb") as f:
        pickle.dump(bundle, f)

    # SHAP explainability on frozen XGBoost + ElasticNet (24-gene panel)
    explainer = shap.TreeExplainer(frozen_xgb_hca)
    shap_vals = explainer.shap_values(X_hca_core)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = pd.DataFrame({
        "gene": core_panel,
        "mean_abs_shap_xgb": np.round(mean_abs_shap, 5),
        "enet_hca_coef": np.round(frozen_enet_hca.coef_.ravel(), 5),
    }).merge(core_df[["gene", "module", "delta_Neo_vs_Reac_adj"]], on="gene", how="left").sort_values("mean_abs_shap_xgb", ascending=False)
    shap_df.to_csv(ML_DIR / "shap_feature_importance.csv", index=False)
    print("\n=== Top SHAP Feature Contributions (24-Gene Core Panel) ===", flush=True)
    print(shap_df.head(15).to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # D. Grey-Zone & Longitudinal Clinical Stress-Testing (HE_US, Benra, Mepo, EGPA)
    # -----------------------------------------------------------------------
    stress_rows = []
    # 1) GSE111789 HE_US purified eosinophils pre/post prednisone (0, 30, 60, 120 min)
    g111 = load_cohort(PROC_T2, "GSE111789")
    if g111 is not None:
        e111, m111 = g111
        Xr = sc_rnk_core.transform(to_rank_panel(e111, rnk_panel_genes))
        Xraw111 = e111.reindex(ktsp_pool_genes).fillna(0.0).T.to_numpy(dtype=np.float64)
        p_e = frozen_enet_rnk.predict_proba(Xr)[:, 1]
        p_k = frozen_ktsp_core.predict_proba(Xraw111)[:, 1]
        for i, row in m111.iterrows():
            stress_rows.append({
                "cohort": "GSE111789_HE_US",
                "sample_id": row["sample_id"],
                "title": row.get("title", ""),
                "group": row["group_std"],
                "subtype": row.get("subtype", ""),
                "prob_RankENet": round(float(p_e[i]), 4),
                "prob_kTSP": round(float(p_k[i]), 4),
            })

    # 2) GSE148725 (Anti-IL5Ra Benralizumab pre vs post) & GSE334345 (Anti-IL5 Mepolizumab)
    for gse in ("GSE148725", "GSE334345", "GSE325135", "GSE122737", "GSE137338"):
        ld = load_cohort(PROC_T1, gse)
        if ld is None:
            continue
        ed, md = ld
        Xr = sc_rnk_core.transform(to_rank_panel(ed, rnk_panel_genes))
        Xraw_d = ed.reindex(ktsp_pool_genes).fillna(0.0).T.to_numpy(dtype=np.float64)
        p_e = frozen_enet_rnk.predict_proba(Xr)[:, 1]
        p_k = frozen_ktsp_core.predict_proba(Xraw_d)[:, 1]
        for i, row in md.iterrows():
            stress_rows.append({
                "cohort": gse,
                "sample_id": row["sample_id"],
                "title": row.get("title", ""),
                "group": row["group_std"],
                "subtype": row.get("subtype", ""),
                "prob_RankENet": round(float(p_e[i]), 4),
                "prob_kTSP": round(float(p_k[i]), 4),
            })

    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(ML_DIR / "clinical_stress_test_predictions.csv", index=False)
    print("\n=== Clinical Stress-Testing Summary (Mean Neoplastic Probability) ===", flush=True)
    print(stress_df.groupby(["cohort", "group"])[["prob_RankENet", "prob_kTSP"]].agg(["count", "mean", "std"]).round(4).to_string(), flush=True)

    # -----------------------------------------------------------------------
    # E. Publication Figures (Fig 6, Fig 7, Fig 8)
    # -----------------------------------------------------------------------
    # Fig 6: ROC Curves (Disease LOCO + HC Negative Control ≈ 0.50) + Multi-Algorithm Benchmark Barplot
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=160)
    plot_keys = [
        ("M2_HCA | ElasticNet", "#D7301F", "-"),
        ("M2_HCA | XGBoost", "#FC8D59", "-"),
        ("M2_HCA | RandomForest", "#7F0000", "-"),
        ("M3_Rank | ElasticNet", "#2B8CBE", "-"),
        ("M3_RankFree | k-TSP", "#006837", "-"),
        ("M1_ComBat_EB | ElasticNet", "#8856A7", "--"),
        ("M0_Raw_log2 | ElasticNet", "#999999", ":"),
    ]
    for k, col, ls in plot_keys:
        if k in loco_probs_store:
            fpr, tpr, _ = roc_curve(y_dis, loco_probs_store[k])
            a = roc_auc_score(y_dis, loco_probs_store[k])
            axes[0].plot(fpr, tpr, color=col, ls=ls, lw=2.0, label=f"{k} (AUC={a:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("False Positive Rate (1 − Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("A. Strict Nested LOCO ROC (Neoplastic vs Reactive)")
    axes[0].legend(fontsize=7.2, loc="lower right")

    # Panel B: Negative-Control HC Leakage ROC (Disease-trained model tested on HC_neoplastic vs HC_reactive)
    for k, col, ls in plot_keys:
        if k in loco_hc_probs_store:
            fpr, tpr, _ = roc_curve(y_hc_arm, loco_hc_probs_store[k])
            a = roc_auc_score(y_hc_arm, loco_hc_probs_store[k])
            axes[1].plot(fpr, tpr, color=col, ls=ls, lw=2.0, label=f"{k} (HC AUC={a:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.0, label="Ideal Zero-Leakage (AUC=0.50)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("B. Negative-Control Test (HC_NeoStudy vs HC_ReacStudy)")
    axes[1].legend(fontsize=7.0, loc="lower right")

    # Panel C: 9-Algorithm Benchmark Comparison Barplot (LOCO AUROC vs HC Leakage Distance from 0.5)
    bdf = bench_df.copy()
    bdf["label"] = bdf["Representation"].str.replace("_", " ") + " | " + bdf["Algorithm"]
    bdf = bdf.sort_values("LOCO_AUROC", ascending=True)
    y_idx = np.arange(len(bdf))
    cols_bar = ["#2B8CBE" if "M2" in r else ("#006837" if "M3" in r else "#AAAAAA") for r in bdf["Representation"]]
    axes[2].barh(y_idx, bdf["LOCO_AUROC"], color=cols_bar, alpha=0.88)
    for yi, (au, hc) in enumerate(zip(bdf["LOCO_AUROC"], bdf["HC_NegCtrl_AUROC"])):
        axes[2].text(au + 0.008, yi, f"AUC={au:.3f} (HC={hc:.2f})", va="center", fontsize=6.8)
    axes[2].set_yticks(y_idx)
    axes[2].set_yticklabels(bdf["label"], fontsize=7.2)
    axes[2].set_xlim(0.4, 1.18)
    axes[2].set_xlabel("Strict Nested LOCO AUROC")
    axes[2].set_title("C. Multi-Algorithm Benchmark & Ablation Summary")

    plt.tight_layout()
    plt.savefig(ML_DIR / "fig6_ml_benchmark_loco_and_crossplatform.png")
    plt.close()

    # Fig 7: SHAP Interpretability + Calibration Curve + Clinical Decision Curve Analysis (DCA)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=160)
    top_sh = shap_df.head(15).iloc[::-1]
    pal = {"Module_A_Reactive": "#2B8CBE", "Module_B_Clonal_TK": "#E34A33", "Module_C_BM_Immature": "#8856A7"}
    sh_cols = [pal.get(m, "#666666") for m in top_sh["module"]]
    axes[0].barh(top_sh["gene"], top_sh["mean_abs_shap_xgb"], color=sh_cols, alpha=0.9)
    axes[0].set_xlabel("Mean |SHAP value| (XGBoost Impact on Log-Odds)")
    axes[0].set_title("A. Top 15 Core Diagnostic Features (SHAP)")
    # Custom legend for modules
    from matplotlib.patches import Patch
    axes[0].legend(
        handles=[Patch(color=v, label=k) for k, v in pal.items()],
        fontsize=7.5, loc="lower right",
    )

    # Panel B: Calibration curves (Nested LOCO out-of-fold probabilities)
    for k, col in [("M2_HCA | ElasticNet", "#D7301F"), ("M2_HCA | XGBoost", "#FC8D59"), ("M3_Rank | ElasticNet", "#2B8CBE"), ("M3_RankFree | k-TSP", "#006837")]:
        prob = loco_probs_store[k]
        frac_pos, mean_pred = calibration_curve(y_dis, prob, n_bins=8, strategy="quantile")
        br = brier_score_loss(y_dis, prob)
        axes[1].plot(mean_pred, frac_pos, marker="o", lw=1.8, color=col, label=f"{k} (Brier={br:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.9, label="Perfect Calibration")
    axes[1].set_xlabel("Mean Predicted Neoplastic Probability")
    axes[1].set_ylabel("Observed Neoplastic Fraction")
    axes[1].set_title("B. Nested-LOCO Calibration & Brier Score")
    axes[1].legend(fontsize=7.3, loc="upper left")

    # Panel C: Decision Curve Analysis (DCA)
    thresh = np.linspace(0.05, 0.85, 41)
    for k, col in [("M2_HCA | ElasticNet", "#D7301F"), ("M3_Rank | ElasticNet", "#2B8CBE"), ("M3_RankFree | k-TSP", "#006837")]:
        nb_m, nb_all = compute_dca(y_dis, loco_probs_store[k], thresh)
        axes[2].plot(thresh, nb_m, lw=2.0, color=col, label=k)
    axes[2].plot(thresh, nb_all, "k--", lw=1.2, label="Treat All (Bone Marrow Biopsy All)")
    axes[2].axhline(0.0, color="gray", ls=":", lw=1.2, label="Treat None")
    axes[2].set_ylim(-0.08, max(0.55, float(np.mean(y_dis)) + 0.08))
    axes[2].set_xlabel("Threshold Probability (Clinical Decision Cutoff)")
    axes[2].set_ylabel("Net Clinical Benefit")
    axes[2].set_title("C. Decision Curve Analysis (DCA)")
    axes[2].legend(fontsize=7.3, loc="upper right")

    plt.tight_layout()
    plt.savefig(ML_DIR / "fig7_shap_calibration_and_dca.png")
    plt.close()

    # Fig 8: Cross-Platform External Blind Validation + HE_US Prednisone + Anti-IL5Ra Depletion Stress Test
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=160)
    # Panel A: Microarray-Trained Platform-Free Models on ALL Blind External Cohorts
    x_ord = xp_df.sort_values(["true_arm", "ArrayTrained_RankENet_meanP"])
    y_i = np.arange(len(x_ord))
    c_arm = ["#D7301F" if a == "neoplastic" else "#2B8CBE" for a in x_ord["true_arm"]]
    axes[0].barh(y_i - 0.18, x_ord["ArrayTrained_RankENet_meanP"], height=0.34, color=c_arm, alpha=0.9, label="Array->Blind Rank-ENet")
    axes[0].barh(y_i + 0.18, x_ord["ArrayTrained_kTSP_meanP"], height=0.34, color="#333333", alpha=0.5, label="Array->Blind k-TSP")
    axes[0].axvline(0.5, ls="--", color="black", lw=0.9)
    axes[0].set_yticks(y_i)
    axes[0].set_yticklabels(x_ord["study_id"] + " (" + x_ord["platform"] + ", n=" + x_ord["n_samples"].astype(str) + ")", fontsize=7.5)
    axes[0].set_xlabel("Mean Predicted Neoplastic Probability")
    axes[0].set_title(f"A. Microarray->Blind Test (RNA-seq k-TSP AUC={xp_summary['Microarray_to_RNAseq_kTSP_AUROC']:.3f})")
    axes[0].legend(fontsize=7.3, loc="lower right")

    # Panel B: GSE111789 HE_US Grey-Zone Patients Across Prednisone Timepoints (0 -> 30 -> 60 -> 120 min)
    he_sub = stress_df[stress_df["cohort"] == "GSE111789_HE_US"].copy()
    if not he_sub.empty:
        he_sub["patient"] = he_sub["title"].str.extract(r"(Patient_\d+)")
        tp_map = {"Baseline": 0, "30minutes": 30, "60minutes": 60, "120minutes": 120}
        he_sub["minutes"] = he_sub["title"].apply(lambda s: next((v for k, v in tp_map.items() if k.lower() in str(s).lower()), 0))
        he_sub = he_sub.sort_values(["patient", "minutes"])
        for pat, gdf in he_sub.groupby("patient"):
            axes[1].plot(gdf["minutes"], gdf["prob_RankENet"], marker="o", lw=2.0, label=f"{pat} (Rank-ENet)")
            axes[1].plot(gdf["minutes"], gdf["prob_kTSP"], marker="s", lw=1.4, ls="--", alpha=0.75, label=f"{pat} (k-TSP)")
        axes[1].axhline(0.5, ls=":", color="red", lw=1.0)
        axes[1].set_ylim(-0.02, 1.02)
        axes[1].set_xlabel("Minutes Post Oral Prednisone (1 mg/kg)")
        axes[1].set_ylabel("Predicted Neoplastic Probability")
        axes[1].set_title("B. Grey-Zone HE_US Purified Eosinophils (GSE111789)")
        axes[1].legend(fontsize=6.8, ncol=2)

    # Panel C: Biologic Depletion & EGPA Vasculitis Stress-Test (Frozen Platform-Free k-TSP)
    sub_bio = stress_df[stress_df["cohort"].isin(["GSE148725", "GSE334345", "GSE325135"])].copy()
    if not sub_bio.empty:
        sub_bio["label"] = sub_bio["cohort"] + "\n" + sub_bio["subtype"].replace({"": "all"})
        keep_lbl = sub_bio["label"].value_counts()
        sub_bio = sub_bio[sub_bio["label"].isin(keep_lbl[keep_lbl >= 2].index)]
        sns.boxplot(data=sub_bio, x="prob_kTSP", y="label", color="#A6BDDB", ax=axes[2])
        sns.stripplot(data=sub_bio, x="prob_kTSP", y="label", color="#045A8D", size=3.5, alpha=0.7, ax=axes[2])
        axes[2].axvline(0.5, ls="--", color="red", lw=1.0)
        axes[2].set_xlim(-0.02, 1.02)
        axes[2].set_xlabel("Predicted Neoplastic Probability (Frozen Platform-Free k-TSP)")
        axes[2].set_ylabel("")
        axes[2].set_title("C. Anti-IL5R/IL5 Depletion & EGPA Stress Test (k-TSP)")
        axes[2].tick_params(axis="y", labelsize=7.2)

    plt.tight_layout()
    plt.savefig(ML_DIR / "fig8_external_and_greyzone_stress_test.png")
    plt.close()
    print("\nSaved Fig 6, Fig 7, Fig 8 and frozen_bulk_models.pkl in results/ml/.", flush=True)


if __name__ == "__main__":
    main()
