"""
13_crossplatform_calibration_and_drift_audit.py
Pre-Submission Revision 3 (P0 Hardened Audit):
Cross-Platform Gene-Coverage Audit, Unanchored Threshold-Drift Quantification,
Leak-Free HC False-Positive Auditing (LOO & Leave-One-Study-Out External Pool),
Symmetric External-Pool Calibration, and 7-Lineage Compartment-Deconfounded
Cross-Platform Transfer (Microarray -> Full-Transcriptome RNA-seq & External Microarrays).

P0 Fixes Implemented:
1. Eliminates self-anchoring leakage in RNA-seq HC FPR: replaces self-anchored
   hc_anchor_against_ref(e_hc, e_hc) with strict Leave-One-Out (LOO) within-study HC
   anchoring (n=78) AND strict Leave-One-Study-Out (LOSO) External HC Reference-Pool
   anchoring across harmonized log2-CPM whole-blood RNA-seq HCs (n=55).
2. Eliminates asymmetric anchoring advantage in the harmonized log2-CPM benchmark (n=550):
   adds a strictly symmetric LOSO External-Pool calibration audit where BOTH reactive
   cohorts and neoplastic GSE300470 are anchored strictly to external whole-blood RNA-seq HCs.
3. Explicitly audits PB-MNC (GSE300470, n=358) vs Whole-Blood & MF Granulocyte (GSE159514,
   n=114) compartment confounding via Microarray-Only 7-Lineage-Residualized M2 transfer
   (using strictly HC-fitted / unsupervised lineage residualization).
4. Transparently reports per-cohort performance across all RNA-seq and external microarray
   cohorts (including GSE325135, GSE254098, GSE159514, GSE123750) and regenerates a
   4-panel (A-D) publication-grade Fig 19 (Main Figure 3) matching exact panel citations.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
ML_DIR = ROOT / "results" / "ml"
REV_DIR = ROOT / "results" / "revisions"
REV_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("ml_bench", ROOT / "src" / "06_ml_benchmark_and_validation.py")
_ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ml)
KTSPClassifier = _ml.KTSPClassifier
build_models = _ml.build_models
bootstrap_auc_ci = _ml.bootstrap_auc_ci
infold_select_features = _ml.infold_select_features
compute_study_balanced_weights = _ml.compute_study_balanced_weights
load_cohort = _ml.load_cohort
to_rank_panel = _ml.to_rank_panel

_spec12 = importlib.util.spec_from_file_location("deconv12", ROOT / "src" / "12_multilineage_blood_deconvolution_sensitivity.py")
_d12 = importlib.util.module_from_spec(_spec12)
_spec12.loader.exec_module(_d12)
BLOOD_LINEAGE_SIGNATURES = _d12.BLOOD_LINEAGE_SIGNATURES
compute_lineage_scores_from_rank = _d12.compute_lineage_scores_from_rank
residualize_and_hc_anchor = _d12.residualize_and_hc_anchor


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across n_bins equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mk = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mk.any():
            acc = float(np.mean(y_true[mk]))
            conf = float(np.mean(y_prob[mk]))
            ece += (mk.sum() / n) * abs(acc - conf)
    return float(ece)


def full_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, name: str, setting: str) -> dict[str, Any]:
    auc = float(roc_auc_score(y_true, y_prob))
    ci_lo, ci_hi = bootstrap_auc_ci(y_true, y_prob)
    auprc = float(average_precision_score(y_true, y_prob))
    pred05 = (y_prob >= 0.5).astype(int)
    acc05 = float(np.mean(pred05 == y_true))
    sens05 = float(np.mean(y_prob[y_true == 1] >= 0.5))
    spec05 = float(np.mean(y_prob[y_true == 0] < 0.5))
    bacc05 = float(balanced_accuracy_score(y_true, pred05))
    f1_05 = float(f1_score(y_true, pred05, zero_division=0))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob)

    fpr, tpr, thresh = roc_curve(y_true, y_prob)
    j_idx = int(np.argmax(tpr - fpr))
    y_cut = float(thresh[j_idx])
    sens_y = float(tpr[j_idx])
    spec_y = float(1.0 - fpr[j_idx])
    bacc_y = 0.5 * (sens_y + spec_y)

    return {
        "Setting": setting,
        "Model": name,
        "n_total": int(len(y_true)),
        "n_neoplastic": int((y_true == 1).sum()),
        "n_reactive": int((y_true == 0).sum()),
        "AUROC": round(auc, 4),
        "AUROC_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "AUPRC": round(auprc, 4),
        "Acc_at_0.5": round(acc05, 4),
        "Sens_at_0.5": round(sens05, 4),
        "Spec_at_0.5": round(spec05, 4),
        "BalAcc_at_0.5": round(bacc05, 4),
        "F1_at_0.5": round(f1_05, 4),
        "Brier_Score": round(brier, 4),
        "ECE_10bin": round(ece, 4),
        "MeanP_Reactive": round(float(np.mean(y_prob[y_true == 0])), 4),
        "MeanP_Neoplastic": round(float(np.mean(y_prob[y_true == 1])), 4),
        "Oracle_Youden_Cutoff": round(y_cut, 4),
        "Sens_at_Youden": round(sens_y, 4),
        "Spec_at_Youden": round(spec_y, 4),
        "BalAcc_at_Youden": round(bacc_y, 4),
    }


def hc_anchor_against_ref(expr_dis: pd.DataFrame, expr_hc: pd.DataFrame, genes: list[str]) -> np.ndarray:
    """Compute Robust HC-Anchored Z-score of disease samples relative to a matched-platform HC pool."""
    d_arr = expr_dis.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
    h_arr = expr_hc.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
    med = np.nanmedian(h_arr, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(h_arr - med), axis=1, keepdims=True) * 1.4826
    sd = np.nanstd(h_arr, axis=1, ddof=1, keepdims=True)
    scale = np.where(mad > 0.1, mad, np.where(sd > 0.1, sd, 1.0))
    z = np.clip((d_arr - med) / scale, -6.0, 6.0)
    return np.nan_to_num(z, nan=0.0).T


def loo_hc_anchor(expr_hc: pd.DataFrame, genes: list[str]) -> np.ndarray:
    """Strict Leave-One-Out (LOO) HC anchoring: each HC sample i is anchored strictly to the other n-1 HCs."""
    h_arr = expr_hc.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)  # (G x N)
    n = h_arr.shape[1]
    out = np.zeros((n, len(genes)), dtype=np.float64)
    for i in range(n):
        ref = np.delete(h_arr, i, axis=1)
        med = np.nanmedian(ref, axis=1)
        mad = np.nanmedian(np.abs(ref - med[:, None]), axis=1) * 1.4826
        sd = np.nanstd(ref, axis=1, ddof=1)
        scale = np.where(mad > 0.1, mad, np.where(sd > 0.1, sd, 1.0))
        out[i] = np.clip((h_arr[:, i] - med) / scale, -6.0, 6.0)
    return np.nan_to_num(out, nan=0.0)


def compute_df_lineage_scores(expr_df: pd.DataFrame) -> np.ndarray:
    """Compute 7 non-circular blood lineage rank scores for a genes x samples DataFrame -> (N x 7)."""
    ranks = expr_df.rank(axis=0, pct=True)
    cols = []
    for lin, gl in BLOOD_LINEAGE_SIGNATURES.items():
        pres = [g for g in gl if g in ranks.index]
        if pres:
            cols.append(ranks.loc[pres].mean(axis=0).to_numpy(dtype=np.float64))
        else:
            cols.append(np.full(expr_df.shape[1], 0.5, dtype=np.float64))
    return np.column_stack(cols)


def hc_residualize_against_ref(
    expr_dis: pd.DataFrame,
    expr_hc: pd.DataFrame,
    genes: list[str],
    lin_dis: np.ndarray,
    lin_hc: np.ndarray,
    ridge_alpha: float = 2.0,
) -> np.ndarray:
    """
    Single-sample-deployable 7-lineage residualization + HC-anchoring:
    1. Fit Ridge regression Y_HC ~ 1 + Z(Lineage_7_HC) STRICTLY on the matched-platform HC pool
       (zero disease label or test-cohort distribution leakage!).
    2. Project the learned lineage slopes onto disease samples to remove blood-count composition.
    3. Robustly HC-anchor the resulting disease residuals relative to the HC residuals.
    """
    Y_hc = expr_hc.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64).T  # (n_hc x G)
    Y_dis = expr_dis.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64).T  # (n_dis x G)

    # Standardize lineage covariates using HC mean/SD (clipped to avoid extreme extrapolation in PB-MNC)
    mu_l = np.mean(lin_hc, axis=0, keepdims=True)
    sd_l = np.std(lin_hc, axis=0, ddof=1, keepdims=True)
    sd_l = np.where(sd_l < 1e-4, 1.0, sd_l)
    Z_l_hc = np.clip((lin_hc - mu_l) / sd_l, -4.0, 4.0)
    Z_l_dis = np.clip((lin_dis - mu_l) / sd_l, -4.0, 4.0)

    X_hc = np.column_stack([np.ones(len(Z_l_hc)), Z_l_hc])
    X_dis = np.column_stack([np.ones(len(Z_l_dis)), Z_l_dis])
    reg = np.diag(np.r_[0.0, np.full(Z_l_hc.shape[1], ridge_alpha)])
    B = np.linalg.solve(X_hc.T @ X_hc + reg, X_hc.T @ Y_hc)

    res_hc = Y_hc - X_hc @ B
    res_dis = Y_dis - X_dis @ B

    med = np.nanmedian(res_hc, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(res_hc - med), axis=0, keepdims=True) * 1.4826
    sd = np.nanstd(res_hc, axis=0, ddof=1, keepdims=True)
    scale = np.where(mad > 0.1, mad, np.where(sd > 0.1, sd, 1.0))
    z = np.clip((res_dis - med) / scale, -6.0, 6.0)
    return np.nan_to_num(z, nan=0.0)


def main() -> None:
    print("=== Revision 3 (P0-Hardened): Cross-Platform Coverage, Leak-Free HC FPR & Compartment Audit ===", flush=True)
    npz_path = Path(os.environ.get("EOS_UNIFIED_NPZ", str(PROC_T1 / "unified_hc_discovery_matrices.npz")))
    npz = np.load(npz_path, allow_pickle=True)
    genes = [str(g) for g in npz["genes"].tolist()]
    X_raw = np.nan_to_num(npz["X_raw"].astype(np.float64), nan=0.0)
    X_hca = np.nan_to_num(npz["X_hca"].astype(np.float64), nan=0.0)
    X_rnk = np.nan_to_num(npz["X_rnk"].astype(np.float64), nan=0.0)
    M_all = pd.read_csv(PROC_T1 / "unified_hc_discovery_meta.csv")
    M_all["is_hc"] = M_all["is_hc"].astype(bool)

    # Also build 7-lineage-residualized M2 discovery matrix (matching Revision 2 logic)
    lin_disc = compute_lineage_scores_from_rank(X_rnk, genes)[list(BLOOD_LINEAGE_SIGNATURES.keys())].to_numpy(dtype=np.float64)
    X_res_hca = residualize_and_hc_anchor(X_raw, M_all, lin_disc)

    dis_mask = ~M_all["is_hc"].to_numpy(dtype=bool)
    y_dis = (M_all.loc[dis_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_dis = M_all.loc[dis_mask, "study_id"].to_numpy()
    plat_dis = M_all.loc[dis_mask, "platform_type"].to_numpy()

    center_map = {
        "GSE26049": "Center_Denmark_MPN_WB",
        "GSE61629": "Center_Denmark_MPN_WB",
        "GSE54644": "Center_US_MPN_Gran",
        "GSE69683": "Center_UBIOPRED_Asthma",
        "GSE122737": "Center_Hookworm",
    }
    arr_tr = plat_dis == "microarray"
    centers_arr = np.array([center_map[s] for s in studies_dis[arr_tr]])
    y_arr = y_dis[arr_tr]
    w_arr = compute_study_balanced_weights(y_arr, centers_arr)

    sel_arr_50 = infold_select_features(X_hca[dis_mask][arr_tr], y_arr, centers_arr, top_k=50)
    sel_arr_30 = infold_select_features(X_hca[dis_mask][arr_tr], y_arr, centers_arr, top_k=30)
    sel_res_30 = infold_select_features(X_res_hca[dis_mask][arr_tr], y_arr, centers_arr, top_k=30)
    sel_genes_50 = [genes[i] for i in sel_arr_50]
    sel_genes_30 = [genes[i] for i in sel_arr_30]
    sel_res_genes_30 = [genes[i] for i in sel_res_30]

    # Audit deconvolution composition of sel_genes_30 vs sel_res_genes_30
    deconv_full = pd.read_csv(REV_DIR / "meta_de_7lineage_deconvolution_full.csv").set_index("gene")
    orig30_cls = deconv_full.reindex(sel_genes_30)["deconvolution_class"].value_counts().to_dict()
    res30_cls = deconv_full.reindex(sel_res_genes_30)["deconvolution_class"].value_counts().to_dict()
    print(f"Feature Deconv Audit — Original M2 top-30: {orig30_cls}", flush=True)
    print(f"Feature Deconv Audit — 7-Lin Residualized M2 top-30: {res30_cls}", flush=True)

    # (D) Pure Intrinsic-Feature pool (STRICTLY 0/30 Hemogram_Remodeling_Proxy genes, zero Ridge extrapolation)
    g2i = {g: i for i, g in enumerate(genes)}
    intr_pool_genes = sorted(
        set(deconv_full[deconv_full["deconvolution_class"] == "Intrinsic_Lineage_Independent"].index) & set(genes)
    )
    intr_pool_idx = np.array([g2i[g] for g in intr_pool_genes], dtype=int)
    sel_intr_sub = infold_select_features(X_hca[dis_mask][arr_tr][:, intr_pool_idx], y_arr, centers_arr, top_k=30)
    sel_intr_30 = intr_pool_idx[sel_intr_sub]
    sel_intr_genes_30 = [genes[i] for i in sel_intr_30]
    intr30_cls = deconv_full.reindex(sel_intr_genes_30)["deconvolution_class"].value_counts().to_dict()
    print(f"Feature Deconv Audit — Pure-Intrinsic M2 top-30 (pool={len(intr_pool_genes)}): {intr30_cls}", flush=True)

    # Fit Microarray-ONLY models:
    # (A) Unanchored platform-free candidates: Rank-ENet, Rank-XGB, k-TSP
    sc_rnk = StandardScaler()
    X_tr_rnk = sc_rnk.fit_transform(X_rnk[dis_mask][arr_tr][:, sel_arr_50])
    enet_rnk_arr = build_models()["ElasticNet"]().fit(X_tr_rnk, y_arr, sample_weight=w_arr)
    xgb_rnk_arr = build_models()["XGBoost"]().fit(X_tr_rnk, y_arr, sample_weight=w_arr)
    ktsp_arr = KTSPClassifier(k_pairs=12, max_pool=50).fit(
        X_raw[dis_mask][arr_tr][:, sel_arr_50], y_arr, sample_weight=w_arr, feature_names=sel_genes_50
    )
    ktsp_used_genes = sorted({g for p in ktsp_arr.pair_names_ for g in (p[0], p[1])})

    # (B) Reference-Anchored Original M2 models (Microarray-ONLY)
    sc_hca = StandardScaler()
    X_tr_hca = sc_hca.fit_transform(X_hca[dis_mask][arr_tr][:, sel_arr_30])
    lasso_hca_arr = build_models()["LASSO"]().fit(X_tr_hca, y_arr, sample_weight=w_arr)
    enet_hca_arr = build_models()["ElasticNet"]().fit(X_tr_hca, y_arr, sample_weight=w_arr)
    xgb_hca_arr = build_models()["XGBoost"]().fit(X_tr_hca, y_arr, sample_weight=w_arr)

    # (C) Reference-Anchored 7-Lineage-Residualized M2 models (Microarray-ONLY)
    sc_res = StandardScaler()
    X_tr_res = sc_res.fit_transform(X_res_hca[dis_mask][arr_tr][:, sel_res_30])
    lasso_res_arr = build_models()["LASSO"]().fit(X_tr_res, y_arr, sample_weight=w_arr)
    ridge_res_arr = build_models()["Ridge"]().fit(X_tr_res, y_arr, sample_weight=w_arr)

    # (D) Pure Intrinsic-Feature M2 models (0/30 Hemogram Proxies; HC-anchored Z without Ridge extrapolation)
    sc_intr = StandardScaler()
    X_tr_intr = sc_intr.fit_transform(X_hca[dis_mask][arr_tr][:, sel_intr_30])
    lasso_intr_arr = build_models()["LASSO"]().fit(X_tr_intr, y_arr, sample_weight=w_arr)
    ridge_intr_arr = build_models()["Ridge"]().fit(X_tr_intr, y_arr, sample_weight=w_arr)

    print(f"Microarray-ONLY training set: n={arr_tr.sum()} (Reactive={int((y_arr==0).sum())}, Neoplastic={int((y_arr==1).sum())}; 4 independent centers)", flush=True)

    ext_specs = [
        ("GSE207751", "reactive", "rnaseq", "whole_blood"),
        ("GSE313156", "reactive", "rnaseq", "whole_blood"),
        ("GSE137338", "reactive", "rnaseq", "whole_blood"),
        ("GSE325135", "reactive", "rnaseq", "whole_blood"),
        ("GSE160369", "reactive", "rnaseq", "pbmc"),
        ("GSE334345", "reactive", "rnaseq", "whole_blood"),
        ("GSE148725", "reactive", "rnaseq", "whole_blood_truncated_1246g"),
        ("GSE300470", "neoplastic", "rnaseq", "pb_mnc"),
        ("GSE254098", "neoplastic", "rnaseq", "bm_pb_leukemia"),
        ("GSE123750", "reactive", "microarray", "whole_blood"),
        ("GSE159514", "neoplastic", "microarray", "granulocytes"),
    ]

    # Step 1: Gene coverage audit + build harmonized log2CPM whole-blood RNA-seq HC reference frames
    cov_rows = []
    loaded_cohorts: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]] = {}
    rnaseq_hc_by_study: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}

    for gse, arm, ptype, comp in ext_specs:
        ld = load_cohort(PROC_T1, gse)
        if ld is None:
            continue
        e_df, m_df = ld
        n_total_genes = int(e_df.shape[0])
        gset = set(e_df.index)
        cov_30 = sum(g in gset for g in sel_genes_30) / len(sel_genes_30)
        cov_50 = sum(g in gset for g in sel_genes_50) / len(sel_genes_50)
        cov_ktsp = sum(g in gset for g in ktsp_used_genes) / len(ktsp_used_genes)

        if gse == "GSE148725":
            active = m_df["group_std"] == "reactive_pre_benralizumab"
        elif gse == "GSE334345":
            active = m_df["group_std"] == "reactive_pre_mepolizumab"
        else:
            active = m_df["group_std"].isin(["reactive", "neoplastic"])
        m_dis = m_df.loc[active].copy()
        m_hc = m_df.loc[m_df["is_hc"].astype(bool)].copy()

        # Precompute 7-lineage rank scores for full cohort expression matrix
        lin_full = compute_df_lineage_scores(e_df)
        lin_map = pd.DataFrame(lin_full, index=e_df.columns, columns=list(BLOOD_LINEAGE_SIGNATURES.keys()))

        if ptype == "rnaseq" and gse in ("GSE207751", "GSE313156", "GSE325135") and len(m_hc) > 0:
            hc_ids = m_hc["sample_id"].tolist()
            rnaseq_hc_by_study[gse] = (e_df[hc_ids], lin_map.loc[hc_ids].to_numpy(dtype=np.float64))

        exclude_flag = bool(n_total_genes < 10000 or cov_ktsp < 0.70)
        cov_rows.append({
            "study_id": gse,
            "true_arm": arm,
            "platform": ptype,
            "compartment": comp,
            "n_active_disease": int(len(m_dis)),
            "n_matched_hc": int(len(m_hc)),
            "n_hgnc_genes": n_total_genes,
            "coverage_M2_30gene_pct": round(cov_30 * 100.0, 1),
            "coverage_Rank_50gene_pct": round(cov_50 * 100.0, 1),
            "coverage_kTSP_24gene_pct": round(cov_ktsp * 100.0, 1),
            "qc_excluded_truncated": exclude_flag,
            "qc_note": "EXCLUDED: truncated 1,246-gene matrix causes artificial fillna(0) artifact" if exclude_flag else "PASS (Full Transcriptome)",
        })
        loaded_cohorts[gse] = (e_df, m_dis, m_hc, lin_map)

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(REV_DIR / "crossplatform_gene_coverage_audit.csv", index=False)

    # Full n=55 harmonized log2CPM RNA-seq whole-blood HC pool + lineage matrix
    all_needed_genes = sorted(set(sel_genes_30) | set(sel_res_genes_30) | set(sel_intr_genes_30))
    rnaseq_hc_pool = pd.concat([df.reindex(all_needed_genes) for df, _ in rnaseq_hc_by_study.values()], axis=1)
    rnaseq_hc_pool_lin = np.vstack([ln for _, ln in rnaseq_hc_by_study.values()])
    print(f"Constructed Harmonized RNA-seq Whole-Blood HC Pool: n={rnaseq_hc_pool.shape[1]} (GSE207751+GSE313156+GSE325135)", flush=True)

    # Microarray HC pool (deduplicated Danish HCs)
    arr_hc_mask = M_all["is_hc"] & (M_all["platform_type"] == "microarray") & (M_all["study_id"] != "GSE61629")
    arr_hc_pool_df = pd.DataFrame(X_raw[arr_hc_mask].T, index=genes)
    arr_hc_pool_lin = lin_disc[arr_hc_mask]

    def get_loso_rnaseq_pool(exclude_gse: str) -> tuple[pd.DataFrame, np.ndarray]:
        """Leave-One-Study-Out external RNA-seq HC reference pool (zero same-study leakage)."""
        kept = [(df.reindex(all_needed_genes), ln) for st, (df, ln) in rnaseq_hc_by_study.items() if st != exclude_gse]
        return pd.concat([d for d, _ in kept], axis=1), np.vstack([ln for _, ln in kept])

    # Step 2: Score EVERY cohort across ALL calibration regimes
    per_cohort_rows = []
    full_rna_y, full_rna_ktsp, full_rna_renet, full_rna_rxgb = [], [], [], []
    full_rna_m2_lasso, full_rna_m2_enet, full_rna_m2_xgb = [], [], []
    full_rna_res_lasso, full_rna_res_ridge = [], []
    full_rna_intr_lasso, full_rna_intr_ridge = [], []
    incl148_y, incl148_ktsp, incl148_rxgb = [], [], []

    # Harmonized log2-CPM n=550 collectors (Hybrid vs Strictly Symmetric LOSO External Pool vs 7-Lin Resid vs Pure-Intrinsic)
    cpm_y, cpm_ktsp = [], []
    cpm_hyb_lasso, cpm_hyb_enet, cpm_hyb_xgb = [], [], []
    cpm_sym_lasso, cpm_sym_enet, cpm_sym_xgb = [], [], []
    cpm_res_lasso, cpm_res_ridge = [], []
    cpm_sym_intr_lasso, cpm_sym_intr_ridge = [], []

    # Leak-free RNA-seq HC negative-control collectors:
    # 1) Strict LOO within-study HC anchoring (n=78)
    # 2) Strict LOSO external-pool HC anchoring on harmonized log2-CPM HCs (n=55)
    rna_hc78_ktsp, rna_hc78_loo_lasso, rna_hc78_loo_xgb, rna_hc78_loo_intr = [], [], [], []
    rna_hc55_ktsp, rna_hc55_loso_lasso, rna_hc55_loso_xgb, rna_hc55_loso_res_lasso, rna_hc55_loso_intr = [], [], [], [], []

    for gse, arm, ptype, comp in ext_specs:
        if gse not in loaded_cohorts:
            continue
        e_df, m_dis, m_hc, lin_map = loaded_cohorts[gse]
        dis_ids = m_dis["sample_id"].tolist()
        e_dis = e_df[dis_ids]
        lin_dis = lin_map.loc[dis_ids].to_numpy(dtype=np.float64)
        y_t = np.full(len(m_dis), 1 if arm == "neoplastic" else 0, dtype=int)

        # (A) Unanchored predictions
        X_te_rnk = sc_rnk.transform(to_rank_panel(e_dis, sel_genes_50))
        X_te_raw = e_dis.reindex(sel_genes_50).fillna(0.0).T.to_numpy(dtype=np.float64)
        p_renet = enet_rnk_arr.predict_proba(X_te_rnk)[:, 1]
        p_rxgb = xgb_rnk_arr.predict_proba(X_te_rnk)[:, 1]
        p_ktsp = ktsp_arr.predict_proba(X_te_raw)[:, 1]

        # (B) Hybrid Reference-Pool Anchored M2 (In-study HC if >=5, else External Platform HC Pool)
        if ptype == "rnaseq":
            if len(m_hc) >= 5:
                hc_ids = m_hc["sample_id"].tolist()
                ref_hc = e_df[hc_ids]
                ref_lin = lin_map.loc[hc_ids].to_numpy(dtype=np.float64)
                anchor_src = f"InStudy_RNAseq_HC (n={len(m_hc)})"
            else:
                ref_hc = rnaseq_hc_pool
                ref_lin = rnaseq_hc_pool_lin
                anchor_src = f"Pooled_RNAseq_HC_Ref (n={rnaseq_hc_pool.shape[1]})"
        else:
            ref_hc = arr_hc_pool_df
            ref_lin = arr_hc_pool_lin
            anchor_src = f"Pooled_Array_HC_Ref (n={arr_hc_pool_df.shape[1]})"

        X_te_hca = sc_hca.transform(hc_anchor_against_ref(e_dis, ref_hc, sel_genes_30))
        p_m2_lasso = lasso_hca_arr.predict_proba(X_te_hca)[:, 1]
        p_m2_enet = enet_hca_arr.predict_proba(X_te_hca)[:, 1]
        p_m2_xgb = xgb_hca_arr.predict_proba(X_te_hca)[:, 1]

        # (C) 7-Lineage-Residualized M2 (HC-fitted Ridge lineage removal -> HC-anchored Z)
        X_te_res = sc_res.transform(hc_residualize_against_ref(e_dis, ref_hc, sel_res_genes_30, lin_dis, ref_lin))
        p_res_lasso = lasso_res_arr.predict_proba(X_te_res)[:, 1]
        p_res_ridge = ridge_res_arr.predict_proba(X_te_res)[:, 1]

        # (C2) Pure-Intrinsic-Feature M2 (0/30 Hemogram Proxies; Ref-Pool HC-anchored Z, zero Ridge extrapolation)
        X_te_intr = sc_intr.transform(hc_anchor_against_ref(e_dis, ref_hc, sel_intr_genes_30))
        p_intr_lasso = lasso_intr_arr.predict_proba(X_te_intr)[:, 1]
        p_intr_ridge = ridge_intr_arr.predict_proba(X_te_intr)[:, 1]

        # (D) Strictly Symmetric LOSO External-Pool Calibration for harmonized log2-CPM RNA-seq
        p_sym_lasso_m, p_sym_acc05 = np.nan, np.nan
        if gse in ("GSE207751", "GSE313156", "GSE325135", "GSE334345", "GSE300470"):
            ext_pool_df, ext_pool_lin = get_loso_rnaseq_pool(gse)
            X_sym = sc_hca.transform(hc_anchor_against_ref(e_dis, ext_pool_df, sel_genes_30))
            ps_l = lasso_hca_arr.predict_proba(X_sym)[:, 1]
            ps_e = enet_hca_arr.predict_proba(X_sym)[:, 1]
            ps_x = xgb_hca_arr.predict_proba(X_sym)[:, 1]
            X_sym_intr = sc_intr.transform(hc_anchor_against_ref(e_dis, ext_pool_df, sel_intr_genes_30))
            ps_il = lasso_intr_arr.predict_proba(X_sym_intr)[:, 1]
            ps_ir = ridge_intr_arr.predict_proba(X_sym_intr)[:, 1]
            p_sym_lasso_m = float(np.mean(ps_l))
            p_sym_acc05 = float(np.mean((ps_l >= 0.5) == y_t))

            cpm_y.append(y_t)
            cpm_ktsp.append(p_ktsp)
            cpm_hyb_lasso.append(p_m2_lasso)
            cpm_hyb_enet.append(p_m2_enet)
            cpm_hyb_xgb.append(p_m2_xgb)
            cpm_sym_lasso.append(ps_l)
            cpm_sym_enet.append(ps_e)
            cpm_sym_xgb.append(ps_x)
            cpm_res_lasso.append(p_res_lasso)
            cpm_res_ridge.append(p_res_ridge)
            cpm_sym_intr_lasso.append(ps_il)
            cpm_sym_intr_ridge.append(ps_ir)

        # (E) STRICT LEAK-FREE HC NEGATIVE-CONTROL AUDIT (LOO within-study & LOSO external-pool!)
        hc_p_ktsp_m, hc_p_loo_m, hc_p_loso_m = np.nan, np.nan, np.nan
        if ptype == "rnaseq" and len(m_hc) >= 5:
            hc_ids = m_hc["sample_id"].tolist()
            e_hc = e_df[hc_ids]
            lin_hc = lin_map.loc[hc_ids].to_numpy(dtype=np.float64)
            hc_kt = ktsp_arr.predict_proba(e_hc.reindex(sel_genes_50).fillna(0.0).T.to_numpy(dtype=np.float64))[:, 1]
            # Strict LOO within-study HC anchoring (sample i excluded from reference!)
            X_hc_loo = sc_hca.transform(loo_hc_anchor(e_hc, sel_genes_30))
            hc_loo_l = lasso_hca_arr.predict_proba(X_hc_loo)[:, 1]
            hc_loo_x = xgb_hca_arr.predict_proba(X_hc_loo)[:, 1]
            X_hc_loo_i = sc_intr.transform(loo_hc_anchor(e_hc, sel_intr_genes_30))
            hc_loo_i = lasso_intr_arr.predict_proba(X_hc_loo_i)[:, 1]
            hc_p_ktsp_m = float(np.mean(hc_kt))
            hc_p_loo_m = float(np.mean(hc_loo_l))
            rna_hc78_ktsp.append(hc_kt)
            rna_hc78_loo_lasso.append(hc_loo_l)
            rna_hc78_loo_xgb.append(hc_loo_x)
            rna_hc78_loo_intr.append(hc_loo_i)

            # Strict LOSO External-Pool HC anchoring for harmonized log2-CPM whole-blood HCs (n=55)
            if gse in rnaseq_hc_by_study:
                ext_pool_df, ext_pool_lin = get_loso_rnaseq_pool(gse)
                X_hc_loso = sc_hca.transform(hc_anchor_against_ref(e_hc, ext_pool_df, sel_genes_30))
                hc_loso_l = lasso_hca_arr.predict_proba(X_hc_loso)[:, 1]
                hc_loso_x = xgb_hca_arr.predict_proba(X_hc_loso)[:, 1]
                X_hc_loso_res = sc_res.transform(hc_residualize_against_ref(e_hc, ext_pool_df, sel_res_genes_30, lin_hc, ext_pool_lin))
                hc_loso_rl = lasso_res_arr.predict_proba(X_hc_loso_res)[:, 1]
                X_hc_loso_i = sc_intr.transform(hc_anchor_against_ref(e_hc, ext_pool_df, sel_intr_genes_30))
                hc_loso_i = lasso_intr_arr.predict_proba(X_hc_loso_i)[:, 1]
                hc_p_loso_m = float(np.mean(hc_loso_l))
                rna_hc55_ktsp.append(hc_kt)
                rna_hc55_loso_lasso.append(hc_loso_l)
                rna_hc55_loso_xgb.append(hc_loso_x)
                rna_hc55_loso_res_lasso.append(hc_loso_rl)
                rna_hc55_loso_intr.append(hc_loso_i)

        per_cohort_rows.append({
            "study_id": gse,
            "true_arm": arm,
            "platform": ptype,
            "compartment": comp,
            "n_samples": len(m_dis),
            "anchor_source": anchor_src,
            "Unanchored_kTSP_meanP": round(float(np.mean(p_ktsp)), 4),
            "Unanchored_kTSP_Acc05": round(float(np.mean((p_ktsp >= 0.5) == y_t)), 4),
            "Unanchored_RankENet_meanP": round(float(np.mean(p_renet)), 4),
            "Unanchored_RankENet_Acc05": round(float(np.mean((p_renet >= 0.5) == y_t)), 4),
            "Unanchored_RankXGB_meanP": round(float(np.mean(p_rxgb)), 4),
            "Unanchored_RankXGB_Acc05": round(float(np.mean((p_rxgb >= 0.5) == y_t)), 4),
            "RefCalib_M2_LASSO_meanP": round(float(np.mean(p_m2_lasso)), 4),
            "RefCalib_M2_LASSO_Acc05": round(float(np.mean((p_m2_lasso >= 0.5) == y_t)), 4),
            "RefCalib_M2_ENet_meanP": round(float(np.mean(p_m2_enet)), 4),
            "RefCalib_M2_ENet_Acc05": round(float(np.mean((p_m2_enet >= 0.5) == y_t)), 4),
            "RefCalib_M2_XGB_meanP": round(float(np.mean(p_m2_xgb)), 4),
            "RefCalib_M2_XGB_Acc05": round(float(np.mean((p_m2_xgb >= 0.5) == y_t)), 4),
            "SymExtPool_M2_LASSO_meanP": round(p_sym_lasso_m, 4) if np.isfinite(p_sym_lasso_m) else np.nan,
            "SymExtPool_M2_LASSO_Acc05": round(p_sym_acc05, 4) if np.isfinite(p_sym_acc05) else np.nan,
            "PureIntr_M2_LASSO_meanP": round(float(np.mean(p_intr_lasso)), 4),
            "PureIntr_M2_LASSO_Acc05": round(float(np.mean((p_intr_lasso >= 0.5) == y_t)), 4),
            "PureIntr_M2_Ridge_meanP": round(float(np.mean(p_intr_ridge)), 4),
            "PureIntr_M2_Ridge_Acc05": round(float(np.mean((p_intr_ridge >= 0.5) == y_t)), 4),
            "Resid7Lin_M2_LASSO_meanP": round(float(np.mean(p_res_lasso)), 4),
            "Resid7Lin_M2_LASSO_Acc05": round(float(np.mean((p_res_lasso >= 0.5) == y_t)), 4),
            "Resid7Lin_M2_Ridge_meanP": round(float(np.mean(p_res_ridge)), 4),
            "Resid7Lin_M2_Ridge_Acc05": round(float(np.mean((p_res_ridge >= 0.5) == y_t)), 4),
            "MatchedHC_kTSP_meanP": round(hc_p_ktsp_m, 4) if np.isfinite(hc_p_ktsp_m) else np.nan,
            "MatchedHC_LOO_M2LASSO_meanP": round(hc_p_loo_m, 4) if np.isfinite(hc_p_loo_m) else np.nan,
            "MatchedHC_LOSO_ExtPool_M2LASSO_meanP": round(hc_p_loso_m, 4) if np.isfinite(hc_p_loso_m) else np.nan,
        })

        if ptype == "rnaseq":
            incl148_y.append(y_t)
            incl148_ktsp.append(p_ktsp)
            incl148_rxgb.append(p_rxgb)
            if gse != "GSE148725":
                full_rna_y.append(y_t)
                full_rna_ktsp.append(p_ktsp)
                full_rna_renet.append(p_renet)
                full_rna_rxgb.append(p_rxgb)
                full_rna_m2_lasso.append(p_m2_lasso)
                full_rna_m2_enet.append(p_m2_enet)
                full_rna_m2_xgb.append(p_m2_xgb)
                full_rna_res_lasso.append(p_res_lasso)
                full_rna_res_ridge.append(p_res_ridge)
                full_rna_intr_lasso.append(p_intr_lasso)
                full_rna_intr_ridge.append(p_intr_ridge)

    pc_df = pd.DataFrame(per_cohort_rows)
    pc_df.to_csv(REV_DIR / "crossplatform_per_cohort_calibration.csv", index=False)
    print("\n=== Per-Cohort Calibration (Including Symmetric External-Pool & 7-Lineage Residualized) ===", flush=True)
    print(pc_df[[
        "study_id", "true_arm", "compartment", "n_samples",
        "Unanchored_kTSP_Acc05", "RefCalib_M2_LASSO_Acc05", "SymExtPool_M2_LASSO_Acc05", "Resid7Lin_M2_LASSO_Acc05",
    ]].to_string(index=False), flush=True)

    # Step 3: Aggregate Full Calibration Summary Table
    y_full = np.concatenate(full_rna_y)
    y_cpm = np.concatenate(cpm_y)
    y_148 = np.concatenate(incl148_y)

    cal_rows = [
        full_calibration_metrics(y_148, np.concatenate(incl148_ktsp), "Unanchored k-TSP (Incl. Truncated GSE148725)", "Artifact_Check_All_RNAseq_n652"),
        # Clean Full-Transcriptome RNA-seq n=611
        full_calibration_metrics(y_full, np.concatenate(full_rna_ktsp), "Unanchored k-TSP (12 pairs)", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_renet), "Unanchored Rank-ElasticNet", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_rxgb), "Unanchored Rank-XGBoost", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_m2_lasso), "Ref-Pool Calibrated M2-LASSO", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_m2_enet), "Ref-Pool Calibrated M2-ElasticNet", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_m2_xgb), "Ref-Pool Calibrated M2-XGBoost", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_intr_lasso), "Pure-Intrinsic M2-LASSO (0/30 Hemogram)", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_intr_ridge), "Pure-Intrinsic M2-Ridge (0/30 Hemogram)", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_res_lasso), "7-Lineage Residualized M2-LASSO (HC-Fitted)", "Clean_FullTrans_RNAseq_n611"),
        full_calibration_metrics(y_full, np.concatenate(full_rna_res_ridge), "7-Lineage Residualized M2-Ridge (HC-Fitted)", "Clean_FullTrans_RNAseq_n611"),
        # Harmonized log2CPM RNA-seq n=550 (Hybrid)
        full_calibration_metrics(y_cpm, np.concatenate(cpm_ktsp), "Unanchored k-TSP (12 pairs)", "Harmonized_log2CPM_RNAseq_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_hyb_lasso), "Ref-Pool Calibrated M2-LASSO", "Harmonized_log2CPM_RNAseq_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_hyb_enet), "Ref-Pool Calibrated M2-ElasticNet", "Harmonized_log2CPM_RNAseq_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_hyb_xgb), "Ref-Pool Calibrated M2-XGBoost", "Harmonized_log2CPM_RNAseq_n550"),
        # Strictly Symmetric LOSO External-Pool Calibration on n=550 (ZERO in-study HC advantage!)
        full_calibration_metrics(y_cpm, np.concatenate(cpm_sym_lasso), "Symmetric LOSO Ext-Pool M2-LASSO", "Symmetric_ExtPool_log2CPM_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_sym_enet), "Symmetric LOSO Ext-Pool M2-ElasticNet", "Symmetric_ExtPool_log2CPM_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_sym_xgb), "Symmetric LOSO Ext-Pool M2-XGBoost", "Symmetric_ExtPool_log2CPM_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_sym_intr_lasso), "Symmetric Pure-Intrinsic M2-LASSO (0/30 Hemogram)", "Symmetric_ExtPool_log2CPM_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_sym_intr_ridge), "Symmetric Pure-Intrinsic M2-Ridge (0/30 Hemogram)", "Symmetric_ExtPool_log2CPM_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_res_lasso), "7-Lineage Residualized M2-LASSO (HC-Fitted)", "Harmonized_log2CPM_RNAseq_n550"),
        full_calibration_metrics(y_cpm, np.concatenate(cpm_res_ridge), "7-Lineage Residualized M2-Ridge (HC-Fitted)", "Harmonized_log2CPM_RNAseq_n550"),
    ]
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(REV_DIR / "crossplatform_full_calibration_audit.csv", index=False)

    print("\n=== Full Cross-Platform Calibration & Compartment Audit ===", flush=True)
    print(cal_df[[
        "Setting", "Model", "AUROC", "Sens_at_0.5", "Spec_at_0.5", "BalAcc_at_0.5", "Brier_Score", "ECE_10bin",
    ]].to_string(index=False), flush=True)

    hc78_k = np.concatenate(rna_hc78_ktsp)
    hc78_loo_l = np.concatenate(rna_hc78_loo_lasso)
    hc78_loo_x = np.concatenate(rna_hc78_loo_xgb)
    hc78_loo_i = np.concatenate(rna_hc78_loo_intr)
    hc55_k = np.concatenate(rna_hc55_ktsp)
    hc55_loso_l = np.concatenate(rna_hc55_loso_lasso)
    hc55_loso_x = np.concatenate(rna_hc55_loso_xgb)
    hc55_loso_rl = np.concatenate(rna_hc55_loso_res_lasso)
    hc55_loso_i = np.concatenate(rna_hc55_loso_intr)

    hc_fp_audit = {
        "n_rnaseq_matched_hc_all": int(len(hc78_k)),
        "n_rnaseq_log2cpm_wb_hc": int(len(hc55_k)),
        "Unanchored_kTSP_HC78_FPR_at_0.5": round(float(np.mean(hc78_k >= 0.5)), 4),
        "Unanchored_kTSP_HC78_FP_count": int(np.sum(hc78_k >= 0.5)),
        "Unanchored_kTSP_HC78_MeanP": round(float(np.mean(hc78_k)), 4),
        "Unanchored_kTSP_HC55_FPR_at_0.5": round(float(np.mean(hc55_k >= 0.5)), 4),
        "Unanchored_kTSP_HC55_FP_count": int(np.sum(hc55_k >= 0.5)),
        # Strict Leak-Free LOO Within-Study HC FPR (n=78)
        "LOO_InStudy_M2_LASSO_HC78_FPR_at_0.5": round(float(np.mean(hc78_loo_l >= 0.5)), 4),
        "LOO_InStudy_M2_LASSO_HC78_FP_count": int(np.sum(hc78_loo_l >= 0.5)),
        "LOO_InStudy_M2_LASSO_HC78_MeanP": round(float(np.mean(hc78_loo_l)), 4),
        "LOO_InStudy_M2_XGB_HC78_FPR_at_0.5": round(float(np.mean(hc78_loo_x >= 0.5)), 4),
        "LOO_InStudy_M2_XGB_HC78_FP_count": int(np.sum(hc78_loo_x >= 0.5)),
        "LOO_InStudy_PureIntr_LASSO_HC78_FPR_at_0.5": round(float(np.mean(hc78_loo_i >= 0.5)), 4),
        "LOO_InStudy_PureIntr_LASSO_HC78_FP_count": int(np.sum(hc78_loo_i >= 0.5)),
        # Strict Leak-Free Leave-One-Study-Out External-Pool HC FPR (n=55 harmonized WB)
        "LOSO_ExtPool_M2_LASSO_HC55_FPR_at_0.5": round(float(np.mean(hc55_loso_l >= 0.5)), 4),
        "LOSO_ExtPool_M2_LASSO_HC55_FP_count": int(np.sum(hc55_loso_l >= 0.5)),
        "LOSO_ExtPool_M2_LASSO_HC55_MeanP": round(float(np.mean(hc55_loso_l)), 4),
        "LOSO_ExtPool_M2_XGB_HC55_FPR_at_0.5": round(float(np.mean(hc55_loso_x >= 0.5)), 4),
        "LOSO_ExtPool_M2_XGB_HC55_FP_count": int(np.sum(hc55_loso_x >= 0.5)),
        "LOSO_ExtPool_PureIntr_LASSO_HC55_FPR_at_0.5": round(float(np.mean(hc55_loso_i >= 0.5)), 4),
        "LOSO_ExtPool_PureIntr_LASSO_HC55_FP_count": int(np.sum(hc55_loso_i >= 0.5)),
        "LOSO_ExtPool_Resid7Lin_LASSO_HC55_FPR_at_0.5": round(float(np.mean(hc55_loso_rl >= 0.5)), 4),
        "LOSO_ExtPool_Resid7Lin_LASSO_HC55_FP_count": int(np.sum(hc55_loso_rl >= 0.5)),
        # Backward-compat keys pointing to leak-free LOO metrics
        "n_rnaseq_matched_hc": int(len(hc78_k)),
        "Unanchored_kTSP_HC_FalsePositiveRate_at_0.5": round(float(np.mean(hc78_k >= 0.5)), 4),
        "Unanchored_kTSP_HC_MeanP": round(float(np.mean(hc78_k)), 4),
        "RefCalib_M2_LASSO_HC_FalsePositiveRate_at_0.5": round(float(np.mean(hc78_loo_l >= 0.5)), 4),
        "RefCalib_M2_LASSO_HC_MeanP": round(float(np.mean(hc78_loo_l)), 4),
    }
    print("\n=== Leak-Free RNA-seq Healthy Control False-Positive Audit ===", flush=True)
    print(json.dumps(hc_fp_audit, indent=2), flush=True)

    summary = {
        "excluded_truncated_cohort": cov_df[cov_df["qc_excluded_truncated"]].to_dict(orient="records"),
        "feature_deconv_audit": {
            "orig_M2_top30": orig30_cls,
            "resid7lin_M2_top30": res30_cls,
            "pure_intrinsic_M2_top30": intr30_cls,
        },
        "rnaseq_hc_false_positive_audit": hc_fp_audit,
        "per_cohort_summary": per_cohort_rows,
        "calibration_table": cal_rows,
    }
    (REV_DIR / "revision3_crossplatform_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Publication 4-Panel Figure 19 (Main Figure 3A-D): Matches Exact Manuscript Citations
    # -----------------------------------------------------------------------
    COMP_SHORT = {
        "whole_blood": "WB",
        "pbmc": "PBMC",
        "pb_mnc": "PB-MNC",
        "bm_pb_leukemia": "BM/PB",
        "granulocytes": "Gran",
        "whole_blood_truncated_1246g": "WB-1246g",
    }
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4), dpi=240)

    # Panel A: Gene Coverage QC Audit across all 11 external cohorts (flagging GSE148725!)
    axA = axes[0, 0]
    cov_p = cov_df.sort_values("coverage_M2_30gene_pct", ascending=True)
    yi_a = np.arange(len(cov_p))
    axA.barh(yi_a + 0.18, cov_p["coverage_M2_30gene_pct"], height=0.34, color="#2B8CBE", label="M2 30-Gene Coverage (%)")
    axA.barh(yi_a - 0.18, cov_p["coverage_kTSP_24gene_pct"], height=0.34, color="#E34A33", label="k-TSP 24-Gene Coverage (%)")
    axA.axvline(70.0, ls="--", color="black", lw=0.9, label="QC Pass Threshold (70%)")
    for idx_i, (_, rr) in enumerate(cov_p.iterrows()):
        tag = " [EXCLUDED: 1,246g]" if rr["qc_excluded_truncated"] else f" ({rr['n_hgnc_genes']:,}g)"
        axA.text(max(rr["coverage_M2_30gene_pct"], rr["coverage_kTSP_24gene_pct"]) + 1.2, idx_i,
                 f"{rr['coverage_M2_30gene_pct']:.0f}%{tag}", va="center", fontsize=6.7,
                 color="#B2182B" if rr["qc_excluded_truncated"] else "#222222",
                 fontweight="bold" if rr["qc_excluded_truncated"] else "normal")
    axA.set_yticks(yi_a)
    axA.set_yticklabels([
        f"{r['study_id']} ({r['platform'][:3].upper()}, {COMP_SHORT.get(r['compartment'], r['compartment'])})"
        for _, r in cov_p.iterrows()
    ], fontsize=7.4)
    axA.set_xlim(0, 134)
    axA.set_xlabel("Feature Panel Overlap (%)")
    axA.set_title("A. External Cohort Gene-Coverage QC Audit (Quarantining GSE148725)")
    axA.legend(fontsize=7.2, loc="lower right", framealpha=0.92)

    # Panel B: Per-Cohort Predicted Probability Across All Clean RNA-seq & External Microarray Cohorts
    axB = axes[0, 1]
    pc_clean = pc_df[pc_df["study_id"] != "GSE148725"].sort_values(["platform", "true_arm", "RefCalib_M2_LASSO_meanP"])
    yi_b = np.arange(len(pc_clean))
    axB.barh(yi_b + 0.27, pc_clean["Unanchored_kTSP_meanP"], height=0.18, color="#E34A33", alpha=0.85, label="Unanchored k-TSP")
    axB.barh(yi_b + 0.09, pc_clean["RefCalib_M2_LASSO_meanP"], height=0.18, color="#045A8D", alpha=0.92, label="Ref-Pool M2-LASSO (15/30 Hemo)")
    axB.barh(yi_b - 0.09, pc_clean["PureIntr_M2_Ridge_meanP"], height=0.18, color="#E6AB02", alpha=0.92, label="Pure-Intrinsic M2-Ridge (0/30 Hemo)")
    axB.barh(yi_b - 0.27, pc_clean["Resid7Lin_M2_LASSO_meanP"], height=0.18, color="#1B9E77", alpha=0.88, label="7-Lin Resid M2-LASSO (HC-Fitted)")
    axB.axvline(0.5, ls="--", color="black", lw=1.0, label="Clinical Cutoff (0.50)")
    axB.set_yticks(yi_b)
    axB.set_yticklabels([
        f"{r['study_id']} ({r['true_arm'][:4].upper()}, {COMP_SHORT.get(r['compartment'], r['compartment'])}, n={r['n_samples']})"
        for _, r in pc_clean.iterrows()
    ], fontsize=7.3)
    axB.set_xlim(0.0, 1.08)
    axB.set_xlabel("Mean Predicted Neoplastic Probability")
    axB.set_title("B. Per-Cohort Drift, Reference-Pool Rescue & Compartment Audit")
    axB.legend(fontsize=6.7, loc="lower right", framealpha=0.94)

    # Panel C: Calibration Curves on Clean Full-Transcriptome RNA-seq (n=611)
    axC = axes[1, 0]
    for lbl, yp, col, ls in [
        ("Unanchored k-TSP", np.concatenate(full_rna_ktsp), "#E34A33", "--"),
        ("Unanchored Rank-XGB", np.concatenate(full_rna_rxgb), "#FC8D59", ":"),
        ("Ref-Pool M2-LASSO", np.concatenate(full_rna_m2_lasso), "#045A8D", "-"),
        ("Ref-Pool M2-XGBoost", np.concatenate(full_rna_m2_xgb), "#7570B3", "-"),
        ("Pure-Intrinsic M2-Ridge", np.concatenate(full_rna_intr_ridge), "#D9A300", "-."),
        ("7-Lin Resid M2-LASSO", np.concatenate(full_rna_res_lasso), "#1B9E77", "-."),
    ]:
        fp, mp = calibration_curve(y_full, yp, n_bins=8, strategy="quantile")
        br = brier_score_loss(y_full, yp)
        ece_v = compute_ece(y_full, yp)
        axC.plot(mp, fp, marker="o", lw=1.8, ls=ls, color=col, label=f"{lbl} (Brier={br:.3f}, ECE={ece_v:.3f})")
    axC.plot([0, 1], [0, 1], "k--", lw=0.9, label="Perfect Calibration")
    axC.set_xlabel("Mean Predicted Probability")
    axC.set_ylabel("Observed Neoplastic Fraction")
    axC.set_title("C. Cross-Platform Reliability Curves (Clean RNA-seq n = 611)")
    axC.legend(fontsize=6.6, loc="lower right", framealpha=0.95)

    # Panel D: Comprehensive Metric Comparison + Leak-Free LOO & LOSO HC FPR Callout (Zero Overlap!)
    axD = axes[1, 1]
    pick_d = pd.concat([
        cal_df[(cal_df["Setting"] == "Clean_FullTrans_RNAseq_n611") & (cal_df["Model"].isin([
            "Unanchored k-TSP (12 pairs)", "Unanchored Rank-XGBoost",
            "Ref-Pool Calibrated M2-LASSO", "Ref-Pool Calibrated M2-XGBoost",
            "Pure-Intrinsic M2-Ridge (0/30 Hemogram)",
            "7-Lineage Residualized M2-LASSO (HC-Fitted)",
        ]))],
        cal_df[(cal_df["Setting"] == "Symmetric_ExtPool_log2CPM_n550") & (cal_df["Model"] == "Symmetric LOSO Ext-Pool M2-LASSO")],
    ], ignore_index=True)
    short_map = {
        "Unanchored k-TSP (12 pairs)": "Unanchored k-TSP (n=611)",
        "Unanchored Rank-XGBoost": "Unanchored Rank-XGB (n=611)",
        "Ref-Pool Calibrated M2-LASSO": "Ref-Pool M2-LASSO (n=611)",
        "Ref-Pool Calibrated M2-XGBoost": "Ref-Pool M2-XGB (n=611)",
        "Symmetric LOSO Ext-Pool M2-LASSO": "Symmetric LOSO Pool M2-LASSO (n=550)",
        "Pure-Intrinsic M2-Ridge (0/30 Hemogram)": "Pure-Intrinsic M2-Ridge (n=611)",
        "7-Lineage Residualized M2-LASSO (HC-Fitted)": "7-Lin Resid M2-LASSO (n=611)",
    }
    pick_d["ShortModel"] = pick_d["Model"].map(short_map)
    m_melt = pick_d.melt(
        id_vars="ShortModel",
        value_vars=["AUROC", "Spec_at_0.5", "Sens_at_0.5", "BalAcc_at_0.5"],
        var_name="Metric",
        value_name="Value",
    )
    sns.barplot(data=m_melt, y="ShortModel", x="Value", hue="Metric", palette=["#2B8CBE", "#1B9E77", "#D95F02", "#7570B3"], ax=axD)
    axD.axvline(1.0, ls=":", color="#AAAAAA", lw=0.8)
    axD.set_xlim(0.0, 1.56)
    axD.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axD.set_xlabel("Metric Score (0 to 1)")
    axD.set_ylabel("")
    axD.set_title("D. Discrimination, Cutoff Calibration & Leak-Free RNA-seq HC FPR")
    axD.tick_params(axis="y", labelsize=7.3)
    axD.legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(0.35, -0.14), ncol=4, frameon=True)
    axD.text(
        0.99, 0.50,
        f"Leak-Free RNA-seq HC FPR @ 0.50:\n"
        f"• Unanchored k-TSP:\n  {100*hc_fp_audit['Unanchored_kTSP_HC78_FPR_at_0.5']:.1f}% ({hc_fp_audit['Unanchored_kTSP_HC78_FP_count']}/78)\n"
        f"• LOO In-Study M2-LASSO:\n  {100*hc_fp_audit['LOO_InStudy_M2_LASSO_HC78_FPR_at_0.5']:.1f}% ({hc_fp_audit['LOO_InStudy_M2_LASSO_HC78_FP_count']}/78)\n"
        f"• LOSO Ext-Pool M2-LASSO:\n  {100*hc_fp_audit['LOSO_ExtPool_M2_LASSO_HC55_FPR_at_0.5']:.1f}% ({hc_fp_audit['LOSO_ExtPool_M2_LASSO_HC55_FP_count']}/55)\n"
        f"• LOSO Ext-Pool Pure-Intr:\n  {100*hc_fp_audit['LOSO_ExtPool_PureIntr_LASSO_HC55_FPR_at_0.5']:.1f}% ({hc_fp_audit['LOSO_ExtPool_PureIntr_LASSO_HC55_FP_count']}/55)\n"
        f"• LOSO Ext-Pool 7-Lin Resid:\n  {100*hc_fp_audit['LOSO_ExtPool_Resid7Lin_LASSO_HC55_FPR_at_0.5']:.1f}% ({hc_fp_audit['LOSO_ExtPool_Resid7Lin_LASSO_HC55_FP_count']}/55)",
        transform=axD.transAxes, va="center", ha="right", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.38", fc="#FFFDF0", ec="#888888", lw=0.8),
    )

    plt.tight_layout()
    plt.savefig(REV_DIR / "fig19_crossplatform_drift_and_reference_calibration.png", dpi=300, bbox_inches="tight")
    plt.savefig(REV_DIR / "fig19_crossplatform_drift_and_reference_calibration.pdf", bbox_inches="tight")
    plt.close()
    print("\nSaved P0-hardened Revision 3 outputs and 4-panel fig19 in results/revisions/.", flush=True)


if __name__ == "__main__":
    main()
