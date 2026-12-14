"""
09_subtype_sensitivity_analysis.py
Comprehensive Subgroup & Clinical Sensitivity Analysis + MILE (GSE13159, n=2,096) External Lineage Validation.

Covers 4 rigorous sensitivity axes using strictly leak-free nested LOCO out-of-fold probabilities
(for the 8 HC-anchored discovery cohorts) and strictly zero-retraining frozen Bulk models
(results/ml/frozen_bulk_models.pkl) for all external, MILE, and Track 2 cohorts:

Axis 1: MPN Clinical Phenotype (ET vs PV vs Pre-PMF vs Overt-PMF vs Post-ET/PV MF),
        Driver Genotype & Zygosity (JAK2V617F WT/Het/Hom, CALR Type 1/2, MPL, Triple-Negative TN, TET2),
        and DIPSS Risk / MPN24 / Overall Survival / Leukemic Transformation (GSE300470, n=358).
Axis 2: MILE Multi-Lineage Hematologic Malignancy Specificity (GSE13159, n=2,096 across 18 WHO classes:
        AML inv(16) M4Eo, CML, MDS, other AML, Lymphoid ALL/CLL out-of-lineage specificity, Healthy BM,
        and Bone Marrow vs Peripheral Blood compartment sensitivity).
Axis 3: I-HES / HE_US Grey-Zone Deep Dissection (GSE111789 Patient 1-3 across 0/30/60/120 min prednisone,
        NR3C1 glucocorticoid target dissociation, k-TSP pair decomposition), Purified Reactive Eosinophils
        (GSE65239 with blood eosinophil counts 500-8,050/mm3; GSE243490 E0/E1/E2; GSE128027 IL-3/5/GM-CSF;
        GSE282860 IL-4/13/33; GSE237284 Asthma/COPD; GSE230058 TATE), Clonal TK/Precursor Drivers
        (GSE15811 ZMYM2/BCR-FGFR1/BCR-ABL1; GSE15237 EOL-1 +/- imatinib; GSE56332 GATA1s),
        and L-HES Malignant Progression (GSE12079 premalignant Year 0/+4/+6 -> T-lymphoma).
Axis 4: Reactive Clinical Subtypes, Demographics, Biologic Responders & Parasite Kinetics
        (GSE69683 severity/smoking/sex/race; GSE123750 preschool vs school-age; GSE207751;
         GSE148725 benralizumab ACT/FEV1/GETE/AE responders; GSE334345 mepolizumab;
         GSE313156 Schistosoma W0-W20; GSE137338 helminth pre/post; GSE122737 hookworm eos count;
         GSE325135 EGPA/GPA/MPA/GCA; GSE160369 DRESS).

Outputs:
- results/sensitivity/*.csv & sensitivity_analysis_master_summary.json
- results/sensitivity/fig13_mpn_subtype_driver_and_dipss_sensitivity.png
- results/sensitivity/fig14_mile_hematologic_lineage_specificity.png
- results/sensitivity/fig15_ihes_greyzone_and_reactive_sensitivity.png
"""

from __future__ import annotations

import importlib.util
import json
import pickle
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
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
PROC_T2 = ROOT / "data" / "processed" / "track2_eos_intrinsic"
ML_DIR = ROOT / "results" / "ml"
EDA_DIR = ROOT / "results" / "eda"
SENS_DIR = ROOT / "results" / "sensitivity"
SENS_DIR.mkdir(parents=True, exist_ok=True)

# Import exact Stage 3 helper functions & KTSPClassifier class for unpickling
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("ml_bench", ROOT / "src" / "06_ml_benchmark_and_validation.py")
_ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ml)
KTSPClassifier = _ml.KTSPClassifier
sys.modules["__main__"].KTSPClassifier = KTSPClassifier

infold_select_features = _ml.infold_select_features
compute_study_balanced_weights = _ml.compute_study_balanced_weights
build_models = _ml.build_models
load_cohort = _ml.load_cohort
to_rank_panel = _ml.to_rank_panel
bootstrap_auc_ci = _ml.bootstrap_auc_ci


# ---------------------------------------------------------------------------
# Helpers: HC-Anchored Z, Module Rank Scores, TF Regulons, Log-Rank Survival
# ---------------------------------------------------------------------------
def compute_hca_z_from_expr(expr: pd.DataFrame, hc_mask: np.ndarray, genes: list[str]) -> np.ndarray:
    """Within-study HC-anchored robust Z: (x - median_HC) / (1.4826 * MAD_HC + scale-adaptive eps)."""
    sub = expr.reindex(genes)
    arr = sub.to_numpy(dtype=np.float64)  # genes x samples
    hc_vals = arr[:, hc_mask]
    med = np.nanmedian(hc_vals, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(hc_vals - med), axis=1, keepdims=True)
    sd = np.nanstd(hc_vals, axis=1, keepdims=True)
    # Scale-adaptive floor so [0, 1] PQN arrays (like MILE GSE13159) aren't over-damped vs log2 arrays!
    global_iqr = float(np.nanpercentile(hc_vals, 75) - np.nanpercentile(hc_vals, 25))
    eps = max(1e-4, 0.04 * global_iqr)
    fallback_sd = max(1e-3, 0.10 * global_iqr)
    scale = np.where(mad > 1e-6, 1.4826 * mad, np.where(sd > 1e-6, sd, fallback_sd))
    z = np.clip((arr - med) / (scale + eps), -5.0, 5.0)
    z = np.nan_to_num(z, nan=0.0)
    return z.T  # samples x genes


def score_modules_rank(expr: pd.DataFrame, modules: dict[str, list[str]], extra_sets: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Compute within-sample percentile rank means for Modules A, B, C, Net Neoplastic Index, and optional gene sets."""
    ranks = expr.rank(axis=0, pct=True)
    out = pd.DataFrame(index=expr.columns)
    for k in ("Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"):
        pres = [g for g in modules[k] if g in ranks.index]
        out[k] = ranks.loc[pres].mean(axis=0) if pres else np.nan
    out["Net_Module_Score"] = 0.5 * (out["Module_B_Clonal_TK"] + out["Module_C_BM_Immature"]) - out["Module_A_Reactive"]
    if extra_sets:
        for k, glist in extra_sets.items():
            pres = [g for g in glist if g in ranks.index]
            out[k] = ranks.loc[pres].mean(axis=0) if pres else np.nan
    return out


def score_frozen_platform_free(expr: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Apply frozen platform-free k-TSP, Rank-ElasticNet, and Rank-XGBoost to any log2/normalized expression matrix."""
    rnk_genes = bundle["rnk_panel_genes"]
    ktsp_genes = bundle["ktsp_pool_genes"]
    X_rnk = bundle["sc_rnk_core"].transform(to_rank_panel(expr, rnk_genes))
    X_ktsp = expr.reindex(ktsp_genes).fillna(0.0).T.to_numpy(dtype=np.float64)
    return pd.DataFrame({
        "prob_Frozen_RankENet": bundle["frozen_enet_rnk"].predict_proba(X_rnk)[:, 1],
        "prob_Frozen_RankXGB": bundle["frozen_xgb_rnk"].predict_proba(X_rnk)[:, 1],
        "prob_Frozen_kTSP": bundle["frozen_ktsp_core"].predict_proba(X_ktsp)[:, 1],
    }, index=expr.columns)


def kaplan_meier(time_vals: np.ndarray, event_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_vals)
    t = time_vals[order]
    e = event_vals[order]
    uniq_t = np.unique(t[e == 1])
    surv = 1.0
    xs = [0.0]
    ys = [1.0]
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        deaths = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            surv *= (1.0 - deaths / at_risk)
            xs.extend([ut, ut])
            ys.extend([ys[-1], surv])
    if len(t) > 0:
        xs.append(float(np.max(t)))
        ys.append(ys[-1])
    return np.array(xs), np.array(ys)


def logrank_test_2group(t: np.ndarray, e: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Exact Mantel-Haenszel two-group log-rank test (chi2, p-value)."""
    uniq_t = np.unique(t[e == 1])
    O1 = 0.0
    E1 = 0.0
    V = 0.0
    for ut in uniq_t:
        n1 = float(np.sum((t >= ut) & (g == 1)))
        n0 = float(np.sum((t >= ut) & (g == 0)))
        n = n1 + n0
        d1 = float(np.sum((t == ut) & (e == 1) & (g == 1)))
        d0 = float(np.sum((t == ut) & (e == 1) & (g == 0)))
        d = d1 + d0
        if n <= 1 or d == 0:
            continue
        O1 += d1
        e1 = d * (n1 / n)
        E1 += e1
        V += (n1 * n0 * d * (n - d)) / (n * n * (n - 1.0))
    if V <= 1e-12:
        return 0.0, 1.0
    chi2 = ((O1 - E1) ** 2) / V
    p = float(stats.chi2.sf(chi2, df=1))
    return float(chi2), p


def main() -> None:
    print("=== Comprehensive Subgroup Sensitivity Analysis & MILE Validation ===", flush=True)

    # Load frozen bundle, modules, anchors, and Stage 3 unified discovery matrices
    with open(ML_DIR / "frozen_bulk_models.pkl", "rb") as f:
        bundle = pickle.load(f)
    modules = json.loads((ML_DIR / "functional_modules_ABC.json").read_text(encoding="utf-8"))
    anchors = json.loads((EDA_DIR / "derived_biological_anchors.json").read_text(encoding="utf-8"))

    # Curated glucocorticoid & key TF target sets for I-HES/HE_US dissection
    GR_TARGETS = ["FKBP5", "TSC22D3", "DUSP1", "PER1", "ZBTB16", "NFKBIA", "KLF9", "ERRFI1", "DDIT4", "IRS2"]
    TF_REGULONS = {
        "TF_GATA2": ["GATA2", "HDC", "MS4A2", "KIT", "CPA3", "CLC", "PRG2", "GATA1", "TAL1", "LMO2"],
        "TF_GATA1": ["GATA1", "KLF1", "ALAS2", "HBB", "GYPA", "EPX", "PRG2", "CLC", "ITGA2B", "GP9"],
        "TF_STAT5B": ["STAT5B", "CISH", "SOCS2", "PIM1", "BCL2L1", "MYC", "CCND2", "OSM", "IL2RA", "ID1"],
        "TF_STAT6": ["STAT6", "CCL26", "POSTN", "ALOX15", "IL4R", "SOCS1", "GATA3", "CD23", "FCER2", "CISH"],
        "TF_NFKB1": ["NFKB1", "NFKBIA", "TNFAIP3", "IL1B", "CXCL8", "CCL3", "CCL4", "PTGS2", "ICAM1", "BCL2A1"],
        "TF_NR3C1_GR": GR_TARGETS,
    }
    EXTRA_SETS = {
        "Core_Eos_Lineage": anchors["Core_Eos_Lineage"],
        "BM_StageI_II_Imm": anchors.get("BM_Immature_StageI_II_50", anchors["HSPC_Immature_Myeloid"]),
        "BM_StageIV_Mat": anchors.get("BM_Mature_StageIV_50", anchors["Core_Eos_Lineage"]),
        **TF_REGULONS,
    }

    npz = np.load(PROC_T1 / "unified_hc_discovery_matrices.npz", allow_pickle=True)
    genes = [str(g) for g in npz["genes"].tolist()]
    X_raw = np.nan_to_num(npz["X_raw"].astype(np.float64), nan=0.0)
    X_hca = np.nan_to_num(npz["X_hca"].astype(np.float64), nan=0.0)
    M_all = pd.read_csv(PROC_T1 / "unified_hc_discovery_meta.csv")
    M_all["is_hc"] = M_all["is_hc"].astype(bool)

    hc_mask = M_all["is_hc"].to_numpy(dtype=bool)
    dis_mask = ~hc_mask
    y_dis = (M_all.loc[dis_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_dis = M_all.loc[dis_mask, "study_id"].to_numpy()
    studies_hc = M_all.loc[hc_mask, "study_id"].to_numpy()
    plat_hc = M_all.loc[hc_mask, "platform_type"].to_numpy()
    unique_studies = sorted(np.unique(studies_dis))

    # Recompute exact deterministic strict leak-free Nested LOCO OOF probabilities for M2 LASSO, M2 ElasticNet, M2 XGBoost, and k-TSP
    factories = build_models()
    oof_probs: dict[str, np.ndarray] = {}
    hc_oof_probs: dict[str, np.ndarray] = {}
    for mname in ("LASSO", "ElasticNet", "XGBoost"):
        dp = np.full(len(y_dis), np.nan)
        hp = np.full(int(hc_mask.sum()), np.nan)
        for st in unique_studies:
            tr = studies_dis != st
            te = studies_dis == st
            te_h = studies_hc == st
            sel = infold_select_features(X_hca[dis_mask][tr], y_dis[tr], studies_dis[tr], top_k=30)
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_hca[dis_mask][tr][:, sel])
            Xte = sc.transform(X_hca[dis_mask][te][:, sel])
            w_tr = compute_study_balanced_weights(y_dis[tr], studies_dis[tr])
            clf = factories[mname]()
            clf.fit(Xtr, y_dis[tr], sample_weight=w_tr)
            dp[te] = clf.predict_proba(Xte)[:, 1]
            if te_h.any():
                hp[te_h] = clf.predict_proba(sc.transform(X_hca[hc_mask][te_h][:, sel]))[:, 1]
        oof_probs[mname] = dp
        hc_oof_probs[mname] = hp

    # Also LOCO OOF k-TSP
    ktsp_dp = np.full(len(y_dis), np.nan)
    ktsp_hp = np.full(int(hc_mask.sum()), np.nan)
    for st in unique_studies:
        tr = studies_dis != st
        te = studies_dis == st
        te_h = studies_hc == st
        tr_h = studies_hc != st
        sel = infold_select_features(X_hca[dis_mask][tr], y_dis[tr], studies_dis[tr], top_k=80)
        w_tr = compute_study_balanced_weights(y_dis[tr], studies_dis[tr])
        kt = KTSPClassifier(k_pairs=12, max_pool=80).fit(
            X_raw[dis_mask][tr][:, sel], y_dis[tr], sample_weight=w_tr,
            X_hc_ref=X_raw[hc_mask][tr_h][:, sel], hc_plat_ref=plat_hc[tr_h], max_hc_plat_drift=0.16,
        )
        ktsp_dp[te] = kt.predict_proba(X_raw[dis_mask][te][:, sel])[:, 1]
        if te_h.any():
            ktsp_hp[te_h] = kt.predict_proba(X_raw[hc_mask][te_h][:, sel])[:, 1]
    oof_probs["kTSP"] = ktsp_dp
    hc_oof_probs["kTSP"] = ktsp_hp

    # Attach OOF predictions back to M_all (aligned for both disease & matched HC!)
    M_oof = M_all.copy()
    for mname in ("LASSO", "ElasticNet", "XGBoost", "kTSP"):
        col = np.full(len(M_oof), np.nan)
        col[dis_mask] = oof_probs[mname]
        col[hc_mask] = hc_oof_probs[mname]
        M_oof[f"oof_{mname}"] = col

    master_summary: dict[str, Any] = {}

    # =========================================================================
    # AXIS 1: MPN Clinical Phenotype, Driver Genotype, Zygosity & DIPSS/OS
    # =========================================================================
    print("\n--- Axis 1: MPN Subtype, Driver Mutation, Zygosity & Prognosis Sensitivity ---", flush=True)
    mpn_rows = []

    # 1A. Discovery HC-Anchored MPN Cohorts (Strict Nested LOCO OOF M2-LASSO, M2-ElasticNet, M2-XGBoost)
    reac_oof_lasso = M_oof.loc[dis_mask & (M_oof["arm"] == "reactive"), "oof_LASSO"].to_numpy()
    reac_oof_enet = M_oof.loc[dis_mask & (M_oof["arm"] == "reactive"), "oof_ElasticNet"].to_numpy()
    reac_oof_xgb = M_oof.loc[dis_mask & (M_oof["arm"] == "reactive"), "oof_XGBoost"].to_numpy()

    # Load full metadata for GSE26049, GSE61629, GSE54644 to get exact subtypes & genotypes
    mpn_disc_detail = []
    for gse in ("GSE26049", "GSE61629", "GSE54644"):
        m_full = pd.read_csv(PROC_T1 / f"{gse}_meta.csv")
        m_full["sample_id"] = m_full["sample_id"].astype(str)
        sub_oof = M_oof[M_oof["study_id"] == gse][["sample_id", "is_hc", "oof_LASSO", "oof_ElasticNet", "oof_XGBoost", "oof_kTSP"]].copy()
        sub_oof["sample_id"] = sub_oof["sample_id"].astype(str)
        merged = m_full.merge(sub_oof, on=["sample_id", "is_hc"], how="inner")
        # Standardize MPN phenotype label
        def std_mpn_dx(r: pd.Series) -> str:
            if r["is_hc"]:
                return "Matched_HC"
            s = str(r.get("subtype", "")).upper()
            if "PMF" in s or s == "MF":
                return "PMF_MF"
            if "PV" in s:
                return "PV"
            if "ET" in s:
                return "ET"
            return s
        merged["mpn_dx"] = merged.apply(std_mpn_dx, axis=1)
        mpn_disc_detail.append(merged)

        # Evaluate per-cohort phenotype sensitivity
        hc_l = merged.loc[merged["is_hc"], "oof_LASSO"].to_numpy()
        for dx, gdf in merged.groupby("mpn_dx"):
            if dx == "Matched_HC":
                mpn_rows.append({
                    "cohort": gse, "validation_mode": "Strict_Nested_LOCO_M2", "stratification": "Clinical_Subtype",
                    "subgroup": "Matched_HC", "n": len(gdf),
                    "mean_P_LASSO_or_kTSP": round(float(gdf["oof_LASSO"].mean()), 4),
                    "mean_P_ENet": round(float(gdf["oof_ElasticNet"].mean()), 4),
                    "mean_P_XGB": round(float(gdf["oof_XGBoost"].mean()), 4),
                    "sensitivity_at_0.5": round(float((gdf["oof_LASSO"] >= 0.5).mean()), 4),
                    "AUROC_vs_Reactive_LOCO": np.nan,
                    "AUROC_vs_MatchedHC": np.nan,
                })
                continue
            vals_l = gdf["oof_LASSO"].to_numpy()
            vals_e = gdf["oof_ElasticNet"].to_numpy()
            auc_reac = roc_auc_score(np.concatenate([np.zeros(len(reac_oof_lasso)), np.ones(len(vals_l))]), np.concatenate([reac_oof_lasso, vals_l]))
            auc_hc = roc_auc_score(np.concatenate([np.zeros(len(hc_l)), np.ones(len(vals_l))]), np.concatenate([hc_l, vals_l])) if len(hc_l) >= 3 else np.nan
            mpn_rows.append({
                "cohort": gse, "validation_mode": "Strict_Nested_LOCO_M2", "stratification": "Clinical_Subtype",
                "subgroup": dx, "n": len(gdf),
                "mean_P_LASSO_or_kTSP": round(float(vals_l.mean()), 4),
                "mean_P_ENet": round(float(vals_e.mean()), 4),
                "mean_P_XGB": round(float(gdf["oof_XGBoost"].mean()), 4),
                "sensitivity_at_0.5": round(float((vals_l >= 0.5).mean()), 4),
                "AUROC_vs_Reactive_LOCO": round(float(auc_reac), 4),
                "AUROC_vs_MatchedHC": round(float(auc_hc), 4) if np.isfinite(auc_hc) else np.nan,
            })

    mpn_disc_df = pd.concat(mpn_disc_detail, ignore_index=True)

    # Pooled MPN phenotype sensitivity across GSE26049 + GSE61629 + GSE54644
    hc_pool_l = mpn_disc_df.loc[mpn_disc_df["mpn_dx"] == "Matched_HC", "oof_LASSO"].to_numpy()
    for dx in ("ET", "PV", "PMF_MF"):
        gdf = mpn_disc_df[mpn_disc_df["mpn_dx"] == dx]
        vl = gdf["oof_LASSO"].to_numpy()
        ve = gdf["oof_ElasticNet"].to_numpy()
        auc_r = roc_auc_score(np.concatenate([np.zeros(len(reac_oof_lasso)), np.ones(len(vl))]), np.concatenate([reac_oof_lasso, vl]))
        auc_h = roc_auc_score(np.concatenate([np.zeros(len(hc_pool_l)), np.ones(len(vl))]), np.concatenate([hc_pool_l, vl]))
        mpn_rows.append({
            "cohort": "POOLED_HC_MPN(3)", "validation_mode": "Strict_Nested_LOCO_M2", "stratification": "Clinical_Subtype",
            "subgroup": dx, "n": len(gdf),
            "mean_P_LASSO_or_kTSP": round(float(vl.mean()), 4),
            "mean_P_ENet": round(float(ve.mean()), 4),
            "mean_P_XGB": round(float(gdf["oof_XGBoost"].mean()), 4),
            "sensitivity_at_0.5": round(float((vl >= 0.5).mean()), 4),
            "AUROC_vs_Reactive_LOCO": round(float(auc_r), 4),
            "AUROC_vs_MatchedHC": round(float(auc_h), 4),
        })

    # 1B. GSE54644 JAK2V617F Quantitative Zygosity & CALR / TET2 / MPL Driver Spectrum!
    m54 = mpn_disc_detail[2].copy()
    def parse_54644_geno(r: pd.Series) -> str:
        if r["is_hc"]:
            return "Normal_Gran"
        j = str(r.get("char_jak2_v617f_quantitative_genotyping", "na")).lower()
        c = str(r.get("char_calr_status", "na")).lower()
        m = str(r.get("char_mpl_w515k_l_status", "na")).lower()
        if "homozygous" in j:
            return "JAK2V617F_Homozygous"
        if "heterozygous" in j:
            return "JAK2V617F_Heterozygous"
        if c == "mut":
            return "CALR_Mutant"
        if m == "mut":
            return "MPL_W515_Mutant"
        if "wt" in j:
            return "Triple_Negative_or_JAK2WT"
        return "Genotype_NA"

    m54["driver_group"] = m54.apply(parse_54644_geno, axis=1)
    hc54_l = m54.loc[m54["is_hc"], "oof_LASSO"].to_numpy()
    for dg in ["Normal_Gran", "CALR_Mutant", "Triple_Negative_or_JAK2WT", "JAK2V617F_Heterozygous", "JAK2V617F_Homozygous", "MPL_W515_Mutant"]:
        gdf = m54[m54["driver_group"] == dg]
        if gdf.empty:
            continue
        vl = gdf["oof_LASSO"].to_numpy()
        auc_r = np.nan if dg == "Normal_Gran" else roc_auc_score(np.concatenate([np.zeros(len(reac_oof_lasso)), np.ones(len(vl))]), np.concatenate([reac_oof_lasso, vl]))
        auc_h = np.nan if dg == "Normal_Gran" else roc_auc_score(np.concatenate([np.zeros(len(hc54_l)), np.ones(len(vl))]), np.concatenate([hc54_l, vl]))
        mpn_rows.append({
            "cohort": "GSE54644", "validation_mode": "Strict_Nested_LOCO_M2", "stratification": "Driver_Zygosity",
            "subgroup": dg, "n": len(gdf),
            "mean_P_LASSO_or_kTSP": round(float(vl.mean()), 4),
            "mean_P_ENet": round(float(gdf["oof_ElasticNet"].mean()), 4),
            "mean_P_XGB": round(float(gdf["oof_XGBoost"].mean()), 4),
            "sensitivity_at_0.5": round(float((vl >= 0.5).mean()), 4),
            "AUROC_vs_Reactive_LOCO": round(float(auc_r), 4) if np.isfinite(auc_r) else np.nan,
            "AUROC_vs_MatchedHC": round(float(auc_h), 4) if np.isfinite(auc_h) else np.nan,
        })
    # Also TET2 mutant vs WT in GSE54644
    for tstat in ("MUT", "WT"):
        gdf = m54[(~m54["is_hc"]) & (m54["char_tet2_status"].astype(str) == tstat)]
        if len(gdf) >= 3:
            vl = gdf["oof_LASSO"].to_numpy()
            auc_r = roc_auc_score(np.concatenate([np.zeros(len(reac_oof_lasso)), np.ones(len(vl))]), np.concatenate([reac_oof_lasso, vl]))
            mpn_rows.append({
                "cohort": "GSE54644", "validation_mode": "Strict_Nested_LOCO_M2", "stratification": "TET2_CoMutation",
                "subgroup": f"TET2_{tstat}", "n": len(gdf),
                "mean_P_LASSO_or_kTSP": round(float(vl.mean()), 4),
                "mean_P_ENet": round(float(gdf["oof_ElasticNet"].mean()), 4),
                "mean_P_XGB": round(float(gdf["oof_XGBoost"].mean()), 4),
                "sensitivity_at_0.5": round(float((vl >= 0.5).mean()), 4),
                "AUROC_vs_Reactive_LOCO": round(float(auc_r), 4),
                "AUROC_vs_MatchedHC": round(float(roc_auc_score(np.concatenate([np.zeros(len(hc54_l)), np.ones(len(vl))]), np.concatenate([hc54_l, vl]))), 4),
            })

    # Spearman trend across JAK2 allele burden (Normal=0 -> WT/CALR=1 -> Het=2 -> Hom=3)
    zyg_map = {"Normal_Gran": 0, "CALR_Mutant": 1, "Triple_Negative_or_JAK2WT": 1, "JAK2V617F_Heterozygous": 2, "JAK2V617F_Homozygous": 3}
    m54_z = m54[m54["driver_group"].isin(zyg_map.keys())].copy()
    m54_z["zyg_ord"] = m54_z["driver_group"].map(zyg_map)
    rho_zyg, p_zyg = stats.spearmanr(m54_z["zyg_ord"], m54_z["oof_LASSO"])
    # Also JAK2-only dose response among MPN (WT -> Het -> Hom)
    m54_mpn_j = m54[(~m54["is_hc"]) & (m54["driver_group"].isin(["CALR_Mutant", "Triple_Negative_or_JAK2WT", "JAK2V617F_Heterozygous", "JAK2V617F_Homozygous"]))].copy()
    m54_mpn_j["j_dose"] = m54_mpn_j["driver_group"].map({"CALR_Mutant": 0, "Triple_Negative_or_JAK2WT": 0, "JAK2V617F_Heterozygous": 1, "JAK2V617F_Homozygous": 2})
    rho_jdose, p_jdose = stats.spearmanr(m54_mpn_j["j_dose"], m54_mpn_j["oof_LASSO"])
    master_summary["gse54644_jak2_zygosity_trend"] = {
        "spearman_rho_incl_normal": round(float(rho_zyg), 4), "p_incl_normal": float(p_zyg),
        "spearman_rho_within_mpn_0_1_2": round(float(rho_jdose), 4), "p_within_mpn": float(p_jdose),
    }

    # 1C. External Non-HC MF Cohorts: GSE159514 (n=114 Microarray) & GSE300470 (n=358 RNA-seq) — Frozen Platform-Free Models!
    e159, m159 = load_cohort(PROC_T1, "GSE159514")
    p159 = score_frozen_platform_free(e159, bundle)
    mod159 = score_modules_rank(e159, modules, EXTRA_SETS)
    df159 = pd.concat([m159.reset_index(drop=True), p159.reset_index(drop=True), mod159.reset_index(drop=True)], axis=1)

    e300, m300 = load_cohort(PROC_T1, "GSE300470")
    p300 = score_frozen_platform_free(e300, bundle)
    mod300 = score_modules_rank(e300, modules, EXTRA_SETS)
    df300 = pd.concat([m300.reset_index(drop=True), p300.reset_index(drop=True), mod300.reset_index(drop=True)], axis=1)

    # Also get External Reactive benchmarks for AUROC computation (GSE123750 Microarray n=216, GSE148725+GSE334345+GSE207751 RNA-seq active)
    e123, m123 = load_cohort(PROC_T1, "GSE123750")
    p123 = score_frozen_platform_free(e123, bundle)
    reac_arr_ktsp = p123["prob_Frozen_kTSP"].to_numpy()

    reac_rna_ktsp_list = []
    for rgse, rcond in [("GSE207751", "reactive"), ("GSE148725", "reactive_pre_benralizumab"), ("GSE334345", "reactive_pre_mepolizumab"), ("GSE313156", "reactive"), ("GSE137338", "reactive")]:
        er, mr = load_cohort(PROC_T1, rgse)
        sub_r = mr[mr["group_std"] == rcond]
        if not sub_r.empty:
            pr = score_frozen_platform_free(er[sub_r["sample_id"].tolist()], bundle)
            reac_rna_ktsp_list.append(pr["prob_Frozen_kTSP"].to_numpy())
    reac_rna_ktsp = np.concatenate(reac_rna_ktsp_list)

    # GSE159514 disease stage & driver mutation breakdown
    for strat_col, strat_name in [("char_disease", "Clinical_Stage"), ("char_driver_mutation", "Driver_Genotype")]:
        for val, gdf in df159.groupby(strat_col):
            if len(gdf) < 3:
                continue
            vk = gdf["prob_Frozen_kTSP"].to_numpy()
            auc_ext = roc_auc_score(np.concatenate([np.zeros(len(reac_arr_ktsp)), np.ones(len(vk))]), np.concatenate([reac_arr_ktsp, vk]))
            mpn_rows.append({
                "cohort": "GSE159514", "validation_mode": "Frozen_Blind_External_kTSP", "stratification": strat_name,
                "subgroup": str(val), "n": len(gdf),
                "mean_P_LASSO_or_kTSP": round(float(vk.mean()), 4),
                "mean_P_ENet": round(float(gdf["prob_Frozen_RankENet"].mean()), 4),
                "mean_P_XGB": round(float(gdf["prob_Frozen_RankXGB"].mean()), 4),
                "sensitivity_at_0.5": round(float((vk >= 0.5).mean()), 4),
                "AUROC_vs_Reactive_LOCO": round(float(auc_ext), 4),
                "AUROC_vs_MatchedHC": np.nan,
            })

    # GSE300470 driver mutation classification (JAK2, CALR, MPL, Triple-Negative TN)
    def parse_300_driver(r: pd.Series) -> str:
        j, c, m = str(r.get("char_jak2v617f", "")), str(r.get("char_calr", "")), str(r.get("char_mpl", ""))
        if j == "Positive":
            return "JAK2V617F"
        if c == "Positive":
            return "CALR"
        if m == "Positive":
            return "MPL"
        if j == "Negative" and c == "Negative" and m == "Negative":
            return "Triple_Negative_TN"
        return "Not_Tested"

    df300["driver_group"] = df300.apply(parse_300_driver, axis=1)
    for strat_col, strat_name in [("char_diagnosis", "Clinical_Stage"), ("driver_group", "Driver_Genotype"), ("char_dipss_category", "DIPSS_Risk")]:
        for val, gdf in df300.groupby(strat_col):
            if len(gdf) < 5:
                continue
            vk = gdf["prob_Frozen_kTSP"].to_numpy()
            auc_ext = roc_auc_score(np.concatenate([np.zeros(len(reac_rna_ktsp)), np.ones(len(vk))]), np.concatenate([reac_rna_ktsp, vk]))
            mpn_rows.append({
                "cohort": "GSE300470", "validation_mode": "Frozen_Blind_External_kTSP", "stratification": strat_name,
                "subgroup": str(val), "n": len(gdf),
                "mean_P_LASSO_or_kTSP": round(float(vk.mean()), 4),
                "mean_P_ENet": round(float(gdf["prob_Frozen_RankENet"].mean()), 4),
                "mean_P_XGB": round(float(gdf["prob_Frozen_RankXGB"].mean()), 4),
                "sensitivity_at_0.5": round(float((vk >= 0.5).mean()), 4),
                "AUROC_vs_Reactive_LOCO": round(float(auc_ext), 4),
                "AUROC_vs_MatchedHC": np.nan,
            })

    mpn_sens_df = pd.DataFrame(mpn_rows)
    mpn_sens_df.to_csv(SENS_DIR / "mpn_subtype_and_genotype_sensitivity.csv", index=False)
    print(mpn_sens_df.to_string(index=False), flush=True)

    # 1D. GSE300470 Prognostic / DIPSS / MPN24 / Survival & Transformation Analysis!
    dipss_ord = {"Low": 0, "Intermediate-1": 1, "Intermediate-2": 2, "High": 3}
    df300["dipss_num"] = df300["char_dipss_category"].map(dipss_ord)
    df300["mpn24_num"] = pd.to_numeric(df300["char_mpn24_score"], errors="coerce")
    df300["os_event"] = (df300["char_os_status_at_last_follow_up"] == "Dead").astype(int)
    df300["os_days"] = pd.to_numeric(df300["char_os_time_at_last_follow_up__days"], errors="coerce")
    df300["transformed_aml"] = pd.to_numeric(df300["char_transform_time__days"], errors="coerce").notna().astype(int)

    prog_rows = []
    for score_col in ["prob_Frozen_kTSP", "prob_Frozen_RankENet", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature", "Net_Module_Score", "BM_StageI_II_Imm"]:
        valid_d = df300[["dipss_num", score_col]].dropna()
        rho_d, p_d = stats.spearmanr(valid_d["dipss_num"], valid_d[score_col])
        valid_m = df300[["mpn24_num", score_col]].dropna()
        rho_m, p_m = stats.spearmanr(valid_m["mpn24_num"], valid_m[score_col])

        # Survival split at median
        valid_s = df300[["os_days", "os_event", score_col]].dropna()
        med_cut = float(valid_s[score_col].median())
        hi = (valid_s[score_col] >= med_cut).astype(int).to_numpy()
        chi2_os, p_os = logrank_test_2group(valid_s["os_days"].to_numpy(), valid_s["os_event"].to_numpy(), hi)
        # AML transformation Mann-Whitney
        tr1 = df300.loc[df300["transformed_aml"] == 1, score_col].dropna()
        tr0 = df300.loc[df300["transformed_aml"] == 0, score_col].dropna()
        _, p_tr = stats.mannwhitneyu(tr1, tr0)
        prog_rows.append({
            "signature": score_col,
            "DIPSS_spearman_rho": round(float(rho_d), 4),
            "DIPSS_p": float(p_d),
            "MPN24_spearman_rho": round(float(rho_m), 4),
            "MPN24_p": float(p_m),
            "OS_median_split_logrank_chi2": round(float(chi2_os), 3),
            "OS_logrank_p": float(p_os),
            "Mean_Transformed_AML": round(float(tr1.mean()), 4),
            "Mean_NonTransformed": round(float(tr0.mean()), 4),
            "Transform_MW_p": float(p_tr),
        })
    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(SENS_DIR / "gse300470_dipss_survival_sensitivity.csv", index=False)
    print("\n=== GSE300470 (n=358 MF) DIPSS, MPN24, Survival & AML Transformation Sensitivity ===", flush=True)
    print(prog_df.to_string(index=False), flush=True)
    master_summary["gse300470_prognostic"] = prog_df.to_dict(orient="records")

    # =========================================================================
    # AXIS 2: MILE (GSE13159, n=2,096) 18-Class Lineage Specificity Validation
    # =========================================================================
    print("\n--- Axis 2: MILE (GSE13159, n=2,096) 18-Class Hematologic Specificity Validation ---", flush=True)
    mile_loaded = load_cohort(PROC_T1, "GSE13159")
    mile_df_summary = pd.DataFrame()
    mile_sample_df = pd.DataFrame()
    if mile_loaded is not None:
        e131, m131 = mile_loaded
        core_panel = bundle["core_panel"]
        hc_m131 = m131["is_hc"].astype(bool).to_numpy()
        # 1) Frozen M2 HC-Anchored Models (anchored strictly to MILE's own n=74 Healthy/Non-leukemia BM controls!)
        X131_hca = compute_hca_z_from_expr(e131, hc_m131, core_panel)
        X131_hca_sc = bundle["sc_hca_core"].transform(X131_hca)
        p131_m2_enet = bundle["frozen_enet_hca"].predict_proba(X131_hca_sc)[:, 1]
        p131_m2_xgb = bundle["frozen_xgb_hca"].predict_proba(X131_hca_sc)[:, 1]
        # 2) Frozen Platform-Free Models (k-TSP + Rank-ENet + Rank-XGB)
        p131_pf = score_frozen_platform_free(e131, bundle)
        mod131 = score_modules_rank(e131, modules, EXTRA_SETS)

        mile_sample_df = pd.concat([
            m131[["sample_id", "is_hc", "group_std", "subtype", "char_sample_type"]].reset_index(drop=True),
            pd.DataFrame({"prob_M2_ENet": p131_m2_enet, "prob_M2_XGB": p131_m2_xgb}),
            p131_pf.reset_index(drop=True),
            mod131.reset_index(drop=True),
        ], axis=1)

        def assign_mile_lineage(s: str) -> str:
            sl = s.lower()
            if "non-leukemia" in sl or "healthy" in sl:
                return "Healthy_BM"
            if "inv(16)" in sl or "t(16;16)" in sl:
                return "AML_M4Eo_inv16"
            if sl == "cml":
                return "CML"
            if sl == "mds":
                return "MDS"
            if "aml" in sl:
                return "AML_Other"
            if "cll" in sl:
                return "Lymphoid_CLL"
            if "all" in sl:
                return "Lymphoid_ALL"
            return "Other"

        mile_sample_df["lineage_group"] = mile_sample_df["subtype"].map(assign_mile_lineage)
        hc_sub = mile_sample_df[mile_sample_df["lineage_group"] == "Healthy_BM"]

        mile_rows = []
        for sub_name, gdf in mile_sample_df.groupby("subtype"):
            lin = gdf["lineage_group"].iloc[0]
            if lin == "Healthy_BM":
                auc_m2e = auc_m2x = auc_kt = auc_net = np.nan
            else:
                yt = np.concatenate([np.zeros(len(hc_sub)), np.ones(len(gdf))])
                auc_m2e = roc_auc_score(yt, np.concatenate([hc_sub["prob_M2_ENet"], gdf["prob_M2_ENet"]]))
                auc_m2x = roc_auc_score(yt, np.concatenate([hc_sub["prob_M2_XGB"], gdf["prob_M2_XGB"]]))
                auc_kt = roc_auc_score(yt, np.concatenate([hc_sub["prob_Frozen_kTSP"], gdf["prob_Frozen_kTSP"]]))
                auc_net = roc_auc_score(yt, np.concatenate([hc_sub["Net_Module_Score"], gdf["Net_Module_Score"]]))
            mile_rows.append({
                "who_class": sub_name,
                "lineage_group": lin,
                "n": len(gdf),
                "n_bm": int((gdf["char_sample_type"] == "bone marrow").sum()),
                "n_pb": int((gdf["char_sample_type"] == "peripheral blood").sum()),
                "mean_M2_ENet": round(float(gdf["prob_M2_ENet"].mean()), 4),
                "mean_M2_XGB": round(float(gdf["prob_M2_XGB"].mean()), 4),
                "mean_kTSP": round(float(gdf["prob_Frozen_kTSP"].mean()), 4),
                "mean_Module_A": round(float(gdf["Module_A_Reactive"].mean()), 4),
                "mean_Module_B": round(float(gdf["Module_B_Clonal_TK"].mean()), 4),
                "mean_Module_C": round(float(gdf["Module_C_BM_Immature"].mean()), 4),
                "mean_Net_Module": round(float(gdf["Net_Module_Score"].mean()), 4),
                "AUROC_vs_HealthyBM_M2ENet": round(float(auc_m2e), 4) if np.isfinite(auc_m2e) else np.nan,
                "AUROC_vs_HealthyBM_M2XGB": round(float(auc_m2x), 4) if np.isfinite(auc_m2x) else np.nan,
                "AUROC_vs_HealthyBM_kTSP": round(float(auc_kt), 4) if np.isfinite(auc_kt) else np.nan,
                "AUROC_vs_HealthyBM_NetMod": round(float(auc_net), 4) if np.isfinite(auc_net) else np.nan,
            })
        mile_df_summary = pd.DataFrame(mile_rows).sort_values("mean_M2_ENet", ascending=False)
        mile_df_summary.to_csv(SENS_DIR / "mile_gse13159_18class_specificity.csv", index=False)
        print(mile_df_summary[["who_class", "lineage_group", "n", "mean_M2_ENet", "mean_M2_XGB", "mean_kTSP", "mean_Net_Module", "AUROC_vs_HealthyBM_M2ENet", "AUROC_vs_HealthyBM_kTSP"]].to_string(index=False), flush=True)

        # Headline MILE AUROCs: Myeloid vs Healthy BM, AML-M4Eo vs Healthy BM, CML vs Healthy BM, Myeloid vs Lymphoid (ALL/CLL), and Myeloid vs Reactive External (GSE123750)!
        myeloid_df = mile_sample_df[mile_sample_df["lineage_group"].isin(["AML_M4Eo_inv16", "CML", "MDS", "AML_Other"])]
        lymph_df = mile_sample_df[mile_sample_df["lineage_group"].isin(["Lymphoid_ALL", "Lymphoid_CLL"])]
        m4eo_df = mile_sample_df[mile_sample_df["lineage_group"] == "AML_M4Eo_inv16"]
        cml_df = mile_sample_df[mile_sample_df["lineage_group"] == "CML"]
        mds_df = mile_sample_df[mile_sample_df["lineage_group"] == "MDS"]

        def pair_auc(pos: pd.DataFrame, neg: pd.DataFrame, col: str) -> float:
            return round(float(roc_auc_score(np.concatenate([np.zeros(len(neg)), np.ones(len(pos))]), np.concatenate([neg[col], pos[col]]))), 4)

        mile_metrics = {
            "n_total": int(len(mile_sample_df)),
            "n_myeloid": int(len(myeloid_df)),
            "n_lymphoid": int(len(lymph_df)),
            "n_healthy_bm": int(len(hc_sub)),
            "AML_M4Eo_vs_HealthyBM": {c: pair_auc(m4eo_df, hc_sub, c) for c in ["prob_M2_ENet", "prob_M2_XGB", "prob_Frozen_kTSP", "Net_Module_Score"]},
            "CML_vs_HealthyBM": {c: pair_auc(cml_df, hc_sub, c) for c in ["prob_M2_ENet", "prob_M2_XGB", "prob_Frozen_kTSP", "Net_Module_Score"]},
            "MDS_vs_HealthyBM": {c: pair_auc(mds_df, hc_sub, c) for c in ["prob_M2_ENet", "prob_M2_XGB", "prob_Frozen_kTSP", "Net_Module_Score"]},
            "All_Myeloid_vs_HealthyBM": {c: pair_auc(myeloid_df, hc_sub, c) for c in ["prob_M2_ENet", "prob_M2_XGB", "prob_Frozen_kTSP", "Net_Module_Score"]},
            "Myeloid_vs_Lymphoid_LineageSpecificity": {c: pair_auc(myeloid_df, lymph_df, c) for c in ["prob_M2_ENet", "prob_M2_XGB", "prob_Frozen_kTSP", "Net_Module_Score"]},
            "AML_M4Eo_vs_ExternalReactiveArray_kTSP": round(float(roc_auc_score(np.concatenate([np.zeros(len(reac_arr_ktsp)), np.ones(len(m4eo_df))]), np.concatenate([reac_arr_ktsp, m4eo_df["prob_Frozen_kTSP"]]))), 4),
            "CML_vs_ExternalReactiveArray_kTSP": round(float(roc_auc_score(np.concatenate([np.zeros(len(reac_arr_ktsp)), np.ones(len(cml_df))]), np.concatenate([reac_arr_ktsp, cml_df["prob_Frozen_kTSP"]]))), 4),
        }
        # BM vs PB sensitivity within myeloid neoplasms
        mye_bm = myeloid_df[myeloid_df["char_sample_type"] == "bone marrow"]
        mye_pb = myeloid_df[myeloid_df["char_sample_type"] == "peripheral blood"]
        mile_metrics["Myeloid_BM_vs_PB"] = {
            "n_bm": int(len(mye_bm)), "n_pb": int(len(mye_pb)),
            "BM_mean_M2_ENet": round(float(mye_bm["prob_M2_ENet"].mean()), 4),
            "PB_mean_M2_ENet": round(float(mye_pb["prob_M2_ENet"].mean()), 4),
            "BM_mean_kTSP": round(float(mye_bm["prob_Frozen_kTSP"].mean()), 4),
            "PB_mean_kTSP": round(float(mye_pb["prob_Frozen_kTSP"].mean()), 4),
        }
        master_summary["mile_gse13159_validation"] = mile_metrics
        print("\n=== MILE Headline Metrics ===", json.dumps(mile_metrics, indent=2), flush=True)

    # =========================================================================
    # AXIS 3: I-HES / HE_US Deep Dissection & Track 2 Purified Eosinophil / Clonal Drivers
    # =========================================================================
    print("\n--- Axis 3: I-HES (GSE111789) & Track 2 Purified Eos / Clonal TK / L-HES Sensitivity ---", flush=True)
    # Load BM Stage I-IV reference profile for maturation scoring
    e229, m229 = load_cohort(PROC_T2, "GSE229822")
    st_means = {}
    for st_i, st_lbl in enumerate(["Stage_I", "Stage_II", "Stage_III", "Stage_IV"], start=1):
        cols = m229.loc[m229["group_std"] == st_lbl, "sample_id"].tolist()
        st_means[st_i] = e229[cols].mean(axis=1)
    st_mat_df = pd.DataFrame(st_means)
    # Top 300 stage-variable genes in GSE229822
    st_var_genes = st_mat_df.std(axis=1).nlargest(300).index.tolist()
    st_ref_norm = st_mat_df.loc[st_var_genes].apply(lambda col: (col - col.mean()) / (col.std() + 1e-6), axis=0)

    def project_bm_stage(expr_df: pd.DataFrame) -> np.ndarray:
        common = [g for g in st_var_genes if g in expr_df.index]
        if len(common) < 50:
            return np.full(expr_df.shape[1], np.nan)
        ref = st_ref_norm.loc[common].to_numpy(dtype=np.float64)  # G x 4
        X = expr_df.loc[common].to_numpy(dtype=np.float64)
        Xz = (X - np.nanmean(X, axis=0, keepdims=True)) / (np.nanstd(X, axis=0, keepdims=True) + 1e-6)
        Xz = np.nan_to_num(Xz, nan=0.0)
        corrs = (Xz.T @ ref) / len(common)  # N x 4
        # Softmax temperature weighting to yield continuous maturation index in [1.0, 4.0]
        w = np.exp((corrs - np.max(corrs, axis=1, keepdims=True)) * 6.0)
        w = w / np.sum(w, axis=1, keepdims=True)
        return w @ np.array([1.0, 2.0, 3.0, 4.0])

    # 3A. GSE111789 Patient-Level Endotyping & k-TSP Pair Matrix
    e111, m111 = load_cohort(PROC_T2, "GSE111789")
    p111 = score_frozen_platform_free(e111, bundle)
    mod111 = score_modules_rank(e111, modules, EXTRA_SETS)
    df111 = pd.concat([m111.reset_index(drop=True), p111.reset_index(drop=True), mod111.reset_index(drop=True)], axis=1)
    df111["BM_Maturation_Stage"] = np.round(project_bm_stage(e111), 3)
    tp_map = {"Baseline": 0, "30 minutes": 30, "60 minutes": 60, "120 minutes": 120}
    df111["prednisone_min"] = df111["char_time"].map(tp_map).fillna(0).astype(int)
    # Individual k-TSP pair activations (1 = neoplastic direction, 0 = reactive direction)
    ktsp_pairs = bundle["ktsp_pair_names"]
    for g_neo, g_rea, _ in ktsp_pairs:
        v_neo = e111.loc[g_neo].values if g_neo in e111.index else np.zeros(e111.shape[1])
        v_rea = e111.loc[g_rea].values if g_rea in e111.index else np.zeros(e111.shape[1])
        df111[f"pair_{g_neo}_gt_{g_rea}"] = (v_neo > v_rea).astype(int)
    # Also exact FKBP5 / TSC22D3 / DUSP1 log2 expression to prove acute glucocorticoid engagement
    for grg in ("FKBP5", "TSC22D3", "DUSP1", "PER1"):
        df111[f"expr_{grg}"] = np.round(e111.loc[grg].values, 3) if grg in e111.index else np.nan
    df111.to_csv(SENS_DIR / "ihes_he_us_patient_endotyping.csv", index=False)

    # Friedman / paired comparison on GSE111789: 0 min vs 120 min (k-TSP vs GR targets!)
    b0 = df111[df111["prednisone_min"] == 0].sort_values("char_individual")
    b120 = df111[df111["prednisone_min"] == 120].sort_values("char_individual")
    master_summary["gse111789_he_us_prednisone_sensitivity"] = {
        "kTSP_0min_mean": round(float(b0["prob_Frozen_kTSP"].mean()), 4),
        "kTSP_120min_mean": round(float(b120["prob_Frozen_kTSP"].mean()), 4),
        "kTSP_paired_delta": round(float((b120["prob_Frozen_kTSP"].values - b0["prob_Frozen_kTSP"].values).mean()), 4),
        "RankENet_0min_mean": round(float(b0["prob_Frozen_RankENet"].mean()), 4),
        "RankENet_120min_mean": round(float(b120["prob_Frozen_RankENet"].mean()), 4),
        "GR_FKBP5_log2FC_120v0": round(float((b120["expr_FKBP5"].values - b0["expr_FKBP5"].values).mean()), 3),
        "GR_TSC22D3_log2FC_120v0": round(float((b120["expr_TSC22D3"].values - b0["expr_TSC22D3"].values).mean()), 3),
        "GR_DUSP1_log2FC_120v0": round(float((b120["expr_DUSP1"].values - b0["expr_DUSP1"].values).mean()), 3),
        "per_patient_baseline": [
            {
                "patient": r["char_individual"],
                "prob_kTSP": round(float(r["prob_Frozen_kTSP"]), 4),
                "prob_RankENet": round(float(r["prob_Frozen_RankENet"]), 4),
                "Net_Module_Score": round(float(r["Net_Module_Score"]), 4),
                "BM_Stage": round(float(r["BM_Maturation_Stage"]), 3),
            }
            for _, r in b0.iterrows()
        ],
    }
    print("\n=== GSE111789 HE_US Patient-Level Baseline vs 120min Prednisone ===", flush=True)
    print(df111[["char_individual", "prednisone_min", "prob_Frozen_kTSP", "prob_Frozen_RankENet", "Net_Module_Score", "BM_Maturation_Stage", "expr_FKBP5", "expr_TSC22D3"]].to_string(index=False), flush=True)

    # 3B. ALL Track 2 Cohorts Harmonized Summary (Purified Eos, Polarization, Clonal TK Drivers, L-HES)
    t2_rows = []
    t2_specs = [
        ("GSE65239", "Purified_Blood_Eos_HER", "subtype"),
        ("GSE111789", "HE_US_Purified_Eos", "char_individual"),
        ("GSE243490", "Polarized_E0_E1_E2_Eos", "group_std"),
        ("GSE128027", "Cytokine_IL3_IL5_GMCSF_Eos", "group_std"),
        ("GSE282860", "Cytokine_IL4_IL13_IL33_Eos", "group_std"),
        ("GSE237284", "Asthma_vs_COPD_Eos", "group_std"),
        ("GSE230058", "Tumor_TATE_CRC_Eos", "group_std"),
        ("GSE229822", "Healthy_BM_Eos_Stages", "group_std"),
        ("GSE15811", "Clonal_TK_FGFR1_ABL1_CD34", "subtype"),
        ("GSE15237", "Clonal_FIP1L1_PDGFRA_EOL1", "group_std"),
        ("GSE287704", "Clonal_FIP1L1_PDGFRA_EOL1", "char_genotype"),
        ("GSE56332", "Clonal_GATA1s_Eos_Precursor", "group_std"),
        ("GSE12079", "L_HES_CD3neg_CD4_Tcells", "subtype"),
    ]
    gse65239_eos_df = pd.DataFrame()
    for gse, cat, grp_col in t2_specs:
        ld = load_cohort(PROC_T2, gse)
        if ld is None:
            continue
        ed, md = ld
        pf = score_frozen_platform_free(ed, bundle)
        ms = score_modules_rank(ed, modules, EXTRA_SETS)
        st_proj = project_bm_stage(ed)
        comb = pd.concat([md.reset_index(drop=True), pf.reset_index(drop=True), ms.reset_index(drop=True)], axis=1)
        comb["BM_Maturation_Stage"] = st_proj
        if gse == "GSE65239":
            gse65239_eos_df = comb.copy()
        for gval, gdf in comb.groupby(grp_col):
            t2_rows.append({
                "cohort": gse,
                "category": cat,
                "subgroup": str(gval),
                "n": len(gdf),
                "mean_kTSP": round(float(gdf["prob_Frozen_kTSP"].mean()), 4),
                "mean_RankENet": round(float(gdf["prob_Frozen_RankENet"].mean()), 4),
                "mean_Module_A": round(float(gdf["Module_A_Reactive"].mean()), 4),
                "mean_Module_B": round(float(gdf["Module_B_Clonal_TK"].mean()), 4),
                "mean_Module_C": round(float(gdf["Module_C_BM_Immature"].mean()), 4),
                "mean_Net_Module": round(float(gdf["Net_Module_Score"].mean()), 4),
                "mean_BM_Stage": round(float(np.nanmean(gdf["BM_Maturation_Stage"])), 3),
                "mean_TF_GATA2": round(float(gdf["TF_GATA2"].mean()), 4),
                "mean_TF_STAT5B": round(float(gdf["TF_STAT5B"].mean()), 4),
                "mean_TF_STAT6": round(float(gdf["TF_STAT6"].mean()), 4),
                "mean_TF_NFKB1": round(float(gdf["TF_NFKB1"].mean()), 4),
                "mean_TF_NR3C1": round(float(gdf["TF_NR3C1_GR"].mean()), 4),
            })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(SENS_DIR / "track2_purified_eos_and_clonal_drivers_sensitivity.csv", index=False)
    print("\n=== Track 2 Purified Eosinophil, Polarization, Clonal TK & L-HES Sensitivity ===", flush=True)
    print(t2_df[["cohort", "subgroup", "n", "mean_kTSP", "mean_RankENet", "mean_Net_Module", "mean_BM_Stage"]].to_string(index=False), flush=True)

    # Blood eosinophil count correlation in GSE65239 (500 - 8,050/mm3)
    if not gse65239_eos_df.empty and "char_eosinophil_blood_count_mm3" in gse65239_eos_df.columns:
        gse65239_eos_df["eos_cnt"] = pd.to_numeric(gse65239_eos_df["char_eosinophil_blood_count_mm3"], errors="coerce")
        vc = gse65239_eos_df[["eos_cnt", "prob_Frozen_kTSP", "prob_Frozen_RankENet", "Net_Module_Score"]].dropna()
        if len(vc) >= 5:
            r_kt, p_kt = stats.spearmanr(vc["eos_cnt"], vc["prob_Frozen_kTSP"])
            r_net, p_net = stats.spearmanr(vc["eos_cnt"], vc["Net_Module_Score"])
            master_summary["gse65239_eos_count_independence"] = {
                "n": int(len(vc)), "eos_range_mm3": [float(vc["eos_cnt"].min()), float(vc["eos_cnt"].max())],
                "kTSP_spearman_rho": round(float(r_kt), 4), "kTSP_p": float(p_kt),
                "NetMod_spearman_rho": round(float(r_net), 4), "NetMod_p": float(p_net),
            }

    # =========================================================================
    # AXIS 4: Reactive Subtypes, Demographics, Biologics & Parasite Kinetics
    # =========================================================================
    print("\n--- Axis 4: Reactive Subtypes, Demographics, Biologic Responders & Parasite Kinetics ---", flush=True)
    reac_rows = []
    neo_oof_lasso = M_oof.loc[dis_mask & (M_oof["arm"] == "neoplastic"), "oof_LASSO"].to_numpy()

    def add_reac_oof_strata(gse: str, strat_name: str, col: str) -> None:
        mf = pd.read_csv(PROC_T1 / f"{gse}_meta.csv")
        mf["sample_id"] = mf["sample_id"].astype(str)
        so = M_oof[(M_oof["study_id"] == gse) & (~M_oof["is_hc"])][["sample_id", "oof_LASSO", "oof_ElasticNet", "oof_kTSP"]].copy()
        so["sample_id"] = so["sample_id"].astype(str)
        mg = mf.merge(so, on="sample_id", how="inner")
        if col not in mg.columns:
            return
        for val, gdf in mg.groupby(col):
            if len(gdf) < 4:
                continue
            vl = gdf["oof_LASSO"].to_numpy()
            auc_vs_neo = roc_auc_score(np.concatenate([np.zeros(len(vl)), np.ones(len(neo_oof_lasso))]), np.concatenate([vl, neo_oof_lasso]))
            reac_rows.append({
                "cohort": gse, "mode": "Strict_Nested_LOCO_M2", "stratification": strat_name,
                "subgroup": str(val), "n": len(gdf),
                "mean_P_Neo_primary": round(float(vl.mean()), 4),
                "mean_P_kTSP": round(float(gdf["oof_kTSP"].mean()), 4),
                "specificity_at_0.5": round(float((vl < 0.5).mean()), 4),
                "AUROC_vs_Neoplastic": round(float(auc_vs_neo), 4),
            })

    add_reac_oof_strata("GSE69683", "Asthma_Severity_Smoking", "char_cohort")
    add_reac_oof_strata("GSE69683", "Sex", "char_gender")
    add_reac_oof_strata("GSE69683", "Race", "char_race")
    add_reac_oof_strata("GSE207751", "Asthma_Severity", "subtype")
    add_reac_oof_strata("GSE207751", "Sex", "char_sex")
    add_reac_oof_strata("GSE313156", "Schistosoma_Kinetics", "char_time")
    add_reac_oof_strata("GSE313156", "Sex", "char_sex")
    add_reac_oof_strata("GSE137338", "Sex", "char_gender")

    # External Reactive Cohorts under Frozen Platform-Free k-TSP (Pediatric Asthma, Benralizumab Responders, Mepolizumab, Vasculitis, Hookworm)
    # 1) GSE123750 Pediatric Asthma & Preschool Wheeze
    df123 = pd.concat([m123.reset_index(drop=True), p123.reset_index(drop=True)], axis=1)
    for col, sname in [("char_disease", "Pediatric_Disease"), ("char_age_group", "Pediatric_AgeGroup")]:
        for val, gdf in df123.groupby(col):
            vk = gdf["prob_Frozen_kTSP"].to_numpy()
            reac_rows.append({
                "cohort": "GSE123750", "mode": "Frozen_Blind_External_kTSP", "stratification": sname,
                "subgroup": str(val), "n": len(gdf),
                "mean_P_Neo_primary": round(float(vk.mean()), 4),
                "mean_P_kTSP": round(float(vk.mean()), 4),
                "specificity_at_0.5": round(float((vk < 0.5).mean()), 4),
                "AUROC_vs_Neoplastic": round(float(roc_auc_score(np.concatenate([np.zeros(len(vk)), np.ones(len(df159))]), np.concatenate([vk, df159["prob_Frozen_kTSP"]]))), 4),
            })

    # 2) GSE148725 Benralizumab Pre vs Post x Clinical Responders (ACT, FEV1, GETE, AE)
    e148, m148 = load_cohort(PROC_T1, "GSE148725")
    p148 = score_frozen_platform_free(e148, bundle)
    mod148 = score_modules_rank(e148, modules, EXTRA_SETS)
    df148 = pd.concat([m148.reset_index(drop=True), p148.reset_index(drop=True), mod148.reset_index(drop=True)], axis=1)
    for tp_val, gdf in df148.groupby("subtype"):
        vk = gdf["prob_Frozen_kTSP"].to_numpy()
        reac_rows.append({
            "cohort": "GSE148725", "mode": "Frozen_Blind_External_kTSP", "stratification": "Benralizumab_Timepoint",
            "subgroup": str(tp_val), "n": len(gdf),
            "mean_P_Neo_primary": round(float(vk.mean()), 4), "mean_P_kTSP": round(float(vk.mean()), 4),
            "specificity_at_0.5": round(float((vk < 0.5).mean()), 4),
            "AUROC_vs_Neoplastic": round(float(roc_auc_score(np.concatenate([np.zeros(len(vk)), np.ones(len(df300))]), np.concatenate([vk, df300["prob_Frozen_kTSP"]]))), 4),
        })
    for resp_col in ("char_act_responder", "char_fev1_responder", "char_gete_responder", "char_ae_responder"):
        for (tp_val, rv), gdf in df148.groupby(["subtype", resp_col]):
            vk = gdf["prob_Frozen_kTSP"].to_numpy()
            reac_rows.append({
                "cohort": "GSE148725", "mode": "Frozen_Blind_External_kTSP", "stratification": resp_col.replace("char_", ""),
                "subgroup": f"{tp_val}_{rv}", "n": len(gdf),
                "mean_P_Neo_primary": round(float(vk.mean()), 4), "mean_P_kTSP": round(float(vk.mean()), 4),
                "specificity_at_0.5": round(float((vk < 0.5).mean()), 4),
                "AUROC_vs_Neoplastic": np.nan,
            })

    # 3) GSE334345 Mepolizumab Baseline / Wk4 / Wk8 / Wk12
    e334, m334 = load_cohort(PROC_T1, "GSE334345")
    p334 = score_frozen_platform_free(e334, bundle)
    df334 = pd.concat([m334.reset_index(drop=True), p334.reset_index(drop=True)], axis=1)
    df334["tp_clean"] = df334["char_time_point"].astype(str).str.rstrip(".")
    for tp_val, gdf in df334.groupby("tp_clean"):
        vk = gdf["prob_Frozen_kTSP"].to_numpy()
        reac_rows.append({
            "cohort": "GSE334345", "mode": "Frozen_Blind_External_kTSP", "stratification": "Mepolizumab_Timepoint",
            "subgroup": str(tp_val), "n": len(gdf),
            "mean_P_Neo_primary": round(float(vk.mean()), 4), "mean_P_kTSP": round(float(vk.mean()), 4),
            "specificity_at_0.5": round(float((vk < 0.5).mean()), 4),
            "AUROC_vs_Neoplastic": round(float(roc_auc_score(np.concatenate([np.zeros(len(vk)), np.ones(len(df300))]), np.concatenate([vk, df300["prob_Frozen_kTSP"]]))), 4),
        })

    # 4) GSE325135 Vasculitis Subtypes (EGPA, GPA, MPA, GCA, HC)
    e325, m325 = load_cohort(PROC_T1, "GSE325135")
    p325 = score_frozen_platform_free(e325, bundle)
    df325 = pd.concat([m325.reset_index(drop=True), p325.reset_index(drop=True)], axis=1)
    for dx, gdf in df325.groupby("char_diagnosis"):
        vk = gdf["prob_Frozen_kTSP"].to_numpy()
        reac_rows.append({
            "cohort": "GSE325135", "mode": "Frozen_Blind_External_kTSP", "stratification": "Vasculitis_Subtype",
            "subgroup": str(dx), "n": len(gdf),
            "mean_P_Neo_primary": round(float(vk.mean()), 4), "mean_P_kTSP": round(float(vk.mean()), 4),
            "specificity_at_0.5": round(float((vk < 0.5).mean()), 4),
            "AUROC_vs_Neoplastic": np.nan,
        })

    # 5) GSE122737 Hookworm Eosinophil Count Independence
    e122, m122 = load_cohort(PROC_T1, "GSE122737")
    p122 = score_frozen_platform_free(e122, bundle)
    df122 = pd.concat([m122.reset_index(drop=True), p122.reset_index(drop=True)], axis=1)
    df122["eos_num"] = pd.to_numeric(df122["char_eosinophils"], errors="coerce")
    vc122 = df122[["eos_num", "prob_Frozen_kTSP"]].dropna()
    if len(vc122) >= 5:
        r122, p122_v = stats.spearmanr(vc122["eos_num"], vc122["prob_Frozen_kTSP"])
        master_summary["gse122737_eos_count_independence"] = {"n": int(len(vc122)), "spearman_rho": round(float(r122), 4), "p": float(p122_v)}

    reac_sens_df = pd.DataFrame(reac_rows)
    reac_sens_df.to_csv(SENS_DIR / "reactive_subgroup_and_demographic_sensitivity.csv", index=False)
    print("\n=== Reactive Subgroup, Demographic & Biologic Sensitivity Summary ===", flush=True)
    print(reac_sens_df.head(35).to_string(index=False), flush=True)

    # Save master summary JSON
    (SENS_DIR / "sensitivity_analysis_master_summary.json").write_text(json.dumps(master_summary, indent=2), encoding="utf-8")

    # =========================================================================
    # PUBLICATION FIGURES: Fig 13, Fig 14, Fig 15
    # =========================================================================
    sns.set_style("whitegrid")

    # --- Fig 13: MPN Subtype, Driver Genotype/Zygosity, DIPSS & Overall Survival ---
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4), dpi=160)

    # Panel A: Strict Nested LOCO OOF M2-LASSO across Reactive vs Matched HC vs MPN ET/PV/PMF
    pa_rows = []
    for _, r in M_oof[dis_mask & (M_oof["arm"] == "reactive")].iterrows():
        pa_rows.append({"Group": "Reactive\n(All 5 Cohorts)", "P_Neo": r["oof_LASSO"], "cat": "Reactive"})
    for _, r in mpn_disc_df.iterrows():
        lbl = {"Matched_HC": "Matched HC\n(MPN Studies)", "ET": "MPN: ET\n(n=74)", "PV": "MPN: PV\n(n=90)", "PMF_MF": "MPN: PMF/MF\n(n=31)"}[r["mpn_dx"]]
        pa_rows.append({"Group": lbl, "P_Neo": r["oof_LASSO"], "cat": "HC" if r["mpn_dx"] == "Matched_HC" else "MPN"})
    pa_df = pd.DataFrame(pa_rows)
    ord_a = ["Reactive\n(All 5 Cohorts)", "Matched HC\n(MPN Studies)", "MPN: ET\n(n=74)", "MPN: PV\n(n=90)", "MPN: PMF/MF\n(n=31)"]
    pal_a = {"Reactive\n(All 5 Cohorts)": "#2B8CBE", "Matched HC\n(MPN Studies)": "#74C476", "MPN: ET\n(n=74)": "#FDAE6B", "MPN: PV\n(n=90)": "#F16913", "MPN: PMF/MF\n(n=31)": "#A63603"}
    sns.boxplot(data=pa_df, x="Group", y="P_Neo", order=ord_a, palette=pal_a, width=0.55, fliersize=2.0, ax=axes[0, 0])
    axes[0, 0].axhline(0.5, ls="--", color="red", lw=1.0)
    axes[0, 0].set_ylim(-0.04, 1.06)
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Strict Nested LOCO Neoplastic Probability (M2-LASSO)")
    axes[0, 0].set_title("A. MPN Clinical Subtype Sensitivity (ET vs PV vs PMF, Leak-Free LOCO)")
    # Annotate AUROC vs Reactive on top
    for i, dx_k in enumerate(["ET", "PV", "PMF_MF"], start=2):
        sub_row = mpn_sens_df[(mpn_sens_df["cohort"] == "POOLED_HC_MPN(3)") & (mpn_sens_df["subgroup"] == dx_k)]
        if not sub_row.empty:
            au = sub_row["AUROC_vs_Reactive_LOCO"].iloc[0]
            axes[0, 0].text(i, 1.01, f"AUC={au:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#7F0000")

    # Panel B: Driver Genotype & JAK2V617F Zygosity Sensitivity (GSE54644 + GSE159514 + GSE300470 Triple-Negative!)
    pb_rows = []
    geno_lbl_54 = {
        "Normal_Gran": "GSE54644\nNormal Gran",
        "CALR_Mutant": "GSE54644\nCALR+",
        "Triple_Negative_or_JAK2WT": "GSE54644\nTN/JAK2-WT",
        "JAK2V617F_Heterozygous": "GSE54644\nJAK2-Het",
        "JAK2V617F_Homozygous": "GSE54644\nJAK2-Hom",
    }
    for k, lbl in geno_lbl_54.items():
        sub = m54[m54["driver_group"] == k]
        for v in sub["oof_LASSO"]:
            pb_rows.append({"Genotype": lbl, "Prob": v, "Kind": "HC" if k == "Normal_Gran" else "M2_LOCO"})
    for gcol, lbl in [("JAK2V617F", "GSE159514\nJAK2+ (kTSP)"), ("CALR Type 1", "GSE159514\nCALR1 (kTSP)"), ("MPL", "GSE159514\nMPL+ (kTSP)"), ("TN", "GSE159514\nTriple-Neg (kTSP)")]:
        sub = df159[df159["char_driver_mutation"] == gcol]
        for v in sub["prob_Frozen_kTSP"]:
            pb_rows.append({"Genotype": lbl, "Prob": v, "Kind": "Ext_kTSP"})
    for gcol, lbl in [("JAK2V617F", "GSE300470\nJAK2+ (kTSP)"), ("CALR", "GSE300470\nCALR+ (kTSP)"), ("MPL", "GSE300470\nMPL+ (kTSP)"), ("Triple_Negative_TN", "GSE300470\nTriple-Neg (kTSP)")]:
        sub = df300[df300["driver_group"] == gcol]
        for v in sub["prob_Frozen_kTSP"]:
            pb_rows.append({"Genotype": lbl, "Prob": v, "Kind": "Ext_kTSP"})
    pb_df = pd.DataFrame(pb_rows)
    pal_b = {g: ("#74C476" if "Normal" in g else ("#D7301F" if "Triple-Neg" in g or "TN/" in g else ("#F16913" if "GSE54644" in g else "#8856A7"))) for g in pb_df["Genotype"].unique()}
    sns.boxplot(data=pb_df, x="Genotype", y="Prob", palette=pal_b, width=0.62, fliersize=1.5, ax=axes[0, 1])
    axes[0, 1].axhline(0.5, ls="--", color="red", lw=1.0)
    axes[0, 1].set_ylim(-0.04, 1.06)
    axes[0, 1].tick_params(axis="x", rotation=32, labelsize=7.2)
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Predicted Neoplastic Probability")
    axes[0, 1].set_title(f"B. Driver Mutation & JAK2 Zygosity (incl. Triple-Negative; ρ={rho_zyg:.2f})")

    # Panel C: GSE300470 DIPSS Clinical Risk Stratification (Module C BM Immature & Net Neoplastic Score)
    dipss_order = ["Low", "Intermediate-1", "Intermediate-2", "High"]
    dipss_pal = {"Low": "#74C476", "Intermediate-1": "#FED976", "Intermediate-2": "#FD8D3C", "High": "#BD0026"}
    sns.boxplot(data=df300, x="char_dipss_category", y="Module_C_BM_Immature", order=dipss_order, palette=dipss_pal, width=0.55, fliersize=2.0, ax=axes[1, 0])
    sns.stripplot(data=df300, x="char_dipss_category", y="Module_C_BM_Immature", order=dipss_order, color="#222222", size=2.3, alpha=0.45, ax=axes[1, 0])
    r_mc_d = prog_df.loc[prog_df["signature"] == "Module_C_BM_Immature", "DIPSS_spearman_rho"].iloc[0]
    p_mc_d = prog_df.loc[prog_df["signature"] == "Module_C_BM_Immature", "DIPSS_p"].iloc[0]
    r_mc_m = prog_df.loc[prog_df["signature"] == "Module_C_BM_Immature", "MPN24_spearman_rho"].iloc[0]
    axes[1, 0].set_xlabel("DIPSS Clinical Prognostic Risk Category (GSE300470, n=358)")
    axes[1, 0].set_ylabel("Module C Score (BM Immature / Proliferative Axis)")
    axes[1, 0].set_title(f"C. Module C Tracks DIPSS Risk (ρ={r_mc_d:.3f}, p={p_mc_d:.1e}) & MPN24 (ρ={r_mc_m:.3f})")

    # Panel D: Kaplan-Meier Overall Survival in GSE300470 Stratified by Module C (Median Split)
    vs = df300[["os_days", "os_event", "Module_C_BM_Immature"]].dropna()
    med_mc = float(vs["Module_C_BM_Immature"].median())
    hi_mk = vs["Module_C_BM_Immature"] >= med_mc
    x_hi, y_hi = kaplan_meier(vs.loc[hi_mk, "os_days"].to_numpy() / 365.25, vs.loc[hi_mk, "os_event"].to_numpy())
    x_lo, y_lo = kaplan_meier(vs.loc[~hi_mk, "os_days"].to_numpy() / 365.25, vs.loc[~hi_mk, "os_event"].to_numpy())
    chi2_mc, p_mc_os = logrank_test_2group(vs["os_days"].to_numpy(), vs["os_event"].to_numpy(), hi_mk.astype(int).to_numpy())
    axes[1, 1].step(x_lo, y_lo, where="post", color="#2B8CBE", lw=2.3, label=f"Module C Low (<{med_mc:.3f}, n={(~hi_mk).sum()})")
    axes[1, 1].step(x_hi, y_hi, where="post", color="#BD0026", lw=2.3, label=f"Module C High (≥{med_mc:.3f}, n={hi_mk.sum()})")
    axes[1, 1].set_ylim(0.0, 1.04)
    axes[1, 1].set_xlabel("Overall Survival Time (Years, GSE300470 n=358, 172 deaths)")
    axes[1, 1].set_ylabel("Survival Probability")
    axes[1, 1].set_title(f"D. Overall Survival Stratified by Module C (Log-Rank χ²={chi2_mc:.2f}, p={p_mc_os:.2e})")
    axes[1, 1].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(SENS_DIR / "fig13_mpn_subtype_driver_and_dipss_sensitivity.png")
    plt.close()

    # --- Fig 14: MILE (GSE13159, n=2,096) 18-Class Lineage Specificity ---
    if not mile_sample_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.4), dpi=160)
        lin_pal = {
            "AML_M4Eo_inv16": "#BD0026",
            "CML": "#E34A33",
            "MDS": "#FD8D3C",
            "AML_Other": "#FC4E2A",
            "Healthy_BM": "#31A354",
            "Lymphoid_ALL": "#756BB1",
            "Lymphoid_CLL": "#2B8CBE",
        }
        # Panel A: Frozen M2 HC-Anchored ElasticNet Log-Odds across all 18 WHO classes (BM-HC anchored!)
        p_clip = np.clip(mile_sample_df["prob_M2_ENet"].to_numpy(), 1e-5, 1.0 - 1e-5)
        mile_sample_df["logit_M2_ENet"] = np.log(p_clip / (1.0 - p_clip))
        hc_med_logit = float(mile_sample_df.loc[mile_sample_df["lineage_group"] == "Healthy_BM", "logit_M2_ENet"].median())
        ord_m = mile_sample_df.groupby("subtype")["logit_M2_ENet"].median().sort_values(ascending=True).index.tolist()
        cls_to_lin = dict(zip(mile_df_summary["who_class"], mile_df_summary["lineage_group"]))
        pal_m = {c: lin_pal.get(cls_to_lin[c], "#888888") for c in ord_m}

        sns.boxplot(data=mile_sample_df, x="logit_M2_ENet", y="subtype", order=ord_m, palette=pal_m, fliersize=1.0, ax=axes[0])
        axes[0].axvline(hc_med_logit, ls="--", color="#31A354", lw=1.3, label=f"Healthy BM Median ({hc_med_logit:.2f})")
        axes[0].set_xlabel("Frozen M2 HC-Anchored ElasticNet Log-Odds (BM-Anchored)")
        axes[0].set_ylabel("")
        axes[0].set_title("A. MILE (GSE13159, n=2,096): 18 WHO Classes (Zero Retraining)")
        axes[0].tick_params(axis="y", labelsize=7.2)
        axes[0].legend(fontsize=7.3, loc="lower right")

        # Panel B: ROC Curves for Myeloid vs External Reactive, Myeloid vs Healthy BM, & Myeloid vs Lymphoid Specificity
        hc_m = mile_sample_df[mile_sample_df["lineage_group"] == "Healthy_BM"]
        mye_m = mile_sample_df[mile_sample_df["lineage_group"].isin(["AML_M4Eo_inv16", "CML", "MDS", "AML_Other"])]
        lym_m = mile_sample_df[mile_sample_df["lineage_group"].isin(["Lymphoid_ALL", "Lymphoid_CLL"])]
        m4_m = mile_sample_df[mile_sample_df["lineage_group"] == "AML_M4Eo_inv16"]
        cml_m = mile_sample_df[mile_sample_df["lineage_group"] == "CML"]
        mds_m = mile_sample_df[mile_sample_df["lineage_group"] == "MDS"]

        # External reactive blood microarray curve (GSE123750 n=216) vs AML-M4Eo / CML
        yt_m4_ext = np.concatenate([np.zeros(len(reac_arr_ktsp)), np.ones(len(m4_m))])
        yp_m4_ext = np.concatenate([reac_arr_ktsp, m4_m["prob_Frozen_kTSP"]])
        fpr_e, tpr_e, _ = roc_curve(yt_m4_ext, yp_m4_ext)
        axes[1].plot(fpr_e, tpr_e, color="#BD0026", ls="-", lw=2.3, label=f"AML-M4Eo vs Reactive Blood (k-TSP, AUC={roc_auc_score(yt_m4_ext, yp_m4_ext):.3f})")

        roc_specs = [
            ("Myeloid vs Lymphoid ALL/CLL (NetMod)", mye_m, lym_m, "Net_Module_Score", "#54278F", "-"),
            ("Myeloid vs Lymphoid ALL/CLL (M2-ENet)", mye_m, lym_m, "prob_M2_ENet", "#756BB1", "--"),
            ("All Myeloid vs Healthy BM (M2-XGB)", mye_m, hc_m, "prob_M2_XGB", "#E34A33", "-"),
            ("MDS vs Healthy BM (M2-XGB)", mds_m, hc_m, "prob_M2_XGB", "#FD8D3C", "-."),
            ("AML-M4Eo vs Healthy BM (M2-XGB)", m4_m, hc_m, "prob_M2_XGB", "#FE9929", ":"),
        ]
        for lbl, pos_d, neg_d, col, cc, ls in roc_specs:
            yt = np.concatenate([np.zeros(len(neg_d)), np.ones(len(pos_d))])
            yp = np.concatenate([neg_d[col], pos_d[col]])
            fpr, tpr, _ = roc_curve(yt, yp)
            a = roc_auc_score(yt, yp)
            axes[1].plot(fpr, tpr, color=cc, ls=ls, lw=1.9, label=f"{lbl} (AUC={a:.3f})")
        axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].set_title("B. Myeloid Detection & Out-of-Lineage Specificity ROC")
        axes[1].legend(fontsize=6.9, loc="lower right")

        # Panel C: Lineage-Group Summary Heatmap (Module A, B, C, M2-ENet, k-TSP) + BM vs PB Comparison
        hm_df = mile_sample_df.groupby("lineage_group")[["prob_M2_ENet", "prob_M2_XGB", "prob_Frozen_kTSP", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]].mean()
        hm_order = [k for k in ["AML_M4Eo_inv16", "CML", "AML_Other", "MDS", "Healthy_BM", "Lymphoid_ALL", "Lymphoid_CLL"] if k in hm_df.index]
        hm_df = hm_df.loc[hm_order]
        hm_df.columns = ["M2-ENet", "M2-XGB", "k-TSP", "Mod A\n(Reac)", "Mod B\n(Clonal)", "Mod C\n(BM Imm)"]
        sns.heatmap(hm_df, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0.5, linewidths=0.5, ax=axes[2], cbar_kws={"label": "Mean Score / Prob"})
        axes[2].set_title("C. MILE Lineage Signatures (BM n=1,556 vs PB n=540)")
        axes[2].set_ylabel("")
        axes[2].tick_params(axis="x", rotation=25, labelsize=8.0)

        plt.tight_layout()
        plt.savefig(SENS_DIR / "fig14_mile_hematologic_lineage_specificity.png")
        plt.close()

    # --- Fig 15: I-HES / HE_US Grey-Zone, Purified Eos Count Independence & Reactive/Biologic Sensitivity ---
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.4), dpi=160)

    # Panel A: GSE111789 HE_US Patient 1-3 Prednisone Invariance vs Acute GR Target Activation (FKBP5 & TSC22D3)
    ax_a = axes[0, 0]
    ax_a2 = ax_a.twinx()
    pat_colors = {"Patient 1": "#D7301F", "Patient 2": "#2B8CBE", "Patient 3": "#006837"}
    for pat, gdf in df111.sort_values("prednisone_min").groupby("char_individual"):
        c = pat_colors.get(pat, "#333333")
        ax_a.plot(gdf["prednisone_min"], gdf["prob_Frozen_kTSP"], marker="o", lw=2.2, color=c, label=f"{pat}: k-TSP P(Neo)")
        ax_a2.plot(gdf["prednisone_min"], gdf["expr_FKBP5"], marker="^", ls="--", lw=1.5, alpha=0.75, color=c, label=f"{pat}: FKBP5 (GR)")
    ax_a.axhline(0.5, ls=":", color="red", lw=1.0)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_xlabel("Minutes Post Oral Prednisone (1 mg/kg)")
    ax_a.set_ylabel("Frozen k-TSP Neoplastic Probability (solid)", color="#111111")
    ax_a2.set_ylabel("FKBP5 Expression log2-CPM (dashed, GR Target)", color="#555555")
    ax_a.set_title("A. HE_US (GSE111789): Classifier Invariant Despite Acute Steroid Activation")
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, fontsize=6.6, ncol=2, loc="upper left")

    # Panel B: Track 2 Platform-Invariant BM Maturation Ladder (Stage I=1.0 -> Stage IV=4.0)
    t2_plot = t2_df.copy()
    t2_plot["label"] = t2_plot["cohort"] + " | " + t2_plot["subgroup"].str.slice(0, 24)
    keep_t2_cohorts = ["GSE65239", "GSE111789", "GSE243490", "GSE282860", "GSE229822", "GSE15811", "GSE15237", "GSE287704", "GSE56332", "GSE12079"]
    t2_sub = t2_plot[t2_plot["cohort"].isin(keep_t2_cohorts)].sort_values("mean_BM_Stage", ascending=True)
    cat_pal = {
        "Purified_Blood_Eos_HER": "#2B8CBE",
        "HE_US_Purified_Eos": "#FECC5C",
        "Polarized_E0_E1_E2_Eos": "#74A9CF",
        "Cytokine_IL4_IL13_IL33_Eos": "#A6BDDB",
        "Healthy_BM_Eos_Stages": "#9E9AC8",
        "Clonal_TK_FGFR1_ABL1_CD34": "#BD0026",
        "Clonal_FIP1L1_PDGFRA_EOL1": "#E34A33",
        "Clonal_GATA1s_Eos_Precursor": "#FD8D3C",
        "L_HES_CD3neg_CD4_Tcells": "#31A354",
    }
    cols_t2 = [cat_pal.get(c, "#888888") for c in t2_sub["category"]]
    axes[0, 1].barh(np.arange(len(t2_sub)), t2_sub["mean_BM_Stage"], color=cols_t2, alpha=0.92)
    for st_v in (1.0, 2.0, 3.0, 4.0):
        axes[0, 1].axvline(st_v, ls=":", color="gray", lw=0.7)
    axes[0, 1].set_xlim(0.8, 4.15)
    axes[0, 1].set_yticks(np.arange(len(t2_sub)))
    axes[0, 1].set_yticklabels(t2_sub["label"], fontsize=6.5)
    axes[0, 1].set_xlabel("GSE229822 Eosinophilopoiesis Maturation Score (Stage I=1.0 → Stage IV=4.0)")
    axes[0, 1].set_title("B. Track 2 Developmental Ladder: Clonal TK Arrest vs Mature HE_R / HE_US")

    # Panel C: Blood Eosinophil Count Independence Across 80-Fold Dynamic Range (100 - 8,050 cells/mm3)
    if not gse65239_eos_df.empty and "eos_cnt" in gse65239_eos_df.columns:
        sub65 = gse65239_eos_df.dropna(subset=["eos_cnt"]).copy()
        for st_lbl, gdf in sub65.groupby("subtype"):
            axes[1, 0].scatter(gdf["eos_cnt"], gdf["prob_Frozen_RankENet"], s=65, alpha=0.88, marker="o", label=f"GSE65239 Eos: {st_lbl}")
        sub122 = df122.dropna(subset=["eos_num"]).copy()
        if not sub122.empty:
            axes[1, 0].scatter(sub122["eos_num"] * 1000.0, sub122["prob_Frozen_kTSP"], s=45, alpha=0.82, marker="^", color="#006837", label="GSE122737 Hookworm WB (k-TSP)")
        axes[1, 0].axhline(0.5, ls="--", color="red", lw=1.1, label="Neoplastic Decision Cutoff (0.5)")
        axes[1, 0].set_ylim(-0.04, 0.62)
        axes[1, 0].set_xlabel("Peripheral Blood Eosinophil Count (cells/mm³; 100–8,050/mm³)")
        axes[1, 0].set_ylabel("Predicted Neoplastic Probability (Rank-ENet / Whole-Blood k-TSP)")
        r122_d = master_summary.get("gse122737_eos_count_independence", {})
        axes[1, 0].set_title(f"C. Zero False-Positive Drift Across 80× Blood Eos Count (Hookworm ρ={r122_d.get('spearman_rho', 0):.2f})")
        axes[1, 0].legend(fontsize=6.8, loc="upper right", ncol=2)

    # Panel D: Reactive Subtype & Biologic Responder Specificity Summary (LOCO M2 + External k-TSP)
    sub_r = reac_sens_df[reac_sens_df["stratification"].isin([
        "Asthma_Severity_Smoking", "Pediatric_Disease", "Benralizumab_Timepoint",
        "act_responder", "Mepolizumab_Timepoint", "Vasculitis_Subtype", "Schistosoma_Kinetics",
    ])].copy()
    sub_r["lbl"] = sub_r["cohort"] + " | " + sub_r["subgroup"].str.slice(0, 26) + " (n=" + sub_r["n"].astype(str) + ")"
    sub_r = sub_r.sort_values("mean_P_Neo_primary", ascending=True)
    c_r = ["#2B8CBE" if "LOCO" in m else "#006837" for m in sub_r["mode"]]
    axes[1, 1].barh(np.arange(len(sub_r)), sub_r["mean_P_Neo_primary"], color=c_r, alpha=0.88)
    axes[1, 1].axvline(0.5, ls="--", color="red", lw=1.0)
    axes[1, 1].set_xlim(0.0, 0.72)
    axes[1, 1].set_yticks(np.arange(len(sub_r)))
    axes[1, 1].set_yticklabels(sub_r["lbl"], fontsize=6.5)
    axes[1, 1].set_xlabel("Mean Predicted Neoplastic Probability (Blue=LOCO M2, Green=Frozen k-TSP)")
    axes[1, 1].set_title("D. Reactive Subtype, Severity, Kinetics & Biologic Responder Specificity")

    plt.tight_layout()
    plt.savefig(SENS_DIR / "fig15_ihes_greyzone_and_reactive_sensitivity.png")
    plt.close()

    print("\nSaved all sensitivity tables and Fig 13, Fig 14, Fig 15 to results/sensitivity/!", flush=True)


if __name__ == "__main__":
    main()
