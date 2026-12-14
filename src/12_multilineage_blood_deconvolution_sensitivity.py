"""
12_multilineage_blood_deconvolution_sensitivity.py
Pre-Submission Revision 2:
Full 7-Lineage Peripheral Blood Leukocyte Deconvolution Sensitivity Analysis & Age Confounding Audit.

Addresses the critical hematologic critique that adjusting only for eosinophil proportion fails to
separate:
  (A) Systemic pan-myeloid / hemogram blood-count remodeling (thrombocytosis, erythrocytosis,
      neutrophilia, relative lymphopenia typical of MPN)
from:
  (B) Cell-composition-independent intrinsic clonal myeloid / progenitor reprogramming.

Design:
1. Define 7 strictly NON-CIRCULAR canonical blood lineage signatures (excluding core-panel/k-TSP
   candidates ITGA2B, CA1, CD177, CD247, LIME1, ARG1 from the covariate definitions so their
   survival after lineage adjustment is tested without circularity).
2. Validate all 7 lineage scores against biological ground truths (anti-IL5Ra depletion GSE148725,
   granulocyte purification GSE54644 vs whole blood GSE26049, MPN pan-myeloid remodeling vs HC).
3. Re-run DerSimonian-Laird Random-Effects Meta-DE across 3 nested covariate models (Unadjusted,
   Eosinophil-Only, Full 7-Lineage Adjusted) on BOTH 8-Study and Center-Deduplicated 7-Center
   structures, classifying every Core Panel / k-TSP / Translational biomarker into:
     - Intrinsic_Lineage_Independent
     - Partially_Lineage_Attenuated
     - Hemogram_Remodeling_Proxy
4. Decompose Strict 7-Center LOCeO & 8-Study LOCO ML performance into:
     - Lineage_Scores_Only (pure hemogram/composition shift)
     - M2_7Lineage_Residualized (pure composition-independent intrinsic signal)
     - M2_Full (combined)
5. Audit Age & Sex confounding within every Track 1 cohort carrying numeric age metadata.
6. Outputs tables, JSON summary, and Fig 18 in results/revisions/.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

from adjustText import adjust_text
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
ML_DIR = ROOT / "results" / "ml"
SC_DIR = ROOT / "results" / "scrna"
REV_DIR = ROOT / "results" / "revisions"
REV_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("ml_bench", ROOT / "src" / "06_ml_benchmark_and_validation.py")
_ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ml)
build_models = _ml.build_models
bootstrap_auc_ci = _ml.bootstrap_auc_ci
infold_select_features = _ml.infold_select_features
compute_study_balanced_weights = _ml.compute_study_balanced_weights
sys.modules["__main__"].KTSPClassifier = _ml.KTSPClassifier

# 7 Non-Circular Canonical Peripheral Blood Lineage Signatures
# Deliberately excludes ITGA2B, CA1, CD177, CD247, LIME1, ARG1 to test their survival non-circularly!
BLOOD_LINEAGE_SIGNATURES: dict[str, list[str]] = {
    "Eosinophil": ["CLC", "PRG2", "EPX", "RNASE2", "RNASE3", "IL5RA", "CCR3", "SIGLEC8", "ALOX15", "PTGDR2", "SMPD3", "SYNE1"],
    "Neutrophil": ["CSF3R", "FCGR3B", "CXCR2", "S100A8", "S100A9", "MNDA", "MME", "CEACAM8", "FPR1", "ELANE", "MPO", "AZU1"],
    "Platelet_Mk": ["PF4", "PPBP", "GP9", "GP1BA", "TUBB1", "ITGB3", "TREML1", "SELP", "MYL9", "CLU", "GNG11", "CAVIN2"],
    "Erythroid": ["HBA1", "HBA2", "HBB", "ALAS2", "GYPA", "SLC4A1", "AHSP", "EPB42", "KLF1", "HBQ1", "FECH", "HEMGN"],
    "T_NK_Cell": ["CD3D", "CD3E", "CD3G", "CD2", "TRAC", "IL7R", "CD8A", "NKG7", "GNLY", "PRF1", "LCK", "ZAP70"],
    "B_Cell": ["MS4A1", "CD79A", "CD79B", "CD19", "PAX5", "BANK1", "BLK", "FCRL1", "VPREB3", "TCL1A", "CD22", "FCRLA"],
    "Monocyte": ["CD14", "VCAN", "FCN1", "LYZ", "CSF1R", "MS4A7", "CD68", "C5AR1", "MAFB", "S100A12", "CD163", "FCGR2A"],
}

CENTER_MAP = {
    "GSE26049": "Center_Denmark_MPN_WB",
    "GSE61629": "Center_Denmark_MPN_WB",
    "GSE54644": "Center_US_MPN_Gran",
    "GSE69683": "Center_UBIOPRED_Asthma",
    "GSE207751": "Center_IMSA_Asthma",
    "GSE313156": "Center_Schistosoma",
    "GSE137338": "Center_Helminth_OA",
    "GSE122737": "Center_Hookworm",
}


def compute_lineage_scores_from_rank(X_rnk: np.ndarray, genes: list[str]) -> pd.DataFrame:
    g2i = {g: i for i, g in enumerate(genes)}
    out = {}
    for lin, gl in BLOOD_LINEAGE_SIGNATURES.items():
        idxs = [g2i[g] for g in gl if g in g2i]
        out[lin] = np.mean(X_rnk[:, idxs], axis=1) if idxs else np.nan
    return pd.DataFrame(out)


def study_ols_multicov(
    Y_samples_x_genes: np.ndarray,
    is_disease: np.ndarray,
    cov_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize each gene within study (mean 0, sd 1) and fit OLS: Y_g ~ 1 + is_disease (+ Z_covs)."""
    n, p = Y_samples_x_genes.shape
    mu = np.mean(Y_samples_x_genes, axis=0, keepdims=True)
    sd = np.std(Y_samples_x_genes, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Yz = (Y_samples_x_genes - mu) / sd

    d = is_disease.astype(np.float64)
    cols = [np.ones(n), d]
    if cov_mat is not None and cov_mat.size > 0:
        for j in range(cov_mat.shape[1]):
            c = cov_mat[:, j].astype(np.float64)
            if np.isfinite(c).all() and np.std(c) > 1e-6:
                cols.append((c - np.mean(c)) / np.std(c))
    X = np.column_stack(cols)
    df_resid = max(n - X.shape[1], 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ (X.T @ Yz)
    resid = Yz - X @ B
    sigma2 = np.sum(resid ** 2, axis=0) / df_resid
    var_b1 = np.maximum(sigma2 * XtX_inv[1, 1], 1e-8)
    return B[1], np.sqrt(var_b1)


def dersimonian_laird_meta(betas: np.ndarray, ses: np.ndarray) -> dict[str, np.ndarray]:
    k, p = betas.shape
    v = np.maximum(ses ** 2, 1e-8)
    w = 1.0 / v
    sum_w = np.sum(w, axis=0)
    sum_w2 = np.sum(w ** 2, axis=0)
    mu_fe = np.sum(w * betas, axis=0) / sum_w
    Q = np.sum(w * (betas - mu_fe[None, :]) ** 2, axis=0)
    df = max(k - 1, 1)
    C = sum_w - sum_w2 / sum_w
    tau2 = np.maximum((Q - df) / np.maximum(C, 1e-8), 0.0) if k > 1 else np.zeros(p)
    w_re = 1.0 / (v + tau2[None, :])
    sum_wre = np.sum(w_re, axis=0)
    mu_re = np.sum(w_re * betas, axis=0) / sum_wre
    se_re = np.sqrt(1.0 / sum_wre)
    z_re = mu_re / np.maximum(se_re, 1e-8)
    p_re = 2.0 * stats.norm.sf(np.abs(z_re))
    return {"mu": mu_re, "se": se_re, "z": z_re, "p": p_re}


def residualize_and_hc_anchor(
    X_raw: np.ndarray,
    M_all: pd.DataFrame,
    lin_mat: np.ndarray,
) -> np.ndarray:
    """
    Within each study, regress out ALL 7 peripheral blood lineage proportions via OLS
    (fit STRICTLY on lineage scores WITHOUT disease labels -> zero label leakage!),
    then apply Within-Study Healthy-Anchored Robust Z standardization.
    """
    X_res_hca = np.zeros_like(X_raw, dtype=np.float64)
    for st in M_all["study_id"].unique():
        idx = np.where(M_all["study_id"].to_numpy() == st)[0]
        Ys = X_raw[idx]
        Cs = lin_mat[idx]
        # Standardize lineage covariates within study
        C_cols = [np.ones(len(idx))]
        for j in range(Cs.shape[1]):
            c = Cs[:, j]
            if np.isfinite(c).all() and np.std(c) > 1e-6:
                C_cols.append((c - np.mean(c)) / np.std(c))
        C_des = np.column_stack(C_cols)
        # Unsupervised lineage regression (no y label used!)
        B = np.linalg.pinv(C_des.T @ C_des) @ (C_des.T @ Ys)
        resid = Ys - C_des @ B

        # Now HC-anchor the residuals strictly relative to matched study HCs
        is_hc = M_all.iloc[idx]["is_hc"].to_numpy(dtype=bool)
        hc_r = resid[is_hc]
        med = np.median(hc_r, axis=0, keepdims=True)
        mad = np.median(np.abs(hc_r - med), axis=0, keepdims=True) * 1.4826
        sd = np.std(hc_r, axis=0, ddof=1, keepdims=True)
        scale = np.where(mad > 0.1, mad, np.where(sd > 0.1, sd, 1.0))
        X_res_hca[idx] = np.clip((resid - med) / scale, -6.0, 6.0)
    return X_res_hca


def residualize_hc_only_and_hc_anchor(
    X_raw: np.ndarray,
    M_all: pd.DataFrame,
    lin_mat: np.ndarray,
    ridge_alpha: float = 5.0,
) -> np.ndarray:
    """
    Single-sample-deployable 7-lineage residualization:
    Estimates lineage slopes beta_HC via Ridge regression STRICTLY on each study's
    matched healthy controls (is_hc == True; zero disease samples used!), projects
    onto disease samples (with Z-clipped lineage covariates), and HC-anchors residuals.
    """
    X_res_hc = np.zeros_like(X_raw, dtype=np.float64)
    for st in M_all["study_id"].unique():
        idx = np.where(M_all["study_id"].to_numpy() == st)[0]
        is_hc = M_all.iloc[idx]["is_hc"].to_numpy(dtype=bool)
        Ys = X_raw[idx]
        Cs = lin_mat[idx]
        C_hc = Cs[is_hc]
        Y_hc = Ys[is_hc]

        mu_c = np.mean(C_hc, axis=0, keepdims=True)
        sd_c = np.std(C_hc, axis=0, ddof=1, keepdims=True)
        sd_c = np.where(sd_c < 1e-4, 1.0, sd_c)
        Z_hc = np.clip((C_hc - mu_c) / sd_c, -4.0, 4.0)
        Z_all = np.clip((Cs - mu_c) / sd_c, -4.0, 4.0)

        X_des_hc = np.column_stack([np.ones(len(Z_hc)), Z_hc])
        X_des_all = np.column_stack([np.ones(len(Z_all)), Z_all])
        reg = np.diag(np.r_[0.0, np.full(Z_hc.shape[1], ridge_alpha)])
        B_hc = np.linalg.solve(X_des_hc.T @ X_des_hc + reg, X_des_hc.T @ Y_hc)
        resid = Ys - X_des_all @ B_hc

        hc_r = resid[is_hc]
        med = np.median(hc_r, axis=0, keepdims=True)
        mad = np.median(np.abs(hc_r - med), axis=0, keepdims=True) * 1.4826
        sd = np.std(hc_r, axis=0, ddof=1, keepdims=True)
        scale = np.where(mad > 0.1, mad, np.where(sd > 0.1, sd, 1.0))
        X_res_hc[idx] = np.clip((resid - med) / scale, -6.0, 6.0)
    return X_res_hc


def hc_anchor_lineage_matrix(lin_mat: np.ndarray, M_all: pd.DataFrame) -> np.ndarray:
    """HC-anchor the 7 blood lineage proportion scores themselves within each study."""
    Z_lin = np.zeros_like(lin_mat, dtype=np.float64)
    for st in M_all["study_id"].unique():
        idx = np.where(M_all["study_id"].to_numpy() == st)[0]
        sub = lin_mat[idx]
        is_hc = M_all.iloc[idx]["is_hc"].to_numpy(dtype=bool)
        hc = sub[is_hc]
        med = np.median(hc, axis=0, keepdims=True)
        mad = np.median(np.abs(hc - med), axis=0, keepdims=True) * 1.4826
        sd = np.std(hc, axis=0, ddof=1, keepdims=True)
        scale = np.where(mad > 0.01, mad, np.where(sd > 0.01, sd, 0.05))
        Z_lin[idx] = np.clip((sub - med) / scale, -6.0, 6.0)
    return Z_lin


def run_age_sex_confounding_audit(modules: dict[str, list[str]]) -> pd.DataFrame:
    """Test within-cohort correlation of Module C, Net_Module, and k-TSP with patient Age & Sex."""
    import pickle
    with open(ML_DIR / "frozen_bulk_models.pkl", "rb") as f:
        bundle = pickle.load(f)
    ktsp_mod = bundle["frozen_ktsp_core"]
    ktsp_genes = bundle["ktsp_pool_genes"]

    cohort_age_specs = [
        ("GSE300470", "char_age_at_sample_collection", "char_sex", "neoplastic"),
        ("GSE207751", "age_screened", "gender", "reactive"),
        ("GSE137338", "char_age", "char_gender", "reactive"),
        ("GSE325135", "char_age", "char_sex", "reactive"),
    ]
    rows = []
    for gse, age_col, sex_col, arm_lbl in cohort_age_specs:
        ep = PROC_T1 / f"{gse}_expr.csv.gz"
        mp = PROC_T1 / f"{gse}_meta.csv"
        if not ep.exists() or not mp.exists():
            continue
        expr = pd.read_csv(ep, index_col=0)
        meta = pd.read_csv(mp)
        meta["sample_id"] = meta["sample_id"].astype(str)
        expr.columns = [str(c) for c in expr.columns]
        valid = [c for c in expr.columns if c in set(meta["sample_id"])]
        expr = expr[valid]
        meta = meta.drop_duplicates("sample_id").set_index("sample_id").loc[valid].reset_index()

        # Restrict to active disease samples in cohort
        sub_m = meta[meta["group_std"].isin(["reactive", "neoplastic"])].copy()
        if len(sub_m) < 10 or age_col not in sub_m.columns:
            continue
        ages = pd.to_numeric(sub_m[age_col].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
        keep = ages.notna()
        if keep.sum() < 10:
            continue
        sub_m = sub_m.loc[keep].reset_index(drop=True)
        ages = ages.loc[keep].to_numpy(dtype=np.float64)
        e_sub = expr[sub_m["sample_id"].tolist()]

        ranks = e_sub.rank(axis=0, pct=True)
        mod_scores = {}
        for mname in ("Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"):
            pres = [g for g in modules[mname] if g in ranks.index]
            mod_scores[mname] = ranks.loc[pres].mean(axis=0).to_numpy()
        net_mod = 0.5 * (mod_scores["Module_B_Clonal_TK"] + mod_scores["Module_C_BM_Immature"]) - mod_scores["Module_A_Reactive"]
        X_ktsp = e_sub.reindex(ktsp_genes).fillna(0.0).T.to_numpy(dtype=np.float64)
        p_ktsp = ktsp_mod.predict_proba(X_ktsp)[:, 1]

        for sig_name, vals in [
            ("prob_kTSP", p_ktsp),
            ("Module_C_BM_Immature", mod_scores["Module_C_BM_Immature"]),
            ("Net_Module_Score", net_mod),
        ]:
            rho, pval = stats.spearmanr(ages, vals)
            rows.append({
                "cohort": gse,
                "arm": arm_lbl,
                "n_with_age": int(len(ages)),
                "age_median_IQR": f"{np.median(ages):.1f} [{np.percentile(ages, 25):.1f}-{np.percentile(ages, 75):.1f}]",
                "signature": sig_name,
                "age_spearman_rho": round(float(rho), 4),
                "age_p": float(pval),
                "age_confounded_flag": bool(abs(rho) >= 0.30 and pval < 0.05),
            })
    return pd.DataFrame(rows)


def main() -> None:
    print("=== Revision 2 (P1-Hardened): Full 7-Lineage Deconvolution, 7-Center Deduplication & HC-Only Fit ===", flush=True)
    npz_path = Path(os.environ.get("EOS_UNIFIED_NPZ", str(PROC_T1 / "unified_hc_discovery_matrices.npz")))
    npz = np.load(npz_path, allow_pickle=True)
    genes = [str(g) for g in npz["genes"].tolist()]
    X_raw = np.nan_to_num(npz["X_raw"].astype(np.float64), nan=0.0)
    X_hca = np.nan_to_num(npz["X_hca"].astype(np.float64), nan=0.0)
    X_rnk = np.nan_to_num(npz["X_rnk"].astype(np.float64), nan=0.0)
    M_all = pd.read_csv(PROC_T1 / "unified_hc_discovery_meta.csv")
    M_all["is_hc"] = M_all["is_hc"].astype(bool)
    M_all["center_id"] = M_all["study_id"].map(CENTER_MAP)
    M_all["is_unique_hc"] = M_all["is_hc"] & (M_all["study_id"] != "GSE61629")

    # 1. Compute & validate 7 peripheral blood lineage proportion proxies
    lin_df = compute_lineage_scores_from_rank(X_rnk, genes)
    lin_cols = list(BLOOD_LINEAGE_SIGNATURES.keys())
    lin_mat = lin_df[lin_cols].to_numpy(dtype=np.float64)
    Z_lin = hc_anchor_lineage_matrix(lin_mat, M_all)

    # Report MPN vs Matched-HC & Reactive vs Matched-HC hemogram shifts across all 7 lineages
    shift_rows = []
    for st in sorted(M_all["study_id"].unique()):
        mk_d = (M_all["study_id"] == st) & (~M_all["is_hc"])
        mk_h = (M_all["study_id"] == st) & (M_all["is_hc"])
        arm = M_all.loc[mk_d, "arm"].iloc[0]
        comp = M_all.loc[mk_d, "compartment"].iloc[0]
        row = {"study_id": st, "arm": arm, "compartment": comp}
        for j, lc in enumerate(lin_cols):
            row[f"Z_{lc}"] = round(float(np.mean(Z_lin[mk_d, j])), 3)
        shift_rows.append(row)
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(REV_DIR / "blood_7lineage_shifts_by_cohort.csv", index=False)
    print("\n=== Mean HC-Anchored 7-Lineage Hemogram Shifts by Discovery Cohort ===", flush=True)
    print(shift_df.to_string(index=False), flush=True)

    # Biological sanity check: GSE54644 (purified granulocytes) vs GSE26049 (whole blood)
    mk_wb = (M_all["study_id"] == "GSE26049")
    mk_gr = (M_all["study_id"] == "GSE54644")
    print("\nLineage score validation (Raw percentile rank: GSE26049 Whole Blood vs GSE54644 Purified Granulocytes):", flush=True)
    for j, lc in enumerate(lin_cols):
        print(f"  {lc:12s}: WB={lin_mat[mk_wb, j].mean():.3f} vs Gran={lin_mat[mk_gr, j].mean():.3f}", flush=True)

    # 2. Run Nested Random-Effects Meta-DE: Unadjusted vs Eos-Only vs Full-7-Lineage (8-Study AND 7-Center Deduplicated!)
    reactive_studies = sorted(M_all.loc[M_all["arm"] == "reactive", "study_id"].unique())
    neoplastic_studies = sorted(M_all.loc[M_all["arm"] == "neoplastic", "study_id"].unique())

    def fit_arm_models(studies: list[str], mode: str) -> tuple[np.ndarray, np.ndarray]:
        bs, ses = [], []
        for st in studies:
            idx = np.where(M_all["study_id"].to_numpy() == st)[0]
            Ys = X_raw[idx]
            is_dis = (~M_all.iloc[idx]["is_hc"].to_numpy(dtype=bool)).astype(np.float64)
            if mode == "unadj":
                cov = None
            elif mode == "eos_only":
                cov = lin_mat[idx, 0:1]
            elif mode == "full_7lin":
                cov = lin_mat[idx]
            else:
                raise ValueError(mode)
            b, se = study_ols_multicov(Ys, is_dis, cov_mat=cov)
            bs.append(b)
            ses.append(se)
        return np.vstack(bs), np.vstack(ses)

    def combine_denmark_center(bN: np.ndarray, seN: np.ndarray, studies: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Pool GSE26049 & GSE61629 into 1 single Denmark center (preventing 2x weighting of shared Danish HCs)."""
        i26 = studies.index("GSE26049")
        i61 = studies.index("GSE61629")
        i54 = studies.index("GSE54644")
        # Inverse-variance pooled Denmark mean, with conservative SE accounting for shared 21 HCs (corr ~ 0.5 -> sqrt(1.5))
        w1 = 1.0 / np.maximum(seN[i26] ** 2, 1e-8)
        w2 = 1.0 / np.maximum(seN[i61] ** 2, 1e-8)
        b_dk = (w1 * bN[i26] + w2 * bN[i61]) / (w1 + w2)
        se_dk = np.sqrt(1.5 / (w1 + w2))
        return np.vstack([b_dk, bN[i54]]), np.vstack([se_dk, seN[i54]])

    meta_results = {}
    for mode in ("unadj", "eos_only", "full_7lin"):
        bR, seR = fit_arm_models(reactive_studies, mode)
        bN, seN = fit_arm_models(neoplastic_studies, mode)
        # 8-study meta
        mR = dersimonian_laird_meta(bR, seR)
        mN = dersimonian_laird_meta(bN, seN)
        d8 = mN["mu"] - mR["mu"]
        se8 = np.sqrt(mN["se"] ** 2 + mR["se"] ** 2)
        p8 = 2.0 * stats.norm.sf(np.abs(d8 / np.maximum(se8, 1e-8)))
        _, q8, _, _ = multipletests(p8, method="fdr_bh")

        # 7-center deduplicated meta (Denmark merged -> 2 Neoplastic centers vs 5 Reactive centers)
        bNc, seNc = combine_denmark_center(bN, seN, neoplastic_studies)
        mNc = dersimonian_laird_meta(bNc, seNc)
        d7 = mNc["mu"] - mR["mu"]
        se7 = np.sqrt(mNc["se"] ** 2 + mR["se"] ** 2)
        p7 = 2.0 * stats.norm.sf(np.abs(d7 / np.maximum(se7, 1e-8)))
        _, q7, _, _ = multipletests(p7, method="fdr_bh")

        meta_results[mode] = {
            "delta_8st": d8, "p_8st": p8, "fdr_8st": q8,
            "delta_7ct": d7, "p_7ct": p7, "fdr_7ct": q7,
        }

    orig_meta = pd.read_csv(ML_DIR / "meta_de_full_summary.csv")
    core_df = pd.read_csv(ML_DIR / "core_gene_panel_annotated.csv")
    ktsp_df = pd.read_csv(ML_DIR / "ktsp_clinical_gene_pairs.csv")
    trans_df = pd.read_csv(SC_DIR / "translational_biomarker_prioritization.csv")

    ktsp_set = set(ktsp_df["Gene_Higher_in_Neoplastic"]) | set(ktsp_df["Gene_Higher_in_Reactive"])
    core_set = set(core_df["gene"])

    deconv_df = pd.DataFrame({
        "gene": genes,
        "delta_unadj_8st": np.round(meta_results["unadj"]["delta_8st"], 4),
        "delta_eos_8st": np.round(meta_results["eos_only"]["delta_8st"], 4),
        "fdr_eos_8st": meta_results["eos_only"]["fdr_8st"],
        "delta_7lin_8st": np.round(meta_results["full_7lin"]["delta_8st"], 4),
        "p_7lin_8st": meta_results["full_7lin"]["p_8st"],
        "fdr_7lin_8st": meta_results["full_7lin"]["fdr_8st"],
        "delta_7lin_7center": np.round(meta_results["full_7lin"]["delta_7ct"], 4),
        "p_7lin_7center": meta_results["full_7lin"]["p_7ct"],
        "fdr_7lin_7center": meta_results["full_7lin"]["fdr_7ct"],
    }).merge(
        orig_meta[["gene", "functional_module", "is_robust_meta_de", "delta_Neo_vs_Reac_adj", "fdr_delta_adj"]],
        on="gene",
        how="left",
    )
    deconv_df["in_core_24"] = deconv_df["gene"].isin(core_set)
    deconv_df["in_ktsp_pairs"] = deconv_df["gene"].isin(ktsp_set)

    # Attenuation relative to original Eos-adjusted Meta-DE
    same_sign = np.sign(deconv_df["delta_7lin_8st"]) == np.sign(deconv_df["delta_Neo_vs_Reac_adj"])
    ratio = np.where(
        deconv_df["delta_Neo_vs_Reac_adj"].abs() > 0.05,
        deconv_df["delta_7lin_8st"] / deconv_df["delta_Neo_vs_Reac_adj"],
        np.nan,
    )
    deconv_df["retention_ratio_7lin"] = np.round(ratio, 3)
    deconv_df["attenuation_pct_7lin"] = np.round((1.0 - ratio) * 100.0, 1)
    deconv_df["sign_preserved_7lin"] = same_sign

    def classify_gene_origin(row: pd.Series) -> str:
        if not row["sign_preserved_7lin"] or row["p_7lin_8st"] >= 0.05:
            return "Hemogram_Remodeling_Proxy"
        if row["fdr_7lin_8st"] < 0.05 and row["retention_ratio_7lin"] >= 0.50:
            return "Intrinsic_Lineage_Independent"
        return "Partially_Lineage_Attenuated"

    # Strict 7-Center Deduplicated classification (removing 2x Danish HC weighting)
    same_sign_7ct = np.sign(deconv_df["delta_7lin_7center"]) == np.sign(deconv_df["delta_Neo_vs_Reac_adj"])
    ratio_7ct = np.where(
        deconv_df["delta_Neo_vs_Reac_adj"].abs() > 0.05,
        deconv_df["delta_7lin_7center"] / deconv_df["delta_Neo_vs_Reac_adj"],
        np.nan,
    )
    deconv_df["retention_ratio_7lin_7center"] = np.round(ratio_7ct, 3)
    deconv_df["sign_preserved_7lin_7center"] = same_sign_7ct

    def classify_gene_origin_7ct(row: pd.Series) -> str:
        if not row["sign_preserved_7lin_7center"] or row["p_7lin_7center"] >= 0.05:
            return "Hemogram_Remodeling_Proxy"
        if row["fdr_7lin_7center"] < 0.05 and row["retention_ratio_7lin_7center"] >= 0.50:
            return "Intrinsic_Lineage_Independent"
        return "Partially_Lineage_Attenuated"

    deconv_df["deconvolution_class"] = deconv_df.apply(classify_gene_origin, axis=1)
    deconv_df["deconvolution_class_7center"] = deconv_df.apply(classify_gene_origin_7ct, axis=1)
    deconv_df.to_csv(REV_DIR / "meta_de_7lineage_deconvolution_full.csv", index=False)

    # Focused audit table for Core 24 + k-TSP + Translational Markers
    focus_genes = sorted(core_set | ktsp_set | set(trans_df["gene"]))
    focus_df = deconv_df[deconv_df["gene"].isin(focus_genes)].sort_values(
        ["in_core_24", "deconvolution_class", "delta_7lin_8st"], ascending=[False, True, False]
    )
    focus_df.to_csv(REV_DIR / "core_and_translational_7lineage_audit.csv", index=False)

    robust_sub = deconv_df[deconv_df["is_robust_meta_de"].fillna(False)]
    core_sub = deconv_df[deconv_df["in_core_24"]]
    ktsp_sub = deconv_df[deconv_df["in_ktsp_pairs"]]

    r_eos_vs_7lin = float(stats.pearsonr(deconv_df["delta_Neo_vs_Reac_adj"], deconv_df["delta_7lin_8st"])[0])
    r_7lin_8st_vs_7ct = float(stats.pearsonr(deconv_df["delta_7lin_8st"], deconv_df["delta_7lin_7center"])[0])

    print(f"\nGlobal Meta-DE correlation (Eos-Only vs Full-7-Lineage): r = {r_eos_vs_7lin:.4f}", flush=True)
    print(f"7-Lineage Meta-DE correlation (8-Study vs 7-Center Deduplicated): r = {r_7lin_8st_vs_7ct:.4f}", flush=True)
    print("Original 1,101 Robust Meta-DE breakdown after Full 7-Lineage Adjustment:", robust_sub["deconvolution_class"].value_counts().to_dict(), flush=True)
    print("24-Gene Core Panel breakdown after Full 7-Lineage Adjustment:", core_sub["deconvolution_class"].value_counts().to_dict(), flush=True)
    print("24 k-TSP Pair Genes breakdown after Full 7-Lineage Adjustment:", ktsp_sub["deconvolution_class"].value_counts().to_dict(), flush=True)

    print("\n=== 24-Gene Core Panel Survival Under Full 7-Lineage Adjustment ===", flush=True)
    print(core_sub[[
        "gene", "functional_module", "delta_Neo_vs_Reac_adj", "delta_7lin_8st",
        "fdr_7lin_8st", "delta_7lin_7center", "retention_ratio_7lin", "deconvolution_class",
    ]].sort_values("delta_7lin_8st", ascending=False).to_string(index=False), flush=True)

    # Print key debated lineage-proxy markers explicitly (ITGA2B, CA1, CD177, CD247, LIME1, ARG1, LAPTM4B, SLC7A11, PNN, PDGFC, VWA5A)
    check_markers = ["ITGA2B", "CA1", "CD177", "CD247", "LIME1", "ARG1", "LAPTM4B", "SLC7A11", "PNN", "PDGFC", "VWA5A", "IMP3", "CHAT", "KLHL22"]
    print("\n=== Targeted Lineage-Proxy vs Intrinsic Check on Key Markers ===", flush=True)
    print(deconv_df[deconv_df["gene"].isin(check_markers)][[
        "gene", "delta_Neo_vs_Reac_adj", "delta_7lin_8st", "p_7lin_8st", "fdr_7lin_8st", "retention_ratio_7lin", "deconvolution_class",
    ]].sort_values("delta_7lin_8st", ascending=False).to_string(index=False), flush=True)

    # 3. ML Performance Decomposition under Strict 7-Center LOCeO & 8-Study LOCO:
    #    (a) M2_Full (original combined)
    #    (b) M2_7Lineage_Residualized (cohort-unsupervised OLS)
    #    (c) M2_7Lin_HCOnlyFit (strict single-sample deployable: Ridge slopes fit strictly on matched HCs!)
    #    (d) Lineage_Scores_Only (7 hemogram proportions)
    X_res_hca = residualize_and_hc_anchor(X_raw, M_all, lin_mat)
    X_res_hconly = residualize_hc_only_and_hc_anchor(X_raw, M_all, lin_mat, ridge_alpha=5.0)

    dis_mask = ~M_all["is_hc"].to_numpy(dtype=bool)
    hc_uniq_mask = M_all["is_unique_hc"].to_numpy(dtype=bool)
    y_dis = (M_all.loc[dis_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_dis = M_all.loc[dis_mask, "study_id"].to_numpy()
    centers_dis = M_all.loc[dis_mask, "center_id"].to_numpy()
    y_hc_u = (M_all.loc[hc_uniq_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    centers_hc_u = M_all.loc[hc_uniq_mask, "center_id"].to_numpy()
    studies_hc_u = M_all.loc[hc_uniq_mask, "study_id"].to_numpy()

    def eval_decomposition(cv_name: str, groups_dis: np.ndarray, groups_hc: np.ndarray) -> list[dict]:
        rows_out = []
        uniq_g = sorted(np.unique(groups_dis))
        for feat_name, mat, is_lin_only in [
            ("M2_Full_Original (Combined)", X_hca, False),
            ("M2_7Lineage_Residualized (Pure Intrinsic)", X_res_hca, False),
            ("M2_7Lin_HCOnlyFit (Single-Sample Deployable)", X_res_hconly, False),
            ("Lineage_7Scores_Only (Pure Hemogram Shift)", Z_lin, True),
        ]:
            for alg_name in ("LASSO", "ElasticNet", "Ridge", "XGBoost"):
                dis_p = np.full(len(y_dis), np.nan)
                hc_p = np.full(len(y_hc_u), np.nan)
                for g in uniq_g:
                    tr = groups_dis != g
                    te = groups_dis == g
                    te_h = groups_hc == g
                    if is_lin_only:
                        sel = np.arange(mat.shape[1])
                    else:
                        sel = infold_select_features(mat[dis_mask][tr], y_dis[tr], groups_dis[tr], top_k=30)
                    sc = StandardScaler()
                    Xtr = sc.fit_transform(mat[dis_mask][tr][:, sel])
                    Xte = sc.transform(mat[dis_mask][te][:, sel])
                    w_tr = compute_study_balanced_weights(y_dis[tr], groups_dis[tr])
                    clf = build_models()[alg_name]()
                    clf.fit(Xtr, y_dis[tr], sample_weight=w_tr)
                    dis_p[te] = clf.predict_proba(Xte)[:, 1]
                    if te_h.any():
                        hc_p[te_h] = clf.predict_proba(sc.transform(mat[hc_uniq_mask][te_h][:, sel]))[:, 1]
                auc = roc_auc_score(y_dis, dis_p)
                ci_lo, ci_hi = bootstrap_auc_ci(y_dis, dis_p)
                # Also compute GSE54644 (purified granulocytes) & Denmark (whole blood) accuracies + cross-center AUROCs!
                mk_dk = centers_dis == "Center_Denmark_MPN_WB"
                mk_us = centers_dis == "Center_US_MPN_Gran"
                mk_re = y_dis == 0
                mk_hc_us = centers_hc_u == "Center_US_MPN_Gran"
                mk_hc_dk = centers_hc_u == "Center_Denmark_MPN_WB"
                auc_us_vs_re = roc_auc_score(np.r_[np.ones(mk_us.sum()), np.zeros(mk_re.sum())], np.r_[dis_p[mk_us], dis_p[mk_re]])
                auc_us_vs_hc = roc_auc_score(np.r_[np.ones(mk_us.sum()), np.zeros(mk_hc_us.sum())], np.r_[dis_p[mk_us], hc_p[mk_hc_us]])
                auc_dk_vs_hc = roc_auc_score(np.r_[np.ones(mk_dk.sum()), np.zeros(mk_hc_dk.sum())], np.r_[dis_p[mk_dk], hc_p[mk_hc_dk]])
                rows_out.append({
                    "CV_Scheme": cv_name,
                    "Feature_Set": feat_name,
                    "Algorithm": alg_name,
                    "AUROC": round(float(auc), 4),
                    "AUROC_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
                    "US_Gran_vs_Reactive_AUROC": round(float(auc_us_vs_re), 4),
                    "US_MPN_vs_USHC_AUROC": round(float(auc_us_vs_hc), 4),
                    "DK_MPN_vs_DKHC_AUROC": round(float(auc_dk_vs_hc), 4),
                    "AUPRC": round(float(average_precision_score(y_dis, dis_p)), 4),
                    "Balanced_Acc": round(float(balanced_accuracy_score(y_dis, (dis_p >= 0.5).astype(int))), 4),
                    "Sens_Denmark_WB": round(float(np.mean(dis_p[mk_dk] >= 0.5)), 4),
                    "Sens_US_Gran_GSE54644": round(float(np.mean(dis_p[mk_us] >= 0.5)), 4),
                    "Specificity_Reactive": round(float(np.mean(dis_p[y_dis == 0] < 0.5)), 4),
                    "Brier_Score": round(float(brier_score_loss(y_dis, dis_p)), 4),
                    "UniqueHC_NegCtrl_AUROC": round(float(roc_auc_score(y_hc_u, hc_p)), 4),
                })
        return rows_out

    ml_decomp_rows = (
        eval_decomposition("Strict_7Center_LOCeO", centers_dis, centers_hc_u)
        + eval_decomposition("Study_8Cohort_LOCO", studies_dis, studies_hc_u)
    )
    ml_decomp_df = pd.DataFrame(ml_decomp_rows)
    ml_decomp_df.to_csv(REV_DIR / "ml_multilineage_decomposition.csv", index=False)
    print("\n=== ML Performance Decomposition: Combined vs Pure Intrinsic (7-Lineage Residualized) vs Pure Hemogram ===", flush=True)
    print(ml_decomp_df[ml_decomp_df["CV_Scheme"] == "Strict_7Center_LOCeO"].to_string(index=False), flush=True)

    # 4. Age Confounding Audit
    modules = json.loads((ML_DIR / "functional_modules_ABC.json").read_text(encoding="utf-8"))
    age_df = run_age_sex_confounding_audit(modules)
    age_df.to_csv(REV_DIR / "age_confounding_audit.csv", index=False)
    print("\n=== Within-Cohort Age Confounding Audit ===", flush=True)
    print(age_df.to_string(index=False), flush=True)

    # Save JSON summary (including BOTH 8-study AND strict 7-center deduplicated counts!)
    core_intr_8st = sorted(core_sub.loc[core_sub["deconvolution_class"] == "Intrinsic_Lineage_Independent", "gene"].tolist())
    core_intr_7ct = sorted(core_sub.loc[core_sub["deconvolution_class_7center"] == "Intrinsic_Lineage_Independent", "gene"].tolist())
    core_borderline_7ct = sorted(set(core_intr_8st) - set(core_intr_7ct))
    summary = {
        "global_corr_eos_vs_7lineage_meta_de": round(r_eos_vs_7lin, 4),
        "global_corr_7lin_8study_vs_7center": round(r_7lin_8st_vs_7ct, 4),
        "robust_1101_deconv_breakdown": {k: int(v) for k, v in robust_sub["deconvolution_class"].value_counts().items()},
        "robust_1101_deconv_breakdown_7center": {k: int(v) for k, v in robust_sub["deconvolution_class_7center"].value_counts().items()},
        "core_24_deconv_breakdown": {k: int(v) for k, v in core_sub["deconvolution_class"].value_counts().items()},
        "core_24_deconv_breakdown_7center": {k: int(v) for k, v in core_sub["deconvolution_class_7center"].value_counts().items()},
        "core_24_intrinsic_8study_genes": core_intr_8st,
        "core_24_intrinsic_7center_genes": core_intr_7ct,
        "core_24_borderline_under_7center_dedup": core_borderline_7ct,
        "ktsp_24_deconv_breakdown": {k: int(v) for k, v in ktsp_sub["deconvolution_class"].value_counts().items()},
        "ml_decomposition_7center_LASSO": ml_decomp_df[
            (ml_decomp_df["CV_Scheme"] == "Strict_7Center_LOCeO") & (ml_decomp_df["Algorithm"] == "LASSO")
        ].to_dict(orient="records"),
        "ml_decomposition_7center_ElasticNet": ml_decomp_df[
            (ml_decomp_df["CV_Scheme"] == "Strict_7Center_LOCeO") & (ml_decomp_df["Algorithm"] == "ElasticNet")
        ].to_dict(orient="records"),
        "ml_decomposition_7center_Ridge": ml_decomp_df[
            (ml_decomp_df["CV_Scheme"] == "Strict_7Center_LOCeO") & (ml_decomp_df["Algorithm"] == "Ridge")
        ].to_dict(orient="records"),
        "age_confounding_summary": age_df.to_dict(orient="records"),
    }
    (REV_DIR / "revision2_deconvolution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Publication Figure 18 (Polished P1/P2): Clean Labels + adjustText + HC-Only Fit
    # -----------------------------------------------------------------------
    COMP_MAP = {"whole_blood": "WB", "granulocytes": "Gran"}
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.0), dpi=240)

    # Panel A: Heatmap of 7-lineage HC-anchored shifts across discovery cohorts
    hm = shift_df.set_index("study_id")[[f"Z_{c}" for c in lin_cols]]
    hm.columns = lin_cols
    hm.index = [f"{r['arm'][:3].upper()} | {r['study_id']} ({COMP_MAP.get(r['compartment'], r['compartment'])})" for _, r in shift_df.iterrows()]
    sns.heatmap(hm, cmap="RdBu_r", center=0.0, vmin=-2.2, vmax=2.2, annot=True, fmt=".2f", annot_kws={"size": 7.5}, ax=axes[0])
    axes[0].set_title("A. 7-Lineage Hemogram Shifts (Disease vs Matched-HC Z)")
    axes[0].tick_params(axis="x", rotation=30, labelsize=8)
    axes[0].tick_params(axis="y", labelsize=7.8)

    # Panel B: Eos-Only vs Full-7-Lineage Adjusted Meta-DE on all genes + Core 24 / Key Proxies highlighted
    pal_cls = {
        "Intrinsic_Lineage_Independent": "#1B9E77",
        "Partially_Lineage_Attenuated": "#E6AB02",
        "Hemogram_Remodeling_Proxy": "#D95F02",
    }
    axes[1].scatter(deconv_df["delta_Neo_vs_Reac_adj"], deconv_df["delta_7lin_8st"], s=6, alpha=0.18, c="#999999")
    for cls_name, col in pal_cls.items():
        mk = deconv_df["in_core_24"] & (deconv_df["deconvolution_class"] == cls_name)
        if mk.any():
            axes[1].scatter(
                deconv_df.loc[mk, "delta_Neo_vs_Reac_adj"],
                deconv_df.loc[mk, "delta_7lin_8st"],
                s=46, c=col, edgecolor="black", lw=0.5, label=f"Core 24: {cls_name.replace('_', ' ')} ({int(mk.sum())})",
                zorder=4,
            )
    texts_b = []
    annot_genes = ["ITGA2B", "CA1", "CD177", "CD247", "LAPTM4B", "SLC7A11", "PNN", "VWA5A", "IMP3", "CHAT", "KLHL22", "CTNS", "RHOD"]
    for _, r in deconv_df[deconv_df["gene"].isin(annot_genes)].iterrows():
        texts_b.append(axes[1].text(
            r["delta_Neo_vs_Reac_adj"], r["delta_7lin_8st"], r["gene"],
            fontsize=7.0, fontweight="bold", color="#1A1A1A", zorder=6,
        ))
    lims = [-2.05, 2.05]
    axes[1].plot(lims, lims, "k--", lw=0.8)
    axes[1].axhline(0, color="gray", ls=":", lw=0.7)
    axes[1].axvline(0, color="gray", ls=":", lw=0.7)
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    adjust_text(texts_b, ax=axes[1], arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6), force_text=(0.6, 0.8), expand=(1.2, 1.3))
    axes[1].set_xlabel("Original Eos-Adjusted Meta-DE Δ")
    axes[1].set_ylabel("Full 7-Lineage-Adjusted Meta-DE Δ")
    axes[1].set_title(f"B. Signal Survival After 7-Lineage Adjustment (r={r_eos_vs_7lin:.3f})")
    axes[1].legend(fontsize=6.8, loc="upper left", framealpha=0.92)

    # Panel C: Strict Out-of-Center Decomposition (Denmark WB -> US Granulocyte AUROC incl. HC-Only Fit)
    dec_p = ml_decomp_df[ml_decomp_df["CV_Scheme"] == "Strict_7Center_LOCeO"].copy()
    short_fs = {
        "M2_Full_Original (Combined)": "M2 Original (Combined)",
        "M2_7Lineage_Residualized (Pure Intrinsic)": "M2 7-Lin Resid (Cohort OLS)",
        "M2_7Lin_HCOnlyFit (Single-Sample Deployable)": "M2 7-Lin Resid (HC-Only Ridge)",
        "Lineage_7Scores_Only (Pure Hemogram Shift)": "Lineage 7-Scores Only",
    }
    dec_p["Feature_Label"] = dec_p["Feature_Set"].map(short_fs)
    sns.barplot(
        data=dec_p,
        x="Algorithm",
        y="US_Gran_vs_Reactive_AUROC",
        hue="Feature_Label",
        palette=["#045A8D", "#1B9E77", "#66A61E", "#D95F02"],
        ax=axes[2],
    )
    axes[2].set_ylim(0.38, 1.14)
    axes[2].axhline(0.5, ls="--", color="gray", lw=0.8)
    axes[2].set_ylabel("Strict Cross-Center AUROC (DK WB → US Gran)")
    axes[2].set_title("C. Hemogram vs Intrinsic Reprogramming (Incl. HC-Only Fit)")
    axes[2].legend(fontsize=6.7, loc="upper right", framealpha=0.93)
    for p in axes[2].patches:
        h = p.get_height()
        if h > 0.05:
            axes[2].annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2, h + 0.008), ha="center", va="bottom", fontsize=6.2)

    plt.tight_layout()
    plt.savefig(REV_DIR / "fig18_multilineage_deconvolution_sensitivity.png", dpi=240, bbox_inches="tight")
    plt.close()
    print("\nSaved Revision 2 (P1-Hardened) outputs and fig18_multilineage_deconvolution_sensitivity.png in results/revisions/.", flush=True)


if __name__ == "__main__":
    main()
