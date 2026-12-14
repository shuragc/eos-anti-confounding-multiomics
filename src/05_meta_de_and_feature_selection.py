"""
05_meta_de_and_feature_selection.py
Stage 2: Eosinophil-Deconvolution-Adjusted Random-Effects Meta-DE,
Track 2 Biological Prior Module Assignment (Modules A / B / C),
and Stability-Constrained Core Gene Panel Selection (LASSO-Stability + Boruta-Shadow + mRMR).

Outputs:
- results/ml/meta_de_full_summary.csv
- results/ml/functional_modules_ABC.json
- results/ml/core_gene_panel_annotated.csv
- results/ml/fig4_meta_de_volcano_and_modules.png
- results/ml/fig5_stability_selection_and_panel_heatmap.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
PROC_T2 = ROOT / "data" / "processed" / "track2_eos_intrinsic"
PRIOR_PATH = ROOT / "data" / "raw" / "priors" / "andersen2015_prior.json"
ML_DIR = ROOT / "results" / "ml"
ML_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Vectorized Within-Study OLS (Unadjusted & Eosinophil-Covariate Adjusted)
# ---------------------------------------------------------------------------
def study_ols_effects(
    Y_samples_x_genes: np.ndarray,
    is_disease: np.ndarray,
    eos_cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standardize each gene within study (mean 0, sd 1) and fit OLS:
      Y_g ~ 1 + is_disease (+ eos_cov_z if provided).
    Returns (beta_disease, se_disease) of length n_genes.
    """
    n, p = Y_samples_x_genes.shape
    mu = np.mean(Y_samples_x_genes, axis=0, keepdims=True)
    sd = np.std(Y_samples_x_genes, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Yz = (Y_samples_x_genes - mu) / sd

    d = is_disease.astype(np.float64)
    if eos_cov is not None and np.isfinite(eos_cov).all() and np.std(eos_cov) > 1e-6:
        ez = (eos_cov - np.mean(eos_cov)) / np.std(eos_cov)
        X = np.column_stack([np.ones(n), d, ez])
    else:
        X = np.column_stack([np.ones(n), d])

    df_resid = max(n - X.shape[1], 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ (X.T @ Yz)  # (k, p)
    resid = Yz - X @ B
    sigma2 = np.sum(resid ** 2, axis=0) / df_resid
    var_b1 = np.maximum(sigma2 * XtX_inv[1, 1], 1e-8)
    return B[1], np.sqrt(var_b1)


# ---------------------------------------------------------------------------
# 2. Vectorized DerSimonian-Laird Random-Effects Meta-Analysis
# ---------------------------------------------------------------------------
def dersimonian_laird_meta(
    betas: np.ndarray,  # (k_studies, n_genes)
    ses: np.ndarray,    # (k_studies, n_genes)
) -> dict[str, np.ndarray]:
    """Vectorized DerSimonian-Laird random-effects meta-analysis across studies."""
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
    i2 = np.where(Q > 0, np.maximum(0.0, (Q - df) / Q) * 100.0, 0.0) if k > 1 else np.zeros(p)
    return {"mu": mu_re, "se": se_re, "z": z_re, "p": p_re, "tau2": tau2, "I2": i2}


# ---------------------------------------------------------------------------
# 3. Track 2 Biological Prior Scoring per Gene
# ---------------------------------------------------------------------------
def compute_track2_gene_priors(genes: list[str]) -> pd.DataFrame:
    """Compute gene-level biological prior effects across Track 2 cohorts."""
    priors = pd.DataFrame(index=genes)

    def load_t2(gse: str):
        ep = PROC_T2 / f"{gse}_expr.csv.gz"
        mp = PROC_T2 / f"{gse}_meta.csv"
        if not ep.exists() or not mp.exists():
            return None, None
        e = pd.read_csv(ep, index_col=0)
        m = pd.read_csv(mp)
        m["sample_id"] = m["sample_id"].astype(str)
        e.columns = [str(c) for c in e.columns]
        valid = [c for c in e.columns if c in set(m["sample_id"])]
        e = e[valid]
        m = m.drop_duplicates("sample_id").set_index("sample_id").loc[valid].reset_index()
        return e, m

    def diff_z(expr: pd.DataFrame, mask_pos: pd.Series, mask_neg: pd.Series) -> pd.Series:
        if mask_pos.sum() < 1 or mask_neg.sum() < 1:
            return pd.Series(np.nan, index=genes)
        d = expr.loc[:, mask_pos.values].mean(axis=1) - expr.loc[:, mask_neg.values].mean(axis=1)
        d = (d - d.mean()) / (d.std() + 1e-8)
        return d.reindex(genes)

    # BM 4-stage maturation: Immature (Stage I/II) vs Mature (Stage IV)
    e, m = load_t2("GSE229822")
    if e is not None:
        priors["t2_BM_Imm_vs_Mat"] = diff_z(e, m["group_std"].isin(["Stage_I", "Stage_II"]), m["group_std"] == "Stage_IV")

    # Multi-etiology purified reactive eosinophils vs HC
    e, m = load_t2("GSE65239")
    if e is not None:
        priors["t2_PurifiedEos_HER_vs_HC"] = diff_z(e, m["group_std"] == "reactive_purified_eos", m["is_hc"].astype(bool))

    # E1/E2 polarization vs E0
    e, m = load_t2("GSE243490")
    if e is not None:
        priors["t2_E2_vs_E0"] = diff_z(e, m["group_std"] == "eos_E2_IL4_IL33", m["group_std"] == "eos_E0_IL5")
        priors["t2_E1_vs_E0"] = diff_z(e, m["group_std"] == "eos_E1_IFNg_TNFa", m["group_std"] == "eos_E0_IL5")

    # Cytokine stimulation IL3/IL5/GMCSF vs unstim
    e, m = load_t2("GSE128027")
    if e is not None:
        priors["t2_Cytokine_Stim_vs_Ctrl"] = diff_z(e, ~m["is_hc"].astype(bool), m["is_hc"].astype(bool))

    # IL-4/IL-13/IL-33 eosinophils vs no cytokine
    e, m = load_t2("GSE282860")
    if e is not None:
        priors["t2_IL4_IL13_IL33_vs_Ctrl"] = diff_z(e, ~m["is_hc"].astype(bool), m["is_hc"].astype(bool))

    # Clonal MLN-FGFR1 / BCR-ABL CD34+ vs MIG
    e, m = load_t2("GSE15811")
    if e is not None:
        priors["t2_Clonal_FGFR1_vs_Ctrl"] = diff_z(e, m["group_std"] == "neoplastic_fgfr1_cd34", m["group_std"] == "healthy_cd34_ctrl")

    # Clonal FIP1L1::PDGFRA EOL-1 untreated vs imatinib-inhibited
    e, m = load_t2("GSE15237")
    if e is not None:
        priors["t2_Clonal_PDGFRA_TKI_Sens"] = diff_z(e, m["group_std"] == "eol1_untreated", m["group_std"] == "eol1_imatinib")

    # Clonal GATA1s eosinophil precursor vs shSC control
    e, m = load_t2("GSE56332")
    if e is not None:
        priors["t2_Clonal_GATA1s_vs_Ctrl"] = diff_z(e, m["group_std"] == "neoplastic_gata1s", m["group_std"] == "healthy_ctrl")

    # Composite biological axes
    reac_cols = [c for c in ["t2_PurifiedEos_HER_vs_HC", "t2_E2_vs_E0", "t2_E1_vs_E0", "t2_Cytokine_Stim_vs_Ctrl", "t2_IL4_IL13_IL33_vs_Ctrl"] if c in priors.columns]
    clon_cols = [c for c in ["t2_Clonal_FGFR1_vs_Ctrl", "t2_Clonal_PDGFRA_TKI_Sens", "t2_Clonal_GATA1s_vs_Ctrl"] if c in priors.columns]
    priors["t2_Reactive_Intrinsic_Score"] = priors[reac_cols].mean(axis=1, skipna=True) if reac_cols else np.nan
    priors["t2_Clonal_TK_Driver_Score"] = priors[clon_cols].mean(axis=1, skipna=True) if clon_cols else np.nan

    # Andersen 2015 epigenetic/WES prior
    andersen_genes: set[str] = set()
    if PRIOR_PATH.exists():
        pr = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
        andersen_genes = set(pr.get("top_differentially_methylated_genes", []) + pr.get("wes_somatic_mutated_ihes_genes", []))
    priors["in_Andersen2015_prior"] = priors.index.isin(andersen_genes)
    return priors


# ---------------------------------------------------------------------------
# 4. Stability Selection (LASSO-Bootstrap + Boruta-Shadow RF + mRMR)
# ---------------------------------------------------------------------------
def run_stability_and_mrmr(
    X_hca_dis: np.ndarray,
    y_dis: np.ndarray,
    studies_dis: np.ndarray,
    cand_genes: list[str],
    cand_idx: np.ndarray,
    module_map: dict[str, str],
    n_boot: int = 100,
    target_k: int = 24,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Study-balanced LASSO Stability Selection (100 bootstraps) +
    Boruta-style Shadow-Feature RF Importance + mRMR compression.
    """
    Xc = np.nan_to_num(X_hca_dis[:, cand_idx], nan=0.0)
    sc = StandardScaler()
    Xc_s = sc.fit_transform(Xc)
    n, m = Xc_s.shape

    # Study-balanced sample weights so each study contributes equally within its arm
    weights = np.ones(n, dtype=np.float64)
    for arm_val in (0, 1):
        arm_studies = np.unique(studies_dis[y_dis == arm_val])
        for st in arm_studies:
            mask = (y_dis == arm_val) & (studies_dis == st)
            weights[mask] = 1.0 / (len(arm_studies) * mask.sum())
    weights = weights * (n / weights.sum())

    # 1. LASSO Stability Selection (100 study-stratified bootstraps across 2 regularization strengths)
    rng = np.random.default_rng(42)
    sel_counts = np.zeros(m, dtype=np.float64)
    coef_sum = np.zeros(m, dtype=np.float64)
    unique_st = np.unique(studies_dis)
    st_indices = [np.where(studies_dis == st)[0] for st in unique_st]

    for b in range(n_boot):
        boot_idx = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in st_indices])
        Xb = Xc_s[boot_idx]
        yb = y_dis[boot_idx]
        wb = weights[boot_idx]
        C_val = 0.08 if b % 2 == 0 else 0.15
        clf = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C_val, max_iter=500, random_state=b)
        clf.fit(Xb, yb, sample_weight=wb)
        co = clf.coef_.ravel()
        sel_counts += (np.abs(co) > 1e-4).astype(np.float64)
        coef_sum += co

    lasso_freq = sel_counts / n_boot
    lasso_mean_coef = coef_sum / n_boot

    # 2. Boruta-style Shadow Feature Random Forest (20 shadow runs)
    n_runs = 20
    boruta_hits = np.zeros(m, dtype=np.float64)
    rf_imp_sum = np.zeros(m, dtype=np.float64)
    for r in range(n_runs):
        X_shadow = Xc_s.copy()
        for j in range(m):
            rng.shuffle(X_shadow[:, j])
        X_aug = np.hstack([Xc_s, X_shadow])
        rf = RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=4,
            n_jobs=-1, random_state=100 + r,
        )
        rf.fit(X_aug, y_dis, sample_weight=weights)
        imps = rf.feature_importances_
        real_imp = imps[:m]
        shadow_thresh = np.percentile(imps[m:], 95)
        boruta_hits += (real_imp > shadow_thresh).astype(np.float64)
        rf_imp_sum += real_imp

    boruta_rate = boruta_hits / n_runs
    rf_imp = rf_imp_sum / n_runs

    # 3. mRMR (Minimum Redundancy Maximum Relevance) on combined relevance score
    # Relevance = weighted point-biserial correlation with study-balanced labels + stability rank
    w_norm = weights / weights.sum()
    y_mean = np.sum(w_norm * y_dis)
    y_c = y_dis - y_mean
    y_sd = np.sqrt(np.sum(w_norm * y_c ** 2))
    rel = np.zeros(m)
    for j in range(m):
        xj = Xc_s[:, j]
        xm = np.sum(w_norm * xj)
        xc = xj - xm
        xsd = np.sqrt(np.sum(w_norm * xc ** 2)) + 1e-8
        rel[j] = abs(np.sum(w_norm * xc * y_c) / (xsd * y_sd))

    # Boost relevance with LASSO stability + Boruta confirmation
    composite_rel = 0.45 * (rel / (rel.max() + 1e-8)) + 0.35 * lasso_freq + 0.20 * boruta_rate
    corr_mat = np.abs(np.corrcoef(Xc_s, rowvar=False))
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)

    selected_pos: list[int] = []
    remaining = list(range(m))
    # Guarantee balanced biological representation across Modules A, B, C (at least 6 per module if available)
    mod_list = [module_map.get(g, "Other") for g in cand_genes]

    for step in range(min(target_k, m)):
        best_j = None
        best_score = -1e9
        for j in remaining:
            red = np.mean([corr_mat[j, s] for s in selected_pos]) if selected_pos else 0.0
            score = composite_rel[j] - 0.55 * red
            # Mild diversity bonus for underrepresented functional modules
            if step < 18:
                mod_counts = {mod: sum(1 for s in selected_pos if mod_list[s] == mod) for mod in set(mod_list)}
                if mod_counts.get(mod_list[j], 0) < 6 and mod_list[j] in ("Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"):
                    score += 0.12
            if score > best_score:
                best_score = score
                best_j = j
        if best_j is None:
            break
        selected_pos.append(best_j)
        remaining.remove(best_j)

    mrmr_rank = np.full(m, np.nan)
    for rk, pos in enumerate(selected_pos, start=1):
        mrmr_rank[pos] = rk

    stab_df = pd.DataFrame({
        "gene": cand_genes,
        "module": mod_list,
        "lasso_stability_freq": np.round(lasso_freq, 3),
        "lasso_mean_coef": np.round(lasso_mean_coef, 4),
        "boruta_confirm_rate": np.round(boruta_rate, 3),
        "rf_importance": np.round(rf_imp, 5),
        "weighted_abs_corr": np.round(rel, 4),
        "composite_score": np.round(composite_rel, 4),
        "mrmr_rank": mrmr_rank,
        "in_core_panel": ~np.isnan(mrmr_rank),
    }).sort_values(["in_core_panel", "mrmr_rank", "composite_score"], ascending=[False, True, False])

    core_panel = [cand_genes[i] for i in selected_pos]
    return stab_df, core_panel


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    npz = np.load(PROC_T1 / "unified_hc_discovery_matrices.npz", allow_pickle=True)
    genes = [str(g) for g in npz["genes"].tolist()]
    X_raw = npz["X_raw"].astype(np.float64)
    X_hca = npz["X_hca"].astype(np.float64)
    M_all = pd.read_csv(PROC_T1 / "unified_hc_discovery_meta.csv")
    M_all["is_hc"] = M_all["is_hc"].astype(bool)

    reactive_studies = sorted(M_all.loc[M_all["arm"] == "reactive", "study_id"].unique())
    neoplastic_studies = sorted(M_all.loc[M_all["arm"] == "neoplastic", "study_id"].unique())
    print(f"Running Eos-Adjusted Random-Effects Meta-DE across {len(reactive_studies)} Reactive vs {len(neoplastic_studies)} Neoplastic HC-anchored cohorts ({len(genes)} genes)...", flush=True)
    print(f"  Reactive studies:   {reactive_studies}", flush=True)
    print(f"  Neoplastic studies: {neoplastic_studies}", flush=True)

    # 1. Within-study OLS (both Eosinophil-adjusted and Unadjusted)
    def collect_arm_effects(studies: list[str], adjust_eos: bool):
        b_list, se_list = [], []
        for st in studies:
            idx = np.where(M_all["study_id"].to_numpy() == st)[0]
            Ys = X_raw[idx]
            is_dis = (~M_all.iloc[idx]["is_hc"].to_numpy(dtype=bool)).astype(np.float64)
            eos_c = M_all.iloc[idx]["eos_deconv_score"].to_numpy(dtype=np.float64) if adjust_eos else None
            b, se = study_ols_effects(Ys, is_dis, eos_cov=eos_c)
            b_list.append(b)
            se_list.append(se)
        return np.vstack(b_list), np.vstack(se_list)

    bR_adj, seR_adj = collect_arm_effects(reactive_studies, adjust_eos=True)
    bN_adj, seN_adj = collect_arm_effects(neoplastic_studies, adjust_eos=True)
    bR_raw, seR_raw = collect_arm_effects(reactive_studies, adjust_eos=False)
    bN_raw, seN_raw = collect_arm_effects(neoplastic_studies, adjust_eos=False)

    metaR_adj = dersimonian_laird_meta(bR_adj, seR_adj)
    metaN_adj = dersimonian_laird_meta(bN_adj, seN_adj)
    metaR_raw = dersimonian_laird_meta(bR_raw, seR_raw)
    metaN_raw = dersimonian_laird_meta(bN_raw, seN_raw)

    # Neoplastic vs Reactive contrast (adjusted)
    delta_adj = metaN_adj["mu"] - metaR_adj["mu"]
    se_delta_adj = np.sqrt(metaN_adj["se"] ** 2 + metaR_adj["se"] ** 2)
    z_delta_adj = delta_adj / np.maximum(se_delta_adj, 1e-8)
    p_delta_adj = 2.0 * stats.norm.sf(np.abs(z_delta_adj))
    _, q_delta_adj, _, _ = multipletests(p_delta_adj, method="fdr_bh")

    # Unadjusted contrast for sensitivity audit
    delta_raw = metaN_raw["mu"] - metaR_raw["mu"]
    se_delta_raw = np.sqrt(metaN_raw["se"] ** 2 + metaR_raw["se"] ** 2)
    z_delta_raw = delta_raw / np.maximum(se_delta_raw, 1e-8)
    p_delta_raw = 2.0 * stats.norm.sf(np.abs(z_delta_raw))
    _, q_delta_raw, _, _ = multipletests(p_delta_raw, method="fdr_bh")

    # Cross-study directional consistency
    # For Neoplastic-up genes (delta > 0): how many neoplastic studies > 0 and how many reactive studies <= 0?
    n_neo_pos = (bN_adj > 0).sum(axis=0)
    n_neo_neg = (bN_adj < 0).sum(axis=0)
    n_reac_pos = (bR_adj > 0).sum(axis=0)
    n_reac_neg = (bR_adj < 0).sum(axis=0)

    # Also compute per-study contrast sign consistency: mean(N_i) > mean(R_j) fraction across all pairs (i, j)
    pair_agree_up = np.mean([(bN_adj[i] > bR_adj[j]) for i in range(len(neoplastic_studies)) for j in range(len(reactive_studies))], axis=0)
    pair_consistency = np.where(delta_adj >= 0, pair_agree_up, 1.0 - pair_agree_up)

    corr_eos_adj = float(stats.pearsonr(delta_raw, delta_adj)[0])
    print(f"Correlation between Unadjusted vs Eos-Adjusted Meta-DE Delta: r = {corr_eos_adj:.4f}", flush=True)

    # 2. Track 2 biological prior annotation
    t2_priors = compute_track2_gene_priors(genes)

    res = pd.DataFrame({
        "gene": genes,
        "mu_Reactive_adj": metaR_adj["mu"],
        "se_Reactive_adj": metaR_adj["se"],
        "I2_Reactive": metaR_adj["I2"],
        "mu_Neoplastic_adj": metaN_adj["mu"],
        "se_Neoplastic_adj": metaN_adj["se"],
        "I2_Neoplastic": metaN_adj["I2"],
        "delta_Neo_vs_Reac_adj": delta_adj,
        "se_delta_adj": se_delta_adj,
        "z_delta_adj": z_delta_adj,
        "p_delta_adj": p_delta_adj,
        "fdr_delta_adj": q_delta_adj,
        "delta_Neo_vs_Reac_unadj": delta_raw,
        "fdr_delta_unadj": q_delta_raw,
        "n_neo_pos": n_neo_pos,
        "n_neo_neg": n_neo_neg,
        "n_reac_pos": n_reac_pos,
        "n_reac_neg": n_reac_neg,
        "cross_study_pair_consistency": pair_consistency,
    }).set_index("gene").join(t2_priors).reset_index()

    # Save per-study adjusted betas for forest plots / transparency
    for i, st in enumerate(reactive_studies):
        res[f"beta_R_{st}"] = np.round(bR_adj[i], 4)
    for i, st in enumerate(neoplastic_studies):
        res[f"beta_N_{st}"] = np.round(bN_adj[i], 4)

    # 3. Assign 3 Interpretable Functional Modules (A / B / C)
    sig_mask = (res["fdr_delta_adj"] < 0.05) & (res["delta_Neo_vs_Reac_adj"].abs() >= 0.35) & (res["cross_study_pair_consistency"] >= 0.72)
    res["is_robust_meta_de"] = sig_mask

    def assign_module(row: pd.Series) -> str:
        if not row["is_robust_meta_de"]:
            return "Background"
        if row["delta_Neo_vs_Reac_adj"] < 0:
            return "Module_A_Reactive"
        # Neoplastic-elevated: separate BM Immature / Maturation-Arrest (Module C) vs Clonal Proliferation / TK (Module B)
        bm_imm = row.get("t2_BM_Imm_vs_Mat", np.nan)
        clon_tk = row.get("t2_Clonal_TK_Driver_Score", np.nan)
        if np.isfinite(bm_imm) and bm_imm >= 0.45:
            return "Module_C_BM_Immature"
        if np.isfinite(clon_tk) and clon_tk >= 0.20:
            return "Module_B_Clonal_TK"
        # Secondary tie-breaker between B and C
        if np.isfinite(bm_imm) and bm_imm > 0.25 and (not np.isfinite(clon_tk) or bm_imm > clon_tk + 0.3):
            return "Module_C_BM_Immature"
        return "Module_B_Clonal_TK"

    res["functional_module"] = res.apply(assign_module, axis=1)
    mod_counts = res["functional_module"].value_counts().to_dict()
    print(f"Robust Meta-DE genes (FDR<0.05, |delta|>=0.35, pair_cons>=0.72): {int(sig_mask.sum())}", flush=True)
    print(f"  Module breakdown: {mod_counts}", flush=True)

    # Check overlap with Andersen 2015 epigenetic prior
    and_sub = res[res["in_Andersen2015_prior"]]
    print(f"\nAndersen 2015 Epigenetic/WES Prior genes present in Track 1 ({len(and_sub)}):", flush=True)
    if not and_sub.empty:
        print(and_sub[["gene", "delta_Neo_vs_Reac_adj", "fdr_delta_adj", "cross_study_pair_consistency", "functional_module"]].to_string(index=False), flush=True)

    res.to_csv(ML_DIR / "meta_de_full_summary.csv", index=False)

    # Export clean module gene lists (top 50 per module by |z_delta_adj| for downstream AUCell / GSVA / scRNA scoring)
    modules_json: dict[str, list[str]] = {}
    for mod in ["Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]:
        sub_m = res[res["functional_module"] == mod].sort_values("z_delta_adj", key=np.abs, ascending=False)
        modules_json[mod] = sub_m["gene"].head(50).tolist()
        modules_json[f"{mod}_all"] = sub_m["gene"].tolist()
    (ML_DIR / "functional_modules_ABC.json").write_text(json.dumps(modules_json, indent=2), encoding="utf-8")

    # 4. Select candidate pool (up to 60 top genes per module = ~150-180 candidates) for Stability + Boruta + mRMR
    cand_parts = []
    for mod in ["Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]:
        sub_m = res[res["functional_module"] == mod].sort_values("z_delta_adj", key=np.abs, ascending=False)
        cand_parts.append(sub_m.head(60))
    cand_df = pd.concat(cand_parts, ignore_index=True)
    cand_genes = cand_df["gene"].tolist()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    cand_idx = np.array([gene_to_idx[g] for g in cand_genes], dtype=int)
    mod_map = dict(zip(cand_df["gene"], cand_df["functional_module"]))

    dis_mask = ~M_all["is_hc"].to_numpy(dtype=bool)
    X_hca_dis = X_hca[dis_mask]
    y_dis = (M_all.loc[dis_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_dis = M_all.loc[dis_mask, "study_id"].to_numpy()

    print(f"\nRunning 100x LASSO Stability + 20x Boruta-Shadow RF + mRMR on {len(cand_genes)} candidate genes...", flush=True)
    stab_df, core_panel = run_stability_and_mrmr(
        X_hca_dis, y_dis, studies_dis, cand_genes, cand_idx, mod_map, n_boot=100, target_k=24
    )

    # Merge Meta-DE + Track 2 annotations onto stability table
    panel_full = stab_df.merge(
        res[[
            "gene", "delta_Neo_vs_Reac_adj", "fdr_delta_adj", "cross_study_pair_consistency",
            "t2_BM_Imm_vs_Mat", "t2_Reactive_Intrinsic_Score", "t2_Clonal_TK_Driver_Score", "in_Andersen2015_prior",
        ]],
        on="gene",
        how="left",
    )
    panel_full.to_csv(ML_DIR / "candidate_stability_selection.csv", index=False)
    core_df = panel_full[panel_full["in_core_panel"]].sort_values("mrmr_rank")
    core_df.to_csv(ML_DIR / "core_gene_panel_annotated.csv", index=False)

    print(f"\n=== Locked 24-Gene Core Diagnostic Panel (Modules A / B / C) ===", flush=True)
    print(core_df[["mrmr_rank", "gene", "module", "delta_Neo_vs_Reac_adj", "fdr_delta_adj", "lasso_stability_freq", "boruta_confirm_rate", "t2_BM_Imm_vs_Mat", "t2_Clonal_TK_Driver_Score"]].to_string(index=False), flush=True)

    # 5. Figures
    # Fig 4: Volcano + Unadjusted-vs-EosAdjusted Sensitivity + Module Breakdown
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=160)
    neglog10p = -np.log10(np.clip(res["fdr_delta_adj"].to_numpy(), 1e-50, 1.0))
    pal = {
        "Background": "#D0D0D0",
        "Module_A_Reactive": "#2B8CBE",
        "Module_B_Clonal_TK": "#E34A33",
        "Module_C_BM_Immature": "#8856A7",
    }
    for mod in ["Background", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]:
        mk = res["functional_module"] == mod
        axes[0].scatter(
            res.loc[mk, "delta_Neo_vs_Reac_adj"],
            neglog10p[mk],
            s=8 if mod == "Background" else 18,
            alpha=0.35 if mod == "Background" else 0.85,
            c=pal[mod],
            label=f"{mod} ({int(mk.sum())})",
        )
    # Annotate top core panel genes
    core_set = set(core_panel)
    for _, r in res[res["gene"].isin(core_set)].head(16).iterrows():
        yval = -np.log10(max(float(r["fdr_delta_adj"]), 1e-50))
        axes[0].annotate(r["gene"], (r["delta_Neo_vs_Reac_adj"], yval), fontsize=6.5, alpha=0.9)
    axes[0].axvline(-0.35, ls="--", lw=0.8, color="gray")
    axes[0].axvline(0.35, ls="--", lw=0.8, color="gray")
    axes[0].axhline(-np.log10(0.05), ls="--", lw=0.8, color="gray")
    axes[0].set_xlabel("Meta-DE Effect Size Δ (Neoplastic − Reactive, Eos-Adjusted)")
    axes[0].set_ylabel("-log10(BH-FDR)")
    axes[0].set_title("Random-Effects Meta-DE Volcano & Functional Modules")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # Panel B: Unadjusted vs Eos-Deconvolution-Adjusted Meta-DE correlation
    axes[1].scatter(res["delta_Neo_vs_Reac_unadj"], res["delta_Neo_vs_Reac_adj"], s=6, alpha=0.25, c="#555555")
    for mod in ["Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]:
        mk = res["gene"].isin(core_set) & (res["functional_module"] == mod)
        axes[1].scatter(res.loc[mk, "delta_Neo_vs_Reac_unadj"], res.loc[mk, "delta_Neo_vs_Reac_adj"], s=32, c=pal[mod], label=mod)
    lims = [min(res["delta_Neo_vs_Reac_unadj"].min(), -2.0), max(res["delta_Neo_vs_Reac_unadj"].max(), 2.0)]
    axes[1].plot(lims, lims, "k--", lw=0.8)
    axes[1].set_xlabel("Unadjusted Meta-DE Δ (Neoplastic − Reactive)")
    axes[1].set_ylabel("Eos-Deconvolution-Adjusted Meta-DE Δ")
    axes[1].set_title(f"Confounding Audit: Effect Survival Post-Deconvolution (r={corr_eos_adj:.3f})")
    axes[1].legend(fontsize=7.5)

    # Panel C: Track 2 Biological Axis Separation of Modules A/B/C
    m_sub = res[res["functional_module"] != "Background"].copy()
    sns.scatterplot(
        data=m_sub,
        x="t2_BM_Imm_vs_Mat",
        y="t2_Clonal_TK_Driver_Score",
        hue="functional_module",
        palette=pal,
        s=22,
        alpha=0.75,
        ax=axes[2],
    )
    axes[2].axvline(0.45, ls="--", lw=0.8, color="gray")
    axes[2].axhline(0.20, ls="--", lw=0.8, color="gray")
    axes[2].set_xlabel("Track 2 BM Maturation Axis (GSE229822 Stage I–II vs IV)")
    axes[2].set_ylabel("Track 2 Clonal TK Driver Axis (FGFR1/PDGFRA/GATA1s)")
    axes[2].set_title("Track 2 Biological Prior Decoupling of Modules A / B / C")
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(ML_DIR / "fig4_meta_de_volcano_and_modules.png")
    plt.close()

    # Fig 5: Stability Selection Barplot + Per-Study Effect Heatmap of 24-Gene Core Panel
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.35]})
    cd = core_df.sort_values("delta_Neo_vs_Reac_adj")
    colors = [pal[m] for m in cd["module"]]
    y_pos = np.arange(len(cd))
    axes[0].barh(y_pos - 0.18, cd["lasso_stability_freq"], height=0.34, color=colors, alpha=0.9, label="LASSO Stability Freq (100x)")
    axes[0].barh(y_pos + 0.18, cd["boruta_confirm_rate"], height=0.34, color="#333333", alpha=0.55, label="Boruta-Shadow Confirm Rate")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(cd["gene"], fontsize=8.5)
    axes[0].set_xlabel("Selection Stability Frequency (0–1)")
    axes[0].set_title("Core 24-Gene Panel: Multi-Algorithm Stability")
    axes[0].legend(fontsize=8, loc="lower right")

    study_cols = [f"beta_R_{st}" for st in reactive_studies] + [f"beta_N_{st}" for st in neoplastic_studies]
    hm_df = res.set_index("gene").loc[cd["gene"], study_cols].copy()
    hm_df.columns = [c.replace("beta_R_", "R: ").replace("beta_N_", "N: ") for c in hm_df.columns]
    sns.heatmap(hm_df, cmap="RdBu_r", center=0.0, vmin=-1.8, vmax=1.8, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=axes[1])
    axes[1].set_title("Within-Study Eos-Adjusted Effect Size (Disease vs Matched-HC)")
    axes[1].set_yticklabels(hm_df.index, rotation=0, fontsize=8.5)
    plt.xticks(rotation=30, ha="right", fontsize=8)

    plt.tight_layout()
    plt.savefig(ML_DIR / "fig5_stability_selection_and_panel_heatmap.png")
    plt.close()
    print("Saved Fig 4 & Fig 5 in results/ml/.", flush=True)


if __name__ == "__main__":
    main()
