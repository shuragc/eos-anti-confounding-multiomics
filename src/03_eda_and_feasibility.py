"""
03_eda_and_feasibility.py
Stage 1 Cross-Cohort Standardization, Ablation Matrix Construction (M0/M1/M2/M3),
Causal Eosinophil Proportion Deconvolution, and Batch-Leakage Negative-Control Audit.

Implements the Methodological Safeguards from Study_Design_Bulk_ML_and_scRNA_Validation.md:
1. Gene intersection audit across Track 1 (Whole Blood / Granulocyte) and Track 2 (Purified Eos).
2. Builds 4 parallel cross-cohort expression representations on HC-anchored discovery cohorts:
   - M0: Raw log2 merged (uncorrected baseline)
   - M1: Empirical Bayes Parametric ComBat (Johnson et al., Biostatistics 2007)
   - M2: Within-Study Healthy-Anchored Robust Z-score (median / MAD of study-matched HC)
   - M3: Platform-Free Within-Sample Percentile Rank + Single-Sample Pathway Activity (UCell-rank)
3. Derives and validates a Causal Blood Eosinophil Deconvolution Covariate (EOS_Score) from
   anti-IL5Ra (GSE148725) + anti-IL5 (GSE334345) depletion paired with BM Stage IV (GSE229822)
   and canonical eosinophil markers.
4. Executes the Healthy-Control Negative-Control Leakage Test (HC_reactive_study vs HC_neoplastic_study)
   and preliminary Leave-One-Cohort-Out (LOCO) feasibility audit across M0/M1/M2/M3.
5. Saves clean unified tensors for Stage 2 Meta-DE & Stage 3 Multi-Algorithm ML Benchmarking.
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
PROC_T2 = ROOT / "data" / "processed" / "track2_eos_intrinsic"
PRIOR_PATH = ROOT / "data" / "raw" / "priors" / "andersen2015_prior.json"
EDA_DIR = ROOT / "results" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# Canonical curated gene sets (human HGNC)
CORE_EOS_MARKERS = [
    "CLC", "PRG2", "EPX", "RNASE2", "RNASE3", "IL5RA", "CCR3",
    "SIGLEC8", "SYNE1", "SMPD3", "ALOX15", "GATA1", "CEBPE", "PTGDR2", "HRH4",
]

CURATED_PATHWAYS: dict[str, list[str]] = {
    "Core_Eos_Lineage": CORE_EOS_MARKERS,
    "JAK_STAT5_Axis": [
        "JAK2", "STAT5A", "STAT5B", "CISH", "SOCS1", "SOCS2", "SOCS3", "PIM1", "PIM2",
        "BCL2L1", "CCND2", "OSM", "MYC", "CSF2RB", "IL3RA", "IL5RA", "MPL", "EPOR",
    ],
    "MYC_CellCycle_Prolif": [
        "MYC", "MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "CCNA2", "BIRC5", "PCNA",
        "MCM2", "MCM4", "MCM6", "E2F1", "TYMS", "RRM2", "UBE2C", "NUSAP1", "CDC20",
    ],
    "Type2_Reactive_Axis": [
        "IL4R", "IL1RL1", "PTGDR2", "CCR3", "ALOX15", "POSTN", "CCL26", "CCL24",
        "CLC", "SIGLEC8", "FCER1A", "HDC", "GATA3", "STAT6", "IL13RA1", "CD69",
    ],
    "IFN_Inflammatory_Axis": [
        "STAT1", "IRF1", "IRF7", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1",
        "CXCL10", "GBP1", "GBP2", "GBP5", "SOCS1", "CD274", "IDO1", "NFKB1", "NFKB2",
    ],
    "HSPC_Immature_Myeloid": [
        "CD34", "KIT", "GATA2", "MPO", "ELANE", "AZU1", "PRTN3", "CTSG", "MS4A3",
        "PROM1", "HLF", "HOXA9", "MEIS1", "FLT3", "CD38", "SOX4", "CDK6", "ERG",
    ],
    "Granule_Degranulation": [
        "PRG2", "PRG3", "EPX", "RNASE2", "RNASE3", "CLC", "ECP", "EDN", "MBP",
        "LAMP1", "CD63", "RAB27A", "VAMP2", "VAMP7", "STX4", "SNAP23", "SYNE1", "SMPD3",
    ],
}


# ---------------------------------------------------------------------------
# 1. Data Loader
# ---------------------------------------------------------------------------
def load_processed_track(proc_dir: Path) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    out = {}
    for ef in sorted(proc_dir.glob("*_expr.csv.gz")):
        gse = ef.name.replace("_expr.csv.gz", "")
        mf = proc_dir / f"{gse}_meta.csv"
        if not mf.exists():
            continue
        expr = pd.read_csv(ef, index_col=0)
        meta = pd.read_csv(mf)
        meta["sample_id"] = meta["sample_id"].astype(str)
        expr.columns = [str(c) for c in expr.columns]
        valid = [c for c in expr.columns if c in set(meta["sample_id"])]
        if len(valid) >= 2:
            expr = expr[valid]
            meta = meta.drop_duplicates("sample_id").set_index("sample_id").loc[valid].reset_index()
            out[gse] = (expr, meta)
    return out


# ---------------------------------------------------------------------------
# 2. Exact Empirical Bayes Parametric ComBat (Johnson et al., 2007)
# ---------------------------------------------------------------------------
def combat_parametric(X_samples_x_genes: np.ndarray, batch_labels: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy Empirical Bayes parametric ComBat (Johnson et al., Biostatistics 2007)
    without clinical label design columns (strictly unsupervised across batches).
    Input shape: (n_samples, n_genes) -> returns adjusted (n_samples, n_genes).
    """
    dat = X_samples_x_genes.T.astype(np.float64)  # (n_genes, n_samples)
    n_genes, n_samples = dat.shape
    batches = np.unique(batch_labels)
    if len(batches) < 2:
        return X_samples_x_genes.copy()

    batch_indices = [np.where(batch_labels == b)[0] for b in batches]
    n_batches = len(batches)
    n_per_batch = np.array([len(idx) for idx in batch_indices], dtype=np.float64)

    # Grand mean & pooled variance per gene
    grand_mean = np.mean(dat, axis=1, keepdims=True)
    var_pooled = np.var(dat, axis=1, ddof=0, keepdims=True)
    var_pooled = np.where(var_pooled < 1e-8, 1e-8, var_pooled)
    sd_pooled = np.sqrt(var_pooled)

    # Standardize data
    s_data = (dat - grand_mean) / sd_pooled

    # Batch-wise mean (gamma_hat) and variance (delta_hat)
    gamma_hat = np.zeros((n_batches, n_genes), dtype=np.float64)
    delta_hat = np.zeros((n_batches, n_genes), dtype=np.float64)
    for i, idx in enumerate(batch_indices):
        sub = s_data[:, idx]
        gamma_hat[i] = np.mean(sub, axis=1)
        v = np.var(sub, axis=1, ddof=1) if len(idx) > 1 else np.ones(n_genes)
        delta_hat[i] = np.where(v < 1e-6, 1e-6, v)

    # Empirical Bayes prior hyperparameters
    gamma_bar = np.mean(gamma_hat, axis=1)
    t2 = np.var(gamma_hat, axis=1, ddof=1)
    t2 = np.where(t2 < 1e-6, 1e-6, t2)

    m_delta = np.mean(delta_hat, axis=1)
    s2_delta = np.var(delta_hat, axis=1, ddof=1)
    s2_delta = np.where(s2_delta < 1e-6, 1e-6, s2_delta)
    a_prior = (2.0 * s2_delta + m_delta ** 2) / s2_delta
    b_prior = (m_delta * s2_delta + m_delta ** 3) / s2_delta

    # Iterative EB posterior estimation (gamma_star, delta_star)
    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.zeros_like(delta_hat)
    for i, idx in enumerate(batch_indices):
        sub = s_data[:, idx]
        n_i = float(len(idx))
        g_old = gamma_hat[i].copy()
        d_old = delta_hat[i].copy()
        for _ in range(100):
            g_new = (n_i * t2[i] * gamma_hat[i] + d_old * gamma_bar[i]) / (n_i * t2[i] + d_old)
            sum2 = np.sum((sub - g_new[:, None]) ** 2, axis=1)
            d_new = (0.5 * sum2 + b_prior[i]) / (0.5 * n_i + a_prior[i] - 1.0)
            d_new = np.maximum(d_new, 1e-6)
            diff = max(
                float(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-6))),
                float(np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-6))),
            )
            g_old, d_old = g_new, d_new
            if diff < 1e-4:
                break
        gamma_star[i] = g_old
        delta_star[i] = d_old

    # Apply batch correction
    adj = s_data.copy()
    for i, idx in enumerate(batch_indices):
        adj[:, idx] = (s_data[:, idx] - gamma_star[i][:, None]) / np.sqrt(delta_star[i][:, None])

    bayes_data = adj * sd_pooled + grand_mean
    return bayes_data.T


# ---------------------------------------------------------------------------
# 3. HC-Anchored Robust Z-Score & Within-Sample Rank / Pathway Scorer
# ---------------------------------------------------------------------------
def hc_anchor_transform(expr: pd.DataFrame, is_hc: pd.Series) -> pd.DataFrame:
    """Standardize every gene strictly relative to within-study matched healthy controls."""
    hc_sub = expr.loc[:, is_hc.values]
    med = hc_sub.median(axis=1)
    mad = (hc_sub.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    std_fallback = hc_sub.std(axis=1)
    scale = mad.where(mad > 0.1, std_fallback).where(lambda s: s > 0.1, 1.0)
    return expr.sub(med, axis=0).div(scale, axis=0).clip(-6.0, 6.0)


def rank_score_signature(expr: pd.DataFrame, genes: list[str]) -> pd.Series:
    """Platform-invariant within-sample percentile rank mean (0 to 1) for a gene set."""
    present = [g for g in genes if g in expr.index]
    if len(present) < 2:
        return pd.Series(np.nan, index=expr.columns)
    ranks = expr.rank(axis=0, pct=True)
    return ranks.loc[present].mean(axis=0, skipna=True)


def rank_score_from_ranked_matrix(ranks: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [g for g in genes if g in ranks.index]
    if len(present) < 2:
        return pd.Series(np.nan, index=ranks.columns)
    return ranks.loc[present].mean(axis=0, skipna=True)


# ---------------------------------------------------------------------------
# 4. Derive Empirical Biological Anchors & Causal Eosinophil Deconvolution Set
# ---------------------------------------------------------------------------
def derive_biological_anchors(t1: dict, t2: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Derive empirical gene sets from Track 1 causal depletion & Track 2 purified eos/driver cohorts."""
    anchors: dict[str, list[str]] = {k: list(v) for k, v in CURATED_PATHWAYS.items()}

    # 1. Causal anti-IL5Ra (benralizumab, GSE148725) depletion genes (paired pre vs post)
    benra_genes: list[str] = []
    if "GSE148725" in t1:
        expr, meta = t1["GSE148725"]
        pre = meta["group_std"] == "reactive_pre_benralizumab"
        post = meta["group_std"] == "reactive_post_benralizumab"
        if pre.sum() >= 5 and post.sum() >= 5:
            diff = expr.loc[:, pre.values].mean(axis=1) - expr.loc[:, post.values].mean(axis=1)
            benra_genes = diff.dropna().sort_values(ascending=False).head(50).index.tolist()
            anchors["Causal_Benra_Depleted50"] = benra_genes

    # 2. Causal anti-IL5 (mepolizumab, GSE334345) depletion genes (baseline vs post)
    mepo_genes: list[str] = []
    if "GSE334345" in t1:
        expr, meta = t1["GSE334345"]
        pre = meta["group_std"] == "reactive_pre_mepolizumab"
        post = meta["group_std"] == "reactive_post_mepolizumab"
        if pre.sum() >= 5 and post.sum() >= 5:
            diff = expr.loc[:, pre.values].mean(axis=1) - expr.loc[:, post.values].mean(axis=1)
            mepo_genes = diff.dropna().sort_values(ascending=False).head(50).index.tolist()
            anchors["Causal_Mepo_Depleted50"] = mepo_genes

    # 3. BM 4-stage maturation: Immature (Stage I+II) vs Mature (Stage IV) from GSE229822
    bm_mat_genes: list[str] = []
    if "GSE229822" in t2:
        expr, meta = t2["GSE229822"]
        st_imm = meta["group_std"].isin(["Stage_I", "Stage_II"])
        st_mat = meta["group_std"].isin(["Stage_IV"])
        if st_imm.sum() >= 2 and st_mat.sum() >= 2:
            diff = expr.loc[:, st_imm.values].mean(axis=1) - expr.loc[:, st_mat.values].mean(axis=1)
            anchors["BM_Immature_StageI_II_50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()
            bm_mat_genes = diff.dropna().sort_values(ascending=True).head(50).index.tolist()
            anchors["BM_Mature_StageIV_50"] = bm_mat_genes

    # 4. Multi-etiology purified reactive blood eosinophils (GSE65239: HE_R vs HC)
    if "GSE65239" in t2:
        expr, meta = t2["GSE65239"]
        dis = meta["group_std"] == "reactive_purified_eos"
        hc = meta["is_hc"]
        if dis.sum() >= 3 and hc.sum() >= 2:
            diff = expr.loc[:, dis.values].mean(axis=1) - expr.loc[:, hc.values].mean(axis=1)
            anchors["PurifiedEos_MultiEtiology_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()

    # 5. E1 vs E2 human eosinophil polarization from GSE243490
    if "GSE243490" in t2:
        expr, meta = t2["GSE243490"]
        e1 = meta["group_std"] == "eos_E1_IFNg_TNFa"
        e2 = meta["group_std"] == "eos_E2_IL4_IL33"
        if e1.sum() >= 2 and e2.sum() >= 2:
            diff = expr.loc[:, e2.values].mean(axis=1) - expr.loc[:, e1.values].mean(axis=1)
            anchors["Eos_E2_Type2_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()
            anchors["Eos_E1_Type1_Up50"] = diff.dropna().sort_values(ascending=True).head(50).index.tolist()

    # 6. Cytokine activation (IL-3/IL-5/GM-CSF in GSE128027)
    if "GSE128027" in t2:
        expr, meta = t2["GSE128027"]
        stim = ~meta["is_hc"]
        ctrl = meta["is_hc"]
        if stim.sum() >= 3 and ctrl.sum() >= 3:
            diff = expr.loc[:, stim.values].mean(axis=1) - expr.loc[:, ctrl.values].mean(axis=1)
            anchors["Eos_Cytokine_IL3_IL5_GMCSF_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()

    # 7. IL-4/IL-13/IL-33 eosinophils (GSE282860)
    if "GSE282860" in t2:
        expr, meta = t2["GSE282860"]
        stim = ~meta["is_hc"]
        ctrl = meta["is_hc"]
        if stim.sum() >= 3 and ctrl.sum() >= 2:
            diff = expr.loc[:, stim.values].mean(axis=1) - expr.loc[:, ctrl.values].mean(axis=1)
            anchors["Eos_IL4_IL13_IL33_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()

    # 8. MLN-FGFR1 oncogenic CD34+ program (GSE15811)
    if "GSE15811" in t2:
        expr, meta = t2["GSE15811"]
        fgfr = meta["group_std"] == "neoplastic_fgfr1_cd34"
        ctrl = meta["group_std"] == "healthy_cd34_ctrl"
        if fgfr.sum() >= 2 and ctrl.sum() >= 2:
            diff = expr.loc[:, fgfr.values].mean(axis=1) - expr.loc[:, ctrl.values].mean(axis=1)
            anchors["Clonal_MLN_FGFR1_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()

    # 9. FIP1L1::PDGFRA TKI-sensitive program (GSE15237: EOL-1 untreated vs imatinib)
    if "GSE15237" in t2:
        expr, meta = t2["GSE15237"]
        unt = meta["group_std"] == "eol1_untreated"
        ima = meta["group_std"] == "eol1_imatinib"
        if unt.sum() >= 1 and ima.sum() >= 1:
            diff = expr.loc[:, unt.values].mean(axis=1) - expr.loc[:, ima.values].mean(axis=1)
            anchors["Clonal_PDGFRA_ImatinibSens_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()

    # 10. GATA1s clonal eosinophil precursor program (GSE56332)
    if "GSE56332" in t2:
        expr, meta = t2["GSE56332"]
        g1s = meta["group_std"] == "neoplastic_gata1s"
        ctrl = meta["group_std"] == "healthy_ctrl"
        if g1s.sum() >= 2 and ctrl.sum() >= 2:
            diff = expr.loc[:, g1s.values].mean(axis=1) - expr.loc[:, ctrl.values].mean(axis=1)
            anchors["Clonal_GATA1s_Precursor_Up50"] = diff.dropna().sort_values(ascending=False).head(50).index.tolist()

    # 11. Andersen 2015 epigenetic & WES clonal prior
    if PRIOR_PATH.exists():
        pr = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
        anchors["Andersen2015_Epigenetic_Prior"] = sorted(
            set(pr.get("top_differentially_methylated_genes", []) + pr.get("wes_somatic_mutated_ihes_genes", []))
        )

    # Construct High-Specificity Causal Blood Eosinophil Deconvolution Signature
    # Consensus: Core markers + Top-20 Benralizumab-depleted + Intersection(Benra, Mepo)
    overlap_bm = sorted(set(benra_genes) & set(mepo_genes))
    causal_eos_sig = sorted(set(CORE_EOS_MARKERS) | set(benra_genes[:20]) | set(overlap_bm))
    anchors["Causal_Eos_Deconv_Signature"] = causal_eos_sig

    (EDA_DIR / "derived_biological_anchors.json").write_text(
        json.dumps(anchors, indent=2), encoding="utf-8"
    )
    return anchors, causal_eos_sig


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t1 = load_processed_track(PROC_T1)
    t2 = load_processed_track(PROC_T2)
    print(f"Loaded {len(t1)} Track 1 cohorts and {len(t2)} Track 2 cohorts.", flush=True)

    # 1. Derive biological anchors & causal eosinophil deconvolution signature
    anchors, causal_eos_sig = derive_biological_anchors(t1, t2)
    print(f"Derived {len(anchors)} biological anchor gene sets; Causal Eos Deconv Signature = {len(causal_eos_sig)} genes.", flush=True)
    print(f"  Causal Eos Signature sample: {causal_eos_sig[:20]}", flush=True)

    # 2. Compute per-sample Causal Eosinophil Deconvolution Score (EOS_Score) across ALL Track 1 & Track 2
    eos_rows = []
    for track_name, dset in [("track1_bulk", t1), ("track2_eos_intrinsic", t2)]:
        for gse, (expr, meta) in dset.items():
            ranks = expr.rank(axis=0, pct=True)
            eos_s = rank_score_from_ranked_matrix(ranks, causal_eos_sig)
            core_s = rank_score_from_ranked_matrix(ranks, CORE_EOS_MARKERS)
            for sid, grp, is_hc, arm in zip(meta["sample_id"], meta["group_std"], meta["is_hc"], meta["arm"]):
                eos_rows.append({
                    "track": track_name,
                    "study_id": gse,
                    "sample_id": sid,
                    "arm": arm,
                    "group_std": grp,
                    "is_hc": bool(is_hc),
                    "eos_deconv_score": round(float(eos_s.get(sid, np.nan)), 5),
                    "core_eos_score": round(float(core_s.get(sid, np.nan)), 5),
                })
    eos_df = pd.DataFrame(eos_rows)
    eos_df.to_csv(PROC_T1 / "eos_deconv_scores.csv", index=False)

    # Validate EOS_Score on Benralizumab (GSE148725) & Mepolizumab (GSE334345) depletion
    deconv_val = []
    for gse, g_pre, g_post in [
        ("GSE148725", "reactive_pre_benralizumab", "reactive_post_benralizumab"),
        ("GSE334345", "reactive_pre_mepolizumab", "reactive_post_mepolizumab"),
    ]:
        sub = eos_df[eos_df["study_id"] == gse]
        v_pre = sub.loc[sub["group_std"] == g_pre, "eos_deconv_score"].dropna()
        v_post = sub.loc[sub["group_std"] == g_post, "eos_deconv_score"].dropna()
        if len(v_pre) >= 3 and len(v_post) >= 3:
            stat, pval = stats.mannwhitneyu(v_pre, v_post, alternative="greater")
            deconv_val.append({
                "study_id": gse,
                "pre_mean": round(float(v_pre.mean()), 4),
                "post_mean": round(float(v_post.mean()), 4),
                "delta": round(float(v_pre.mean() - v_post.mean()), 4),
                "mannwhitney_p": float(pval),
            })
    # Also check correlation with actual blood eosinophil count in GSE65239
    if "GSE65239" in t2:
        _, m65 = t2["GSE65239"]
        c_col = [c for c in m65.columns if "eosinophil" in c.lower() and "count" in c.lower()]
        if c_col:
            m65_sub = m65[["sample_id", c_col[0]]].merge(eos_df[eos_df["study_id"] == "GSE65239"], on="sample_id")
            vals_cnt = pd.to_numeric(m65_sub[c_col[0]], errors="coerce")
            ok = vals_cnt.notna() & m65_sub["eos_deconv_score"].notna()
            if ok.sum() >= 5:
                rho, pval = stats.spearmanr(vals_cnt[ok], m65_sub.loc[ok, "eos_deconv_score"])
                deconv_val.append({
                    "study_id": "GSE65239_BloodEosCount_Corr",
                    "pre_mean": round(float(rho), 4),
                    "post_mean": np.nan,
                    "delta": np.nan,
                    "mannwhitney_p": float(pval),
                })
    deconv_val_df = pd.DataFrame(deconv_val)
    deconv_val_df.to_csv(EDA_DIR / "eos_deconvolution_validation.csv", index=False)
    print("\n=== Causal Eosinophil Deconvolution Validation ===", flush=True)
    print(deconv_val_df.to_string(index=False), flush=True)

    # 3. Identify HC-Anchored Track 1 Discovery/LOCO Cohorts
    # Exclude GSE160369 (in vitro drug-stim PBMC), GSE13159 (BM leukemia ref),
    # and GSE325135 (20/22 non-eosinophilic neutrophilic GCA/GPA/MPA vasculitis, retained as independent stress-test cohort!)
    hc_cohorts = []
    for gse, (expr, meta) in t1.items():
        if gse in ("GSE160369", "GSE13159", "GSE325135"):
            continue
        is_hc = meta["is_hc"].astype(bool)
        is_active_dis = meta["group_std"].isin(["reactive", "neoplastic"])
        arm = str(meta["arm"].iloc[0])
        if is_hc.sum() >= 3 and is_active_dis.sum() >= 5 and arm in ("reactive", "neoplastic"):
            hc_cohorts.append((gse, arm, str(meta["compartment"].iloc[0]), str(meta["platform_type"].iloc[0]), int(is_hc.sum()), int(is_active_dis.sum()), int(expr.shape[0])))
    hc_df = pd.DataFrame(hc_cohorts, columns=["study_id", "arm", "compartment", "platform_type", "n_hc", "n_disease", "n_genes"])
    hc_df.to_csv(EDA_DIR / "hc_anchored_eligible_cohorts.csv", index=False)
    print("\n=== Track 1 Cohorts Eligible for Within-Study HC-Anchored Discovery & LOCO ===", flush=True)
    print(hc_df.to_string(index=False), flush=True)

    eligible_ids = hc_df["study_id"].tolist()
    gene_sets_t1 = {k: set(v[0].index) for k, v in t1.items()}
    gene_sets_t2 = {k: set(v[0].index) for k, v in t2.items()}
    common_genes_hc = sorted(set.intersection(*(gene_sets_t1[g] for g in eligible_ids)))
    common_genes_all_t1 = sorted(set.intersection(*gene_sets_t1.values()))
    # Note: drop GSE287704 if its transcripts weren't mapped to HGNC symbols
    t2_valid = {k: s for k, s in gene_sets_t2.items() if len(s) >= 5000}
    common_genes_t1_t2 = sorted(set.intersection(*[gene_sets_t1[g] for g in eligible_ids], *t2_valid.values())) if t2_valid else common_genes_hc

    overlap_summary = {
        "n_track1_cohorts": len(t1),
        "n_track2_cohorts": len(t2),
        "n_hc_anchored_eligible": len(eligible_ids),
        "hc_anchored_studies": eligible_ids,
        "common_genes_hc_eligible": len(common_genes_hc),
        "common_genes_all_track1": len(common_genes_all_t1),
        "common_genes_hc_and_track2": len(common_genes_t1_t2),
    }
    (EDA_DIR / "gene_overlap_summary.json").write_text(json.dumps(overlap_summary, indent=2), encoding="utf-8")
    print("\nGene overlap summary:", json.dumps(overlap_summary, indent=2), flush=True)

    # 4. Build 4 Parallel Matrices (M0 Raw, M1 ComBat, M2 HC-Anchored Z, M3 Within-Sample Rank)
    raw_mats, hca_mats, rnk_mats, meta_list = [], [], [], []
    eos_lookup = eos_df.set_index(["study_id", "sample_id"])["eos_deconv_score"].to_dict()

    for gse in eligible_ids:
        expr, meta = t1[gse]
        # Keep only HC + active disease (exclude post-anthelmintic reactive_post_tx from discovery contrast!)
        keep = meta["is_hc"].astype(bool) | meta["group_std"].isin(["reactive", "neoplastic"])
        meta_sub = meta.loc[keep].reset_index(drop=True)
        sub = expr.loc[common_genes_hc, meta_sub["sample_id"].tolist()].copy()
        # Impute rare missing probe values with within-study gene median
        sub = sub.T.fillna(sub.median(axis=1)).T.fillna(0.0)

        raw_mats.append(sub)
        hca_mats.append(hc_anchor_transform(sub, meta_sub["is_hc"].astype(bool)))
        rnk_mats.append(sub.rank(axis=0, pct=True))

        m = meta_sub[["sample_id", "study_id", "arm", "etiology", "compartment", "platform_type", "is_hc", "group_std", "subtype"]].copy()
        m["eos_deconv_score"] = [eos_lookup.get((gse, sid), np.nan) for sid in m["sample_id"]]
        meta_list.append(m)

    X_raw = pd.concat(raw_mats, axis=1).T  # (samples, genes)
    X_hca = pd.concat(hca_mats, axis=1).T
    X_rnk = pd.concat(rnk_mats, axis=1).T
    M_all = pd.concat(meta_list, ignore_index=True)

    print(f"\nRunning Empirical Bayes Parametric ComBat (M1) on {X_raw.shape} across {len(eligible_ids)} cohorts...", flush=True)
    X_combat_arr = combat_parametric(X_raw.to_numpy(dtype=np.float64), M_all["study_id"].to_numpy())
    X_combat = pd.DataFrame(X_combat_arr, index=X_raw.index, columns=X_raw.columns)

    # Save unified matrices for Stage 2 & Stage 3
    np.savez_compressed(
        PROC_T1 / "unified_hc_discovery_matrices.npz",
        genes=np.array(common_genes_hc, dtype=object),
        X_raw=X_raw.to_numpy(dtype=np.float32),
        X_combat=X_combat.to_numpy(dtype=np.float32),
        X_hca=X_hca.to_numpy(dtype=np.float32),
        X_rnk=X_rnk.to_numpy(dtype=np.float32),
    )
    M_all.to_csv(PROC_T1 / "unified_hc_discovery_meta.csv", index=False)
    print(f"Saved unified M0/M1/M2/M3 matrices ({X_raw.shape[0]} samples x {X_raw.shape[1]} genes).", flush=True)

    # 5. Publication 4x2 PCA Comparison Plot (M0 Raw vs M1 ComBat vs M2 HC-Anchored vs M3 Rank)
    fig, axes = plt.subplots(4, 2, figsize=(14, 18), dpi=160)
    mats = [
        (X_raw, "M0: Raw Merged (log2)"),
        (X_combat, "M1: Empirical Bayes ComBat"),
        (X_hca, "M2: Within-Study HC-Anchored Robust Z"),
        (X_rnk, "M3: Within-Sample Percentile Rank"),
    ]
    for row_idx, (mat, label) in enumerate(mats):
        X_sc = StandardScaler().fit_transform(np.nan_to_num(mat.to_numpy(), nan=0.0))
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_sc)
        pdf = M_all.copy()
        pdf["PC1"] = coords[:, 0]
        pdf["PC2"] = coords[:, 1]
        pdf["plot_group"] = np.where(pdf["is_hc"], "HC (" + pdf["arm"] + " study)", pdf["arm"].str.title())

        sns.scatterplot(data=pdf, x="PC1", y="PC2", hue="study_id", style="is_hc", s=24, alpha=0.75, ax=axes[row_idx, 0])
        axes[row_idx, 0].set_title(f"{label} — By Study (PC1 {pca.explained_variance_ratio_[0]*100:.1f}%, PC2 {pca.explained_variance_ratio_[1]*100:.1f}%)")
        axes[row_idx, 0].legend(fontsize=6.5, ncol=2, loc="best", frameon=True)

        palette = {
            "Reactive": "#2B8CBE",
            "Neoplastic": "#D7301F",
            "HC (reactive study)": "#A6BDDB",
            "HC (neoplastic study)": "#FDBB84",
        }
        sns.scatterplot(data=pdf, x="PC1", y="PC2", hue="plot_group", palette=palette, s=24, alpha=0.78, ax=axes[row_idx, 1])
        axes[row_idx, 1].set_title(f"{label} — By Biological Group")
        axes[row_idx, 1].legend(fontsize=7, loc="best", frameon=True)

    plt.tight_layout()
    plt.savefig(EDA_DIR / "fig1_pca_ablation_M0_M1_M2_M3.png")
    plt.close()

    # 6. Healthy-Control Negative-Control Leakage Test + Preliminary LOCO Audit across M0/M1/M2/M3
    hc_mask = M_all["is_hc"].to_numpy(dtype=bool)
    dis_mask = ~hc_mask
    y_hc_arm = (M_all.loc[hc_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_hc = M_all.loc[hc_mask, "study_id"].to_numpy()
    y_dis = (M_all.loc[dis_mask, "arm"] == "neoplastic").astype(int).to_numpy()
    studies_dis = M_all.loc[dis_mask, "study_id"].to_numpy()

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    audit_rows = []
    for mcode, mlabel, mat in [
        ("M0", "Raw_Merged_log2", X_raw),
        ("M1", "ComBat_EB", X_combat),
        ("M2", "HC_Anchored_Z", X_hca),
        ("M3", "WithinSample_Rank", X_rnk),
    ]:
        arr = np.nan_to_num(mat.to_numpy(dtype=np.float64), nan=0.0)
        # (A) HC Negative Control 5-fold CV (can a model tell HC_neoplastic_study from HC_reactive_study?)
        Xh = arr[hc_mask]
        clf_hc = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        p_hc = cross_val_predict(clf_hc, StandardScaler().fit_transform(Xh), y_hc_arm, cv=cv5, method="predict_proba")[:, 1]
        auc_hc_cv = roc_auc_score(y_hc_arm, p_hc)

        # (B) Disease-trained model applied to HC samples (True Negative-Control Leakage!)
        # Train on all disease samples (or LOCO), predict on HC samples of held-out / all studies!
        Xd = arr[dis_mask]
        loco_dis_preds = np.full(len(y_dis), np.nan)
        loco_hc_preds = np.full(len(y_hc_arm), np.nan)
        for st in np.unique(studies_dis):
            tr_d = studies_dis != st
            te_d = studies_dis == st
            te_h = studies_hc == st
            if len(np.unique(y_dis[tr_d])) == 2:
                sc = StandardScaler()
                Xtr = sc.fit_transform(Xd[tr_d])
                clf = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=42)
                clf.fit(Xtr, y_dis[tr_d])
                loco_dis_preds[te_d] = clf.predict_proba(sc.transform(Xd[te_d]))[:, 1]
                if te_h.any():
                    loco_hc_preds[te_h] = clf.predict_proba(sc.transform(Xh[te_h]))[:, 1]

        # Random 5-fold disease CV (shows how misleading random CV is!)
        p_dis_rand = cross_val_predict(
            LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=42),
            StandardScaler().fit_transform(Xd),
            y_dis,
            cv=cv5,
            method="predict_proba",
        )[:, 1]
        auc_dis_rand = roc_auc_score(y_dis, p_dis_rand)
        auc_dis_loco = roc_auc_score(y_dis[np.isfinite(loco_dis_preds)], loco_dis_preds[np.isfinite(loco_dis_preds)])
        auc_hc_from_dis_loco = roc_auc_score(y_hc_arm[np.isfinite(loco_hc_preds)], loco_hc_preds[np.isfinite(loco_hc_preds)])

        audit_rows.append({
            "matrix_code": mcode,
            "matrix_name": mlabel,
            "n_hc_reactive": int((y_hc_arm == 0).sum()),
            "n_hc_neoplastic": int((y_hc_arm == 1).sum()),
            "n_dis_reactive": int((y_dis == 0).sum()),
            "n_dis_neoplastic": int((y_dis == 1).sum()),
            "HC_vs_HC_DirectCV_AUROC": round(float(auc_hc_cv), 4),
            "DiseaseModel_on_HC_LOCO_AUROC": round(float(auc_hc_from_dis_loco), 4),
            "Disease_Random5Fold_AUROC": round(float(auc_dis_rand), 4),
            "Disease_StrictLOCO_AUROC": round(float(auc_dis_loco), 4),
            "Leakage_Verdict": (
                "CLEAN (No Batch Leakage)" if abs(auc_hc_from_dis_loco - 0.5) <= 0.12 and auc_hc_cv < 0.65
                else ("MODERATE RESIDUAL" if abs(auc_hc_from_dis_loco - 0.5) <= 0.20 else "SEVERE BATCH LEAKAGE")
            ),
        })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(EDA_DIR / "hc_negative_control_audit.csv", index=False)
    print("\n=== Ablation Audit: Batch Leakage & Strict LOCO Feasibility (M0/M1/M2/M3) ===", flush=True)
    print(audit_df.to_string(index=False), flush=True)

    # 7. Biological Axis Heatmap across ALL Track 1 & Track 2 Cohort-Groups
    axis_rows = []
    for track_name, dset in [("Track1_BloodGran", t1), ("Track2_PurifiedEos", t2)]:
        for gse, (expr, meta) in dset.items():
            if expr.shape[0] < 3000:
                continue
            ranks = expr.rank(axis=0, pct=True)
            for grp, gmeta in meta.groupby("group_std"):
                sids = [s for s in gmeta["sample_id"].astype(str) if s in ranks.columns]
                if not sids:
                    continue
                sub_r = ranks[sids]
                row: dict[str, Any] = {
                    "track": track_name,
                    "study_id": gse,
                    "group_std": grp,
                    "n": len(sids),
                }
                for aname, agenes in anchors.items():
                    row[aname] = round(float(rank_score_from_ranked_matrix(sub_r, agenes).mean()), 4)
                axis_rows.append(row)

    axis_df = pd.DataFrame(axis_rows)
    axis_df.to_csv(EDA_DIR / "biological_axis_scores_by_cohort.csv", index=False)

    score_cols = [c for c in anchors.keys() if c in axis_df.columns and c != "Andersen2015_Epigenetic_Prior"]
    if not axis_df.empty and score_cols:
        plot_df = axis_df.copy()
        plot_df["label"] = plot_df["study_id"] + " | " + plot_df["group_std"] + " (n=" + plot_df["n"].astype(str) + ")"
        hm = plot_df.set_index("label")[score_cols]
        fig, ax = plt.subplots(figsize=(14, max(8, len(hm) * 0.30)), dpi=150)
        sns.heatmap(hm, annot=True, fmt=".2f", annot_kws={"size": 6.5}, cmap="RdYlBu_r", center=0.5, vmin=0.25, vmax=0.85, ax=ax)
        ax.set_title("Platform-Invariant Within-Sample Rank Activity of Eosinophil & Clonal Myeloid Axes Across All Bulk Cohorts")
        plt.xticks(rotation=35, ha="right", fontsize=8)
        plt.yticks(fontsize=7.5)
        plt.tight_layout()
        plt.savefig(EDA_DIR / "fig2_biological_axes_heatmap.png")
        plt.close()
        print(f"\nSaved biological axis heatmap ({len(hm)} cohort-groups x {len(score_cols)} axes).", flush=True)


if __name__ == "__main__":
    main()
