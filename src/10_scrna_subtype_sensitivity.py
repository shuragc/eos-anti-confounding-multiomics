"""
10_scrna_subtype_sensitivity.py
Deep Single-Cell Subtype, Longitudinal Therapy (Avapritinib in ASM-AHN; DRESS Post-Tx),
Compartment (Whole WBC vs MNC vs CD14+; EoE Blood vs Tissue; DRESS WB vs PBMC vs Blister),
and E-MTAB-14010 BD Rhapsody Purified Human Blood Eosinophil Validation.

Outputs:
- results/scrna/scrna_hc_anchored_pseudobulk_transfer.csv (updated with E-MTAB-14010 if present)
- results/sensitivity/scrna_subtype_and_longitudinal_sensitivity.csv
- results/sensitivity/scrna_sensitivity_summary.json
- results/sensitivity/fig16_scrna_subtype_longitudinal_and_emtab14010.png
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_SC = ROOT / "data" / "processed" / "track3_scrna"
ML_DIR = ROOT / "results" / "ml"
SC_DIR = ROOT / "results" / "scrna"
SENS_DIR = ROOT / "results" / "sensitivity"
SENS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("ml_bench", ROOT / "src" / "06_ml_benchmark_and_validation.py")
_ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ml)
KTSPClassifier = _ml.KTSPClassifier
sys.modules["__main__"].KTSPClassifier = KTSPClassifier


def build_donor_pseudobulk(h5_path: Path, min_cells: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    adata = sc.read_h5ad(h5_path)
    keep = (adata.obs["n_genes"] >= 150) & (adata.obs["pct_mt"] < 20.0)
    adata = adata[keep].copy()
    if adata.n_obs < min_cells:
        return pd.DataFrame(), pd.DataFrame()

    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    vnames = pd.Index(adata.var_names.astype(str).str.upper())
    keep_v = ~vnames.duplicated(keep="first")
    X = X[:, keep_v]
    gnames = vnames[keep_v].tolist()
    obs = adata.obs.reset_index(drop=True)
    gse = h5_path.name.replace("_qc.h5ad", "")
    if "study_id" not in obs.columns:
        obs["study_id"] = gse

    cols: dict[str, np.ndarray] = {}
    meta_rows = []
    for (st, donor, cgrp, arm), gdf in obs.groupby(["study_id", "donor_id", "clinical_group", "arm"], observed=True):
        if len(gdf) < min_cells:
            continue
        idx = gdf.index.to_numpy()
        s = np.asarray(X[idx].sum(axis=0)).ravel().astype(np.float64)
        lib = s.sum()
        if lib <= 1000:
            continue
        pid = f"{st}__{donor}__{cgrp}"
        cols[pid] = np.log2((s / lib) * 1e6 + 1.0)
        meta_rows.append({
            "pb_id": pid,
            "study_id": str(st),
            "donor_id": str(donor),
            "clinical_group": str(cgrp),
            "arm": str(arm),
            "n_cells": int(len(gdf)),
            "n_putative_eos": int(gdf["putative_eos"].sum()) if "putative_eos" in gdf.columns else 0,
        })
    if not cols:
        return pd.DataFrame(), pd.DataFrame()
    return pd.DataFrame(cols, index=gnames), pd.DataFrame(meta_rows)


def compute_hca_z(expr_dis: pd.DataFrame, expr_hc: pd.DataFrame, genes: list[str]) -> np.ndarray:
    """Regularized HC-anchored Z for small-n scRNA pseudobulk cohorts (Bayesian scale floor 0.50)."""
    d_arr = expr_dis.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
    h_arr = expr_hc.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
    med = np.nanmedian(h_arr, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(h_arr - med), axis=1, keepdims=True)
    sd = np.nanstd(h_arr, axis=1, keepdims=True)
    scale = np.maximum(1.4826 * mad, np.maximum(sd, 0.50))
    z = np.clip((d_arr - med) / scale, -5.0, 5.0)
    return np.nan_to_num(z, nan=0.0).T


def main() -> None:
    print("=== Stage 4+ Deep Single-Cell Subtype, Longitudinal & E-MTAB-14010 Sensitivity ===", flush=True)
    with open(ML_DIR / "frozen_bulk_models.pkl", "rb") as f:
        bundle = pickle.load(f)
    core_panel = bundle["core_panel"]
    sc_hca = bundle["sc_hca_core"]
    enet_hca = bundle["frozen_enet_hca"]
    xgb_hca = bundle["frozen_xgb_hca"]

    # 1. Build HC-anchored donor pseudobulk transfer across ALL HC-anchored scRNA cohorts
    #    (GSE249445, GSE222830->GSE120221, GSE276583, GSE256088, and E-MTAB-14010!)
    pb_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for gse in ("GSE249445", "GSE222830", "GSE120221", "GSE276583", "GSE256088", "E-MTAB-14010", "GSE303872", "GSE314040", "GSE299751"):
        p = PROC_SC / f"{gse}_qc.h5ad"
        if p.exists():
            e_pb, m_pb = build_donor_pseudobulk(p, min_cells=25)
            if not e_pb.empty:
                pb_cache[gse] = (e_pb, m_pb)
                print(f"  Pseudobulk built for {gse}: {len(m_pb)} donor-group profiles", flush=True)

    # HC-anchor pairs: (disease_study, hc_study, hc_arm_filter)
    anchor_specs = [
        ("GSE249445", "GSE249445", "healthy"),
        ("GSE222830", "GSE120221", "reference_bm"),
        ("GSE276583", "GSE276583", "healthy"),
        ("GSE256088", "GSE256088", "healthy"),
        ("E-MTAB-14010", "E-MTAB-14010", "healthy"),
    ]

    transfer_rows = []
    for dis_st, hc_st, hc_arm in anchor_specs:
        if dis_st not in pb_cache or hc_st not in pb_cache:
            continue
        ed, md = pb_cache[dis_st]
        eh, mh = pb_cache[hc_st]
        dis_sub = md[md["arm"].isin(["reactive", "neoplastic"])].copy()
        hc_sub = mh[mh["arm"] == hc_arm].copy()
        # For GSE276583, anchor eosinophils specifically to healthy_eos if >=2 present!
        if dis_st == "GSE276583":
            hc_eos = hc_sub[hc_sub["clinical_group"] == "healthy_eos"]
            if len(hc_eos) >= 2:
                hc_sub = hc_eos
        if dis_sub.empty or hc_sub.empty:
            continue
        Xz = compute_hca_z(ed[dis_sub["pb_id"].tolist()], eh[hc_sub["pb_id"].tolist()], core_panel)
        Xz_sc = sc_hca.transform(Xz)
        pe = enet_hca.predict_proba(Xz_sc)[:, 1]
        px = xgb_hca.predict_proba(Xz_sc)[:, 1]
        for i, (_, r) in enumerate(dis_sub.iterrows()):
            # Annotate GSE249445 longitudinal treatment & compartment
            don = str(r["donor_id"])
            phase = "baseline_untreated"
            comp = "whole_blood_or_eos"
            if dis_st == "GSE249445":
                if "T2" in don:
                    phase = "post_avapritinib_T2"
                elif "T3" in don:
                    phase = "post_avapritinib_T3"
                elif "T1" in don:
                    phase = "pre_avapritinib_T1"
                elif "CMML1" in don:
                    phase = "treatment_naive_CMML"
                    comp = "whole_WBC"
                elif "CMML2" in don:
                    phase = "treatment_naive_CMML"
                    comp = "MNC_granulocyte_depleted"
                elif "CMML3" in don:
                    phase = "treatment_naive_CMML"
                    comp = "CD14_monocytes_only"
                if "Pt" in don:
                    comp = "whole_WBC"
            elif dis_st == "GSE222830":
                comp = "bone_marrow"
            elif dis_st in ("GSE276583", "E-MTAB-14010"):
                comp = "purified_blood_eos"
            elif dis_st == "GSE256088":
                comp = "EoE_blood_eos" if "blood" in don.lower() else "EoE_tissue_eos"

            transfer_rows.append({
                "study_id": dis_st,
                "donor_id": don,
                "clinical_group": r["clinical_group"],
                "arm": r["arm"],
                "n_cells": int(r["n_cells"]),
                "n_putative_eos": int(r["n_putative_eos"]),
                "treatment_phase": phase,
                "compartment": comp,
                "prob_Frozen_M2_ElasticNet": round(float(pe[i]), 4),
                "prob_Frozen_M2_XGBoost": round(float(px[i]), 4),
            })

    tr_df = pd.DataFrame(transfer_rows)
    tr_df.to_csv(SC_DIR / "scrna_hc_anchored_pseudobulk_transfer.csv", index=False)
    tr_df.to_csv(SENS_DIR / "scrna_subtype_and_longitudinal_sensitivity.csv", index=False)
    print("\n=== Updated HC-Anchored scRNA-seq Donor Pseudobulk Transfer ===", flush=True)
    print(tr_df.to_string(index=False), flush=True)

    # Compute Headline & Baseline-Untreated Whole-WBC/BM Sensitivity Metrics
    summary: dict[str, Any] = {}
    yt_all = (tr_df["arm"] == "neoplastic").astype(int).to_numpy()
    summary["all_hc_anchored_donors"] = {
        "n_total": int(len(tr_df)),
        "n_neoplastic": int(yt_all.sum()),
        "n_reactive": int((1 - yt_all).sum()),
        "cohorts": sorted(tr_df["study_id"].unique().tolist()),
        "M2_XGBoost_AUROC": round(float(roc_auc_score(yt_all, tr_df["prob_Frozen_M2_XGBoost"])), 4),
        "M2_XGBoost_AUPRC": round(float(average_precision_score(yt_all, tr_df["prob_Frozen_M2_XGBoost"])), 4),
        "M2_ElasticNet_AUROC": round(float(roc_auc_score(yt_all, tr_df["prob_Frozen_M2_ElasticNet"])), 4),
        "M2_ElasticNet_AUPRC": round(float(average_precision_score(yt_all, tr_df["prob_Frozen_M2_ElasticNet"])), 4),
    }

    # Sensitivity Analysis: Baseline Untreated Whole-WBC / BM Neoplastic (exclude post-avapritinib T2/T3 & granulocyte-depleted CMML2/3) vs ALL Reactive!
    base_mask = (
        (tr_df["arm"] == "reactive")
        | (
            (tr_df["arm"] == "neoplastic")
            & (tr_df["treatment_phase"].isin(["baseline_untreated", "pre_avapritinib_T1", "treatment_naive_CMML"]))
            & (tr_df["compartment"].isin(["whole_WBC", "bone_marrow"]))
        )
    )
    tr_base = tr_df[base_mask].copy()
    yt_b = (tr_base["arm"] == "neoplastic").astype(int).to_numpy()
    summary["untreated_whole_wbc_bm_baseline_sensitivity"] = {
        "n_total": int(len(tr_base)),
        "n_neoplastic_baseline": int(yt_b.sum()),
        "n_reactive": int((1 - yt_b).sum()),
        "M2_XGBoost_AUROC": round(float(roc_auc_score(yt_b, tr_base["prob_Frozen_M2_XGBoost"])), 4),
        "M2_XGBoost_AUPRC": round(float(average_precision_score(yt_b, tr_base["prob_Frozen_M2_XGBoost"])), 4),
        "M2_ElasticNet_AUROC": round(float(roc_auc_score(yt_b, tr_base["prob_Frozen_M2_ElasticNet"])), 4),
        "M2_ElasticNet_AUPRC": round(float(average_precision_score(yt_b, tr_base["prob_Frozen_M2_ElasticNet"])), 4),
    }

    # Longitudinal Avapritinib Kinetics in GSE249445 (Pt1-Pt4 T1 -> T2 -> T3)
    asm = tr_df[(tr_df["study_id"] == "GSE249445") & (tr_df["donor_id"].str.startswith("Pt"))].copy()
    asm["patient"] = asm["donor_id"].str.extract(r"(Pt\d+)")
    asm["tp"] = asm["donor_id"].str.extract(r"(T\d+)")
    t1_e = asm.loc[asm["tp"] == "T1", "prob_Frozen_M2_ElasticNet"].mean()
    t2_e = asm.loc[asm["tp"] == "T2", "prob_Frozen_M2_ElasticNet"].mean()
    t1_x = asm.loc[asm["tp"] == "T1", "prob_Frozen_M2_XGBoost"].mean()
    t2_x = asm.loc[asm["tp"] == "T2", "prob_Frozen_M2_XGBoost"].mean()
    summary["gse249445_avapritinib_kinetics"] = {
        "T1_pre_mean_ENet": round(float(t1_e), 4),
        "T2_on_tx_mean_ENet": round(float(t2_e), 4),
        "T1_pre_mean_XGB": round(float(t1_x), 4),
        "T2_on_tx_mean_XGB": round(float(t2_x), 4),
        "CMML1_whole_WBC_XGB": float(tr_df.loc[tr_df["donor_id"].str.contains("CMML1"), "prob_Frozen_M2_XGBoost"].iloc[0]),
        "CMML2_MNC_XGB": float(tr_df.loc[tr_df["donor_id"].str.contains("CMML2"), "prob_Frozen_M2_XGBoost"].iloc[0]),
        "CMML3_CD14_XGB": float(tr_df.loc[tr_df["donor_id"].str.contains("CMML3"), "prob_Frozen_M2_XGBoost"].iloc[0]),
    }

    # Load cell-level UCell summary for subtype & compartment comparisons
    cell_sum_path = SC_DIR / "scrna_cell_level_module_scores.csv"
    cell_sum = pd.read_csv(cell_sum_path) if cell_sum_path.exists() else pd.DataFrame()
    if not cell_sum.empty and "E-MTAB-14010" in cell_sum["study_id"].values:
        em_sub = cell_sum[cell_sum["study_id"] == "E-MTAB-14010"]
        summary["emtab14010_cell_level"] = em_sub.to_dict(orient="records")

    (SENS_DIR / "scrna_sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Single-Cell Subtype & Longitudinal Sensitivity Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # -----------------------------------------------------------------------
    # Publication Figure 16: scRNA-seq Subtype, Avapritinib Longitudinal & Compartment Sensitivity
    # -----------------------------------------------------------------------
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2), dpi=160)

    # Panel A: ROC Comparison — All HC-Anchored Donors vs Baseline Untreated Whole-WBC/BM
    for lbl, df_ev, col, cc, ls in [
        (f"Untreated Whole-WBC/BM: M2-XGB (n={len(tr_base)})", tr_base, "prob_Frozen_M2_XGBoost", "#BD0026", "-"),
        (f"Untreated Whole-WBC/BM: M2-ENet (n={len(tr_base)})", tr_base, "prob_Frozen_M2_ElasticNet", "#FC4E2A", "-"),
        (f"All HC-Anchored Donors: M2-XGB (n={len(tr_df)})", tr_df, "prob_Frozen_M2_XGBoost", "#2B8CBE", "--"),
        (f"All HC-Anchored Donors: M2-ENet (n={len(tr_df)})", tr_df, "prob_Frozen_M2_ElasticNet", "#756BB1", "--"),
    ]:
        yt = (df_ev["arm"] == "neoplastic").astype(int).to_numpy()
        yp = df_ev[col].to_numpy()
        fpr, tpr, _ = roc_curve(yt, yp)
        a = roc_auc_score(yt, yp)
        axes[0, 0].plot(fpr, tpr, color=cc, ls=ls, lw=2.2, label=f"{lbl} (AUC={a:.3f})")
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].set_title("A. Zero-Retraining Bulk → scRNA-seq Sensitivity (All vs Untreated WBC/BM)")
    axes[0, 0].legend(fontsize=7.6, loc="lower right")

    # Panel B: GSE249445 Longitudinal Avapritinib Kinetics (Pt1-Pt4) + CMML Specimen Type Sensitivity
    tp_ord = {"T1": 0, "T2": 1, "T3": 2}
    asm["tp_x"] = asm["tp"].map(tp_ord)
    pat_pal = {"Pt1": "#1B9E77", "Pt2": "#D95F02", "Pt3": "#7570B3", "Pt4": "#E7298A"}
    for pat, gdf in asm.sort_values("tp_x").groupby("patient"):
        axes[0, 1].plot(gdf["tp_x"], gdf["prob_Frozen_M2_ElasticNet"], marker="o", lw=2.2, color=pat_pal[pat], label=f"{pat} (M2-ENet)")
        axes[0, 1].plot(gdf["tp_x"], gdf["prob_Frozen_M2_XGBoost"], marker="s", ls="--", lw=1.4, alpha=0.75, color=pat_pal[pat], label=f"{pat} (M2-XGB)")
    # Add CMML specimen-type markers at x=3.0, 3.4, 3.8
    cmml = tr_df[(tr_df["study_id"] == "GSE249445") & (tr_df["donor_id"].str.contains("CMML"))].sort_values("donor_id")
    cmml_x = [2.8, 3.2, 3.6]
    cmml_lbls = ["CMML1\n(Whole WBC)", "CMML2\n(MNC)", "CMML3\n(CD14+)"]
    axes[0, 1].bar(cmml_x, cmml["prob_Frozen_M2_XGBoost"].values, width=0.28, color=["#BD0026", "#FDAE6B", "#FEE090"], alpha=0.88, edgecolor="black")
    axes[0, 1].set_xticks([0, 1, 2, 2.8, 3.2, 3.6])
    axes[0, 1].set_xticklabels(["T1\n(Pre-Avapritinib)", "T2\n(On-Treatment)", "T3\n(Follow-Up)", *cmml_lbls], fontsize=7.6)
    axes[0, 1].axvline(2.4, ls=":", color="gray", lw=1.0)
    axes[0, 1].set_ylabel("Zero-Retraining Frozen Bulk Neoplastic Probability")
    axes[0, 1].set_title("B. ASM-AHN Avapritinib Kinetics & CMML Specimen Dependency")
    axes[0, 1].legend(fontsize=6.5, ncol=2, loc="upper right")

    # Panel C: Donor-Level HC-Anchored M2-XGBoost Probabilities Across ALL Subgroups (incl. E-MTAB-14010!)
    plot_tr = tr_df.copy()
    plot_tr["sub_lbl"] = plot_tr["study_id"] + " | " + plot_tr["clinical_group"] + np.where(
        plot_tr["treatment_phase"].str.contains("post_avapritinib"), " (Post-Tx)",
        np.where(plot_tr["compartment"].isin(["MNC_granulocyte_depleted", "CD14_monocytes_only"]), " (No Gran)", "")
    )
    ord_c = plot_tr.groupby("sub_lbl")["prob_Frozen_M2_XGBoost"].median().sort_values(ascending=True).index.tolist()
    lbl_to_arm = plot_tr.groupby("sub_lbl")["arm"].first().to_dict()
    pal_c = {l: ("#D7301F" if lbl_to_arm[l] == "neoplastic" and "(Post-Tx)" not in l and "(No Gran)" not in l else ("#FDAE6B" if lbl_to_arm[l] == "neoplastic" else "#2B8CBE")) for l in ord_c}
    sns.boxplot(data=plot_tr, x="prob_Frozen_M2_XGBoost", y="sub_lbl", order=ord_c, palette=pal_c, width=0.55, fliersize=0, ax=axes[1, 0])
    sns.stripplot(data=plot_tr, x="prob_Frozen_M2_XGBoost", y="sub_lbl", order=ord_c, color="#111111", size=4.8, alpha=0.85, ax=axes[1, 0])
    axes[1, 0].set_xlabel("Frozen Bulk M2-XGBoost Probability (Zero Retraining)")
    axes[1, 0].set_ylabel("")
    axes[1, 0].set_title("C. Donor-Level scRNA-seq Blind Transfer by Clinical Subtype")
    axes[1, 0].tick_params(axis="y", labelsize=7.2)

    # Panel D: Single-Cell Putative Eosinophil UCell Net Neoplastic Index Across Subtypes & Compartments
    if not cell_sum.empty:
        pe_sum = cell_sum[cell_sum["cell_subset"] == "Putative_Eosinophils"].copy()
        pe_sum["lbl"] = pe_sum["study_id"] + " | " + pe_sum["clinical_group"] + " (n=" + pe_sum["n_cells"].astype(str) + ")"
        pe_sum = pe_sum.sort_values("Net_Neoplastic_Index", ascending=True)
        arm_pal = {"reactive": "#2B8CBE", "neoplastic": "#D7301F", "healthy": "#74C476", "reference_bm": "#9E9AC8", "reactive_post_tx": "#BDD7E7"}
        cols_d = [arm_pal.get(a, "#888888") for a in pe_sum["arm"]]
        axes[1, 1].barh(np.arange(len(pe_sum)), pe_sum["Net_Neoplastic_Index"], color=cols_d, alpha=0.92)
        axes[1, 1].axvline(0.0, ls="--", color="black", lw=0.8)
        axes[1, 1].set_yticks(np.arange(len(pe_sum)))
        axes[1, 1].set_yticklabels(pe_sum["lbl"], fontsize=6.8)
        axes[1, 1].set_xlabel("Single-Cell Putative Eosinophil Mean Net Neoplastic Index (UCell)")
        axes[1, 1].set_title("D. Single-Cell Putative Eosinophil State Across Multi-Platform Cohorts")

    plt.tight_layout()
    plt.savefig(SENS_DIR / "fig16_scrna_subtype_longitudinal_and_emtab14010.png")
    plt.close()
    print("Saved fig16_scrna_subtype_longitudinal_and_emtab14010.png to results/sensitivity/!", flush=True)

    # Also regenerate updated 10-cohort Fig 10 (HC-Anchored Bulk -> scRNA Blind Transfer + Within-Study Eos UCell Shift)
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4), dpi=160)
    yt = (tr_df["arm"] == "neoplastic").astype(int).to_numpy()
    for col, lbl, cc, ls in [
        ("prob_Frozen_M2_XGBoost", f"HC-Anchored → Frozen Bulk M2-XGBoost (All n={len(tr_df)})", "#BD0026", "-"),
        ("prob_Frozen_M2_ElasticNet", f"HC-Anchored → Frozen Bulk M2-ElasticNet (All n={len(tr_df)})", "#FC8D59", "-"),
    ]:
        fpr, tpr, _ = roc_curve(yt, tr_df[col].to_numpy())
        a = roc_auc_score(yt, tr_df[col].to_numpy())
        axes[0].plot(fpr, tpr, color=cc, ls=ls, lw=2.3, label=f"{lbl} (AUC={a:.3f})")
    yt_b2 = (tr_base["arm"] == "neoplastic").astype(int).to_numpy()
    fpr_b, tpr_b, _ = roc_curve(yt_b2, tr_base["prob_Frozen_M2_XGBoost"].to_numpy())
    axes[0].plot(fpr_b, tpr_b, color="#7F0000", ls="-.", lw=2.2, label=f"Untreated Whole-WBC/BM Baseline M2-XGB (n={len(tr_base)}, AUC={roc_auc_score(yt_b2, tr_base['prob_Frozen_M2_XGBoost']):.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1.0)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"A. Bulk → scRNA-seq Blind Transfer ROC\n(Zero Retraining; n={len(tr_df)} HC-Anchored Donors)")
    axes[0].legend(fontsize=6.9, loc="lower right")

    # Panel B: Donor-level M2-XGBoost across clinical groups (incl. E-MTAB-14010!)
    tr_b = tr_df.copy()
    tr_b["glbl"] = tr_b["study_id"] + " | " + tr_b["clinical_group"]
    ord_b = tr_b.groupby("glbl")["prob_Frozen_M2_XGBoost"].median().sort_values(ascending=True).index.tolist()
    g2a = tr_b.groupby("glbl")["arm"].first().to_dict()
    pal_b = {g: ("#D7301F" if g2a[g] == "neoplastic" else "#2B8CBE") for g in ord_b}
    sns.boxplot(data=tr_b, x="prob_Frozen_M2_XGBoost", y="glbl", order=ord_b, palette=pal_b, width=0.55, fliersize=0, ax=axes[1])
    sns.stripplot(data=tr_b, x="prob_Frozen_M2_XGBoost", y="glbl", order=ord_b, color="black", size=4.5, alpha=0.85, ax=axes[1])
    axes[1].set_xlabel("Frozen Bulk M2-XGBoost Neoplastic Probability")
    axes[1].set_ylabel("")
    axes[1].set_title(f"B. Donor-Level Blind Scores (M2-XGB AUC={summary['all_hc_anchored_donors']['M2_XGBoost_AUROC']:.3f})")
    axes[1].tick_params(axis="y", labelsize=7.4)

    # Panel C: Within-study Putative Eosinophil Single-Cell UCell Shift (Disease - Matched Reference)
    if not cell_sum.empty:
        pe = cell_sum[cell_sum["cell_subset"] == "Putative_Eosinophils"].set_index(["study_id", "clinical_group"])["Net_Neoplastic_Index"].to_dict()
        shift_specs = [
            ("GSE222830 SM BM\nvs GSE120221 Healthy BM", ("GSE222830", "Systemic_Mastocytosis_BM"), ("GSE120221", "healthy_adult_BM"), "neoplastic"),
            ("GSE249445 CMML WBC\nvs Matched Healthy WBC", ("GSE249445", "CMML_clonal_WBC"), ("GSE249445", "healthy_WBC"), "neoplastic"),
            ("GSE249445 ASM-AHN WBC\nvs Matched Healthy WBC", ("GSE249445", "ASM_AHN_KIT_D816V_WBC"), ("GSE249445", "healthy_WBC"), "neoplastic"),
            ("E-MTAB-14010 Asthma Eos\nvs Matched Healthy Eos", ("E-MTAB-14010", "asthma_eos"), ("E-MTAB-14010", "healthy_eos"), "reactive"),
            ("GSE276583 Severe Asthma\nvs Matched Healthy Eos", ("GSE276583", "severe_asthma_eos"), ("GSE276583", "healthy_eos"), "reactive"),
            ("GSE276583 Mod. Asthma\nvs Matched Healthy Eos", ("GSE276583", "moderate_asthma_eos"), ("GSE276583", "healthy_eos"), "reactive"),
            ("GSE303872 DRESS Flare\nvs 7-Wk Post-Tx", ("GSE303872", "DRESS_flare"), ("GSE303872", "DRESS_post_tx"), "reactive"),
        ]
        s_rows = []
        for lbl, k_dis, k_ref, arm_k in shift_specs:
            if k_dis in pe and k_ref in pe:
                s_rows.append({"lbl": lbl, "delta": float(pe[k_dis] - pe[k_ref]), "arm": arm_k})
        sdf = pd.DataFrame(s_rows).sort_values("delta", ascending=True)
        if not sdf.empty:
            scols = ["#D7301F" if a == "neoplastic" else "#2B8CBE" for a in sdf["arm"]]
            axes[2].barh(np.arange(len(sdf)), sdf["delta"], color=scols, alpha=0.92)
            axes[2].axvline(0.0, color="black", lw=1.0)
            axes[2].set_yticks(np.arange(len(sdf)))
            axes[2].set_yticklabels(sdf["lbl"], fontsize=7.4)
            axes[2].set_xlabel("Δ Net Neoplastic UCell Index (Disease − Matched Reference)")
            axes[2].set_title("C. Within-Study Eosinophil Single-Cell Shift")

    plt.tight_layout()
    plt.savefig(SC_DIR / "fig10_scrna_pseudobulk_blind_transfer.png")
    plt.close()
    print("Updated 10-cohort fig10_scrna_pseudobulk_blind_transfer.png in results/scrna/!", flush=True)


if __name__ == "__main__":
    main()
