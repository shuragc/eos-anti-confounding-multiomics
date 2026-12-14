"""
07_scrna_validation.py
Stage 4 (Part A): Multi-Cohort Single-Cell Validation (Dual-Scale: Cell-Level UCell Scoring
+ Donor-Level Pseudobulk Blind Transfer of Frozen Bulk Classifiers).

Processes all QC-audited Track 3 scRNA-seq cohorts in data/processed/track3_scrna/*_qc.h5ad:
1. Cell-level scale-invariant UCell rank scoring of Stage 2 Functional Modules
   (Module A Reactive, Module B Clonal TK, Module C BM Immature, Net Neoplastic Index,
    Core Eosinophil Lineage, BM Stage I-II vs Stage IV maturation).
2. Stratified comparisons in Putative Eosinophils (eosinophil-safe QC >= 150 genes, pct_mt < 20%)
   and All Myeloid/WBC cells across Reactive vs Neoplastic vs Healthy/BM-Ref cohorts.
3. Donor-level Pseudobulk aggregation -> ZERO-RETRAINING blind transfer of Frozen Stage 3 Bulk
   models (HC-invariant Rank-ElasticNet, Rank-XGBoost, and Platform-Free k-TSP) to quantify
   cross-modality Bulk -> scRNA-seq ROC-AUC.
"""

from __future__ import annotations

import json
import pickle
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
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_SC = ROOT / "data" / "processed" / "track3_scrna"
ML_DIR = ROOT / "results" / "ml"
EDA_DIR = ROOT / "results" / "eda"
SC_DIR = ROOT / "results" / "scrna"
SC_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Fast Exact Sparse UCell Rank Scorer (Andreatta & Carmona, 2021)
# ---------------------------------------------------------------------------
def compute_ucell_scores(
    adata: ad.AnnData,
    gene_sets: dict[str, list[str]],
    max_rank: int = 1500,
) -> pd.DataFrame:
    """
    Fast vectorized UCell Mann-Whitney U rank score per cell in [0, 1],
    invariant to sequencing depth and low-UMI granulocyte dropout.
    """
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    var_upper = {g.upper(): i for i, g in enumerate(adata.var_names.astype(str))}
    n_cells = adata.n_obs

    # Map each gene set to integer column indices
    gs_idx: dict[str, np.ndarray] = {}
    for name, glist in gene_sets.items():
        idxs = sorted({var_upper[g.upper()] for g in glist if g.upper() in var_upper})
        gs_idx[name] = np.array(idxs, dtype=np.int32)

    out = {name: np.full(n_cells, np.nan, dtype=np.float32) for name in gene_sets}
    indptr = X.indptr
    indices = X.indices
    data = X.data

    # Pre-build fast membership lookup arrays
    n_vars = adata.n_vars
    set_masks = {}
    for name, idxs in gs_idx.items():
        if len(idxs) >= 2:
            m = np.zeros(n_vars, dtype=bool)
            m[idxs] = True
            set_masks[name] = (m, len(idxs))

    for i in range(n_cells):
        s, e = indptr[i], indptr[i + 1]
        if e <= s:
            continue
        cols = indices[s:e]
        vals = data[s:e]
        # Descending rank (1 = highest expressed gene in cell)
        order = np.argsort(-vals)
        ranked_cols = cols[order]
        # Assign ranks 1..min(len, max_rank)
        k_nz = len(ranked_cols)
        # Only need ranks of genes up to max_rank
        limit = min(k_nz, max_rank)
        top_cols = ranked_cols[:limit]
        ranks = np.arange(1, limit + 1, dtype=np.float64)

        for name, (mask, n_g) in set_masks.items():
            hits = mask[top_cols]
            n_hits = int(hits.sum())
            r_sum = float(ranks[hits].sum()) + float(n_g - n_hits) * (max_rank + 1.0)
            u_min = 0.5 * n_g * (n_g + 1.0)
            u_max = n_g * float(max_rank)
            score = 1.0 - (r_sum - u_min) / max(u_max, 1.0)
            out[name][i] = np.clip(score, 0.0, 1.0)

    return pd.DataFrame(out, index=adata.obs_names)


# ---------------------------------------------------------------------------
# 2. Helper: KTSP unpickle class reference & Pseudobulk Builder
# ---------------------------------------------------------------------------
import sys
sys.path.insert(0, str(ROOT / "src"))
import importlib.util
_spec = importlib.util.spec_from_file_location("ml_bench", ROOT / "src" / "06_ml_benchmark_and_validation.py")
_ml_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ml_mod)
KTSPClassifier = _ml_mod.KTSPClassifier
sys.modules["__main__"].KTSPClassifier = KTSPClassifier


def to_rank_panel(expr: pd.DataFrame, panel_genes: list[str]) -> np.ndarray:
    ranks = expr.rank(axis=0, pct=True)
    sub = ranks.reindex(panel_genes).fillna(0.5)
    return sub.T.to_numpy(dtype=np.float64)


def aggregate_pseudobulk(adata: ad.AnnData, group_cols: list[str], min_cells: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum raw UMI counts per (donor_id, clinical_group, arm) -> log2(CPM + 1)."""
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    obs = adata.obs.reset_index(drop=True)
    pb_cols: dict[str, np.ndarray] = {}
    meta_rows = []
    # Deduplicate uppercase var names cleanly
    vnames = pd.Index(adata.var_names.astype(str).str.upper())
    keep_v = ~vnames.duplicated(keep="first")
    X = X[:, keep_v]
    gnames = vnames[keep_v].tolist()

    for keys, sub_df in obs.groupby(group_cols, observed=True):
        if len(sub_df) < min_cells:
            continue
        idx = sub_df.index.to_numpy()
        summed = np.asarray(X[idx].sum(axis=0)).ravel().astype(np.float64)
        lib = summed.sum()
        if lib <= 1000:
            continue
        log2cpm = np.log2((summed / lib) * 1e6 + 1.0)
        study, donor, cgrp, arm = keys
        pid = f"{study}__{donor}__{cgrp}"
        pb_cols[pid] = log2cpm
        meta_rows.append({
            "pb_id": pid,
            "study_id": study,
            "donor_id": donor,
            "clinical_group": cgrp,
            "arm": arm,
            "n_cells": int(len(sub_df)),
            "n_putative_eos": int(sub_df["putative_eos"].sum()) if "putative_eos" in sub_df.columns else 0,
            "total_umi": float(lib),
        })
    if not pb_cols:
        return pd.DataFrame(), pd.DataFrame()
    expr_pb = pd.DataFrame(pb_cols, index=gnames)
    meta_pb = pd.DataFrame(meta_rows)
    return expr_pb, meta_pb


# ---------------------------------------------------------------------------
# 3. Main Stage 4 Validation Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    modules = json.loads((ML_DIR / "functional_modules_ABC.json").read_text(encoding="utf-8"))
    anchors = json.loads((EDA_DIR / "derived_biological_anchors.json").read_text(encoding="utf-8"))
    core_panel = pd.read_csv(ML_DIR / "core_gene_panel_annotated.csv")["gene"].tolist()

    with open(ML_DIR / "frozen_bulk_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    gene_sets = {
        "Module_A_Reactive": modules["Module_A_Reactive"],
        "Module_B_Clonal_TK": modules["Module_B_Clonal_TK"],
        "Module_C_BM_Immature": modules["Module_C_BM_Immature"],
        "Core_Eos_Lineage": anchors["Core_Eos_Lineage"],
        "BM_StageI_II_Imm": anchors.get("BM_Immature_StageI_II_50", anchors["HSPC_Immature_Myeloid"]),
        "BM_StageIV_Mat": anchors.get("BM_Mature_StageIV_50", anchors["Core_Eos_Lineage"]),
        "JAK_STAT5_Axis": anchors["JAK_STAT5_Axis"],
        "MYC_CellCycle": anchors["MYC_CellCycle_Prolif"],
        "Type2_Reactive": anchors["Type2_Reactive_Axis"],
    }

    h5_files = sorted(PROC_SC.glob("*_qc.h5ad"))
    print(f"=== Stage 4 scRNA-seq Multi-Cohort Validation ({len(h5_files)} cohorts) ===", flush=True)

    cell_summaries = []
    sampled_cells_for_plot = []
    pb_all_exprs, pb_all_metas = [], []
    pb_eos_exprs, pb_eos_metas = [], []

    rng = np.random.default_rng(42)

    for hf in h5_files:
        gse = hf.name.replace("_qc.h5ad", "")
        print(f"  Loading & scoring {gse}...", flush=True)
        adata = sc.read_h5ad(hf)
        # Apply Eosinophil-Safe QC: n_genes >= 150 & pct_mt < 20%
        keep = (adata.obs["n_genes"] >= 150) & (adata.obs["pct_mt"] < 20.0)
        adata = adata[keep].copy()
        if adata.n_obs < 30:
            print(f"    [SKIP] {gse}: <30 cells pass eosinophil-safe QC", flush=True)
            continue

        # Ensure standard obs cols exist
        for col, default in [("study_id", gse), ("donor_id", gse), ("clinical_group", gse), ("arm", "unknown")]:
            if col not in adata.obs.columns:
                adata.obs[col] = default

        # Cap cells per cohort at 35,000 for UCell scoring speed while preserving ALL putative eosinophils!
        if adata.n_obs > 35000:
            eos_idx = np.where(adata.obs["putative_eos"].to_numpy(dtype=bool))[0]
            non_idx = np.where(~adata.obs["putative_eos"].to_numpy(dtype=bool))[0]
            keep_non = rng.choice(non_idx, size=min(len(non_idx), max(10000, 35000 - len(eos_idx))), replace=False)
            sub_idx = np.sort(np.concatenate([eos_idx, keep_non]))
            adata_score = adata[sub_idx].copy()
        else:
            adata_score = adata

        scores = compute_ucell_scores(adata_score, gene_sets, max_rank=1500)
        scores["Net_Neoplastic_Index"] = 0.5 * (scores["Module_B_Clonal_TK"] + scores["Module_C_BM_Immature"]) - scores["Module_A_Reactive"]

        # Persist scored obs back onto compact summary & save per-cohort scored obs parquet/csv
        obs_sc = pd.concat([
            adata_score.obs[["study_id", "donor_id", "clinical_group", "arm", "n_counts", "n_genes", "pct_mt", "putative_eos"]].reset_index(drop=True),
            scores.reset_index(drop=True),
        ], axis=1)
        obs_sc.to_csv(SC_DIR / f"{gse}_cell_scores.csv.gz", index=False, compression="gzip")

        # Cohort x clinical_group x cell-subset summary
        for subset_name, mask in [
            ("All_Cells", np.ones(len(obs_sc), dtype=bool)),
            ("Putative_Eosinophils", obs_sc["putative_eos"].to_numpy(dtype=bool)),
        ]:
            sub_o = obs_sc.loc[mask]
            for (cgrp, arm), gdf in sub_o.groupby(["clinical_group", "arm"], observed=True):
                if len(gdf) < 10:
                    continue
                cell_summaries.append({
                    "study_id": gse,
                    "clinical_group": cgrp,
                    "arm": arm,
                    "cell_subset": subset_name,
                    "n_cells": int(len(gdf)),
                    "Module_A_Reactive": round(float(gdf["Module_A_Reactive"].mean()), 4),
                    "Module_B_Clonal_TK": round(float(gdf["Module_B_Clonal_TK"].mean()), 4),
                    "Module_C_BM_Immature": round(float(gdf["Module_C_BM_Immature"].mean()), 4),
                    "Net_Neoplastic_Index": round(float(gdf["Net_Neoplastic_Index"].mean()), 4),
                    "Core_Eos_Lineage": round(float(gdf["Core_Eos_Lineage"].mean()), 4),
                    "BM_StageI_II_Imm": round(float(gdf["BM_StageI_II_Imm"].mean()), 4),
                    "BM_StageIV_Mat": round(float(gdf["BM_StageIV_Mat"].mean()), 4),
                })

        # Subsample up to 1,500 cells per study for violin/box plotting
        take_n = min(len(obs_sc), 1500)
        sampled_cells_for_plot.append(obs_sc.sample(n=take_n, random_state=42))

        # Donor-level Pseudobulk aggregation (All cells AND Putative Eosinophils)
        epb, mpb = aggregate_pseudobulk(adata, ["study_id", "donor_id", "clinical_group", "arm"], min_cells=30)
        if not epb.empty:
            pb_all_exprs.append(epb)
            pb_all_metas.append(mpb)

        eos_adata = adata[adata.obs["putative_eos"].to_numpy(dtype=bool)]
        if eos_adata.n_obs >= 25:
            epb_e, mpb_e = aggregate_pseudobulk(eos_adata, ["study_id", "donor_id", "clinical_group", "arm"], min_cells=15)
            if not epb_e.empty:
                pb_eos_exprs.append(epb_e)
                pb_eos_metas.append(mpb_e)

        print(
            f"    [OK] {gse}: scored {len(obs_sc)} cells (putative_eos={int(obs_sc['putative_eos'].sum())}), "
            f"donors_pb={len(mpb) if not epb.empty else 0}",
            flush=True,
        )

    # Save cell-level summary table
    cell_sum_df = pd.DataFrame(cell_summaries)
    cell_sum_df.to_csv(SC_DIR / "scrna_cell_level_module_scores.csv", index=False)
    print("\n=== Single-Cell UCell Module Scores Summary (Putative Eosinophils) ===", flush=True)
    eos_sum = cell_sum_df[cell_sum_df["cell_subset"] == "Putative_Eosinophils"]
    if not eos_sum.empty:
        print(eos_sum[["study_id", "clinical_group", "arm", "n_cells", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature", "Net_Neoplastic_Index"]].to_string(index=False), flush=True)

    # Statistical test on single-cell Net Neoplastic Index: Neoplastic vs Reactive
    plot_cells = pd.concat(sampled_cells_for_plot, ignore_index=True)
    cell_stats = {}
    for subset_label, mk in [("All_Cells", np.ones(len(plot_cells), dtype=bool)), ("Putative_Eosinophils", plot_cells["putative_eos"].to_numpy(dtype=bool))]:
        sub = plot_cells.loc[mk]
        neo_v = sub.loc[sub["arm"] == "neoplastic", "Net_Neoplastic_Index"].dropna()
        rea_v = sub.loc[sub["arm"] == "reactive", "Net_Neoplastic_Index"].dropna()
        if len(neo_v) >= 20 and len(rea_v) >= 20:
            u_stat, p_val = stats.mannwhitneyu(neo_v, rea_v, alternative="greater")
            # Rank-biserial correlation (effect size)
            rbc = float(2.0 * u_stat / (len(neo_v) * len(rea_v)) - 1.0)
            cell_stats[subset_label] = {
                "n_neoplastic_cells": int(len(neo_v)),
                "n_reactive_cells": int(len(rea_v)),
                "mean_neoplastic_index": round(float(neo_v.mean()), 4),
                "mean_reactive_index": round(float(rea_v.mean()), 4),
                "delta": round(float(neo_v.mean() - rea_v.mean()), 4),
                "rank_biserial_r": round(rbc, 4),
                "mannwhitney_p": float(p_val),
            }
    print("\n=== Single-Cell Neoplastic vs Reactive Statistical Validation ===", flush=True)
    print(json.dumps(cell_stats, indent=2), flush=True)

    # -----------------------------------------------------------------------
    # 4. Donor-Level Pseudobulk Blind Transfer of Frozen Bulk Classifiers
    # -----------------------------------------------------------------------
    rnk_genes = bundle["rnk_panel_genes"]
    ktsp_genes = bundle["ktsp_pool_genes"]
    sc_rnk = bundle["sc_rnk_core"]
    enet_rnk = bundle["frozen_enet_rnk"]
    xgb_rnk = bundle["frozen_xgb_rnk"]
    ktsp_mod = bundle["frozen_ktsp_core"]

    def score_pseudobulk_set(expr_list: list[pd.DataFrame], meta_list: list[pd.DataFrame], tag: str) -> tuple[pd.DataFrame, dict]:
        if not expr_list:
            return pd.DataFrame(), {}
        pb_expr = pd.concat(expr_list, axis=1).fillna(0.0)
        pb_meta = pd.concat(meta_list, ignore_index=True)
        pb_expr = pb_expr[pb_meta["pb_id"].tolist()]

        X_rnk = sc_rnk.transform(to_rank_panel(pb_expr, rnk_genes))
        X_ktsp = pb_expr.reindex(ktsp_genes).fillna(0.0).T.to_numpy(dtype=np.float64)

        pb_meta["prob_Frozen_RankENet"] = np.round(enet_rnk.predict_proba(X_rnk)[:, 1], 4)
        pb_meta["prob_Frozen_RankXGB"] = np.round(xgb_rnk.predict_proba(X_rnk)[:, 1], 4)
        pb_meta["prob_Frozen_kTSP"] = np.round(ktsp_mod.predict_proba(X_ktsp)[:, 1], 4)

        # Also compute module rank scores on pseudobulk
        ranks_pb = pb_expr.rank(axis=0, pct=True)
        for mname in ("Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"):
            pres = [g for g in modules[mname] if g in ranks_pb.index]
            pb_meta[f"pb_{mname}"] = np.round(ranks_pb.loc[pres].mean(axis=0).values, 4) if pres else np.nan
        pb_meta["pb_Net_Module_Score"] = np.round(
            0.5 * (pb_meta["pb_Module_B_Clonal_TK"] + pb_meta["pb_Module_C_BM_Immature"]) - pb_meta["pb_Module_A_Reactive"], 4
        )
        pb_meta["pb_type"] = tag

        # Evaluate Reactive vs Neoplastic blind transfer ROC-AUC
        eval_sub = pb_meta[pb_meta["arm"].isin(["reactive", "neoplastic"])].copy()
        metrics = {"n_reactive_donors": int((eval_sub["arm"] == "reactive").sum()), "n_neoplastic_donors": int((eval_sub["arm"] == "neoplastic").sum())}
        if metrics["n_reactive_donors"] >= 2 and metrics["n_neoplastic_donors"] >= 2:
            yt = (eval_sub["arm"] == "neoplastic").astype(int).to_numpy()
            for col in ["prob_Frozen_RankENet", "prob_Frozen_RankXGB", "prob_Frozen_kTSP", "pb_Net_Module_Score"]:
                yp = eval_sub[col].to_numpy()
                metrics[f"{col}_AUROC"] = round(float(roc_auc_score(yt, yp)), 4)
                metrics[f"{col}_AUPRC"] = round(float(average_precision_score(yt, yp)), 4)
        return pb_meta, metrics

    pb_all_df, pb_all_metrics = score_pseudobulk_set(pb_all_exprs, pb_all_metas, "All_Cells_Pseudobulk")
    pb_eos_df, pb_eos_metrics = score_pseudobulk_set(pb_eos_exprs, pb_eos_metas, "Putative_Eos_Pseudobulk")

    pb_combined = pd.concat([pb_all_df, pb_eos_df], ignore_index=True)
    pb_combined.to_csv(SC_DIR / "scrna_pseudobulk_blind_transfer.csv", index=False)

    val_summary = {
        "cell_level_validation": cell_stats,
        "pseudobulk_all_cells_blind_transfer": pb_all_metrics,
        "pseudobulk_eosinophils_blind_transfer": pb_eos_metrics,
    }
    (SC_DIR / "scrna_validation_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    print("\n=== Cross-Modality Bulk -> scRNA-seq Donor Pseudobulk Blind Transfer ===", flush=True)
    print(json.dumps(val_summary, indent=2), flush=True)

    # -----------------------------------------------------------------------
    # 5. Publication Figures (Fig 9 & Fig 10)
    # -----------------------------------------------------------------------
    # Fig 9: Single-Cell UCell Module Validation across Cohorts
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=160)
    arm_pal = {"reactive": "#2B8CBE", "neoplastic": "#D7301F", "healthy": "#74C476", "reference_bm": "#9E9AC8", "reactive_post_tx": "#BDD7E7"}

    # Panel A: All cells Net Neoplastic Index by cohort-group
    p_df = plot_cells[plot_cells["arm"].isin(arm_pal.keys())].copy()
    p_df["lbl"] = p_df["study_id"] + " | " + p_df["clinical_group"]
    ord_a = p_df.groupby("lbl")["Net_Neoplastic_Index"].median().sort_values().index.tolist()
    lbl_arm = p_df.groupby("lbl")["arm"].first().to_dict()
    pal_a = {l: arm_pal[lbl_arm[l]] for l in ord_a}
    sns.boxplot(data=p_df, x="Net_Neoplastic_Index", y="lbl", order=ord_a, palette=pal_a, fliersize=1.2, ax=axes[0])
    axes[0].axvline(0.0, ls="--", color="gray", lw=0.8)
    axes[0].set_title("A. Single-Cell Net Neoplastic Index (All Cells)")
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="y", labelsize=7.0)

    # Panel B: Putative Eosinophils ONLY Net Neoplastic Index
    pe_df = p_df[p_df["putative_eos"]].copy()
    vc = pe_df["lbl"].value_counts()
    pe_df = pe_df[pe_df["lbl"].isin(vc[vc >= 15].index)]
    if not pe_df.empty:
        ord_b = pe_df.groupby("lbl")["Net_Neoplastic_Index"].median().sort_values().index.tolist()
        pal_b = {l: arm_pal[lbl_arm[l]] for l in ord_b}
        sns.boxplot(data=pe_df, x="Net_Neoplastic_Index", y="lbl", order=ord_b, palette=pal_b, fliersize=1.5, ax=axes[1])
        axes[1].axvline(0.0, ls="--", color="gray", lw=0.8)
        axes[1].set_title("B. Single-Cell Net Neoplastic Index (Putative Eosinophils)")
        axes[1].set_ylabel("")
        axes[1].tick_params(axis="y", labelsize=7.0)

    # Panel C: 2D Biological State Space (Module A Reactive vs Module B+C Clonal/Immature) by Arm
    for arm_k in ["reactive", "healthy", "reference_bm", "neoplastic"]:
        sub = p_df[p_df["arm"] == arm_k]
        if sub.empty:
            continue
        sub_s = sub.sample(n=min(len(sub), 1200), random_state=42)
        y_bc = 0.5 * (sub_s["Module_B_Clonal_TK"] + sub_s["Module_C_BM_Immature"])
        axes[2].scatter(sub_s["Module_A_Reactive"], y_bc, s=8, alpha=0.35, color=arm_pal[arm_k], label=f"{arm_k} (n={len(sub)})")
    axes[2].set_xlabel("Module A Score (Reactive Polarization, UCell)")
    axes[2].set_ylabel("Mean Module B+C Score (Clonal TK + BM Immature)")
    axes[2].set_title("C. Single-Cell Transcriptional State Space")
    axes[2].legend(fontsize=7.5, markerscale=2.5)

    plt.tight_layout()
    plt.savefig(SC_DIR / "fig9_scrna_single_cell_module_validation.png")
    plt.close()

    # Fig 10: Donor-Level Pseudobulk Blind Transfer ROC & Donor Probabilities
    if not pb_all_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
        ev = pb_all_df[pb_all_df["arm"].isin(["reactive", "neoplastic"])].copy()
        if len(ev["arm"].unique()) == 2:
            yt = (ev["arm"] == "neoplastic").astype(int).to_numpy()
            for col, lbl, col_c in [
                ("prob_Frozen_RankENet", "Frozen Bulk Rank-ElasticNet", "#D7301F"),
                ("prob_Frozen_RankXGB", "Frozen Bulk Rank-XGBoost", "#FC8D59"),
                ("prob_Frozen_kTSP", "Frozen Bulk k-TSP (12 pairs)", "#006837"),
                ("pb_Net_Module_Score", "Bulk Meta-DE Module B+C − A", "#2B8CBE"),
            ]:
                fpr, tpr, _ = roc_curve(yt, ev[col].to_numpy())
                a = roc_auc_score(yt, ev[col].to_numpy())
                axes[0].plot(fpr, tpr, lw=2.1, color=col_c, label=f"{lbl} (AUC={a:.3f})")
            axes[0].plot([0, 1], [0, 1], "k--", lw=0.9)
            axes[0].set_xlabel("False Positive Rate")
            axes[0].set_ylabel("True Positive Rate")
            axes[0].set_title(f"A. Cross-Modality Bulk → scRNA-seq Pseudobulk ROC (n={len(ev)} donors)")
            axes[0].legend(fontsize=8.0, loc="lower right")

        # Panel B: Per-Cohort-Group Donor Predicted Probabilities (Frozen Bulk k-TSP & Rank-ENet)
        pb_plot = pb_all_df[pb_all_df["arm"].isin(["reactive", "neoplastic", "healthy", "reference_bm"])].copy()
        pb_plot["grp_lbl"] = pb_plot["study_id"] + " | " + pb_plot["clinical_group"]
        ord_p = pb_plot.groupby("grp_lbl")["prob_Frozen_kTSP"].median().sort_values().index.tolist()
        grp_arm = pb_plot.groupby("grp_lbl")["arm"].first().to_dict()
        pal_p = {l: arm_pal[grp_arm[l]] for l in ord_p}
        sns.boxplot(data=pb_plot, x="prob_Frozen_kTSP", y="grp_lbl", order=ord_p, palette=pal_p, ax=axes[1])
        sns.stripplot(data=pb_plot, x="prob_Frozen_kTSP", y="grp_lbl", order=ord_p, color="black", size=4.0, alpha=0.75, ax=axes[1])
        axes[1].axvline(0.5, ls="--", color="red", lw=1.0)
        axes[1].set_xlabel("Frozen Bulk k-TSP Neoplastic Score (Zero Retraining)")
        axes[1].set_ylabel("")
        axes[1].set_title("B. Donor-Level Blind Transfer Across All scRNA-seq Cohorts")
        axes[1].tick_params(axis="y", labelsize=7.2)

        plt.tight_layout()
        plt.savefig(SC_DIR / "fig10_unanchored_diagnostic.png")
        plt.close()
        print("Saved Fig 9 & Fig 10 in results/scrna/.", flush=True)


if __name__ == "__main__":
    main()
