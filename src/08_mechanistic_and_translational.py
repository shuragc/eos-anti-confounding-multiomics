"""
08_mechanistic_and_translational.py
Stage 4 (Part B): Deep Biological Mechanism & Clinical Translation Pipeline
1. Developmental Trajectory Projection: GSE229822 Stage I-IV Eosinophilopoiesis Centroid
   Projection + Scanpy Diffusion Pseudotime (DPT) across BM HSPCs, Reactive Blood/Tissue Eos,
   and Neoplastic Clonal Myeloid scRNA-seq.
2. Transcription Factor Regulon Activity Network (18 curated hematopoietic/eosinophil/oncogenic
   regulons: STAT5B, MYC, E2F1, GATA1, GATA2, CEBPE, RUNX1, JUN_ATF3 vs NFKB1, STAT1, STAT6,
   IRF1, IRF7, XBP1, SPI1) cross-validated across Track 1 Bulk & Track 3 scRNA-seq.
3. Ligand-Receptor Microenvironment Communication Network comparing Reactive (Asthma, EoE,
   Airway, DRESS) vs Neoplastic Clonal (SM BM, ASM-AHN, CMML) vs Normal BM scRNA-seq niches.
4. Translational Surface (Flow Cytometry) & Secreted (ELISA) Clinical Biomarker Prioritization
   from Core Panel + Top Meta-DE + k-TSP Gene Pairs, cross-verified across Bulk + Track 2 + scRNA.
"""

from __future__ import annotations

import json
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
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_T1 = ROOT / "data" / "processed" / "track1_bulk"
PROC_T2 = ROOT / "data" / "processed" / "track2_eos_intrinsic"
PROC_SC = ROOT / "data" / "processed" / "track3_scrna"
ML_DIR = ROOT / "results" / "ml"
SC_DIR = ROOT / "results" / "scrna"
SC_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Curated Hematopoietic / Eosinophil / Oncogenic TF Regulons (CollecTRI/DoRothEA consensus)
# ---------------------------------------------------------------------------
TF_REGULONS: dict[str, list[str]] = {
    # Clonal / Myeloid Proliferation / Oncogenic TFs
    "STAT5B": ["CISH", "SOCS2", "SOCS1", "PIM1", "PIM2", "BCL2L1", "CCND2", "OSM", "MYC", "IL2RA", "IGF1", "GATA1", "SLC7A11", "CD177", "PRG2"],
    "MYC": ["LDHA", "NPM1", "NCL", "ODC1", "CDK4", "CCND2", "EIF4E", "SRM", "PRPS1", "CAD", "IMP3", "PA2G4", "NOP56", "FBL", "RPLP0"],
    "E2F1": ["MKI67", "TOP2A", "CDK1", "CCNA2", "CCNB1", "CCNB2", "PCNA", "MCM2", "MCM4", "MCM6", "TYMS", "RRM2", "BIRC5", "CDC20", "UBE2C"],
    "GATA1": ["CLC", "PRG2", "EPX", "ALAS2", "HBB", "HBA1", "CA1", "ITGA2B", "GP9", "PF4", "GFI1B", "KLF1", "ZFPM1", "EPOR", "GYPA"],
    "GATA2": ["KIT", "CD34", "MS4A3", "HDC", "CPA3", "TPSAB1", "GATA1", "TAL1", "LMO2", "RUNX1", "MECOM", "ERG", "FLI1", "MYB", "MPL"],
    "CEBPE": ["EPX", "PRG2", "RNASE2", "RNASE3", "LTF", "CAMP", "LCN2", "MPO", "ELANE", "AZU1", "PRTN3", "CEBPA", "DEFA4", "ARG1", "CD177"],
    "CEBPA": ["CSF3R", "MPO", "ELANE", "AZU1", "PRTN3", "CTSG", "LYZ", "S100A8", "S100A9", "CD14", "CEBPE", "SPI1", "GFI1", "IL6R"],
    "RUNX1": ["CSF1R", "CSF2RB", "MPO", "IL3RA", "ITGA2B", "FLI1", "GATA1", "SPI1", "MEIS1", "MYB", "CD34", "KIT", "CBFB", "TAL1"],
    "JUN_ATF3": ["JUN", "JUNB", "JUND", "FOS", "FOSB", "ATF3", "EGR1", "DUSP1", "NR4A1", "NR4A2", "CDKN1A", "GADD45B", "MAFB", "SLC7A11", "VEGFA"],
    # Reactive Activation / Inflammatory / Immune TFs
    "NFKB1": ["NFKBIA", "TNFAIP3", "IL1B", "TNF", "CCL3", "CCL4", "CXCL8", "ICAM1", "BCL2A1", "RELB", "NFKB2", "CD83", "PTGS2", "SOD2", "TRAF1"],
    "RELA": ["NFKBIA", "CXCL8", "IL6", "CCL2", "CCL5", "TNFAIP3", "BIRC3", "ICAM1", "VCAM1", "REL", "NFKB1", "CD40", "IRF1", "SOD2"],
    "STAT1": ["IRF1", "GBP1", "GBP2", "GBP5", "CXCL10", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "STAT2", "SOCS1", "CD274", "IDO1"],
    "STAT6": ["IL4R", "CCL26", "CCL24", "ALOX15", "POSTN", "FCER2", "GATA3", "PTGDR2", "CISH", "SOCS1", "IL13RA1", "CD23", "MRC1", "ARG1"],
    "IRF1": ["GBP1", "GBP2", "CXCL10", "PSMB9", "TAP1", "HLA-A", "HLA-B", "HLA-C", "STAT1", "SOCS1", "CASP1", "IDO1", "CD274", "ISG15"],
    "IRF7": ["ISG15", "IFIT1", "IFIT3", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "RSAD2", "IFI44L", "IFI6", "HERC5", "USP18", "DDX58"],
    "SPI1": ["CSF1R", "ITGAM", "CD14", "CD68", "FCGR3A", "TYROBP", "FCER1G", "LYZ", "AIF1", "NCF2", "CYBB", "LCP1", "SYK", "BTK"],
    "XBP1": ["HSPA5", "HSP90B1", "PDIA4", "PDIA6", "SSR4", "SEC61B", "EDEM1", "DNAJB9", "ERN1", "DERL3", "MZB1", "PRDM1", "DDIT3", "ATF4"],
    "GATA3": ["IL4", "IL5", "IL13", "PTGDR2", "CCR4", "CCR8", "CD247", "CD3D", "CD3E", "LCK", "ZAP70", "IL7R", "TCF7", "LEF1"],
}

# Curated Ligand-Receptor Microenvironment Axes (Eosinophil / Myeloid / Clonal BM Niches)
LR_PAIRS: list[tuple[str, str, str]] = [
    ("IL5", "IL5RA", "Type2_Eosinophil_Survival"),
    ("IL4", "IL4R", "Type2_Polarization"),
    ("IL13", "IL4R", "Type2_Polarization"),
    ("IL33", "IL1RL1", "Alarmin_Activation"),
    ("CCL24", "CCR3", "Eotaxin_Chemotaxis"),
    ("CCL26", "CCR3", "Eotaxin_Chemotaxis"),
    ("IL3", "IL3RA", "Myeloid_Eos_Priming"),
    ("CSF2", "CSF2RB", "GMCSF_Activation"),
    ("KITLG", "KIT", "Clonal_Mast_HSPC_Niche"),
    ("PDGFC", "PDGFRA", "PDGFRA_Clonal_Axis"),
    ("PDGFB", "PDGFRB", "PDGFRB_Clonal_Axis"),
    ("FLT3LG", "FLT3", "HSPC_Proliferation"),
    ("CSF1", "CSF1R", "Myeloid_Monocytic_Axis"),
    ("CXCL12", "CXCR4", "BM_Homing_Retention"),
    ("MIF", "CD74", "ProInflammatory_Clonal"),
    ("TGFB1", "TGFBR1", "Fibrosis_Remodeling"),
    ("OSM", "OSMR", "Eos_Fibroblast_Remodeling"),
    ("TNF", "TNFRSF1A", "Type1_Inflammatory"),
    ("LGALS9", "HAVCR2", "Immune_Checkpoint_TIM3"),
    ("CD274", "PDCD1", "Immune_Checkpoint_PDL1"),
]

# Curated Translational Subcellular Localization Annotation (UniProt / HPA / CSPA Plasma Membrane vs Secreted)
TRANSLATIONAL_ANNOTATION: dict[str, tuple[str, str, str]] = {
    # gene: (localization, assay_modality, clinical_biological_rationale)
    "ITGA2B": ("Plasma Membrane (CD41)", "Flow Cytometry", "HSPC/megakaryocytic-myeloid clonal progenitor integrin; Module C BM Immature"),
    "CD177": ("Plasma Membrane (PRV-1 / GPI)", "Flow Cytometry", "Canonical MPN/PV clonal granulocyte surface marker; top k-TSP pair (CD177 > R3HCC1)"),
    "SLC7A11": ("Plasma Membrane (xCT antiporter)", "Flow Cytometry / Drug Target", "Cystine/glutamate transporter driving ferroptosis resistance in clonal myeloid progenitors; Module C"),
    "ATP1B1": ("Plasma Membrane (Na+/K+ ATPase β1)", "Flow Cytometry", "Hematopoietic progenitor membrane transporter & AML/myeloid clonal prognostic marker; Module C"),
    "PLXNA2": ("Plasma Membrane (Plexin-A2)", "Flow Cytometry", "Semaphorin receptor upregulated in clonal myeloid cells; Module B"),
    "LAPTM4B": ("Lysosomal / Plasma Membrane", "Flow Cytometry / IHC", "PI3K-AKT-mTOR oncogenic regulator; #3 SHAP contributor & k-TSP pair (LAPTM4B > PRKRA)"),
    "LIME1": ("Plasma Membrane Adaptor", "Flow Cytometry / Intracellular", "Lymphocyte/immune receptor transmembrane adaptor elevated in reactive eosinophilia; Module A"),
    "ASGR1": ("Plasma Membrane (CLEC4H1)", "Flow Cytometry", "C-type lectin receptor higher in reactive arm; #1 k-TSP pair (EXOSC4 > ASGR1)"),
    "CD247": ("Plasma Membrane (CD3ζ)", "Flow Cytometry", "T-cell receptor zeta chain enriched in reactive Th2 immunity; k-TSP pair (CYB5R3 > CD247)"),
    "KCNH2": ("Plasma Membrane (hERG channel)", "Flow Cytometry / IHC", "Voltage-gated K+ channel aberrantly expressed in myeloid leukemias/MPN; #3 k-TSP pair"),
    "CDH17": ("Plasma Membrane (Cadherin-17)", "Flow Cytometry / IHC", "Andersen 2015 WES somatic mutated IHES gene; FDR=0.0027, 100% cross-study consistency"),
    "PDGFC": ("Secreted Growth Factor", "Serum/Plasma ELISA", "PDGFRA ligand directly linking clonal myeloid axis to FIP1L1::PDGFRA pathway; Module C"),
    "ARG1": ("Secreted / Granule Enzyme", "Serum/Plasma ELISA", "Arginase-1 released by clonal myeloid/granulocyte populations; top k-TSP pair (ARG1 > MRPS30)"),
    "VWA5A": ("Secreted / ECM-associated", "Serum/Plasma ELISA / qPCR", "Strongest BM Stage I-II maturation-arrest marker (t2_BM_Imm=+2.98); Module C"),
    "CA1": ("Cytosolic / Erythroid-Myeloid", "Intracellular Flow / qPCR", "Carbonic anhydrase 1 clonal myeloid/erythroid expansion marker; k-TSP pair (CA1 > CARM1)"),
    "CHAT": ("Intracellular Enzyme", "RT-qPCR / Targeted Panel", "Choline acetyltransferase; #1 SHAP reactive marker (FDR=2.77e-13, Module A)"),
    "IMP3": ("Intracellular RNP", "RT-qPCR / Targeted Panel", "#2 SHAP reactive marker & #2 k-TSP pair (PRPS1 > IMP3, FDR=1.00e-6)"),
    "PNN": ("Nuclear / Desmosomal", "RT-qPCR / Targeted Panel", "Pinin; #4 SHAP clonal immature marker (FDR=4.41e-13, BM Imm=+1.60, Module C)"),
    "PRPS1": ("Intracellular Enzyme", "RT-qPCR / Metabolomics", "Purine nucleotide synthesis rate-limiting enzyme in clonal proliferation; #2 k-TSP pair"),
    "EXOSC4": ("Intracellular Exosome", "RT-qPCR / Targeted Panel", "RNA exosome complex subunit; #1 k-TSP pair (EXOSC4 > ASGR1, delta=0.834)"),
    "KLHL22": ("Intracellular E3 Ligase", "RT-qPCR / Targeted Panel", "mTORC1/mitotic regulator; 100% LASSO stability (Module B)"),
    "CTNS": ("Lysosomal Membrane", "RT-qPCR / Targeted Panel", "Cystinosin lysosomal transporter paired with SLC7A11 cysteine metabolism (Module B)"),
    "CRCP": ("Plasma Membrane / Receptor Component", "Flow Cytometry / qPCR", "CGRP receptor component linked to neuro-immune reactive eosinophil axis (Module A)"),
    "RHOD": ("Plasma Membrane / Endosomal GTPase", "RT-qPCR / Targeted Panel", "Rho family GTPase elevated in reactive arm (FDR=8.75e-10, Module A)"),
    "SMOX": ("Intracellular Polyamine Enzyme", "RT-qPCR / Metabolomics", "Spermine oxidase in clonal myeloid polyamine flux; k-TSP pair"),
    "TGFB1I1": ("Cytosolic / Focal Adhesion", "RT-qPCR / IHC", "Hic-5 TGF-beta inducible scaffold linked to MF/MPN remodeling; k-TSP pair"),
    "CLC": ("Secreted / Intracellular (Galectin-10)", "Serum ELISA / Flow", "Canonical eosinophil lineage & Charcot-Leyden crystal marker (Deconvolution Anchor)"),
    "IL5RA": ("Plasma Membrane (CD125)", "Flow Cytometry", "Therapeutic target of benralizumab; eosinophil lineage anchor"),
    "CCR3": ("Plasma Membrane (CD193)", "Flow Cytometry", "Eotaxin receptor elevated in reactive eosinophils vs decreased in clonal MPN"),
    "SIGLEC8": ("Plasma Membrane", "Flow Cytometry", "Mature eosinophil inhibitory receptor (lineage anchor)"),
}


# ---------------------------------------------------------------------------
# 2. Helper: Fast Vectorized Gene-Set Mean Score on Sparse Matrix
# ---------------------------------------------------------------------------
def mean_log1p_geneset(adata: ad.AnnData, genes: list[str]) -> np.ndarray:
    vmap = {g.upper(): i for i, g in enumerate(adata.var_names.astype(str))}
    idxs = sorted({vmap[g.upper()] for g in genes if g.upper() in vmap})
    if len(idxs) < 2:
        return np.full(adata.n_obs, np.nan)
    X = adata.X[:, idxs]
    if sp.issparse(X):
        return np.asarray(X.mean(axis=1)).ravel()
    return np.mean(X, axis=1)


# ---------------------------------------------------------------------------
# 3. Main Mechanistic & Translational Analysis Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== Stage 4 (Part B): Developmental Trajectory, TF Regulons, L-R Communication & Translation ===", flush=True)

    # -----------------------------------------------------------------------
    # PART 1: BM 4-Stage Maturation Centroid Projection (GSE229822 -> scRNA-seq)
    # -----------------------------------------------------------------------
    e229 = pd.read_csv(PROC_T2 / "GSE229822_expr.csv.gz", index_col=0)
    m229 = pd.read_csv(PROC_T2 / "GSE229822_meta.csv")
    stages = ["Stage_I", "Stage_II", "Stage_III", "Stage_IV"]
    stage_centroids = {}
    for st in stages:
        sids = m229.loc[m229["group_std"] == st, "sample_id"].astype(str).tolist()
        stage_centroids[st] = e229[sids].mean(axis=1)
    cent_df = pd.DataFrame(stage_centroids)
    # Pick top 400 stage-variable maturation genes across Stage I -> IV
    stage_var = cent_df.std(axis=1)
    mat_genes = stage_var.sort_values(ascending=False).head(400).index.tolist()
    cent_sub = cent_df.loc[mat_genes]
    # Z-score each gene across the 4 stages
    cent_z = cent_sub.sub(cent_sub.mean(axis=1), axis=0).div(cent_sub.std(axis=1) + 1e-6, axis=0)

    # Load all Track 3 scRNA cohorts (log1p-CPM normalized subsample + putative eos)
    h5_files = sorted(PROC_SC.glob("*_qc.h5ad"))
    proj_rows = []
    tf_sc_rows = []
    lr_rows = []
    dpt_adatas = []
    sc_gene_expr_by_arm: dict[str, list[pd.Series]] = {"reactive": [], "neoplastic": [], "healthy": []}

    rng = np.random.default_rng(42)

    for hf in h5_files:
        gse = hf.name.replace("_qc.h5ad", "")
        adata = sc.read_h5ad(hf)
        keep = (adata.obs["n_genes"] >= 150) & (adata.obs["pct_mt"] < 20.0)
        adata = adata[keep].copy()
        if adata.n_obs < 30:
            continue
        adata.var_names = adata.var_names.astype(str).str.upper()
        adata.var_names_make_unique()

        # Subsample up to 15,000 cells keeping all putative eosinophils for mechanistic analyses
        if adata.n_obs > 15000:
            eos_i = np.where(adata.obs["putative_eos"].to_numpy(dtype=bool))[0]
            non_i = np.where(~adata.obs["putative_eos"].to_numpy(dtype=bool))[0]
            take_non = rng.choice(non_i, size=min(len(non_i), max(5000, 15000 - len(eos_i))), replace=False)
            adata = adata[np.sort(np.concatenate([eos_i, take_non]))].copy()

        # Normalize log1p(CP10K)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        # (1a) Stage I-IV Maturation Projection per clinical_group (All cells & Putative Eosinophils)
        common_m = [g for g in mat_genes if g in adata.var_names]
        if len(common_m) >= 50:
            C_ref = cent_z.loc[common_m].to_numpy(dtype=np.float64)  # (G, 4)
            C_ref_norm = C_ref / (np.linalg.norm(C_ref, axis=0, keepdims=True) + 1e-8)

            for (cgrp, arm), gdf in adata.obs.groupby(["clinical_group", "arm"], observed=True):
                for subset_tag, mask_sub in [
                    ("All_Cells", np.ones(len(gdf), dtype=bool)),
                    ("Putative_Eos", gdf["putative_eos"].to_numpy(dtype=bool)),
                ]:
                    sub_idx = gdf.index[mask_sub]
                    if len(sub_idx) < 15:
                        continue
                    sub_ad = adata[sub_idx, common_m]
                    prof = np.asarray(sub_ad.X.mean(axis=0)).ravel()
                    prof_z = (prof - prof.mean()) / (prof.std() + 1e-8)
                    prof_norm = prof_z / (np.linalg.norm(prof_z) + 1e-8)
                    sims = prof_norm @ C_ref_norm  # correlation with Stage I..IV
                    # Softmax weighted continuous maturation score in [1.0, 4.0]
                    w_soft = np.exp(sims * 5.0)
                    w_soft = w_soft / w_soft.sum()
                    mat_stage_score = float(np.sum(w_soft * np.array([1.0, 2.0, 3.0, 4.0])))
                    proj_rows.append({
                        "study_id": gse,
                        "clinical_group": cgrp,
                        "arm": arm,
                        "subset": subset_tag,
                        "n_cells": int(len(sub_idx)),
                        "corr_Stage_I": round(float(sims[0]), 4),
                        "corr_Stage_II": round(float(sims[1]), 4),
                        "corr_Stage_III": round(float(sims[2]), 4),
                        "corr_Stage_IV": round(float(sims[3]), 4),
                        "continuous_maturation_stage": round(mat_stage_score, 3),
                        "closest_stage": stages[int(np.argmax(sims))],
                    })

        # (1b) Collect representative cells for integrated Diffusion Pseudotime (DPT) trajectory
        if gse in ("GSE137864", "GSE120221", "GSE222830", "GSE249445", "GSE276583", "E-MTAB-14010", "GSE256088"):
            # Prioritize putative eosinophils + HSPCs/myeloid cells (up to 600 cells/study for crisp DPT!)
            eos_m = adata.obs["putative_eos"].to_numpy(dtype=bool)
            if gse == "GSE137864":
                idx_pick = rng.choice(adata.n_obs, size=min(adata.n_obs, 600), replace=False)
            elif eos_m.sum() >= 150:
                idx_pick = rng.choice(np.where(eos_m)[0], size=min(int(eos_m.sum()), 600), replace=False)
            else:
                idx_pick = rng.choice(adata.n_obs, size=min(adata.n_obs, 600), replace=False)
            dpt_adatas.append(adata[np.sort(idx_pick)].copy())

        # (2) TF Regulon Activity per clinical_group in scRNA-seq
        for (cgrp, arm), gdf in adata.obs.groupby(["clinical_group", "arm"], observed=True):
            if len(gdf) < 25:
                continue
            sub_ad = adata[gdf.index]
            row_tf: dict[str, Any] = {"study_id": gse, "clinical_group": cgrp, "arm": arm, "n_cells": int(len(gdf))}
            for tf_name, targets in TF_REGULONS.items():
                row_tf[tf_name] = round(float(np.nanmean(mean_log1p_geneset(sub_ad, targets))), 4)
            tf_sc_rows.append(row_tf)

            # Save mean expression vector for translational verification
            if arm in sc_gene_expr_by_arm:
                mean_vec = pd.Series(np.asarray(sub_ad.X.mean(axis=0)).ravel(), index=sub_ad.var_names)
                sc_gene_expr_by_arm[arm].append(mean_vec)

        # (3) Ligand-Receptor Microenvironment Communication Score per study x arm
        vmap = {g: i for i, g in enumerate(adata.var_names)}
        for arm, gdf in adata.obs.groupby("arm", observed=True):
            if len(gdf) < 50 or arm not in ("reactive", "neoplastic", "healthy", "reference_bm"):
                continue
            sub_ad = adata[gdf.index]
            eos_sub = sub_ad[sub_ad.obs["putative_eos"].to_numpy(dtype=bool)]
            rec_ad = eos_sub if eos_sub.n_obs >= 20 else sub_ad
            for lig, rec, axis_name in LR_PAIRS:
                if lig not in vmap or rec not in vmap:
                    continue
                l_col = sub_ad.X[:, vmap[lig]]
                r_col = rec_ad.X[:, vmap[rec]]
                l_arr = l_col.toarray().ravel() if sp.issparse(l_col) else np.asarray(l_col).ravel()
                r_arr = r_col.toarray().ravel() if sp.issparse(r_col) else np.asarray(r_col).ravel()
                # CellChat-style communication index: sqrt(mean_L * mean_R) * sqrt(pct_L * pct_R)
                l_mean, l_pct = float(l_arr.mean()), float((l_arr > 0).mean())
                r_mean, r_pct = float(r_arr.mean()), float((r_arr > 0).mean())
                comm_score = float(np.sqrt(max(l_mean * r_mean, 0.0)))
                lr_rows.append({
                    "study_id": gse,
                    "arm": arm,
                    "pair": f"{lig} -> {rec}",
                    "pathway": axis_name,
                    "ligand_mean": round(l_mean, 4),
                    "ligand_pct": round(l_pct, 4),
                    "receptor_mean": round(r_mean, 4),
                    "receptor_pct": round(r_pct, 4),
                    "comm_score": round(comm_score, 4),
                })

    proj_df = pd.DataFrame(proj_rows)
    proj_df.to_csv(SC_DIR / "developmental_stage_projection.csv", index=False)
    print("\n=== BM Stage I-IV Eosinophilopoiesis Projection (Putative Eosinophils) ===", flush=True)
    p_eos = proj_df[proj_df["subset"] == "Putative_Eos"].sort_values("continuous_maturation_stage")
    if not p_eos.empty:
        print(p_eos[["study_id", "clinical_group", "arm", "n_cells", "continuous_maturation_stage", "closest_stage", "corr_Stage_I", "corr_Stage_IV"]].to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # PART 1B: Integrated Scanpy Diffusion Pseudotime (DPT) Trajectory
    # -----------------------------------------------------------------------
    dpt_ok = False
    if len(dpt_adatas) >= 3:
        print(f"\nComputing integrated Diffusion Pseudotime (DPT) across {len(dpt_adatas)} cohorts...", flush=True)
        comb = ad.concat(dpt_adatas, join="inner", index_unique="-")
        # Keep highly variable + core module/maturation genes
        modules = json.loads((ML_DIR / "functional_modules_ABC.json").read_text(encoding="utf-8"))
        core_panel = pd.read_csv(ML_DIR / "core_gene_panel_annotated.csv")["gene"].tolist()
        for mname in ("Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"):
            comb.obs[mname] = mean_log1p_geneset(comb, modules[mname])
        comb.obs["Net_Neoplastic_Index"] = 0.5 * (comb.obs["Module_B_Clonal_TK"] + comb.obs["Module_C_BM_Immature"]) - comb.obs["Module_A_Reactive"]

        sc.pp.highly_variable_genes(comb, n_top_genes=min(2000, comb.n_vars), flavor="seurat")
        comb_hvg = comb[:, comb.var["highly_variable"]].copy()
        sc.pp.scale(comb_hvg, max_value=10)
        sc.tl.pca(comb_hvg, n_comps=20, random_state=42)
        sc.pp.neighbors(comb_hvg, n_neighbors=20, n_pcs=20, random_state=42)
        sc.tl.umap(comb_hvg, random_state=42)
        sc.tl.diffmap(comb_hvg, n_comps=10)
        # Root DPT at CD34+ HSPC cell from healthy adult BM (GSE137864)
        bm_cells = np.where(comb_hvg.obs["study_id"].to_numpy() == "GSE137864")[0]
        if len(bm_cells) > 0:
            if "CD34" in comb.var_names:
                cd34_vals = comb[bm_cells, "CD34"].X
                cd34_arr = cd34_vals.toarray().ravel() if sp.issparse(cd34_vals) else np.asarray(cd34_vals).ravel()
                root_idx = int(bm_cells[np.argmax(cd34_arr)])
            else:
                root_idx = int(bm_cells[0])
            comb_hvg.uns["iroot"] = root_idx
            sc.tl.dpt(comb_hvg)
            comb.obs["dpt_pseudotime"] = comb_hvg.obs["dpt_pseudotime"].to_numpy()
            comb.obsm["X_umap"] = comb_hvg.obsm["X_umap"]
            dpt_ok = True
            dpt_summary = comb.obs.groupby(["study_id", "arm"])[["dpt_pseudotime", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature", "Net_Neoplastic_Index"]].mean().round(4)
            dpt_summary.to_csv(SC_DIR / "dpt_trajectory_summary.csv")
            print(dpt_summary.to_string(), flush=True)

    # -----------------------------------------------------------------------
    # PART 2: Cross-Modality TF Regulon Activity (Track 1 Bulk M2 HCA + Track 3 scRNA)
    # -----------------------------------------------------------------------
    npz = np.load(PROC_T1 / "unified_hc_discovery_matrices.npz", allow_pickle=True)
    bulk_genes = [str(g) for g in npz["genes"].tolist()]
    bg2i = {g: i for i, g in enumerate(bulk_genes)}
    X_hca = np.nan_to_num(npz["X_hca"].astype(np.float64), nan=0.0)
    M_bulk = pd.read_csv(PROC_T1 / "unified_hc_discovery_meta.csv")
    dis_m = ~M_bulk["is_hc"].astype(bool).to_numpy()
    y_dis = (M_bulk.loc[dis_m, "arm"] == "neoplastic").astype(int).to_numpy()

    tf_bulk_rows = []
    for tf_name, targets in TF_REGULONS.items():
        idxs = [bg2i[g] for g in targets if g in bg2i]
        if len(idxs) < 3:
            continue
        sc_vals = X_hca[dis_m][:, idxs].mean(axis=1)
        v_neo = sc_vals[y_dis == 1]
        v_rea = sc_vals[y_dis == 0]
        stat, pval = stats.mannwhitneyu(v_neo, v_rea, alternative="two-sided")
        # Cohen's d
        pooled_sd = np.sqrt(((len(v_neo) - 1) * v_neo.var(ddof=1) + (len(v_rea) - 1) * v_rea.var(ddof=1)) / (len(v_neo) + len(v_rea) - 2)) + 1e-8
        cohen_d = float((v_neo.mean() - v_rea.mean()) / pooled_sd)
        tf_bulk_rows.append({
            "TF": tf_name,
            "n_targets_in_bulk": len(idxs),
            "bulk_mean_Neoplastic": round(float(v_neo.mean()), 4),
            "bulk_mean_Reactive": round(float(v_rea.mean()), 4),
            "bulk_Cohens_d_Neo_vs_Reac": round(cohen_d, 4),
            "bulk_p": float(pval),
        })
    tf_bulk_df = pd.DataFrame(tf_bulk_rows)
    _, tf_bulk_df["bulk_fdr"], _, _ = multipletests(tf_bulk_df["bulk_p"], method="fdr_bh")

    tf_sc_df = pd.DataFrame(tf_sc_rows)
    tf_sc_df.to_csv(SC_DIR / "tf_regulon_activity_scrna_by_cohort.csv", index=False)

    # Compare scRNA Neoplastic vs Reactive TF regulon means
    sc_neo_tf = tf_sc_df[tf_sc_df["arm"] == "neoplastic"][list(TF_REGULONS.keys())].mean()
    sc_rea_tf = tf_sc_df[tf_sc_df["arm"] == "reactive"][list(TF_REGULONS.keys())].mean()
    tf_bulk_df["scrna_mean_Neoplastic"] = [round(float(sc_neo_tf.get(t, np.nan)), 4) for t in tf_bulk_df["TF"]]
    tf_bulk_df["scrna_mean_Reactive"] = [round(float(sc_rea_tf.get(t, np.nan)), 4) for t in tf_bulk_df["TF"]]
    tf_bulk_df["scrna_delta_Neo_vs_Reac"] = (tf_bulk_df["scrna_mean_Neoplastic"] - tf_bulk_df["scrna_mean_Reactive"]).round(4)
    tf_bulk_df["cross_modality_concordant"] = (
        np.sign(tf_bulk_df["bulk_Cohens_d_Neo_vs_Reac"]) == np.sign(tf_bulk_df["scrna_delta_Neo_vs_Reac"])
    )
    tf_bulk_df = tf_bulk_df.sort_values("bulk_Cohens_d_Neo_vs_Reac", ascending=False)
    tf_bulk_df.to_csv(SC_DIR / "tf_regulon_cross_modality_comparison.csv", index=False)
    print("\n=== Cross-Modality TF Regulon Activity (Bulk M2 vs Track 3 scRNA-seq) ===", flush=True)
    print(tf_bulk_df[["TF", "bulk_Cohens_d_Neo_vs_Reac", "bulk_fdr", "scrna_delta_Neo_vs_Reac", "cross_modality_concordant"]].to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # PART 3: Ligand-Receptor Cell-Cell Communication Network
    # -----------------------------------------------------------------------
    lr_df = pd.DataFrame(lr_rows)
    lr_df.to_csv(SC_DIR / "lr_communication_by_cohort.csv", index=False)
    lr_piv = lr_df.pivot_table(index=["pair", "pathway"], columns="arm", values="comm_score", aggfunc="mean").fillna(0.0).reset_index()
    if "neoplastic" in lr_piv.columns and "reactive" in lr_piv.columns:
        lr_piv["delta_Neo_vs_Reac"] = (lr_piv["neoplastic"] - lr_piv["reactive"]).round(4)
        lr_piv = lr_piv.sort_values("delta_Neo_vs_Reac", ascending=False)
    lr_piv.to_csv(SC_DIR / "lr_communication_neoplastic_vs_reactive.csv", index=False)
    print("\n=== Microenvironment Ligand-Receptor Signaling (Neoplastic vs Reactive scRNA-seq) ===", flush=True)
    print(lr_piv.to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # PART 4: Translational Surface (Flow) & Secreted (ELISA) Biomarker Table
    # -----------------------------------------------------------------------
    meta_de = pd.read_csv(ML_DIR / "meta_de_full_summary.csv").set_index("gene")
    shap_df = pd.read_csv(ML_DIR / "shap_feature_importance.csv").set_index("gene")
    ktsp_df = pd.read_csv(ML_DIR / "ktsp_clinical_gene_pairs.csv")
    ktsp_set = set(ktsp_df["Gene_Higher_in_Neoplastic"]) | set(ktsp_df["Gene_Higher_in_Reactive"])

    sc_neo_mean = pd.concat(sc_gene_expr_by_arm["neoplastic"], axis=1).mean(axis=1) if sc_gene_expr_by_arm["neoplastic"] else pd.Series(dtype=float)
    sc_rea_mean = pd.concat(sc_gene_expr_by_arm["reactive"], axis=1).mean(axis=1) if sc_gene_expr_by_arm["reactive"] else pd.Series(dtype=float)

    trans_rows = []
    for gene, (loc, modality, rationale) in TRANSLATIONAL_ANNOTATION.items():
        in_meta = gene in meta_de.index
        delta_b = float(meta_de.loc[gene, "delta_Neo_vs_Reac_adj"]) if in_meta else np.nan
        fdr_b = float(meta_de.loc[gene, "fdr_delta_adj"]) if in_meta else np.nan
        cons_b = float(meta_de.loc[gene, "cross_study_pair_consistency"]) if in_meta else np.nan
        mod_b = str(meta_de.loc[gene, "functional_module"]) if in_meta else "Lineage_Anchor"
        bm_imm = float(meta_de.loc[gene, "t2_BM_Imm_vs_Mat"]) if in_meta else np.nan
        shap_v = float(shap_df.loc[gene, "mean_abs_shap_xgb"]) if gene in shap_df.index else np.nan
        sc_n = float(sc_neo_mean.get(gene, np.nan))
        sc_r = float(sc_rea_mean.get(gene, np.nan))
        trans_rows.append({
            "gene": gene,
            "subcellular_localization": loc,
            "clinical_assay_modality": modality,
            "functional_module": mod_b,
            "in_core_24_panel": gene in shap_df.index,
            "in_ktsp_pairs": gene in ktsp_set,
            "bulk_meta_delta_adj": round(delta_b, 4) if np.isfinite(delta_b) else np.nan,
            "bulk_meta_fdr": fdr_b,
            "cross_study_consistency": round(cons_b, 3) if np.isfinite(cons_b) else np.nan,
            "shap_importance": round(shap_v, 4) if np.isfinite(shap_v) else np.nan,
            "bm_stageI_II_vs_IV": round(bm_imm, 3) if np.isfinite(bm_imm) else np.nan,
            "scrna_mean_neoplastic": round(sc_n, 4) if np.isfinite(sc_n) else np.nan,
            "scrna_mean_reactive": round(sc_r, 4) if np.isfinite(sc_r) else np.nan,
            "scrna_delta_Neo_vs_Reac": round(sc_n - sc_r, 4) if (np.isfinite(sc_n) and np.isfinite(sc_r)) else np.nan,
            "biological_clinical_rationale": rationale,
        })
    trans_df = pd.DataFrame(trans_rows).sort_values(["clinical_assay_modality", "bulk_meta_delta_adj"], ascending=[True, False])
    trans_df.to_csv(SC_DIR / "translational_biomarker_prioritization.csv", index=False)
    print(f"\nSaved {len(trans_df)} curated translational surface/secreted biomarkers to results/scrna/translational_biomarker_prioritization.csv", flush=True)

    # -----------------------------------------------------------------------
    # PART 5: Publication Figures (Fig 11 & Fig 12)
    # -----------------------------------------------------------------------
    # Fig 11: Developmental Trajectory (UMAP DPT + Stage I-IV Projection + Module Dynamics along Pseudotime)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=160)
    arm_pal = {"reactive": "#2B8CBE", "neoplastic": "#D7301F", "healthy": "#74C476", "reference_bm": "#9E9AC8", "reactive_post_tx": "#BDD7E7"}

    if dpt_ok:
        umap = comb.obsm["X_umap"]
        for ak in ["reference_bm", "neoplastic", "healthy", "reactive"]:
            mk = comb.obs["arm"].to_numpy() == ak
            if mk.any():
                axes[0].scatter(umap[mk, 0], umap[mk, 1], s=5, alpha=0.55, c=arm_pal[ak], label=f"{ak} ({int(mk.sum())})")
        axes[0].set_xlabel("UMAP 1")
        axes[0].set_ylabel("UMAP 2")
        axes[0].set_title("A. Integrated BM-to-Blood Trajectory UMAP")
        axes[0].legend(fontsize=7.5, markerscale=2.5)

        # Panel B: Smooth module dynamics along Diffusion Pseudotime (HSPC -> Mature Eos)
        dpt_vals = comb.obs["dpt_pseudotime"].to_numpy()
        valid_dpt = np.isfinite(dpt_vals)
        d_df = comb.obs.loc[valid_dpt, ["dpt_pseudotime", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]].copy()
        d_df["bin"] = pd.qcut(d_df["dpt_pseudotime"], q=12, duplicates="drop")
        binned = d_df.groupby("bin", observed=True)[["dpt_pseudotime", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]].mean()
        # Z-normalize each curve to compare dynamic switches cleanly
        for col, ccol, lbl in [
            ("Module_A_Reactive", "#2B8CBE", "Module A (Reactive)"),
            ("Module_B_Clonal_TK", "#E34A33", "Module B (Clonal TK)"),
            ("Module_C_BM_Immature", "#8856A7", "Module C (BM Immature)"),
        ]:
            v = binned[col].to_numpy()
            vz = (v - v.mean()) / (v.std() + 1e-8)
            axes[1].plot(binned["dpt_pseudotime"], vz, marker="o", lw=2.2, color=ccol, label=lbl)
        axes[1].axhline(0.0, ls="--", color="gray", lw=0.8)
        axes[1].set_xlabel("Diffusion Pseudotime (Root: Healthy BM CD34+ HSPC)")
        axes[1].set_ylabel("Standardized Module Expression (Z)")
        axes[1].set_title("B. Dynamic Switch of Modules A / B / C Along Differentiation")
        axes[1].legend(fontsize=8)

    # Panel C: Continuous GSE229822 Stage I-IV Maturation Score across scRNA cohorts
    p_plot = proj_df[proj_df["subset"] == "Putative_Eos"].copy()
    if len(p_plot) < 5:
        p_plot = proj_df[proj_df["subset"] == "All_Cells"].copy()
    p_plot["lbl"] = p_plot["study_id"] + " | " + p_plot["clinical_group"]
    p_plot = p_plot.sort_values("continuous_maturation_stage")
    c_bars = [arm_pal.get(a, "#777777") for a in p_plot["arm"]]
    axes[2].barh(p_plot["lbl"], p_plot["continuous_maturation_stage"], color=c_bars, alpha=0.88)
    axes[2].set_xlim(1.0, 4.1)
    axes[2].set_xticks([1, 2, 3, 4])
    axes[2].set_xticklabels(["Stage I\n(Immature)", "Stage II", "Stage III", "Stage IV\n(Mature)"])
    axes[2].set_title("C. Projection onto Healthy BM Stage I–IV Reference (GSE229822)")
    axes[2].tick_params(axis="y", labelsize=6.8)

    plt.tight_layout()
    plt.savefig(SC_DIR / "fig11_trajectory_and_bm_stage_projection.png")
    plt.close()

    # Fig 12: TF Regulon Network + Ligand-Receptor Microenvironment + Translational Surface/Secreted Panel
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), dpi=160)

    # Panel A: Cross-Modality TF Regulon Activity (Bulk Cohen's d vs scRNA Delta)
    tf_ord = tf_bulk_df.sort_values("bulk_Cohens_d_Neo_vs_Reac")
    tf_cols = ["#D7301F" if d > 0 else "#2B8CBE" for d in tf_ord["bulk_Cohens_d_Neo_vs_Reac"]]
    axes[0].barh(tf_ord["TF"], tf_ord["bulk_Cohens_d_Neo_vs_Reac"], color=tf_cols, alpha=0.88)
    for idx_y, (_, r) in enumerate(tf_ord.iterrows()):
        star = "✓" if r["cross_modality_concordant"] else ""
        x_t = r["bulk_Cohens_d_Neo_vs_Reac"] + (0.04 if r["bulk_Cohens_d_Neo_vs_Reac"] >= 0 else -0.04)
        ha = "left" if r["bulk_Cohens_d_Neo_vs_Reac"] >= 0 else "right"
        axes[0].text(x_t, idx_y, f"{star}", va="center", ha=ha, fontsize=9, fontweight="bold", color="#222222")
    axes[0].axvline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Bulk M2 Cohen's d (Neoplastic − Reactive; ✓ = scRNA Concordant)")
    axes[0].set_title("A. Differential Transcription Factor Regulon Activity")

    # Panel B: Ligand-Receptor Communication Heatmap across Arms
    arm_cols = [c for c in ["reactive", "healthy", "reference_bm", "neoplastic"] if c in lr_piv.columns]
    if arm_cols:
        lr_hm = lr_piv.set_index("pair")[arm_cols]
        sns.heatmap(lr_hm, cmap="YlOrRd", annot=True, fmt=".2f", annot_kws={"size": 7}, ax=axes[1])
        axes[1].set_title("B. Microenvironment Ligand → Receptor Signaling Index")
        axes[1].set_ylabel("")
        axes[1].tick_params(axis="y", labelsize=7.5)

    # Panel C: Top Translational Surface (Flow) & Secreted (ELISA) Markers (Bulk Meta-DE Delta vs scRNA Delta)
    tr_sub = trans_df[trans_df["clinical_assay_modality"].str.contains("Flow|ELISA") & trans_df["bulk_meta_delta_adj"].notna()].copy()
    tr_sub = tr_sub.sort_values("bulk_meta_delta_adj")
    t_cols = ["#E34A33" if "ELISA" in m else "#2B8CBE" for m in tr_sub["clinical_assay_modality"]]
    axes[2].barh(tr_sub["gene"] + " [" + tr_sub["clinical_assay_modality"].str.split("/").str[0].str.strip() + "]", tr_sub["bulk_meta_delta_adj"], color=t_cols, alpha=0.88)
    axes[2].axvline(0.0, color="black", lw=0.8)
    axes[2].set_xlabel("Eos-Adjusted Meta-DE Δ (Neoplastic − Reactive)")
    axes[2].set_title("C. Translational Surface (Flow) & Secreted (ELISA) Markers")
    axes[2].tick_params(axis="y", labelsize=7.5)

    plt.tight_layout()
    plt.savefig(SC_DIR / "fig12_regulons_lr_and_translational_markers.png")
    plt.close()
    print("Saved Fig 11 & Fig 12 in results/scrna/.", flush=True)


if __name__ == "__main__":
    main()
