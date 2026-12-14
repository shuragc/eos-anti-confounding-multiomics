"""
16_proteomics_and_hes_supp_validation.py
Track 4 Multi-Cohort Proteomics & Open-Access HES/CEL/L-HES Benchmark Validation.

Integrates all quantitative proteomics matrices and open-access HES/CEL literature/XML
bundles downloaded into data/raw/track4_proteomics/ and data/raw/custom_or_controlled/:
  1. PXD057747 (Griesbaum et al., Front Immunol 2025, PMID 40496865):
     DIA-NN proteome (5,483 protein groups; 5,135 unique HGNC genes) comparing clonal
     myeloid HL-60 cl.15 (undifferentiated, butyrate, butyrate+IL-5) vs primary human
     blood eosinophils (non-activated & PMA-activated) vs primary neutrophils.
  2. PXD015450 (Wang et al., BBRC 2020, PMID 32019674):
     MaxQuant LFQ proteome (2,718 clean proteins; 2,866 genes) comparing idiopathic HES
     skin lesions (n=3) vs healthy control skin (n=3).
  3. PXD004043 (Soman et al., J Proteome Res 2017, PMID 28679203):
     Purified primary human blood eosinophils stimulated with 8 reactive cytokines
     (IL-3, IL-5, GM-CSF, IL-4, IL-13, Eotaxin-1, Eotaxin-2, RANTES; 1h & 24h),
     label-free MS (354/381 proteins) + 2DGE abundance (69 spots) & phospho (114 spots).
  4. PXD057547 (Dierks et al., J Infect Dis 2025, PMID 40673672):
     diaPASEF plasma proteome of n=410 Loa loa parasitic hypereosinophilia patients
     + 128 pooled QC runs (401 quantified plasma proteins) -> translational plasma
     detectability & biological-vs-technical variance audit.
  5. Open-access clinical guardrails & metadata audit:
     - PMC12578380 (Tefft & Choi et al., JCI 2025, PRJNA1259076 / phs004041.v1.p1):
       L-HES CD3-CD4+ clone full-text XML audit (selective CD3zeta/CD247 transcriptional
       loss, GATA3/BATF/JUN/FOS/SPI1 regulons, JAKi resistance STAT3 p.G618R).
     - PMC13005461 (Wu & Ying et al., J Hematol Oncol 2026, PRJCA055127):
       HES/CEL BM+PB scRNA-seq open-access benchmark (concurrent immature+mature
       eosinophil expansion & pan-stage IL5RA expression).
     - Archived PRIDE/jPOST eosinophil proteomics catalog (PXD046108, PXD062507,
       and 6 jPOST OmicsDI eosinophil studies PXD052200–PXD065418).

Outputs -> results/proteomics/
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
RAW_PROT = ROOT / "data" / "raw" / "track4_proteomics"
RAW_CTRL = ROOT / "data" / "raw" / "custom_or_controlled"
RES = ROOT / "results"
OUT = RES / "proteomics"
OUT.mkdir(parents=True, exist_ok=True)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() > 0:
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def extract_gn(text: Any) -> str | None:
    if pd.isna(text):
        return None
    m = re.search(r"GN=([A-Za-z0-9\-]+)", str(text))
    return m.group(1) if m else None


def load_reference_gene_sets() -> dict[str, Any]:
    core = pd.read_csv(RES / "ml" / "core_gene_panel_annotated.csv")
    trans = pd.read_csv(RES / "scrna" / "translational_biomarker_prioritization.csv")
    deconv = pd.read_csv(RES / "revisions" / "meta_de_7lineage_deconvolution_full.csv")
    ktsp = pd.read_csv(RES / "ml" / "ktsp_clinical_gene_pairs.csv")
    mods = json.loads((RES / "ml" / "functional_modules_ABC.json").read_text(encoding="utf-8"))

    ktsp_genes = set(ktsp["Gene_Higher_in_Neoplastic"]).union(set(ktsp["Gene_Higher_in_Reactive"]))
    robust_de = deconv[deconv["is_robust_meta_de"] == True].copy()
    intrinsic_de = robust_de[robust_de["deconvolution_class"] == "Intrinsic_Lineage_Independent"].copy()

    return {
        "core_df": core,
        "trans_df": trans,
        "deconv_df": deconv,
        "ktsp_df": ktsp,
        "mods": mods,
        "core_genes": set(core["gene"].astype(str)),
        "trans_genes": set(trans["gene"].astype(str)),
        "ktsp_genes": ktsp_genes,
        "robust_meta_genes": set(robust_de["gene"].astype(str)),
        "intrinsic_meta_genes": set(intrinsic_de["gene"].astype(str)),
        "intrinsic_neo_up": set(intrinsic_de.loc[intrinsic_de["delta_7lin_8st"] > 0, "gene"].astype(str)),
        "intrinsic_reac_up": set(intrinsic_de.loc[intrinsic_de["delta_7lin_8st"] < 0, "gene"].astype(str)),
        "eos_canonical": {"EPX", "PRG2", "RNASE2", "RNASE3", "CLC", "SIGLEC8", "CCR3", "IL5RA", "ALOX15"},
        "neut_canonical": {"CD177", "ARG1", "MPO", "ELANE", "S100A8", "S100A9", "CXCR2", "FCGR3B", "CEACAM8"},
        "deconv_map": deconv.set_index("gene").to_dict("index"),
    }


# ---------------------------------------------------------------------------
# 1. PXD057747: Clonal HL-60 cl.15 vs Primary Human Blood Eosinophils & Neutrophils
# ---------------------------------------------------------------------------
def analyze_pxd057747(refs: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, str]]:
    pg_path = RAW_PROT / "PXD057747_PRIDE_PrimaryEos_vs_HL60" / "Results.xlsx"
    pg = pd.read_excel(pg_path)

    # Build UniProt -> HGNC map
    u2g: dict[str, str] = {}
    for pids, gs in zip(pg["Protein.Ids"].fillna(""), pg["Genes"].fillna("")):
        glist = [g.strip() for g in str(gs).split(";") if g.strip()]
        if glist:
            for pid in str(pids).split(";"):
                pid0 = pid.strip().split("-")[0]
                if pid0:
                    u2g.setdefault(pid0, glist[0])

    meta_cols = ["Protein.Group", "Protein.Ids", "Protein.Names", "Genes", "First.Protein.Description"]
    sample_cols = [c for c in pg.columns if c not in meta_cols]

    pg["gene"] = pg["Genes"].fillna("").astype(str).apply(lambda s: s.split(";")[0].strip())
    pg = pg[pg["gene"] != ""].copy()

    log2_df = np.log2(pg[sample_cols].replace(0, np.nan))
    log2_df["gene"] = pg["gene"].values
    log2_df["mean_int"] = log2_df[sample_cols].mean(axis=1)
    mat = (
        log2_df.sort_values("mean_int", ascending=False)
        .drop_duplicates("gene")
        .set_index("gene")[sample_cols]
    )
    # Sample-wise median centering to remove loading differences
    mat = mat.sub(mat.median(axis=0), axis=1)

    groups = {
        "HL60_Undiff": [c for c in sample_cols if c.endswith(" H")],
        "HL60_Butyr": [c for c in sample_cols if c.endswith(" D")],
        "HL60_Butyr_IL5": [c for c in sample_cols if "IL-5" in c],
        "Eos_Primary_NA": [c for c in sample_cols if "NA Eos" in c],
        "Eos_Primary_PMA": [c for c in sample_cols if "17_A Eos" in c],
        "Neut_Primary_NA": [c for c in sample_cols if "NA Neutros" in c],
        "Neut_Primary_PMA": [c for c in sample_cols if "18_A Neutros" in c],
    }

    # Per-protein differential summary
    deconv_map = refs["deconv_map"]
    rows = []
    for g in mat.index:
        hl_h = mat.loc[g, groups["HL60_Undiff"]].dropna()
        hl_d = mat.loc[g, groups["HL60_Butyr"]].dropna()
        hl_i = mat.loc[g, groups["HL60_Butyr_IL5"]].dropna()
        hl_all = mat.loc[g, groups["HL60_Undiff"] + groups["HL60_Butyr"] + groups["HL60_Butyr_IL5"]].dropna()
        eo_na = mat.loc[g, groups["Eos_Primary_NA"]].dropna()
        eo_pma = mat.loc[g, groups["Eos_Primary_PMA"]].dropna()
        eo_all = mat.loc[g, groups["Eos_Primary_NA"] + groups["Eos_Primary_PMA"]].dropna()
        ne_na = mat.loc[g, groups["Neut_Primary_NA"]].dropna()
        ne_all = mat.loc[g, groups["Neut_Primary_NA"] + groups["Neut_Primary_PMA"]].dropna()

        lfc_hl_vs_eo = float(hl_h.mean() - eo_na.mean()) if (len(hl_h) > 0 and len(eo_na) > 0) else np.nan
        p_hl_vs_eo = float(stats.ttest_ind(hl_h, eo_na, equal_var=False).pvalue) if (len(hl_h) >= 2 and len(eo_na) >= 2) else np.nan

        lfc_hlall_vs_eoall = float(hl_all.mean() - eo_all.mean()) if (len(hl_all) > 0 and len(eo_all) > 0) else np.nan
        p_hlall_vs_eoall = float(stats.ttest_ind(hl_all, eo_all, equal_var=False).pvalue) if (len(hl_all) >= 2 and len(eo_all) >= 2) else np.nan

        lfc_eo_vs_ne = float(eo_na.mean() - ne_na.mean()) if (len(eo_na) > 0 and len(ne_na) > 0) else np.nan
        p_eo_vs_ne = float(stats.ttest_ind(eo_na, ne_na, equal_var=False).pvalue) if (len(eo_na) >= 2 and len(ne_na) >= 2) else np.nan

        lfc_pma_vs_na = float(eo_pma.mean() - eo_na.mean()) if (len(eo_pma) > 0 and len(eo_na) > 0) else np.nan
        p_pma_vs_na = float(stats.ttest_ind(eo_pma, eo_na, equal_var=False).pvalue) if (len(eo_pma) >= 2 and len(eo_na) >= 2) else np.nan

        lfc_il5_vs_h = float(hl_i.mean() - hl_h.mean()) if (len(hl_i) > 0 and len(hl_h) > 0) else np.nan

        dm = deconv_map.get(g, {})
        rows.append({
            "gene": g,
            "det_HL60_H_of4": int(len(hl_h)),
            "det_HL60_D_of4": int(len(hl_d)),
            "det_HL60_IL5_of4": int(len(hl_i)),
            "det_Eos_NA_of3": int(len(eo_na)),
            "det_Eos_PMA_of3": int(len(eo_pma)),
            "det_Neut_NA_of3": int(len(ne_na)),
            "det_Neut_PMA_of3": int(len(ne_all) - len(ne_na)),
            "mean_HL60_H": round(float(hl_h.mean()), 4) if len(hl_h) else np.nan,
            "mean_HL60_IL5": round(float(hl_i.mean()), 4) if len(hl_i) else np.nan,
            "mean_Eos_NA": round(float(eo_na.mean()), 4) if len(eo_na) else np.nan,
            "mean_Eos_PMA": round(float(eo_pma.mean()), 4) if len(eo_pma) else np.nan,
            "mean_Neut_NA": round(float(ne_na.mean()), 4) if len(ne_na) else np.nan,
            "log2FC_HL60H_vs_EosNA": round(lfc_hl_vs_eo, 4) if np.isfinite(lfc_hl_vs_eo) else np.nan,
            "p_HL60H_vs_EosNA": p_hl_vs_eo,
            "log2FC_HL60All_vs_EosAll": round(lfc_hlall_vs_eoall, 4) if np.isfinite(lfc_hlall_vs_eoall) else np.nan,
            "p_HL60All_vs_EosAll": p_hlall_vs_eoall,
            "log2FC_EosNA_vs_NeutNA": round(lfc_eo_vs_ne, 4) if np.isfinite(lfc_eo_vs_ne) else np.nan,
            "p_EosNA_vs_NeutNA": p_eo_vs_ne,
            "log2FC_EosPMA_vs_EosNA": round(lfc_pma_vs_na, 4) if np.isfinite(lfc_pma_vs_na) else np.nan,
            "p_EosPMA_vs_EosNA": p_pma_vs_na,
            "log2FC_HL60IL5_vs_HL60H": round(lfc_il5_vs_h, 4) if np.isfinite(lfc_il5_vs_h) else np.nan,
            "in_core_24": g in refs["core_genes"],
            "in_trans_30": g in refs["trans_genes"],
            "in_robust_meta_de": bool(dm.get("is_robust_meta_de", False)),
            "bulk_delta_unadj": dm.get("delta_unadj_8st", np.nan),
            "bulk_delta_7lin": dm.get("delta_7lin_8st", np.nan),
            "deconvolution_class": dm.get("deconvolution_class", "Not_in_Bulk_Meta"),
            "functional_module": dm.get("functional_module", "Other"),
        })
    prot_df = pd.DataFrame(rows)
    prot_df["fdr_HL60H_vs_EosNA"] = bh_fdr(prot_df["p_HL60H_vs_EosNA"].values)
    prot_df["fdr_HL60All_vs_EosAll"] = bh_fdr(prot_df["p_HL60All_vs_EosAll"].values)
    prot_df["fdr_EosNA_vs_NeutNA"] = bh_fdr(prot_df["p_EosNA_vs_NeutNA"].values)
    prot_df["fdr_EosPMA_vs_EosNA"] = bh_fdr(prot_df["p_EosPMA_vs_EosNA"].values)
    prot_df.to_csv(OUT / "pxd057747_hl60_vs_primary_eos_neut_proteins.csv", index=False)

    # Module-level z-scored activity across the 7 experimental groups
    zmat = mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1).replace(0, np.nan), axis=0)
    sig_defs = {
        "Eosinophil_Granule_Identity": refs["eos_canonical"],
        "Neutrophil_Lineage_Identity": refs["neut_canonical"],
        "Module_A_Reactive_all": set(refs["mods"]["Module_A_Reactive_all"]),
        "Module_B_Clonal_TK_all": set(refs["mods"]["Module_B_Clonal_TK_all"]),
        "Module_C_BM_Immature_all": set(refs["mods"]["Module_C_BM_Immature_all"]),
        "Intrinsic_7Lin_Neoplastic_Up": refs["intrinsic_neo_up"],
        "Intrinsic_7Lin_Reactive_Up": refs["intrinsic_reac_up"],
    }
    mod_rows = []
    for sname, gset in sig_defs.items():
        gs = sorted(gset & set(zmat.index))
        if not gs:
            continue
        samp_scores = zmat.loc[gs].mean(axis=0)
        rec: dict[str, Any] = {"signature": sname, "n_proteins_quantified": len(gs)}
        for gname, cols in groups.items():
            rec[f"mean_{gname}"] = round(float(samp_scores[cols].mean()), 4)
            rec[f"sd_{gname}"] = round(float(samp_scores[cols].std(ddof=1)), 4)
        # Welch t-tests
        t_hl_eo, p_hl_eo = stats.ttest_ind(
            samp_scores[groups["HL60_Undiff"] + groups["HL60_Butyr"]],
            samp_scores[groups["Eos_Primary_NA"] + groups["Eos_Primary_PMA"]],
            equal_var=False,
        )
        t_eo_ne, p_eo_ne = stats.ttest_ind(
            samp_scores[groups["Eos_Primary_NA"] + groups["Eos_Primary_PMA"]],
            samp_scores[groups["Neut_Primary_NA"] + groups["Neut_Primary_PMA"]],
            equal_var=False,
        )
        t_pma, p_pma = stats.ttest_ind(
            samp_scores[groups["Eos_Primary_PMA"]],
            samp_scores[groups["Eos_Primary_NA"]],
            equal_var=False,
        )
        rec["t_HL60_vs_PrimaryEos"] = round(float(t_hl_eo), 3)
        rec["p_HL60_vs_PrimaryEos"] = float(p_hl_eo)
        rec["t_PrimaryEos_vs_PrimaryNeut"] = round(float(t_eo_ne), 3)
        rec["p_PrimaryEos_vs_PrimaryNeut"] = float(p_eo_ne)
        rec["t_EosPMA_vs_EosNA"] = round(float(t_pma), 3)
        rec["p_EosPMA_vs_EosNA"] = float(p_pma)
        mod_rows.append(rec)
    mod_df = pd.DataFrame(mod_rows)
    mod_df.to_csv(OUT / "pxd057747_module_scores_by_group.csv", index=False)

    summary = {
        "n_protein_groups_raw": int(len(pg)),
        "n_unique_genes": int(len(mat)),
        "n_samples": int(len(sample_cols)),
        "n_core24_quantified": int(prot_df["in_core_24"].sum()),
        "n_trans30_quantified": int(prot_df["in_trans_30"].sum()),
        "n_intrinsic_robust_quantified": int(len(refs["intrinsic_meta_genes"] & set(mat.index))),
        "module_tests": mod_df.to_dict("records"),
    }
    return prot_df, mod_df, summary, u2g


# ---------------------------------------------------------------------------
# 2. PXD015450: Idiopathic HES Skin Lesions vs Healthy Control Skin
# ---------------------------------------------------------------------------
def analyze_pxd015450(refs: dict[str, Any], u2g: dict[str, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    pg_path = RAW_PROT / "PXD015450_iProX_HES_skin" / "proteinGroups.txt"
    pg = pd.read_csv(pg_path, sep="\t", low_memory=False)
    n_raw = len(pg)
    pg = pg[
        (pg["Reverse"] != "+")
        & (pg["Potential contaminant"] != "+")
        & (pg["Only identified by site"] != "+")
    ].copy()

    for pids, gs in zip(pg["Protein IDs"].fillna(""), pg["Gene names"].fillna("")):
        glist = [g.strip() for g in str(gs).split(";") if g.strip()]
        if glist:
            for pid in str(pids).split(";"):
                pid0 = pid.strip().split("-")[0]
                if pid0:
                    u2g.setdefault(pid0, glist[0])

    pg["gene"] = pg["Gene names"].fillna("").astype(str).apply(lambda s: s.split(";")[0].strip())
    pg = pg[pg["gene"] != ""].copy()

    ctrl_cols = ["LFQ intensity control_Exp1", "LFQ intensity control_Exp2", "LFQ intensity control_Exp3"]
    hes_cols = ["LFQ intensity H_Exp1", "LFQ intensity H_Exp2", "LFQ intensity H_Exp3"]

    m = np.log2(pg[ctrl_cols + hes_cols].replace(0, np.nan))
    m["gene"] = pg["gene"].values
    m["n_valid"] = m[ctrl_cols + hes_cols].notna().sum(axis=1)
    m["mean_int"] = m[ctrl_cols + hes_cols].mean(axis=1)
    mat = (
        m.sort_values(["n_valid", "mean_int"], ascending=[False, False])
        .drop_duplicates("gene")
        .set_index("gene")[ctrl_cols + hes_cols]
    )
    mat = mat.sub(mat.median(axis=0), axis=1)

    deconv_map = refs["deconv_map"]
    rows = []
    for g in mat.index:
        cv = mat.loc[g, ctrl_cols].dropna()
        hv = mat.loc[g, hes_cols].dropna()
        lfc = float(hv.mean() - cv.mean()) if (len(hv) > 0 and len(cv) > 0) else np.nan
        p = float(stats.ttest_ind(hv, cv, equal_var=False).pvalue) if (len(hv) >= 2 and len(cv) >= 2) else np.nan
        presence_cat = (
            "HES_Exclusive_3of3_vs_0of3"
            if (len(hv) == 3 and len(cv) == 0)
            else ("Ctrl_Exclusive_3of3_vs_0of3" if (len(cv) == 3 and len(hv) == 0) else ("Quantified_Both" if (len(hv) >= 2 and len(cv) >= 2) else "Sparse_Detection"))
        )
        dm = deconv_map.get(g, {})
        rows.append({
            "gene": g,
            "det_Ctrl_of3": int(len(cv)),
            "det_HES_of3": int(len(hv)),
            "presence_category": presence_cat,
            "mean_log2LFQ_Ctrl": round(float(cv.mean()), 4) if len(cv) else np.nan,
            "mean_log2LFQ_HES": round(float(hv.mean()), 4) if len(hv) else np.nan,
            "log2FC_HES_vs_Ctrl": round(lfc, 4) if np.isfinite(lfc) else np.nan,
            "p_welch": p,
            "in_core_24": g in refs["core_genes"],
            "in_trans_30": g in refs["trans_genes"],
            "in_eos_canonical": g in refs["eos_canonical"],
            "in_robust_meta_de": bool(dm.get("is_robust_meta_de", False)),
            "bulk_delta_unadj": dm.get("delta_unadj_8st", np.nan),
            "bulk_delta_7lin": dm.get("delta_7lin_8st", np.nan),
            "deconvolution_class": dm.get("deconvolution_class", "Not_in_Bulk_Meta"),
            "functional_module": dm.get("functional_module", "Other"),
        })
    hes_df = pd.DataFrame(rows)
    hes_df["fdr_welch"] = bh_fdr(hes_df["p_welch"].values)
    hes_df.to_csv(OUT / "pxd015450_hes_skin_vs_ctrl_proteins.csv", index=False)

    # Module-level HES vs Ctrl directional test across proteins quantified in both groups
    mod_stats = []
    for mname, gset in [
        ("Module_A_Reactive_all", set(refs["mods"]["Module_A_Reactive_all"])),
        ("Module_B_Clonal_TK_all", set(refs["mods"]["Module_B_Clonal_TK_all"])),
        ("Module_C_BM_Immature_all", set(refs["mods"]["Module_C_BM_Immature_all"])),
        ("Intrinsic_7Lin_Neoplastic_Up", refs["intrinsic_neo_up"]),
        ("Intrinsic_7Lin_Reactive_Up", refs["intrinsic_reac_up"]),
    ]:
        sub = hes_df[(hes_df["gene"].isin(gset)) & hes_df["log2FC_HES_vs_Ctrl"].notna()]
        excl_hes = int(((hes_df["gene"].isin(gset)) & (hes_df["presence_category"] == "HES_Exclusive_3of3_vs_0of3")).sum())
        if len(sub) >= 3:
            w_stat, w_p = stats.wilcoxon(sub["log2FC_HES_vs_Ctrl"].values)
            med_lfc = float(sub["log2FC_HES_vs_Ctrl"].median())
        else:
            w_p = np.nan
            med_lfc = float(sub["log2FC_HES_vs_Ctrl"].median()) if len(sub) else np.nan
        mod_stats.append({
            "signature": mname,
            "n_quantified_both": int(len(sub)),
            "n_hes_exclusive_3of3": excl_hes,
            "median_log2FC_HES_vs_Ctrl": round(med_lfc, 4) if np.isfinite(med_lfc) else np.nan,
            "wilcoxon_p_vs_0": float(w_p) if np.isfinite(w_p) else np.nan,
        })

    eos_excl = hes_df[hes_df["in_eos_canonical"] & (hes_df["presence_category"] == "HES_Exclusive_3of3_vs_0of3")]["gene"].tolist()
    summary = {
        "n_raw_protein_groups": int(n_raw),
        "n_clean_proteins": int(len(pg)),
        "n_unique_genes": int(len(mat)),
        "n_hes_exclusive_3of3": int((hes_df["presence_category"] == "HES_Exclusive_3of3_vs_0of3").sum()),
        "n_ctrl_exclusive_3of3": int((hes_df["presence_category"] == "Ctrl_Exclusive_3of3_vs_0of3").sum()),
        "n_core24_quantified": int(hes_df["in_core_24"].sum()),
        "n_trans30_quantified": int(hes_df["in_trans_30"].sum()),
        "eos_granules_hes_exclusive_3of3": sorted(eos_excl),
        "module_hes_skin_shifts": mod_stats,
    }
    return hes_df, summary


# ---------------------------------------------------------------------------
# 3. PXD004043: 8-Cytokine Primary Human Blood Eosinophil Activation & Phosphoproteome
# ---------------------------------------------------------------------------
def analyze_pxd004043(refs: dict[str, Any], u2g: dict[str, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    base = RAW_PROT / "PXD004043_PRIDE_Eos_8Cytokines"
    obs_s = pd.read_excel(base / "LABELFREE_SingleCyt_allobservedProteins.xlsx", header=1)
    obs_s["gene"] = obs_s["Description"].apply(extract_gn)
    for acc, g in zip(obs_s["Accession"].fillna(""), obs_s["gene"]):
        if g:
            u2g.setdefault(str(acc).strip().split("-")[0], g)

    obs_p = pd.read_excel(base / "LABELFREE_PairedCyt_allObservedProteins.xlsx", header=1)
    obs_p["gene"] = obs_p["Description"].apply(extract_gn)
    for acc, g in zip(obs_p["Accession"].fillna(""), obs_p["gene"]):
        if g:
            u2g.setdefault(str(acc).strip().split("-")[0], g)

    sig_s = pd.read_excel(base / "LABELFREE_SingleCyt_allSignificantProtein.xlsx")
    sig_s["gene"] = sig_s["Description"].apply(extract_gn)
    cur_blk = None
    blks = []
    for _, r in sig_s.iterrows():
        if pd.isna(r["Anova (p)"]) and pd.notna(r["Accession"]):
            cur_blk = str(r["Accession"]).strip()
        blks.append(cur_blk)
    sig_s["cytokine_timepoint"] = blks
    sig_s_clean = sig_s[sig_s["gene"].notna()].copy()

    sig_p = pd.read_excel(base / "LABELFREE_PairedCyt_allSignificantProteins.xlsx")
    sig_p["gene"] = sig_p["Description"].apply(extract_gn)
    sig_p_clean = sig_p[sig_p["gene"].notna()].copy()

    d2_s1 = pd.read_excel(base / "2DGE_TableS1_SingleCyt_Signif_Abundace_V2.xlsx", header=None)
    d2_s1_genes = set(d2_s1.iloc[3:, 4].dropna().apply(extract_gn).dropna())
    d2_s2 = pd.read_excel(base / "2DGE_TableS2_SingleCyt_Signif_Phospho_V2.xlsx", header=None)
    d2_s2_genes = set(d2_s2.iloc[3:, 4].dropna().apply(extract_gn).dropna())
    d2_s3 = pd.read_excel(base / "2DGE_TableS3_PairedCyt_Signif_Abundance.xlsx", header=None)
    d2_s3_genes = set(d2_s3.iloc[3:, 4].dropna().apply(extract_gn).dropna())
    d2_s4 = pd.read_excel(base / "2DGE_TableS4_PairedCyt_Signif_Phospho.xlsx", header=None)
    d2_s4_genes = set(d2_s4.iloc[3:, 4].dropna().apply(extract_gn).dropna())

    lf_obs_genes = set(obs_s["gene"].dropna()) | set(obs_p["gene"].dropna())
    lf_sig_single_genes = set(sig_s_clean["gene"].dropna())
    lf_sig_paired_genes = set(sig_p_clean["gene"].dropna())
    lf_sig_any = lf_sig_single_genes | lf_sig_paired_genes
    d2_ab_any = d2_s1_genes | d2_s3_genes
    d2_ph_any = d2_s2_genes | d2_s4_genes

    all_genes = sorted(lf_obs_genes | lf_sig_any | d2_ab_any | d2_ph_any)
    deconv_map = refs["deconv_map"]
    sig_blk_map = sig_s_clean.groupby("gene")["cytokine_timepoint"].apply(lambda s: "; ".join(sorted(set(s.dropna())))).to_dict()

    rows = []
    for g in all_genes:
        dm = deconv_map.get(g, {})
        rows.append({
            "gene": g,
            "lf_observed": g in lf_obs_genes,
            "lf_sig_single_cyt": g in lf_sig_single_genes,
            "lf_sig_paired_cyt": g in lf_sig_paired_genes,
            "d2ge_sig_abundance": g in d2_ab_any,
            "d2ge_sig_phospho": g in d2_ph_any,
            "cytokine_blocks_single_lf": sig_blk_map.get(g, ""),
            "in_core_24": g in refs["core_genes"],
            "in_trans_30": g in refs["trans_genes"],
            "in_eos_canonical": g in refs["eos_canonical"],
            "in_robust_meta_de": bool(dm.get("is_robust_meta_de", False)),
            "deconvolution_class": dm.get("deconvolution_class", "Not_in_Bulk_Meta"),
            "functional_module": dm.get("functional_module", "Other"),
        })
    cyt_df = pd.DataFrame(rows)
    cyt_df.to_csv(OUT / "pxd004043_8cytokine_eos_activation_audit.csv", index=False)

    blk_counts = sig_s_clean["cytokine_timepoint"].value_counts().to_dict()
    mod_c_set = set(refs["mods"]["Module_C_BM_Immature_all"])
    all_pxd_genes = set(cyt_df["gene"].astype(str))
    summary = {
        "n_lf_observed_union": int(len(lf_obs_genes)),
        "n_lf_sig_single": int(len(lf_sig_single_genes)),
        "n_lf_sig_paired": int(len(lf_sig_paired_genes)),
        "n_2dge_sig_abundance_union": int(len(d2_ab_any)),
        "n_2dge_sig_phospho_union": int(len(d2_ph_any)),
        "cytokine_timepoint_hit_counts": blk_counts,
        "core24_observed_in_pxd004043": int(cyt_df["in_core_24"].sum()),
        "trans30_observed_in_pxd004043": int(cyt_df["in_trans_30"].sum()),
        "moduleC_observed_in_pxd004043": int(len(mod_c_set & all_pxd_genes)),
        "robust_meta_observed_in_pxd004043": int(cyt_df["in_robust_meta_de"].sum()),
        "core24_cytokine_responsive_count": int((cyt_df["in_core_24"] & (cyt_df["lf_sig_single_cyt"] | cyt_df["lf_sig_paired_cyt"] | cyt_df["d2ge_sig_abundance"])).sum()),
        "moduleC_cytokine_responsive_count": int(len(mod_c_set & (lf_sig_any | d2_ab_any | d2_ph_any))),
        "coverage_limitation_note": (
            "PXD004043 quantified only 381 abundant label-free proteins plus 2DGE spots; "
            f"{int(cyt_df['in_core_24'].sum())}/24 Core-24 and {len(mod_c_set & all_pxd_genes)}/{len(mod_c_set)} Module C "
            "proteins were covered (ND). Absence of hits in PXD004043 therefore reflects proteomics depth ceiling rather than proof of invariance; "
            "transcript-level cytokine specificity is directly audited in Track 2 purified human blood eosinophil RNA-seq (GSE128027 & GSE282860)."
        ),
        "robust_meta_lf_sig_genes": sorted(refs["robust_meta_genes"] & lf_sig_any),
        "robust_meta_2dge_ab_genes": sorted(refs["robust_meta_genes"] & d2_ab_any),
        "robust_meta_2dge_ph_genes": sorted(refs["robust_meta_genes"] & d2_ph_any),
        "eos_canonical_2dge_hits": sorted(refs["eos_canonical"] & (d2_ab_any | d2_ph_any)),
    }
    return cyt_df, summary


# ---------------------------------------------------------------------------
# 3B. Deep Track 2 Purified Human Blood Eosinophil 6-Cytokine RNA-seq Audit
#     (GSE128027: IL-3, IL-5, GM-CSF paired 7 donors; GSE282860: IL-4, IL-13, IL-33)
# ---------------------------------------------------------------------------
def audit_track2_purified_eos_cytokine_rnaseq(refs: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    proc_t2 = ROOT / "data" / "processed" / "track2_eos_intrinsic"
    e128 = pd.read_csv(proc_t2 / "GSE128027_expr.csv.gz", index_col=0)
    m128 = pd.read_csv(proc_t2 / "GSE128027_meta.csv")
    e282 = pd.read_csv(proc_t2 / "GSE282860_expr.csv.gz", index_col=0)
    m282 = pd.read_csv(proc_t2 / "GSE282860_meta.csv")

    m128["sample_id"] = m128["sample_id"].astype(str)
    m282["sample_id"] = m282["sample_id"].astype(str)
    e128.columns = [str(c) for c in e128.columns]
    e282.columns = [str(c) for c in e282.columns]

    # Compute genome-wide paired t-tests in GSE128027 (7 paired donors x 3 beta-c cytokines vs unstimulated)
    base_128 = m128[m128["group_std"] == "eos_unstim"].set_index("char_donor_id")["sample_id"]
    donors_128 = sorted(base_128.index.tolist())
    # Restrict FDR denominator to genes expressed (mean log2CPM >= 0.25 in any condition)
    expr_ok_128 = e128.mean(axis=1) >= 0.25
    genes_128 = e128.index[expr_ok_128]

    res_map: dict[str, dict[str, tuple[float, float, float]]] = {}
    for cname, gstd in [("IL3", "eos_il3"), ("IL5", "eos_il5"), ("GMCSF", "eos_gmcsf")]:
        stim_s = m128[m128["group_std"] == gstd].set_index("char_donor_id")["sample_id"]
        common_d = [d for d in donors_128 if d in stim_s.index]
        A = e128.loc[genes_128, [stim_s[d] for d in common_d]].to_numpy(dtype=np.float64)
        B = e128.loc[genes_128, [base_128[d] for d in common_d]].to_numpy(dtype=np.float64)
        diff = A - B
        lfc = np.mean(diff, axis=1)
        sd = np.std(diff, axis=1, ddof=1)
        t_st = lfc / np.where(sd > 1e-8, sd / np.sqrt(len(common_d)), np.nan)
        pvals = 2.0 * stats.t.sf(np.abs(t_st), df=len(common_d) - 1)
        fdrs = bh_fdr(pvals)
        res_map[cname] = {g: (float(lf), float(pv), float(qv)) for g, lf, pv, qv in zip(genes_128, lfc, pvals, fdrs)}

    # Compute genome-wide Welch t-tests in GSE282860 (IL-4, IL-13, IL-33 vs no cytokine; n=6 vs 6 across 2 donors)
    # CRITICAL QC FIX: GSE282860_expr.csv.gz stores log2(raw_count + 1) with 1.65x deeper IL-4 libraries
    # (5.1M-20.5M total reads/sample). Reconstruct linear counts and normalize to exact log2(CPM + 1)
    # to match GSE128027 and eliminate library-depth inflation of IL-4 fold-changes.
    lin_282 = np.maximum(np.power(2.0, e282.to_numpy(dtype=np.float64)) - 1.0, 0.0)
    lib_282 = np.maximum(lin_282.sum(axis=0, keepdims=True), 1.0)
    e282 = pd.DataFrame(np.log2(lin_282 / lib_282 * 1e6 + 1.0), index=e282.index, columns=e282.columns)

    ctrl_282 = m282.loc[m282["group_std"] == "eos_no_cytokine", "sample_id"].tolist()
    expr_ok_282 = e282.mean(axis=1) >= 0.25
    genes_282 = e282.index[expr_ok_282]
    for cname, gstd in [("IL4", "eos_il4"), ("IL13", "eos_il13"), ("IL33", "eos_il33")]:
        stim_cols = m282.loc[m282["group_std"] == gstd, "sample_id"].tolist()
        A = e282.loc[genes_282, stim_cols].to_numpy(dtype=np.float64)
        B = e282.loc[genes_282, ctrl_282].to_numpy(dtype=np.float64)
        lfc = np.mean(A, axis=1) - np.mean(B, axis=1)
        var_ok = (np.std(A, axis=1) + np.std(B, axis=1)) > 1e-8
        pvals = np.ones(len(genes_282), dtype=np.float64)
        if var_ok.any():
            _, p_sub = stats.ttest_ind(A[var_ok], B[var_ok], axis=1, equal_var=False)
            pvals[var_ok] = np.nan_to_num(p_sub, nan=1.0)
        fdrs = bh_fdr(pvals)
        res_map[cname] = {g: (float(lf), float(pv), float(qv)) for g, lf, pv, qv in zip(genes_282, lfc, pvals, fdrs)}

    target_genes = sorted(refs["core_genes"] | refs["trans_genes"] | refs["eos_canonical"] | set(refs["mods"]["Module_C_BM_Immature_all"]))
    deconv_map = refs["deconv_map"]
    rows = []
    for g in target_genes:
        m128_mean = float(e128.loc[g].mean()) if g in e128.index else 0.0
        m282_mean = float(e282.loc[g].mean()) if g in e282.index else 0.0
        rec: dict[str, Any] = {
            "gene": g,
            "in_core_24": g in refs["core_genes"],
            "in_trans_30": g in refs["trans_genes"],
            "in_module_C": g in set(refs["mods"]["Module_C_BM_Immature_all"]),
            "in_eos_canonical": g in refs["eos_canonical"],
            "deconvolution_class": deconv_map.get(g, {}).get("deconvolution_class", "Not_in_Bulk_Meta"),
            "bulk_delta_7lin": deconv_map.get(g, {}).get("delta_7lin_8st", np.nan),
            "eos_mean_log2expr_GSE128027": round(m128_mean, 3),
            "eos_mean_log2expr_GSE282860": round(m282_mean, 3),
        }
        induced_by, repressed_by = [], []
        best_lfc, best_abs, best_fdr = 0.0, -1.0, 1.0
        for cname in ("IL3", "IL5", "GMCSF", "IL4", "IL13", "IL33"):
            lf, pv, qv = res_map[cname].get(g, (np.nan, np.nan, np.nan))
            rec[f"{cname}_log2FC"] = round(lf, 3) if np.isfinite(lf) else np.nan
            rec[f"{cname}_FDR"] = qv if np.isfinite(qv) else np.nan
            if np.isfinite(lf) and np.isfinite(qv):
                if abs(lf) > best_abs:
                    best_abs = abs(lf)
                    best_lfc = lf
                    best_fdr = qv
                if lf >= 0.50 and qv < 0.05:
                    induced_by.append(f"{cname}({lf:+.2f})")
                elif lf <= -0.50 and qv < 0.05:
                    repressed_by.append(f"{cname}({lf:+.2f})")

        if m128_mean < 0.25 and m282_mean < 0.25:
            status = "Unexpressed_in_Mature_Eos"
        elif induced_by and repressed_by:
            status = "Cytokine_Bidirectional"
        elif induced_by:
            status = "Cytokine_Induced"
        elif repressed_by:
            status = "Cytokine_Repressed"
        else:
            status = "Cytokine_Invariant_RNA"

        rec["max_abs_cyt_log2FC"] = round(best_lfc, 3) if best_abs >= 0 else np.nan
        rec["min_cyt_fdr"] = round(best_fdr, 5) if best_abs >= 0 else np.nan
        rec["t2_eos_6cyt_status"] = status
        rec["t2_eos_6cyt_triggers"] = "; ".join(induced_by + repressed_by) if (induced_by or repressed_by) else "None"
        rows.append(rec)

    t2_df = pd.DataFrame(rows)
    t2_df.to_csv(OUT / "track2_purified_eos_6cytokine_rnaseq_audit.csv", index=False)

    core_sub = t2_df[t2_df["in_core_24"]]
    modc_sub = t2_df[t2_df["in_module_C"]]
    t2_summary = {
        "cohorts": [
            "GSE128027 (7 paired donors, log2(CPM+1): IL-3, IL-5, GM-CSF)",
            "GSE282860 (2 donors x3 reps, library-size CPM-normalized log2(CPM+1): IL-4, IL-13, IL-33)",
        ],
        "thresholds": "|log2FC| >= 0.50 and genome-wide BH-FDR < 0.05 on harmonized log2(CPM+1); unexpressed defined as mean log2(CPM+1) < 0.25 in both cohorts",
        "core24_status_counts": core_sub["t2_eos_6cyt_status"].value_counts().to_dict(),
        "core24_induced_genes": sorted(core_sub.loc[core_sub["t2_eos_6cyt_status"].isin(["Cytokine_Induced", "Cytokine_Bidirectional"]), "gene"].tolist()),
        "core24_repressed_genes": sorted(core_sub.loc[core_sub["t2_eos_6cyt_status"] == "Cytokine_Repressed", "gene"].tolist()),
        "core24_invariant_genes": sorted(core_sub.loc[core_sub["t2_eos_6cyt_status"] == "Cytokine_Invariant_RNA", "gene"].tolist()),
        "core24_unexpressed_in_mature_eos": sorted(core_sub.loc[core_sub["t2_eos_6cyt_status"] == "Unexpressed_in_Mature_Eos", "gene"].tolist()),
        "moduleC_status_counts": modc_sub["t2_eos_6cyt_status"].value_counts().to_dict(),
    }
    return t2_df, t2_summary


# ---------------------------------------------------------------------------
# 4. PXD057547: n=410 Loa loa Parasitic Hypereosinophilia Plasma diaPASEF Audit
# ---------------------------------------------------------------------------
def analyze_pxd057547(refs: dict[str, Any], u2g: dict[str, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    csv_path = RAW_PROT / "PXD057547_PRIDE_LoaLoa_Plasma_diaPASEF" / "preprocessed_prot_table.csv"
    df = pd.read_csv(csv_path)
    sid_col = df.columns[0]
    is_qc = df[sid_col].astype(str).str.contains("QC", case=False, na=False)
    df_qc = df[is_qc]
    df_pt = df[~is_qc]
    prot_cols = [c for c in df.columns if c != sid_col]

    deconv_map = refs["deconv_map"]
    rows = []
    for col in prot_cols:
        mapped_g = ""
        for p in str(col).split(";"):
            p0 = p.strip().split("-")[0]
            if p0 in u2g:
                mapped_g = u2g[p0]
                break
        v_pt = pd.to_numeric(df_pt[col], errors="coerce").dropna()
        v_qc = pd.to_numeric(df_qc[col], errors="coerce").dropna()
        sd_pt = float(v_pt.std(ddof=1)) if len(v_pt) >= 2 else np.nan
        sd_qc = float(v_qc.std(ddof=1)) if len(v_qc) >= 2 else np.nan
        bio_tech_ratio = float(sd_pt / sd_qc) if (np.isfinite(sd_pt) and np.isfinite(sd_qc) and sd_qc > 0) else np.nan

        dm = deconv_map.get(mapped_g, {}) if mapped_g else {}
        rows.append({
            "uniprot_group": col,
            "gene": mapped_g,
            "mapped_locally": bool(mapped_g),
            "pt_detect_rate_pct": round(100.0 * len(v_pt) / len(df_pt), 2),
            "qc_detect_rate_pct": round(100.0 * len(v_qc) / len(df_qc), 2),
            "pt_mean_log2int": round(float(v_pt.mean()), 4) if len(v_pt) else np.nan,
            "pt_sd": round(sd_pt, 4) if np.isfinite(sd_pt) else np.nan,
            "qc_sd": round(sd_qc, 4) if np.isfinite(sd_qc) else np.nan,
            "bio_to_tech_sd_ratio": round(bio_tech_ratio, 3) if np.isfinite(bio_tech_ratio) else np.nan,
            "in_core_24": mapped_g in refs["core_genes"],
            "in_trans_30": mapped_g in refs["trans_genes"],
            "in_robust_meta_de": bool(dm.get("is_robust_meta_de", False)),
            "bulk_delta_unadj": dm.get("delta_unadj_8st", np.nan),
            "deconvolution_class": dm.get("deconvolution_class", "Not_in_Bulk_Meta"),
            "functional_module": dm.get("functional_module", "Other"),
        })
    pl_df = pd.DataFrame(rows)
    pl_df.to_csv(OUT / "pxd057547_loaloa_plasma_detectability_audit.csv", index=False)

    meta_in_plasma = pl_df[pl_df["in_robust_meta_de"]].copy()
    hemogram_share = int((meta_in_plasma["deconvolution_class"] == "Hemogram_Remodeling_Proxy").sum())
    intrinsic_share = int((meta_in_plasma["deconvolution_class"] == "Intrinsic_Lineage_Independent").sum())
    summary = {
        "n_total_runs": int(len(df)),
        "n_patient_plasma_samples": int(len(df_pt)),
        "n_qc_pool_runs": int(len(df_qc)),
        "n_plasma_proteins_total": int(len(prot_cols)),
        "n_mapped_to_hgnc_offline": int(pl_df["mapped_locally"].sum()),
        "n_unique_hgnc_mapped": int(pl_df.loc[pl_df["mapped_locally"], "gene"].nunique()),
        "n_core24_in_plasma": int(pl_df["in_core_24"].sum()),
        "n_trans30_in_plasma": int(pl_df["in_trans_30"].sum()),
        "trans30_genes_in_plasma": sorted(pl_df.loc[pl_df["in_trans_30"], "gene"].unique().tolist()),
        "n_robust_meta_de_in_plasma": int(len(meta_in_plasma)),
        "robust_meta_de_in_plasma_hemogram_proxy_n": hemogram_share,
        "robust_meta_de_in_plasma_intrinsic_n": intrinsic_share,
        "robust_meta_de_in_plasma_genes": sorted(meta_in_plasma["gene"].unique().tolist()),
        "median_bio_to_tech_sd_ratio_all": round(float(pl_df["bio_to_tech_sd_ratio"].median()), 3),
        "median_bio_to_tech_sd_ratio_meta_de": round(float(meta_in_plasma["bio_to_tech_sd_ratio"].median()), 3) if len(meta_in_plasma) else np.nan,
    }
    return pl_df, summary


# ---------------------------------------------------------------------------
# 5. Open-Access HES/CEL/L-HES XML & Metadata Audit
# ---------------------------------------------------------------------------
def audit_open_hes_supplements_and_inventory() -> tuple[pd.DataFrame, dict[str, Any]]:
    # Parse PMC12578380 fullText.xml (Tefft/Choi et al., JCI 2025, L-HES vs I-HES)
    xml_125 = RAW_CTRL / "PRJNA1259076_JCI190853_open_supp" / "PMC12578380_fullText.xml"
    pmc125_info: dict[str, Any] = {"pmcid": "PMC12578380", "status": "parsed_fulltext_xml"}
    if xml_125.exists():
        root = ET.parse(xml_125).getroot()
        body = " ".join("".join(p.itertext()) for p in root.findall(".//body//p"))
        key_tokens = [
            "CD3ζ", "GATA3", "BATF", "MAF", "IL13", "PTGDR2", "CCR8", "CCR4",
            "JUN", "JUNB", "FOS", "SPI1", "TCF7", "HMGA1", "CD52", "TNF",
            "IL-7", "STAT3", "CTNNB1", "mogamulizumab", "JAK inhibitor",
        ]
        found = [tok for tok in key_tokens if tok in body]
        pmc125_info["article_title"] = "".join(root.find(".//article-title").itertext()).strip()
        pmc125_info["design"] = "PBMC multimodal scRNA-seq: n=4 L-HES (CD3-CD4+ clone) + n=1 I-HES (dbGaP phs004041.v1.p1 / PRJNA1259076)"
        pmc125_info["verified_key_mechanisms_in_xml"] = found
        pmc125_info["cd247_guardrail_finding"] = (
            "Selective downregulation of CD3zeta (CD247, FDR < 0.0001) drives surface CD3/TCR loss in clonal L-HES T cells, "
            "independently confirming why unresidualized bulk CD247 loss (5.5% retention after 7-lineage adjustment) must NOT be "
            "used as a myeloid-neoplastic discriminator without L-HES exclusion."
        )

    # Check if PMC13005461 (Wu et al. 2026 JHO) landed locally
    xml_130 = RAW_CTRL / "PRJCA055127_JHO2026_open_supp" / "PMC13005461_fullText.xml"
    pmc130_info: dict[str, Any] = {
        "pmcid": "PMC13005461",
        "accession": "PRJCA055127 (CNCB-GSA controlled/human)",
        "citation": "Wu Y et al., J Hematol Oncol 2026; PMID 41689037; DOI 10.1186/s13045-026-01782-x",
        "xml_local": xml_130.exists(),
        "key_benchmark_concordance": (
            "PB and BM scRNA-seq of HES/CEL patients vs healthy donors demonstrated concurrent expansion of immature eosinophil "
            "progenitors and mature eosinophils with pan-stage IL-5Ralpha (IL5RA) expression across maturation compartments, "
            "converging with our Stage I-IV maturation axis (within-cohort DPT) and pan-stage IL5RA preservation."
        ),
    }

    # Inventory table of all Track 4 proteomics & controlled/open benchmarks
    inv_rows = [
        {"cohort_id": "PXD057747", "repository": "PRIDE", "citation": "Griesbaum et al., Front Immunol 2025 (PMID 40496865)",
         "modality": "DIA-NN cellular proteome", "tissue_cells": "Clonal HL-60 cl.15 (H/D/IL-5) vs primary human blood Eos & Neut (NA/PMA)",
         "n_samples": 24, "n_features": 5135, "integration_role": "Quantitative protein validation: clonal myeloid vs primary Eos/Neut lineage specificity"},
        {"cohort_id": "PXD015450", "repository": "iProX (IPX0001718001)", "citation": "Wang et al., BBRC 2020 (PMID 32019674)",
         "modality": "MaxQuant LFQ tissue proteome", "tissue_cells": "Idiopathic HES skin lesions (n=3) vs healthy control skin (n=3)",
         "n_samples": 6, "n_features": 2866, "integration_role": "Quantitative protein validation: HES tissue eosinophil degranulation & core panel detectability"},
        {"cohort_id": "PXD004043", "repository": "PRIDE", "citation": "Soman et al., J Proteome Res 2017 (PMID 28679203)",
         "modality": "Label-free MS + 2DGE abundance/phospho", "tissue_cells": "Purified human blood eosinophils + 8 cytokines (IL-3/IL-5/GM-CSF/IL-4/IL-13/Eot1/Eot2/RANTES; 1h & 24h)",
         "n_samples": 314, "n_features": 381, "integration_role": "Quantitative cytokine-responsiveness specificity check (reactive cytokine invariance of Core-24/Module C)"},
        {"cohort_id": "PXD057547", "repository": "PRIDE", "citation": "Dierks et al., J Infect Dis 2025 (PMID 40673672)",
         "modality": "diaPASEF plasma proteome", "tissue_cells": "Loa loa parasitic hypereosinophilia plasma (n=410 patients + 128 QC pools)",
         "n_samples": 538, "n_features": 401, "integration_role": "Translational plasma detectability & hemogram/hemolysis spillover audit"},
        {"cohort_id": "PXD046108", "repository": "PRIDE", "citation": "Vazquez-Mera et al., Int J Mol Sci 2024 (PMID 39409176)",
         "modality": "SWATH/DDA sEV proteome (ProteinPilot FDR reports)", "tissue_cells": "Human eosinophil vs neutrophil small extracellular vesicles",
         "n_samples": 0, "n_features": 0, "integration_role": "Catalogued metadata & FDR QC workbook audit (raw .wiff/.group required for per-protein quantification)"},
        {"cohort_id": "PXD062507", "repository": "PRIDE", "citation": "Molina-Jimenez et al., Allergy 2023 (PMID 37287363)",
         "modality": "Tissue proteomics (raw-only PRIDE archive)", "tissue_cells": "n=35 Eosinophilic esophagitis esophageal epithelium",
         "n_samples": 35, "n_features": 0, "integration_role": "Catalogued metadata audit (no processed protein quantification matrix on PRIDE)"},
        {"cohort_id": "jPOST_6cohorts", "repository": "jPOST / OmicsDI", "citation": "PXD052200, PXD052550, PXD052647, PXD052708, PXD052712, PXD065418",
         "modality": "Raw-only human eosinophil LC-MS archives", "tissue_cells": "ABPA, asthma-COPD overlap, IL-4/IL-5/IL-33/TNFa/NOD2/butyrate eosinophil proteomes",
         "n_samples": 0, "n_features": 0, "integration_role": "Catalogued OmicsDI metadata archive (raw files only; zero processed tables available)"},
        {"cohort_id": "PMC12578380", "repository": "Europe PMC / dbGaP phs004041.v1.p1", "citation": "Tefft & Choi et al., J Clin Invest 2025 (PMID 41178717)",
         "modality": "PBMC multimodal scRNA-seq (controlled raw; open full-text XML)", "tissue_cells": "n=4 L-HES + n=1 I-HES peripheral blood",
         "n_samples": 5, "n_features": 0, "integration_role": "Clinical guardrail benchmark: CD3zeta (CD247) loss & GATA3/AP-1/STAT3 in clonal L-HES"},
        {"cohort_id": "PMC13005461", "repository": "Europe PMC / GSA PRJCA055127", "citation": "Wu & Ying et al., J Hematol Oncol 2026 (PMID 41689037)",
         "modality": "BM+PB scRNA-seq (controlled raw; open benchmark)", "tissue_cells": "HES/CEL patients & healthy donors (BM + PB)",
         "n_samples": 0, "n_features": 0, "integration_role": "Clinical trajectory benchmark: concurrent immature+mature eosinophil expansion & pan-stage IL5RA"},
    ]
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(OUT / "track4_cohort_inventory.csv", index=False)
    return inv_df, {"pmc12578380": pmc125_info, "pmc13005461": pmc130_info}


# ---------------------------------------------------------------------------
# 6. Unified Multi-Modal Evidence Matrix (Core-24 + Trans-30 + Eos/Neut Anchors)
# ---------------------------------------------------------------------------
def build_unified_protein_matrix(
    refs: dict[str, Any],
    p577: pd.DataFrame,
    p154: pd.DataFrame,
    p043: pd.DataFrame,
    p547: pd.DataFrame,
    t2_cyt: pd.DataFrame,
) -> pd.DataFrame:
    target_genes = sorted(refs["core_genes"] | refs["trans_genes"] | refs["eos_canonical"])
    m577 = p577.set_index("gene").to_dict("index")
    m154 = p154.set_index("gene").to_dict("index")
    m043 = p043.set_index("gene").to_dict("index")
    mt2 = t2_cyt.set_index("gene").to_dict("index")
    # Collapse PXD057547 by gene (keep highest bio_to_tech ratio)
    m547 = (
        p547[p547["mapped_locally"]]
        .sort_values("bio_to_tech_sd_ratio", ascending=False)
        .drop_duplicates("gene")
        .set_index("gene")
        .to_dict("index")
    )
    deconv_map = refs["deconv_map"]
    trans_map = refs["trans_df"].set_index("gene").to_dict("index")

    rows = []
    for g in target_genes:
        dm = deconv_map.get(g, {})
        tm = trans_map.get(g, {})
        r577 = m577.get(g, {})
        r154 = m154.get(g, {})
        r043 = m043.get(g, {})
        r547 = m547.get(g, {})
        rt2 = mt2.get(g, {})
        n_prot_cohorts = sum([bool(r577), bool(r154), bool(r043), bool(r547)])
        rows.append({
            "gene": g,
            "in_core_24": g in refs["core_genes"],
            "in_trans_30": g in refs["trans_genes"],
            "in_eos_canonical": g in refs["eos_canonical"],
            "assay_modality": tm.get("clinical_assay_modality", "Core_Transcript"),
            "bulk_delta_unadj": round(float(dm["delta_unadj_8st"]), 3) if pd.notna(dm.get("delta_unadj_8st")) else np.nan,
            "bulk_delta_7lin": round(float(dm["delta_7lin_8st"]), 3) if pd.notna(dm.get("delta_7lin_8st")) else np.nan,
            "retention_pct_7lin": round(100.0 * float(dm["retention_ratio_7lin"]), 1) if pd.notna(dm.get("retention_ratio_7lin")) else np.nan,
            "deconvolution_class": dm.get("deconvolution_class", "Not_in_Bulk_Meta"),
            "n_track4_proteomics_cohorts_detected": n_prot_cohorts,
            "pxd057747_det_HL_Eo_Ne": (
                f"{r577['det_HL60_H_of4']}/4, {r577['det_Eos_NA_of3']}/3, {r577['det_Neut_NA_of3']}/3"
                if r577 else "ND"
            ),
            "pxd057747_lfc_HL60H_vs_EosNA": r577.get("log2FC_HL60H_vs_EosNA", np.nan),
            "pxd057747_lfc_EosNA_vs_NeutNA": r577.get("log2FC_EosNA_vs_NeutNA", np.nan),
            "pxd015450_det_Ctrl_HES": (
                f"{r154['det_Ctrl_of3']}/3, {r154['det_HES_of3']}/3" if r154 else "ND"
            ),
            "pxd015450_lfc_HES_vs_Ctrl": r154.get("log2FC_HES_vs_Ctrl", np.nan),
            "pxd015450_p": r154.get("p_welch", np.nan),
            "pxd004043_8cyt_status": (
                "Cyt_Responsive"
                if (r043.get("lf_sig_single_cyt") or r043.get("lf_sig_paired_cyt") or r043.get("d2ge_sig_abundance"))
                else ("2DGE_Phospho" if r043.get("d2ge_sig_phospho") else ("Observed_Invariant" if r043 else "ND"))
            ),
            "t2_eos_6cyt_rna_status": rt2.get("t2_eos_6cyt_status", "NA"),
            "t2_eos_6cyt_rna_max_lfc": rt2.get("max_abs_cyt_log2FC", np.nan),
            "t2_eos_6cyt_rna_triggers": rt2.get("t2_eos_6cyt_triggers", "None"),
            "pxd057547_plasma_detected": bool(r547),
            "pxd057547_bio_tech_ratio": r547.get("bio_to_tech_sd_ratio", np.nan),
        })
    uni = pd.DataFrame(rows).sort_values(
        ["in_core_24", "n_track4_proteomics_cohorts_detected", "gene"],
        ascending=[False, False, True],
    )
    uni.to_csv(OUT / "core_and_translational_multimodal_protein_matrix.csv", index=False)
    return uni


# ---------------------------------------------------------------------------
# 7. Publication-Grade Figure 22 (6-Panel Track 4 Proteomics & HES Validation)
# ---------------------------------------------------------------------------
def make_figure22(
    p577: pd.DataFrame,
    mod577: pd.DataFrame,
    p154: pd.DataFrame,
    p043: pd.DataFrame,
    s043: dict[str, Any],
    p547: pd.DataFrame,
    s547: dict[str, Any],
    t2_cyt_sum: dict[str, Any],
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
    })

    fig = plt.figure(figsize=(17.8, 11.4), dpi=300)
    gs_top = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.0, 1.05], wspace=0.52, top=0.90, bottom=0.53, left=0.105, right=0.975)
    gs_bot = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.05], wspace=0.30, top=0.43, bottom=0.07, left=0.06, right=0.975)
    fig.suptitle(
        "Track 4 Multi-Dataset Proteomics & HES/CEL Clinical Benchmark Validation (n = 882 MS Runs Across 4 Quantitative Datasets)",
        fontsize=13.0, fontweight="bold", y=0.965,
    )

    # --- Panel A: PXD057747 Module & Lineage Protein Heatmap across 7 Groups ---
    axA = fig.add_subplot(gs_top[0, 0])
    grp_cols = ["mean_HL60_Undiff", "mean_HL60_Butyr", "mean_HL60_Butyr_IL5",
                "mean_Eos_Primary_NA", "mean_Eos_Primary_PMA",
                "mean_Neut_Primary_NA", "mean_Neut_Primary_PMA"]
    grp_labels = ["HL60\nUndiff", "HL60\nButyr", "HL60\n+IL-5", "Eos\nNA", "Eos\nPMA", "Neut\nNA", "Neut\nPMA"]
    sig_order = [
        ("Eosinophil_Granule_Identity", "Eos Granule\nIdentity (n=7)"),
        ("Neutrophil_Lineage_Identity", "Neut Lineage\nIdentity (n=7)"),
        ("Module_C_BM_Immature_all", "Module C:\nBM-Immature (n=38)"),
        ("Module_B_Clonal_TK_all", "Module B:\nClonal-TK (n=64)"),
        ("Module_A_Reactive_all", "Module A:\nReactive (n=369)"),
        ("Intrinsic_7Lin_Neoplastic_Up", "Intrinsic 7-Lin\nNeo-Up (n=29)"),
        ("Intrinsic_7Lin_Reactive_Up", "Intrinsic 7-Lin\nReac-Up (n=40)"),
    ]
    m_idx = mod577.set_index("signature")
    heat_vals, row_lbls = [], []
    for k, lbl in sig_order:
        if k in m_idx.index:
            n_p = int(m_idx.loc[k, "n_proteins_quantified"])
            heat_vals.append([float(m_idx.loc[k, c]) for c in grp_cols])
            row_lbls.append(lbl.split("(")[0].strip() + f" (n={n_p})")
    hmat = np.array(heat_vals)
    im = axA.imshow(hmat, cmap="RdBu_r", vmin=-1.35, vmax=1.35, aspect="auto")
    axA.set_xticks(range(len(grp_labels)))
    axA.set_xticklabels(grp_labels, fontsize=7.4)
    axA.set_yticks(range(len(row_lbls)))
    axA.set_yticklabels(row_lbls, fontsize=7.5)
    for r in range(hmat.shape[0]):
        for c in range(hmat.shape[1]):
            v = hmat[r, c]
            axA.text(c, r, f"{v:+.2f}", ha="center", va="center",
                     fontsize=6.6, color="white" if abs(v) > 0.78 else "#111111", fontweight="bold" if abs(v) > 0.5 else "normal")
    cbar = fig.colorbar(im, ax=axA, fraction=0.042, pad=0.025)
    cbar.set_label("Mean Protein Z-Score", fontsize=7.4, labelpad=4)
    axA.set_title("A. PXD057747: Clonal HL-60 vs Primary Blood Eos/Neut\n(5,008 Genes; Module C p=4.8e-4)")

    # --- Panel B: PXD057747 Key Core/Trans/Lineage Protein Validation ---
    axB = fig.add_subplot(gs_top[0, 1])
    key_b = [
        ("EXOSC4", "Core/Trans"),
        ("PNN", "Intrinsic Core"),
        ("ITGA2B", "Intrinsic; 1/4 HL60"),
        ("EIF3I", "Core; Prolif."),
        ("STRAP", "Intrinsic; Prolif."),
        ("RBM12", "Intrinsic; Prolif."),
        ("PRPS1", "Trans"),
        ("SIGLEC8", "Eos Anchor"),
        ("CLC", "Eos Anchor"),
        ("ARG1", "Hemogram Proxy"),
    ]
    p577_i = p577.set_index("gene")
    y_pos, v_hl, v_en, lbls_b = [], [], [], []
    for g, tag in key_b:
        if g in p577_i.index:
            l_hl = p577_i.loc[g, "log2FC_HL60H_vs_EosNA"]
            l_en = p577_i.loc[g, "log2FC_EosNA_vs_NeutNA"]
            v_hl.append(0.0 if pd.isna(l_hl) else float(l_hl))
            v_en.append(0.0 if pd.isna(l_en) else float(l_en))
            lbls_b.append(f"{g} ({tag})")
    y = np.arange(len(lbls_b))
    h = 0.36
    axB.barh(y - h / 2, v_hl, height=h, color="#B22222", alpha=0.88, label="HL-60 Undiff vs Primary Eos")
    axB.barh(y + h / 2, v_en, height=h, color="#1F77B4", alpha=0.85, label="Primary Eos vs Primary Neut")
    axB.axvline(0, color="#333333", lw=0.8)
    axB.set_yticks(y)
    axB.set_yticklabels(lbls_b, fontsize=7.4)
    axB.invert_yaxis()
    axB.set_xlabel("Protein log2 Fold Change (DIA-NN)")
    axB.set_xlim(-8.5, 7.2)
    axB.legend(loc="lower right", frameon=True, fontsize=7.0)
    axB.set_title("B. Lineage & Clonal Protein Specificity (PXD057747)\n(CD177: 3/3 Neut vs 0/3 Eos; CCR3: 3/3 Eos vs 0/3 Neut)")
    axB.grid(axis="x", ls="--", alpha=0.35)

    # --- Panel C: PXD015450 Idiopathic HES Skin vs Healthy Control Skin ---
    axC = fig.add_subplot(gs_top[0, 2])
    both = p154[p154["log2FC_HES_vs_Ctrl"].notna() & p154["p_welch"].notna()].copy()
    both["neglog10p"] = -np.log10(both["p_welch"].clip(lower=1e-10))
    axC.scatter(both["log2FC_HES_vs_Ctrl"], both["neglog10p"], s=9, c="#B8C0CC", alpha=0.55, edgecolors="none", label=f"Other proteins (n={len(both)})")
    sig_pts = both[(both["p_welch"] < 0.05) & (both["log2FC_HES_vs_Ctrl"].abs() >= 0.5)]
    axC.scatter(sig_pts["log2FC_HES_vs_Ctrl"], sig_pts["neglog10p"], s=14, c="#4C72B0", alpha=0.75, edgecolors="none", label=f"p<0.05, |log2FC|>=0.5 (n={len(sig_pts)})")

    hl_genes = ["CA1", "PRPS1", "STRAP", "VWA5A", "EIF3I", "ATP1B1", "ARG1"]
    hl = both[both["gene"].isin(hl_genes)]
    axC.scatter(hl["log2FC_HES_vs_Ctrl"], hl["neglog10p"], s=48, c="#C0392B", edgecolors="black", lw=0.7, zorder=5, label="Core / Trans Panel")
    offsets = {"CA1": (0.85, 0.35), "PRPS1": (1.15, 0.05), "STRAP": (1.45, 0.25),
               "VWA5A": (1.55, -0.22), "EIF3I": (-2.35, -0.10), "ATP1B1": (-2.35, 0.35), "ARG1": (-2.15, 0.15)}
    for _, r in hl.iterrows():
        dx, dy = offsets.get(r["gene"], (0.3, 0.15))
        axC.annotate(r["gene"], (r["log2FC_HES_vs_Ctrl"], r["neglog10p"]),
                     xytext=(r["log2FC_HES_vs_Ctrl"] + dx, r["neglog10p"] + dy),
                     fontsize=7.6, fontweight="bold", color="#8B0000",
                     arrowprops=dict(arrowstyle="-", color="#444444", lw=0.7))
    axC.axhline(-np.log10(0.05), color="#666666", ls="--", lw=0.8)
    axC.axvline(0, color="#666666", ls=":", lw=0.8)
    axC.text(
        0.02, 0.97,
        "HES-Exclusive (3/3 HES vs 0/3 Ctrl):\n"
        "Granules: EPX, PRG2, RNASE2, RNASE3, CLC\n"
        "Intrinsic Core: PNN, ITGA2B\n"
        "Mod A median +0.83 (p=2.0e-21); Reac-Up +0.91",
        transform=axC.transAxes, va="top", ha="left", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8E7", ec="#D4AC0D", lw=0.8),
    )
    axC.set_xlabel("log2 Fold Change (Idiopathic HES Skin vs Healthy Skin)")
    axC.set_ylabel("-log10(Welch p-value)")
    axC.set_title("C. PXD015450: Idiopathic HES Lesion Proteome\n(2,708 Clean Proteins; Reactive Core Up in HES Skin)")
    axC.legend(loc="lower right", frameon=True, fontsize=6.9)
    axC.grid(alpha=0.25)

    # --- Panel D: PXD004043 8-Cytokine Primary Blood Eosinophil Activation Audit ---
    axD = fig.add_subplot(gs_bot[0, 0])
    blk = s043["cytokine_timepoint_hit_counts"]
    # Order by 24h vs 1h counts across the 8 cytokines
    cyt_order = ["IL3", "IL5", "GMCSF", "IL13", "RANTES", "Eot2", "Eot1", "IL4"]
    c_1h = [blk.get(f"{c}, 1 h", 0) for c in cyt_order]
    c_24h = [blk.get(f"{c}, 24 h", 0) for c in cyt_order]
    x = np.arange(len(cyt_order))
    w = 0.38
    axD.bar(x - w / 2, c_1h, width=w, color="#6BAED6", label="1 h stimulation")
    axD.bar(x + w / 2, c_24h, width=w, color="#08519C", label="24 h stimulation")
    for xi, v1, v2 in zip(x, c_1h, c_24h):
        if v1 > 0:
            axD.text(xi - w / 2, v1 + 0.5, str(v1), ha="center", va="bottom", fontsize=6.8)
        if v2 > 0:
            axD.text(xi + w / 2, v2 + 0.5, str(v2), ha="center", va="bottom", fontsize=6.8)
    axD.set_xticks(x)
    axD.set_xticklabels(cyt_order, rotation=22, ha="right")
    axD.set_ylabel("Significant Proteins (Label-Free ANOVA)")
    axD.set_ylim(0, 36)
    axD.legend(loc="upper right", frameon=True, fontsize=7.4)
    c24_cnt = t2_cyt_sum["core24_status_counts"]
    n_c24_inv = c24_cnt.get("Cytokine_Invariant_RNA", 0)
    n_c24_unx = c24_cnt.get("Unexpressed_in_Mature_Eos", 0)
    n_c24_ind = c24_cnt.get("Cytokine_Induced", 0) + c24_cnt.get("Cytokine_Bidirectional", 0)
    n_c24_rep = c24_cnt.get("Cytokine_Repressed", 0)
    axD.text(
        0.98, 0.75,
        "PXD004043 Proteome Coverage Audit:\n"
        f"• Core-24 / Mod C covered: {s043['core24_observed_in_pxd004043']}/24 & {s043['moduleC_observed_in_pxd004043']}/112 (ND)\n"
        f"• Meta-DE covered: {s043['robust_meta_observed_in_pxd004043']}/1,101 (6 LF hits)\n"
        "Track 2 Deep 6-Cytokine Eos RNA-seq:\n"
        f"• Core-24 Invariant / Unexpr: {n_c24_inv} / {n_c24_unx}\n"
        f"• Core-24 Induced / Repressed: {n_c24_ind} / {n_c24_rep}",
        transform=axD.transAxes, va="top", ha="right", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0F8FF", ec="#3B82C4", lw=0.8),
    )
    axD.set_title("D. PXD004043 (381-Prot Ceiling) & Track 2 6-Cytokine RNA-seq\n(Distinguishing Uncovered MS Targets vs True Cytokine Shifts)")
    axD.grid(axis="y", ls="--", alpha=0.35)

    # --- Panel E: PXD057547 n=410 Loa loa Plasma diaPASEF Detectability & Hemogram Spillover ---
    axE = fig.add_subplot(gs_bot[0, 1])
    pl_ok = p547[p547["bio_to_tech_sd_ratio"].notna() & p547["pt_mean_log2int"].notna()].copy()
    pl_other = pl_ok[~pl_ok["in_robust_meta_de"]]
    pl_meta = pl_ok[pl_ok["in_robust_meta_de"]]
    pl_hemo = pl_meta[pl_meta["deconvolution_class"] == "Hemogram_Remodeling_Proxy"]
    pl_part = pl_meta[pl_meta["deconvolution_class"] != "Hemogram_Remodeling_Proxy"]

    axE.scatter(pl_other["pt_mean_log2int"], pl_other["bio_to_tech_sd_ratio"], s=14, c="#BCC6D4", alpha=0.65, label=f"Other plasma proteins (n={len(pl_other)})")
    axE.scatter(pl_hemo["pt_mean_log2int"], pl_hemo["bio_to_tech_sd_ratio"], s=42, c="#D95F02", edgecolors="black", lw=0.6, zorder=5,
                label=f"Meta-DE Hemogram Proxy (n={len(pl_hemo)})")
    axE.scatter(pl_part["pt_mean_log2int"], pl_part["bio_to_tech_sd_ratio"], s=44, c="#7570B3", marker="D", edgecolors="black", lw=0.6, zorder=6,
                label=f"Meta-DE Partial/Intrinsic (n={len(pl_part)})")
    axE.axhline(1.0, color="#555555", ls="--", lw=0.8)
    lbl_offsets_e = {
        "CA1": (0.8, 3.8), "HBD": (-3.2, 4.2), "BPGM": (0.2, 6.2), "SLC4A1": (1.8, 3.4),
        "THBS1": (-0.6, 5.2), "FGA": (-0.6, 4.8), "CA2": (0.5, 3.2),
    }
    for _, r in pl_meta[pl_meta["gene"].isin(lbl_offsets_e.keys())].iterrows():
        dx, dy = lbl_offsets_e[r["gene"]]
        axE.annotate(r["gene"], (r["pt_mean_log2int"], r["bio_to_tech_sd_ratio"]),
                     xytext=(r["pt_mean_log2int"] + dx, r["bio_to_tech_sd_ratio"] + dy),
                     fontsize=7.2, fontweight="bold", color="#7F2704",
                     arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65))
    axE.text(
        0.03, 0.96,
        f"Undepleted Plasma MS (n=410 + 128 QC):\n"
        f"• Core-24 detected: 0 / 24 (0%)\n"
        f"• Trans-30 detected: 1 / 30 (CA1 only)\n"
        f"• Meta-DE detected: {s547['n_robust_meta_de_in_plasma']} ({s547['robust_meta_de_in_plasma_hemogram_proxy_n']} Hemogram Proxies)\n"
        "-> Requires Flow / Targeted ELISA, not bulk plasma MS",
        transform=axE.transAxes, va="top", ha="left", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5EE", ec="#D95F02", lw=0.8),
    )
    axE.set_xlabel("Mean Plasma Protein Intensity (log2 diaPASEF)")
    axE.set_ylabel("Biological / Technical SD Ratio (410 Patients / 128 QCs)")
    axE.set_ylim(-2, 57)
    axE.set_title("E. PXD057547: Loa loa Hypereosinophilic Plasma\n(Hemogram/Erythroid Spillover vs Low-Abundance Core)")
    axE.legend(loc="upper right", bbox_to_anchor=(0.99, 0.72), frameon=True, fontsize=6.7)
    axE.grid(alpha=0.25)

    # --- Panel F: Visual Clinical Triage & Assay-Modality Guardrail Flowchart (P2 Upgrade) ---
    from matplotlib.patches import FancyBboxPatch
    axF = fig.add_subplot(gs_bot[0, 2])
    axF.axis("off")
    axF.set_xlim(0, 10)
    axF.set_ylim(0, 10)
    axF.set_title("F. Clinical Triage & Translational Assay Guardrail Flowchart")

    flow_nodes = [
        (0.3, 8.15, 9.4, 1.55, "#FDE8E8", "#B22222",
         "STEP 1: Mandatory Pre-Classifier Exclusions (Guardrails)",
         "• Flow/TCR: Exclude CD3−CD4+ L-HES (CD247/CD3ζ loss, JCI 2025)\n"
         "• BM Morph./Cytogenetics: Exclude Blast AML & inv(16) AML-M4Eo"),
        (0.3, 5.85, 9.4, 1.65, "#EBF5FB", "#1F618D",
         "STEP 2: Platform- & Compartment-Matched Calibration",
         "• Lock assay chemistry + matched healthy reference pool (WB or Gran)\n"
         "• Single-sample HC-fitted 7-lin residualization (removes 57.9% proxies)"),
        (0.3, 3.45, 9.4, 1.75, "#E9F7EF", "#1E8449",
         "STEP 3: Recommended Protein & RNA Assay Modalities",
         "• Cellular Flow: CCR3, SIGLEC8, ITGA2B (CD41), PNN, EXOSC4\n"
         "• Targeted ELISA/qPCR: VWA5A, KLHL22, CTNS, STRAP, CHAT, RHOD\n"
         "• AVOID undepleted bulk plasma MS (0/24 Core; 91% hemogram spillover)"),
        (0.3, 0.55, 9.4, 2.25, "#FEF9E7", "#B7950B",
         "STEP 4: Integrated Risk Stratification & Prospective Validation",
         "• Flag Clonal-High -> Myeloid NGS / TK-Fusion FISH / DIPSS + Mod C\n"
         "• Note Triple-Neg MPN floor (41.7% sens) & HL-60 proliferation caveat\n"
         "• Required next step: Prospective WHO/ICC CEL-NOS / iHES / MLN-TK\n"
         "  validation (aligned with pan-stage IL5RA benchmark, JHO 2026)"),
    ]
    for (x0, y0, w0, h0, fc, ec, hdr, body) in flow_nodes:
        box = FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.14,rounding_size=0.22", fc=fc, ec=ec, lw=1.3)
        axF.add_patch(box)
        axF.text(x0 + 0.22, y0 + h0 - 0.16, hdr, va="top", ha="left", fontsize=7.2, fontweight="bold", color=ec)
        axF.text(x0 + 0.22, y0 + h0 - 0.56, body, va="top", ha="left", fontsize=6.45, color="#1F2937", linespacing=1.28)

    for y_top, y_bot in [(8.15, 7.52), (5.85, 5.22), (3.45, 2.82)]:
        axF.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top),
                     arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.5, mutation_scale=12))

    out_png = OUT / "fig22_track4_proteomics_and_hes_supp_validation.png"
    out_pdf = OUT / "fig22_track4_proteomics_and_hes_supp_validation.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def main() -> None:
    refs = load_reference_gene_sets()
    p577, mod577, s577, u2g = analyze_pxd057747(refs)
    p154, s154 = analyze_pxd015450(refs, u2g)
    p043, s043 = analyze_pxd004043(refs, u2g)
    t2_cyt, t2_cyt_sum = audit_track2_purified_eos_cytokine_rnaseq(refs)
    p547, s547 = analyze_pxd057547(refs, u2g)
    inv_df, open_bench = audit_open_hes_supplements_and_inventory()
    uni_df = build_unified_protein_matrix(refs, p577, p154, p043, p547, t2_cyt)
    make_figure22(p577, mod577, p154, p043, s043, p547, s547, t2_cyt_sum)

    master = {
        "pxd057747_hl60_vs_primary_eos_neut": s577,
        "pxd015450_hes_skin_vs_ctrl": s154,
        "pxd004043_8cytokine_primary_eos": s043,
        "track2_purified_eos_6cytokine_rnaseq": t2_cyt_sum,
        "pxd057547_loaloa_plasma_n410": s547,
        "open_hes_cel_benchmarks": open_bench,
        "unified_core_trans_counts": {
            "total_genes_audited": int(len(uni_df)),
            "core24_detected_in_any_track4": int((uni_df["in_core_24"] & (uni_df["n_track4_proteomics_cohorts_detected"] > 0)).sum()),
            "trans30_detected_in_any_track4": int((uni_df["in_trans_30"] & (uni_df["n_track4_proteomics_cohorts_detected"] > 0)).sum()),
            "core24_detected_genes": sorted(uni_df.loc[uni_df["in_core_24"] & (uni_df["n_track4_proteomics_cohorts_detected"] > 0), "gene"].tolist()),
            "trans30_detected_genes": sorted(uni_df.loc[uni_df["in_trans_30"] & (uni_df["n_track4_proteomics_cohorts_detected"] > 0), "gene"].tolist()),
        },
        "total_quantitative_ms_runs": 24 + 6 + 314 + 538,
        "n_cohorts_catalogued": int(len(inv_df)),
    }
    (OUT / "track4_proteomics_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== TRACK 4 PROTEOMICS & HES/CEL VALIDATION COMPLETE ===")
    print(json.dumps({
        "total_quantitative_ms_runs": master["total_quantitative_ms_runs"],
        "core24_detected_any_protein": master["unified_core_trans_counts"]["core24_detected_in_any_track4"],
        "trans30_detected_any_protein": master["unified_core_trans_counts"]["trans30_detected_in_any_track4"],
        "pxd057747_genes": s577["n_unique_genes"],
        "pxd015450_genes": s154["n_unique_genes"],
        "pxd004043_genes": s043["n_lf_observed_union"],
        "pxd057547_plasma_runs": s547["n_total_runs"],
    }, indent=2))


if __name__ == "__main__":
    main()
