"""
12_generate_blood_manuscript.py
Generates the complete ASH Blood Regular Article submission package (with EndNote CWYW
updatable temporary citations, verified PubMed/CrossRef EndNote .ris/.enw library,
integrated Main Figures 1-6 + Table 1, Supplemental Material .docx with Supplemental
Figures S1-S10, and multi-sheet Supplemental_Tables_S1_to_S12.xlsx).

Outputs in manuscript/:
- Manuscript_Blood_Main.docx              (Word draft ready for EndNote CWYW Update Citations)
- Manuscript_Blood_Main.md                (Markdown draft)
- Supplemental_Material_Blood.docx        (Supplemental Methods + Figures S1-S10 + Table Index)
- Supplemental_Material_Blood.md          (Markdown supplement)
- Supplemental_Tables_S1_to_S12.xlsx      (Formatted 12-sheet Excel workbook of all tables)
- EndNote_Update_Guide.md                 (3-step Word + EndNote Blood.ens update guide)
- figures/Figure_1..6.png                 (Main figures copied & named per Blood convention)
- supplemental_figures/Figure_S1..S10.png (Supplemental figures copied & named)
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MS_DIR = ROOT / "manuscript"
FIG_MAIN_DIR = MS_DIR / "figures"
FIG_SUPP_DIR = MS_DIR / "supplemental_figures"
FIG_MAIN_DIR.mkdir(parents=True, exist_ok=True)
FIG_SUPP_DIR.mkdir(parents=True, exist_ok=True)

ASH_CRIMSON = RGBColor(0x8B, 0x00, 0x20)
DARK_GRAY = RGBColor(0x22, 0x22, 0x22)
MUTED_GRAY = RGBColor(0x55, 0x55, 0x55)


# ---------------------------------------------------------------------------
# 1. Load Verified References & Dynamic Metrics from results/
# ---------------------------------------------------------------------------
def _clean_ref_str(s: Any) -> Any:
    if not isinstance(s, str):
        return s
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _author_to_ris(a: str) -> str:
    parts = a.rsplit(" ", 1)
    if len(parts) == 2:
        sur, ini = parts
        return f"{sur}, {' '.join(ch + '.' for ch in ini)}"
    return a


def load_refs() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    jpath = MS_DIR / "references_verified.json"
    refs = json.loads(jpath.read_text(encoding="utf-8"))
    changed = False
    for r in refs:
        for k in ("title", "journal", "volume", "issue", "pages", "doi", "blood_formatted"):
            if k in r and isinstance(r[k], str):
                cleaned = _clean_ref_str(r[k])
                if cleaned != r[k]:
                    r[k] = cleaned
                    changed = True
    if changed:
        jpath.write_text(json.dumps(refs, indent=2, ensure_ascii=False), encoding="utf-8")
        ris_lines, enw_lines = [], []
        for r in refs:
            ris_lines.extend(["TY  - JOUR", f"ID  - {r['ref_num']}"])
            enw_lines.append("%0 Journal Article")
            for au in r["authors"]:
                ris_lines.append(f"AU  - {_author_to_ris(au)}")
                enw_lines.append(f"%A {_author_to_ris(au)}")
            ris_lines.extend([f"PY  - {r['year']}", f"TI  - {r['title']}", f"JO  - {r['journal']}", f"T2  - {r['journal']}"])
            enw_lines.extend([f"%D {r['year']}", f"%T {r['title']}", f"%J {r['journal']}"])
            if r.get("volume"):
                ris_lines.append(f"VL  - {r['volume']}")
                enw_lines.append(f"%V {r['volume']}")
            if r.get("issue"):
                ris_lines.append(f"IS  - {r['issue']}")
                enw_lines.append(f"%N {r['issue']}")
            if r.get("pages"):
                pg = r["pages"].split("-")
                ris_lines.append(f"SP  - {pg[0].strip()}")
                if len(pg) > 1 and pg[1].strip():
                    ris_lines.append(f"EP  - {pg[1].strip()}")
                enw_lines.append(f"%P {r['pages']}")
            if r.get("doi"):
                ris_lines.append(f"DO  - {r['doi']}")
                enw_lines.append(f"%R {r['doi']}")
            if r.get("pmid"):
                ris_lines.extend([f"AN  - {r['pmid']}", f"C2  - PMID:{r['pmid']}"])
                enw_lines.append(f"%M {r['pmid']}")
            if r.get("url"):
                ris_lines.append(f"UR  - {r['url']}")
                enw_lines.append(f"%U {r['url']}")
            ris_lines.extend([f"LB  - {r['cite_key']}", "ER  - ", ""])
            enw_lines.extend([f"%F {r['cite_key']}", ""])
        (MS_DIR / "Blood_Manuscript_References.ris").write_text("\n".join(ris_lines), encoding="utf-8")
        (MS_DIR / "Blood_Manuscript_References.enw").write_text("\n".join(enw_lines), encoding="utf-8")
    by_key = {r["cite_key"]: r for r in refs}
    return refs, by_key


def cite(by_key: dict[str, dict[str, Any]], *keys: str) -> str:
    """Build exact EndNote CWYW temporary citation string: {Author1, Year1; Author2, Year2}."""
    parts = []
    for k in keys:
        if k not in by_key:
            raise KeyError(f"Unverified citation key: {k}")
        tag = by_key[k]["endnote_cwyw"].strip("{}")
        parts.append(tag)
    return "{" + "; ".join(parts) + "}"


def load_live_metrics() -> dict[str, Any]:
    """Pull live totals from results/ so re-running after E-MTAB-14010 Pair 2 updates all numbers automatically."""
    bulk_qc = pd.read_csv(RES / "qc" / "bulk_cohort_qc_summary.csv")
    sc_qc = pd.read_csv(RES / "qc" / "scrna_qc_summary.csv")
    sc_sens = json.loads((RES / "sensitivity" / "scrna_sensitivity_summary.json").read_text(encoding="utf-8"))
    em_row = sc_qc[sc_qc["study_id"] == "E-MTAB-14010"].iloc[0]

    n_bulk_cohorts = int(len(bulk_qc))
    n_t1 = int((bulk_qc["track"] == "track1_bulk").sum())
    n_t2 = int((bulk_qc["track"] == "track2_eos_intrinsic").sum())
    n_bulk_samples = int(bulk_qc["n_samples_expr"].sum())
    n_t1_samples = int(bulk_qc.loc[bulk_qc["track"] == "track1_bulk", "n_samples_expr"].sum())
    n_t2_samples = int(bulk_qc.loc[bulk_qc["track"] == "track2_eos_intrinsic", "n_samples_expr"].sum())

    n_sc_cohorts = int(len(sc_qc))
    n_sc_cells = int(sc_qc["n_cells_nonempty_80g"].sum())
    n_sc_eos_safe = int(sc_qc["putative_eos_pass_safe"].sum())
    n_sc_eos_strict = int(sc_qc["putative_eos_pass_strict"].sum())
    eos_gain_pct = round(100.0 * (n_sc_eos_safe - n_sc_eos_strict) / max(n_sc_eos_strict, 1), 1)

    em_donors = int(em_row["n_donors"])
    em_cells = int(em_row["n_cells_nonempty_80g"])
    em_eos_strict = int(em_row["putative_eos_pass_strict"])
    em_eos_safe = int(em_row["putative_eos_pass_safe"])
    em_gain_pct = round(100.0 * (em_eos_safe - em_eos_strict) / max(em_eos_strict, 1), 1)
    em_clc = float(em_row["pct_clc_pos"])
    em_il5ra = float(em_row["pct_il5ra_pos"])

    all_hc = sc_sens["all_hc_anchored_donors"]
    base_hc = sc_sens["untreated_whole_wbc_bm_baseline_sensitivity"]

    return {
        "n_bulk_cohorts": n_bulk_cohorts,
        "n_t1": n_t1,
        "n_t2": n_t2,
        "n_bulk_samples": n_bulk_samples,
        "n_t1_samples": n_t1_samples,
        "n_t2_samples": n_t2_samples,
        "n_sc_cohorts": n_sc_cohorts,
        "n_sc_cells": n_sc_cells,
        "n_sc_eos_safe": n_sc_eos_safe,
        "n_sc_eos_strict": n_sc_eos_strict,
        "eos_gain_pct": eos_gain_pct,
        "em_donors": em_donors,
        "em_cells": em_cells,
        "em_eos_strict": em_eos_strict,
        "em_eos_safe": em_eos_safe,
        "em_gain_pct": em_gain_pct,
        "em_clc": em_clc,
        "em_il5ra": em_il5ra,
        "sc_n_all": int(all_hc["n_total"]),
        "sc_n_reac": int(all_hc["n_reactive"]),
        "sc_n_neo": int(all_hc["n_neoplastic"]),
        "sc_all_xgb_auc": float(all_hc["M2_XGBoost_AUROC"]),
        "sc_all_xgb_auprc": float(all_hc["M2_XGBoost_AUPRC"]),
        "sc_all_enet_auc": float(all_hc["M2_ElasticNet_AUROC"]),
        "sc_all_enet_auprc": float(all_hc["M2_ElasticNet_AUPRC"]),
        "sc_base_n": int(base_hc["n_total"]),
        "sc_base_xgb_auc": float(base_hc["M2_XGBoost_AUROC"]),
        "sc_base_xgb_auprc": float(base_hc["M2_XGBoost_AUPRC"]),
        "sc_base_enet_auc": float(base_hc["M2_ElasticNet_AUROC"]),
        "sc_base_enet_auprc": float(base_hc["M2_ElasticNet_AUPRC"]),
    }


# ---------------------------------------------------------------------------
# 2. Copy & Number Main Figures (1-6) and Supplemental Figures (S1-S10)
# ---------------------------------------------------------------------------
MAIN_FIG_MAP = [
    ("Figure_1.png", RES / "eda" / "fig1_pca_ablation_M0_M1_M2_M3.png"),
    ("Figure_2.png", RES / "ml" / "fig6_ml_benchmark_loco_and_crossplatform.png"),
    ("Figure_3.png", RES / "sensitivity" / "fig13_mpn_subtype_driver_and_dipss_sensitivity.png"),
    ("Figure_4.png", RES / "sensitivity" / "fig14_mile_hematologic_lineage_specificity.png"),
    ("Figure_5.png", RES / "sensitivity" / "fig16_scrna_subtype_longitudinal_and_emtab14010.png"),
    ("Figure_6.png", RES / "scrna" / "fig12_regulons_lr_and_translational_markers.png"),
]

SUPP_FIG_MAP = [
    ("Figure_S1.png", RES / "eda" / "fig2_biological_axes_heatmap.png"),
    ("Figure_S2.png", RES / "qc" / "fig3_scrna_eosinophil_recovery.png"),
    ("Figure_S3.png", RES / "ml" / "fig4_meta_de_volcano_and_modules.png"),
    ("Figure_S4.png", RES / "ml" / "fig5_stability_selection_and_panel_heatmap.png"),
    ("Figure_S5.png", RES / "ml" / "fig7_shap_calibration_and_dca.png"),
    ("Figure_S6.png", RES / "ml" / "fig8_external_and_greyzone_stress_test.png"),
    ("Figure_S7.png", RES / "sensitivity" / "fig15_ihes_greyzone_and_reactive_sensitivity.png"),
    ("Figure_S8.png", RES / "scrna" / "fig9_scrna_single_cell_module_validation.png"),
    ("Figure_S9.png", RES / "scrna" / "fig10_scrna_pseudobulk_blind_transfer.png"),
    ("Figure_S10.png", RES / "scrna" / "fig11_trajectory_and_bm_stage_projection.png"),
]


def stage_figures() -> None:
    for dst_name, src in MAIN_FIG_MAP:
        shutil.copy2(src, FIG_MAIN_DIR / dst_name)
    for dst_name, src in SUPP_FIG_MAP:
        shutil.copy2(src, FIG_SUPP_DIR / dst_name)


# ---------------------------------------------------------------------------
# 3. Build Multi-Sheet Excel Workbook: Supplemental_Tables_S1_to_S12.xlsx
# ---------------------------------------------------------------------------
def style_ws(ws: Any, df: pd.DataFrame, title: str) -> None:
    ws.append([title])
    ws["A1"].font = Font(name="Calibri", size=12, bold=True, color="8B0020")
    ws.append(list(df.columns))
    hdr_fill = PatternFill(start_color="8B0020", end_color="8B0020", fill_type="solid")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    for cell in ws[2]:
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for _, row in df.iterrows():
        vals = [None if pd.isna(v) else v for v in row.tolist()]
        ws.append(vals)
    ws.freeze_panes = "A3"
    for col_idx, col_name in enumerate(df.columns, start=1):
        col_letter = openpyxl.utils.get_column_letter(col_idx)
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].head(60).tolist()])
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 44)


def build_supplemental_excel(m: dict[str, Any]) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    sheets: list[tuple[str, str, pd.DataFrame]] = [
        ("Table_S1_Bulk_Cohorts", f"Table S1. Inventory and Quality Control of All {m['n_bulk_cohorts']} Public Bulk Transcriptomic Cohorts (Track 1 & Track 2, n={m['n_bulk_samples']:,} unique samples)", pd.read_csv(RES / "qc" / "bulk_cohort_qc_summary.csv")),
        ("Table_S2_scRNA_QC", "Table S2. Inventory and Eosinophil-Safe Quality Control Audit of All 10 Multi-Platform scRNA-seq Cohorts", pd.read_csv(RES / "qc" / "scrna_qc_summary.csv")),
        ("Table_S3_Leakage_Deconv", "Table S3. Healthy-Control Negative-Control Leakage Audit Across M0-M3 Representations", pd.read_csv(RES / "eda" / "hc_negative_control_audit.csv")),
        ("Table_S4_24Gene_Panel", "Table S4. Locked 24-Gene Core Clinical Panel with Eosinophil-Adjusted Meta-DE, Stability, and BM Maturation Metrics", pd.read_csv(RES / "ml" / "core_gene_panel_annotated.csv")),
        ("Table_S5_kTSP_Pairs", "Table S5. Twelve Disjoint Platform-Free HC-Invariant k-TSP Clinical Decision Gene Pairs", pd.read_csv(RES / "ml" / "ktsp_clinical_gene_pairs.csv")),
        ("Table_S6_LOCO_Bench", "Table S6. Strict Leak-Free Nested LOCO Cross-Validation Benchmark Across 9 Algorithms and Ablations", pd.read_csv(RES / "ml" / "ml_nested_loco_benchmark.csv")),
        ("Table_S7_CrossPlatform", "Table S7. Microarray-Trained Cross-Platform RNA-seq and Non-HC External Blind Validation", pd.read_csv(RES / "ml" / "cross_platform_and_external_validation.csv")),
        ("Table_S8A_MPN_Subtypes", "Table S8A. MPN Clinical Subtype, JAK2V617F Zygosity, and Triple-Negative (TN) Sensitivity Analysis", pd.read_csv(RES / "sensitivity" / "mpn_subtype_and_genotype_sensitivity.csv")),
        ("Table_S8B_DIPSS_OS", "Table S8B. GSE300470 (n=358 MF) DIPSS Risk, MPN24 Correlation, Overall Survival, and AML Transformation", pd.read_csv(RES / "sensitivity" / "gse300470_dipss_survival_sensitivity.csv")),
        ("Table_S9_MILE_18Class", "Table S9. MILE (GSE13159, n=2,096) 18-Class WHO Hematologic Malignancy Specificity Validation", pd.read_csv(RES / "sensitivity" / "mile_gse13159_18class_specificity.csv")),
        ("Table_S10A_HEUS_Track2", "Table S10A. GSE111789 HE_US Patient-Level Prednisone Endotyping and Track 2 Purified Eosinophil/Clonal Models", pd.read_csv(RES / "sensitivity" / "track2_purified_eos_and_clonal_drivers_sensitivity.csv")),
        ("Table_S10B_Reactive", "Table S10B. Reactive Eosinophilia Clinical Subtype, Demographic, Kinetics, and Biologic Responder Specificity", pd.read_csv(RES / "sensitivity" / "reactive_subgroup_and_demographic_sensitivity.csv")),
        ("Table_S11_scRNA_Transfer", "Table S11. Zero-Retraining Bulk-to-scRNA-seq HC-Anchored Donor Pseudobulk Transfer and Avapritinib Kinetics", pd.read_csv(RES / "sensitivity" / "scrna_subtype_and_longitudinal_sensitivity.csv")),
        ("Table_S12_Mechanisms", "Table S12. Translational Surface (Flow Cytometry) and Secreted (ELISA) Biomarker Prioritization", pd.read_csv(RES / "scrna" / "translational_biomarker_prioritization.csv")),
    ]
    for sname, title, df in sheets:
        ws = wb.create_sheet(title=sname[:31])
        style_ws(ws, df, title)

    out_xlsx = MS_DIR / "Supplemental_Tables_S1_to_S12.xlsx"
    wb.save(out_xlsx)
    return out_xlsx


# ---------------------------------------------------------------------------
# 4. Construct Exact Blood Regular Article Content (Strict <= 4,000 Words!)
# ---------------------------------------------------------------------------
def build_manuscript_sections(by_key: dict[str, dict[str, Any]], m: dict[str, Any]) -> dict[str, Any]:
    C = lambda *ks: cite(by_key, *ks)

    title = "A Healthy-Control–Anchored Transcriptomic Classifier Distinguishes Neoplastic From Reactive Eosinophilia"
    short_title = "Transcriptomic Classifier for Eosinophilia"

    key_points = [
        "Within-study healthy-control anchoring overcomes study-label confounding, distinguishing neoplastic from reactive eosinophilia (AUC 0.90).",
        f"Frozen bulk models transfer without retraining to scRNA-seq (AUC {m['sc_base_xgb_auc']:.2f}), detect triple-negative MPN, and track avapritinib response.",
    ]

    abstract = (
        f"Distinguishing neoplastic (HE_N) from reactive (HE_R) eosinophilia remains challenging because peripheral eosinophil counts overlap across allergic, parasitic, autoimmune, and clonal myeloid disorders, and targeted molecular panels miss driver-negative clones. "
        f"Cross-cohort transcriptomic classifiers frequently fail when disease labels coincide with independent studies (study-equals-label confounding), invalidating naive merging and unsupervised batch removal. "
        f"We harmonized {m['n_bulk_cohorts']} public bulk cohorts (n = {m['n_bulk_samples']:,}) spanning reactive eosinophilic diseases, myeloproliferative neoplasms (MPNs), myelofibrosis, inv(16) acute myeloid leukemia (AML-M4Eo), and the 2,096-sample MILE leukemia atlas, alongside {m['n_sc_cohorts']} multi-platform single-cell RNA-sequencing (scRNA-seq) cohorts ({m['n_sc_cells']:,} cells; {m['n_sc_eos_safe']:,} eosinophil-safe QC–rescued cells). "
        f"Within-study healthy-control–anchored robust Z-scaling (M2) coupled with causal eosinophil deconvolution eliminated batch leakage (negative-control healthy-control AUROC, 0.43 vs 0.74 raw) and achieved a strict leak-free nested leave-one-cohort-out AUROC of 0.898 (95% CI, 0.866–0.930; Brier score, 0.074) using a locked 24-gene panel spanning reactive polarization (Module A), clonal tyrosine-kinase proliferation (Module B), and marrow maturation arrest (Module C). "
        f"A platform-free 12-pair k-top-scoring-pairs (k-TSP) rule trained solely on microarrays achieved AUROC 0.907 across 652 blind RNA-seq samples, detected triple-negative MPN (AUROC 0.956–1.000), separated myeloid from lymphoid leukemias in MILE (AUROC 0.881), and resisted oral prednisone and anti–IL-5/IL-5Rα depletion. "
        f"Without retraining, frozen bulk models transferred to untreated scRNA-seq donors (AUROC {m['sc_base_xgb_auc']:.3f}), tracked avapritinib responses in KIT D816V systemic mastocytosis, stratified myelofibrosis survival (log-rank P = 5.8×10⁻⁴), and prioritized flow cytometry (ITGA2B/CD41, SLC7A11, CD177, LAPTM4B vs CCR3, IL5RA, SIGLEC8) and serum ELISA targets (VWA5A, PDGFC, ARG1)."
    )

    intro_paras = [
        f"Persistent hypereosinophilia (absolute eosinophil count ≥ 1.5 × 10⁹/L) spans cytokine-driven reactive eosinophilia (HE_R; asthma, helminthiasis, drug reaction with eosinophilia and systemic symptoms [DRESS], eosinophilic granulomatosis with polyangiitis [EGPA], and lymphocytic-variant hypereosinophilic syndrome [L-HES]) and clonal myeloid/lymphoid neoplasms with eosinophilia (HE_N; tyrosine kinase [TK] fusion–driven MLN-TK, chronic eosinophilic leukemia not otherwise specified [CEL-NOS], inv(16) AML [AML-M4Eo], myeloproliferative neoplasms [MPNs], and advanced systemic mastocytosis with an associated hematologic neoplasm [ASM-AHN]) {C('Valent2023', 'Khoury2022', 'Arber2022', 'Shomali2024', 'Klion2020')}. Early discrimination directly guides therapy: reactive syndromes respond to corticosteroids or anti–IL-5/IL-5Rα biologics, whereas clonal myeloid neoplasms require marrow staging, genomic profiling, and targeted TK inhibitors such as imatinib or avapritinib {C('Cools2003', 'Gotlib2021', 'Shomali2024')}.",
        f"Peripheral eosinophil counts and smear morphology poorly separate HE_R from HE_N, and standard single-gene assays (FIP1L1::PDGFRA FISH and JAK2/CALR/MPL PCR) miss 10% to 15% of clonal cases—so-called triple-negative MPNs or cryptic clonal hypereosinophilia—often labeled idiopathic HES (I-HES) or hypereosinophilia of unknown significance (HE_US) {C('Valent2023', 'Andersen2015', 'Shomali2024')}. Conversely, severe reactive patients frequently undergo unnecessary marrow biopsies or empiric corticosteroids before referral {C('Gadkari2018', 'Klion2020')}. A treatment-resilient peripheral blood transcriptomic classifier capturing convergent clonal reprogramming independent of individual driver mutations could streamline frontline hematologic triage.",
        f"Cross-cohort transcriptomic modeling in rare hematologic diseases faces three pervasive barriers. First, because individual studies recruit either reactive or clonal disorders, study batch coincides with diagnostic label (study-equals-label confounding); naive merging leaks platform variance under random cross-validation, whereas unsupervised empirical Bayes ComBat erases biological signal alongside study intercepts {C('Johnson2007', 'Nygaard2016')}. Second, peripheral blood expression can reflect circulating eosinophil abundance unless deconvolved using causal eosinophil-depletion anchors {C('Nakajima2021', 'Pitlick2026')}. Third, high ribonuclease activity and low unique molecular identifier (UMI) capture cause standard 500-gene single-cell RNA-sequencing (scRNA-seq) filters to discard most authentic human eosinophils {C('Handler2026', 'RodrigoMunoz2025')}.",
        f"Here, we integrated {m['n_bulk_cohorts']} public bulk cohorts (n = {m['n_bulk_samples']:,}) and {m['n_sc_cohorts']} multi-platform scRNA-seq cohorts ({m['n_sc_cells']:,} cells). We benchmarked four normalization strategies under strict nested leave-one-cohort-out (LOCO) validation and a healthy-control negative-control audit; decoupled eosinophil-adjusted signatures into reactive, clonal TK, and marrow maturation-arrest modules anchored to bone marrow maturation and clonal priors {C('Jorssen2024', 'Andersen2015')}; validated zero-retraining transfer across microarrays, RNA-seq, the 18-class MILE atlas {C('Haferlach2010')}, and scRNA-seq; and performed subgroup sensitivity analyses spanning MPN genotypes, myelofibrosis survival {C('Passamonti2010', 'Medeiros2026')}, HE_US prednisone exposure {C('Gadkari2018')}, anti–IL-5 biologics, and avapritinib kinetics {C('Huang2024')}."
    ]

    methods_paras = [
        f"Public cohort curation and QC harmonization. We harmonized {m['n_bulk_cohorts']} public bulk cohorts (n = {m['n_bulk_samples']:,} unique samples; 100% 1:1 alignment; Supplemental Table S1) across Track 1 ({m['n_t1']} whole-blood, granulocyte, PB-MNC, and leukemia cohorts; n = {m['n_t1_samples']:,}) and Track 2 ({m['n_t2']} purified eosinophil, marrow maturation, L-HES T-cell, and clonal TK cohorts; n = {m['n_t2_samples']:,}), plus {m['n_sc_cohorts']} Track 3 scRNA-seq cohorts (10x 3', 10x Flex, Seq-Well/Hive CLX, and BD Rhapsody; {m['n_sc_cells']:,} cells; Supplemental Table S2) {C('Bigler2017', 'AbdelAziz2023', 'Nakajima2021', 'Pitlick2026', 'Li2025', 'Lee2019', 'OShea2018', 'Amsler2026', 'Skov2011', 'Hasselbalch2014', 'Rampal2014', 'Rontauroli2021', 'Medeiros2026', 'Haferlach2010', 'Jorssen2024', 'Barnig2015', 'Gadkari2018', 'Nazaroff2026', 'Nelson2019', 'Agerstam2010', 'Essaghir2010', 'Maroz2014', 'Ravoet2009', 'RodrigoMunoz2025', 'BenBaruchMorgenstern2024', 'Goss2025', 'DoniJayavelu2025', 'Soderlund2023', 'Huang2024', 'Oetjen2018', 'Xie2021', 'Tan2025')}. Controlled-access cohorts were excluded to ensure full open reproducibility. Microarrays were mapped via 7 official GPL tables, RNA-seq counts transformed to log2(CPM + 1), and Salmon ENST counts (GSE287704) summed to GRCh38 HGNC symbols. Two hidden GEO artifacts were remediated: GSE26049 duplicated 90 donors as log2 RMA and linear dChip columns (181 columns), which we deduplicated to the 90 unique RMA profiles; GSE54644 underwent within-study Bolstad quantile normalization (Supplemental Methods).",
        f"Anti-confounding representations and negative-control audit. Eight peripheral blood/granulocyte cohorts with matched healthy controls (5 reactive: GSE69683, GSE207751, GSE313156, GSE137338, GSE122737 [627 disease, 158 HC]; 3 neoplastic: GSE26049, GSE61629, GSE54644 [195 disease, 53 HC]; 1,033 samples × 11,008 common HGNC genes) formed the discovery set; GSE325135 (20/22 non-eosinophilic vasculitis, 2 EGPA) was reserved for stress testing. We built four representations: M0 (raw log2), M1 (unsupervised ComBat {C('Johnson2007')}), M2 (within-study HC-anchored robust Z: Z = [x − median_HC] / [1.4826 × MAD_HC + ε]), and M3 (within-sample percentile rank). Disease-trained classifiers were audited on held-out study-matched HCs (ideal zero-leakage AUROC = 0.50).",
        f"Causal deconvolution, random-effects meta-DE, and feature selection. A 41-gene causal eosinophil score (EOS_Score) anchored to benralizumab (GSE148725) {C('Nakajima2021')} and mepolizumab (GSE334345) {C('Pitlick2026')} depletion plus lineage markers was entered as a within-study covariate (expr ~ is_disease + EOS_Score). Standardized betas were pooled via DerSimonian-Laird random-effects meta-analysis {C('DerSimonian1986')} and partitioned into Modules A, B, and C (BH-FDR < 0.05, |Δ| ≥ 0.35, pairwise consistency ≥ 72%) using GSE229822 {C('Jorssen2024')}, Track 2 TK models, and Andersen et al. priors {C('Andersen2015')}. Intersecting 100× LASSO stability {C('Meinshausen2010')}, 20× Boruta-Shadow RF {C('Kursa2010')}, and mRMR {C('Peng2005')} locked a 24-gene core panel.",
        f"Nested LOCO benchmarking, k-TSP, and sensitivity analyses. Nine classifiers (LASSO, Ridge, ElasticNet, logistic regression, Random Forest, XGBoost, LightGBM, RBF-SVM, and 12-pair k-TSP {C('Tan2005')}) underwent strict nested LOCO validation with all feature selection, scaling, and study-balanced weighting inside training folds, alongside Brier calibration, SHAP {C('Lundberg2017')}, and DCA {C('Vickers2006')}. Microarray-only models were blind-tested on 652 RNA-seq and 750 external non-HC samples. Frozen models were evaluated without retraining across MPN subtypes/genotypes, GSE300470 DIPSS/MPN24/survival (log-rank test) {C('Passamonti2010', 'Medeiros2026')}, MILE (GSE13159, n = 2,096) {C('Haferlach2010')}, GSE111789 HE_US {C('Gadkari2018')}, and reactive strata.",
        f"Single-cell eosinophil-safe QC, zero-retraining transfer, and mechanistic profiling. Per 2026 guidelines {C('Handler2026')}, we compared adaptive eosinophil-safe QC (≥ 150 genes, < 20% mitochondrial reads) against ≥ 500-gene filtering across all {m['n_sc_cohorts']} scRNA-seq cohorts, identifying putative eosinophils via 10 canonical markers. Single-cell module scores used UCell {C('Andreatta2021')}. Donor pseudobulks (summed UMIs → log2-CPM) were standardized against study-matched healthy/BM controls (regularized HC scale floor 0.50) and scored directly by frozen bulk M2-ElasticNet and M2-XGBoost models. Maturation used GSE229822 Stage I–IV projection {C('Jorssen2024')} and CD34+ HSPC–rooted Scanpy diffusion pseudotime (DPT; GSE137864) {C('Haghverdi2016', 'Wolf2018', 'Xie2021')}, complemented by 18 TF regulons, 20 ligand-receptor pairs, and surface/secreted biomarker curation (Supplemental Methods)."
    ]

    results_sections = [
        (
            "HC-anchored scaling eliminates study-equals-label confounding and preserves causal eosinophil-independent clonal signals",
            [
                f"Direct merging of the 8 HC-anchored discovery cohorts (1,033 samples, 11,008 common HGNC genes) confirmed severe study-equals-label confounding (Figure 1; Supplemental Table S3). Under naive log2 merging (M0), principal component analysis (PCA) segregated samples strictly by assay technology and study origin; random 5-fold cross-validation yielded an artifactual AUROC of 1.000, whereas strict LOCO AUROC fell to 0.682 and healthy-control negative-control AUROC reached 0.874, proving severe batch leakage (Figure 1A). Unsupervised empirical Bayes ComBat (M1) collapsed study separation visually but inadvertently removed disease variance alongside study effects, degrading baseline LOCO AUROC to 0.518 (Figure 1B) {C('Nygaard2016')}. By contrast, within-study HC-anchored robust Z-scaling (M2) centered all 211 healthy controls from both arms at the origin, reduced negative-control HC leakage to 0.347 (and 0.426 after feature selection), and lifted full-transcriptome baseline LOCO AUROC to 0.880 (Figure 1C). Global within-sample percentile ranking (M3) improved LOCO AUROC to 0.781 but retained microarray-versus-RNA-seq probe rank drift (HC AUROC 0.971; Figure 1D), demonstrating that rank-based predictors require explicit HC platform-invariance filtering. Notably, remediating GSE26049 duplicate dChip/RMA columns and applying quantile normalization to GSE54644 increased baseline M2 LOCO AUROC from 0.137 to 0.880, underscoring the necessity of raw GEO quality auditing.",
                f"To verify that cross-cohort transcriptional differences were not driven merely by circulating eosinophil counts, we validated our 41-gene causal EOS_Score across two biologic eosinophil-depletion trials (Supplemental Figure S1; Supplemental Table S3). EOS_Score dropped markedly after 4 months of anti–IL-5Rα benralizumab in GSE148725 (n = 41 paired samples; 0.515 to 0.283; Mann-Whitney P = 3.60 x 10^-15) {C('Nakajima2021')} and after anti–IL-5 mepolizumab in GSE334345 (0.870 to 0.818; P = 2.28 x 10^-7) {C('Pitlick2026')}, while showing no correlation with blood eosinophil counts in FACS-purified eosinophils (GSE65239; Spearman rho = 0.15, P = 0.55) {C('Barnig2015')}. Adjusting within-study differential models for EOS_Score produced random-effects meta-DE estimates virtually identical to unadjusted effects across all 11,008 genes (Pearson r = 0.9763; Supplemental Figure S3A-B), confirming that HE_N versus HE_R signatures capture intrinsic cellular reprogramming."
            ]
        ),
        (
            "Biologically constrained meta-DE defines three functional modules and locks a 24-gene core clinical panel",
            [
                f"Eosinophil-adjusted DerSimonian-Laird random-effects meta-analysis identified 1,101 robust differentially expressed genes (BH-FDR < 0.05, |Delta| >= 0.35, cross-study consistency >= 72%; Supplemental Figure S3). Cross-referencing against Track 2 bone marrow maturation (GSE229822) {C('Jorssen2024')} and clonal TK models (GSE15811, GSE15237, GSE56332) {C('Agerstam2010', 'Essaghir2010', 'Maroz2014')} decoupled these genes into three interpretable biological modules: Module A (reactive polarization and peripheral immune activation; 606 genes, including IMP3, CHAT, RHOD, CRCP, LIME1, CCR3, and IL5RA), Module B (clonal proliferation and TK-associated myeloid remodeling; 383 genes, including LAPTM4B, KLHL22, PLXNA2, RANBP10, CTNS, and CDH17), and Module C (bone marrow maturation arrest enriched in healthy BM Stages I–II relative to Stage IV; 112 genes, including VWA5A [Stage I–II vs IV delta +2.98], PDGFC [+1.66], ITGA2B/CD41 [+1.61], PNN [+1.60], SLC7A11 [+1.39], and ATP1B1 [+0.50]). Independently validating somatic and epigenetic priors from Andersen et al. {C('Andersen2015')}, the IHES somatically mutated cadherin CDH17 (Delta = +0.763, FDR = 0.0027, 100% cross-study consistency; Module B) and spliceosome regulator PUF60 (Delta = -0.920, FDR = 0.0041, 93.3% consistency) achieved genome-wide significance, while the hypermethylated locus GSTM5 showed 93.3% consistent elevation (Delta = +0.607).",
                f"Combining 100x study-stratified LASSO stability selection, 20x Boruta-Shadow RF, and mRMR yielded a locked, module-balanced 24-gene core clinical panel (all 24 genes confirmed at Boruta frequency 1.00; Supplemental Figure S4; Supplemental Table S4), led by IMP3, KLHL22, CHAT, LAPTM4B, PDGFC, PNN, SLC7A11, CRCP, ITGA2B, PLXNA2, RHOD, STRAP, LIME1, RANBP10, and VWA5A. In parallel, HC platform-invariance filtering yielded 12 disjoint, scale-free k-TSP clinical gene pairs (Supplemental Table S5) enriched for established myeloid and immunologic markers, including EXOSC4 > ASGR1 (delta 0.834), PRPS1 > IMP3 (0.818), KCNH2 > CRCP (0.768), CD177 (PRV-1) > R3HCC1 (0.753) {C('Temerinac2000')}, ARG1 > MRPS30 (0.728), LAPTM4B > PRKRA (0.722), CYB5R3 > CD247 (0.713), and CA1 > CARM1 (0.692)."
            ]
        ),
        (
            "Strict nested LOCO benchmarking and cross-platform microarray-to-RNA-seq blind validation",
            [
                f"Across all 9 algorithms under strict leak-free nested LOCO cross-validation (8 held-out cohorts; Table 1; Figure 2; Supplemental Table S6), M2 HC-anchored classifiers uniformly outperformed raw and ComBat ablations while maintaining zero healthy-control leakage. M2-LASSO achieved the highest discrimination (AUROC 0.8982; 95% CI, 0.866–0.930; AUPRC 0.8700; balanced accuracy 0.8639; Brier score 0.0737; HC negative-control AUROC 0.4258), closely followed by M2-Logistic Regression (AUROC 0.8747; HC 0.4331), M2-ElasticNet (AUROC 0.8707; HC 0.3882), M2-Ridge (AUROC 0.8645; HC 0.4024), M2-RBF-SVM (0.8562), M2-XGBoost (0.8555; HC 0.3986), M2-LightGBM (0.8546; HC 0.3971), and M2-Random Forest (0.8478; HC 0.3929). By contrast, nested LOCO ElasticNet collapsed on M0 raw data (AUROC 0.6023; HC leakage 0.7418; Brier 0.610) and M1 ComBat (AUROC 0.4949; HC 0.1871). Across individual held-out cohorts, M2-ElasticNet maintained low false-positive probabilities across all 8 healthy-control groups (0.043–0.130) and strong disease accuracy across reactive (GSE122737 100%, GSE137338 100%, GSE69683 97.1%, GSE313156 91.2%, GSE207751 85.7%) and neoplastic (GSE26049 87.0%, GSE61629 72.7%, GSE54644 63.4%) studies.",
                f"SHAP attribution on the locked 24-gene M2-XGBoost classifier confirmed balanced contributions across Modules A (CHAT, IMP3, RHOD, ZNF394, EIF3I, STRAP), B (LAPTM4B, CTNS), and C (PNN, SLC7A11; Supplemental Figure S5A). Nested-LOCO calibration curves tracked the ideal diagonal (Brier 0.083–0.102; Supplemental Figure S5B), and DCA demonstrated sustained positive net clinical benefit over biopsy-all and biopsy-none strategies across threshold probabilities from 0.10 to 0.85 (Supplemental Figure S5C). To test cross-platform deployment without healthy controls, models were trained exclusively on microarrays and blind-tested on 652 independent RNA-seq samples (including GSE300470 myelofibrosis [n = 358] {C('Medeiros2026')} and GSE254098 inv(16) AML-M4Eo vs 7 reactive RNA-seq cohorts) and 750 external non-HC samples (adding pediatric U-BIOPRED GSE123750 [n = 216] {C('AbdelAziz2023')} and MF granulocytes GSE159514 [n = 114] {C('Rontauroli2021')}). The platform-free 12-pair k-TSP rule achieved AUROC 0.9069 on blind RNA-seq and AUROC 0.9911 across all 750 non-HC external samples (100% accuracy in GSE123750, GSE159514, GSE300470, and GSE254098; Supplemental Figure S6A; Supplemental Table S7)."
            ]
        ),
        (
            "Subgroup sensitivity across MPN genotypes, triple-negative disease, myelofibrosis survival, and the 18-class MILE hematologic spectrum",
            [
                f"Granular MPN stratification across 5 independent cohorts (n = 720 MPN samples plus 53 matched HCs; Figure 3; Supplemental Table S8A) revealed biologically coherent sensitivity gradients. Under strict nested LOCO M2-LASSO across GSE26049, GSE61629, and GSE54644 {C('Skov2011', 'Hasselbalch2014', 'Rampal2014')}, pooled discrimination was highest in polycythemia vera (PV; n = 90; AUROC 0.9462 vs reactive, 0.9602 vs matched HC; sensitivity 84.4%) and primary myelofibrosis (PMF; n = 31; AUROC 0.8971 vs reactive, 0.9227 vs HC; sensitivity 83.9%; untreated GSE61629 PMF 1.000), and remained robust in essential thrombocythemia (ET; n = 74; AUROC 0.8405 vs reactive, 0.8618 vs HC; sensitivity 64.9%; Figure 3A). Quantitative genotyping in GSE54644 granulocytes uncovered a monotonic JAK2V617F allele-dosage response (Spearman rho = 0.54; Figure 3B): mean neoplastic probability rose stepwise from normal granulocytes (0.111) to triple-negative/JAK2-WT (0.360, AUROC 0.644 vs HC), CALR-mutant (0.530, AUROC 0.753), JAK2V617F-heterozygous (0.725, AUROC 0.927 vs reactive), and JAK2V617F-homozygous MPN (0.886, AUROC 0.991 vs reactive, sensitivity 92.0%), with TET2 co-mutations further elevating detection (AUROC 0.962). Critically, in both external blind MF cohorts, the frozen transcriptomic classifier detected triple-negative (JAK2-/CALR-/MPL-) MPN with high accuracy—achieving AUROC 1.0000 in GSE159514 (n = 18 TN; sensitivity 88.9% at 0.50 cutoff) and AUROC 0.9556 in GSE300470 (n = 29 TN)—alongside JAK2V617F (0.991–1.000), CALR Type 1/2 (0.972–1.000), and MPL (0.990–1.000; Figure 3B). Early prefibrotic PMF in GSE300470 (n = 28) retained strong rank separation (AUROC 0.865) but showed lower fixed-cutoff mean probability (0.378 vs 0.588 in overt PMF), indicating that early prefibrotic disease requires platform-calibrated cutoffs.",
                f"In GSE300470 (n = 358 MF patients; 172 deaths) {C('Medeiros2026')}, Module C (bone marrow immature axis) correlated strongly with clinical DIPSS risk category {C('Passamonti2010')} (Spearman rho = 0.378, P = 1.39 x 10^-13) and the published MPN24 molecular risk score (rho = 0.489, P = 6.63 x 10^-23; Figure 3C) and independently stratified overall survival (median split log-rank chi2 = 11.83, P = 5.84 x 10^-4; Figure 3D). Even stronger prognostic stratification was observed for the GSE229822-derived healthy marrow Stage I–II signature (DIPSS rho = 0.428, P = 2.15 x 10^-17; MPN24 rho = 0.574, P = 9.84 x 10^-33; overall survival log-rank chi2 = 14.25, P = 1.60 x 10^-4) and frozen k-TSP probability (log-rank chi2 = 11.51, P = 6.93 x 10^-4), whereas reactive Module A showed zero association with DIPSS (rho = 0.018, P = 0.74) or survival (P = 0.80; Supplemental Table S8B).",
                f"To define hematologic lineage specificity and specimen-compartment boundaries, we applied frozen bulk models without retraining to all 18 WHO classes of the MILE study (GSE13159, n = 2,096; 1,556 bone marrow and 540 peripheral blood samples; Figure 4; Supplemental Table S9) {C('Haferlach2010')}. Frozen signatures cleanly separated myeloid neoplasms (n = 824: AML-M4Eo inv(16), CML, MDS, and other AML) from lymphoid leukemias (n = 1,198: CLL and 8 ALL subtypes), achieving AUROC 0.8814 with Net Module Score, AUROC 0.8365 with BM-anchored M2-ElasticNet, and AUROC 0.7515 with k-TSP (Figure 4A-B). Against external reactive whole blood (GSE123750), frozen k-TSP separated MILE AML-M4Eo inv(16) (n = 28; AUROC 0.9988) and CML (n = 76; AUROC 0.9999) with near-perfection. Within MILE bone marrow, M2-XGBoost distinguished myeloid neoplasms from healthy BM (AUROC 0.7062; MDS 0.6855; AML-M4Eo 0.6506) with equivalent calibration across BM and PB specimens (mean M2-ENet 0.068 vs 0.069). Crucially, however, healthy bone marrow itself scored high on peripheral-blood–trained unanchored k-TSP (mean 0.821; Figure 4C) owing to physiological marrow expression of immature Module C genes—establishing an explicit clinical deployment guardrail that unanchored k-TSP must be restricted to peripheral blood/PBMC and never applied directly to bone marrow aspirates without BM-HC anchoring."
            ]
        ),
        (
            "Robustness to acute corticosteroids, anti–IL-5 biologics, extreme eosinophilia counts, and reactive clinical/demographic strata",
            [
                f"Clinical stress testing across grey-zone HE_US, Track 2 purified eosinophils, and diverse reactive subgroups confirmed exceptional specificity (Supplemental Figures S6-S7; Supplemental Table S10). In GSE111789 (3 HE_US patients sampled at 0, 30, 60, and 120 minutes after 1 mg/kg oral prednisone) {C('Gadkari2018')}, glucocorticoid receptor (NR3C1) target genes rose dramatically (FKBP5 +2.7 to +5.6 log2-fold [6- to 49-fold]; TSC22D3 +1.2 to +1.7 log2-fold), yet frozen k-TSP scores remained invariant (0.374 across all timepoints in Patients 1 and 2; 0.279 to 0.374 in Patient 3; Supplemental Figure S7A). Projecting all 13 Track 2 cohorts onto the GSE229822 maturation axis produced a platform-invariant developmental ladder (Supplemental Figure S7B): every clonal TK/precursor model arrested at Stage I (BCR::ABL1 1.25, BCR::FGFR1 1.28, ZMYM2::FGFR1 1.28, FIP1L1::PDGFRA+ EOL-1 1.33, EOL-1 JUN/ATF3 knockout [GSE287704] 1.32–1.34, GATA1s 1.36; imatinib 4-hour exposure reduced EOL-1 STAT5B regulon activity from 0.738 to 0.582), whereas all purified reactive eosinophils (GSE65239 3.73; E0/E1/E2 and IL-4/13/33 polarized 3.47–3.79) and all 3 HE_US patients (3.83–3.85) resided firmly in terminal Stage IV maturity. Aberrant CD3-CD4+ T cells from premalignant and T-lymphoma L-HES (GSE12079) {C('Ravoet2009')} remained on the non-myeloid side (k-TSP 0.173–0.201), consistent with WHO classification of L-HES as cytokine-driven secondary eosinophilia.",
                f"Across an 80-fold dynamic range of peripheral blood eosinophil counts (100 to 8,050 cells/mm3 across GSE65239 purified multi-etiology HE_R and GSE122737 whole-blood hookworm infection {C('Barnig2015', 'OShea2018')}), reactive eosinophilia showed zero false-positive drift (hookworm k-TSP rho = -0.15; GSE65239 Rank-ENet 0.0000–0.0003 across asthma, aspergillosis, parasitosis, and dermatoses; Supplemental Figure S7C). Notably, FACS-purified single-lineage eosinophils in GSE65239 shifted whole-blood k-TSP baselines upward (including healthy eosinophils, 0.736) due to absence of whole-blood lymphocyte/monocyte denominator genes (CD247, ASGR1), confirming that whole-blood k-TSP requires unfractionated blood/PBMC specimens. Finally, specificity remained 97.5% to 100% across adult asthma severity, smoking, sex, and ancestry (GSE69683), pediatric preschool/school-age asthma and wheeze (GSE123750, 100%), Schistosoma kinetics weeks 4 to 20 (GSE313156), vasculitis subtypes including EGPA (GSE325135), and anti–IL-5Rα benralizumab (GSE148725) and anti–IL-5 mepolizumab (GSE334345) cohorts regardless of ACT, FEV1, GETE, or exacerbation responder status (Supplemental Figure S7D)."
            ]
        ),
        (
            "Zero-retraining transfer to 10 multi-platform scRNA-seq cohorts tracks avapritinib responses and validates developmental arrest and translational targets",
            [
                f"Across {m['n_sc_cohorts']} independent scRNA-seq cohorts spanning 4 chemistries ({m['n_sc_cells']:,} non-empty cells; Supplemental Table S2), eosinophil-safe QC (>= 150 genes, < 20% mitochondrial reads) {C('Handler2026')} rescued {m['n_sc_eos_safe']:,} putative eosinophils versus {m['n_sc_eos_strict']:,} under conventional 500-gene filtering (+{m['eos_gain_pct']:.1f}% overall; Supplemental Figure S2). Rescue was most pronounced in fragile purified and microwell/probe-based datasets: BD Rhapsody purified blood eosinophils in E-MTAB-14010 ({m['em_donors']} donors, {m['em_cells']:,} cells; highest canonical purity at {m['em_clc']:.1f}% CLC+ and {m['em_il5ra']:.1f}% IL5RA+) increased from {m['em_eos_strict']:,} to {m['em_eos_safe']:,} eosinophils (+{m['em_gain_pct']:.1f}%), Seq-Well EoE eosinophils (GSE256088) rose +186.5%, 10x Flex airway eosinophils (GSE299751) rose +133.2%, and optimized asthma blood eosinophils (GSE276583) rose +37.8% {C('RodrigoMunoz2025', 'BenBaruchMorgenstern2024', 'DoniJayavelu2025', 'Goss2025')}.",
                f"Mirroring the bulk ablation, unanchored cross-chemistry scRNA-seq pooling failed (AUROC 0.270) owing to an 8-fold capture-depth gap between 10x 3' leukocytes and low-UMI purified eosinophils (Supplemental Figure S8). Conversely, within-study HC-anchored UCell scoring separated clonal from reactive putative eosinophils (Supplemental Figure S9C): net neoplastic index increased in systemic mastocytosis BM (GSE222830 vs GSE120221 healthy BM, +0.0426) {C('Soderlund2023', 'Oetjen2018')} and in GSE249445 CMML (+0.0254) and KIT D816V ASM-AHN (+0.0179) vs matched healthy WBCs {C('Huang2024')}, while remaining negative or neutral relative to matched controls in reactive asthma (GSE276583 moderate asthma -0.0038; E-MTAB-14010 -0.0109 vs -0.0110 HC) and active cardiac DRESS flare vs remission (GSE303872 -0.0234). Applying frozen bulk M2 models without retraining to HC-anchored donor pseudobulks across all 5 controlled scRNA-seq cohorts (n = {m['sc_n_all']} donors: {m['sc_n_neo']} neoplastic vs {m['sc_n_reac']} reactive; Figure 5; Table 1; Supplemental Table S11) yielded AUROC {m['sc_all_xgb_auc']:.4f} (AUPRC {m['sc_all_xgb_auprc']:.4f}) for M2-XGBoost and AUROC {m['sc_all_enet_auc']:.4f} (AUPRC {m['sc_all_enet_auprc']:.4f}) for M2-ElasticNet, with 100% specificity ({m['sc_n_reac']}/{m['sc_n_reac']} reactive donors negative across 10x, Seq-Well, and BD Rhapsody, including all 3 E-MTAB-14010 asthma donors at probabilities 0.001–0.011).",
                f"Granular inspection of GSE249445 clinical annotations {C('Huang2024')} revealed two major translational insights (Figure 5A-C). First, restricting neoplastic samples to untreated baseline whole WBCs and BM (excluding post-avapritinib T2/T3 samples and granulocyte-depleted CMML preparations; n = {m['sc_base_n']} donors) elevated zero-retraining Bulk-to-scRNA-seq AUROC to {m['sc_base_xgb_auc']:.4f} (AUPRC {m['sc_base_xgb_auprc']:.4f}) for M2-XGBoost and {m['sc_base_enet_auc']:.4f} (AUPRC {m['sc_base_enet_auprc']:.4f}) for M2-ElasticNet. Second, 4 of 4 KIT D816V ASM-AHN patients exhibited sharp neoplastic probability declines from pre-treatment (T1) to on-avapritinib (T2; mean M2-XGBoost 0.139 to 0.034 [-75.4%]; M2-ElasticNet 0.138 to 0.033 [-76.2%]), and Patient 4 accurately tracked subsequent clonal rebound at T3 (M2-ElasticNet 0.452 -> 0.056 -> 0.235; M2-XGBoost 0.273 -> 0.086 -> 0.196; Figure 5B). Furthermore, whole-WBC CMML1 scored an order of magnitude higher (M2-ElasticNet 0.123, M2-XGBoost 0.124) than Ficoll granulocyte-depleted CMML2 MNCs (0.010 / 0.011; -91%) and sorted CD14+ CMML3 monocytes (M2-ElasticNet 0.007; -94%), proving that retaining peripheral granulocytes is critical for diagnostic sensitivity.",
                f"Finally, projecting all {m['n_sc_cohorts']} scRNA-seq cohorts onto GSE229822 Stages I–IV reproduced a strictly monotonic maturation hierarchy (Supplemental Figure S10; Supplemental Table S11): healthy BM HSPCs (GSE137864, 1.442) and adult BM (GSE120221, 2.368) progressed through left-shifted neoplastic SM BM (2.960) and neoplastic ASM-AHN/CMML WBCs (3.328–3.332 vs matched healthy WBCs 3.363) to mature reactive eosinophils in DRESS/EoE (3.349–3.432), BD Rhapsody blood eosinophils (E-MTAB-14010, 3.507–3.532; DPT 0.887–0.901), asthma blood eosinophils (GSE276583, 3.552–3.565), and airway eosinophils (GSE299751, 3.575). Cross-modality TF regulon analysis confirmed concordant neoplastic activation of GATA2 (bulk Cohen d = +1.46, FDR = 5.1 x 10^-40), GATA1 (+1.38), CEBPE (+0.75), STAT5B (+0.65), and E2F1 (+0.24), contrasting with reactive enrichment of STAT6 (-0.57, FDR = 5.1 x 10^-11) and NFKB1 (-0.42; Figure 6A). Microenvironment ligand-receptor profiling highlighted neoplastic MIF->CD74 (+0.702), CSF2->CSF2RB (+0.191), TGFB1->TGFBR1 (+0.149), CSF1->CSF1R (+0.063), LGALS9->HAVCR2 (+0.054), CXCL12->CXCR4 (+0.041), and KITLG->KIT (+0.022) signaling versus reactive OSM->OSMR (-0.061), CCL24/26->CCR3 (-0.042/-0.034), and IL33->IL1RL1 (-0.013; Figure 6B). Integrating subcellular localization with dual-modality concordance prioritized a 6-color clinical flow cytometry panel (neoplastic-up ITGA2B/CD41, SLC7A11/xCT, LAPTM4B, CD177/PRV-1, ATP1B1, CA1 vs reactive-up CCR3, IL5RA, SIGLEC8, LIME1, ASGR1) and three serum ELISA candidates (VWA5A, PDGFC, ARG1; Figure 6C; Supplemental Table S12)."
            ]
        ),
    ]

    discussion_paras = [
        f"In this multi-cohort bulk and single-cell transcriptomic study spanning {m['n_bulk_samples']:,} bulk samples and {m['n_sc_cells']:,} single cells across 40 public datasets, we establish both a generalizable methodological framework for study-confounded rare hematologic diseases and a biologically interpretable 24-gene/12-pair classifier that distinguishes neoplastic from reactive eosinophilia across assay platforms and single-cell chemistries. Our work directly addresses the central diagnostic bottleneck in hypereosinophilic syndromes: separating clonal myeloid proliferation from benign reactive polarization using peripheral blood prior to invasive marrow procedures or when routine single-gene mutation assays return negative {C('Valent2023', 'Shomali2024')}.",
        f"A major methodological contribution of this study is the empirical demonstration of a unifying anti-confounding principle across bulk microarrays, bulk RNA-seq, and multi-chemistry scRNA-seq. Whenever rare diagnostic classes are recruited in separate cohorts, naive pooling leaks technical variance and unsupervised ComBat destroys biological signal—confirming theoretical warnings {C('Nygaard2016')} at multi-thousand-sample scale. Anchoring each cohort to a small set of assay-matched healthy controls (M2) eliminates platform intercepts without touching disease labels, unlocking both strict nested LOCO discrimination (AUROC 0.898, HC leakage 0.426) and zero-retraining bulk-to-scRNA-seq transfer (AUROC {m['sc_base_xgb_auc']:.3f} in untreated baseline donors). Equally critical for eosinophil single-cell genomics, our 10-cohort audit validates 2026 consensus guidelines {C('Handler2026')} by showing that standard 500-gene filtering destroys nearly two-thirds of authentic BD Rhapsody human blood eosinophils in E-MTAB-14010 {C('RodrigoMunoz2025')}, whereas adaptive 150-gene QC rescues {m['n_sc_eos_safe']:,} eosinophils (+{m['eos_gain_pct']:.1f}%) while preserving biological fidelity.",
        f"From a clinical hematology perspective, four findings carry immediate translational relevance. First, because our signature captures convergent downstream clonal states (GATA2/GATA1/STAT5B activation and bone marrow maturation left-shift) rather than a single driver lesion, it robustly detects triple-negative MPN (AUROC 0.956–1.000) that routinely escapes targeted JAK2/CALR/MPL/FIP1L1::PDGFRA panels. Second, the classifier is unaffected by acute oral prednisone exposure (despite 6- to 49-fold glucocorticoid target induction), anti–IL-5/IL-5Rα biologic eosinophil depletion, demographic covariates, or an 80-fold span of peripheral eosinophil counts, addressing real-world referral confounding. Third, the bone marrow maturation-arrest axis (Module C and GSE229822 Stage I–II signature) extends utility beyond diagnosis to clinical risk stratification and overall survival prediction in myelofibrosis (P = 1.6 x 10^-4), while frozen bulk models dynamically track avapritinib responses and clonal relapse in ASM-AHN {C('Huang2024')}. Fourth, our MILE (n = 2,096) and CMML specimen sensitivity analyses define concrete clinical laboratory guardrails: whole blood preserving granulocytes must be used (Ficoll MNC depletion attenuates clonal signal by >90%), unanchored k-TSP must be restricted to peripheral blood rather than bone marrow aspirates (where physiological marrow immaturity elevates Module C), and lymphoid L-HES remains on the non-myeloid side, requiring concurrent T-cell immunophenotyping and TCR clonality testing {C('Ravoet2009')}.",
        f"Several limitations warrant transparent consideration. First, because open public repositories lack large primary CEL-NOS and FIP1L1::PDGFRA+ mature eosinophil head-to-head transcriptomes—and we deliberately restricted this study to 100% open public datasets—our bulk neoplastic discovery arm relied on primary MPN/MF, AML-M4Eo, CML/MDS, and SM/ASM-AHN myeloid proxies cross-anchored to clonal TK models and Andersen et al. purified eosinophil clonal priors {C('Andersen2015')}; true sensitivity in isolated mature-appearing CEL-NOS requires prospective testing. Second, sensitivity attenuated in indolent low-allele-burden JAK2-WT ET (LOCO AUROC 0.644 vs matched HC) and early prefibrotic PMF under fixed cutoffs, indicating that very early clonal disease warrants longitudinal monitoring. Third, although 10 scRNA-seq cohorts were harmonized, HC-anchored donor pseudobulk transfer involved {m['sc_n_all']} donor profiles (including longitudinal samples from 4 ASM-AHN patients) without single-cell somatic genotyping to resolve mutant versus wild-type eosinophils within the same patient. Fourth, grey-zone HE_US (GSE111789, n = 3) and EGPA (GSE325135, n = 2) sample sizes were small, and our prioritized flow cytometry (ITGA2B/CD41, SLC7A11, LAPTM4B, CD177 vs CCR3, IL5RA, SIGLEC8) and serum ELISA (VWA5A, PDGFC, ARG1) targets require direct protein-level validation. Future prospective multicenter STARD-compliant clinical trials incorporating 10 to 15 local assay-matched healthy controls alongside suspected HE_R, MLN-TK, CEL-NOS, L-HES, and I-HES patients can directly test our frozen models and candidate 6-color flow/ELISA panel for routine hematology deployment."
    ]

    # Word count audit (Introduction + Methods + Results + Discussion)
    body_text = "\n\n".join(
        intro_paras
        + methods_paras
        + [p for _, ps in results_sections for p in ps]
        + discussion_paras
    )
    # Strip EndNote temporary citations when counting prose words (standard journal practice)
    prose_no_cites = re.sub(r"\{[^}]+\}", "", body_text)
    abs_no_cites = re.sub(r"\{[^}]+\}", "", abstract)
    body_wc = len(re.findall(r"\b\S+\b", prose_no_cites))
    abs_wc = len(re.findall(r"\b\S+\b", abs_no_cites))

    table1_rows = [
        ["Study Stage / Validation Tier", "Cohorts (n)", "Samples / Donors", "Model / Representation", "Primary Metric (95% CI / Detail)", "Specificity / Guardrail Check"],
        ["HC-Anchored Discovery (Nested LOCO)", "8 (5 HE_R, 3 HE_N)", "822 Dis + 211 HC", "M2-LASSO (24-gene core)", "LOCO AUROC 0.898 (0.866–0.930); AUPRC 0.870; Brier 0.074", "HC Neg-Ctrl AUROC 0.426 (zero leakage)"],
        ["Cross-Platform Blind (Array -> RNA-seq)", "9 RNA-seq cohorts", "652 blind samples", "Platform-free k-TSP (12 pairs)", "Blind RNA-seq AUROC 0.907 (Rank-XGB 0.857)", "Anti-IL5R/IL5 invariant (0.172 -> 0.174)"],
        ["External Non-HC Validation (Array + RNA-seq)", "6 external cohorts", "750 external samples", "Frozen k-TSP (12 pairs)", "External AUROC 0.991 (Pediatric Asthma & MF 100%)", "Zero drift across 80x blood eos (100–8,050/mm3)"],
        ["MPN Subtype & Triple-Negative Sensitivity", "5 MPN/MF cohorts", "720 MPN + 53 HC", "M2-LASSO (LOCO) / Frozen k-TSP", "PV 0.946; PMF 0.897; ET 0.841; Triple-Neg MF 0.956–1.000", "JAK2V617F zygosity rho=0.54; Module C OS P=5.8e-4"],
        ["MILE 18-Class Hematologic Specificity", "GSE13159 (MILE)", "2,096 (824 Mye, 1,198 Lym, 74 BM)", "Frozen M2-ENet / NetMod / k-TSP", "Myeloid vs Lymphoid AUROC 0.881; AML-M4Eo vs HE_R 0.999", "Healthy BM k-TSP 0.821 -> k-TSP restricted to PB"],
        ["Zero-Retraining Bulk -> scRNA-seq Transfer", "5 HC-anchored (of 10 scRNA)", f"{m['sc_n_all']} all / {m['sc_base_n']} untreated WBC/BM", "Frozen Bulk M2-XGBoost / M2-ENet", f"All AUC {m['sc_all_xgb_auc']:.3f}; Untreated WBC/BM AUC {m['sc_base_xgb_auc']:.3f} (AUPRC {m['sc_base_xgb_auprc']:.3f})", f"100% reactive spec ({m['sc_n_reac']}/{m['sc_n_reac']}); 4/4 avapritinib drop"],
    ]

    main_fig_legends = [
        ("Figure 1", "Cross-cohort anti-confounding ablation across 8 healthy-control–anchored discovery cohorts (n = 1,033 samples, 11,008 common HGNC genes).",
         "Principal component analysis (PCA) comparing naive log2 merging (M0, panel A), unsupervised empirical Bayes ComBat (M1, panel B), within-study healthy-control–anchored robust Z-scaling (M2, panel C), and global within-sample percentile ranking (M3, panel D). Colors denote study arm and healthy-control (HC) status; shapes distinguish microarray versus RNA-seq platforms. M0 exhibits severe platform/study clustering (HC negative-control leakage AUROC = 0.874), M1 collapses disease signal (baseline LOCO AUROC = 0.518), whereas M2 centers all HCs from both arms at the origin (HC leakage = 0.347; baseline LOCO AUROC = 0.880)."),
        ("Figure 2", "Strict leak-free nested leave-one-cohort-out (LOCO) 9-algorithm benchmark and healthy-control negative-control leakage audit.",
         "(A) Nested LOCO ROC curves distinguishing neoplastic (HE_N, n = 195) from reactive (HE_R, n = 627) disease samples with feature selection, scaling, and study-balanced weighting confined strictly inside each training fold. (B) Negative-control leakage ROC testing disease-trained models on held-out study-matched healthy controls (HC_neoplastic-study vs HC_reactive-study; ideal unconfounded AUROC = 0.50). (C) Comparative summary of all 9 algorithms on M2, M3, and M0/M1 ablations annotated with nested LOCO AUROC and HC negative-control AUROC."),
        ("Figure 3", "MPN clinical subtype sensitivity, JAK2V617F gene-dosage gradient, triple-negative detection, DIPSS risk correlation, and myelofibrosis overall survival.",
         "(A) Strict nested LOCO out-of-fold M2-LASSO probabilities across pooled reactive cohorts, matched MPN HCs, ET (n = 74), PV (n = 90), and PMF/MF (n = 31), annotated with AUROC versus reactive cohorts. (B) Driver mutation and quantitative JAK2V617F zygosity dose-response in GSE54644 granulocytes (Spearman rho = 0.54) alongside frozen k-TSP external validation across JAK2V617F, CALR, MPL, and triple-negative (TN) MPN in GSE159514 (TN AUROC = 1.000) and GSE300470 (TN AUROC = 0.956). (C) Correlation of Module C (bone marrow immature axis) with DIPSS risk category (rho = 0.378, P = 1.4 x 10^-13) and MPN24 score (rho = 0.489) in GSE300470 (n = 358). (D) Kaplan-Meier overall survival in GSE300470 (172 deaths) stratified by median Module C score (Mantel-Haenszel log-rank chi2 = 11.83, P = 5.84 x 10^-4)."),
        ("Figure 4", "MILE (GSE13159, n = 2,096) 18-class WHO hematologic malignancy lineage specificity and compartment evaluation.",
         "(A) Zero-retraining frozen M2-ElasticNet log-odds (anchored to MILE healthy bone marrow controls, n = 74) across all 18 WHO leukemia classes showing consistent elevation of myeloid neoplasms (AML, MDS, CML) above lymphoid leukemias (ALL, CLL). (B) ROC curves evaluating AML-M4Eo inv(16) versus external reactive whole blood (k-TSP AUROC = 0.999), myeloid (n = 824) versus lymphoid (n = 1,198) lineage specificity (Net Module AUROC = 0.881; M2-ElasticNet AUROC = 0.836), and myeloid subtypes versus healthy BM (M2-XGBoost AUROC = 0.706). (C) Heatmap of mean classifier probabilities and Modules A, B, and C across lineage groups, demonstrating physiological Module C elevation in healthy BM (unanchored k-TSP = 0.82) that defines the peripheral-blood deployment guardrail."),
        ("Figure 5", f"Zero-retraining cross-modality Bulk-to-scRNA-seq validation (n = {m['sc_n_all']} HC-anchored donors), avapritinib longitudinal kinetics, CMML specimen dependency, and E-MTAB-14010 validation.",
         f"(A) Zero-retraining Bulk-to-scRNA-seq ROC comparing all HC-anchored donors (n = {m['sc_n_all']}; M2-XGBoost AUROC = {m['sc_all_xgb_auc']:.3f}) versus untreated baseline whole-WBC/BM sensitivity (n = {m['sc_base_n']}; M2-XGBoost AUROC = {m['sc_base_xgb_auc']:.3f}, M2-ElasticNet AUROC = {m['sc_base_enet_auc']:.3f}). (B) Longitudinal tracking of 4 KIT D816V ASM-AHN patients in GSE249445 across pre-avapritinib (T1) and post-avapritinib (T2, T3) timepoints showing universal T1-to-T2 declines and Patient 4 clonal relapse at T3, alongside CMML1 whole-WBC versus granulocyte-depleted CMML2 MNC and CD14+ CMML3 monocyte bars. (C) Donor-level M2-XGBoost blind predictions across all reactive (including BD Rhapsody E-MTAB-14010 asthma eosinophils) and neoplastic subgroups. (D) Single-cell putative eosinophil UCell Net Neoplastic Index across all 10 multi-platform cohorts."),
        ("Figure 6", "Cross-modality transcription factor regulons, microenvironment ligand-receptor signaling, and prioritized translational flow cytometry and serum ELISA biomarkers.",
         "(A) Differential activity of 18 curated hematopoietic, eosinophil, and oncogenic TF regulons (bulk M2 Cohen d; checkmarks indicate directional concordance in Track 3 scRNA-seq), highlighting neoplastic GATA2, GATA1, CEBPE, STAT5B, and E2F1 versus reactive STAT6 and NFKB1. (B) Microenvironment ligand-receptor communication index across reactive, healthy, healthy BM reference, and neoplastic scRNA-seq niches. (C) Prioritized plasma-membrane (flow cytometry) and secreted (serum ELISA) clinical biomarkers ranked by eosinophil-adjusted Meta-DE effect size."),
    ]

    supp_fig_legends = [
        ("Figure S1", "Scale-free activity heatmap of 20 curated eosinophil, cytokine, maturation, and clonal myeloid biological axes across discovery and Track 2 cohorts."),
        ("Figure S2", f"Eosinophil-safe adaptive QC (>= 150 genes, < 20% mitochondrial reads) versus strict 500-gene filtering across all {m['n_sc_cohorts']} multi-platform scRNA-seq cohorts, rescuing {m['n_sc_eos_safe']:,} putative eosinophils (+{m['eos_gain_pct']:.1f}%, including +{m['em_gain_pct']:.1f}% in BD Rhapsody E-MTAB-14010 with {m['em_clc']:.1f}% CLC+ purity)."),
        ("Figure S3", "Eosinophil-adjusted DerSimonian-Laird random-effects Meta-DE volcano plot, unadjusted-versus-adjusted effect concordance (r = 0.976), and Track 2 functional decoupling into Modules A (606), B (383), and C (112)."),
        ("Figure S4", "Multi-algorithm stability selection (100x LASSO bootstrap, 20x Boruta-Shadow RF, mRMR) and per-study effect-size heatmap of the locked 24-gene core clinical panel."),
        ("Figure S5", "SHAP feature attributions for the top 15 core genes, nested-LOCO probability calibration curves with Brier scores, and clinical decision curve analysis (DCA) across threshold probabilities 0.05 to 0.85."),
        ("Figure S6", "Microarray-trained cross-platform blind validation across 11 external RNA-seq and microarray cohorts (k-TSP RNA-seq AUROC = 0.907; non-HC external AUROC = 0.991), GSE111789 HE_US trajectories, and anti–IL-5Rα/anti–IL-5/EGPA stress tests."),
        ("Figure S7", "HE_US patient-level invariance to acute oral prednisone despite 6- to 49-fold FKBP5 induction, Track 2 developmental maturation ladder (Stage I clonal TK arrest vs Stage IV mature HE_R/HE_US), zero false-positive drift across 80-fold blood eosinophil counts (100–8,050/mm3), and reactive clinical/demographic/biologic-responder specificity."),
        ("Figure S8", "Single-cell UCell Net Neoplastic Index across all cells, putative eosinophils, and 2D Module A versus Module B+C transcriptional state space in all 10 scRNA-seq cohorts."),
        ("Figure S9", f"Updated 10-cohort HC-anchored Bulk-to-scRNA-seq blind transfer ROC (n = {m['sc_n_all']} all vs n = {m['sc_base_n']} untreated baseline), donor-level scores including all 6 E-MTAB-14010 donors, and within-study single-cell putative eosinophil UCell shifts."),
        ("Figure S10", "Integrated bone marrow–to–peripheral blood UMAP, Scanpy diffusion pseudotime (DPT) module transitions rooted at CD34+ BM HSPCs, and strictly monotonic GSE229822 Stage I–IV maturation projection across all 10 scRNA-seq cohorts."),
    ]

    SUP_MAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")

    def polish(text: str) -> str:
        # Preserve EndNote {...} tokens verbatim while polishing scientific typography outside braces
        parts = re.split(r"(\{[^}]+\})", text)
        out = []
        for idx_p, part in enumerate(parts):
            if idx_p % 2 == 1:
                out.append(part)
                continue
            s = part
            s = re.sub(r"\s*x\s*10\^(-?\d+)", lambda mo: " × 10" + mo.group(1).translate(SUP_MAP), s)
            s = s.replace("P=5.8e-4", "P = 5.8×10⁻⁴")
            s = s.replace("|Delta|", "|Δ|").replace("(Delta =", "(Δ =").replace(" delta ", " Δ ").replace(" (delta ", " (Δ ")
            s = s.replace(" >= ", " ≥ ").replace("(>= ", "(≥ ").replace(" <= ", " ≤ ").replace("(<= ", "(≤ ")
            s = s.replace(" -> ", " → ").replace("->", "→")
            s = s.replace("rho =", "ρ =").replace("rho=", "ρ = ")
            s = s.replace("chi2 =", "χ² =")
            s = re.sub(r"\b(\d+)x\b", r"\1×", s)
            s = s.replace("cells/mm3", "cells/mm³").replace("/mm3)", "/mm³)")
            out.append(s)
        return "".join(out)

    abstract = polish(abstract)
    intro_paras = [polish(p) for p in intro_paras]
    methods_paras = [polish(p) for p in methods_paras]
    results_sections = [(polish(h), [polish(p) for p in ps]) for h, ps in results_sections]
    discussion_paras = [polish(p) for p in discussion_paras]
    table1_rows = [[polish(c) for c in row] for row in table1_rows]
    main_fig_legends = [(a, polish(b), polish(c)) for a, b, c in main_fig_legends]
    supp_fig_legends = [(a, polish(b)) for a, b in supp_fig_legends]

    return {
        "title": title,
        "short_title": short_title,
        "key_points": key_points,
        "abstract": abstract,
        "intro_paras": intro_paras,
        "methods_paras": methods_paras,
        "results_sections": results_sections,
        "discussion_paras": discussion_paras,
        "table1_rows": table1_rows,
        "main_fig_legends": main_fig_legends,
        "supp_fig_legends": supp_fig_legends,
        "body_wc": body_wc,
        "abs_wc": abs_wc,
    }


# ---------------------------------------------------------------------------
# 5. Word (.docx) Styling Helpers (ASH Blood Submission Standard)
# ---------------------------------------------------------------------------
def set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_margins(cell: Any, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m_name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m_name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_numbers(doc: docx.Document) -> None:
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = p.add_run("Page ")
        run.font.name = "Times New Roman"
        run.font.size = Pt(9)
        fld1 = OxmlElement("w:fldSimple")
        fld1.set(qn("w:instr"), "PAGE")
        p._p.append(fld1)


def add_heading_blood(doc: docx.Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.bold = True
    if level == 1:
        r.font.size = Pt(13)
        r.font.color.rgb = ASH_CRIMSON
    else:
        r.font.size = Pt(11.5)
        r.font.color.rgb = DARK_GRAY


def add_body_para(doc: docx.Document, text: str, double_space: bool = True, italic: bool = False, font_pt: float = 11.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 2.0 if double_space else 1.15
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(font_pt)
    r.italic = italic


def add_styled_table(doc: docx.Document, rows: list[list[str]], caption: str) -> None:
    pcap = doc.add_paragraph()
    pcap.paragraph_format.space_before = Pt(10)
    pcap.paragraph_format.space_after = Pt(4)
    pcap.paragraph_format.keep_with_next = True
    rc = pcap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)
    rc.bold = True
    rc.font.color.rgb = ASH_CRIMSON

    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            if r_idx == 0:
                set_cell_shading(cell, "8B0020")
            elif r_idx % 2 == 0:
                set_cell_shading(cell, "F7F3F4")
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(8.5 if len(row) >= 6 else 9.0)
            if r_idx == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def write_main_docx(sec: dict[str, Any], refs: list[dict[str, Any]], m: dict[str, Any]) -> Path:
    doc = docx.Document()
    for s in doc.sections:
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)
    add_page_numbers(doc)

    # --- TITLE PAGE (Blood Standard) ---
    p_cat = doc.add_paragraph()
    rc = p_cat.add_run("REGULAR ARTICLE | SCIENTIFIC CATEGORY: MYELOID NEOPLASIA (SECONDARY: IMMUNOBIOLOGY AND IMMUNOTHERAPY)")
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(9.5)
    rc.bold = True
    rc.font.color.rgb = ASH_CRIMSON

    pt = doc.add_paragraph()
    pt.paragraph_format.space_before = Pt(10)
    pt.paragraph_format.space_after = Pt(8)
    rt = pt.add_run(sec["title"])
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(16)
    rt.bold = True

    add_body_para(doc, f"Running Title: {sec['short_title']} ({len(sec['short_title'])} characters)", double_space=False, font_pt=10.5)
    add_body_para(doc, "Authors: [First Author1,2, Second Author1, ..., Corresponding Author1*]", double_space=False, font_pt=10.5)
    add_body_para(doc, "Affiliations: 1Department of Hematology, [Institution Name, City, Country]; 2Department of Immunology / Clinical Laboratory Medicine, [Institution Name, City, Country].", double_space=False, font_pt=10.0)
    add_body_para(doc, "Corresponding Author: [Name, MD, PhD], [Department, Institution, Full Postal Address]; Email: [corresponding@institution.edu]; Phone: [+XX-XXX-XXXX].", double_space=False, font_pt=10.0)
    add_body_para(
        doc,
        f"Manuscript Metrics: Text word count = {sec['body_wc']:,} (Blood limit <= 4,000); Abstract word count = {sec['abs_wc']} (Blood limit <= 250); Main Figures = 6; Main Tables = 1 (Total main display items = 7; Blood limit <= 7); References = {len(refs)} (Blood limit <= 100). Supplemental Materials: Supplemental Methods, Supplemental Figures S1–S10, Supplemental Tables S1–S12.",
        double_space=False,
        font_pt=9.5,
    )
    add_body_para(
        doc,
        "EndNote CWYW Note: All in-text citations use standard EndNote temporary citation delimiters (curly-braced FirstAuthor, Year tokens). Import Blood_Manuscript_References.enw (or .ris) into EndNote, select the ASH Blood output style (Blood.ens), and click 'Update Citations and Bibliography' in Microsoft Word to automatically convert all citations and regenerate the linked Reference List.",
        double_space=False,
        italic=True,
        font_pt=9.0,
    )

    doc.add_page_break()

    # --- KEY POINTS & ABSTRACT ---
    add_heading_blood(doc, "KEY POINTS", level=1)
    for kp in sec["key_points"]:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing = 1.35
        r = p.add_run(kp)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.bold = True

    add_heading_blood(doc, "ABSTRACT", level=1)
    add_body_para(doc, sec["abstract"], double_space=True)

    doc.add_page_break()

    # --- INTRODUCTION ---
    add_heading_blood(doc, "INTRODUCTION", level=1)
    for para in sec["intro_paras"]:
        add_body_para(doc, para, double_space=True)

    # --- METHODS ---
    add_heading_blood(doc, "METHODS", level=1)
    for para in sec["methods_paras"]:
        add_body_para(doc, para, double_space=True)

    # --- RESULTS ---
    add_heading_blood(doc, "RESULTS", level=1)
    for subh, paras in sec["results_sections"]:
        add_heading_blood(doc, subh, level=2)
        for para in paras:
            add_body_para(doc, para, double_space=True)

    # --- DISCUSSION ---
    add_heading_blood(doc, "DISCUSSION", level=1)
    for para in sec["discussion_paras"]:
        add_body_para(doc, para, double_space=True)

    # --- ASH BLOOD REQUIRED BACK MATTER ---
    add_heading_blood(doc, "ACKNOWLEDGMENTS", level=1)
    add_body_para(
        doc,
        "We thank the investigators and patients who made the 40 public transcriptomic and single-cell datasets available through NCBI Gene Expression Omnibus (GEO) and EMBL-EBI BioStudies/ArrayExpress. This work was supported by [Grant Agency and Grant Number].",
        double_space=False,
        font_pt=10.5,
    )

    add_heading_blood(doc, "AUTHORSHIP", level=1)
    add_body_para(
        doc,
        "Contribution: [Author Initials] conceived and designed the study; [Author Initials] curated public datasets, developed the anti-confounding machine learning and single-cell pipelines, and performed statistical analyses; [Author Initials] interpreted hematologic and immunologic findings; [Author Initials] drafted the manuscript; and all authors reviewed and approved the final version.",
        double_space=False,
        font_pt=10.5,
    )
    add_body_para(
        doc,
        "Conflict-of-interest disclosure: The authors declare no competing financial interests.",
        double_space=False,
        font_pt=10.5,
    )
    add_body_para(
        doc,
        "Data sharing statement: All 30 bulk transcriptomic cohorts and 10 scRNA-seq cohorts analyzed in this study are publicly accessible via NCBI GEO and EMBL-EBI BioStudies/ArrayExpress under the accession numbers listed in Supplemental Tables S1 and S2. Complete reproducible code, frozen bulk classifier bundles (frozen_bulk_models.pkl), and processed summary tables are provided in the project repository.",
        double_space=False,
        font_pt=10.5,
    )

    # --- REFERENCES (Blood-formatted preview; EndNote CWYW replaces/updates on click) ---
    doc.add_page_break()
    add_heading_blood(doc, "REFERENCES (ASH Blood Format Preview — Auto-Updated by EndNote CWYW)", level=1)
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        run = p.add_run(r["blood_formatted"])
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)

    # --- MAIN TABLE 1 ---
    doc.add_page_break()
    add_styled_table(
        doc,
        sec["table1_rows"],
        "Table 1. Multi-Cohort Study Architecture and Diagnostic Performance of Healthy-Control–Anchored and Platform-Free Classifiers",
    )

    # --- MAIN FIGURES 1-6 (Embedded with Legends) ---
    for (fig_label, fig_title, fig_desc), (dst_name, _) in zip(sec["main_fig_legends"], MAIN_FIG_MAP):
        doc.add_page_break()
        img_path = FIG_MAIN_DIR / dst_name
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(img_path), width=Inches(6.45))

        p_leg = doc.add_paragraph()
        p_leg.paragraph_format.space_before = Pt(6)
        p_leg.paragraph_format.line_spacing = 1.25
        r1 = p_leg.add_run(f"{fig_label}. {fig_title} ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(10.0)
        r1.bold = True
        r2 = p_leg.add_run(fig_desc)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(9.5)

    out_docx = MS_DIR / "Manuscript_Blood_Main.docx"
    doc.save(out_docx)
    return out_docx


def write_supplemental_docx(sec: dict[str, Any], by_key: dict[str, dict[str, Any]], m: dict[str, Any]) -> Path:
    C = lambda *ks: cite(by_key, *ks)
    doc = docx.Document()
    for s in doc.sections:
        s.top_margin = Inches(0.9)
        s.bottom_margin = Inches(0.9)
        s.left_margin = Inches(0.9)
        s.right_margin = Inches(0.9)
    add_page_numbers(doc)

    pt = doc.add_paragraph()
    rt = pt.add_run(f"SUPPLEMENTAL MATERIAL\n{sec['title']}")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(14)
    rt.bold = True
    rt.font.color.rgb = ASH_CRIMSON

    add_body_para(
        doc,
        "Contents: (1) Supplemental Methods; (2) Index of Supplemental Tables S1–S12 (provided in full in Supplemental_Tables_S1_to_S12.xlsx, with key clinical Tables S4 and S5 embedded below); (3) Supplemental Figures S1–S10 with full publication legends.",
        double_space=False,
        font_pt=10.5,
    )

    add_heading_blood(doc, "SUPPLEMENTAL METHODS", level=1)
    supp_methods = [
        f"1. Cohort Acquisition, Probe-to-HGNC Harmonization, and GEO Artifact Remediation. All {m['n_bulk_cohorts']} bulk cohorts and {m['n_sc_cohorts']} scRNA-seq cohorts were retrieved exclusively from open public repositories (NCBI GEO and EMBL-EBI BioStudies/ArrayExpress; Supplemental Tables S1–S2). Microarray intensities were mapped to unique GRCh38 HGNC symbols via official GPL platform tables (GPL570, GPL4685, GPL6480, GPL10558, GPL13158, GPL13607, GPL13667), retaining the highest-mean probe per gene. Raw RNA-seq count tables were transformed to log2(CPM + 1). For GSE287704 (Salmon transcript-level quantifications), expressed Ensembl transcripts (ENST) were mapped to HGNC symbols via MyGene.info and summed per gene prior to log2 normalization. For GSE13159 (MILE, n = 2,096), streaming gzip parsing was used to preserve all 18 WHO leukemia classes on their published proportional quantile-normalized scale {C('Haferlach2010')}. For GSE26049, exact inspection revealed 181 series-matrix columns representing duplicated log2 RMA and linear dChip exports of the same 90 individuals; keeping exclusively the 90 unique RMA profiles eliminated double-logging and sample leakage. For GSE54644, within-study Bolstad quantile normalization corrected sample-wide intensity drift.",
        f"2. Mathematical Formulation of M0–M3 Representations and HC Negative-Control Audit. Across the 8 HC-anchored discovery cohorts (n = 1,033 samples, 11,008 common HGNC genes), M0 concatenated cohort log2 matrices directly; M1 applied non-parametric/parametric empirical Bayes ComBat across studies without using disease labels {C('Johnson2007')}; M2 standardized every sample within study s relative to its matched healthy controls as Z_g,i = clip((x_g,i - median_g,HC(s)) / (1.4826 * MAD_g,HC(s) + eps), -5, 5), with scale-adaptive eps for non-log2 arrays such as MILE; and M3 computed within-sample gene percentile ranks across all expressed features. Negative-control batch leakage was audited by applying classifiers trained exclusively on disease samples to held-out healthy controls (labeled by parent study arm), where an unconfounded classifier achieves AUROC near 0.50.",
        f"3. Causal Eosinophil Deconvolution, Random-Effects Meta-DE, and Stability-Constrained Panel Compaction. The 41-gene causal eosinophil score (EOS_Score) combined genes significantly downregulated after both benralizumab (GSE148725) {C('Nakajima2021')} and mepolizumab (GSE334345) {C('Pitlick2026')} with canonical eosinophil markers. Within each discovery study, ordinary least-squares regression (Z_g ~ is_disease + EOS_Score) yielded eosinophil-adjusted disease beta coefficients and standard errors, pooled per arm via DerSimonian-Laird random-effects meta-analysis {C('DerSimonian1986')}. Genes meeting BH-FDR < 0.05, |Delta_Neo_vs_Reac| >= 0.35, and >= 72% pairwise cross-study consistency (n = 1,101) were partitioned into Module A (reactive-up), Module B (neoplastic-up, mature/TK-driven), and Module C (neoplastic-up with GSE229822 Stage I–II > Stage IV enrichment). Core panel selection intersected 100x study-stratified LASSO stability selection {C('Meinshausen2010')}, 20x Boruta-Shadow Random Forest {C('Kursa2010')}, and mRMR {C('Peng2005')} to lock 24 genes. Disjoint 12-pair k-TSP {C('Tan2005')} was trained on HC-platform-invariant candidate genes (maximum microarray-vs-RNA-seq HC pair-ordering drift <= 0.16).",
        f"4. Strict Nested LOCO Cross-Validation, Survival, and Single-Cell Harmonization. All 9 machine learning algorithms were benchmarked inside a strict 8-fold nested LOCO loop where top-30 feature selection, standardization, and study-balanced sample weights were refit exclusively inside each training fold. Overall survival in GSE300470 (n = 358, 172 deaths) was tested by two-sided Mantel-Haenszel log-rank test at the median split. For Track 3 scRNA-seq ({m['n_sc_cohorts']} cohorts), adaptive eosinophil-safe QC (>= 150 genes, < 20% mitochondrial reads) {C('Handler2026')} was compared against strict >= 500-gene filtering. Single-cell UCell rank scores {C('Andreatta2021')} were computed with max_rank = 1,500. Donor pseudobulks (summed raw UMIs -> log2-CPM, >= 25 cells/donor) from HC-anchored cohorts were standardized against study-matched healthy/BM controls using regularized HC Z-scaling (Bayesian scale floor 0.50) and scored directly by frozen bulk M2-ElasticNet and M2-XGBoost models without retraining. Maturation trajectories combined GSE229822 400-gene Stage I–IV softmax centroid projection with Scanpy diffusion pseudotime (DPT) {C('Haghverdi2016', 'Wolf2018')} rooted at the highest-CD34+ healthy bone marrow HSPC in GSE137864.",
    ]
    for sm in supp_methods:
        add_body_para(doc, sm, double_space=False, font_pt=10.0)

    # Embed Compact Clinical Reference Tables S4 (24-Gene Panel) & S5 (12 k-TSP Pairs) directly in Word Supplement
    core_df = pd.read_csv(RES / "ml" / "core_gene_panel_annotated.csv").sort_values("mrmr_rank")
    t_s4 = [["Rank", "Gene", "Module", "Meta-DE Delta", "BH-FDR", "Consistency", "LASSO Stab.", "Boruta", "BM Stg I-II vs IV"]]
    for _, r in core_df.iterrows():
        t_s4.append([
            str(int(r["mrmr_rank"])), str(r["gene"]), str(r["module"]).replace("Module_", "Mod "),
            f"{r['delta_Neo_vs_Reac_adj']:+.3f}", f"{r['fdr_delta_adj']:.2e}", f"{r['cross_study_pair_consistency']*100:.0f}%",
            f"{r['lasso_stability_freq']:.2f}", f"{r['boruta_confirm_rate']:.2f}", f"{r['t2_BM_Imm_vs_Mat']:+.2f}",
        ])
    add_styled_table(doc, t_s4, "Supplemental Table S4. Locked 24-Gene Core Clinical Panel (Full 14-Sheet Workbook Covering Tables S1–S12 Provided in Supplemental_Tables_S1_to_S12.xlsx)")

    ktsp_df = pd.read_csv(RES / "ml" / "ktsp_clinical_gene_pairs.csv")
    t_s5 = [["Pair #", "Gene Higher in Neoplastic (HE_N)", "Gene Higher in Reactive (HE_R)", "HC-Invariant Pair Score Delta"]]
    for i, r in ktsp_df.iterrows():
        t_s5.append([str(i + 1), str(r["Gene_Higher_in_Neoplastic"]), str(r["Gene_Higher_in_Reactive"]), f"{r['Pair_Score_Delta']:.4f}"])
    add_styled_table(doc, t_s5, "Supplemental Table S5. Twelve Disjoint Platform-Free Clinical k-TSP Gene Pairs")

    # Embed ALL 10 Supplemental Figures S1-S10
    for (flbl, fdesc), (dst_name, _) in zip(sec["supp_fig_legends"], SUPP_FIG_MAP):
        doc.add_page_break()
        img_path = FIG_SUPP_DIR / dst_name
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(img_path), width=Inches(6.5))

        p_leg = doc.add_paragraph()
        p_leg.paragraph_format.space_before = Pt(6)
        p_leg.paragraph_format.line_spacing = 1.2
        r1 = p_leg.add_run(f"Supplemental {flbl}. ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(10.0)
        r1.bold = True
        r2 = p_leg.add_run(fdesc)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(9.5)

    out_docx = MS_DIR / "Supplemental_Material_Blood.docx"
    doc.save(out_docx)
    return out_docx


def write_markdown_versions(sec: dict[str, Any], refs: list[dict[str, Any]], m: dict[str, Any]) -> tuple[Path, Path]:
    # 1. Main Manuscript Markdown
    lines: list[str] = [
        f"# {sec['title']}",
        "",
        f"**Journal Target:** *Blood* (American Society of Hematology — Regular Article)  ",
        f"**Running Title:** {sec['short_title']}  ",
        f"**Scientific Category:** Myeloid Neoplasia (Secondary: Immunobiology and Immunotherapy)  ",
        f"**Word Counts:** Main Text = {sec['body_wc']:,} words (limit <= 4,000); Abstract = {sec['abs_wc']} words (limit <= 250); Main Figures = 6; Main Tables = 1; References = {len(refs)}  ",
        "**EndNote Format:** All in-text citations use standard EndNote CWYW temporary delimiters (`{FirstAuthor, Year}`). Import `Blood_Manuscript_References.enw` or `.ris` into EndNote and run *Update Citations and Bibliography* with the *Blood* style.",
        "",
        "---",
        "",
        "## Key Points",
        f"- {sec['key_points'][0]}",
        f"- {sec['key_points'][1]}",
        "",
        "## Abstract",
        sec["abstract"],
        "",
        "---",
        "",
        "## Introduction",
        *([p + "\n" for p in sec["intro_paras"]]),
        "## Methods",
        *([p + "\n" for p in sec["methods_paras"]]),
        "## Results",
    ]
    for subh, paras in sec["results_sections"]:
        lines.append(f"### {subh}")
        lines.append("")
        for p in paras:
            lines.append(p)
            lines.append("")
    lines.append("## Discussion")
    for p in sec["discussion_paras"]:
        lines.append(p)
        lines.append("")
    lines.extend([
        "---",
        "",
        "## Acknowledgments, Authorship & Data Sharing",
        "- **Acknowledgments:** We thank all investigators and participants contributing the 40 open public datasets to NCBI GEO and EMBL-EBI BioStudies/ArrayExpress.",
        "- **Conflict-of-interest disclosure:** The authors declare no competing financial interests.",
        "- **Data sharing statement:** All 30 bulk and 10 scRNA-seq cohorts are publicly available (accessions in Supplemental Tables S1–S2); frozen models and code reside in the project repository.",
        "",
        "---",
        "",
        "## Table 1. Multi-Cohort Study Architecture and Classifier Performance",
        "",
        "| " + " | ".join(sec["table1_rows"][0]) + " |",
        "| " + " | ".join(["---"] * len(sec["table1_rows"][0])) + " |",
        *["| " + " | ".join(r) + " |" for r in sec["table1_rows"][1:]],
        "",
        "---",
        "",
        "## Main Figure Legends (Main Figures 1–6)",
    ])
    for (flbl, ftitle, fdesc), (dst_name, _) in zip(sec["main_fig_legends"], MAIN_FIG_MAP):
        lines.append(f"### {flbl}. {ftitle}")
        lines.append(f"{fdesc}")
        lines.append(f"*(File: `manuscript/figures/{dst_name}`)*\n")
    lines.extend([
        "---",
        "",
        "## References (ASH *Blood* Format Preview — Auto-Updated by EndNote CWYW)",
        *[r["blood_formatted"] + (f" [PubMed]({r['url']})" if r["pmid"] else "") for r in refs],
    ])
    main_md = MS_DIR / "Manuscript_Blood_Main.md"
    main_md.write_text("\n".join(lines), encoding="utf-8")

    # 2. Supplemental Markdown & EndNote Update Guide
    guide = """# EndNote Updatable Citation Guide (ASH *Blood* Format)

This submission package includes **100% PubMed/CrossRef-verified EndNote reference libraries** paired 1:1 with standard EndNote Cite While You Write (CWYW) temporary citations (`{FirstAuthor, Year}`) embedded throughout `Manuscript_Blood_Main.docx` and `Supplemental_Material_Blood.docx`.

## 3-Step Automatic Update in Microsoft Word + EndNote

1. **Import References into EndNote Desktop**:
   - Double-click **`Blood_Manuscript_References.enw`** (native EndNote Tagged format) **OR** go to *EndNote -> File -> Import -> File...* and import **`Blood_Manuscript_References.ris`** using the *Reference Manager (RIS)* filter.
   - All **55 verified references** (exact PubMed authors, titles, ISO journal abbreviations, volumes, pages, DOIs, and PMIDs) will load cleanly.
2. **Open Manuscript in Microsoft Word**:
   - Open **`Manuscript_Blood_Main.docx`** (and optionally delete the static *"REFERENCES (ASH Blood Format Preview)"* section at the bottom so EndNote generates its live bibliography in that location).
3. **Click Update Citations and Bibliography**:
   - In the Word **EndNote** ribbon, set **Style** to **`Blood`** (available in EndNote's built-in style catalog or downloadable from endnote.com as `Blood.ens`).
   - Click **Update Citations and Bibliography**.
   - Every `{Author, Year}` and `{Author1, Year1; Author2, Year2}` temporary citation automatically converts to live numbered *Blood* citations (e.g., `1-4`) linked to an auto-updating *Blood*-formatted reference list — zero ambiguity because all 55 `(FirstAuthor, Year)` pairs are strictly unique!
"""
    guide_md = MS_DIR / "EndNote_Update_Guide.md"
    guide_md.write_text(guide, encoding="utf-8")
    return main_md, guide_md


def main() -> None:
    print("=== Generating ASH Blood Submission Package (DOCX + MD + XLSX + EndNote) ===", flush=True)
    refs, by_key = load_refs()
    m = load_live_metrics()
    stage_figures()
    sec = build_manuscript_sections(by_key, m)

    # Verify strict Blood limits!
    print(f"Title ({len(sec['title'])} chars <= 120): {sec['title']}", flush=True)
    print(f"Running Title ({len(sec['short_title'])} chars <= 50): {sec['short_title']}", flush=True)
    for idx, kp in enumerate(sec["key_points"], 1):
        print(f"Key Point {idx} ({len(kp)} chars <= 140): {kp}", flush=True)
    print(f"Abstract word count: {sec['abs_wc']} (Blood limit <= 250)", flush=True)
    print(f"Main text word count: {sec['body_wc']} (Blood limit <= 4,000)", flush=True)
    print(f"Main display items: 6 Figures + 1 Table = 7 (Blood limit <= 7)", flush=True)
    print(f"Verified references: {len(refs)} (Blood limit <= 100)", flush=True)

    # Verify every in-text EndNote tag resolves 1:1 to references_verified.json
    valid_tags = {r["endnote_cwyw"].strip("{}") for r in refs}
    all_text = sec["abstract"] + "\n" + "\n".join(sec["intro_paras"] + sec["methods_paras"] + [p for _, ps in sec["results_sections"] for p in ps] + sec["discussion_paras"])
    cited_tags = set()
    for block in re.findall(r"\{([^}]+)\}", all_text):
        for item in block.split(";"):
            t = item.strip()
            if t not in valid_tags:
                raise ValueError(f"Unmatched EndNote citation tag: {t}")
            cited_tags.add(t)
    print(f"EndNote CWYW Citation Audit: {len(cited_tags)}/{len(valid_tags)} verified references cited cleanly (0 unmatched)!", flush=True)

    xlsx_path = build_supplemental_excel(m)
    main_docx = write_main_docx(sec, refs, m)
    supp_docx = write_supplemental_docx(sec, by_key, m)
    main_md, guide_md = write_markdown_versions(sec, refs, m)

    print(f"\nGenerated deliverables in {MS_DIR}:", flush=True)
    for p in (main_docx, main_md, supp_docx, xlsx_path, guide_md, MS_DIR / "Blood_Manuscript_References.enw", MS_DIR / "Blood_Manuscript_References.ris"):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
