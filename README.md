# Anti-Confounding Multi-Omic Framework for Decoupling Reactive Eosinophilic Inflammation from Clonal Myeloid Remodeling

This repository contains the complete, reproducible computational pipeline, audit outputs, publication figures (300-DPI PNG + vector PDF), 19-sheet Supplemental Tables workbook (including a 27-item TRIPOD+AI checklist), and EndNote-CWYW-ready manuscript package integrating **44 public multi-omic datasets** (30 bulk transcriptomic datasets, $n = 4{,}271$; 10 single-cell RNA-seq datasets, 445,211 cells / 121,563 eosinophil-safe putative eosinophils; and 4 quantitative mass-spectrometry proteomics datasets, $n = 882$ MS runs), cross-benchmarked against 2025–2026 open-access human HES/CEL/L-HES clinical studies (PMC12578380, PMC13005461) and 8 catalogued PRIDE/jPOST proteomics archives.

---

## Repository Structure

```text
.
├── README.md                                  # This reproducibility & execution guide
├── requirements.txt                           # Exact pinned Python 3.12 dependencies
├── data/
│   ├── raw/                                   # Public GEO / ArrayExpress / PRIDE / iProX downloads
│   └── processed/                             # Harmonized bulk, scRNA-seq & proteomics matrices
├── src/                                       # End-to-end numbered scripts (01 through 19)
├── results/
│   ├── qc/                                    # Bulk (30) & scRNA (10) QC summaries
│   ├── eda/                                   # M0–M3 ablation & HC negative-control audits
│   ├── ml/                                    # Meta-DE, Core-24, k-TSP & frozen classifiers
│   ├── sensitivity/                           # MPN subtypes, JAK2, DIPSS, Multivar Cox, MILE 18-class, HE_US
│   ├── scrna/                                 # Eosinophil-safe single-cell scoring & trajectories
│   ├── revisions/                             # 7-Center LOCeO, 7-Lineage Deconv/HC-Only Ridge, Cross-Platform Calib, Harmony, Non-Circular 24-TF ULM, Diff L-R & LOPO Transfer
│   └── proteomics/                            # Track 4 MS (n=882 runs) + Track 2 CPM-norm 6-cytokine RNA-seq audit
└── manuscript/
    ├── Manuscript_EOS_Framework_Main.docx     # Streamlined submission manuscript (~4,500 words, 6 Main Figures, 3 Tables)
    ├── Manuscript_EOS_Framework_Main.md       # Markdown mirror of the main manuscript
    ├── Supplemental_Material_EOS_Framework.docx # Extended Methods, TRIPOD+AI Summary & Supplemental Figures S1–S14
    ├── Supplemental_Tables_S1_to_S19.xlsx     # 19-sheet formatted Supplemental Tables (incl. S19 TRIPOD+AI Checklist)
    ├── EOS_Framework_References.enw / .ris    # 69 PubMed/CrossRef-verified EndNote references
    ├── EndNote_CWYW_Guide.md                  # 3-step Word + EndNote formatting guide
    ├── revised_figures/                       # 6 Publication Main Figures (Figure_1..Figure_6 in PNG 300-DPI + Vector PDF)
    └── revised_supplemental_figures/          # 14 Supplemental Figures (Figure_S1..Figure_S14)
```

---

## Environment Setup

Verified on **Python 3.12** (Windows / Linux / macOS). Create an isolated virtual environment and install the exact pinned dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note on cloud-synced workspaces (e.g., OneDrive):** If `data/processed/track1_bulk/unified_hc_discovery_matrices.npz` is stored as an online-only placeholder, either pin it locally or point the environment variable `EOS_UNIFIED_NPZ` to a local copy before running `src/12`, `src/13`, or `src/18`.

---

## Step-by-Step Canonical Reproduction Order

Execute the numbered scripts sequentially from the repository root:

### Stage 1: Public Data Acquisition & Forensic QC
1. `python src/01_download_cohorts.py` — Downloads all public GEO bulk & scRNA-seq cohorts.
2. `python src/download_emtab14010.py` — Downloads BD Rhapsody purified blood eosinophils (`E-MTAB-14010`) from ArrayExpress/BioStudies.
3. `python src/12_download_proteomics_and_supplements.py` — Downloads Track 4 PRIDE/iProX quantitative proteomics matrices (`PXD057747`, `PXD015450`, `PXD004043`, `PXD057547`) and open-access Europe PMC XML benchmarks (`PMC12578380`, `PMC13005461`).
4. `python src/02_preprocess_and_qc.py` — Deduplicates RMA/dChip exports (`GSE26049`), applies quantile normalization (`GSE54644`), harmonizes probes to GRCh38 HGNC symbols, computes `log2(CPM+1)` for RNA-seq, and generates `results/qc/bulk_cohort_qc_summary.csv`.
5. `python src/03_eda_and_feasibility.py` — Runs M0/M1/M2/M3 normalization ablation and HC negative-control leakage audits (`results/eda/`).
6. `python src/04_scrna_qc_audit.py` — Benchmarks adaptive eosinophil-safe QC ($\ge 150$ genes) vs conventional $\ge 500$ genes across all 10 scRNA-seq datasets (`results/qc/scrna_qc_summary.csv`).

### Stage 2: Discovery Modeling, Single-Cell & Clinical Sensitivity Analyses
7. `python src/05_meta_de_and_feature_selection.py` — Causal anti-IL-5/IL-5R `EOS_Score` adjustment, DerSimonian–Laird random-effects Meta-DE (1,101 genes), consensus stability selection (Core-24), and 12 disjoint k-TSP gene pairs (`results/ml/`).
8. `python src/06_ml_benchmark_and_validation.py` — Nested LOCO benchmark, external microarray/RNA-seq evaluation, TreeSHAP, and DCA (`results/ml/`).
9. `python src/07_scrna_validation.py` & `python src/08_mechanistic_and_translational.py` — Single-cell UCell scoring, Stage I–IV maturation projection, and translational marker screening (`results/scrna/`).
10. `python src/09_subtype_sensitivity_analysis.py` & `python src/10_scrna_subtype_sensitivity.py` — MPN subtypes, `JAK2V617F` zygosity, `GSE300470` DIPSS/OS, MILE 18-class specificity (`GSE13159`), grey-zone `HE_US` prednisone (`GSE111789`), and longitudinal avapritinib kinetics (`results/sensitivity/`).

### Stage 3: Pre-Submission Forensic & Anti-Confounding Hardening Audits
11. `python src/11_loco_center_audit.py` — Forensic `21,752`-gene pairwise correlation audit exposing 21/21 shared Danish HCs (`GSE26049`/`GSE61629`) and strict 7-center LOCeO (`results/revisions/`).
12. `python src/12_multilineage_blood_deconvolution_sensitivity.py` — Non-circular 7-lineage leukocyte meta-regression (both 8-study and strict 7-center deduplicated), unsupervised cohort OLS residualization, **single-sample-deployable HC-only Ridge residualization**, and age-confounding audit (`results/revisions/`).
13. `python src/13_crossplatform_calibration_and_drift_audit.py` — Cross-platform coverage QC (quarantining 1,246-gene `GSE148725`), leak-free LOO (`n=78`) & LOSO (`n=55`) RNA-seq HC FPR audits, Symmetric LOSO external-pool calibration (`n=550`), Pure-Intrinsic (0/30 hemogram), and HC-fitted 7-lineage-residualized compartment audits (`results/revisions/`).
14. `python src/14_scrna_harmony_ulm_lr_and_dedup_transfer.py` — Exact Harmony integration, single-platform within-cohort DPT, signed 24-TF ULM, 500-permutation cell-type heteromeric L-R inference, and patient-deduplicated scRNA transfer (`results/revisions/`).
15. `python src/16_proteomics_and_hes_supp_validation.py` — Track 4 proteomics across 882 MS runs, library-size CPM-normalized Track 2 6-cytokine eosinophil RNA-seq audit (`GSE128027`/`GSE282860`), and visual 4-step clinical triage flowchart (`results/proteomics/`).
16. `python src/18_p1_statistical_upgrades.py` — `GSE300470` univariable & multivariable Cox PH regression (`DIPSS + Age + Sex + MPN24`) + KM Number-at-Risk table, strict 7-center LOCeO MPN subtype check, **non-circular 24-TF ULM** (stripping all 15 Core-24/k-TSP target edges), **differential Neoplastic-vs-Reactive L-R axes**, and **strict leak-free LOPO scRNA threshold recalibration** (`results/sensitivity/`, `results/revisions/`).

### Stage 4: Publication Figures, Verified EndNote Library & Submission Package
17. `python src/15_build_expanded_endnote_refs.py` — Verifies all 69 references via PubMed/CrossRef and exports `manuscript/EOS_Framework_References.enw` & `.ris`.
18. `python src/19_build_6_publication_main_figures.py` — Compiles the streamlined **6 publication-grade Main Figures** (`Figure_1`–`Figure_6`, both 300-DPI PNG and vector PDF) into `manuscript/revised_figures/`.
19. `python src/17_generate_revised_manuscript_package.py` — Dynamically populates all metrics from `results/`, verifies 69/69 EndNote CWYW citations, exports the 19-sheet `Supplemental_Tables_S1_to_S19.xlsx` (including `S19_TRIPOD_AI_Checklist`), and builds the complete Word & Markdown submission package.

---

## Citation & Data Provenance

All primary data are publicly available via NCBI GEO, EMBL-EBI ArrayExpress/BioStudies, PRIDE, iProX, and Europe PMC under the exact accessions documented in `manuscript/Supplemental_Tables_S1_to_S19.xlsx` (Sheets `S1`, `S2`, and `S18`). No private or controlled-access individual-level patient genomic data are redistributed in this repository.
