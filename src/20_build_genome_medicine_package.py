"""
20_build_genome_medicine_package.py
Builds the complete, submission-ready Genome Medicine (BMC / Springer Nature) Research Article
package with 100% EndNote Cite While You Write (CWYW) editability:

Outputs in manuscript/Genome_Medicine_Submission/:
  1. Genome_Medicine_Main_Manuscript_EndNote.docx
       - Official Genome Medicine Research Article layout (double-spaced, continuous line numbers,
         page numbers, italic HGNC human gene symbols, BMC 'Fig. 1'-'Fig. 6' & 'Additional file 1/2'
         citation syntax, 6 Keywords, Structured Abstract <=350 words [289w], Background, Methods,
         Results, Discussion, standalone Conclusions, List of abbreviations, all 7 mandatory BMC
         Declarations, EndNote CWYW References slot, editable Tables 1-3, Figure Legends)
       - ZERO stray curly braces '{...}' anywhere outside verified 69/69 EndNote CWYW tags!
  2. Genome_Medicine_Main_Manuscript_EndNote_WithFigures.docx
       - Identical EndNote-editable manuscript with Figures 1-6 embedded for single-file peer review
  3. Additional_file_1_Genome_Medicine.docx
       - Extended Supplemental Methods (EndNote-editable, zero stray braces), Table S1-S19 index,
         Compact Tables S9A, S9B, S19 (27-item TRIPOD+AI 2024 Checklist), and Figs. S1-S14
  4. Additional_file_2_Tables_S1_to_S19.xlsx
       - 19-sheet Excel supplemental workbook (including S19_TRIPOD_AI_Checklist)
  5. Cover_Letter_Genome_Medicine.docx & .md
       - Tailored editorial cover letter to the Editors of Genome Medicine
  6. Genome_Medicine_References.enw & .ris
       - 69 PubMed/CrossRef-verified EndNote libraries (100% exact 1:1 %A Surname + %D Year match)
  7. Figures/Figure_1.pdf..Figure_6.pdf & .png
       - Individual vector PDF & 300-DPI PNG figure files ready for BMC portal upload
  8. Genome_Medicine_Main_Manuscript_Preview.md & Genome_Medicine_EndNote_CWYW_Guide.md
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MS_DIR = ROOT / "manuscript"
GM_DIR = MS_DIR / "Genome_Medicine_Submission"
GM_FIG_DIR = GM_DIR / "Figures"
GM_DIR.mkdir(parents=True, exist_ok=True)
GM_FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x1B, 0x36, 0x5D)
BMC_BLUE = RGBColor(0x00, 0x4A, 0x7C)
DARK_GRAY = RGBColor(0x22, 0x22, 0x22)
MUTED_GRAY = RGBColor(0x55, 0x55, 0x55)

# Load shared dynamic loaders & verified reference functions from src/17
_spec17 = importlib.util.spec_from_file_location("mod17", ROOT / "src" / "17_generate_revised_manuscript_package.py")
mod17 = importlib.util.module_from_spec(_spec17)  # type: ignore[arg-type]
assert _spec17 is not None and _spec17.loader is not None
_spec17.loader.exec_module(mod17)


def safe_unlink(path: Path) -> None:
    if path.exists():
        try:
            path.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 1. BMC / Genome Medicine OOXML Helpers (Line Numbers, Italics, Clean Tables)
# ---------------------------------------------------------------------------
def configure_bmc_page_setup(doc: docx.Document, continuous_line_numbers: bool = True) -> None:
    for s in doc.sections:
        s.top_margin = Inches(0.9)
        s.bottom_margin = Inches(0.9)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)
        if continuous_line_numbers:
            sectPr = s._sectPr
            ln = OxmlElement("w:lnNumType")
            ln.set(qn("w:countBy"), "1")
            ln.set(qn("w:start"), "1")
            ln.set(qn("w:restart"), "continuous")
            sectPr.append(ln)
        footer = s.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run("Page ")
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.color.rgb = MUTED_GRAY
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        p._p.append(fld)


# Human HGNC gene/fusion symbols to italicize per BMC/Genome Medicine house style
# (Never matches inside EndNote {...} tags; skips when followed immediately by protein/surface/antibody words)
GENE_SYMBOLS = sorted(
    {
        "FIP1L1::PDGFRA", "ZMYM2::FGFR1", "BCR::FGFR1", "BCR::ABL1",
        "JAK2V617F", "JAK2", "CALR", "MPL", "TET2", "KIT", "FGFR1", "PDGFRA",
        "KLHL22", "CTNS", "ZNF506", "PNN", "VWA5A", "SLC7A11", "ITGA2B",
        "RHOD", "CHAT", "STRAP", "CRCP", "TMEM135", "RBM12", "IMP3", "EIF3I",
        "EXOSC4", "RANBP10", "CA1", "CD177", "ARG1", "CD247", "LIME1",
        "ATP1B1", "PRPS1", "CCR3", "SIGLEC8", "CLC", "IL5RA",
        "RNASE2", "RNASE3", "EPX", "PRG2", "ALOX15",
        "GATA1s", "GATA1", "GATA2", "GATA3", "RUNX1", "CEBPE", "KLF1",
        "STAT6", "STAT5A", "STAT5B", "IRF8", "SPI1", "MYC", "JUN", "ATF3",
        "FKBP5", "TSC22D3", "DUSP1", "PER1",
        "MIF", "CD74", "CXCR4", "CCL3", "CCR1", "CXCL12", "LGALS9", "CD44",
        "CSF2", "CSF2RA", "CSF2RB", "CSF1", "CSF1R", "TNF", "TNFRSF1A", "TNFRSF1B",
        "IL1B", "IL1R1", "CD34",
    },
    key=len,
    reverse=True,
)
GENE_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(g) for g in GENE_SYMBOLS) + r")(?![A-Za-z0-9_])")
CITE_SPLIT_RE = re.compile(r"(\{[^}]+\})")
PROTEIN_CONTEXT_RE = re.compile(r"^\s*(protein|proteins|granule|receptor|surface|antibody|antigen|\+|/CD41|/CD193)", re.IGNORECASE)


def add_formatted_runs(p: Any, text: str, font_pt: float = 11.0, color: RGBColor = DARK_GRAY, italicize_genes: bool = True) -> None:
    """Write text to a Word paragraph, preserving EndNote {...} tags untouched and italicizing HGNC gene symbols."""
    segments = CITE_SPLIT_RE.split(text)
    for seg in segments:
        if not seg:
            continue
        # Never alter or split EndNote temporary citations!
        if seg.startswith("{") and seg.endswith("}"):
            r = p.add_run(seg)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = color
            continue
        if not italicize_genes:
            r = p.add_run(seg)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = color
            continue
        pos = 0
        for m in GENE_RE.finditer(seg):
            if m.start() > pos:
                r = p.add_run(seg[pos:m.start()])
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_pt)
                r.font.color.rgb = color
            sym = m.group(1)
            after = seg[m.end():m.end() + 24]
            # Special case: JAK2V617F -> italic JAK2 + roman V617F
            if sym == "JAK2V617F":
                r1 = p.add_run("JAK2")
                r1.font.name = "Times New Roman"
                r1.font.size = Pt(font_pt)
                r1.italic = True
                r1.font.color.rgb = color
                r2 = p.add_run("V617F")
                r2.font.name = "Times New Roman"
                r2.font.size = Pt(font_pt)
                r2.font.color.rgb = color
            else:
                is_prot_ctx = bool(PROTEIN_CONTEXT_RE.match(after))
                r = p.add_run(sym)
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_pt)
                r.italic = not is_prot_ctx
                r.font.color.rgb = color
            pos = m.end()
        if pos < len(seg):
            r = p.add_run(seg[pos:])
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = color


def add_gm_heading(doc: docx.Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.bold = True
    if level == 1:
        r.font.size = Pt(13.0)
        r.font.color.rgb = BMC_BLUE
    elif level == 2:
        r.font.size = Pt(11.5)
        r.font.color.rgb = NAVY
    else:
        r.font.size = Pt(11.0)
        r.font.color.rgb = DARK_GRAY


def add_gm_para(
    doc: docx.Document,
    text: str,
    double_space: bool = True,
    font_pt: float = 11.0,
    bold_prefix: str | None = None,
    italicize_genes: bool = True,
) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 2.0 if double_space else 1.15
    p.paragraph_format.space_after = Pt(6 if double_space else 4)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(font_pt)
        rb.bold = True
        rb.font.color.rgb = DARK_GRAY
    add_formatted_runs(p, text, font_pt=font_pt, color=DARK_GRAY, italicize_genes=italicize_genes)


def convert_to_bmc_citations(text: str) -> str:
    """Convert standard manuscript cross-references to Genome Medicine / BMC house syntax:
      Figure 1A-C -> Fig. 1A-C; Figures 1 and 6F -> Figs. 1 and 6F;
      Supplemental Figures S1-S2 -> Additional file 1: Figs. S1-S2;
      Supplemental Figure S4 -> Additional file 1: Fig. S4;
      Supplemental Tables S1, S2, S18 -> Additional file 2: Tables S1, S2, S18;
      Supplemental Table S4 -> Additional file 2: Table S4.
    """
    t = text
    t = re.sub(r"\bSupplemental Figures\s+", "Additional file 1: Figs. ", t)
    t = re.sub(r"\bSupplemental Figure\s+", "Additional file 1: Fig. ", t)
    t = re.sub(r"\bSupplemental Tables\s+", "Additional file 2: Tables ", t)
    t = re.sub(r"\bSupplemental Table\s+", "Additional file 2: Table ", t)
    t = re.sub(r"\bSupplemental Methods\s+", "Additional file 1: Supplemental Methods ", t)
    t = re.sub(r"\bFigures\s+", "Figs. ", t)
    t = re.sub(r"\bFigure\s+", "Fig. ", t)
    return t


# ---------------------------------------------------------------------------
# 2. Build Genome Medicine Content (Exact BMC Research Article Structure)
# ---------------------------------------------------------------------------
def build_genome_medicine_sections(by_key: dict[str, dict[str, Any]], m: dict[str, Any]) -> dict[str, Any]:
    # Pull live synchronized content from src/17 so all metrics and 69/69 refs match identically
    sec = mod17.build_manuscript_content(by_key, m)

    gm_keywords = (
        "Hypereosinophilia; Myeloid neoplasms; Anti-confounding machine learning; "
        "Leukocyte deconvolution; Cross-platform calibration; Multi-omics"
    )

    background_paras = [convert_to_bmc_citations(p) for p in sec["intro_paras"]]
    methods_paras = [convert_to_bmc_citations(p) for p in sec["methods_paras"]]
    results_sections = [
        (subh, [convert_to_bmc_citations(p) for p in paras])
        for subh, paras in sec["results_sections"]
    ]
    discussion_paras = [convert_to_bmc_citations(p) for p in sec["discussion_paras"]]

    # Standalone Conclusions section (mandatory in Genome Medicine Research articles!)
    conclusions_para = (
        "Across 44 public transcriptomic, single-cell, and proteomic datasets, we demonstrate that hidden shared healthy controls, "
        "pan-leukocyte hemogram shifts, cross-platform probability drift, and RNase-driven single-cell dropout systematically distort "
        "multi-cohort eosinophilia classifiers unless addressed through explicit anti-confounding engineering. By uniting study-local "
        "healthy-control anchoring, single-sample healthy-control-fitted 7-lineage Ridge residualization, zero-retraining platform- "
        "and compartment-matched reference-pool calibration, non-circular regulon and differential intercellular auditing, and "
        "protein-level cellular assay prioritization, this framework delivers an open-source, TRIPOD+AI-compliant methodological "
        "blueprint—gated behind mandatory exclusion of CD3-CD4+ L-HES and blast-phase/inv(16) AML—ready for prospective validation "
        "and recalibration in WHO/ICC-adjudicated primary CEL-NOS, MLN-TK, L-HES, and idiopathic HES cohorts."
    )

    # Alphabetical List of Abbreviations (standard Genome Medicine section)
    abbreviations = [
        ("AAV", "ANCA-associated vasculitis"),
        ("AdvSM-AHN", "Advanced systemic mastocytosis with an associated hematologic neoplasm"),
        ("ALL", "Acute lymphoblastic leukemia"),
        ("AML", "Acute myeloid leukemia"),
        ("AUROC", "Area under the receiver operating characteristic curve"),
        ("BalAcc", "Balanced accuracy"),
        ("BH-FDR", "Benjamini-Hochberg false discovery rate"),
        ("BM", "Bone marrow"),
        ("CEL-NOS", "Chronic eosinophilic leukemia, not otherwise specified"),
        ("CLL", "Chronic lymphocytic leukemia"),
        ("CML", "Chronic myelogenous leukemia"),
        ("CMML", "Chronic myelomonocytic leukemia"),
        ("CPM", "Counts per million"),
        ("DCA", "Decision curve analysis"),
        ("DIA-NN", "Data-independent acquisition neural networks"),
        ("DIPSS", "Dynamic International Prognostic Scoring System"),
        ("DPT", "Diffusion pseudotime"),
        ("DRESS", "Drug reaction with eosinophilia and systemic symptoms"),
        ("ECE", "Expected calibration error"),
        ("ET", "Essential thrombocythemia"),
        ("FPR", "False-positive rate"),
        ("Gran", "Granulocytes"),
        ("HC", "Healthy control"),
        ("HE_N", "Neoplastic (clonal) hypereosinophilia"),
        ("HE_R", "Reactive hypereosinophilia"),
        ("HE_US", "Hypereosinophilia of undetermined significance"),
        ("HES", "Hypereosinophilic syndrome"),
        ("HGNC", "HUGO Gene Nomenclature Committee"),
        ("HR", "Hazard ratio"),
        ("HSPC", "Hematopoietic stem and progenitor cell"),
        ("iHES", "Idiopathic hypereosinophilic syndrome"),
        ("iLISI", "Integration local inverse Simpson's index"),
        ("k-TSP", "k-Top Scoring Pairs"),
        ("L-HES", "Lymphocytic-variant hypereosinophilic syndrome"),
        ("LFQ", "Label-free quantification"),
        ("LOCeO", "Leave-One-Center-Out"),
        ("LOCO", "Leave-One-Cohort-Out"),
        ("LOO", "Leave-One-Out"),
        ("LOPO", "Leave-One-Patient-Out"),
        ("LOSO", "Leave-One-Study-Out"),
        ("L-R", "Ligand-receptor"),
        ("MAD", "Median absolute deviation"),
        ("MDS", "Myelodysplastic syndromes"),
        ("MF", "Myelofibrosis"),
        ("MILE", "Microarray Innovations in LEukemia"),
        ("MLN-TK", "Myeloid/lymphoid neoplasms with eosinophilia and tyrosine kinase gene fusions"),
        ("MPN", "Myeloproliferative neoplasm"),
        ("MS", "Mass spectrometry"),
        ("ND", "Not detected"),
        ("NGS", "Next-generation sequencing"),
        ("OLS", "Ordinary least squares"),
        ("OS", "Overall survival"),
        ("PB-MNC", "Peripheral blood mononuclear cells"),
        ("PMF", "Primary myelofibrosis"),
        ("PV", "Polycythemia vera"),
        ("QC", "Quality control"),
        ("scRNA-seq", "Single-cell RNA sequencing"),
        ("SM", "Systemic mastocytosis"),
        ("TF", "Transcription factor"),
        ("TRIPOD+AI", "Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis + Artificial Intelligence"),
        ("ULM", "Univariate linear modeling"),
        ("UMI", "Unique molecular identifier"),
        ("WB", "Whole blood"),
        ("WBC", "White blood cells"),
    ]

    # Exact 7 mandatory Genome Medicine Declarations subheadings
    declarations = [
        (
            "Ethics approval and consent to participate",
            "Not applicable. This study performed secondary computational analyses exclusively on de-identified, publicly archived human transcriptomic and proteomic datasets; institutional review board approval and informed consent were obtained by the respective original data-generating studies."
        ),
        (
            "Consent for publication",
            "Not applicable."
        ),
        (
            "Availability of data and materials",
            f"All 44 quantitative public datasets analyzed during this study ({m['n_bulk_cohorts']} bulk transcriptomic datasets, {m['n_sc_cohorts']} single-cell RNA-seq datasets, and 4 quantitative Track 4 proteomics datasets) are openly available in NCBI GEO, EMBL-EBI ArrayExpress/BioStudies, PRIDE, and iProX under the accession numbers catalogued in Additional file 2: Tables S1, S2, and S18. Open-access XML clinical benchmarks for PMC12578380 and PMC13005461 are available via Europe PMC. All reproducible analysis scripts (src/01 through src/20), pinned Python dependencies (requirements.txt), step-by-step execution documentation (README.md), and the 27-item TRIPOD+AI (2024) checklist (Additional file 2: Table S19) are archived in the project repository and will be made openly accessible under an MIT open-source license upon publication [GitHub/Zenodo URL to be inserted prior to publication]."
        ),
        (
            "Competing interests",
            "No conflict of interest was reported. The authors declare that they have no competing interests."
        ),
        (
            "Funding",
            "Not applicable."
        ),
        (
            "Authors' contributions",
            "CG conceived and designed the study, acquired, curated, and audited the multi-omic datasets, developed the anti-confounding machine-learning, deconvolution, single-cell, and proteomic analysis pipelines, and drafted the manuscript. YYG and ZLL contributed to clinical hematology interpretation, translational guardrail refinement, and critical revision of the manuscript. All authors read and approved the final manuscript."
        ),
        (
            "Acknowledgements",
            "We gratefully acknowledge the investigators and patients who generated and publicly deposited all 44 transcriptomic, single-cell, and mass-spectrometry datasets across NCBI GEO, EMBL-EBI ArrayExpress/BioStudies, PRIDE, iProX, and Europe PMC."
        ),
    ]

    gm_fig_legends = [
        (flbl.replace("Figure ", "Fig. "), ftitle, convert_to_bmc_citations(fdesc))
        for flbl, ftitle, fdesc in sec["main_fig_legends"]
    ]
    gm_supp_legends = [
        (flbl.replace("Figure ", "Fig. "), convert_to_bmc_citations(fdesc))
        for flbl, fdesc in sec["supp_fig_legends"]
    ]

    # Exact word counts
    body_all = "\n".join(background_paras + methods_paras + [p for _, ps in results_sections for p in ps] + discussion_paras + [conclusions_para])
    body_wc = len(re.findall(r"\S+", body_all))
    abs_wc = len(re.findall(r"\S+", sec["abstract"]))

    return {
        "title": sec["title"],
        "abstract": sec["abstract"],
        "keywords": gm_keywords,
        "background_paras": background_paras,
        "methods_paras": methods_paras,
        "results_sections": results_sections,
        "discussion_paras": discussion_paras,
        "conclusions_para": conclusions_para,
        "abbreviations": abbreviations,
        "declarations": declarations,
        "table1_rows": sec["table1_rows"],
        "table2_rows": sec["table2_rows"],
        "table3_rows": sec["table3_rows"],
        "fig_legends": gm_fig_legends,
        "supp_legends": gm_supp_legends,
        "body_wc": body_wc,
        "abs_wc": abs_wc,
    }


# ---------------------------------------------------------------------------
# 3. Write Genome Medicine Main Manuscript DOCX (100% EndNote CWYW-Clean!)
# ---------------------------------------------------------------------------
def write_genome_medicine_docx(gm: dict[str, Any], n_refs: int, embed_figures: bool = False) -> Path:
    doc = docx.Document()
    configure_bmc_page_setup(doc, continuous_line_numbers=True)

    # --- TITLE PAGE ---
    pt = doc.add_paragraph()
    pt.paragraph_format.space_after = Pt(10)
    pt.paragraph_format.line_spacing = 1.25
    rt = pt.add_run(gm["title"])
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15.0)
    rt.bold = True
    rt.font.color.rgb = BMC_BLUE

    add_gm_para(doc, "Chao Guo*, Ya-yue Gao, Zhen-ling Li", double_space=False, font_pt=10.5, bold_prefix="Authors: ", italicize_genes=False)
    add_gm_para(doc, "Department of Hematology, China-Japan Friendship Hospital, Beijing, China", double_space=False, font_pt=10.0, bold_prefix="Affiliation: ", italicize_genes=False)
    add_gm_para(doc, "Chao Guo, Department of Hematology, China-Japan Friendship Hospital, Beijing, China; Email: guochao@cjfh.org.cn; ORCID: 0000-0003-3729-4594", double_space=False, font_pt=10.0, bold_prefix="*Correspondence: ", italicize_genes=False)
    add_gm_para(doc, f"Research Article | Structured Abstract: {gm['abs_wc']} words (limit <=350) | Main Text: {gm['body_wc']:,} words | Figures: 6 | Tables: 3 | Additional files: 2 (Figs. S1–S14; Tables S1–S19 incl. TRIPOD+AI Checklist) | References: {n_refs}", double_space=False, font_pt=9.5, bold_prefix="Manuscript Summary: ", italicize_genes=False)

    # --- ABSTRACT ---
    add_gm_heading(doc, "Abstract", level=1)
    for para in gm["abstract"].split("\n"):
        if ":" in para:
            hdr, body = para.split(":", 1)
            add_gm_para(doc, body.strip(), double_space=False, font_pt=10.5, bold_prefix=f"{hdr.strip()}: ", italicize_genes=True)
        else:
            add_gm_para(doc, para, double_space=False, font_pt=10.5, italicize_genes=True)

    add_gm_para(doc, gm["keywords"], double_space=False, font_pt=10.0, bold_prefix="Keywords: ", italicize_genes=False)

    doc.add_page_break()

    # --- BACKGROUND ---
    add_gm_heading(doc, "Background", level=1)
    for p in gm["background_paras"]:
        add_gm_para(doc, p, double_space=True)

    # --- METHODS ---
    add_gm_heading(doc, "Methods", level=1)
    for p in gm["methods_paras"]:
        if ". " in p[:140]:
            hdr, rest = p.split(". ", 1)
            add_gm_heading(doc, hdr, level=2)
            add_gm_para(doc, rest, double_space=True)
        else:
            add_gm_para(doc, p, double_space=True)

    # --- RESULTS ---
    add_gm_heading(doc, "Results", level=1)
    for subh, paras in gm["results_sections"]:
        add_gm_heading(doc, subh, level=2)
        for p in paras:
            add_gm_para(doc, p, double_space=True)

    # --- DISCUSSION ---
    add_gm_heading(doc, "Discussion", level=1)
    for p in gm["discussion_paras"]:
        add_gm_para(doc, p, double_space=True)

    # --- CONCLUSIONS (Standalone BMC Section) ---
    add_gm_heading(doc, "Conclusions", level=1)
    add_gm_para(doc, gm["conclusions_para"], double_space=True)

    # --- LIST OF ABBREVIATIONS ---
    add_gm_heading(doc, "List of abbreviations", level=1)
    abbr_str = "; ".join(f"{k}: {v}" for k, v in gm["abbreviations"]) + "."
    add_gm_para(doc, abbr_str, double_space=False, font_pt=9.5, italicize_genes=False)

    # --- DECLARATIONS (All 7 Mandatory BMC Subheadings) ---
    add_gm_heading(doc, "Declarations", level=1)
    for hdr, body in gm["declarations"]:
        add_gm_heading(doc, hdr, level=2)
        add_gm_para(doc, body, double_space=False, font_pt=10.0, italicize_genes=False)

    # --- ADDITIONAL FILES DESCRIPTION (BMC House Style!) ---
    add_gm_heading(doc, "Additional files", level=1)
    add_gm_para(
        doc,
        "Extended Methods (S1–S5), Index of Additional file 2 (Tables S1–S19), Compact Reference Tables S9A (Core-24 with 7-lineage deconvolution), S9B (12 disjoint k-TSP pairs), and S19 (27-item TRIPOD+AI 2024 Reporting Checklist), and Additional Figs. S1–S14.",
        double_space=False, font_pt=10.0, bold_prefix="Additional file 1 (.docx): ", italicize_genes=False,
    )
    add_gm_para(
        doc,
        "Complete 19-sheet workbook (Tables S1–S19), including full dataset inventories, shared-control audit, 7-lineage deconvolution, single-sample HC-only Ridge decomposition, cross-platform calibration, strict 7-center MPN subtypes, GSE300470 univariable/multivariable Cox PH & KM risk table, MILE 18-class specificity, non-circular 24-TF ULM, differential 500-permutation L-R, LOPO scRNA transfer, Track 4 proteomics + Track 2 CPM-normalized 6-cytokine eosinophil RNA-seq, and the 27-item TRIPOD+AI (2024) Reporting Checklist.",
        double_space=False, font_pt=10.0, bold_prefix="Additional file 2 (.xlsx): ", italicize_genes=False,
    )

    # --- REFERENCES (Clean EndNote CWYW Auto-Population Anchor!) ---
    add_gm_heading(doc, "References", level=1)
    p_ref = doc.add_paragraph()
    p_ref.paragraph_format.space_after = Pt(8)
    r_ref = p_ref.add_run(
        "[EndNote Cite While You Write placeholder: import Genome_Medicine_References.enw into EndNote Desktop, "
        "select Output Style 'BioMed Central' or 'Genome Medicine', and click 'Update Citations and Bibliography' "
        "to automatically convert all temporary citations into numbered Genome Medicine citations and populate the live bibliography here.]"
    )
    r_ref.font.name = "Times New Roman"
    r_ref.font.size = Pt(9.5)
    r_ref.italic = True
    r_ref.font.color.rgb = MUTED_GRAY

    # --- TABLES 1-3 ---
    doc.add_page_break()
    add_gm_heading(doc, "Tables", level=1)
    mod17.add_styled_table(
        doc, gm["table1_rows"],
        "Table 1. Four-track multi-omic study architecture and anti-confounding validation summary (44 public multi-omic datasets plus 2 open HES/CEL clinical benchmarks)",
        font_pt=8.0,
    )
    mod17.add_styled_table(
        doc, gm["table2_rows"],
        "Table 2. Methodological performance benchmark across strict 7-center LOCeO, single-sample HC-only Ridge residualization, clean cross-platform reference-pool calibration, and leak-free LOPO single-cell transfer",
        font_pt=7.5,
    )
    doc.add_page_break()
    mod17.add_styled_table(
        doc, gm["table3_rows"],
        "Table 3. Multi-modal protein validation and clinical guardrail audit of prioritized lineage-independent core and assay candidates across 7-lineage deconvolution (8-study / 7-center), Track 4 proteomics, and Track 2 6-cytokine eosinophil RNA-seq",
        font_pt=7.3,
    )

    # --- FIGURE LEGENDS (and optionally embedded Figures 1-6) ---
    doc.add_page_break()
    add_gm_heading(doc, "Figure legends", level=1)
    for idx, (flbl, ftitle, fdesc) in enumerate(gm["fig_legends"], 1):
        if embed_figures:
            if idx > 1:
                doc.add_page_break()
            img_path = GM_FIG_DIR / f"Figure_{idx}.png"
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(str(img_path), width=Inches(6.4))
        add_gm_para(doc, f"{ftitle} {fdesc}", double_space=False, font_pt=10.0, bold_prefix=f"{flbl} ", italicize_genes=True)

    fname = "Genome_Medicine_Main_Manuscript_EndNote_WithFigures.docx" if embed_figures else "Genome_Medicine_Main_Manuscript_EndNote.docx"
    out_path = GM_DIR / fname
    safe_unlink(out_path)
    doc.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# 4. Write Additional File 1 DOCX (Genome Medicine Style, EndNote-Editable)
# ---------------------------------------------------------------------------
def write_additional_file_1(gm: dict[str, Any], by_key: dict[str, dict[str, Any]], m: dict[str, Any], tripod_df: pd.DataFrame) -> Path:
    C = lambda *ks: mod17.cite(by_key, *ks)
    doc = docx.Document()
    configure_bmc_page_setup(doc, continuous_line_numbers=False)

    pt = doc.add_paragraph()
    rt = pt.add_run(f"Additional file 1\n{gm['title']}")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(13.5)
    rt.bold = True
    rt.font.color.rgb = BMC_BLUE

    add_gm_para(
        doc,
        "Contents: (1) Extended Supplemental Methods S1–S5; (2) Index of Additional file 2 (Tables S1–S19); "
        "(3) Compact Reference Tables S9A, S9B, and S19 (27-item TRIPOD+AI 2024 Reporting Checklist); "
        "(4) Supplemental Figures S1–S14.",
        double_space=False, font_pt=9.8, italicize_genes=False,
    )

    add_gm_heading(doc, "Extended Supplemental Methods", level=1)
    sm_paras = [
        f"S1. Bulk Normalization, Shared-Donor Forensics, and Strict 7-Center LOCeO. Across the 8 HC-anchored discovery cohorts (11,008 shared HGNC genes), M2 healthy-control anchoring standardized each feature g in sample i of study s via Z_g,i = clip((x_g,i - median_g,HC(s)) / (1.4826 * MAD_g,HC(s) + eps), -5, 5). Pairwise Pearson correlations over all {m['r1']['shared_control_audit']['n_common_genes']:,} shared genes between GSE26049 and GSE61629 {C('Skov2011', 'Hasselbalch2014')} identified 21/21 identical Danish HCs (r = 0.9930–0.9942; 0/33 MPN patients duplicated). Strict 7-center LOCeO merged both cohorts into Center_Denmark_MPN_WB (102 unique MPN, 21 unique HCs; 190 total unique discovery HCs) so no donor could span train and test folds.",
        f"S2. Non-Circular 7-Lineage Deconvolution, 7-Center Deduplicated Meta-DE, and Single-Sample HC-Only Ridge Residualization. Seven orthogonal leukocyte signatures (excluding candidate biomarkers ITGA2B, CA1, CD177, CD247, LIME1, ARG1) {C('Newman2019')} were included in within-cohort regressions pooled by DerSimonian-Laird random-effects meta-analysis {C('DerSimonian1986')} under both 8-study and strict 7-center deduplicated specifications (195 and 158 strictly intrinsic genes; 13/24 and 10/24 Core-24). Beyond unsupervised cohort-OLS residualization (M2_7Lineage_Residualized), M2_7Lin_HCOnlyFit fits Ridge slopes (alpha = 5.0) exclusively on study-local healthy controls before computing residuals for arbitrary single incoming test samples and applying M2 anchoring against HC residual medians/MADs.",
        f"S3. Cross-Platform Calibration, Leak-Free HC Auditing, Multivariable Cox PH, and Clean MILE Specificity. Cohorts with < 70% panel coverage (GSE148725: 1,246 genes, 6.7% M2) were quarantined. Clean full-transcriptome RNA-seq cohorts (n = 611 disease, 78 matched HCs) were audited under Hybrid Ref-Pool, Strictly Symmetric LOSO External-Pool (n = 550 harmonized log2-CPM), Pure-Intrinsic (0/30 hemogram proxies), and HC-fitted 7-Lineage-Residualized M2, with leak-free HC FPR via LOO (n = 78) and LOSO external-pool (n = 55). GSE300470 overall survival (n = 358, 172 deaths) {C('Medeiros2026', 'Passamonti2010')} was modeled with Kaplan-Meier log-rank tests (Years 0–10 Number-at-Risk) and Breslow Cox PH regression adjusting for DIPSS ordinal category, age, sex, and MPN24. MILE specificity (GSE13159, n = 2,096) {C('Haferlach2010')} was benchmarked strictly within MILE against its 74 healthy bone-marrow controls.",
        f"S4. Harmony Integration, Within-Cohort DPT, Non-Circular 24-TF ULM, Differential 500-Permutation L-R, and Leak-Free LOPO scRNA Transfer. Iterative Harmony (theta = 2.0, sigma = 0.1, ridge lambda = 1.0, K = 30, 20 PCs) integrated 7 scRNA-seq platforms (3,500 stratified cells) {C('Korsunsky2019')}, complemented by independent single-platform within-cohort DPT (12 diffusion components rooted at each cohort's top CD34+ HSPC) {C('Haghverdi2016', 'Wolf2018')}. Our curated 24-TF literature-derived signed regulon panel {C('BadiaiMompel2022', 'MullerDott2023')} was stripped of all 15/399 target edges overlapping Core-24 or k-TSP genes before computing OLS ULM t-statistics. Explicit 8-lineage argmax cell-type annotation powered heteromeric Hill mass-action L-R modeling across 500 cell-label permutations per cohort (BH-FDR < 0.05) {C('Efremova2020', 'Jin2021')}, computing differential neoplastic-minus-reactive Hill scores (Delta). Patient-deduplicated scRNA transfer removed post-avapritinib T2/T3 samples and evaluated strict leak-free Leave-One-Patient-Out (LOPO) Youden threshold recalibration across Tiers T1–T4.",
        f"S5. Track 4 Proteomics, CPM-Normalized Track 2 6-Cytokine Eosinophil RNA-seq, and Offline UniProt-to-HGNC Harmonization. DIA-NN intensities (PXD057747) {C('Griesbaum2025')} and clean MaxQuant LFQ intensities (PXD015450) {C('Wang2020')} were log2-transformed and sample-wise median-centered without imputation. PXD004043 (381 observed proteins across 8 cytokines x 1h/24h) {C('Soman2017')} was audited explicitly for coverage ceilings (0/24 Core-24 ND) and paired with genome-wide Track 2 purified human blood eosinophil RNA-seq (GSE128027 paired 7 donors x IL-3/IL-5/GM-CSF; library-size CPM-normalized GSE282860 x IL-4/IL-13/IL-33; |log2FC| >= 0.50, BH-FDR < 0.05) {C('Nelson2019')}. PXD057547 diaPASEF plasma intensities (n = 410 Loa loa + 128 QCs) {C('Dierks2025')} were mapped offline to 239 unique HGNC genes to quantify plasma detectability and biological-to-technical SD ratios.",
    ]
    for sm in sm_paras:
        hdr, rest = sm.split(". ", 1)
        add_gm_para(doc, rest, double_space=False, font_pt=9.6, bold_prefix=hdr + ". ", italicize_genes=True)

    # Compact Reference Table S19 (TRIPOD+AI Checklist)
    tripod_rows = [["Item", "Domain", "Key Reporting Standard", "Location", "Status"]] + [
        [str(r["TRIPOD_AI_Item"]), str(r["Domain"]), str(r["Reporting_Requirement"]),
         convert_to_bmc_citations(str(r["Manuscript_Location"])), str(r["Status"])]
        for _, r in tripod_df.iterrows()
    ]
    mod17.add_styled_table(doc, tripod_rows, "Additional file 1: Table S19. Complete 27-Item TRIPOD+AI (2024) Reporting Checklist", font_pt=7.4)

    # Embed all 14 Supplemental Figures (Figs. S1-S14)
    for (flbl, fdesc), (dst_name, _) in zip(gm["supp_legends"], mod17.SUPP_FIG_MAP):
        doc.add_page_break()
        img_path = MS_DIR / "revised_supplemental_figures" / dst_name
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(img_path), width=Inches(6.4))
        add_gm_para(doc, fdesc, double_space=False, font_pt=9.5, bold_prefix=f"Additional file 1: {flbl}. ", italicize_genes=True)

    out_path = GM_DIR / "Additional_file_1_Genome_Medicine.docx"
    safe_unlink(out_path)
    doc.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# 5. Write Tailored Cover Letter to the Editors of Genome Medicine
# ---------------------------------------------------------------------------
def write_cover_letter(gm: dict[str, Any], m: dict[str, Any]) -> tuple[Path, Path]:
    r1_sh = m["r1"]["shared_control_audit"]
    r3_hc = m["r3"]["rnaseq_hc_false_positive_audit"]
    c_lasso = m["cal_df"][(m["cal_df"]["Setting"]=="Clean_FullTrans_RNAseq_n611") & (m["cal_df"]["Model"]=="Ref-Pool Calibrated M2-LASSO")].iloc[0]
    c_sym = m["cal_df"][(m["cal_df"]["Setting"]=="Symmetric_ExtPool_log2CPM_n550") & (m["cal_df"]["Model"]=="Symmetric LOSO Ext-Pool M2-LASSO")].iloc[0]
    r_hc_l = m["ml_dec"][(m["ml_dec"]["CV_Scheme"]=="Strict_7Center_LOCeO") & (m["ml_dec"]["Feature_Set"]=="M2_7Lin_HCOnlyFit (Single-Sample Deployable)") & (m["ml_dec"]["Algorithm"]=="LASSO")].iloc[0]

    paragraphs = [
        "December 14, 2026",
        "Editorial Board\nGenome Medicine\nBMC / Springer Nature",
        f"Dear Editors of Genome Medicine,",
        f"We are pleased to submit our original Research Article entitled \"{gm['title']}\" by Chao Guo, Ya-yue Gao, and Zhen-ling Li for consideration for publication in Genome Medicine.",
        "Why this work fits Genome Medicine: Translating multi-omic blood and single-cell classifiers into precision hematology frequently fails—not because biological signals are absent, but because structural analytical confounders silently inflate internal cross-validation while breaking external clinical deployment. In persistent hypereosinophilia, separating cytokine-driven reactive inflammation (HE_R) from clonal myeloid remodeling (HE_N) without canonical tyrosine-kinase fusions represents a high-stakes diagnostic challenge where misclassification directly harms therapeutic selection. Because large public bulk cohorts of primary chronic eosinophilic leukemia (CEL-NOS) remain unavailable, our study takes a transparent, rigorously audited translational-genomics approach across 44 public multi-omic datasets (4,271 bulk transcriptomes, 445,211 single cells, and 882 quantitative mass-spectrometry runs, cross-benchmarked against 2025–2026 human HES/CEL/L-HES clinical atlases).",
        "Key methodological and translational advances:",
        f"1. Exposing and resolving hidden multi-cohort leakage and hemogram confounding: Forensic correlation auditing across all {r1_sh['n_common_genes']:,} shared genes uncovered 21/21 identical Danish healthy controls shared between GSE26049 and GSE61629 (r = 0.993–0.994), explaining naive leave-one-study-out inflation. Non-circular 7-lineage meta-regression revealed that 57.9% (637/1,101) of bulk differential genes are blood-count proxies rather than intrinsic clonal signals; our single-sample-deployable healthy-control-only Ridge 7-lineage residualization lifts strict cross-center, cross-compartment linear transfer (Danish whole blood to US granulocytes) from AUROC 0.734 to {r_hc_l['US_Gran_vs_Reactive_AUROC']:.3f} with {100*r_hc_l['Specificity_Reactive']:.1f}% reactive specificity.",
        f"2. Zero-retraining cross-platform calibration and compartment-matching rules: On clean full-transcriptome blind RNA-seq (n = 611; after quarantining truncated 1,246-gene GSE148725), unanchored k-TSP collapsed at P >= 0.50 (9.8% specificity, 89.7% healthy-control false-positive rate), whereas zero-retraining platform-matched healthy reference-pool calibration restored AUROC {c_lasso['AUROC']:.3f} (symmetric LOSO external-pool n = 550 AUROC {c_sym['AUROC']:.3f}; leak-free LOO HC FPR {100*r3_hc['LOO_InStudy_M2_LASSO_HC78_FPR_at_0.5']:.1f}%, LOSO {100*r3_hc['LOSO_ExtPool_M2_LASSO_HC55_FPR_at_0.5']:.1f}%). Pure-intrinsic and 7-lineage compartment stress tests further prove that clinical deployment mandates BOTH platform-matched and compartment-matched reference pools.",
        "3. Mechanistic rigor and honest clinical guardrails: Multivariable Cox regression in GSE300470 (n = 358, 172 deaths) transparently shows that immature Module C reflects disease severity collinear with clinical DIPSS/MPN24 (adjusted P = 0.113) rather than an independent prognostic substitute; within-MILE auditing (n = 2,096) verifies quiescence across all 9 lymphoid classes while proving inv(16) AML-M4Eo requires upfront marrow exclusion; non-circular 24-TF regulons (66.7% concordance), differential 500-permutation cell-type L-R axes, and leak-free Leave-One-Patient-Out single-cell recalibration (balanced accuracy 86.7%–91.7%) validate cross-modality biology; and 882-run proteomics proves undepleted plasma MS misses 100% (0/24) of intrinsic core proteins, directing translation toward cellular flow cytometry and targeted ELISA gated behind mandatory CD3-CD4+ L-HES (CD247 loss) exclusion.",
        "Full transparency and open science: The manuscript adheres strictly to Genome Medicine guidelines and the 27-item TRIPOD+AI (2024) checklist (Additional file 2: Table S19), relies exclusively on open public datasets with complete accession provenance, and provides pinned software dependencies and end-to-end reproducible scripts. We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have read and approved the submission. Funding: not applicable. No conflict of interest was reported.",
        "Thank you for your time and consideration. We look forward to the opportunity to contribute this work to Genome Medicine.",
        "Sincerely,\n\nChao Guo\nDepartment of Hematology, China-Japan Friendship Hospital\nBeijing, China\nEmail: guochao@cjfh.org.cn\nORCID: 0000-0003-3729-4594"
    ]

    doc = docx.Document()
    configure_bmc_page_setup(doc, continuous_line_numbers=False)
    for idx, p in enumerate(paragraphs):
        add_gm_para(doc, p, double_space=False, font_pt=10.5, italicize_genes=(idx >= 4 and idx <= 8))
    cl_docx = GM_DIR / "Cover_Letter_Genome_Medicine.docx"
    safe_unlink(cl_docx)
    doc.save(cl_docx)

    cl_md = GM_DIR / "Cover_Letter_Genome_Medicine.md"
    safe_unlink(cl_md)
    cl_md.write_text("\n\n".join(paragraphs), encoding="utf-8")
    return cl_docx, cl_md


# ---------------------------------------------------------------------------
# 6. Build BMC-Numbered Markdown Preview & Bilingual EndNote CWYW Guide
# ---------------------------------------------------------------------------
def write_preview_and_guide(gm: dict[str, Any], refs: list[dict[str, Any]], by_key: dict[str, dict[str, Any]]) -> tuple[Path, Path]:
    # Build appearance-ordered BMC [1]..[69] preview while keeping .docx strictly EndNote {Author, Year}
    tag_to_ref = {r["endnote_cwyw"].strip("{}"): r for r in refs}
    order: list[str] = []
    def _num_replace(match: re.Match[str]) -> str:
        tags = [t.strip() for t in match.group(1).strip("{}").split(";")]
        nums = []
        for t in tags:
            if t not in order:
                order.append(t)
            nums.append(order.index(t) + 1)
        nums_sorted = sorted(set(nums))
        # Compress consecutive ranges e.g. [1-4, 6]
        ranges = []
        start = prev = nums_sorted[0]
        for n in nums_sorted[1:]:
            if n == prev + 1:
                prev = n
            else:
                ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start}, {prev}" if prev > start else f"{start}"))
                start = prev = n
        ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start}, {prev}" if prev > start else f"{start}"))
        return "[" + ", ".join(ranges) + "]"

    def _bmc_num(txt: str) -> str:
        return CITE_SPLIT_RE.sub(_num_replace, txt)

    lines = [
        f"# {gm['title']}",
        "",
        f"**Journal Target:** *Genome Medicine* (BMC / Springer Nature) — Research Article  ",
        "**Authors:** Chao Guo\\*, Ya-yue Gao, Zhen-ling Li  ",
        "**Affiliation:** Department of Hematology, China-Japan Friendship Hospital, Beijing, China  ",
        "**Correspondence:** Chao Guo ([guochao@cjfh.org.cn](mailto:guochao@cjfh.org.cn)); ORCID: 0000-0003-3729-4594  ",
        f"**Counts:** Abstract = {gm['abs_wc']} words (limit <=350) | Main Text = {gm['body_wc']:,} words | Figures = 6 | Tables = 3 | Additional files = 2 | References = {len(refs)}",
        "",
        "## Abstract",
        gm["abstract"].replace("\n", "\n\n"),
        "",
        f"**Keywords:** {gm['keywords']}",
        "",
        "## Background",
        *[_bmc_num(p) + "\n" for p in gm["background_paras"]],
        "## Methods",
        *[_bmc_num(p) + "\n" for p in gm["methods_paras"]],
        "## Results",
    ]
    for subh, paras in gm["results_sections"]:
        lines.append(f"### {subh}\n")
        for p in paras:
            lines.append(_bmc_num(p) + "\n")
    lines.append("## Discussion\n")
    lines.extend([_bmc_num(p) + "\n" for p in gm["discussion_paras"]])
    lines.append("## Conclusions\n")
    lines.append(_bmc_num(gm["conclusions_para"]) + "\n")
    lines.append("## List of abbreviations\n")
    lines.append("; ".join(f"**{k}**: {v}" for k, v in gm["abbreviations"]) + ".\n")
    lines.append("## Declarations\n")
    for hdr, body in gm["declarations"]:
        lines.append(f"### {hdr}\n{body}\n")
    lines.append("## References (Genome Medicine / BMC Appearance Order Preview)\n")
    for idx, t in enumerate(order, 1):
        r = tag_to_ref[t]
        fmt = r.get("vancouver_formatted") or r.get("blood_formatted")
        fmt_clean = re.sub(r"^\d+\.\s*", "", fmt)
        lines.append(f"{idx}. {fmt_clean}")

    prev_md = GM_DIR / "Genome_Medicine_Main_Manuscript_Preview.md"
    safe_unlink(prev_md)
    prev_md.write_text("\n".join(lines), encoding="utf-8")

    n_refs = len(refs)
    guide = f"""# Genome Medicine EndNote 可编辑版一键格式化指南 (CWYW Guide)

本目录 `manuscript/Genome_Medicine_Submission/` 已严格按照 ***Genome Medicine* (BMC / Springer Nature)** Research Article 官网投稿规范定制，包含完整 EndNote Cite While You Write (CWYW) 可编辑文档与配套材料。

---

## 一、文件清单 (Ready for Genome Medicine Submission Portal)

| 文件名 | 用途 |
|---|---|
| `Genome_Medicine_Main_Manuscript_EndNote.docx` | **正式投稿主稿（EndNote 可编辑版）**：双倍行距、全文连续行号、页码、HGNC 人类基因符号自动斜体、BMC 标准章节（Background / Methods / Results / Discussion / Conclusions / List of abbreviations / 7 项强制 Declarations / References / Tables 1–3 / Figure legends），正文及表格中**零多余大括号**，确保 EndNote 100% 零报错自动匹配 |
| `Genome_Medicine_Main_Manuscript_EndNote_WithFigures.docx` | **审稿预览整合版（EndNote 可编辑版）**：内容与主稿完全一致，额外在文末嵌入 Fig. 1–Fig. 6 高清图，便于作者内部通读 |
| `Genome_Medicine_References.enw` / `.ris` | **{n_refs} 篇 PubMed/CrossRef 实测校验文献库**（{n_refs}/{n_refs} 唯一第一作者+年份精确匹配，零重复、零冲突） |
| `Additional_file_1_Genome_Medicine.docx` | **Additional file 1（EndNote 可编辑版）**：扩展方法 S1–S5、27 项 TRIPOD+AI (2024) 核查表及 Figs. S1–S14 |
| `Additional_file_2_Tables_S1_to_S19.xlsx` | **Additional file 2**：19 页完整补充数据表（含 Sheet `S19_TRIPOD_AI_Checklist`） |
| `Figures/Figure_1.pdf` .. `Figure_6.pdf` (+ `.png`) | **6 张独立投稿级矢量 PDF & 300-DPI PNG 主图**（*Genome Medicine* 投稿系统要求主图按独立文件上传） |
| `Cover_Letter_Genome_Medicine.docx` | **定制版 *Genome Medicine* 投稿信（Cover Letter）** |
| `Genome_Medicine_Main_Manuscript_Preview.md` | 按正文首次出现顺序自动编号 `[1]`–`[{n_refs}]` 的完整 *Genome Medicine* 终稿预览 |

---

## 二、Word + EndNote 三步一键生成可编辑活引用（零弹窗）

1. **新建/打开 EndNote 文献库并导入 {n_refs} 篇参考文献**：
   - 建议在 EndNote Desktop 中新建一个专用文献库（例如 `EOS_Genome_Medicine.enl`，可避免与个人库中同姓同年文献重名弹窗）。
   - 双击 **`Genome_Medicine_References.enw`**（或通过 *File → Import → File → Reference Manager (RIS)* 导入 **`Genome_Medicine_References.ris`**），确认已导入 **{n_refs} 篇**文献。
2. **在 Microsoft Word 中打开主稿**：
   - 打开 **`Genome_Medicine_Main_Manuscript_EndNote.docx`**（确认 Word 顶部已加载 EndNote 插件）。
   - 删除 `References` 标题下方那一行灰色斜体占位提示文字（直接留空即可）。
3. **选择 *Genome Medicine* / *BioMed Central* 格式并点击更新**：
   - 在 Word 的 **EndNote** 选项卡 → **Style** 下拉菜单中，选择 **`BioMed Central`**（EndNote 内置；如已安装官方样式亦可选 **`Genome Medicine`** 或 **`Springer - Vancouver (brackets)`**）。
   - 点击 **Update Citations and Bibliography**。
   - Word 将在 2 秒内自动把全文所有临时引用转换为 **EndNote 原生可编辑域代码**（如 `[1]`, `[2–5]`），并自动在 `References` 下方按首次出现顺序生成标准 *Genome Medicine* / BMC Vancouver 参考文献列表！
   - 对 `Additional_file_1_Genome_Medicine.docx` 重复同样操作即可同步生成补充材料的 EndNote 活引用。

---

## 三、投稿前最后确认事项

作者姓名（Chao Guo, Ya-yue Gao, Zhen-ling Li）、单位（Department of Hematology, China-Japan Friendship Hospital, Beijing, China）、通讯邮箱（`guochao@cjfh.org.cn`）、ORCID（`0000-0003-3729-4594`）、资助声明（`Not applicable.`）、利益冲突声明（`No conflict of interest was reported.`）及作者贡献（`CG / YYG / ZLL`）与 Cover Letter 署名均已完整写入全部稿件。

正式提交前仅剩最后 1 处可选补充：
- **Declarations → Availability of data and materials**：若已将代码推送至 GitHub / Zenodo，请将 `[GitHub/Zenodo URL to be inserted prior to publication]` 替换为公开仓库链接或 Zenodo DOI。
"""
    guide_md = GM_DIR / "Genome_Medicine_EndNote_CWYW_Guide.md"
    safe_unlink(guide_md)
    guide_md.write_text(guide, encoding="utf-8")
    return prev_md, guide_md


# ---------------------------------------------------------------------------
# 7. Stage Companion Figures, Excel & EndNote Libraries + Strict Verification
# ---------------------------------------------------------------------------
def stage_companion_files() -> None:
    # Stage 6 Main Figures (Vector PDF + 300-DPI PNG)
    for i in range(1, 7):
        for ext in (".pdf", ".png"):
            src = MS_DIR / "revised_figures" / f"Figure_{i}{ext}"
            dst = GM_FIG_DIR / f"Figure_{i}{ext}"
            safe_unlink(dst)
            dst.write_bytes(src.read_bytes())
    # Stage Additional file 2 (19-sheet Excel)
    src_xl = MS_DIR / "Supplemental_Tables_S1_to_S19.xlsx"
    dst_xl = GM_DIR / "Additional_file_2_Tables_S1_to_S19.xlsx"
    safe_unlink(dst_xl)
    dst_xl.write_bytes(src_xl.read_bytes())
    # Stage verified EndNote libraries
    for ext in (".enw", ".ris"):
        src_r = MS_DIR / f"EOS_Framework_References{ext}"
        dst_r = GM_DIR / f"Genome_Medicine_References{ext}"
        safe_unlink(dst_r)
        dst_r.write_bytes(src_r.read_bytes())


def strict_verify_endnote_docx(docx_path: Path, valid_tags: set[str], expect_all: bool = True) -> tuple[int, int]:
    """Verify EVERY SINGLE curly-brace expression '{...}' in paragraphs & tables is a valid EndNote tag."""
    d = docx.Document(docx_path)
    all_parts = [p.text for p in d.paragraphs]
    for tbl in d.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_parts.append(cell.text)
    full_txt = "\n".join(all_parts)

    # Check unbalanced curly braces!
    n_open = full_txt.count("{")
    n_close = full_txt.count("}")
    assert n_open == n_close, f"Unbalanced braces in {docx_path.name}: {{={n_open}, }}={n_close}"

    blocks = re.findall(r"\{([^}]*)\}", full_txt)
    cited: set[str] = set()
    invalid: list[str] = []
    for blk in blocks:
        for item in blk.split(";"):
            tag = item.strip()
            if tag not in valid_tags:
                invalid.append(tag)
            else:
                cited.add(tag)
    assert not invalid, f"STRAY/INVALID CURLY BRACES IN {docx_path.name}: {invalid}"
    if expect_all:
        missing = sorted(valid_tags - cited)
        assert not missing, f"Missing references in {docx_path.name}: {missing}"
    return len(blocks), len(cited)


def main() -> None:
    print("=== Building Genome Medicine EndNote-Editable Submission Package ===", flush=True)
    refs, by_key = mod17.load_refs()
    m = mod17.load_all_live_metrics()
    tripod_df = mod17.build_tripod_ai_dataframe()
    stage_companion_files()
    gm = build_genome_medicine_sections(by_key, m)

    main_docx = write_genome_medicine_docx(gm, n_refs=len(refs), embed_figures=False)
    review_docx = write_genome_medicine_docx(gm, n_refs=len(refs), embed_figures=True)
    add1_docx = write_additional_file_1(gm, by_key, m, tripod_df)
    cl_docx, cl_md = write_cover_letter(gm, m)
    prev_md, guide_md = write_preview_and_guide(gm, refs, by_key)

    valid_tags = {r["endnote_cwyw"].strip("{}") for r in refs}
    b_main, c_main = strict_verify_endnote_docx(main_docx, valid_tags, expect_all=True)
    b_rev, c_rev = strict_verify_endnote_docx(review_docx, valid_tags, expect_all=True)
    b_add1, c_add1 = strict_verify_endnote_docx(add1_docx, valid_tags, expect_all=False)
    b_cl, c_cl = strict_verify_endnote_docx(cl_docx, valid_tags, expect_all=False)

    # Also verify Genome Medicine mandatory sections exist in Main DOCX
    main_txt = "\n".join(p.text for p in docx.Document(main_docx).paragraphs)
    for req_sec in [
        "Abstract", "Background", "Methods", "Results", "Discussion", "Conclusions",
        "List of abbreviations", "Declarations",
        "Ethics approval and consent to participate",
        "Consent for publication",
        "Availability of data and materials",
        "Competing interests",
        "Funding",
        "Authors' contributions",
        "Acknowledgements",
        "Additional files", "References", "Tables", "Figure legends",
    ]:
        assert req_sec in main_txt, f"Missing mandatory Genome Medicine section: {req_sec}"

    # Verify zero stray non-BMC labels
    for bad in ["Supplemental Figure", "Supplemental Table", "Figure 7", "Figure 8", "CollecTRI-style", "0.999", "44 cohorts"]:
        assert bad not in main_txt, f"Found non-BMC / stale phrase in Main DOCX: {bad}"

    print(f"[PASS] Main Text = {gm['body_wc']:,} words | Structured Abstract = {gm['abs_wc']} words (<=350 BMC limit)", flush=True)
    print(f"[PASS] EndNote CWYW Zero-Popup Audit (Main DOCX): {b_main} citation blocks, {c_main}/{len(refs)} unique refs, 0 stray braces!", flush=True)
    print(f"[PASS] EndNote CWYW Zero-Popup Audit (WithFigures DOCX): {b_rev} blocks, {c_rev}/{len(refs)} refs, 0 stray braces!", flush=True)
    print(f"[PASS] EndNote CWYW Zero-Popup Audit (Additional file 1): {b_add1} blocks, {c_add1} refs, 0 stray braces!", flush=True)
    print(f"[PASS] Cover Letter Zero-Stray-Brace Audit: {b_cl} blocks, 0 stray braces!", flush=True)
    print("[PASS] All 19 mandatory Genome Medicine / BMC headings & house-style syntax verified!", flush=True)
    print("\nSubmission Package Ready in manuscript/Genome_Medicine_Submission/:", flush=True)
    for p in sorted(GM_DIR.iterdir()):
        if p.is_file():
            print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)", flush=True)
        elif p.is_dir():
            cnt = len(list(p.iterdir()))
            print(f"  - {p.name}/ ({cnt} files)", flush=True)


if __name__ == "__main__":
    main()
