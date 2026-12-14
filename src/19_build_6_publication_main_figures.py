"""
19_build_6_publication_main_figures.py
Generates the complete, streamlined 6-Figure publication suite (300-DPI PNG + vector PDF)
in manuscript/revised_figures/ addressing every P1 & P2 visual, statistical, and layout upgrade:
  - Figure 1 (NEW): Four-Track Multi-Omic Study Architecture (44 Public Datasets) & Anti-Confounding Blueprint
  - Figure 2 (2x3): Forensic Shared-Control Audit, Strict 7-Center LOCeO & 7-Lineage Deconvolution (incl. HC-Only Ridge + adjustText)
  - Figure 3 (2x2): Cross-Platform Gene-Coverage QC, Leak-Free HC FPR & Compartment Calibration (staged from src/13 PNG+PDF)
  - Figure 4 (2x3): Strict 7-Center MPN Subtypes, JAK2 Zygosity, DIPSS, Multivariable Cox KM + Number-at-Risk Table & Clean MILE 18-Class Guardrail (0.999 artifact deleted)
  - Figure 5 (2x3): Harmony scRNA Integration, Within-Cohort DPT, Non-Circular 24-TF Signed ULM (adjustText), Differential Neo-vs-Reac L-R (no truncation) & Leak-Free LOPO Transfer
  - Figure 6 (2x3): Track 4 Proteomics (n=882 MS Runs), Track 2 CPM-Normalized 6-Cytokine Eos RNA-seq & Visual Clinical Triage Flowchart (staged from src/16 PNG+PDF)
"""

from __future__ import annotations

import io
import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

from adjustText import adjust_text
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REV_DIR = RES / "revisions"
SENS_DIR = RES / "sensitivity"
PROT_DIR = RES / "proteomics"
OUT_DIR = ROOT / "manuscript" / "revised_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Hydration-safe CSV reader immune to Windows OneDrive Errno 22 on C-engine open."""
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            text = path.read_text(encoding="utf-8-sig")
            return pd.read_csv(io.StringIO(text), **kwargs)
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed to read CSV {path}: {last_err}")


def safe_read_json(path: Path) -> Any:
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed to read JSON {path}: {last_err}")


def safe_imread(path: Path) -> np.ndarray:
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            return mpimg.imread(io.BytesIO(path.read_bytes()), format="png")
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed to read PNG {path}: {last_err}")


def save_fig_clean(fig: plt.Figure, stem: str) -> None:
    """Write fresh local PNG (300-DPI) + vector PDF, unlinking any stale OneDrive placeholder first."""
    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {})]:
        p = OUT_DIR / f"{stem}{ext}"
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
        fig.savefig(p, bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved {stem}.png & {stem}.pdf")


def kaplan_meier_curve(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(times)
    t = times[order]
    e = events[order]
    uniq_t = np.unique(t[e == 1])
    xs, ys = [0.0], [1.0]
    surv = 1.0
    for ut in uniq_t:
        n_risk = int(np.sum(t >= ut))
        n_ev = int(np.sum((t == ut) & (e == 1)))
        if n_risk > 0:
            surv *= (1.0 - n_ev / n_risk)
            xs.append(float(ut))
            ys.append(float(surv))
    xs.append(float(np.max(t)))
    ys.append(float(surv))
    return np.array(xs), np.array(ys)


# ===========================================================================
# FIGURE 1: Four-Track Multi-Omic Study Architecture & Anti-Confounding Blueprint
# ===========================================================================
def build_figure_1() -> None:
    fig, ax = plt.subplots(figsize=(16.8, 9.6), dpi=300)
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)

    # Banner Title
    ax.text(
        50, 59.8,
        "Four-Track Multi-Omic Study Architecture (44 Public Datasets) & Anti-Confounding Blueprint",
        ha="center", va="center", fontsize=14.0, fontweight="bold", color="#1B365D",
    )
    ax.text(
        50, 57.1,
        "4,271 Bulk Transcriptomes  |  445,211 Single Cells (121,563 Eosinophil-Safe)  |  882 Quantitative MS Runs  |  2025–2026 HES/CEL/L-HES Clinical Benchmarks",
        ha="center", va="center", fontsize=9.6, color="#4A5568",
    )

    # Row 1: Four Data Tracks + Open Benchmarks (y=39..54)
    ax.text(2.0, 54.6, "A. Multi-Omic Public Dataset Architecture (Zero Private Data; Complete GEO / ArrayExpress / PRIDE / iProX Provenance)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#1B365D")

    track_specs = [
        (1.8, 39.2, 22.8, 13.8, "#EBF5FB", "#1F618D",
         "TRACK 1: Systemic Bulk (17 Datasets)",
         "n = 3,971 Blood / Gran / BM Profiles\n"
         "• Discovery HC-Anchored (8 cohorts, n=1,033):\n"
         "  Asthma, Helminths vs DK/US MPN\n"
         "• Blind RNA-seq (8 full-trans, n=611+78 HC)\n"
         "  & External Microarrays (n=330)\n"
         "• GSE300470 MF Survival (n=358, 172 deaths)\n"
         "• MILE 18-Class Lineage Atlas (n=2,096)"),
        (26.1, 39.2, 22.8, 13.8, "#E8F8F5", "#117864",
         "TRACK 2: Purified Eos & Drivers (13)",
         "n = 300 Mechanistic & Perturbation Profiles\n"
         "• BM Stage I–IV Maturation (GSE229822)\n"
         "• Purified HE_R / E0-E1-E2 / 6-Cytokine\n"
         "  RNA-seq (GSE128027, CPM-norm GSE282860)\n"
         "• Grey-Zone HE_US Prednisone (GSE111789)\n"
         "• L-HES CD3−CD4+ T Cells (GSE12079)\n"
         "• FGFR1 / FIP1L1::PDGFRA / GATA1s / JUN-KO"),
        (50.4, 39.2, 22.8, 13.8, "#FEF9E7", "#B7950B",
         "TRACK 3: Single-Cell Atlas (10 Datasets)",
         "445,211 Non-Empty Cells (10x / BD Rhapsody)\n"
         "• Eos-Safe QC (>=150g): +84.9% Eos rescue\n"
         "  (121,563 vs 65,759 cells; E-MTAB-14010)\n"
         "• Reactive Blood/Tissue: Asthma, EoE, CRSwNP\n"
         "• Clonal Myeloid: AdvSM-AHN, CMML, SM BM\n"
         "  (incl. longitudinal avapritinib T1→T3)\n"
         "• Healthy BM & PB References (GSE120221/137864)"),
        (74.7, 39.2, 23.5, 13.8, "#FDEDEC", "#922B21",
         "TRACK 4: Proteomics & HES Benchmarks",
         "n = 882 Quantitative MS Runs (4 Datasets)\n"
         "• PXD057747: HL-60 vs Primary Eos/Neut (5,008g)\n"
         "• PXD015450: Idiopathic HES Skin (2,695g)\n"
         "• PXD004043: 8-Cytokine Eos (381g ceiling)\n"
         "• PXD057547: n=410 Loa loa Plasma diaPASEF\n"
         "• +8 Raw PRIDE/jPOST Archives Catalogued\n"
         "• +2025–2026 HES/CEL/L-HES (PMC12578380/13005461)"),
    ]
    for (x0, y0, w0, h0, fc, ec, hdr, body) in track_specs:
        ax.add_patch(FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.3,rounding_size=0.9", fc=fc, ec=ec, lw=1.6))
        ax.text(x0 + 0.7, y0 + h0 - 1.1, hdr, ha="left", va="top", fontsize=8.4, fontweight="bold", color=ec)
        ax.text(x0 + 0.7, y0 + h0 - 3.0, body, ha="left", va="top", fontsize=7.1, color="#1F2937", linespacing=1.34)

    # Arrows connecting Row 1 -> Row 2
    for xc in [13.2, 37.5, 61.8, 86.4]:
        ax.annotate("", xy=(xc, 34.4), xytext=(xc, 39.0),
                    arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.8, mutation_scale=14))

    # Row 2: Four Anti-Confounding Audits & Methodological Remedies (y=17.5..34.2)
    ax.text(2.0, 35.6, "B. Four Forensic Confounding Audits & Zero-Retraining Algorithmic Remedies (Main Figures 2–5)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#1B365D")

    audit_specs = [
        (1.8, 17.5, 22.8, 16.5, "#FFFFFF", "#2B8CBE",
         "AUDIT 1 (Fig 2A–C)",
         "Batch Leakage & Shared Donors",
         "Trap Exposed:\n"
         "• M0/M1/M3 HC-vs-HC AUROC = 1.00\n"
         "• 21/21 identical Danish HCs shared\n"
         "  in GSE26049/61629 (r=0.993–0.994)\n"
         "Remedy Implemented:\n"
         "• Within-study robust HC-anchoring (M2)\n"
         "• Strict 7-Center LOCeO (190 unique HCs)\n"
         "• Zero-batch Disease vs Local-HC audit"),
        (26.1, 17.5, 22.8, 16.5, "#FFFFFF", "#1B9E77",
         "AUDIT 2 (Fig 2D–F)",
         "7-Lineage Hemogram Confounding",
         "Trap Exposed:\n"
         "• 57.9% (637/1,101) Meta-DE genes are\n"
         "  blood-count proxies (CA1, CD247, CD177)\n"
         "• Pure hemogram fails cross-comp (0.467)\n"
         "Remedy Implemented:\n"
         "• Non-circular 7-lineage meta-regression\n"
         "  isolating 195 intrinsic genes (158 7-ct)\n"
         "• Single-sample HC-Only Ridge resid:\n"
         "  DK WB→US Gran 0.734→0.924 (Spec 98.4%)"),
        (50.4, 17.5, 22.8, 16.5, "#FFFFFF", "#D95F02",
         "AUDIT 3 (Fig 3 & Fig 4)",
         "Cross-Platform Drift & Prognosis",
         "Trap Exposed:\n"
         "• Truncated GSE148725 (1,246g; 6.7% cov)\n"
         "• Unanchored k-TSP Spec=9.8%, HC FPR=89.7%\n"
         "• PB-MNC vs WB/Gran compartment gap\n"
         "Remedy Implemented:\n"
         "• Coverage QC + Symmetric LOSO Pool (0.946)\n"
         "• Leak-free HC FPR: 7.7% LOO / 3.6% LOSO\n"
         "• Pure-Intr (0/30 hemo) & Multivar Cox PH\n"
         "• MILE 18-class specificity (clean ROC)"),
        (74.7, 17.5, 23.5, 16.5, "#FFFFFF", "#7570B3",
         "AUDIT 4 (Fig 5 & Fig 6)",
         "Single-Cell & Protein Translation",
         "Trap Exposed:\n"
         "• >=500g QC erases 46% mature eosinophils\n"
         "• UMI shrinkage (Sens@0.5=0%) & oracle bias\n"
         "• PXD004043 0/24 ND ceiling; plasma MS 0/24\n"
         "Remedy Implemented:\n"
         "• Harmony (iLISI 1.79×) + within-cohort DPT\n"
         "• Non-circular 24-TF ULM + Diff L-R axes\n"
         "• Leak-free LOPO scRNA BalAcc (86.7–91.7%)\n"
         "• Track 2 CPM-norm 6-cyt RNA-seq + Flow/ELISA"),
    ]
    for (x0, y0, w0, h0, fc, ec, tag, subhdr, body) in audit_specs:
        ax.add_patch(FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.3,rounding_size=0.9", fc=fc, ec=ec, lw=1.7))
        # Header pill
        ax.add_patch(FancyBboxPatch((x0 + 0.5, y0 + h0 - 2.6), w0 - 1.0, 2.1, boxstyle="round,pad=0.15,rounding_size=0.5", fc=ec, ec=ec, lw=0.5))
        ax.text(x0 + w0 / 2, y0 + h0 - 1.55, f"{tag}: {subhdr}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF")
        ax.text(x0 + 0.7, y0 + h0 - 3.3, body, ha="left", va="top", fontsize=6.95, color="#1F2937", linespacing=1.32)

    # Arrows connecting Row 2 -> Bottom Deliverable Bar
    for xc in [13.2, 37.5, 61.8, 86.4]:
        ax.annotate("", xy=(xc, 12.6), xytext=(xc, 17.3),
                    arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.8, mutation_scale=14))

    # Row 3: Translational Guardrail Blueprint Bar (y=2.2..12.2)
    ax.add_patch(FancyBboxPatch((1.8, 2.2), 96.4, 10.0, boxstyle="round,pad=0.35,rounding_size=1.0", fc="#1B365D", ec="#0F2342", lw=1.8))
    ax.text(50, 10.3, "C. Validated Clinical Translation Blueprint & Mandatory Safety Guardrails (Fig 6F; Surrogate-Scope Transparent)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF")

    pillars = [
        (3.2, "1. Mandatory Pre-Exclusions", "Exclude CD3−CD4+ L-HES (CD247 loss,\nPMC12578380) & Blast/inv(16) AML\nbefore chronic eosinophilia scoring"),
        (27.5, "2. Dual-Matched Reference Pool", "Deploy locked chemistry with BOTH\nplatform-matched & compartment-matched\nHCs + HC-fitted 7-lin residualization"),
        (52.5, "3. Cellular Flow / Targeted ELISA", "Prioritize CCR3, SIGLEC8, ITGA2B, PNN,\nEXOSC4, VWA5A, KLHL22, CTNS; AVOID\nundepleted plasma MS (0/24 Core)"),
        (76.8, "4. Prospective Clinical Validation", "Validate & recalibrate in WHO/ICC\nprimary CEL-NOS, MLN-TK, L-HES & iHES\n(complementing NGS/FISH & DIPSS)"),
    ]
    for xp, phdr, pbody in pillars:
        ax.add_patch(FancyBboxPatch((xp, 3.0), 21.6, 5.9, boxstyle="round,pad=0.2,rounding_size=0.6", fc="#2A4D7F", ec="#7FB3D5", lw=0.9))
        ax.text(xp + 10.8, 8.1, phdr, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#FDEBD0")
        ax.text(xp + 10.8, 6.5, pbody, ha="center", va="top", fontsize=6.8, color="#FFFFFF", linespacing=1.28)

    plt.tight_layout()
    save_fig_clean(fig, "Figure_1")


# ===========================================================================
# FIGURE 2 (2x3): Shared-Control Audit, Strict 7-Center LOCeO & 7-Lineage Deconvolution
# ===========================================================================
def build_figure_2() -> None:
    audit_df = safe_read_csv(REV_DIR / "gse26049_gse61629_overlap_audit.csv")
    r1 = safe_read_json(REV_DIR / "revision1_loceo_audit_summary.json")
    overlap_summary = r1["shared_control_audit"]
    comp_df = safe_read_csv(REV_DIR / "loceo_vs_naive_loco_benchmark.csv")
    pc_df = safe_read_csv(REV_DIR / "loceo_per_center_and_within_center_audit.csv")

    shift_df = safe_read_csv(REV_DIR / "blood_7lineage_shifts_by_cohort.csv")
    deconv_df = safe_read_csv(REV_DIR / "meta_de_7lineage_deconvolution_full.csv")
    ml_decomp_df = safe_read_csv(REV_DIR / "ml_multilineage_decomposition.csv")
    r2 = safe_read_json(REV_DIR / "revision2_deconvolution_summary.json")

    sns.set_style("whitegrid")
    fig = plt.figure(figsize=(19.8, 12.6), dpi=300)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.28)

    # --- Panel A: Shared Danish HC Forensic Audit ---
    axA = fig.add_subplot(gs[0, 0])
    hc_r = audit_df.loc[audit_df["gse61629_is_hc"], "pearson_r"]
    dis_r = audit_df.loc[~audit_df["gse61629_is_hc"], "pearson_r"]
    hc_gap = audit_df.loc[audit_df["gse61629_is_hc"], "gap_to_second_best"]
    dis_gap = audit_df.loc[~audit_df["gse61629_is_hc"], "gap_to_second_best"]
    axA.scatter(dis_r, dis_gap, c="#2B8CBE", s=42, alpha=0.85, label=f"MPN Patients (n={len(dis_r)}, 0 exact matches)")
    axA.scatter(hc_r, hc_gap, c="#D7301F", s=58, marker="D", alpha=0.92, label=f"Healthy Controls (n={len(hc_r)}, 21/21 exact 1:1!)")
    axA.axvline(0.990, ls="--", color="gray", lw=0.9)
    axA.axhline(0.005, ls="--", color="gray", lw=0.9)
    axA.set_xlabel(f"Max Pearson r vs GSE26049 ({overlap_summary['n_common_genes']:,} shared genes)")
    axA.set_ylabel("Margin Over 2nd-Best Match (Δr)")
    axA.set_title("A. Forensic Audit: 21/21 Shared Danish HCs (GSE26049/61629)", fontweight="bold", fontsize=9.8)
    axA.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    # --- Panel B: Naive 8-Study LOCO vs Strict 7-Center LOCeO ---
    axB = fig.add_subplot(gs[0, 1])
    plot_b = comp_df[comp_df["Representation"].isin(["M2_HC_Anchored_Z", "M3_PlatformFree", "M0_Raw_log2", "M1_ComBat_EB"])].copy()
    plot_b["lbl"] = plot_b["Representation"].str.replace("_HC_Anchored_Z", "").str.replace("_PlatformFree", "").str.replace("_Raw_log2", "").str.replace("_ComBat_EB", "") + " | " + plot_b["Algorithm"]
    plot_b = plot_b.sort_values("US_Gran_vs_Reactive_AUROC", ascending=True)
    y_i = np.arange(len(plot_b))
    axB.barh(y_i + 0.25, plot_b["LOCO_AUROC"], height=0.23, color="#A6BDDB", label="Naive 8-Study LOCO (Shared DK HC)")
    axB.barh(y_i, plot_b["US_Gran_vs_Reactive_AUROC"], height=0.23, color="#045A8D", label="Strict LOCeO: DK WB → US Gran")
    axB.barh(y_i - 0.25, plot_b["DK_WB_vs_Reactive_AUROC"], height=0.23, color="#E34A33", label="Strict LOCeO: K=1 US Gran → DK WB")
    for yi, (v_us, hc_v) in enumerate(zip(plot_b["US_Gran_vs_Reactive_AUROC"], plot_b["UniqueHC_NegCtrl_AUROC"])):
        axB.text(max(v_us, 0.5) + 0.015, yi, f"US={v_us:.2f} (HC={hc_v:.2f})", va="center", fontsize=6.4)
    axB.set_yticks(y_i)
    axB.set_yticklabels(plot_b["lbl"], fontsize=7.0)
    axB.set_xlim(0.0, 1.28)
    axB.axvline(0.5, ls="--", color="gray", lw=0.8)
    axB.set_xlabel("Out-of-Center AUROC")
    axB.set_title("B. Shared-HC Inflation & Directional Cross-Center Asymmetry", fontweight="bold", fontsize=9.8)
    axB.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, framealpha=0.95)

    # --- Panel C: Zero-Batch Within-Center AUROC ---
    axC = fig.add_subplot(gs[0, 2])
    sub_c = pc_df[(pc_df["model"] == "M2_HCA | LASSO") & (~pc_df["center_id"].str.startswith("Denmark_subcohort"))].copy()
    sub_c = sub_c.sort_values("within_center_Disease_vs_HC_AUROC", ascending=True)
    cols_c = ["#D7301F" if a == "neoplastic" else "#2B8CBE" for a in sub_c["true_arm"]]
    axC.barh(sub_c["center_id"], sub_c["within_center_Disease_vs_HC_AUROC"], color=cols_c, alpha=0.88)
    axC.axvline(0.5, ls="--", color="black", lw=0.9, label="Chance (Expected for Reactive vs HC)")
    for yi, v in enumerate(sub_c["within_center_Disease_vs_HC_AUROC"]):
        axC.text(v + 0.015, yi, f"{v:.3f}", va="center", fontsize=7.5)
    axC.set_xlim(0.0, 1.08)
    axC.set_xlabel("Within-Center Disease vs Matched-HC AUROC (M2-LASSO)")
    axC.set_title("C. Zero-Batch Cross-Center Test (Disease vs Local HC)", fontweight="bold", fontsize=9.8)
    axC.tick_params(axis="y", labelsize=7.4)
    axC.legend(fontsize=7.0, loc="lower right")

    # --- Panel D: 7-Lineage Hemogram Shifts Heatmap (Clean WB/Gran Labels!) ---
    axD = fig.add_subplot(gs[1, 0])
    lin_cols = ["Eosinophil", "Neutrophil", "Platelet_Mk", "Erythroid", "T_NK_Cell", "B_Cell", "Monocyte"]
    COMP_MAP = {"whole_blood": "WB", "granulocytes": "Gran"}
    hm = shift_df.set_index("study_id")[[f"Z_{c}" for c in lin_cols]]
    hm.columns = ["Eos", "Neut", "Plt/Mk", "Eryth", "T/NK", "B Cell", "Mono"]
    hm.index = [f"{r['arm'][:3].upper()} | {r['study_id']} ({COMP_MAP.get(r['compartment'], r['compartment'])})" for _, r in shift_df.iterrows()]
    sns.heatmap(hm, cmap="RdBu_r", center=0.0, vmin=-2.2, vmax=2.2, annot=True, fmt=".2f", annot_kws={"size": 7.4}, ax=axD)
    axD.set_title("D. 7-Lineage Hemogram Shifts (Disease vs Matched-HC Z)", fontweight="bold", fontsize=9.8)
    axD.tick_params(axis="x", rotation=25, labelsize=8.0)
    axD.tick_params(axis="y", labelsize=7.5)

    # --- Panel E: Signal Survival After 7-Lineage Adjustment (adjustText!) ---
    axE = fig.add_subplot(gs[1, 1])
    pal_cls = {
        "Intrinsic_Lineage_Independent": "#1B9E77",
        "Partially_Lineage_Attenuated": "#E6AB02",
        "Hemogram_Remodeling_Proxy": "#D95F02",
    }
    axE.scatter(deconv_df["delta_Neo_vs_Reac_adj"], deconv_df["delta_7lin_8st"], s=6, alpha=0.18, c="#999999")
    for cls_name, col in pal_cls.items():
        mk = deconv_df["in_core_24"] & (deconv_df["deconvolution_class"] == cls_name)
        if mk.any():
            axE.scatter(
                deconv_df.loc[mk, "delta_Neo_vs_Reac_adj"],
                deconv_df.loc[mk, "delta_7lin_8st"],
                s=46, c=col, edgecolor="black", lw=0.5, zorder=4,
                label=f"Core-24: {cls_name.replace('_', ' ')} ({int(mk.sum())})",
            )
    texts_e = []
    annot_g = ["ITGA2B", "CA1", "CD177", "CD247", "LAPTM4B", "SLC7A11", "PNN", "VWA5A", "IMP3", "CHAT", "KLHL22", "CTNS", "RHOD"]
    for _, r in deconv_df[deconv_df["gene"].isin(annot_g)].iterrows():
        texts_e.append(axE.text(r["delta_Neo_vs_Reac_adj"], r["delta_7lin_8st"], r["gene"], fontsize=6.9, fontweight="bold", color="#1A1A1A", zorder=6))
    lims = [-2.05, 2.05]
    axE.plot(lims, lims, "k--", lw=0.8)
    axE.axhline(0, color="gray", ls=":", lw=0.7)
    axE.axvline(0, color="gray", ls=":", lw=0.7)
    axE.set_xlim(lims)
    axE.set_ylim(lims)
    adjust_text(
        texts_e, ax=axE,
        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6),
        force_text=(1.1, 1.3), force_points=(0.5, 0.6), expand=(1.35, 1.55),
    )
    axE.set_xlabel("Original Eos-Adjusted Meta-DE Δ")
    axE.set_ylabel("Full 7-Lineage-Adjusted Meta-DE Δ")
    axE.set_title(f"E. Signal Survival After 7-Lineage Adjustment (r={r2['global_corr_eos_vs_7lineage_meta_de']:.3f})", fontweight="bold", fontsize=9.8)
    axE.legend(fontsize=6.6, loc="upper left", framealpha=0.92)

    # --- Panel F: ML Decomposition incl. Single-Sample HC-Only Ridge Fit ---
    axF = fig.add_subplot(gs[1, 2])
    dec_p = ml_decomp_df[ml_decomp_df["CV_Scheme"] == "Strict_7Center_LOCeO"].copy()
    short_fs = {
        "M2_Full_Original (Combined)": "M2 Original (Combined)",
        "M2_7Lineage_Residualized (Pure Intrinsic)": "M2 7-Lin Resid (Cohort OLS)",
        "M2_7Lin_HCOnlyFit (Single-Sample Deployable)": "M2 7-Lin Resid (HC-Only Ridge)",
        "Lineage_7Scores_Only (Pure Hemogram Shift)": "Lineage 7-Scores Only",
    }
    dec_p["Feature_Label"] = dec_p["Feature_Set"].map(short_fs)
    sns.barplot(
        data=dec_p, x="Algorithm", y="US_Gran_vs_Reactive_AUROC", hue="Feature_Label",
        palette=["#045A8D", "#1B9E77", "#66A61E", "#D95F02"], ax=axF,
    )
    axF.set_ylim(0.38, 1.15)
    axF.axhline(0.5, ls="--", color="gray", lw=0.8)
    axF.set_ylabel("Strict Cross-Center AUROC (DK WB → US Gran)")
    axF.set_title("F. Cross-Compartment Rescue (Cohort OLS vs HC-Only Ridge)", fontweight="bold", fontsize=9.8)
    axF.legend(fontsize=6.6, loc="upper right", framealpha=0.93)
    for p in axF.patches:
        h = p.get_height()
        if h > 0.05:
            axF.annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2, h + 0.008), ha="center", va="bottom", fontsize=6.3)

    save_fig_clean(fig, "Figure_2")


# ===========================================================================
# FIGURE 4 (2x3): Strict 7-Center MPN Subtypes, JAK2 Zygosity, DIPSS,
#                 Multivariable Cox KM + Number-at-Risk Table & Clean MILE 18-Class
# ===========================================================================
def build_figure_4() -> None:
    sub7 = safe_read_csv(SENS_DIR / "mpn_subtype_7center_loceo_check.csv")
    mpn_df = safe_read_csv(SENS_DIR / "mpn_subtype_and_genotype_sensitivity.csv")
    surv_df = safe_read_csv(SENS_DIR / "gse300470_patient_survival_data.csv")
    risk_df = safe_read_csv(SENS_DIR / "gse300470_km_risk_table.csv")
    mile_df = safe_read_csv(SENS_DIR / "mile_gse13159_18class_specificity.csv")
    ms = safe_read_json(SENS_DIR / "sensitivity_analysis_master_summary.json")
    cox = ms["gse300470_multivariable_cox"]
    jak2_tr = ms["gse54644_jak2_zygosity_trend"]
    g300_mc = [x for x in ms["gse300470_prognostic"] if x["signature"] == "Module_C_BM_Immature"][0]

    sns.set_style("whitegrid")
    fig = plt.figure(figsize=(20.2, 12.8), dpi=300)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.30)

    # --- Panel A: Strict 7-Center LOCeO MPN Clinical Subtype Sensitivity (US Gran GSE54644) ---
    axA = fig.add_subplot(gs[0, 0])
    us_sub = sub7[sub7["scope"] == "US_Gran_GSE54644_StrictOutOfCenter"].copy()
    reg_map = {
        "Naive_8Study_LOCO_Orig": "Naive 8-Study LOCO (Orig)",
        "Strict_7Center_LOCeO_Orig": "Strict 7-Center LOCeO (Orig)",
        "Strict_7Center_LOCeO_7LinResid_OLS": "Strict 7-Center 7-Lin Resid (OLS)",
        "Strict_7Center_LOCeO_7LinResid_HCOnly": "Strict 7-Center 7-Lin Resid (HC-Only)",
    }
    us_sub["Regime_Label"] = us_sub["regime"].map(reg_map)
    dx_lbl = {"PV": "PV\n(n=28)", "PMF_MF": "PMF/MF\n(n=18)", "ET": "ET\n(n=47)"}
    us_sub["Subtype_Label"] = us_sub["subtype"].map(dx_lbl)
    sns.barplot(
        data=us_sub, x="Subtype_Label", y="AUROC_vs_Reactive", hue="Regime_Label",
        order=["PV\n(n=28)", "PMF/MF\n(n=18)", "ET\n(n=47)"],
        palette=["#A6BDDB", "#045A8D", "#1B9E77", "#66A61E"], ax=axA,
    )
    axA.set_ylim(0.45, 1.15)
    axA.axhline(0.5, ls="--", color="gray", lw=0.8)
    for p in axA.patches:
        h = p.get_height()
        if h > 0.05:
            axA.annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2, h + 0.008), ha="center", va="bottom", fontsize=6.4)
    axA.set_xlabel("MPN Clinical Subtype (Out-of-Center US Granulocytes)")
    axA.set_ylabel("Out-of-Center AUROC vs All Reactive")
    axA.set_title("A. Strict 7-Center LOCeO MPN Subtype Sensitivity", fontweight="bold", fontsize=9.8)
    axA.legend(fontsize=6.4, loc="upper right", framealpha=0.93)

    # --- Panel B: Driver Genotype & JAK2V617F Zygosity Scaling (GSE54644) ---
    axB = fig.add_subplot(gs[0, 1])
    g54 = mpn_df[(mpn_df["cohort"] == "GSE54644") & (mpn_df["stratification"].isin(["Driver_Zygosity", "TET2_CoMutation"]))].copy()
    geno_order = [
        ("Normal_Gran", "Normal\nGran"),
        ("Triple_Negative_or_JAK2WT", "TN /\nJAK2-WT"),
        ("CALR_Mutant", "CALR+"),
        ("JAK2V617F_Heterozygous", "JAK2\nHet"),
        ("MPL_W515_Mutant", "MPL\nW515+"),
        ("JAK2V617F_Homozygous", "JAK2\nHom"),
        ("TET2_MUT", "TET2\nCo-Mut"),
    ]
    g_rows = []
    for key, lbl in geno_order:
        hit = g54[g54["subgroup"] == key]
        if not hit.empty:
            r = hit.iloc[0]
            g_rows.append({"label": f"{lbl}\n(n={int(r['n'])})", "meanP": r["mean_P_LASSO_or_kTSP"], "auc": r["AUROC_vs_Reactive_LOCO"], "key": key})
    gdf = pd.DataFrame(g_rows)
    bcols = ["#31A354" if "Normal" in k else ("#D7301F" if "Triple" in k else ("#8C2D04" if "Hom" in k or "TET2" in k else "#F16913")) for k in gdf["key"]]
    xi_b = np.arange(len(gdf))
    axB.bar(xi_b, gdf["meanP"], color=bcols, alpha=0.90, edgecolor="#222222", lw=0.6)
    axB.axhline(0.5, ls="--", color="red", lw=1.0)
    for i, r in gdf.iterrows():
        au_s = f"\nAUC={r['auc']:.2f}" if pd.notna(r["auc"]) else ""
        axB.text(i, r["meanP"] + 0.02, f"{r['meanP']:.2f}{au_s}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    axB.set_xticks(xi_b)
    axB.set_xticklabels(gdf["label"], fontsize=7.0)
    axB.set_ylim(0, 1.12)
    axB.set_ylabel("Mean Predicted Neoplastic Probability (M2-LASSO)")
    axB.set_title(f"B. JAK2V617F Zygosity & Driver Scaling (ρ={jak2_tr['spearman_rho_incl_normal']:.3f}, p={jak2_tr['p_incl_normal']:.1e})", fontweight="bold", fontsize=9.6)

    # --- Panel C: GSE300470 Module C vs DIPSS Clinical Risk ---
    axC = fig.add_subplot(gs[0, 2])
    dipss_order = ["Low", "Intermediate-1", "Intermediate-2", "High"]
    dipss_pal = {"Low": "#74C476", "Intermediate-1": "#FED976", "Intermediate-2": "#FD8D3C", "High": "#BD0026"}
    sns.boxplot(data=surv_df, x="char_dipss_category", y="Module_C_BM_Immature", order=dipss_order, palette=dipss_pal, width=0.55, fliersize=1.8, ax=axC)
    sns.stripplot(data=surv_df, x="char_dipss_category", y="Module_C_BM_Immature", order=dipss_order, color="#222222", size=2.1, alpha=0.42, ax=axC)
    axC.set_xlabel("DIPSS Clinical Prognostic Risk Category (GSE300470, n=358)")
    axC.set_ylabel("Module C Score (BM Immature Axis)")
    axC.set_title(f"C. Module C Tracks DIPSS (ρ={g300_mc['DIPSS_spearman_rho']:.3f}, p={g300_mc['DIPSS_p']:.1e}) & MPN24 (ρ={g300_mc['MPN24_spearman_rho']:.3f})", fontweight="bold", fontsize=9.5)

    # --- Panel D: KM Overall Survival + Aligned Number-at-Risk Table + Multivariable Cox Callout ---
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[4.2, 1.35], hspace=0.06)
    axD = fig.add_subplot(gs_d[0])
    axD_tbl = fig.add_subplot(gs_d[1], sharex=axD)

    vs = surv_df[["os_years", "os_event", "Module_C_High", "Module_C_BM_Immature"]].dropna()
    med_mc = float(vs["Module_C_BM_Immature"].median())
    hi_mk = vs["Module_C_High"] == 1.0
    x_lo, y_lo = kaplan_meier_curve(vs.loc[~hi_mk, "os_years"].to_numpy(), vs.loc[~hi_mk, "os_event"].to_numpy())
    x_hi, y_hi = kaplan_meier_curve(vs.loc[hi_mk, "os_years"].to_numpy(), vs.loc[hi_mk, "os_event"].to_numpy())
    axD.step(x_lo, y_lo, where="post", color="#2B8CBE", lw=2.2, label=f"Module C Low (<{med_mc:.3f}, n={(~hi_mk).sum()})")
    axD.step(x_hi, y_hi, where="post", color="#BD0026", lw=2.2, label=f"Module C High (≥{med_mc:.3f}, n={hi_mk.sum()})")
    axD.set_xlim(-0.3, 12.4)
    axD.set_ylim(0.0, 1.04)
    axD.set_ylabel("Overall Survival Probability")
    axD.tick_params(labelbottom=False)
    axD.set_title(f"D. GSE300470 Overall Survival (Log-Rank p={g300_mc['OS_logrank_p']:.1e}) & Multivar Cox", fontweight="bold", fontsize=9.6)
    axD.legend(fontsize=7.3, loc="lower left", framealpha=0.92)

    u_mc = cox["univar_moduleC_perSD"]
    m_mc = cox["multivar_moduleC_perSD_adj_clinical"]
    m_hi = cox["multivar_moduleC_high_adj_clinical"]
    c_base = cox["c_indices"]["Clinical_Base_DIPSS_Age_Sex"]
    c_mod = cox["c_indices"]["Multivar_ModuleC_perSD_adj_DIPSS_Age_Sex"]
    axD.text(
        0.98, 0.96,
        "Cox PH Models (n=358, 172 deaths):\n"
        f"• Univar Mod C/SD: HR={u_mc['HR_95CI_str']} (p={u_mc['wald_p']:.1e})\n"
        f"• Adj. DIPSS+Age+Sex:\n"
        f"  Mod C/SD HR={m_mc['HR_95CI_str']} (p={m_mc['wald_p']:.3f})\n"
        f"  Mod C High HR={m_hi['HR_95CI_str']} (p={m_hi['wald_p']:.3f})\n"
        f"• C-index: Clin {c_base:.3f} vs +Mod C {c_mod:.3f}\n"
        "  (Collinear with DIPSS/MPN24 severity)",
        transform=axD.transAxes, va="top", ha="right", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFFDF0", ec="#888888", lw=0.8),
    )

    # Number-at-Risk Table aligned cleanly at Years 0, 2, 4, 6, 8, 10
    axD_tbl.set_xlim(-0.3, 12.4)
    axD_tbl.set_ylim(0, 2.6)
    axD_tbl.spines["top"].set_visible(False)
    axD_tbl.spines["right"].set_visible(False)
    axD_tbl.spines["left"].set_visible(False)
    axD_tbl.set_yticks([0.65, 1.85])
    axD_tbl.set_yticklabels(["Mod C High", "Mod C Low"], fontsize=7.0, fontweight="bold")
    axD_tbl.get_yticklabels()[0].set_color("#BD0026")
    axD_tbl.get_yticklabels()[1].set_color("#2B8CBE")
    axD_tbl.grid(False)
    axD_tbl.set_xticks([0, 2, 4, 6, 8, 10, 12])
    axD_tbl.set_xlabel("Overall Survival Time (Years; Number at Risk Shown Below)")
    r_lo = risk_df[risk_df["group"] == "Module C Low"].iloc[0]
    r_hi = risk_df[risk_df["group"] == "Module C High"].iloc[0]
    for tp in [0, 2, 4, 6, 8, 10]:
        axD_tbl.text(tp, 1.85, str(int(r_lo[f"yr_{tp}"])), ha="center", va="center", fontsize=7.3, color="#2B8CBE", fontweight="bold")
        axD_tbl.text(tp, 0.65, str(int(r_hi[f"yr_{tp}"])), ha="center", va="center", fontsize=7.3, color="#BD0026", fontweight="bold")

    # --- Panel E: MILE (GSE13159, n=2,096) 18 WHO Classes (Lymphoid Quiescence vs Myeloid) ---
    axE = fig.add_subplot(gs[1, 1])
    lin_pal = {
        "AML_M4Eo_inv16": "#BD0026", "CML": "#E34A33", "MDS": "#FD8D3C", "AML_Other": "#FC4E2A",
        "Healthy_BM": "#31A354", "Lymphoid_ALL": "#756BB1", "Lymphoid_CLL": "#2B8CBE",
    }
    mp = mile_df.sort_values("mean_M2_ENet", ascending=True).copy()
    short_who = mp["who_class"].str.replace("non-leukemia and healthy bone marrow", "Healthy BM (n=74)")
    short_who = short_who.str.replace("aml with normal karyotype + other abnormalities", "AML normal karyo.")
    short_who = short_who.str.replace("aml complex aberrant karyotype", "AML complex karyo.")
    short_who = short_who.str.replace("c-all/pre-b-all without t(9;22)", "c-ALL/pre-B-ALL Ph-")
    short_who = short_who.str.replace("c-all/pre-b-all with t(9;22)", "c-ALL/pre-B-ALL Ph+")
    short_who = short_who.str.replace("all with hyperdiploid karyotype", "ALL hyperdiploid")
    short_who = short_who.str.replace("aml with inv(16)/t(16;16)", "AML inv(16) M4Eo")
    yi_e = np.arange(len(mp))
    cols_e = [lin_pal.get(l, "#888888") for l in mp["lineage_group"]]
    axE.barh(yi_e, mp["mean_M2_ENet"], color=cols_e, alpha=0.90)
    hc_val = float(mp.loc[mp["lineage_group"] == "Healthy_BM", "mean_M2_ENet"].iloc[0])
    axE.axvline(hc_val, ls="--", color="#31A354", lw=1.2, label=f"Healthy BM ({hc_val:.3f})")
    axE.set_yticks(yi_e)
    axE.set_yticklabels([f"{nm} (n={int(n)})" if "n=" not in nm else nm for nm, n in zip(short_who, mp["n"])], fontsize=6.6)
    axE.set_xlim(0, 0.165)
    axE.set_xlabel("Mean Frozen M2-ElasticNet Probability (BM-Anchored)")
    axE.set_title("E. MILE Atlas (n=2,096): 18 WHO Classes (Lymphoid Quiescent)", fontweight="bold", fontsize=9.6)
    axE.legend(fontsize=7.0, loc="lower right")

    # --- Panel F: CLEAN Within-MILE Specificity Audit (Zero BM-vs-Blood 0.999 Artifact!) ---
    axF = fig.add_subplot(gs[1, 2])
    m_nonhc = mile_df[mile_df["lineage_group"] != "Healthy_BM"].copy()
    grp_auc = m_nonhc.groupby("lineage_group")[["AUROC_vs_HealthyBM_M2ENet", "AUROC_vs_HealthyBM_M2XGB", "AUROC_vs_HealthyBM_kTSP"]].mean()
    # Also include Complex AML specifically as top myeloid benchmark
    cx = mile_df[mile_df["who_class"].str.contains("complex", case=False)]
    rows_f = []
    for k, lbl in [
        ("Lymphoid_CLL", "Lymphoid: CLL (n=448)"),
        ("Lymphoid_ALL", "Lymphoid: ALL (n=750)"),
        ("AML_M4Eo_inv16", "AML inv(16) M4Eo (n=28)"),
        ("CML", "Myeloid: CML (n=76)"),
        ("MDS", "Myeloid: MDS (n=206)"),
        ("AML_Other", "Myeloid: Other AML (n=514)"),
    ]:
        if k in grp_auc.index:
            rows_f.append({
                "Group": lbl,
                "M2-ElasticNet": grp_auc.loc[k, "AUROC_vs_HealthyBM_M2ENet"],
                "M2-XGBoost": grp_auc.loc[k, "AUROC_vs_HealthyBM_M2XGB"],
                "k-TSP (Unanchored)": grp_auc.loc[k, "AUROC_vs_HealthyBM_kTSP"],
            })
    if not cx.empty:
        rows_f.append({
            "Group": f"AML Complex Karyo. (n={int(cx['n'].iloc[0])})",
            "M2-ElasticNet": float(cx["AUROC_vs_HealthyBM_M2ENet"].iloc[0]),
            "M2-XGBoost": float(cx["AUROC_vs_HealthyBM_M2XGB"].iloc[0]),
            "k-TSP (Unanchored)": float(cx["AUROC_vs_HealthyBM_kTSP"].iloc[0]),
        })
    fdf = pd.DataFrame(rows_f).melt(id_vars="Group", var_name="Model", value_name="AUROC_vs_HealthyBM")
    sns.barplot(data=fdf, y="Group", x="AUROC_vs_HealthyBM", hue="Model", palette=["#045A8D", "#E34A33", "#A6BDDB"], ax=axF)
    axF.axvline(0.5, ls="--", color="black", lw=0.9)
    axF.set_xlim(0.0, 1.12)
    axF.set_xlabel("Within-MILE AUROC vs Healthy Bone Marrow (n=74)")
    axF.set_ylabel("")
    axF.set_title("F. Clean Within-MILE Specificity (AML-M4Eo Silent → Exclude)", fontweight="bold", fontsize=9.6)
    axF.tick_params(axis="y", labelsize=7.2)
    axF.legend(fontsize=6.8, loc="lower right", framealpha=0.94)
    m4_row = mile_df[mile_df["lineage_group"] == "AML_M4Eo_inv16"].iloc[0]
    n_lym_le50 = int((mile_df[mile_df["lineage_group"].str.startswith("Lymphoid")]["AUROC_vs_HealthyBM_M2ENet"] <= 0.50).sum())
    n_lym_tot = int(mile_df["lineage_group"].str.startswith("Lymphoid").sum())
    axF.text(
        0.98, 0.96,
        "Guardrail Verified:\n"
        f"• M2-ENet: {n_lym_le50}/{n_lym_tot} Lymphoid ≤ 0.50\n"
        f"• AML-M4Eo vs Healthy BM:\n"
        f"  ENet={m4_row['AUROC_vs_HealthyBM_M2ENet']:.2f}, k-TSP={m4_row['AUROC_vs_HealthyBM_kTSP']:.2f}\n"
        "  (BM-vs-Blood artifact removed)",
        transform=axF.transAxes, va="top", ha="right", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5EE", ec="#D95F02", lw=0.8),
    )

    save_fig_clean(fig, "Figure_4")


# ===========================================================================
# FIGURE 5 (2x3): Harmony scRNA Integration, Within-Cohort DPT, Non-Circular
#                 24-TF ULM, Differential Neo-vs-Reac L-R & LOPO Transfer
# ===========================================================================
def build_figure_5() -> None:
    wdpt = safe_read_csv(REV_DIR / "scrna_within_cohort_dpt_validation.csv")
    tf_nc = safe_read_csv(REV_DIR / "tf_ulm_noncircular_audit.csv")
    lr_diff = safe_read_csv(REV_DIR / "lr_differential_neo_vs_reac.csv")
    dedup_m = safe_read_csv(REV_DIR / "scrna_deduplicated_transfer_metrics.csv")
    r4 = safe_read_json(REV_DIR / "revision4_scrna_upgrade_summary.json")
    harm = r4["harmony_integration_benchmark"]
    tf_meta = r4["noncircular_24tf_audit"]

    # Crop crisp Unintegrated & Harmony UMAP panels cleanly from saved fig20_harmony_integration_and_within_cohort_dpt.png
    f20_img = safe_imread(REV_DIR / "fig20_harmony_integration_and_within_cohort_dpt.png")
    H, W = f20_img.shape[:2]
    umap_raw_crop = f20_img[:, : int(W * 0.332)]
    umap_harm_crop = f20_img[:, int(W * 0.336) : int(W * 0.640)]

    sns.set_style("whitegrid")
    fig = plt.figure(figsize=(21.8, 12.8), dpi=300)
    gs_top = gridspec.GridSpec(1, 3, figure=fig, top=0.96, bottom=0.54, left=0.05, right=0.98, wspace=0.26)
    gs_bot = gridspec.GridSpec(1, 3, figure=fig, top=0.45, bottom=0.08, left=0.05, right=0.98, wspace=0.62)

    # --- Panel A & B: Unintegrated vs Harmony-Integrated Multi-Platform UMAP ---
    axA = fig.add_subplot(gs_top[0, 0])
    axA.imshow(umap_raw_crop)
    axA.axis("off")

    axB = fig.add_subplot(gs_top[0, 1])
    axB.imshow(umap_harm_crop)
    axB.axis("off")

    # --- Panel C: Independent Within-Cohort Single-Platform DPT Heatmap ---
    axC = fig.add_subplot(gs_top[0, 2])
    piv_dpt = wdpt.pivot(index="signature", columns="study_id", values="spearman_rho_vs_within_DPT")
    sig_ord = ["BM_StageIV_Mat", "BM_StageI_II_Imm", "Module_A_Reactive", "Module_B_Clonal_TK", "Module_C_BM_Immature"]
    col_ord = ["GSE120221", "GSE222830", "GSE249445"]
    piv_dpt = piv_dpt.reindex(index=sig_ord, columns=col_ord)
    piv_dpt.index = ["BM Stage IV\n(Mature)", "BM Stage I–II\n(Immature)", "Module A\n(Reactive)", "Module B\n(Clonal TK)", "Module C\n(BM Imm.)"]
    piv_dpt.columns = ["GSE120221\n(Healthy BM)", "GSE222830\n(Clonal SM BM)", "GSE249445\n(Clonal PB WBC)"]
    sns.heatmap(piv_dpt, annot=True, fmt="+.2f", cmap="RdBu_r", center=0.0, vmin=-0.65, vmax=0.65, annot_kws={"size": 8.2, "fontweight": "bold"}, ax=axC)
    axC.set_title("C. Independent Within-Cohort DPT (Single-Platform ρ)", fontweight="bold", fontsize=9.8)
    axC.set_xlabel("")
    axC.set_ylabel("")
    axC.tick_params(axis="x", labelsize=7.6)
    axC.tick_params(axis="y", labelsize=7.6)

    # --- Panel D: Non-Circular Curated 24-TF Signed ULM (adjustText Zero Overlap!) ---
    axD = fig.add_subplot(gs_bot[0, 0])
    conc = tf_nc["concordant_noncirc"].astype(bool)
    axD.scatter(tf_nc.loc[~conc, "bulk_ULM_Cohens_d_noncirc"], tf_nc.loc[~conc, "scRNA_HCAnchored_ULM_delta_t"],
                s=52, c="#BDBDBD", edgecolors="#333333", lw=0.6, label=f"Discordant ({int((~conc).sum())}/24, incl. GATA1)")
    axD.scatter(tf_nc.loc[conc, "bulk_ULM_Cohens_d_noncirc"], tf_nc.loc[conc, "scRNA_HCAnchored_ULM_delta_t"],
                s=64, c="#1B9E77", edgecolors="black", lw=0.7, zorder=4, label=f"Concordant ({int(conc.sum())}/24; {tf_meta['concordant_noncirc_pct']:.1f}%)")
    axD.axhline(0, ls="--", color="gray", lw=0.8)
    axD.axvline(0, ls="--", color="gray", lw=0.8)
    texts_d = []
    for _, r in tf_nc.iterrows():
        hl = r["TF"] in {"GATA2", "RUNX1", "CEBPE", "KLF1", "GATA3", "STAT6", "MYC", "GATA1", "IRF8", "SPI1"}
        texts_d.append(axD.text(
            r["bulk_ULM_Cohens_d_noncirc"], r["scRNA_HCAnchored_ULM_delta_t"], r["TF"],
            fontsize=7.0 if hl else 6.2, fontweight="bold" if hl else "normal",
            color="#0B5345" if (hl and r["concordant_noncirc"]) else ("#922B21" if r["TF"] == "GATA1" else "#333333"),
            zorder=6,
        ))
    axD.set_xlim(-1.05, 1.32)
    axD.set_ylim(-3.0, 7.6)
    adjust_text(texts_d, ax=axD, arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5), force_text=(0.7, 0.9), expand=(1.2, 1.3))
    axD.set_xlabel("Bulk M2 Non-Circular Signed ULM Activity (Cohen's d)")
    axD.set_ylabel("HC-Anchored scRNA Signed ULM (Δt: Neo − Reac)")
    axD.set_title(f"D. Non-Circular Curated 24-TF ULM (15 Core/kTSP Stripped, r={tf_meta['pearson_r_orig_vs_noncirc_bulk']:.3f})", fontweight="bold", fontsize=9.4)
    axD.legend(fontsize=6.9, loc="upper left", framealpha=0.93)

    # --- Panel E: Differential Neoplastic-vs-Reactive L-R Axes (Full Clean Labels!) ---
    axE = fig.add_subplot(gs_bot[0, 1])
    CT_CLEAN = {
        "Mast_Baso": "Mast/Baso", "Monocyte_Mac": "Mono/Mac", "HSPC_Progenitor": "HSPC",
        "Eosinophil": "Eos", "Neutrophil_Gran": "Neut", "T_NK_Cell": "T/NK",
        "B_Plasma": "B/Plasma", "Erythroid_Mk": "Eryth/Mk",
    }
    top_n = lr_diff[lr_diff["direction_class"] == "Neoplastic_Enriched"].head(7)
    top_r = lr_diff[lr_diff["direction_class"] == "Reactive_Enriched"].sort_values("delta_neo_minus_rea", ascending=True).head(7)
    plot_lr = pd.concat([top_r, top_n], ignore_index=True).sort_values("delta_neo_minus_rea", ascending=True)
    plot_lr["lbl"] = [
        f"{CT_CLEAN.get(r['sender'], r['sender'])}→{CT_CLEAN.get(r['receiver'], r['receiver'])} | {r['pair']}"
        for _, r in plot_lr.iterrows()
    ]
    yi_lr = np.arange(len(plot_lr))
    cols_lr = ["#D7301F" if v > 0 else "#2B8CBE" for v in plot_lr["delta_neo_minus_rea"]]
    axE.barh(yi_lr, plot_lr["delta_neo_minus_rea"], color=cols_lr, alpha=0.88)
    axE.axvline(0, color="black", lw=0.9)
    axE.set_yticks(yi_lr)
    axE.set_yticklabels(plot_lr["lbl"], fontsize=6.6)
    axE.set_xlim(-0.78, 0.72)
    axE.set_xlabel("Differential Hill Score (Δ = Neoplastic − Reactive; 500-Perm FDR < 0.05)")
    axE.set_title("E. Differential Cell-Type L-R Axes (Shared MIF Separated)", fontweight="bold", fontsize=9.6)
    axE.text(0.98, 0.03, "Red: Clonal-Enriched\nBlue: Reactive-Enriched\n(500-perm BH-FDR < 0.05)",
             transform=axE.transAxes, va="bottom", ha="right", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#888888", lw=0.7))

    # --- Panel F: Patient-Deduplicated scRNA Transfer & Leak-Free LOPO Recalibration ---
    axF = fig.add_subplot(gs_bot[0, 2])
    xgb_d = dedup_m[dedup_m["Model"] == "Frozen M2-XGBoost"].copy()
    t_short = {
        "T1": "T1: Same-HC All\n(n=22: 7N/15R)",
        "T2": "T2: Same-HC WBC\n(n=20: 5N/15R)",
        "T3": "T3: +SM BM All\n(n=25: 10N/15R)",
        "T4": "T4: +SM BM WBC\n(n=23: 8N/15R)",
    }
    xgb_d["Tier"] = [t_short[str(v)[:2]] for v in xgb_d["Validation_Tier"]]
    # Add Unanchored negative-control bar
    unanc = pd.DataFrame([{
        "Tier": "Unanchored PB\n(Negative Audit)",
        "AUROC": 0.114, "LOPO_BalAcc": 0.500, "Sens_at_0.5": 0.000,
    }])
    pf = pd.concat([unanc, xgb_d[["Tier", "AUROC", "LOPO_BalAcc", "Sens_at_0.5"]]], ignore_index=True)
    pf_m = pf.melt(id_vars="Tier", var_name="Metric", value_name="Score")
    m_lbl = {
        "AUROC": "AUROC (Rank Separation)",
        "LOPO_BalAcc": "Leak-Free LOPO Recalib. BalAcc",
        "Sens_at_0.5": "Sens @ Fixed 0.50 (0% UMI Shrink)",
    }
    pf_m["Metric"] = pf_m["Metric"].map(m_lbl)
    sns.barplot(data=pf_m, y="Tier", x="Score", hue="Metric", palette=["#045A8D", "#1B9E77", "#D95F02"], ax=axF)
    axF.axvline(0.5, ls="--", color="gray", lw=0.8)
    axF.set_xlim(0.0, 1.12)
    axF.set_xlabel("Score (0 to 1)")
    axF.set_ylabel("")
    axF.set_title("F. Deduplicated scRNA Transfer & Leak-Free LOPO Recalibration", fontweight="bold", fontsize=9.5)
    axF.tick_params(axis="y", labelsize=7.0)
    axF.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, framealpha=0.94)
    for p in axF.patches:
        w = p.get_width()
        if w > 0.04:
            axF.annotate(f"{w:.2f}", (w + 0.015, p.get_y() + p.get_height() / 2), va="center", fontsize=6.4)

    save_fig_clean(fig, "Figure_5")


def stage_figures_3_and_6() -> None:
    # Stage Figure 3 (from src/13) and Figure 6 (from src/16) in both PNG and PDF
    for dst_base, src_base in [
        ("Figure_3", REV_DIR / "fig19_crossplatform_drift_and_reference_calibration"),
        ("Figure_6", PROT_DIR / "fig22_track4_proteomics_and_hes_supp_validation"),
    ]:
        for ext in (".png", ".pdf"):
            src = Path(str(src_base) + ext)
            dst = OUT_DIR / f"{dst_base}{ext}"
            if src.exists():
                if dst.exists():
                    try:
                        dst.unlink()
                    except Exception:
                        pass
                dst.write_bytes(src.read_bytes())
                print(f"Staged {dst_base}{ext} <- {src.name}")
            else:
                raise FileNotFoundError(f"Missing expected source figure: {src}")
    # Clean up obsolete Figure_7.png / Figure_8.png from revised_figures/ so directory holds exact 6 Main Figures!
    for old_f in ["Figure_7.png", "Figure_8.png", "Figure_7.pdf", "Figure_8.pdf"]:
        p_old = OUT_DIR / old_f
        if p_old.exists():
            p_old.unlink()
            print(f"Removed superseded {old_f}")


def main() -> None:
    build_figure_1()
    build_figure_2()
    build_figure_4()
    build_figure_5()
    stage_figures_3_and_6()
    print("\n=== ALL 6 PUBLICATION MAIN FIGURES (PNG 300-DPI + VECTOR PDF) BUILT ===")


if __name__ == "__main__":
    main()
