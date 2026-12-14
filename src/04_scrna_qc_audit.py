"""
04_scrna_qc_audit.py
Audits and harmonizes ALL Track 3 scRNA-seq cohorts (reactive purified human eosinophils,
airway/DRESS eosinophils, neoplastic systemic mastocytosis / ASM-AHN / CMML, and
healthy adult bone marrow reference).

Implements the 2026 J Leukoc Biol granulocyte/eosinophil-safe QC audit:
- Compares strict filtering (n_genes >= 500) vs eosinophil-safe adaptive filtering
  (n_genes >= 150, pct_mt < 20%) to prevent discarding low-UMI RNase-rich human eosinophils.
- Maps exact donor_id, clinical_group, and arm metadata from GEO series_matrix / BioStudies files.
- Saves compact non-empty (<50g filtered) QC-annotated AnnData files to data/processed/track3_scrna/<ID>_qc.h5ad
  plus results/qc/scrna_qc_summary.csv and results/qc/fig3_scrna_eosinophil_recovery.png.
"""

from __future__ import annotations

import gzip
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io as sio
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
RAW_SC = ROOT / "data" / "raw" / "track3_scrna"
PROC_SC = ROOT / "data" / "processed" / "track3_scrna"
QC_DIR = ROOT / "results" / "qc"
PROC_SC.mkdir(parents=True, exist_ok=True)
QC_DIR.mkdir(parents=True, exist_ok=True)

EOS_MARKERS = ["CLC", "PRG2", "EPX", "RNASE2", "RNASE3", "IL5RA", "CCR3", "SIGLEC8", "SYNE1", "SMPD3"]


def parse_geo_sc_meta(gse_dir: Path) -> pd.DataFrame:
    """Parse sample_id (GSM), title, and characteristics from all series_matrix files in folder."""
    rows = []
    for mf in sorted(gse_dir.glob("*_series_matrix.txt.gz")):
        gsms, titles, chars = [], [], []
        with gzip.open(mf, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.startswith("!series_matrix_table_begin"):
                    break
                p = [v.strip().strip('"') for v in ln.rstrip("\r\n").split("\t")]
                if p[0] == "!Sample_geo_accession":
                    gsms = p[1:]
                elif p[0] == "!Sample_title":
                    titles = p[1:]
                elif p[0] == "!Sample_characteristics_ch1":
                    chars.append(p[1:])
        for i, gsm in enumerate(gsms):
            ch = " | ".join(c[i] for c in chars if i < len(c))
            rows.append({"gsm": gsm, "title": titles[i] if i < len(titles) else gsm, "chars": ch})
    return pd.DataFrame(rows)


def read_mtx_triplet(mtx_path: Path, bc_path: Path, ft_path: Path) -> ad.AnnData:
    mat = sio.mmread(mtx_path).tocsc().T.tocsr().astype(np.float32)
    bcs = pd.read_csv(bc_path, sep="\t", header=None)[0].astype(str).values
    gns_df = pd.read_csv(ft_path, sep="\t", header=None)
    gns = gns_df[1].astype(str).values if gns_df.shape[1] >= 2 else gns_df[0].astype(str).values
    if mat.shape[0] != len(bcs) and mat.shape[1] == len(bcs):
        mat = mat.T.tocsr()
    gns_idx = pd.Index(pd.Series(gns).fillna("UNKNOWN").astype(str).str.strip())
    keep_g = ~gns_idx.duplicated(keep="first")
    mat = mat[:, keep_g].tocsr()
    bcs_idx = pd.Index(pd.Series(bcs).fillna("CELL").astype(str).str.strip())
    adata = ad.AnnData(X=mat, obs=pd.DataFrame(index=bcs_idx), var=pd.DataFrame(index=gns_idx[keep_g]))
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


def load_single_gse_sc(gse_dir: Path) -> ad.AnnData | None:
    """Flexible loader handling h5ad(.gz), direct multi/single 10x mtx triplets, h5, or CSV/TSV inside RAW.tar."""
    gse = gse_dir.name

    # 1. Direct h5ad or h5ad.gz
    for p in sorted(gse_dir.glob("*.h5ad*")):
        if p.name.endswith(".h5ad.gz"):
            out_h5ad = PROC_SC / p.name[:-3]
            if not out_h5ad.exists():
                with gzip.open(p, "rb") as fin, open(out_h5ad, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            return sc.read_h5ad(out_h5ad)
        return sc.read_h5ad(p)

    # 2. Direct 10x mtx triplet(s) in folder (e.g., GSE137864 or E-MTAB-14010 BioStudies)
    mtx_files = sorted(list(gse_dir.glob("*matrix.mtx")) + list(gse_dir.glob("*matrix.mtx.gz")))
    if mtx_files:
        adatas = []
        for mf in mtx_files:
            pref = re.sub(r"[\._\-]?matrix\.mtx(\.gz)?$", "", mf.name, flags=re.IGNORECASE)
            if pref:
                bcs = sorted(list(gse_dir.glob(f"{pref}*barcodes.tsv")) + list(gse_dir.glob(f"{pref}*barcodes.tsv.gz")))
                fts = sorted(
                    list(gse_dir.glob(f"{pref}*features.tsv")) + list(gse_dir.glob(f"{pref}*features.tsv.gz"))
                    + list(gse_dir.glob(f"{pref}*genes.tsv")) + list(gse_dir.glob(f"{pref}*genes.tsv.gz"))
                )
            else:
                bcs = sorted(list(gse_dir.glob("*barcodes.tsv")) + list(gse_dir.glob("*barcodes.tsv.gz")))
                fts = sorted(
                    list(gse_dir.glob("*features.tsv")) + list(gse_dir.glob("*features.tsv.gz"))
                    + list(gse_dir.glob("*genes.tsv")) + list(gse_dir.glob("*genes.tsv.gz"))
                )
            if bcs and fts:
                a = read_mtx_triplet(mf, bcs[0], fts[0])
                tag = pref.rstrip("_.-") or gse
                a.obs_names = [f"{tag}__{bc}" for bc in a.obs_names]
                a.obs["file_sample"] = tag
                adatas.append(a)
        if adatas:
            return adatas[0] if len(adatas) == 1 else ad.concat(adatas, join="outer", label="batch_file", index_unique="-")

    # 3. RAW.tar archive
    tar_files = sorted(gse_dir.glob("*_RAW.tar"))
    if not tar_files:
        return None
    tar_path = tar_files[0]

    adatas = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(tdp)

        extracted = [p for p in tdp.rglob("*") if p.is_file()]
        h5_files = sorted([p for p in extracted if p.name.endswith(".h5")])
        h5ad_files = sorted([p for p in extracted if p.name.endswith(".h5ad") or p.name.endswith(".h5ad.gz")])
        mtx_all = sorted([p for p in extracted if "matrix" in p.name.lower() and ".mtx" in p.name.lower()])
        txt_all = sorted([
            p for p in extracted
            if re.search(r"\.(csv|tsv|txt)(\.gz)?$", p.name.lower())
            and not any(k in p.name.lower() for k in ("barcode", "feature", "gene", "readme", "meta", "annot"))
        ])

        if h5ad_files:
            for hf in h5ad_files:
                if hf.name.endswith(".gz"):
                    u = hf.with_suffix("")
                    with gzip.open(hf, "rb") as fin, open(u, "wb") as fout:
                        shutil.copyfileobj(fin, fout)
                    a = sc.read_h5ad(u)
                else:
                    a = sc.read_h5ad(hf)
                a.obs["file_sample"] = hf.stem
                a.var_names_make_unique()
                adatas.append(a)
        elif h5_files:
            for hf in h5_files:
                try:
                    a = sc.read_10x_h5(hf)
                    a.var_names_make_unique()
                    a.obs["file_sample"] = hf.stem
                    adatas.append(a)
                except Exception as e:
                    print(f"    [WARN] {gse} failed read_10x_h5 {hf.name}: {e}", flush=True)
        elif mtx_all:
            for mf in mtx_all:
                parent = mf.parent
                # Handle both prefix_matrix.mtx.gz and GSMxxxx_matrix_A.mtx.gz patterns!
                m_alt = re.match(r"^(.*?)matrix(.*)\.mtx(\.gz)?$", mf.name, flags=re.IGNORECASE)
                if m_alt:
                    pref, suf = m_alt.group(1), m_alt.group(2)
                    bc_pat = f"{pref}*barcode*{suf}*" if suf else f"{pref}*barcode*"
                    ft_pat1 = f"{pref}*feature*{suf}*" if suf else f"{pref}*feature*"
                    ft_pat2 = f"{pref}*gene*{suf}*" if suf else f"{pref}*gene*"
                    bc = sorted(parent.glob(bc_pat))
                    ft = sorted(parent.glob(ft_pat1)) + sorted(parent.glob(ft_pat2))
                    sample_tag = (pref + suf).rstrip("_.-") or mf.parent.name
                else:
                    pref = re.sub(r"[\._\-]?matrix\.mtx(\.gz)?$", "", mf.name, flags=re.IGNORECASE)
                    bc = sorted(parent.glob(f"{pref}*barcode*"))
                    ft = sorted(parent.glob(f"{pref}*feature*")) + sorted(parent.glob(f"{pref}*gene*"))
                    sample_tag = pref.rstrip("_.-") or mf.parent.name
                if bc and ft:
                    try:
                        a = read_mtx_triplet(mf, bc[0], ft[0])
                        a.obs["file_sample"] = sample_tag
                        adatas.append(a)
                    except Exception as e:
                        print(f"    [WARN] {gse} failed read_mtx_triplet {mf.name}: {e}", flush=True)
        elif txt_all:
            for tfp in txt_all:
                try:
                    sep = "," if ".csv" in tfp.name.lower() else "\t"
                    df = pd.read_csv(tfp, sep=sep, index_col=0, low_memory=False)
                    if df.shape[0] > 5000 and df.shape[1] < 50000:
                        mat = sp.csr_matrix(df.T.to_numpy(dtype=np.float32))
                        a = ad.AnnData(X=mat, obs=pd.DataFrame(index=df.columns.astype(str)), var=pd.DataFrame(index=df.index.astype(str)))
                    else:
                        mat = sp.csr_matrix(df.to_numpy(dtype=np.float32))
                        a = ad.AnnData(X=mat, obs=pd.DataFrame(index=df.index.astype(str)), var=pd.DataFrame(index=df.columns.astype(str)))
                    a.var_names_make_unique()
                    a.obs["file_sample"] = tfp.stem
                    adatas.append(a)
                except Exception as e:
                    print(f"    [WARN] {gse} failed txt matrix {tfp.name}: {e}", flush=True)

    if not adatas:
        return None
    if len(adatas) == 1:
        return adatas[0]
    return ad.concat(adatas, join="outer", label="batch_file", index_unique="-")


def attach_clinical_metadata(gse: str, gse_dir: Path, adata: ad.AnnData) -> None:
    """Attach standardized donor_id, clinical_group, and arm onto adata.obs."""
    fs = adata.obs["file_sample"].astype(str) if "file_sample" in adata.obs.columns else pd.Series(gse, index=adata.obs.index)
    geo_meta = parse_geo_sc_meta(gse_dir)
    gsm_to_info = {r["gsm"]: (r["title"], r["chars"]) for _, r in geo_meta.iterrows()} if not geo_meta.empty else {}

    donor_ids = []
    groups = []
    arms = []

    for s in fs:
        s_low = s.lower()
        gsm_m = re.search(r"(GSM\d+)", s)
        gsm = gsm_m.group(1) if gsm_m else ""
        title, chars = gsm_to_info.get(gsm, (s, ""))
        comb = f"{s} {title} {chars}".lower()

        if gse == "GSE276583":
            donor_ids.append(title if title else s)
            if "healthy" in comb:
                groups.append("healthy_mnc" if "mnc" in comb else "healthy_eos")
                arms.append("healthy")
            elif "severe" in comb:
                groups.append("severe_asthma_eos")
                arms.append("reactive")
            else:
                groups.append("moderate_asthma_eos")
                arms.append("reactive")
        elif gse == "E-MTAB-14010":
            donor_ids.append(s)
            if "control" in s_low:
                groups.append("healthy_eos")
                arms.append("healthy")
            else:
                groups.append("asthma_eos")
                arms.append("reactive")
        elif gse == "GSE256088":
            donor_ids.append(title if title else s)
            if "control" in comb:
                groups.append("healthy_ctrl")
                arms.append("healthy")
            elif "esophag" in comb or "biopsy" in comb or "tissue" in comb:
                groups.append("EoE_tissue_eos")
                arms.append("reactive")
            else:
                groups.append("EoE_blood_eos")
                arms.append("reactive")
        elif gse == "GSE299751":
            donor_ids.append(title if title else s)
            groups.append("highEOS_asthma_airway" if "higheos" in comb else "lowEOS_asthma_airway")
            arms.append("reactive")
        elif gse == "GSE303872":
            donor_ids.append(title if title else s)
            if "post" in comb or "7" in comb or "remission" in comb or "treat" in comb:
                groups.append("DRESS_post_tx")
                arms.append("reactive_post_tx")
            else:
                groups.append("DRESS_flare")
                arms.append("reactive")
        elif gse == "GSE314040":
            donor_ids.append(title if title else s)
            groups.append("DRESS_BD_Rhapsody")
            arms.append("reactive")
        elif gse == "GSE222830":
            donor_ids.append(title if title else s)
            groups.append("Systemic_Mastocytosis_BM")
            arms.append("neoplastic")
        elif gse == "GSE249445":
            donor_ids.append(title if title else s)
            if re.search(r"\bh[123]\b", comb) or "healthy" in comb:
                groups.append("healthy_WBC")
                arms.append("healthy")
            elif "cmml" in comb:
                groups.append("CMML_clonal_WBC")
                arms.append("neoplastic")
            else:
                groups.append("ASM_AHN_KIT_D816V_WBC")
                arms.append("neoplastic")
        elif gse in ("GSE137864", "GSE120221"):
            donor_ids.append(title if title else s)
            groups.append("healthy_BM_HSPC" if gse == "GSE137864" else "healthy_adult_BM")
            arms.append("reference_bm")
        else:
            donor_ids.append(s)
            groups.append(gse)
            arms.append("unknown")

    adata.obs["study_id"] = gse
    adata.obs["donor_id"] = donor_ids
    adata.obs["clinical_group"] = groups
    adata.obs["arm"] = arms


def audit_anndata(gse: str, gse_dir: Path, adata: ad.AnnData) -> dict[str, Any]:
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()
    attach_clinical_metadata(gse, gse_dir, adata)

    X = adata.X
    if sp.issparse(X):
        n_counts = np.asarray(X.sum(axis=1)).ravel()
        n_genes = np.asarray((X > 0).sum(axis=1)).ravel()
    else:
        n_counts = np.sum(X, axis=1)
        n_genes = np.sum(X > 0, axis=1)

    mt_mask = adata.var_names.str.upper().str.startswith("MT-")
    if mt_mask.sum() > 0:
        mt_counts = np.asarray(X[:, mt_mask].sum(axis=1)).ravel() if sp.issparse(X) else np.sum(X[:, mt_mask], axis=1)
        pct_mt = np.where(n_counts > 0, (mt_counts / n_counts) * 100.0, 0.0)
    else:
        pct_mt = np.zeros(adata.n_obs)

    keep_strict = (n_genes >= 500) & (pct_mt < 20.0)
    keep_eos_safe = (n_genes >= 150) & (pct_mt < 20.0)

    upper_map = {g.upper(): i for i, g in enumerate(adata.var_names)}
    found_markers = [m for m in EOS_MARKERS if m in upper_map]
    eos_pos_cells = np.zeros(adata.n_obs, dtype=int)
    clc_pos = np.zeros(adata.n_obs, dtype=bool)
    il5ra_pos = np.zeros(adata.n_obs, dtype=bool)

    for m in found_markers:
        col = X[:, upper_map[m]]
        arr = col.toarray().ravel() if sp.issparse(col) else np.asarray(col).ravel()
        pos = arr > 0
        eos_pos_cells += pos.astype(int)
        if m == "CLC":
            clc_pos = pos
        if m == "IL5RA":
            il5ra_pos = pos

    putative_eos = (eos_pos_cells >= 2) | (clc_pos & (eos_pos_cells >= 1))
    eos_kept_strict = int((putative_eos & keep_strict).sum())
    eos_kept_safe = int((putative_eos & keep_eos_safe).sum())

    # Filter empty droplets (<80 genes) before saving compact h5ad for Stage 4 downstream analysis
    keep_nonempty = n_genes >= 80
    adata.obs["n_counts"] = n_counts.astype(np.float32)
    adata.obs["n_genes"] = n_genes.astype(np.int32)
    adata.obs["pct_mt"] = pct_mt.astype(np.float32)
    adata.obs["eos_markers_detected"] = eos_pos_cells.astype(np.int16)
    adata.obs["putative_eos"] = putative_eos
    out_h5 = PROC_SC / f"{gse}_qc.h5ad"
    sub = adata[keep_nonempty].copy()
    if not sp.issparse(sub.X):
        sub.X = sp.csr_matrix(sub.X, dtype=np.float32)
    else:
        sub.X = sub.X.tocsr().astype(np.float32)
    sub.write_h5ad(out_h5, compression="gzip")

    med_umi = float(np.median(n_counts[keep_nonempty])) if keep_nonempty.any() else 0.0
    med_genes = float(np.median(n_genes[keep_nonempty])) if keep_nonempty.any() else 0.0
    med_mt = float(np.median(pct_mt[keep_nonempty])) if keep_nonempty.any() else 0.0
    n_donors = int(sub.obs["donor_id"].nunique())

    return {
        "study_id": gse,
        "n_donors": n_donors,
        "arms": ",".join(sorted(sub.obs["arm"].unique())),
        "n_cells_raw": int(adata.n_obs),
        "n_cells_nonempty_80g": int(keep_nonempty.sum()),
        "n_genes_total": int(adata.n_vars),
        "median_umi": round(med_umi, 1),
        "median_genes": round(med_genes, 1),
        "median_pct_mt": round(med_mt, 2),
        "cells_pass_strict_500g": int(keep_strict.sum()),
        "cells_pass_eos_safe_150g": int(keep_eos_safe.sum()),
        "eos_markers_present_in_var": len(found_markers),
        "putative_eos_total": int(putative_eos.sum()),
        "putative_eos_pass_strict": eos_kept_strict,
        "putative_eos_pass_safe": eos_kept_safe,
        "pct_clc_pos": round(float(clc_pos[keep_nonempty].mean() * 100), 2) if keep_nonempty.any() else 0.0,
        "pct_il5ra_pos": round(float(il5ra_pos[keep_nonempty].mean() * 100), 2) if keep_nonempty.any() else 0.0,
        "status": "OK",
    }


def main() -> None:
    rows = []
    if not RAW_SC.exists():
        print("No track3_scrna directory found.")
        return

    # Reuse already-audited fresh h5ad files if --only-missing or if file exists & non-empty
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args, _ = ap.parse_known_args()

    dirs = sorted(
        [d for d in RAW_SC.iterdir() if d.is_dir()],
        key=lambda d: (0 if d.name.startswith("GSE") else 1, d.name),
    )
    for gdir in dirs:
        gse = gdir.name
        cached_h5 = PROC_SC / f"{gse}_qc.h5ad"
        if (not args.force) and cached_h5.exists() and gse.startswith("GSE"):
            print(f"Loading cached audited scRNA-seq cohort: {gse}...", flush=True)
            ad_c = sc.read_h5ad(cached_h5)
            n_g = ad_c.obs["n_genes"].to_numpy()
            pm = ad_c.obs["pct_mt"].to_numpy()
            pe = ad_c.obs["putative_eos"].to_numpy(dtype=bool)
            ks = (n_g >= 500) & (pm < 20.0)
            ke = (n_g >= 150) & (pm < 20.0)
            rows.append({
                "study_id": gse,
                "n_donors": int(ad_c.obs["donor_id"].nunique()),
                "arms": ",".join(sorted(ad_c.obs["arm"].astype(str).unique())),
                "n_cells_raw": int(ad_c.n_obs),
                "n_cells_nonempty_80g": int(ad_c.n_obs),
                "n_genes_total": int(ad_c.n_vars),
                "median_umi": round(float(np.median(ad_c.obs["n_counts"])), 1),
                "median_genes": round(float(np.median(n_g)), 1),
                "median_pct_mt": round(float(np.median(pm)), 2),
                "cells_pass_strict_500g": int(ks.sum()),
                "cells_pass_eos_safe_150g": int(ke.sum()),
                "eos_markers_present_in_var": 10,
                "putative_eos_total": int(pe.sum()),
                "putative_eos_pass_strict": int((pe & ks).sum()),
                "putative_eos_pass_safe": int((pe & ke).sum()),
                "pct_clc_pos": round(float((ad_c[:, "CLC"].X.toarray().ravel() > 0).mean() * 100), 2) if "CLC" in ad_c.var_names else 0.0,
                "pct_il5ra_pos": round(float((ad_c[:, "IL5RA"].X.toarray().ravel() > 0).mean() * 100), 2) if "IL5RA" in ad_c.var_names else 0.0,
                "status": "OK",
            })
            continue
        print(f"Auditing scRNA-seq cohort: {gse}...", flush=True)
        try:
            adata = load_single_gse_sc(gdir)
            if adata is None:
                rows.append({"study_id": gse, "status": "no_matrix_found"})
                print(f"  [SKIP] {gse}: no readable count matrix inside folder", flush=True)
                continue
            res = audit_anndata(gse, gdir, adata)
            rows.append(res)
            print(
                f"  [OK] {gse} (donors={res['n_donors']}, arms={res['arms']}): {res['n_cells_nonempty_80g']} cells | "
                f"med_genes={res['median_genes']} | putative_eos={res['putative_eos_total']} "
                f"(strict={res['putative_eos_pass_strict']} vs safe={res['putative_eos_pass_safe']})",
                flush=True,
            )
        except Exception as e:
            rows.append({"study_id": gse, "status": f"error:{e}"})
            print(f"  [ERR] {gse}: {e}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(QC_DIR / "scrna_qc_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved scRNA QC summary to {QC_DIR / 'scrna_qc_summary.csv'}", flush=True)

    ok = df[df["status"] == "OK"].copy()
    if not ok.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)
        x = np.arange(len(ok))
        w = 0.36
        axes[0].bar(x - w / 2, ok["putative_eos_pass_strict"], width=w, label="Strict QC (>=500 genes)", color="#4C72B0")
        axes[0].bar(x + w / 2, ok["putative_eos_pass_safe"], width=w, label="Eos-Safe QC (>=150 genes)", color="#DD8452")
        axes[0].set_yscale("log")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(ok["study_id"], rotation=30, ha="right")
        axes[0].set_ylabel("Putative Eosinophil Count (log10)")
        axes[0].set_title("A. Eosinophil Recovery: Strict vs Eosinophil-Safe QC")
        axes[0].legend()

        axes[1].bar(x - w / 2, ok["pct_clc_pos"], width=w, label="CLC+ (%)", color="#55A868")
        axes[1].bar(x + w / 2, ok["pct_il5ra_pos"], width=w, label="IL5RA+ (%)", color="#C44E52")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(ok["study_id"], rotation=30, ha="right")
        axes[1].set_ylabel("Positive Cells (%)")
        axes[1].set_title("B. Canonical Eosinophil Marker Detection Rate")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(QC_DIR / "fig3_scrna_eosinophil_recovery.png")
        plt.close()


if __name__ == "__main__":
    main()
