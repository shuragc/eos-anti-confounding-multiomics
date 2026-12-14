"""
02_preprocess_and_qc.py
Standardizes downloaded Track 1 (Whole Blood / Granulocyte Bulk) and Track 2
(Purified Human Eosinophil & MLN-TK Driver Bulk) cohorts into unified
HGNC-symbol gene x sample expression matrices and harmonized clinical metadata.

Outputs:
- data/processed/track1_bulk/<GSE>_expr.csv.gz & <GSE>_meta.csv
- data/processed/track2_eos_intrinsic/<GSE>_expr.csv.gz & <GSE>_meta.csv
- results/qc/bulk_cohort_qc_summary.csv
"""

from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "cohort_manifest.yaml"
GPL_DIR = ROOT / "data" / "raw" / "gpl_annotations"
ENSEMBL_CACHE = ROOT / "data" / "processed" / "ensembl_to_hgnc_cache.json"


# ---------------------------------------------------------------------------
# 1. GEO Series Matrix Parser (Metadata + Optional Microarray Expression)
# ---------------------------------------------------------------------------
def parse_series_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Parse GEO series_matrix.txt.gz into (sample_metadata_df, expr_df_or_None) with streaming table read."""
    sample_fields: dict[str, list[str]] = {}
    char_rows: list[list[str]] = []
    desc_rows: list[list[str]] = []
    expr_df: pd.DataFrame | None = None

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                # Stream table directly from gzip file handle (memory-safe even for 850MB+ MILE GSE13159!)
                df = pd.read_csv(f, sep="\t", comment="!", low_memory=False)
                if df.shape[1] >= 2 and df.shape[0] > 500:
                    id_col = df.columns[0]
                    df[id_col] = df[id_col].astype(str).str.strip().str.strip('"')
                    df = df.set_index(id_col)
                    df.columns = [str(c).strip().strip('"') for c in df.columns]
                    df = df.apply(pd.to_numeric, errors="coerce")
                    expr_df = df
                break
            if line.startswith("!Sample_"):
                parts = line.split("\t")
                key = parts[0].replace("!Sample_", "")
                vals = [v.strip().strip('"') for v in parts[1:]]
                if key == "characteristics_ch1":
                    char_rows.append(vals)
                elif key == "description":
                    desc_rows.append(vals)
                elif key not in sample_fields:
                    sample_fields[key] = vals

    gsm_ids = sample_fields.get("geo_accession", [])
    n = len(gsm_ids)
    meta_dict: dict[str, list[str]] = {"sample_id": gsm_ids}
    for k in ("title", "source_name_ch1", "organism_ch1", "platform_id"):
        if k in sample_fields and len(sample_fields[k]) == n:
            meta_dict[k] = sample_fields[k]

    if desc_rows:
        valid_desc = [r for r in desc_rows if len(r) == n]
        if valid_desc:
            meta_dict["description"] = [
                " | ".join(r[i] for r in valid_desc if r[i]) for i in range(n)
            ]

    # Parse key: value characteristics cleanly
    for idx, crow in enumerate(char_rows):
        if len(crow) != n:
            continue
        keys_seen: dict[str, list[str]] = {}
        raw_col: list[str] = []
        for i, cell in enumerate(crow):
            if ":" in cell:
                ck, cv = cell.split(":", 1)
                ck = re.sub(r"[^a-zA-Z0-9_]+", "_", ck.strip().lower()).strip("_")
                if ck:
                    keys_seen.setdefault(ck, [""] * n)[i] = cv.strip()
            raw_col.append(cell)
        if keys_seen:
            for ck, cvals in keys_seen.items():
                col_name = f"char_{ck}"
                if col_name in meta_dict:
                    meta_dict[col_name] = [
                        a if a else b for a, b in zip(meta_dict[col_name], cvals)
                    ]
                else:
                    meta_dict[col_name] = cvals
        else:
            meta_dict[f"char_raw_{idx}"] = raw_col

    meta_df = pd.DataFrame(meta_dict)
    return meta_df, expr_df


# ---------------------------------------------------------------------------
# 2. GPL Probe -> HGNC Gene Symbol Mapper
# ---------------------------------------------------------------------------
def is_valid_hgnc(sym: str) -> bool:
    if not sym or sym in ("---", "NA", "nan", "NULL", "None"):
        return False
    if sym.startswith(("ENST", "ENSG", "GE_", "lincRNA:", "chr", "A_23_", "A_24_", "A_19_", "A_33_")):
        return False
    if ":" in sym or " " in sym:
        return False
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9\-_.]{0,24}$", sym))


def load_gpl_mapping(gpl: str) -> dict[str, str]:
    """Load probe_id -> HGNC gene symbol mapping from GPL annot.gz or platform.soft.gz."""
    annot_path = GPL_DIR / f"{gpl}.annot.gz"
    plat_path = GPL_DIR / f"{gpl}_platform.soft.gz"
    soft_path = GPL_DIR / f"{gpl}_family.soft.gz"
    path = annot_path if annot_path.exists() else (plat_path if plat_path.exists() else soft_path)
    if not path.exists():
        return {}

    header: list[str] | None = None
    in_table = False
    id_idx = 0
    sym_idx: int | None = None
    assign_idx: int | None = None
    ctrl_idx: int | None = None
    mapping: dict[str, str] = {}

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_table = True
                header = None
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.split("\t")
            if header is None:
                header = [h.strip() for h in parts]
                hlow = [h.lower() for h in header]
                for i, h in enumerate(hlow):
                    if h in ("id", "id_ref"):
                        id_idx = i
                    if h == "controltype":
                        ctrl_idx = i
                for cand in (
                    "gene symbol",
                    "gene_symbol",
                    "symbol",
                    "ilmn_gene",
                    "hgnc_symbol",
                    "genesymbol",
                    "genename",
                    "gene_name",
                ):
                    for i, h in enumerate(hlow):
                        if h == cand:
                            sym_idx = i
                            break
                    if sym_idx is not None:
                        break
                for cand in ("gene_assignment", "mrna_assignment"):
                    for i, h in enumerate(hlow):
                        if h == cand:
                            assign_idx = i
                            break
                    if assign_idx is not None:
                        break
                continue

            if len(parts) <= id_idx:
                continue
            if ctrl_idx is not None and len(parts) > ctrl_idx and parts[ctrl_idx].strip() not in ("", "0"):
                continue
            pid = parts[id_idx].strip()
            sym = ""
            if sym_idx is not None and len(parts) > sym_idx:
                raw = parts[sym_idx].strip()
                if raw and raw not in ("---", "NA", "nan"):
                    # Prefer first valid non-MIR/non-empty symbol when '///' separated
                    tokens = [t.strip() for t in re.split(r"\s*///\s*|;", raw) if t.strip()]
                    for tk in tokens:
                        if is_valid_hgnc(tk):
                            sym = tk
                            break
            elif assign_idx is not None and len(parts) > assign_idx:
                raw = parts[assign_idx].strip()
                if raw and raw != "---":
                    segs = [s.strip() for s in raw.split("//")]
                    if len(segs) >= 2 and segs[1] and segs[1] != "---":
                        cand_sym = segs[1].split()[0].strip()
                        if is_valid_hgnc(cand_sym):
                            sym = cand_sym
            if pid and sym:
                mapping[pid] = sym

    return mapping


# ---------------------------------------------------------------------------
# 3. Ensembl / Entrez ID -> HGNC Gene Symbol Mapper (MyGene.info Batch Cached)
# ---------------------------------------------------------------------------
def load_ensembl_cache() -> dict[str, str]:
    if ENSEMBL_CACHE.exists():
        return json.loads(ENSEMBL_CACHE.read_text(encoding="utf-8"))
    return {}


def save_ensembl_cache(cache: dict[str, str]) -> None:
    ENSEMBL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ENSEMBL_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def map_ensembl_ids(ids: list[str]) -> dict[str, str]:
    cache = load_ensembl_cache()
    clean_ids = sorted({re.sub(r"\.\d+$", "", str(x).strip()) for x in ids if str(x).startswith("ENSG")})
    missing = [x for x in clean_ids if x not in cache]
    if missing:
        print(f"  Querying MyGene.info for {len(missing)} Ensembl IDs...", flush=True)
        for i in range(0, len(missing), 1000):
            batch = missing[i : i + 1000]
            try:
                r = requests.post(
                    "https://mygene.info/v3/gene",
                    json={"ids": batch, "fields": "symbol"},
                    timeout=45,
                )
                if r.status_code == 200:
                    for item in r.json():
                        q = item.get("query", "")
                        s = item.get("symbol", "")
                        if q:
                            cache[q] = s if isinstance(s, str) else ""
            except Exception as e:
                print(f"    MyGene batch error: {e}", flush=True)
        save_ensembl_cache(cache)
    return cache


def map_ensembl_transcript_ids(ids: list[str]) -> dict[str, str]:
    cache = load_ensembl_cache()
    clean_ids = sorted({re.sub(r"\.\d+$", "", str(x).strip()) for x in ids if str(x).startswith("ENST")})
    missing = [x for x in clean_ids if x not in cache]
    if missing:
        print(f"  Querying MyGene.info for {len(missing)} Ensembl Transcript (ENST) IDs...", flush=True)
        for i in range(0, len(missing), 1000):
            batch = missing[i : i + 1000]
            try:
                r = requests.post(
                    "https://mygene.info/v3/query",
                    json={"q": batch, "scopes": "ensembl.transcript", "fields": "symbol", "species": "human"},
                    timeout=60,
                )
                if r.status_code == 200:
                    for item in r.json():
                        q = item.get("query", "")
                        s = item.get("symbol", "")
                        if q and (q not in cache or not cache[q]):
                            cache[q] = s if isinstance(s, str) else ""
            except Exception as e:
                print(f"    MyGene ENST batch error: {e}", flush=True)
        save_ensembl_cache(cache)
    return cache


def map_entrez_ids(ids: list[str]) -> dict[str, str]:
    cache = load_ensembl_cache()
    clean_ids = sorted({str(x).strip() for x in ids if re.match(r"^\d+$", str(x).strip())})
    missing = [x for x in clean_ids if f"ENTREZ:{x}" not in cache]
    if missing:
        print(f"  Querying MyGene.info for {len(missing)} Entrez IDs...", flush=True)
        for i in range(0, len(missing), 1000):
            batch = missing[i : i + 1000]
            try:
                r = requests.post(
                    "https://mygene.info/v3/gene",
                    json={"ids": batch, "fields": "symbol"},
                    timeout=45,
                )
                if r.status_code == 200:
                    for item in r.json():
                        q = str(item.get("query", ""))
                        s = item.get("symbol", "")
                        if q:
                            cache[f"ENTREZ:{q}"] = s if isinstance(s, str) else ""
            except Exception as e:
                print(f"    MyGene entrez batch error: {e}", flush=True)
        save_ensembl_cache(cache)
    return {x: cache.get(f"ENTREZ:{x}", "") for x in clean_ids}


# ---------------------------------------------------------------------------
# 4. Generic Expression Loader & Normalization
# ---------------------------------------------------------------------------
def detect_and_normalize_expr(df: pd.DataFrame, platform_type: str) -> tuple[pd.DataFrame, str]:
    """Ensure expression matrix is log2-scale (log2-CPM for raw RNA-seq counts; log2 for linear arrays)."""
    vals = df.to_numpy(dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return df, "empty"
    p99 = float(np.percentile(finite, 99))
    vmax = float(np.max(finite))
    vmin = float(np.min(finite))

    sample_slice = finite[: min(len(finite), 100000)]
    is_int_like = float(np.mean(np.isclose(sample_slice, np.round(sample_slice)))) > 0.95
    if platform_type == "rnaseq":
        if vmin >= 0 and (is_int_like and vmax > 100):
            lib = df.clip(lower=0).sum(axis=0).replace(0, np.nan)
            cpm = df.clip(lower=0).div(lib, axis=1) * 1e6
            return np.log2(cpm + 1.0), "raw_counts->log2CPM"
        elif vmin >= 0 and p99 > 30:
            return np.log2(df.clip(lower=0) + 1.0), "linear_norm->log2p1"
        else:
            return df, "already_log_rnaseq"
    else:
        if vmin >= 0 and p99 > 50:
            return np.log2(df.clip(lower=0) + 1.0), "linear_array->log2p1"
        return df, "already_log_array"


def collapse_to_hgnc(df: pd.DataFrame, gpl: str | None, platform_type: str) -> pd.DataFrame:
    """Map index (probes, Ensembl, Entrez, or symbols) to unique HGNC symbols (keep highest-mean row)."""
    idx_str = [str(x).strip().strip('"') for x in df.index]
    df = df.copy()
    df.index = idx_str

    ens_frac = float(np.mean([x.startswith("ENSG") for x in idx_str[:2000]]))
    enst_frac = float(np.mean([x.startswith("ENST") for x in idx_str[:2000]]))
    entrez_frac = float(np.mean([bool(re.match(r"^\d+$", x)) for x in idx_str[:2000]]))

    if ens_frac > 0.5:
        ens_map = map_ensembl_ids(idx_str)
        symbols = [ens_map.get(re.sub(r"\.\d+$", "", x), "") for x in idx_str]
    elif enst_frac > 0.5:
        # Filter to expressed transcripts first to keep MyGene query fast and clean, then sum reads per gene symbol!
        num_c = list(df.columns)
        keep_expr = df[num_c].sum(axis=1) > 1.0
        df = df.loc[keep_expr].copy()
        idx_str = [str(x).strip().strip('"') for x in df.index]
        enst_map = map_ensembl_transcript_ids(idx_str)
        symbols = [enst_map.get(re.sub(r"\.\d+$", "", x), "") for x in idx_str]
        df["_symbol"] = symbols
        df = df[df["_symbol"].map(is_valid_hgnc)]
        df = df.groupby("_symbol")[num_c].sum()
        df.index.name = "gene_symbol"
        return df
    elif entrez_frac > 0.5 and platform_type == "rnaseq":
        ent_map = map_entrez_ids(idx_str)
        symbols = [ent_map.get(x, "") for x in idx_str]
    elif platform_type == "microarray" and gpl:
        gmap = load_gpl_mapping(gpl)
        if gmap:
            symbols = [gmap.get(x, "") for x in idx_str]
        else:
            symbols = idx_str
    else:
        symbols = [re.split(r"\||///|;", x)[0].strip() for x in idx_str]

    df["_symbol"] = symbols
    df = df[df["_symbol"].map(is_valid_hgnc)]
    num_cols = [c for c in df.columns if c != "_symbol"]
    df["_mean"] = df[num_cols].mean(axis=1, skipna=True)
    df = df.sort_values("_mean", ascending=False).drop_duplicates(subset="_symbol", keep="first")
    df = df.set_index("_symbol").drop(columns=["_mean"])
    df.index.name = "gene_symbol"
    return df


def load_per_sample_tar_counts(tar_path: Path) -> pd.DataFrame | None:
    """Load per-sample gene count files from a GEO *_RAW.tar archive (e.g., GSE229822, GSE287704)."""
    if not tar_path.exists():
        return None
    series_list: dict[str, pd.Series] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            if m.name.endswith(".gz"):
                text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
            else:
                text = raw_bytes.decode("utf-8", errors="replace")
            lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("__") and not ln.startswith("#")]
            if len(lines) < 100:
                continue
            sep = "\t" if "\t" in lines[0] else ("," if "," in lines[0] else r"\s+")
            sub = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, low_memory=False)
            if sub.shape[1] < 2:
                continue
            # Detect header row
            try:
                float(sub.iloc[0, -1])
                has_hdr = False
            except Exception:
                has_hdr = True
            if has_hdr:
                hdr = [str(x).strip().lower() for x in sub.iloc[0].tolist()]
                sub = sub.iloc[1:].reset_index(drop=True)
                sub.columns = hdr
                # Choose gene column and count column
                gcol = sub.columns[0]
                for cand in ("gene_name", "symbol", "gene_symbol", "gene_id", "ensembl_id"):
                    if cand in sub.columns:
                        gcol = cand
                        break
                vcol = sub.columns[-1]
                for cand in ("count", "counts", "raw_count", "expected_count", "tpm", "fpkm"):
                    for col in sub.columns:
                        if cand in col and col != gcol:
                            vcol = col
                            break
                vals = pd.to_numeric(sub[vcol], errors="coerce")
                idx = sub[gcol].astype(str).str.strip().values
            else:
                vals = pd.to_numeric(sub.iloc[:, 1], errors="coerce")
                idx = sub.iloc[:, 0].astype(str).str.strip().values
            gsm = re.search(r"(GSM\d+)", m.name)
            sname = gsm.group(1) if gsm else Path(m.name).stem
            s = pd.Series(vals.values, index=idx)
            s = s[~s.index.duplicated(keep="first")]
            series_list[sname] = s
    if series_list:
        return pd.DataFrame(series_list)
    return None


def load_rnaseq_suppl(cohort: dict[str, Any], raw_dir: Path) -> pd.DataFrame | None:
    """Load RNA-seq supplementary count/expression table for a GEO cohort with exact format handling."""
    gse = cohort["id"]
    cdir = raw_dir / gse
    suppls = cohort.get("suppl_files", [])
    if not suppls:
        return None

    # Special case 1: per-sample tar archives
    for sf in suppls:
        if sf.endswith("_RAW.tar"):
            return load_per_sample_tar_counts(cdir / sf)

    # Locate primary count/expression file
    target = None
    for sf in suppls:
        if "metadata" in sf.lower():
            continue
        p = cdir / sf
        if p.exists():
            target = p
            break
    if target is None:
        return None

    # Special case 2: GSE148725 Excel (contains cluster DE stats + 82 sample '- TPM' cols + Mean cols)
    if gse == "GSE148725":
        df = pd.read_excel(target)
        tpm_cols = [c for c in df.columns if str(c).endswith(" - TPM")]
        out = df[tpm_cols].apply(pd.to_numeric, errors="coerce")
        # Rename '0 - 1_0M - TPM' -> '1_0M', '1 - 1_4M - TPM' -> '1_4M'
        new_cols = []
        for c in tpm_cols:
            m = re.search(r"^\d+\s*-\s*(.+?)\s*-\s*TPM$", str(c))
            new_cols.append(m.group(1).strip() if m else str(c))
        out.columns = new_cols
        out.index = df["Name"].astype(str).str.strip().values
        return out

    # Special case 3: GSE334345 merged gene count TSV (GeneId, Chr, Start, End, Length, GeneName, GeneBiotype, *_count)
    if gse == "GSE334345":
        df = pd.read_csv(target, sep="\t", low_memory=False)
        cnt_cols = [c for c in df.columns if str(c).endswith("_count")]
        out = df[cnt_cols].apply(pd.to_numeric, errors="coerce")
        out.index = df["GeneName"].astype(str).str.strip().values
        return out

    # Special case 4: GSE137338 R write.table format (unnamed row index = Ensembl IDs, 111 cols = samples)
    if gse == "GSE137338":
        df = pd.read_csv(target, sep="\t", index_col=0, low_memory=False)
        out = df.apply(pd.to_numeric, errors="coerce")
        out.index = out.index.astype(str).str.strip()
        return out

    # Generic reader for standard CSV / TSV / XLSX
    name_low = target.name.lower()
    if name_low.endswith(".xlsx") or name_low.endswith(".xls"):
        df = pd.read_excel(target)
    elif name_low.endswith(".csv") or name_low.endswith(".csv.gz"):
        df = pd.read_csv(target, low_memory=False)
    else:
        df = pd.read_csv(target, sep="\t", low_memory=False)
        if df.shape[1] == 1:
            df = pd.read_csv(target, sep=r"\s+", low_memory=False)

    # Check if pandas already read R-style unnamed gene row index
    idx_looks_like_genes = (
        df.index.dtype == object
        and not isinstance(df.index, pd.RangeIndex)
        and np.mean([str(x).startswith("ENSG") or bool(re.match(r"^[A-Za-z]", str(x))) for x in df.index[:100]]) > 0.7
    )
    if idx_looks_like_genes:
        out = df.apply(pd.to_numeric, errors="coerce")
        out = out.loc[:, out.notna().mean(axis=0) > 0.8]
        out.index = df.index.astype(str).str.strip()
        return out

    # Otherwise identify gene ID column (prefer HGNC symbol over Ensembl if both exist)
    gene_col = df.columns[0]
    for c in df.columns[:6]:
        cl = str(c).lower().strip()
        if cl in ("gene_symbol", "symbol", "gene_name", "genename", "hgnc_symbol", "external_gene_name"):
            gene_col = c
            break

    skip_meta_cols = {
        "gene_id", "geneid", "ensembl_id", "ensembl", "gene", "gene_name", "genename",
        "symbol", "gene_symbol", "chr", "chromosome", "start", "end", "strand",
        "length", "biotype", "gene_biotype", "genebiotype", "description", "transcript",
        "unnamed: 0", "id",
    }
    num_cols = []
    for c in df.columns:
        if c == gene_col:
            continue
        cl = str(c).lower().strip()
        if cl in skip_meta_cols:
            continue
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.notna().mean() > 0.8:
            num_cols.append(c)

    out = df[num_cols].apply(pd.to_numeric, errors="coerce")
    out.index = df[gene_col].astype(str).str.strip().values
    return out


# ---------------------------------------------------------------------------
# 5. Standardized Clinical Label Inference (is_hc, group_std, subtype)
# ---------------------------------------------------------------------------
def augment_external_metadata(meta: pd.DataFrame, cohort: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
    """Merge supplementary clinical metadata files where GEO series_matrix omits group labels (e.g., GSE207751)."""
    gse = cohort["id"]
    if gse == "GSE207751":
        mp = raw_dir / gse / "GSE207751_whole_blood_metadata.csv.gz"
        if mp.exists():
            ext = pd.read_csv(mp)
            ext["Patient_id"] = ext["Patient_id"].astype(str).str.strip()
            if not meta.empty and "title" in meta.columns:
                meta = meta.copy()
                meta["Patient_id"] = meta["title"].astype(str).str.split("_").str[0].str.strip()
                merged = pd.merge(ext, meta, on="Patient_id", how="left")
                merged["sample_id"] = merged["Patient_id"]
                return merged
            ext["sample_id"] = ext["Patient_id"]
            return ext
    return meta


def infer_standard_labels(meta: pd.DataFrame, cohort: dict[str, Any]) -> pd.DataFrame:
    """Infer exact, dataset-verified clinical group, subtype, and is_hc flags."""
    meta = meta.copy()
    gse = cohort["id"]
    arm = cohort["arm"]
    meta["study_id"] = gse
    meta["arm"] = arm
    meta["etiology"] = cohort.get("etiology", "")
    meta["compartment"] = cohort.get("compartment", "")
    meta["platform_type"] = cohort.get("platform_type", "")

    def col_lower(name: str) -> pd.Series:
        if name in meta.columns:
            return meta[name].fillna("").astype(str).str.lower().str.strip()
        return pd.Series("", index=meta.index)

    text_cols = [c for c in meta.columns if c not in ("study_id", "arm", "etiology", "compartment", "platform_type")]
    combined = meta[text_cols].fillna("").astype(str).agg(" | ".join, axis=1).str.lower()

    is_hc = pd.Series(False, index=meta.index)
    group_std = pd.Series(arm, index=meta.index)
    subtype = pd.Series(cohort.get("etiology", ""), index=meta.index)

    if gse == "GSE69683":
        ch = col_lower("char_cohort")
        is_hc = ch.str.contains("healthy")
        group_std = np.where(is_hc, "healthy", "reactive")
        subtype = np.where(is_hc, "HC", np.where(ch.str.contains("severe"), "severe_asthma", "moderate_asthma"))
    elif gse == "GSE123750":
        is_hc = combined.str.contains(r"healthy|non-?asthma|control", regex=True)
        group_std = np.where(is_hc, "healthy", "reactive")
        subtype = np.where(is_hc, "HC", np.where(combined.str.contains("severe"), "pediatric_severe_asthma", "pediatric_asthma_wheeze"))
    elif gse == "GSE207751":
        cond = col_lower("condition")
        asth = col_lower("asthma")
        is_hc = (cond == "healthy") | (asth == "h")
        group_std = np.where(is_hc, "healthy", "reactive")
        subtype = np.where(is_hc, "HC", np.where(asth == "s", "severe_asthma", "moderate_asthma"))
    elif gse == "GSE148725":
        tp = col_lower("char_time_point")
        post = tp.str.contains("4 month|after") | col_lower("title").str.endswith("_4m")
        group_std = np.where(post, "reactive_post_benralizumab", "reactive_pre_benralizumab")
        subtype = np.where(post, "post_benralizumab_4m", "pre_benralizumab_0m")
    elif gse == "GSE334345":
        tp = col_lower("char_time_point")
        base = tp.str.contains("baseline") | col_lower("title").str.contains("baseline")
        wk12 = tp.str.contains("12") | col_lower("title").str.contains("12")
        group_std = np.where(base, "reactive_pre_mepolizumab", "reactive_post_mepolizumab")
        subtype = np.where(base, "baseline", np.where(wk12, "week_12_mepo", "week_4_mepo"))
    elif gse == "GSE313156":
        tm = col_lower("char_time")
        is_hc = tm.str.match(r"^week\s*0$") | col_lower("title").str.contains(r"_w0\b", regex=True)
        group_std = np.where(is_hc, "healthy", "reactive")
        subtype = np.where(is_hc, "HC_W0", "schistosoma_" + tm.str.replace(" ", "_"))
    elif gse == "GSE137338":
        sg = col_lower("char_subject_group")
        tp = col_lower("char_time_point_before_or_after_anthelmintic_treatment")
        is_hc = sg.str.contains("urban")
        is_after = (~is_hc) & (tp == "after")
        group_std = np.where(is_hc, "healthy", np.where(is_after, "reactive_post_tx", "reactive"))
        subtype = np.where(is_hc, "urban_HC", np.where(is_after, "helminth_post_tx", "helminth_infected_pre"))
    elif gse == "GSE122737":
        ds = col_lower("char_disease_state")
        tx = col_lower("char_treatment")
        is_hc = ds.str.contains("uninfected|control")
        is_post = (~is_hc) & (tx == "post")
        group_std = np.where(is_hc, "healthy", np.where(is_post, "reactive_post_tx", "reactive"))
        subtype = np.where(is_hc, "uninfected_HC", np.where(is_post, "hookworm_post_tx", "hookworm_pre_tx"))
    elif gse == "GSE325135":
        dx = col_lower("char_diagnosis")
        is_hc = dx == "hc"
        group_std = np.where(is_hc, "healthy", "reactive")
        subtype = np.where(is_hc, "HC", dx.str.upper())
    elif gse == "GSE160369":
        grp = col_lower("char_group")
        is_hc = grp == "control"
        group_std = np.where(is_hc, "healthy_ctrl_stim", "reactive")
        subtype = np.where(is_hc, "DRESS_media_ctrl", "DRESS_drug_stim")
    elif gse == "GSE26049":
        dis = col_lower("char_disease")
        is_hc = dis.str.contains("control")
        group_std = np.where(is_hc, "healthy", "neoplastic")
        ttl = col_lower("title")
        subtype = np.where(is_hc, "HC", np.where(ttl.str.contains("pmf"), "PMF", np.where(ttl.str.contains("pv"), "PV", "ET")))
    elif gse == "GSE61629":
        ds = col_lower("char_disease_state")
        is_hc = ds == "control"
        group_std = np.where(is_hc, "healthy", "neoplastic")
        subtype = np.where(is_hc, "HC", ds.str.upper())
    elif gse == "GSE54644":
        dx = col_lower("char_diagnosis")
        is_hc = dx == "normal"
        group_std = np.where(is_hc, "healthy", "neoplastic")
        subtype = np.where(is_hc, "Normal_Gran", dx.str.upper())
    elif gse == "GSE159514":
        is_hc = pd.Series(False, index=meta.index)
        group_std = pd.Series("neoplastic", index=meta.index)
        subtype = col_lower("char_disease").str.upper()
    elif gse == "GSE300470":
        is_hc = pd.Series(False, index=meta.index)
        group_std = pd.Series("neoplastic", index=meta.index)
        subtype = pd.Series("MF_PB_MNC", index=meta.index)
    elif gse == "GSE254098":
        is_hc = pd.Series(False, index=meta.index)
        group_std = pd.Series("neoplastic", index=meta.index)
        subtype = np.where(col_lower("char_group").str.contains("relapse"), "inv16_AML_relapse", "inv16_AML_diagnosis")
    elif gse == "GSE13159":
        lc = col_lower("char_leukemia_class")
        is_hc = lc.str.contains("non-leukemia|healthy")
        is_myeloid_neo = lc.str.contains(r"inv\(16\)|t\(16;16\)|\bcml\b|\bmds\b|\baml\b", regex=True)
        group_std = np.where(is_hc, "healthy", np.where(is_myeloid_neo, "neoplastic", "other_hematologic"))
        subtype = lc
    # --- Track 2 ---
    elif gse == "GSE229822":
        ttl = col_lower("title")
        stage = np.where(
            ttl.str.contains("stage_i_"), "Stage_I",
            np.where(ttl.str.contains("stage_ii_"), "Stage_II",
            np.where(ttl.str.contains("stage_iii_"), "Stage_III", "Stage_IV"))
        )
        group_std = stage
        subtype = stage
        is_hc = pd.Series(True, index=meta.index)
    elif gse == "GSE65239":
        hc_col = col_lower("char_hypereosinophilic_condition")
        is_hc = hc_col.str.contains("healthy")
        group_std = np.where(is_hc, "healthy", "reactive_purified_eos")
        subtype = hc_col
    elif gse == "GSE111789":
        pre = col_lower("title").str.contains("baseline")
        group_std = np.where(pre, "he_us_baseline", "he_us_post_prednisone")
        subtype = col_lower("title").str.extract(r"patient_\d+_(.+)")[0].fillna("he_us")
    elif gse == "GSE243490":
        tx = col_lower("char_treatment")
        e1 = tx.str.contains("ifng|tnf")
        e2 = tx.str.contains("il-4|il-33|gm-csf")
        is_hc = (~e1) & (~e2)
        group_std = np.where(e1, "eos_E1_IFNg_TNFa", np.where(e2, "eos_E2_IL4_IL33", "eos_E0_IL5"))
        subtype = group_std
    elif gse == "GSE128027":
        st = col_lower("char_stimulation")
        is_hc = st.str.contains("negctrl|control")
        group_std = np.where(is_hc, "eos_unstim", "eos_" + st)
        subtype = st
    elif gse == "GSE237284":
        ds = col_lower("char_disease_state")
        group_std = np.where(ds.str.contains("asthma"), "eos_asthma", "eos_copd")
        subtype = ds
    elif gse == "GSE230058":
        tx = col_lower("char_treatment")
        is_hc = tx.str.contains("media|control|untreated|il-3$|il3$", regex=True) & ~tx.str.contains("caco|hct|sw|ht29|colo", regex=True)
        group_std = np.where(is_hc, "eos_ctrl_or_IL3", "eos_CRC_TATE")
        subtype = tx
    elif gse == "GSE282860":
        tx = col_lower("char_treatment")
        is_hc = tx.str.contains("no cytokine|none|control")
        group_std = np.where(is_hc, "eos_no_cytokine", "eos_" + tx)
        subtype = tx
    elif gse == "GSE15811":
        ag = col_lower("char_agent")
        is_hc = ag.str.contains("mig|control")
        group_std = np.where(is_hc, "healthy_cd34_ctrl", "neoplastic_fgfr1_cd34")
        subtype = ag
    elif gse == "GSE15237":
        tx = col_lower("char_treatment")
        treated = tx.str.contains("glivec|imatinib")
        group_std = np.where(treated, "eol1_imatinib", "eol1_untreated")
        subtype = group_std
    elif gse == "GSE287704":
        is_hc = combined.str.contains(r"\bwt\b|wild|control|ntc|scramble|unedit", regex=True)
        group_std = np.where(is_hc, "eol1_wt", "eol1_tf_ko")
        subtype = col_lower("title")
    elif gse == "GSE56332":
        vec = col_lower("char_genotype_variation_vector")
        is_hc = vec.str.contains("shsc")
        is_g1s = vec.str.contains("gata1s")
        group_std = np.where(is_hc, "healthy_ctrl", np.where(is_g1s, "neoplastic_gata1s", "wt_gata1"))
        subtype = vec
    elif gse == "GSE12079":
        ds = col_lower("char_disease_state")
        ct = col_lower("char_cell_type")
        is_hc = (ds == "control") | ((ds == "") & (~ct.str.contains("cd3-")))
        group_std = np.where(is_hc, "healthy_tcell", "l_hes_tcell")
        subtype = np.where(is_hc, "HC_CD4_T", np.where(ds.str.contains("lymphoma"), "L_HES_T_lymphoma", "L_HES_premalignant"))

    meta["is_hc"] = pd.Series(is_hc, index=meta.index).astype(bool)
    meta["group_std"] = pd.Series(group_std, index=meta.index).astype(str)
    meta["subtype"] = pd.Series(subtype, index=meta.index).astype(str)
    return meta


# ---------------------------------------------------------------------------
# 6. Exact Alignment of Expression Columns <-> Metadata Sample IDs
# ---------------------------------------------------------------------------
def _norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def align_expr_and_meta(expr: pd.DataFrame, meta: pd.DataFrame, gse: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match expression columns to meta['sample_id'] with dataset-verified exact alignment."""
    expr = expr.copy()
    expr.columns = [str(c).strip() for c in expr.columns]
    meta = meta.copy()
    meta["sample_id"] = meta["sample_id"].astype(str).str.strip()

    # 0. Direct exact match on sample_id (GSM or GSE207751 Patient_id)
    meta_id_set = set(meta["sample_id"])
    overlap = [c for c in expr.columns if c in meta_id_set]
    if len(overlap) >= max(2, int(0.8 * min(len(expr.columns), len(meta)))):
        expr = expr[overlap]
        meta_aligned = meta.drop_duplicates("sample_id").set_index("sample_id").loc[overlap].reset_index()
        return expr, meta_aligned

    # 1. Dataset-specific exact column key builders
    mapped: dict[str, str] = {}

    if gse == "GSE325135" and "description" in meta.columns:
        # 'Library name: BEVAS-89' -> 'bevas89' <-> 'BEVAS_89'
        desc_map = {}
        for _, r in meta.iterrows():
            m = re.search(r"library\s*name\s*:\s*([A-Za-z0-9_\-]+)", str(r["description"]), flags=re.I)
            if m:
                desc_map[_norm_tok(m.group(1))] = r["sample_id"]
        for c in expr.columns:
            nc = _norm_tok(c)
            if nc in desc_map:
                mapped[c] = desc_map[nc]

    elif gse == "GSE137338" and "title" in meta.columns:
        # '1_S1_ensembl [96AF]' -> '96AF'
        br_map = {}
        for _, r in meta.iterrows():
            m = re.search(r"\[([^\]]+)\]", str(r["title"]))
            if m:
                br_map[m.group(1).strip().upper()] = r["sample_id"]
        for c in expr.columns:
            cu = c.strip().upper()
            if cu in br_map:
                mapped[c] = br_map[cu]

    elif gse == "GSE313156" and "title" in meta.columns:
        # 'Blood,S01_W0' -> 'S01_W0'
        tmap = {str(r["title"]).split(",")[-1].strip().upper(): r["sample_id"] for _, r in meta.iterrows()}
        for c in expr.columns:
            if c.upper() in tmap:
                mapped[c] = tmap[c.upper()]

    elif gse == "GSE334345" and "title" in meta.columns:
        # '0000010_Baseline_count' <-> '010_Baseline'
        def canon_334345(s: str) -> str:
            s = re.sub(r"_count$", "", s.strip(), flags=re.I).rstrip(".")
            parts = s.split("_", 1)
            if len(parts) == 2 and parts[0].isdigit():
                return f"{int(parts[0])}_{parts[1].lower()}"
            return _norm_tok(s)

        tmap = {canon_334345(str(r["title"])): r["sample_id"] for _, r in meta.iterrows()}
        for c in expr.columns:
            k = canon_334345(c)
            if k in tmap:
                mapped[c] = tmap[k]

    elif gse == "GSE300470" and "title" in meta.columns:
        # 'PMc1_peripheral blood_323584' -> '323584'
        tmap = {str(r["title"]).split("_")[-1].strip(): r["sample_id"] for _, r in meta.iterrows()}
        for c in expr.columns:
            if c in tmap:
                mapped[c] = tmap[c]

    elif gse == "GSE254098" and "title" in meta.columns:
        # 'diagnostic sample, 371' -> '371'
        tmap = {str(r["title"]).split(",")[-1].strip(): r["sample_id"] for _, r in meta.iterrows()}
        for c in expr.columns:
            if c in tmap:
                mapped[c] = tmap[c]

    elif gse == "GSE243490" and "title" in meta.columns:
        # S_E0_1..3 -> IL-5 Donor 1..3; S_E1_1..3 -> TNF+IFNG Donor 1..3; S_E2_1..3 -> IL4+IL33 Donor 1..3
        key_map = {}
        for _, r in meta.iterrows():
            grp = str(r.get("group_std", ""))
            dmatch = re.search(r"donor\s*(\d+)", str(r["title"]), flags=re.I)
            dnum = dmatch.group(1) if dmatch else ""
            if "E0" in grp:
                key_map[f"S_E0_{dnum}"] = r["sample_id"]
            elif "E1" in grp:
                key_map[f"S_E1_{dnum}"] = r["sample_id"]
            elif "E2" in grp:
                key_map[f"S_E2_{dnum}"] = r["sample_id"]
        for c in expr.columns:
            if c in key_map:
                mapped[c] = key_map[c]

    elif gse == "GSE237284" and "title" in meta.columns:
        # 'eosinophil, asthma, sample 21' -> '21'
        tmap = {}
        for _, r in meta.iterrows():
            m = re.search(r"sample\s*(\d+)", str(r["title"]), flags=re.I)
            if m:
                tmap[m.group(1)] = r["sample_id"]
        for c in expr.columns:
            if c in tmap:
                mapped[c] = tmap[c]

    elif gse == "GSE282860" and "title" in meta.columns:
        # '4147.10023.1094077.S33.W111102' -> '1094077' <-> '1094077_Donor1-1_none'
        tmap = {str(r["title"]).split("_")[0].strip(): r["sample_id"] for _, r in meta.iterrows()}
        for c in expr.columns:
            for tok in str(c).split("."):
                if tok in tmap:
                    mapped[c] = tmap[tok]
                    break

    elif gse == "GSE128027" and "title" in meta.columns:
        # 'neg_control_005' <-> 'NegCtrl_005'
        def canon_128027(s: str) -> str:
            s = s.lower().replace("neg_control", "negctrl").replace("negcontrol", "negctrl")
            return _norm_tok(s)

        tmap = {canon_128027(str(r["title"])): r["sample_id"] for _, r in meta.iterrows()}
        for c in expr.columns:
            k = canon_128027(c)
            if k in tmap:
                mapped[c] = tmap[k]

    # 2. Generic title exact / normalized fallback
    if len(mapped) < max(2, int(0.5 * len(expr.columns))) and "title" in meta.columns:
        title_to_gsm = dict(zip(meta["title"].astype(str).str.strip(), meta["sample_id"]))
        for c in expr.columns:
            if c in title_to_gsm and c not in mapped:
                mapped[c] = title_to_gsm[c]
        if len(mapped) < max(2, int(0.5 * len(expr.columns))):
            norm_map = {_norm_tok(t): g for t, g in title_to_gsm.items()}
            for c in expr.columns:
                if c in mapped:
                    continue
                nc = _norm_tok(c)
                if nc in norm_map:
                    mapped[c] = norm_map[nc]
                else:
                    for nt, g in norm_map.items():
                        if len(nc) >= 4 and (nc in nt or nt in nc):
                            mapped[c] = g
                            break

    if len(mapped) >= max(2, int(0.5 * min(len(expr.columns), len(meta)))):
        keep_cols = [c for c in expr.columns if c in mapped]
        expr_out = expr[keep_cols].rename(columns=mapped)
        expr_out = expr_out.loc[:, ~expr_out.columns.duplicated()]
        meta_aligned = meta.drop_duplicates("sample_id").set_index("sample_id").loc[expr_out.columns].reset_index()
        return expr_out, meta_aligned

    if expr.shape[1] == len(meta):
        expr.columns = meta["sample_id"].values
        return expr, meta.reset_index(drop=True)

    print(f"  [WARN] {gse}: Partial/unaligned {expr.shape[1]} expr cols vs {len(meta)} meta rows (mapped={len(mapped)}).", flush=True)
    return expr, meta


def quantile_normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standard Bolstad quantile normalization across samples (removes array-wide median/IQR drift)."""
    arr = df.to_numpy(dtype=np.float64)
    # Fill rare NaNs temporarily with column median
    col_med = np.nanmedian(arr, axis=0)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        arr_f = np.where(nan_mask, np.broadcast_to(col_med, arr.shape), arr)
    else:
        arr_f = arr
    order = np.argsort(arr_f, axis=0)
    sorted_vals = np.take_along_axis(arr_f, order, axis=0)
    rank_means = np.mean(sorted_vals, axis=1)
    out = np.empty_like(arr_f)
    for j in range(arr_f.shape[1]):
        out[order[:, j], j] = rank_means
    if nan_mask.any():
        out[nan_mask] = np.nan
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def process_track(track_key: str, cohorts: list[dict[str, Any]], raw_dir: Path, proc_dir: Path, only_id: str | None = None) -> list[dict[str, Any]]:
    proc_dir.mkdir(parents=True, exist_ok=True)
    qc_rows: list[dict[str, Any]] = []

    for c in cohorts:
        gse = c["id"]
        if only_id and gse != only_id:
            continue
        cdir = raw_dir / gse
        if not cdir.exists():
            qc_rows.append({"track": track_key, "id": gse, "status": "missing_dir"})
            continue

        mat_files = sorted(cdir.glob("*_series_matrix.txt.gz"))
        meta_parts = []
        expr_parts = []
        for mf in mat_files:
            m_df, e_df = parse_series_matrix(mf)
            meta_parts.append(m_df)
            if e_df is not None:
                expr_parts.append(e_df)

        meta = pd.concat(meta_parts, ignore_index=True) if meta_parts else pd.DataFrame()
        meta = augment_external_metadata(meta, c, raw_dir)

        expr: pd.DataFrame | None = None
        if c.get("platform_type") == "rnaseq":
            expr = load_rnaseq_suppl(c, raw_dir)
            if expr is None and expr_parts:
                expr = pd.concat(expr_parts, axis=1)
        else:
            if expr_parts:
                expr = pd.concat(expr_parts, axis=1)

        if expr is None or expr.empty:
            qc_rows.append({"track": track_key, "id": gse, "status": "no_expr_matrix", "n_meta": len(meta)})
            print(f"  [SKIP] {gse}: no expression matrix parsed.", flush=True)
            continue

        # Special critical QC fix for GSE26049: series_matrix duplicates the exact same 90 donors
        # as both log2 RMA ("RMA ...") and linear dChip ("dChip ..."). Keep ONLY the 90 unique RMA samples
        # BEFORE log-scale detection so RMA values are never double-logged or duplicated!
        if gse == "GSE26049" and not meta.empty and "title" in meta.columns:
            rma_mask = meta["title"].astype(str).str.startswith("RMA")
            if rma_mask.sum() >= 50:
                meta = meta.loc[rma_mask].reset_index(drop=True)
                keep_ids = [s for s in meta["sample_id"].astype(str) if s in expr.columns]
                expr = expr[keep_ids]

        n_genes_raw = expr.shape[0]
        expr = collapse_to_hgnc(expr, c.get("gpl"), c.get("platform_type", "rnaseq"))
        expr, norm_note = detect_and_normalize_expr(expr, c.get("platform_type", "rnaseq"))

        # Quantile-normalize microarrays with sample-wide intensity drift (e.g., GSE54644 linear Affy)
        if gse == "GSE54644":
            expr = quantile_normalize_df(expr)
            norm_note = norm_note + "+quantile_norm"

        if not meta.empty:
            meta = infer_standard_labels(meta, c)
            expr, meta = align_expr_and_meta(expr, meta, gse)
        else:
            meta = pd.DataFrame({
                "sample_id": expr.columns,
                "study_id": gse,
                "arm": c["arm"],
                "is_hc": False,
                "group_std": c["arm"],
                "subtype": c.get("etiology", ""),
            })

        # Keep ALL 18 MILE WHO classes in GSE13159 (healthy BM, myeloid neoplasms, and lymphoid ALL/CLL for specificity testing!)
        if gse == "GSE13159" and "group_std" in meta.columns:
            pass

        expr.round(4).to_csv(proc_dir / f"{gse}_expr.csv.gz", compression="gzip")
        meta.to_csv(proc_dir / f"{gse}_meta.csv", index=False)

        vals = expr.to_numpy(dtype=np.float64)
        miss_rate = float(np.isnan(vals).mean())
        med_val = float(np.nanmedian(vals))
        n_hc = int(meta["is_hc"].sum()) if "is_hc" in meta.columns else 0
        grp_counts = meta["group_std"].value_counts().to_dict() if "group_std" in meta.columns else {}
        aligned_ok = int(expr.shape[1]) == int(len(meta)) and list(expr.columns) == meta["sample_id"].astype(str).tolist()

        row = {
            "track": track_key,
            "id": gse,
            "arm": c["arm"],
            "etiology": c.get("etiology", ""),
            "compartment": c.get("compartment", ""),
            "platform_type": c.get("platform_type", ""),
            "n_samples_expr": int(expr.shape[1]),
            "n_meta": int(len(meta)),
            "aligned_1to1": aligned_ok,
            "n_hc": n_hc,
            "group_breakdown": json.dumps(grp_counts, ensure_ascii=False),
            "n_genes_raw": int(n_genes_raw),
            "n_hgnc_genes": int(expr.shape[0]),
            "missing_rate": round(miss_rate, 5),
            "median_log2_expr": round(med_val, 3),
            "norm_transform": norm_note,
            "status": "OK",
        }
        qc_rows.append(row)
        print(
            f"  [OK] {gse}: {expr.shape[0]} HGNC genes x {expr.shape[1]} samples (aligned={aligned_ok}) | HC={n_hc} | {norm_note} | {grp_counts}",
            flush=True,
        )

    return qc_rows


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-id", type=str, default=None, help="Process only one cohort and merge into bulk_cohort_qc_summary.csv")
    args = ap.parse_args()

    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_qc: list[dict[str, Any]] = []

    print("=== Processing Track 1 (Whole Blood / Granulocyte Bulk) ===", flush=True)
    all_qc.extend(
        process_track(
            "track1_bulk",
            manifest["track1_bulk"],
            ROOT / "data" / "raw" / "track1_bulk",
            ROOT / "data" / "processed" / "track1_bulk",
            only_id=args.only_id,
        )
    )

    print("\n=== Processing Track 2 (Purified Eosinophils & MLN-TK Drivers) ===", flush=True)
    all_qc.extend(
        process_track(
            "track2_eos_intrinsic",
            manifest["track2_eos_intrinsic"],
            ROOT / "data" / "raw" / "track2_eos_intrinsic",
            ROOT / "data" / "processed" / "track2_eos_intrinsic",
            only_id=args.only_id,
        )
    )

    qc_df = pd.DataFrame(all_qc)
    out_qc = ROOT / "results" / "qc" / "bulk_cohort_qc_summary.csv"
    out_qc.parent.mkdir(parents=True, exist_ok=True)
    if args.only_id and out_qc.exists():
        old_df = pd.read_csv(out_qc)
        old_df = old_df[old_df["id"] != args.only_id]
        qc_df = pd.concat([old_df, qc_df], ignore_index=True)
    qc_df.to_csv(out_qc, index=False, encoding="utf-8-sig")
    print(f"\nSaved Bulk QC summary ({len(qc_df)} cohorts) to {out_qc}", flush=True)


if __name__ == "__main__":
    main()
