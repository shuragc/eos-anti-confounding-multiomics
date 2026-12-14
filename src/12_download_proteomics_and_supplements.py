"""
12_download_proteomics_and_supplements.py
Fast multi-connection, resumable Range-chunk downloader for:
1. Public eosinophil / HES / plasma proteomics processed quantification tables
   (iProX PXD015450; PRIDE PXD004043, PXD057547, PXD057747, PXD046108, PXD062507)
2. Open-access supplementary packages & full-text XML from Europe PMC for the two
   controlled/unreleased gold-standard scRNA-seq studies:
   - PMC12578380 (2025 JCI, L-HES vs I-HES, phs004041.v1.p1 / PRJNA1259076)
   - PMC13005461 (2026 J Hematol Oncol, HES/CEL BM+PB, PRJCA055127)
3. Metadata snapshots for jPOST PXD052712 (JPST003150) & sibling datasets via OmicsDI.

Saves complete audit manifest to data/processed/proteomics_download_log.json.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
PROT_DIR = ROOT / "data" / "raw" / "track4_proteomics"
CTRL_DIR = ROOT / "data" / "raw" / "custom_or_controlled"
LOG_PATH = ROOT / "data" / "processed" / "proteomics_download_log.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (EOS-Reactive-vs-Neoplastic-ResearchPipeline/1.0)"}


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def _download_chunk(urls: list[str], start: int, end: int, part_path: Path) -> int:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return expected
    s = make_session()
    for attempt in range(8):
        cur_url = urls[attempt % len(urls)]
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            if existing > expected:
                part_path.unlink(missing_ok=True)
                existing = 0
            req_start = start + existing
            mode = "ab" if existing > 0 else "wb"
            with s.get(
                cur_url,
                headers={"Range": f"bytes={req_start}-{end}"},
                stream=True,
                timeout=(15, 35),
                allow_redirects=True,
            ) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                if r.status_code == 200 and existing > 0:
                    mode = "wb"
                    existing = 0
                total = existing
                with open(part_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                if total == expected:
                    return total
                raise RuntimeError(f"short chunk {total}/{expected}")
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(6.0, 1.0 + attempt))
    return 0


def download_fast(
    url: str,
    dest: Path,
    fallback_urls: list[str] | None = None,
    n_chunks: int = 8,
    allow_range: bool = True,
    timeout: tuple[int, int] = (20, 60),
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        sz = dest.stat().st_size
        return {
            "url": url,
            "path": str(dest.relative_to(ROOT)),
            "status": "skipped_exists",
            "bytes": sz,
            "mb": round(sz / (1024 * 1024), 3),
        }

    urls = [url] + (fallback_urls or [])
    s = make_session()

    # Probe size & range support
    total_bytes: int | None = None
    accept_ranges = False
    if allow_range:
        for u in urls:
            try:
                hr = s.head(u, timeout=15, allow_redirects=True)
                if hr.status_code == 200:
                    cl = hr.headers.get("content-length")
                    if cl and cl.isdigit():
                        total_bytes = int(cl)
                    accept_ranges = hr.headers.get("accept-ranges", "").lower() == "bytes"
                    break
            except Exception:
                pass

    # Use parallel Range chunks for files >= 300 KB
    if allow_range and accept_ranges and total_bytes and total_bytes >= 300_000:
        chunks = min(n_chunks, max(2, total_bytes // 150_000))
        chunk_size = (total_bytes + chunks - 1) // chunks
        ranges = []
        for idx in range(chunks):
            st = idx * chunk_size
            en = min(total_bytes - 1, (idx + 1) * chunk_size - 1)
            if st <= en:
                ranges.append((idx, st, en, dest.with_name(f"{dest.name}.part{idx}")))
        try:
            with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
                futs = {ex.submit(_download_chunk, urls, st, en, pp): (idx, pp) for idx, st, en, pp in ranges}
                for fut in as_completed(futs):
                    fut.result()
            tmp_full = dest.with_suffix(dest.suffix + ".assembling")
            with open(tmp_full, "wb") as out:
                for _, _, _, pp in ranges:
                    out.write(pp.read_bytes())
            tmp_full.replace(dest)
            for _, _, _, pp in ranges:
                pp.unlink(missing_ok=True)
            # Clean any legacy single .part file
            dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
            return {
                "url": url,
                "path": str(dest.relative_to(ROOT)),
                "status": "downloaded",
                "bytes": total_bytes,
                "mb": round(total_bytes / (1024 * 1024), 3),
                "chunks": len(ranges),
            }
        except Exception as e:
            print(f"    ! {dest.name} chunked failed ({e}), falling back to single stream", flush=True)

    # Single-stream fallback (or chunked-encoding endpoints like EuropePMC ZIP)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = ""
    for attempt in range(1, 5):
        cur_url = urls[(attempt - 1) % len(urls)]
        try:
            with s.get(cur_url, stream=True, timeout=timeout, allow_redirects=True) as r:
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}"
                    if r.status_code in (403, 404) and len(urls) == 1:
                        break
                    time.sleep(2 * attempt)
                    continue
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                exp = r.headers.get("content-length")
                if exp and exp.isdigit() and total < int(exp):
                    last_err = f"truncated {total}/{exp}"
                    time.sleep(2)
                    continue
                if total == 0:
                    last_err = "empty response"
                    time.sleep(2)
                    continue
                tmp.replace(dest)
                return {
                    "url": cur_url,
                    "path": str(dest.relative_to(ROOT)),
                    "status": "downloaded",
                    "bytes": total,
                    "mb": round(total / (1024 * 1024), 3),
                }
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * attempt)

    tmp.unlink(missing_ok=True)
    return {
        "url": url,
        "path": str(dest.relative_to(ROOT)),
        "status": "failed",
        "error": last_err,
    }


def download_iprox_pxd015450() -> dict[str, Any]:
    out_dir = PROT_DIR / "PXD015450_iProX_HES_skin"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "accession": "PXD015450",
        "repository": "iProX (IPX0001718000 / IPX0001718001)",
        "description": "Quantitative LC-MS/MS proteomics of idiopathic HES skin lesions vs healthy control skin (PUMCH, PMID 32019674)",
        "files": [],
    }
    s = make_session()
    meta_path = out_dir / "PXD015450_proxi_metadata.json"
    if not meta_path.exists():
        r = s.get("https://www.iprox.cn/proxi/datasets/PXD015450", timeout=25)
        if r.status_code == 200:
            meta_path.write_text(r.text, encoding="utf-8")

    url_http = "http://download.iprox.cn/IPX0001718000/IPX0001718001/proteinGroups.txt"
    url_https = "https://download.iprox.cn/IPX0001718000/IPX0001718001/proteinGroups.txt"
    print("[PXD015450] Downloading proteinGroups.txt (8-chunk parallel Range) ...", flush=True)
    res = download_fast(url_http, out_dir / "proteinGroups.txt", fallback_urls=[url_https], n_chunks=8)
    rec["files"].append(res)
    print(f"  [PXD015450] -> {res['status']} ({res.get('mb', res.get('bytes'))} MB)", flush=True)
    return rec


def download_pride_cohorts() -> list[dict[str, Any]]:
    targets = [
        {
            "accession": "PXD004043",
            "folder": "PXD004043_PRIDE_Eos_8Cytokines",
            "description": "Time-course activation of purified human blood eosinophils by 8 cytokines (IL-5, IL-3, GM-CSF, etc.) - proteome & phosphoproteome",
            "allow_ext": (".xlsx", ".xls", ".tsv", ".csv"),
            "max_mb": 20.0,
        },
        {
            "accession": "PXD057547",
            "folder": "PXD057547_PRIDE_LoaLoa_Plasma_diaPASEF",
            "description": "n=410 Loa loa parasitic hypereosinophilia plasma diaPASEF proteome (preprocessed_prot_table.csv)",
            "allow_files": {"preprocessed_prot_table.csv"},
            "max_mb": 20.0,
        },
        {
            "accession": "PXD057747",
            "folder": "PXD057747_PRIDE_PrimaryEos_vs_HL60",
            "description": "Proteomics of primary human blood eosinophils vs HL-60 clone 15 myeloid differentiation model",
            "allow_ext": (".xlsx", ".xls", ".tsv", ".csv"),
            "max_mb": 20.0,
        },
        {
            "accession": "PXD046108",
            "folder": "PXD046108_PRIDE_Eos_sEV_SWATH",
            "description": "Small extracellular vesicle (sEV) proteomics: human eosinophils vs neutrophils vs Th1/Th2/Th17",
            "allow_prefixes": ("eosinophils_", "neutrophils_", "SWATH_library"),
            "allow_ext": (".xlsx", ".tsv", ".csv"),
            "max_mb": 20.0,
        },
        {
            "accession": "PXD062507",
            "folder": "PXD062507_PRIDE_EoE_Tissue_Proteome",
            "description": "n=35 Eosinophilic esophagitis (EoE) esophageal epithelium paired proteomics",
            "allow_ext": (".xlsx", ".xls", ".tsv", ".csv"),
            "max_mb": 20.0,
        },
    ]

    s = make_session()
    records = []
    download_jobs: list[tuple[dict[str, Any], str, float, str, Path]] = []

    for cfg in targets:
        acc = cfg["accession"]
        out_dir = PROT_DIR / cfg["folder"]
        out_dir.mkdir(parents=True, exist_ok=True)
        rec: dict[str, Any] = {
            "accession": acc,
            "repository": "PRIDE",
            "description": cfg["description"],
            "files": [],
        }
        records.append(rec)

        meta_path = out_dir / f"{acc}_pride_metadata.json"
        if not meta_path.exists():
            mr = s.get(f"https://www.ebi.ac.uk/pride/ws/archive/v2/projects/{acc}", timeout=30)
            if mr.status_code == 200:
                meta_path.write_text(mr.text, encoding="utf-8")

        all_files = []
        for page in range(5):
            r = s.get(
                f"https://www.ebi.ac.uk/pride/ws/archive/v2/projects/{acc}/files",
                params={"pageSize": 100, "page": page},
                timeout=30,
            )
            if r.status_code != 200:
                break
            batch = r.json()
            if not batch:
                break
            all_files.extend(batch)
            if len(batch) < 100:
                break

        cnt = 0
        for f in all_files:
            fn = f.get("fileName", "")
            mb = (f.get("fileSizeBytes") or 0) / (1024 * 1024)
            if mb > cfg["max_mb"]:
                continue
            if "allow_files" in cfg and fn not in cfg["allow_files"]:
                continue
            if "allow_ext" in cfg and not fn.lower().endswith(cfg["allow_ext"]):
                continue
            if "allow_prefixes" in cfg and not fn.startswith(cfg["allow_prefixes"]):
                continue
            locs = [l.get("value", "") for l in (f.get("publicFileLocations") or [])]
            ftp_url = next((u for u in locs if u.startswith("ftp://ftp.pride.ebi.ac.uk/")), "")
            if not ftp_url:
                continue
            http_url = ftp_url.replace("ftp://", "http://", 1)
            download_jobs.append((rec, f"{acc}/{fn}", round(mb, 2), http_url, out_dir / fn))
            cnt += 1
        print(f"[{acc}] Queued {cnt} files", flush=True)

    print(f"\nLaunching parallel download of {len(download_jobs)} PRIDE files (4 files x 8 chunks) ...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {
            ex.submit(download_fast, url, dest, None, 8, True, (20, 45)): (rec, label, mb)
            for rec, label, mb, url, dest in download_jobs
        }
        for fut in as_completed(fut_map):
            rec, label, mb = fut_map[fut]
            res = fut.result()
            rec["files"].append(res)
            print(f"  [PRIDE] {label} ({mb} MB) -> {res['status']} ({res.get('bytes', 0)} bytes)", flush=True)

    return records


def record_jpost_status() -> list[dict[str, Any]]:
    jpost_dir = PROT_DIR / "jPOST_eosinophil_matrix_metadata"
    jpost_dir.mkdir(parents=True, exist_ok=True)
    jpost_ids = ["PXD052712", "PXD052550", "PXD052200", "PXD052647", "PXD052708", "PXD065418"]
    s = make_session()
    records = []
    for pxd in jpost_ids:
        url = f"https://www.omicsdi.org/ws/dataset/jpost/{pxd}"
        try:
            r = s.get(url, timeout=25)
            if r.status_code == 200:
                d = r.json()
                (jpost_dir / f"{pxd}_omicsdi.json").write_text(r.text, encoding="utf-8")
                files_flat = []
                for fv in d.get("file_versions") or []:
                    for k, v in (fv.get("body") or {}).get("files", {}).items():
                        if isinstance(v, list):
                            for u in v:
                                files_flat.append({"type": k, "url": u})
                non_raw = [x for x in files_flat if not x["url"].lower().endswith((".raw", ".d.zip", ".mzml"))]
                records.append({
                    "accession": pxd,
                    "repository": "jPOST",
                    "title": d.get("name", ""),
                    "total_files": len(files_flat),
                    "non_raw_files": non_raw,
                    "download_status": (
                        "raw_only_no_processed_table"
                        if len(non_raw) == 0
                        else "jpost_storage_redirect_or_ftp_only"
                    ),
                })
        except Exception as e:
            records.append({"accession": pxd, "repository": "jPOST", "error": str(e)})
    return records


def download_epmc_supplements() -> list[dict[str, Any]]:
    papers = [
        {
            "pmcid": "PMC12578380",
            "folder": "PRJNA1259076_JCI190853_open_supp",
            "label": "2025 JCI (Tefft/Choi et al., phs004041.v1.p1 / PRJNA1259076) L-HES vs I-HES open supplementary data",
        },
        {
            "pmcid": "PMC13005461",
            "folder": "PRJCA055127_JHO2026_open_supp",
            "label": "2026 J Hematol Oncol (Wu/Ying et al., PRJCA055127) HES/CEL BM+PB open supplementary data",
        },
    ]
    records = []
    for p in papers:
        pmcid = p["pmcid"]
        out_dir = CTRL_DIR / p["folder"]
        out_dir.mkdir(parents=True, exist_ok=True)
        rec: dict[str, Any] = {
            "pmcid": pmcid,
            "description": p["label"],
            "files": [],
            "extracted_files": [],
        }
        xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
        print(f"[{pmcid}] Downloading fullTextXML ...", flush=True)
        xml_res = download_fast(xml_url, out_dir / f"{pmcid}_fullText.xml", allow_range=False, timeout=(25, 120))
        rec["files"].append(xml_res)
        print(f"  [{pmcid}] XML -> {xml_res['status']} ({xml_res.get('bytes', 0)} bytes)", flush=True)

        zip_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
        zip_path = out_dir / f"{pmcid}_supplementaryFiles.zip"
        print(f"[{pmcid}] Downloading supplementaryFiles ZIP ...", flush=True)
        zip_res = download_fast(zip_url, zip_path, allow_range=False, timeout=(30, 240))
        rec["files"].append(zip_res)
        print(f"  [{pmcid}] ZIP -> {zip_res['status']} ({zip_res.get('mb', zip_res.get('bytes'))} MB)", flush=True)

        if zip_path.exists() and zipfile.is_zipfile(zip_path):
            extract_dir = out_dir / "extracted"
            extract_dir.mkdir(exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
                for info in zf.infolist():
                    rec["extracted_files"].append({
                        "name": info.filename,
                        "bytes": info.file_size,
                        "mb": round(info.file_size / (1024 * 1024), 3),
                    })
            print(f"  [{pmcid}] Extracted {len(rec['extracted_files'])} files", flush=True)
        records.append(rec)
    return records


def main() -> None:
    t0 = time.time()
    # Run PRIDE, iProX, EuropePMC, and jPOST metadata concurrently across distinct hosts
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_pride = ex.submit(download_pride_cohorts)
        f_iprox = ex.submit(download_iprox_pxd015450)
        f_epmc = ex.submit(download_epmc_supplements)
        f_jpost = ex.submit(record_jpost_status)

        audit: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": 0.0,
            "iprox": f_iprox.result(),
            "pride": f_pride.result(),
            "jpost_metadata": f_jpost.result(),
            "europepmc_supplements": f_epmc.result(),
        }
    audit["elapsed_sec"] = round(time.time() - t0, 1)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll done in {audit['elapsed_sec']}s! Saved log to {LOG_PATH}", flush=True)


if __name__ == "__main__":
    main()
