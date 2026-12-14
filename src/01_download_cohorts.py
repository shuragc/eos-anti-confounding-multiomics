"""
01_download_cohorts.py
Resumable, polite downloader for verified public GEO and ArrayExpress cohorts
defined in config/cohort_manifest.yaml.

Features:
- Downloads GEO series_matrix.txt.gz (contains normalized microarray matrices + full sample metadata)
- Downloads verified GEO supplementary count/h5ad/tar files
- Downloads GPL platform annotation tables (for microarray probe -> HGNC symbol mapping)
- Performs HEAD file-size audit before downloading large scRNA-seq archives (--max-mb safety cap)
- Saves complete download audit trail to data/processed/download_log.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "cohort_manifest.yaml"
LOG_PATH = ROOT / "data" / "processed" / "download_log.json"

HEADERS = {"User-Agent": "EOS-Reactive-vs-Neoplastic-ResearchPipeline/1.0"}


def gse_prefix(gse: str) -> str:
    """Return NCBI GEO FTP series directory prefix, e.g., GSE69683 -> GSE69nnn."""
    num = gse.upper().replace("GSE", "")
    if len(num) <= 3:
        return "GSEnnn"
    return f"GSE{num[:-3]}nnn"


def gpl_prefix(gpl: str) -> str:
    """Return NCBI GEO FTP platform directory prefix, e.g., GPL13158 -> GPL13nnn."""
    num = gpl.upper().replace("GPL", "")
    if len(num) <= 3:
        return "GPLnnn"
    return f"GPL{num[:-3]}nnn"


def head_info(session: requests.Session, url: str) -> tuple[float | None, int | None, bool]:
    try:
        r = session.head(url, allow_redirects=True, timeout=20)
        if r.status_code == 200:
            cl = int(r.headers["content-length"]) if "content-length" in r.headers else None
            mb = round(cl / (1024 * 1024), 2) if cl is not None else None
            accept_ranges = r.headers.get("accept-ranges", "").lower() == "bytes"
            return mb, cl, accept_ranges
    except Exception:
        pass
    return None, None, False


def head_size_mb(session: requests.Session, url: str) -> float | None:
    mb, _, _ = head_info(session, url)
    return mb


def _download_range_chunk(
    urls: list[str],
    start: int,
    end: int,
    part_path: Path,
) -> int:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return expected
    s = requests.Session()
    s.headers.update(HEADERS)
    for attempt in range(8):
        url = urls[attempt % len(urls)]
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            if existing > expected:
                part_path.unlink(missing_ok=True)
                existing = 0
            req_start = start + existing
            mode = "ab" if existing > 0 else "wb"
            with s.get(url, headers={"Range": f"bytes={req_start}-{end}"}, stream=True, timeout=(30, 300)) as r:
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
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    return 0


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    max_mb: float | None = None,
    sleep_sec: float = 0.15,
    n_chunks: int = 6,
    known_bytes: int | None = None,
    fallback_urls: list[str] | None = None,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if known_bytes is None or dest.stat().st_size == known_bytes:
            mb = round(dest.stat().st_size / (1024 * 1024), 2)
            return {"url": url, "path": str(dest), "status": "cached", "size_mb": mb}

    all_urls = [url] + [u for u in (fallback_urls or []) if u != url]
    if known_bytes is not None and known_bytes > 0:
        cl_bytes = known_bytes
        size_mb = round(cl_bytes / (1024 * 1024), 2)
        accept_ranges = True
    else:
        size_mb, cl_bytes, accept_ranges = head_info(session, url)

    if max_mb is not None and size_mb is not None and size_mb > max_mb:
        return {
            "url": url,
            "path": str(dest),
            "status": f"skipped_over_limit({size_mb}MB>{max_mb}MB)",
            "size_mb": size_mb,
        }

    time.sleep(sleep_sec)
    tmp = dest.with_suffix(dest.suffix + ".part")

    # Fast resumable parallel HTTP Range download for files >= 1 MB
    if accept_ranges and cl_bytes is not None and cl_bytes >= 1 * 1024 * 1024 and n_chunks > 1:
        chunk_sz = (cl_bytes + n_chunks - 1) // n_chunks
        ranges = [(i * chunk_sz, min(cl_bytes - 1, (i + 1) * chunk_sz - 1)) for i in range(n_chunks)]
        ranges = [(a, b) for a, b in ranges if a <= b]
        part_paths = [dest.with_suffix(dest.suffix + f".c{i}.part") for i in range(len(ranges))]
        try:
            with ThreadPoolExecutor(max_workers=min(8, len(ranges))) as ex:
                futs = [
                    ex.submit(_download_range_chunk, all_urls, a, b, pp)
                    for (a, b), pp in zip(ranges, part_paths)
                ]
                for fu in futs:
                    fu.result()
            total = 0
            with open(tmp, "wb") as fout:
                for pp in part_paths:
                    with open(pp, "rb") as fin:
                        while True:
                            buf = fin.read(1024 * 1024)
                            if not buf:
                                break
                            fout.write(buf)
                            total += len(buf)
                    pp.unlink(missing_ok=True)
            if total == cl_bytes:
                tmp.replace(dest)
                return {
                    "url": url,
                    "path": str(dest),
                    "status": "downloaded",
                    "size_mb": round(total / (1024 * 1024), 2),
                }
            tmp.unlink(missing_ok=True)
        except Exception:
            # Keep completed chunk parts for resumability on retry; fall through only if tiny
            if cl_bytes >= 5 * 1024 * 1024:
                return {"url": url, "path": str(dest), "status": "chunk_retry_needed", "size_mb": size_mb}
            tmp.unlink(missing_ok=True)

    for attempt in range(6):
        u_try = all_urls[attempt % len(all_urls)]
        try:
            with session.get(u_try, stream=True, timeout=(30, 300)) as r:
                if r.status_code != 200:
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    return {"url": u_try, "path": str(dest), "status": f"http_{r.status_code}", "size_mb": size_mb}
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            tmp.replace(dest)
            return {
                "url": u_try,
                "path": str(dest),
                "status": "downloaded",
                "size_mb": round(total / (1024 * 1024), 2),
            }
        except Exception as e:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 5:
                return {"url": u_try, "path": str(dest), "status": f"error:{e}", "size_mb": size_mb}
            time.sleep(2.0 * (attempt + 1))
    return {"url": url, "path": str(dest), "status": "failed", "size_mb": size_mb}


def list_geo_matrix_files(session: requests.Session, gse: str) -> list[str]:
    """List exact series_matrix.txt.gz filenames from GEO HTTPS directory listing."""
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse_prefix(gse)}/{gse}/matrix/"
    try:
        r = session.get(base, timeout=20)
        if r.status_code == 200:
            files = sorted(set(re.findall(r'href="([^"]+_series_matrix\.txt\.gz)"', r.text)))
            if files:
                return [base + f for f in files]
    except Exception:
        pass
    return [f"{base}{gse}_series_matrix.txt.gz"]


def download_gpl_annotation(session: requests.Session, gpl: str, dest_dir: Path) -> dict[str, Any]:
    """Download GPL platform-only annotation table (NOT family.soft which can be multi-GB)."""
    gpl = gpl.strip()
    # 1. Try curated annot.gz first (~3-15 MB)
    annot_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{gpl_prefix(gpl)}/{gpl}/annot/{gpl}.annot.gz"
    dest_annot = dest_dir / f"{gpl}.annot.gz"
    res = download_file(session, annot_url, dest_annot, max_mb=100)
    if res["status"] in ("downloaded", "cached"):
        return res

    # 2. Fallback: platform-only SOFT table via GEO acc.cgi (gzipped on save, ~3-20 MB)
    import gzip as _gzip

    dest_soft = dest_dir / f"{gpl}_platform.soft.gz"
    if dest_soft.exists() and dest_soft.stat().st_size > 1000:
        return {
            "url": "cached_platform_soft",
            "path": str(dest_soft),
            "status": "cached",
            "size_mb": round(dest_soft.stat().st_size / (1024 * 1024), 2),
        }
    acc_url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=full"
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_soft.with_suffix(".gz.part")
    try:
        with session.get(acc_url, stream=True, timeout=(20, 120)) as r:
            if r.status_code != 200:
                return {"url": acc_url, "path": str(dest_soft), "status": f"http_{r.status_code}", "size_mb": None}
            with _gzip.open(tmp, "wb") as gz:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        gz.write(chunk)
        tmp.replace(dest_soft)
        return {
            "url": acc_url,
            "path": str(dest_soft),
            "status": "downloaded_platform_soft",
            "size_mb": round(dest_soft.stat().st_size / (1024 * 1024), 2),
        }
    except Exception as e:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return {"url": acc_url, "path": str(dest_soft), "status": f"error:{e}", "size_mb": None}


def download_geo_cohort(
    session: requests.Session,
    cohort: dict[str, Any],
    out_root: Path,
    max_mb: float | None = None,
    audit_only: bool = False,
) -> dict[str, Any]:
    gse = cohort["id"]
    cdir = out_root / gse
    cdir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"id": gse, "files": []}

    # 1. Series matrix (metadata + microarray expression)
    matrix_urls = list_geo_matrix_files(session, gse)
    for murl in matrix_urls:
        fname = murl.split("/")[-1]
        if audit_only:
            sz = head_size_mb(session, murl)
            record["files"].append({"url": murl, "status": "audit", "size_mb": sz})
        else:
            record["files"].append(download_file(session, murl, cdir / fname, max_mb=max_mb))

    # 2. Supplementary files (counts / h5ad / tar)
    for sf in cohort.get("suppl_files", []):
        surl = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse_prefix(gse)}/{gse}/suppl/{quote(sf)}"
        if audit_only:
            sz = head_size_mb(session, surl)
            record["files"].append({"url": surl, "status": "audit", "size_mb": sz})
        else:
            record["files"].append(download_file(session, surl, cdir / sf, max_mb=max_mb))

    return record


def download_arrayexpress_cohort(
    session: requests.Session,
    cohort: dict[str, Any],
    out_root: Path,
    max_mb: float | None = None,
    audit_only: bool = False,
) -> dict[str, Any]:
    acc = cohort["id"]
    cdir = out_root / acc
    cdir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"id": acc, "files": []}
    try:
        info = session.get(f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}/info", timeout=30).json()
        http_base = info.get("httpLink", "").rstrip("/")
        study = session.get(f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}", timeout=30).json()
    except Exception as e:
        return {"id": acc, "status": f"biostudies_error:{e}", "files": []}

    # Recursively gather (path, size) from BioStudies JSON
    fsize_map: dict[str, int | None] = {}

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "path" in obj and isinstance(obj["path"], str):
                fp = obj["path"]
                sz = obj.get("size")
                if fp not in fsize_map or (sz and not fsize_map[fp]):
                    fsize_map[fp] = int(sz) if isinstance(sz, (int, float)) else None
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for it in obj:
                walk(it)

    walk(study)
    # Keep processed count matrices and metadata (skip raw fastq and huge RDS), sorted smallest first!
    keep = sorted(
        [
            (fp, fsize_map[fp])
            for fp in fsize_map
            if re.search(r"(\.mtx\.gz|barcodes\.tsv\.gz|features\.tsv\.gz|cellMetadata\.txt|\.sdrf\.txt)$", fp, re.I)
        ],
        key=lambda t: (t[1] or 0, t[0]),
    )
    for fp, known_sz in keep:
        fname = Path(fp).name
        url_fire = f"{http_base}/Files/{fp}" if not fp.startswith("http") else fp
        url_bs = f"https://www.ebi.ac.uk/biostudies/files/{acc}/{fp}"
        if audit_only:
            sz = round(known_sz / (1024 * 1024), 2) if known_sz else head_size_mb(session, url_fire)
            record["files"].append({"url": url_fire, "status": "audit", "size_mb": sz})
        else:
            # Split into ~2-4MB resumable chunks (capped at 24 chunks) executed across 8 polite workers
            n_ch = max(4, min(24, int((known_sz or 0) // (3 * 1024 * 1024)) + 1)) if known_sz and known_sz >= 2 * 1024 * 1024 else 1
            res = download_file(
                session,
                url_fire,
                cdir / fname,
                max_mb=max_mb,
                n_chunks=n_ch,
                known_bytes=known_sz,
                fallback_urls=[url_bs],
            )
            print(f"    [ArrayExpress file] {fname}: {res['status']} ({res.get('size_mb')}MB)", flush=True)
            record["files"].append(res)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["track1", "track2", "track3", "all"], default="all")
    parser.add_argument("--max-mb", type=float, default=1000.0, help="Skip single files larger than this MB cap")
    parser.add_argument("--audit-only", action="store_true", help="Only query file sizes via HEAD without downloading")
    parser.add_argument("--priority-max", type=int, default=2, help="For track3, max priority level to include")
    parser.add_argument("--only-id", type=str, default=None, help="Download only a specific cohort ID")
    args = parser.parse_args()

    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    session = requests.Session()
    session.headers.update(HEADERS)

    log: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "tracks": {}, "gpls": {}}
    gpls_needed: set[str] = set()

    track_map = {
        "track1": ("track1_bulk", ROOT / "data" / "raw" / "track1_bulk"),
        "track2": ("track2_eos_intrinsic", ROOT / "data" / "raw" / "track2_eos_intrinsic"),
        "track3": ("track3_scrna", ROOT / "data" / "raw" / "track3_scrna"),
    }
    selected = list(track_map.keys()) if args.track == "all" else [args.track]

    # Collect and download GPL annotation files FIRST (critical for microarray preprocessing)
    for tkey in selected:
        mkey, _ = track_map[tkey]
        for c in manifest.get(mkey, []):
            if c.get("platform_type") == "microarray" and c.get("gpl"):
                gpls_needed.add(c["gpl"])
    if gpls_needed and not args.audit_only:
        gpl_dir = ROOT / "data" / "raw" / "gpl_annotations"
        print(f"\n=== Downloading {len(gpls_needed)} GPL platform annotations ===", flush=True)
        for gpl in sorted(gpls_needed):
            res = download_gpl_annotation(session, gpl, gpl_dir)
            log["gpls"][gpl] = res
            print(f"  {gpl}: {res['status']} ({res.get('size_mb')}MB)", flush=True)

    for tkey in selected:
        mkey, out_dir = track_map[tkey]
        cohorts = manifest.get(mkey, [])
        log["tracks"][mkey] = []
        print(f"\n=== {mkey} ({len(cohorts)} cohorts) ===", flush=True)
        for c in cohorts:
            cid = c["id"]
            if args.only_id and cid != args.only_id:
                continue
            if c.get("source") == "arrayexpress":
                if tkey == "track3" and c.get("priority", 1) > args.priority_max:
                    print(f"  [Skip priority>{args.priority_max}] {cid}", flush=True)
                    continue
                rec = download_arrayexpress_cohort(session, c, out_dir, max_mb=args.max_mb, audit_only=args.audit_only)
                log["tracks"][mkey].append(rec)
                summary = ", ".join(f"{Path(f['url']).name}:{f['status']}({f.get('size_mb')}MB)" for f in rec.get("files", []))
                print(f"  [ArrayExpress] {cid}: {summary[:300]}", flush=True)
                continue
            if tkey == "track3" and c.get("priority", 1) > args.priority_max:
                print(f"  [Skip priority>{args.priority_max}] {cid}", flush=True)
                continue
            rec = download_geo_cohort(session, c, out_dir, max_mb=args.max_mb, audit_only=args.audit_only)
            log["tracks"][mkey].append(rec)
            summary = ", ".join(f"{Path(f['url']).name}:{f['status']}({f.get('size_mb')}MB)" for f in rec["files"])
            print(f"  {cid}: {summary}", flush=True)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved download log to {LOG_PATH}", flush=True)


if __name__ == "__main__":
    main()
