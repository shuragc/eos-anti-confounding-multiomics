"""
download_emtab14010.py
Resumable, block-verified dual-mirror downloader for EMBL-EBI BioStudies E-MTAB-14010
(6 BD Rhapsody purified human blood eosinophil samples: 3 Asthma + 3 Healthy Control).

Uses small 128 KB fixed-offset HTTP Range blocks with short read timeouts and automatic
failover between EMBL-EBI Fire HTTPS and BioStudies Files HTTPS so transient 502/TCP stalls
never lose progress.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = ROOT / "data" / "raw" / "track3_scrna" / "E-MTAB-14010"

# Exact file sizes verified from https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-14010
FILES_ORDERED: list[tuple[str, int]] = [
    ("FJD-15-11-22-WTA-Asmatico.matrix.mtx.gz", 5827972),
    ("FJD-15-11-22-WTA-Control.matrix.mtx.gz", 6248914),
    ("FJD-30-01-23-WTA-Asmatico.matrix.mtx.gz", 6162666),
    ("FJD-30-01-23-WTA-Control.matrix.mtx.gz", 8368857),
    ("FJD-19-06-22-WTA-Asmatico.matrix.mtx.gz", 17837959),
    ("FJD-19-06-22-WTA-Control.matrix.mtx.gz", 71449435),
]

MIRRORS = [
    "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/010/E-MTAB-14010/Files/{fname}",
    "https://www.ebi.ac.uk/biostudies/files/E-MTAB-14010/{fname}",
]

HEADERS = {"User-Agent": "EOS-ResearchPipeline/1.0"}


def fetch_exact_sizes() -> dict[str, int]:
    """Verify exact byte sizes directly from BioStudies API JSON."""
    r = requests.get("https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-14010", timeout=30)
    r.raise_for_status()
    sizes: dict[str, int] = {}

    def walk(obj):
        if isinstance(obj, dict):
            if "path" in obj and "size" in obj and isinstance(obj["path"], str):
                sizes[Path(obj["path"]).name] = int(obj["size"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for it in obj:
                walk(it)

    walk(r.json())
    return sizes


def verify_gzip(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as gz:
            while gz.read(1024 * 512):
                pass
        return True
    except Exception:
        return False


def download_one_file(fname: str, total_bytes: int, block_kb: int = 128, workers: int = 4) -> bool:
    dest = DEST_DIR / fname
    if dest.exists() and dest.stat().st_size == total_bytes and verify_gzip(dest):
        print(f"  [CACHED OK] {fname} ({total_bytes / 1e6:.2f} MB)", flush=True)
        return True

    # Clean old coarse .c*.part files from previous attempts
    for old_p in DEST_DIR.glob(f"{fname}.c*.part"):
        old_p.unlink(missing_ok=True)

    block_sz = block_kb * 1024
    n_blocks = (total_bytes + block_sz - 1) // block_sz
    bin_path = DEST_DIR / f"{fname}.blocks.bin"
    state_path = DEST_DIR / f"{fname}.blocks.json"

    if state_path.exists() and bin_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("total_bytes") == total_bytes and state.get("block_sz") == block_sz:
            done_set = set(state.get("done", []))
        else:
            done_set = set()
    else:
        done_set = set()

    if not bin_path.exists() or bin_path.stat().st_size != total_bytes:
        with open(bin_path, "wb") as f:
            f.truncate(total_bytes)
        done_set = set()

    pending = [i for i in range(n_blocks) if i not in done_set]
    print(f"  [START] {fname}: {total_bytes / 1e6:.2f} MB ({len(done_set)}/{n_blocks} blocks cached, {len(pending)} left)", flush=True)
    if not pending:
        bin_path.replace(dest)
        state_path.unlink(missing_ok=True)
        return verify_gzip(dest)

    file_lock = threading.Lock()
    state_lock = threading.Lock()
    t0 = time.time()
    bytes_session = [0]
    urls = [m.format(fname=fname) for m in MIRRORS]

    def worker_fetch(blk_idx: int) -> bool:
        start = blk_idx * block_sz
        end = min(total_bytes - 1, start + block_sz - 1)
        expected = end - start + 1
        s = requests.Session()
        s.headers.update(HEADERS)
        for attempt in range(25):
            u = urls[(blk_idx + attempt) % len(urls)]
            try:
                r = s.get(u, headers={"Range": f"bytes={start}-{end}"}, timeout=(12, 35))
                if r.status_code in (200, 206) and len(r.content) == expected:
                    with file_lock:
                        with open(bin_path, "r+b") as f:
                            f.seek(start)
                            f.write(r.content)
                    with state_lock:
                        done_set.add(blk_idx)
                        bytes_session[0] += expected
                        if len(done_set) % 16 == 0 or len(done_set) == n_blocks:
                            state_path.write_text(
                                json.dumps({"total_bytes": total_bytes, "block_sz": block_sz, "done": sorted(done_set)}),
                                encoding="utf-8",
                            )
                            dt = max(time.time() - t0, 0.1)
                            kbps = (bytes_session[0] / 1024.0) / dt
                            pct = 100.0 * len(done_set) / n_blocks
                            print(f"    {fname}: {len(done_set)}/{n_blocks} ({pct:.1f}%) | avg {kbps:.1f} KB/s", flush=True)
                    return True
            except Exception:
                pass
            time.sleep(min(10.0, 0.8 * (attempt + 1)))
        return False

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(worker_fetch, idx) for idx in pending]
        results = [fu.result() for fu in as_completed(futs)]

    state_path.write_text(
        json.dumps({"total_bytes": total_bytes, "block_sz": block_sz, "done": sorted(done_set)}),
        encoding="utf-8",
    )
    if len(done_set) == n_blocks and all(results):
        if verify_gzip(bin_path):
            bin_path.replace(dest)
            state_path.unlink(missing_ok=True)
            print(f"  [DONE VERIFIED] {fname} ({total_bytes / 1e6:.2f} MB)", flush=True)
            return True
        else:
            print(f"  [ERR] Gzip CRC verification failed for {fname}", flush=True)
            return False
    print(f"  [PARTIAL] {fname}: {len(done_set)}/{n_blocks} blocks saved (resumable)", flush=True)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--block-kb", type=int, default=128)
    ap.add_argument("--max-files", type=int, default=6)
    args = ap.parse_args()

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    exact_sizes = fetch_exact_sizes()
    print(f"=== Resumable Micro-Block Download: E-MTAB-14010 (workers={args.workers}, block={args.block_kb}KB) ===", flush=True)
    for fname, fallback_sz in FILES_ORDERED[: args.max_files]:
        sz = exact_sizes.get(fname, fallback_sz)
        for pass_i in range(3):
            if download_one_file(fname, sz, block_kb=args.block_kb, workers=args.workers):
                break
            print(f"  [RETRY PASS {pass_i + 2}] {fname}...", flush=True)


if __name__ == "__main__":
    main()
