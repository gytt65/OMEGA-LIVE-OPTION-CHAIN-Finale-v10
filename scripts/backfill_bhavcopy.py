#!/usr/bin/env python3
"""
scripts/backfill_bhavcopy.py — NSE F&O UDiFF bhavcopy backfill downloader
===========================================================================

Downloads missing NSE F&O bhavcopy files for the **post-July-8-2024 UDiFF
format** into omega_data/bhavcopy_cache.

Official URL pattern:
  https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip

Usage:
  python scripts/backfill_bhavcopy.py                          # default range
  python scripts/backfill_bhavcopy.py --start 2024-07-08 --end 2026-03-26
  python scripts/backfill_bhavcopy.py --dry-run                # show plan only

Features:
  • Idempotent — skips files already present in cache
  • Skips weekends automatically
  • Logs and continues on 404 / holiday (file not on NSE)
  • Retry with back-off on transient network errors
  • Progress logging to stdout and logs/backfill_bhavcopy.log
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import requests

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT   = SCRIPT_DIR.parent
CACHE_DIR   = REPO_ROOT / "omega_data" / "bhavcopy_cache"
LOG_DIR     = REPO_ROOT / "logs"

# ── NSE archive ────────────────────────────────────────────────────────────
BASE_URL    = "https://nsearchives.nseindia.com/content/fo"
FILE_TMPL   = "BhavCopy_NSE_FO_0_0_0_{date}_F_0000.csv.zip"

# ── Date range defaults ────────────────────────────────────────────────────
DEFAULT_START = date(2024, 7, 8)
DEFAULT_END   = date(2026, 3, 26)

# ── Retry / throttle ───────────────────────────────────────────────────────
MAX_RETRIES   = 3
RETRY_BACKOFF = [2, 5, 10]   # seconds between retries
INTER_DELAY   = 0.5          # seconds between successful downloads (polite)


# ── Logging setup ──────────────────────────────────────────────────────────

def _setup_logging(verbose: bool = False) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "backfill_bhavcopy.log"

    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ]
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)
    return logging.getLogger("backfill")


# ── HTTP session with NSE-friendly headers ─────────────────────────────────

def _build_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Referer": "https://www.nseindia.com/",
    })
    return sess


# ── Trading-day calendar helpers ───────────────────────────────────────────

def _is_weekend(d: date) -> bool:
    return d.weekday() >= 5   # Saturday=5, Sunday=6


def _trading_days(start: date, end: date):
    """Yield every weekday between start and end (inclusive)."""
    cur = start
    while cur <= end:
        if not _is_weekend(cur):
            yield cur
        cur += timedelta(days=1)


# ── File helpers ───────────────────────────────────────────────────────────

def _local_filename(d: date) -> str:
    return FILE_TMPL.format(date=d.strftime("%Y%m%d"))


def _file_exists_in_cache(d: date, cache_dir: Path) -> Optional[Path]:
    """
    Return path if a file for this date already exists in cache_dir,
    using both the new UDiFF name and the old-style bhav name as fallbacks.
    """
    import calendar as _cal
    mon = _cal.month_abbr[d.month]     # 'Jul', 'Aug', …
    dd  = d.strftime("%d")
    yyyy = d.strftime("%Y")

    candidates = [
        # New UDiFF zip
        cache_dir / _local_filename(d),
        # Old-style (pre-Jul-8-2024) CSVs — may already be present
        cache_dir / f"fo{dd}{mon}{yyyy}bhav.csv",
        cache_dir / f"fo{dd}{mon}{yyyy}bhav.csv.gz",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _validate_zip(path: Path) -> bool:
    """Return True if path is a valid (non-empty) zip archive."""
    try:
        with zipfile.ZipFile(path) as zf:
            return len(zf.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


# ── Core downloader ────────────────────────────────────────────────────────

def download_date(
    d: date,
    session: requests.Session,
    cache_dir: Path,
    logger: logging.Logger,
    dry_run: bool = False,
) -> str:
    """
    Download UDiFF bhavcopy zip for date d.

    Returns one of: 'skipped' | 'downloaded' | 'not_found' | 'failed' | 'dry_run'
    """
    existing = _file_exists_in_cache(d, cache_dir)
    if existing:
        logger.debug(f"{d}  SKIP  (already cached: {existing.name})")
        return "skipped"

    filename = _local_filename(d)
    url = f"{BASE_URL}/{filename}"
    dest = cache_dir / filename

    if dry_run:
        logger.info(f"{d}  DRY-RUN  would download {url}")
        return "dry_run"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"{d}  GET  {url}  (attempt {attempt})")
            resp = session.get(url, timeout=60, stream=True)

            if resp.status_code == 404:
                logger.info(f"{d}  NOT_FOUND  (HTTP 404 — likely NSE holiday)")
                return "not_found"

            if resp.status_code != 200:
                raise requests.HTTPError(
                    f"HTTP {resp.status_code} for {url}"
                )

            # Stream to disk
            tmp = dest.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    fh.write(chunk)

            # Validate zip integrity before committing
            if not _validate_zip(tmp):
                tmp.unlink(missing_ok=True)
                raise ValueError(f"Downloaded file is not a valid zip: {tmp.name}")

            tmp.rename(dest)
            size_kb = dest.stat().st_size // 1024
            logger.info(f"{d}  OK  {filename}  ({size_kb} KB)")
            return "downloaded"

        except (requests.RequestException, OSError, ValueError) as exc:
            logger.warning(f"{d}  ERROR (attempt {attempt}): {exc}")
            if attempt < MAX_RETRIES:
                sleep_s = RETRY_BACKOFF[attempt - 1]
                logger.info(f"{d}  retrying in {sleep_s}s …")
                time.sleep(sleep_s)
            else:
                logger.error(f"{d}  FAILED after {MAX_RETRIES} attempts")
                return "failed"

    return "failed"   # should not reach


# ── Main entry ─────────────────────────────────────────────────────────────

def run(
    start: date = DEFAULT_START,
    end:   date = DEFAULT_END,
    cache_dir: Path = CACHE_DIR,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict:
    logger = _setup_logging(verbose)
    cache_dir.mkdir(parents=True, exist_ok=True)

    session = _build_session()

    days = list(_trading_days(start, end))
    total = len(days)

    logger.info("=" * 60)
    logger.info(f"NSE F&O UDiFF Bhavcopy Backfill")
    logger.info(f"  Start : {start}   End : {end}")
    logger.info(f"  Cache : {cache_dir}")
    logger.info(f"  Weekdays to check: {total}")
    logger.info(f"  Dry-run: {dry_run}")
    logger.info("=" * 60)

    counts = {"downloaded": 0, "skipped": 0, "not_found": 0, "failed": 0, "dry_run": 0}
    failed_dates: list[str] = []
    not_found_dates: list[str] = []

    for i, d in enumerate(days, 1):
        status = download_date(d, session, cache_dir, logger, dry_run=dry_run)
        counts[status] = counts.get(status, 0) + 1

        if status == "failed":
            failed_dates.append(str(d))
        elif status == "not_found":
            not_found_dates.append(str(d))

        # Polite delay between actual downloads
        if status == "downloaded":
            time.sleep(INTER_DELAY)

        # Progress heartbeat every 50 dates
        if i % 50 == 0:
            logger.info(f"  Progress: {i}/{total}  |  {counts}")

    # ── Coverage summary ──────────────────────────────────────────────
    all_cached = sorted(cache_dir.glob("*bhav*")) + sorted(cache_dir.glob("BhavCopy*"))
    all_cached = sorted(set(all_cached), key=lambda p: p.name)

    # Find first / last cached date from filenames
    import re
    cached_dates_old: list[date] = []
    cached_dates_new: list[date] = []

    for p in cache_dir.iterdir():
        # Old: fo05Jul2024bhav.csv
        m = re.match(r"fo(\d{2})([A-Za-z]{3})(\d{4})bhav", p.name)
        if m:
            import calendar as _cal
            abbrs = {v: k for k, v in enumerate(_cal.month_abbr) if k}
            mo = abbrs.get(m.group(2).capitalize(), 0)
            if mo:
                try:
                    cached_dates_old.append(date(int(m.group(3)), mo, int(m.group(1))))
                except ValueError:
                    pass
        # New: BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip
        m2 = re.search(r"BhavCopy_NSE_FO_0_0_0_(\d{8})_", p.name)
        if m2:
            try:
                raw = m2.group(1)
                cached_dates_new.append(date(int(raw[:4]), int(raw[4:6]), int(raw[6:])))
            except ValueError:
                pass

    all_dates = sorted(cached_dates_old + cached_dates_new)
    first_cached = str(all_dates[0]) if all_dates else "N/A"
    last_cached  = str(all_dates[-1]) if all_dates else "N/A"

    logger.info("")
    logger.info("=" * 60)
    logger.info("BACKFILL SUMMARY")
    logger.info(f"  First cached date : {first_cached}")
    logger.info(f"  Last cached date  : {last_cached}")
    logger.info(f"  Total files cached: {len(all_dates)}")
    logger.info(f"  Newly downloaded  : {counts['downloaded']}")
    logger.info(f"  Already present   : {counts['skipped']}")
    logger.info(f"  Not found (holiday): {counts['not_found']}  ({len(not_found_dates)} dates)")
    logger.info(f"  Failed            : {counts['failed']}")
    if failed_dates:
        logger.warning(f"  Failed dates: {failed_dates[:20]}" + (" ..." if len(failed_dates) > 20 else ""))
    if not_found_dates:
        logger.info(f"  Holiday/missing dates (first 20): {not_found_dates[:20]}")
    logger.info("=" * 60)

    result = {
        "first_cached": first_cached,
        "last_cached":  last_cached,
        "total_cached": len(all_dates),
        "downloaded":   counts["downloaded"],
        "skipped":      counts["skipped"],
        "not_found":    counts["not_found"],
        "failed":       counts["failed"],
        "failed_dates": failed_dates,
        "not_found_dates": not_found_dates,
    }
    return result


def _parse_args():
    ap = argparse.ArgumentParser(description="Backfill NSE F&O UDiFF bhavcopy files")
    ap.add_argument("--start",   default=str(DEFAULT_START), help="Start date YYYY-MM-DD")
    ap.add_argument("--end",     default=str(DEFAULT_END),   help="End date YYYY-MM-DD")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR),   help="Path to bhavcopy_cache dir")
    ap.add_argument("--dry-run", action="store_true",         help="Show plan without downloading")
    ap.add_argument("--verbose", action="store_true",         help="Debug-level logging")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = run(
        start     = date.fromisoformat(args.start),
        end       = date.fromisoformat(args.end),
        cache_dir = Path(args.cache_dir),
        dry_run   = args.dry_run,
        verbose   = args.verbose,
    )
    sys.exit(0 if result["failed"] == 0 else 1)
