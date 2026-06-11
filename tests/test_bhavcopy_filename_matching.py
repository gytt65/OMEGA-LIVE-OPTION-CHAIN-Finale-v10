"""
Regression tests for NSEBhavCopyProvider._load_bhavcopy_for_date().

Covers:
- fo{DD}{Mon}{YYYY}bhav.csv (NSE jugaad abbreviated-month convention) is found
- fo{DDMMYYYY}bhav.csv (numeric-month fallback) is still found
- Cached file is loaded even when bhavcopy_fo_save() raises (cache-first guarantee)
- --source multi is no longer accepted by the CLI
"""

import calendar
import datetime
import os
import sys
import tempfile
from unittest.mock import patch

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Helpers ───────────────────────────────────────────────────────────────────

_MINIMAL_COLS = [
    'INSTRUMENT', 'SYMBOL', 'EXPIRY_DT', 'STRIKE_PR', 'OPTION_TYP',
    'OPEN', 'HIGH', 'LOW', 'CLOSE', 'CONTRACTS', 'VAL_INLAKH', 'OPEN_INT', 'CHG_IN_OI',
]


def _write_fake_csv(path: str) -> None:
    """Write a minimal single-row bhav copy CSV at path."""
    row = {c: ('OPTIDX' if c == 'INSTRUMENT' else ('NIFTY' if c == 'SYMBOL' else 0))
           for c in _MINIMAL_COLS}
    pd.DataFrame([row]).to_csv(path, index=False)


def _make_provider(tmpdir: str):
    """Create NSEBhavCopyProvider pointing at tmpdir."""
    from data_providers import NSEBhavCopyProvider
    return NSEBhavCopyProvider(cache_dir=tmpdir)


def _noop_save(*args, **kwargs) -> None:
    """Replacement for bhavcopy_fo_save that does nothing (simulates network skip)."""
    pass


def _raising_save(*args, **kwargs) -> None:
    """Replacement for bhavcopy_fo_save that raises (simulates network failure)."""
    raise ConnectionError("Simulated network failure")


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_jugaad_abbrev_month_filename_found():
    """fo25Jun2024bhav.csv must be found for date 2024-06-25."""
    test_date = datetime.date(2024, 6, 25)
    mon = calendar.month_abbr[test_date.month]  # 'Jun'
    fname = f"fo{test_date.strftime('%d')}{mon}{test_date.strftime('%Y')}bhav.csv"

    with tempfile.TemporaryDirectory() as tmpdir:
        _write_fake_csv(os.path.join(tmpdir, fname))
        prov = _make_provider(tmpdir)

        import data_providers as dp
        with patch.object(dp, 'bhavcopy_fo_save', _noop_save):
            result = prov._load_bhavcopy_for_date(test_date)

        assert result is not None, f"Expected file {fname!r} to be found, got None"
        assert len(result) == 1


def test_numeric_month_filename_still_found():
    """fo25062024bhav.csv (numeric-month fallback) must also be found."""
    test_date = datetime.date(2024, 6, 25)
    fname = f"fo{test_date.strftime('%d%m%Y')}bhav.csv"

    with tempfile.TemporaryDirectory() as tmpdir:
        _write_fake_csv(os.path.join(tmpdir, fname))
        prov = _make_provider(tmpdir)

        import data_providers as dp
        with patch.object(dp, 'bhavcopy_fo_save', _noop_save):
            result = prov._load_bhavcopy_for_date(test_date)

        assert result is not None, f"Expected numeric-month file {fname!r} to be found"
        assert len(result) == 1


def test_cached_file_loaded_when_network_raises():
    """If bhavcopy_fo_save raises, a locally cached file must still be returned."""
    test_date = datetime.date(2024, 1, 11)
    mon = calendar.month_abbr[test_date.month]  # 'Jan'
    fname = f"fo{test_date.strftime('%d')}{mon}{test_date.strftime('%Y')}bhav.csv"

    with tempfile.TemporaryDirectory() as tmpdir:
        _write_fake_csv(os.path.join(tmpdir, fname))
        prov = _make_provider(tmpdir)

        import data_providers as dp
        with patch.object(dp, 'bhavcopy_fo_save', _raising_save):
            result = prov._load_bhavcopy_for_date(test_date)

        assert result is not None, (
            "Cache-first guarantee failed: bhavcopy_fo_save raised but local file was not returned"
        )
        assert len(result) == 1


def test_source_multi_not_accepted_by_cli():
    """--source multi must raise SystemExit (removed from CLI choices)."""
    import subprocess
    result = subprocess.run(
        [sys.executable, '-m', 'eval.real_data_validation',
         '--mode', 'NIRV_ONLY',
         '--start-date', '2024-01-01',
         '--end-date', '2024-01-31',
         '--source', 'multi'],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert result.returncode != 0, (
        "--source multi should be rejected but CLI exited with 0"
    )
    assert 'invalid choice' in result.stderr.lower() or 'error' in result.stderr.lower(), (
        f"Expected argparse error, got stderr: {result.stderr!r}"
    )
