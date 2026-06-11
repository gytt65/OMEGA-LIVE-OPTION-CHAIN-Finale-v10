"""Tests for intraday candle interval validation per Upstox V3 docs.

opmAI_app.py cannot be imported in test (25k-line Streamlit app with heavy init).
Instead, we replicate the exact validation logic from UpstoxV3Engine.fetch_intraday_candles
and verify it matches the V3 API documentation constraints:
  - unit: minutes | hours | days  (no weeks/months)
  - minutes: interval 1-300
  - hours: interval 1-5
  - days: interval exactly 1
"""

import pytest


# Exact validation logic extracted from opmAI_app.py UpstoxV3Engine.fetch_intraday_candles
INTRADAY_VALID_UNITS = {'minutes', 'hours', 'days'}


def _validate_intraday(unit: str, interval: str) -> bool:
    """Return True if the unit/interval combination is valid per V3 docs."""
    unit = str(unit or 'minutes').strip().lower()
    if unit not in INTRADAY_VALID_UNITS:
        return False
    try:
        interval_n = int(interval)
    except (ValueError, TypeError):
        return False
    if interval_n <= 0:
        return False
    if unit == 'minutes' and not (1 <= interval_n <= 300):
        return False
    if unit == 'hours' and not (1 <= interval_n <= 5):
        return False
    if unit == 'days' and interval_n != 1:
        return False
    return True


# ── Invalid combinations ─────────────────────────────────────────────────


@pytest.mark.parametrize("unit,interval", [
    ("minutes", "0"),
    ("minutes", "-1"),
    ("minutes", "301"),
    ("hours", "0"),
    ("hours", "6"),
    ("hours", "100"),
    ("days", "0"),
    ("days", "2"),
    ("days", "10"),
    ("weeks", "1"),       # weeks not allowed for intraday
    ("months", "1"),      # months not allowed for intraday
    ("invalid", "5"),
    ("minutes", "abc"),   # non-numeric interval
    ("minutes", ""),      # empty interval
])
def test_invalid_intraday_rejected(unit, interval):
    assert _validate_intraday(unit, interval) is False


# ── Valid combinations ───────────────────────────────────────────────────


@pytest.mark.parametrize("unit,interval", [
    ("minutes", "1"),
    ("minutes", "5"),
    ("minutes", "15"),
    ("minutes", "300"),
    ("hours", "1"),
    ("hours", "2"),
    ("hours", "5"),
    ("days", "1"),
])
def test_valid_intraday_accepted(unit, interval):
    assert _validate_intraday(unit, interval) is True


# ── Boundary cases ───────────────────────────────────────────────────────


def test_minutes_boundaries():
    assert _validate_intraday("minutes", "1") is True
    assert _validate_intraday("minutes", "300") is True
    assert _validate_intraday("minutes", "0") is False
    assert _validate_intraday("minutes", "301") is False


def test_hours_boundaries():
    assert _validate_intraday("hours", "1") is True
    assert _validate_intraday("hours", "5") is True
    assert _validate_intraday("hours", "0") is False
    assert _validate_intraday("hours", "6") is False


def test_days_must_be_exactly_1():
    assert _validate_intraday("days", "1") is True
    assert _validate_intraday("days", "2") is False
    assert _validate_intraday("days", "0") is False


def test_valid_units_constant():
    """Verify the valid unit set matches V3 intraday docs."""
    assert INTRADAY_VALID_UNITS == {'minutes', 'hours', 'days'}
