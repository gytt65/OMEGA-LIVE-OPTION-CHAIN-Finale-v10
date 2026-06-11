"""Regression tests for EventCalendar date correctness and fallbacks.

This module extracts only EventCalendar/get_ist_now from opmAI_app.py to avoid
importing the full Streamlit runtime.
"""

import ast
import datetime as dt
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import pytz

from nse_specs import ContractSpecResolver


def _load_event_namespace(contract_spec_resolver=ContractSpecResolver):
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IST":
                    selected.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name == "get_ist_now":
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "EventCalendar":
            selected.append(node)

    module = ast.Module(body=selected, type_ignores=[])
    code = compile(module, str(app_path), "exec")

    ns = {
        "datetime": dt.datetime,
        "timedelta": dt.timedelta,
        "pytz": pytz,
        "pd": pd,
        "time": time,
        "os": os,
        "Dict": Dict,
        "Tuple": Tuple,
        "ContractSpecResolver": contract_spec_resolver,
        "get_market_holidays_api": lambda: [],
    }
    exec(code, ns)
    return ns


def test_next_expiry_uses_tuesday_regime_as_of_2026_03_04():
    ns = _load_event_namespace()
    event_calendar = ns["EventCalendar"]

    next_exp, days = event_calendar.get_next_expiry(
        as_of=dt.date(2026, 3, 4),
        underlying="NIFTY",
    )

    assert next_exp == dt.date(2026, 3, 10)
    assert days == 6


def test_next_expiry_rolls_back_for_tuesday_holiday():
    class _TuesdayResolver:
        def __init__(self, *args, **kwargs):
            _ = (args, kwargs)

        def get_expiry_dates(self, underlying="NIFTY", as_of=None, n=12, exchange_calendar=None):
            _ = underlying
            as_of = as_of or dt.date.today()
            out = []
            target = as_of + dt.timedelta(days=(1 - as_of.weekday()) % 7)  # Tuesday
            while len(out) < n:
                d = target
                while exchange_calendar is not None and not exchange_calendar.is_trading_day(d):
                    d -= dt.timedelta(days=1)
                if d >= as_of:
                    out.append(d)
                target += dt.timedelta(days=7)
            return out

    ns = _load_event_namespace(contract_spec_resolver=_TuesdayResolver)
    ns["get_market_holidays_api"] = lambda: [{"date": "2026-02-24", "description": "Tuesday holiday"}]
    event_calendar = ns["EventCalendar"]

    next_exp, days = event_calendar.get_next_expiry(
        as_of=dt.date(2026, 2, 23),
        underlying="NIFTY",
    )
    assert next_exp == dt.date(2026, 2, 23)
    assert days == 0


def test_holi_2026_date_is_correct_in_fallback_events():
    ns = _load_event_namespace()
    ns["get_market_holidays_api"] = lambda: []
    event_calendar = ns["EventCalendar"]

    events = event_calendar.get_upcoming_events(days=30, as_of=dt.date(2026, 2, 20))
    assert any(e["date"] == "2026-03-03" and "Holi" in e["event"] for e in events)


def test_upcoming_events_not_empty_when_holiday_api_fails():
    ns = _load_event_namespace()

    def _boom():
        raise RuntimeError("API unavailable")

    ns["get_market_holidays_api"] = _boom
    event_calendar = ns["EventCalendar"]

    events = event_calendar.get_upcoming_events(days=20, as_of=dt.date(2026, 4, 1))
    assert len(events) > 0
