"""Regression tests for custom AlertManager matching and persistence.

Extracts only minimal AlertManager helpers from opmAI_app.py.
"""

import ast
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

import pytz


def _load_alert_namespace(data_path: Path):
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {"get_ist_now", "_safe_float"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IST":
                    selected.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "AlertManager":
            selected.append(node)

    module = ast.Module(body=selected, type_ignores=[])
    code = compile(module, str(app_path), "exec")

    ns = {
        "datetime": dt.datetime,
        "pytz": pytz,
        "os": os,
        "json": json,
        "hashlib": hashlib,
        "time": time,
        "DATA_PATH": str(data_path),
    }
    exec(code, ns)
    return ns


def test_check_alerts_ignores_mismatched_symbol_strike_and_type(tmp_path):
    ns = _load_alert_namespace(tmp_path)
    alert_mgr = ns["AlertManager"]()

    alert_id = alert_mgr.add_alert(
        alert_type="price",
        symbol="NIFTY",
        strike=24000,
        option_type="CALL",
        threshold=100.0,
        direction="above",
    )

    assert alert_mgr.check_alerts(
        {"symbol": "BANKNIFTY", "strike": 24000, "option_type": "CALL", "ltp": 120.0}
    ) == []
    assert alert_mgr.check_alerts(
        {"symbol": "NIFTY", "strike": 24100, "option_type": "CALL", "ltp": 120.0}
    ) == []
    assert alert_mgr.check_alerts(
        {"symbol": "NIFTY", "strike": 24000, "option_type": "PUT", "ltp": 120.0}
    ) == []

    hits = alert_mgr.check_alerts(
        {"symbol": "NIFTY", "strike": 24000, "option_type": "CALL", "ltp": 120.0}
    )
    assert len(hits) == 1
    assert hits[0]["id"] == alert_id


def test_triggered_alert_persists_and_does_not_retrigger(tmp_path):
    ns = _load_alert_namespace(tmp_path)
    alert_manager_cls = ns["AlertManager"]

    mgr = alert_manager_cls()
    alert_id = mgr.add_alert(
        alert_type="price",
        symbol="NIFTY",
        strike=24000,
        option_type="CALL",
        threshold=100.0,
        direction="above",
    )

    hits = mgr.check_alerts(
        {"symbol": "NIFTY", "strike": 24000, "option_type": "CALL", "ltp": 125.0}
    )
    assert len(hits) == 1
    assert hits[0]["triggered_value"] == 125.0
    assert hits[0].get("triggered_at")

    mgr_reloaded = alert_manager_cls()
    loaded_triggered = mgr_reloaded.get_triggered_alerts(limit=20)
    match = [a for a in loaded_triggered if a["id"] == alert_id]
    assert match
    assert match[0]["triggered"] is True

    # Already-triggered alert should not trigger again without reset.
    assert mgr_reloaded.check_alerts(
        {"symbol": "NIFTY", "strike": 24000, "option_type": "CALL", "ltp": 130.0}
    ) == []
