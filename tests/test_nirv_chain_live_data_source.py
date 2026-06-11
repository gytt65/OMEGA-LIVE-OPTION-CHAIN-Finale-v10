"""NIRV chain source tests: canonical snapshot only + nested map extraction."""

import ast
from datetime import datetime
from pathlib import Path

import pytz
import numpy as np


def _load_namespace():
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {
        "get_ist_now",
        "_safe_float",
        "_normalize_expiry_ymd",
        "_get_chain_rows",
        "_validate_chain_matches_expiry",
        "_store_chain_snapshot",
        "_get_chain_snapshot_for_scan",
        "_quick_liquidity_score",
        "_extract_market_price_maps",
    }

    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IST":
                    selected.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)

    module = ast.Module(body=selected, type_ignores=[])
    code = compile(module, str(app_path), "exec")

    class _StreamlitStub:
        session_state = {}

    ns = {
        "datetime": datetime,
        "pytz": pytz,
        "np": np,
        "st": _StreamlitStub(),
    }
    exec(code, ns)
    return ns


def test_nirv_rejects_legacy_option_chain_data_without_canonical_snapshot():
    ns = _load_namespace()
    ns["st"].session_state = {
        "selected_expiry": "2026-03-26",
        # Legacy, flat structure (non-canonical)
        "option_chain_data": [{"strike_price": 24000, "ltp": 88, "option_type": "CE"}],
    }
    _rows, _ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-03-26", "NSE_INDEX|Nifty 50")
    assert err is not None
    assert "No canonical option-chain snapshot" in err


def test_nirv_prefers_canonical_snapshot_over_legacy_payload():
    ns = _load_namespace()
    ns["st"].session_state = {
        "selected_expiry": "2026-03-26",
        "option_chain_data": [{"strike_price": 24000, "ltp": 9999, "option_type": "CE"}],
    }
    canonical_rows = [
        {
            "strike_price": 24000,
            "call_options": {"market_data": {"ltp": 101, "bid_price": 100.5, "ask_price": 101.5, "oi": 800, "volume": 120}},
            "put_options": {"market_data": {"ltp": 97, "bid_price": 96.5, "ask_price": 97.5, "oi": 700, "volume": 100}},
        }
    ]
    ns["_store_chain_snapshot"]({"data": canonical_rows}, "NSE_INDEX|Nifty 50", "2026-03-26", "sidebar_fetch")
    rows, _ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-03-26", "NSE_INDEX|Nifty 50")
    assert err is None
    maps = ns["_extract_market_price_maps"](rows, scan_strikes=[24000])
    assert maps["market_ce"][24000] == 101
    assert maps["market_pe"][24000] == 97


def test_nirv_live_map_empty_when_no_ltp_quotes():
    ns = _load_namespace()
    rows = [
        {
            "strike_price": 24000,
            "call_options": {"market_data": {"ltp": 0, "oi": 800, "volume": 120}},
            "put_options": {"market_data": {"ltp": 0, "oi": 700, "volume": 100}},
        }
    ]
    maps = ns["_extract_market_price_maps"](rows, scan_strikes=[24000])
    assert maps["market_ce"] == {}
    assert maps["market_pe"] == {}
