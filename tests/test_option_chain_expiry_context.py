"""Expiry-context tests for canonical option-chain snapshot helpers.

These tests extract a minimal subset of functions from opmAI_app.py so we can
validate logic without importing the full Streamlit app.
"""

import ast
from datetime import datetime
from pathlib import Path

import pytz
import numpy as np


def _load_chain_namespace():
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {
        "get_ist_now",
        "_safe_float",
        "_normalize_expiry_ymd",
        "_resolve_target_expiry",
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


def _sample_rows():
    return [
        {
            "strike_price": 24000,
            "call_options": {
                "market_data": {"ltp": 102.5, "bid_price": 102.0, "ask_price": 103.0, "oi": 1200, "volume": 240}
            },
            "put_options": {
                "market_data": {"ltp": 98.25, "bid_price": 98.0, "ask_price": 98.5, "oi": 1000, "volume": 200}
            },
        }
    ]


def test_selected_expiry_is_source_of_truth():
    ns = _load_chain_namespace()
    ns["st"].session_state = {}

    rows = _sample_rows()
    ns["_store_chain_snapshot"]({"data": rows}, "NSE_INDEX|Nifty 50", "2026-03-26", "test")

    out_rows, out_ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-03-26", "NSE_INDEX|Nifty 50")
    assert err is None
    assert isinstance(out_rows, list) and len(out_rows) == 1
    assert out_ctx["expiry"] == "2026-03-26"

    _rows2, _ctx2, err2 = ns["_get_chain_snapshot_for_scan"]("2026-04-02", "NSE_INDEX|Nifty 50")
    assert err2 is not None
    assert "Expiry mismatch" in err2


def test_chain_rows_with_wrong_expiry_are_rejected():
    ns = _load_chain_namespace()
    ns["st"].session_state = {}

    rows = _sample_rows()
    rows[0]["expiry"] = "2026-04-02"  # explicit mismatch in row payload
    ns["_store_chain_snapshot"]({"data": rows}, "NSE_INDEX|Nifty 50", "2026-03-26", "test")

    _rows, _ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-03-26", "NSE_INDEX|Nifty 50")
    assert err is not None
    assert "do not match selected expiry" in err


def test_extract_market_price_maps_reads_nested_upstox_chain():
    ns = _load_chain_namespace()
    rows = _sample_rows()

    maps = ns["_extract_market_price_maps"](rows, scan_strikes=[24000, 24100])
    assert maps["market_ce"][24000] == 102.5
    assert maps["market_pe"][24000] == 98.25
    assert maps["market_ce_bid"][24000] == 102.0
    assert maps["market_pe_ask"][24000] == 98.5
    assert maps["market_ce_voi"][24000] > 0
    assert maps["market_pe_voi"][24000] > 0


def test_resolve_target_expiry_rejects_unavailable_selected_expiry():
    ns = _load_chain_namespace()
    fn = ns["_resolve_target_expiry"]

    assert fn(None, ["2026-03-26", "2026-04-02"]) == "2026-03-26"
    try:
        fn("2026-05-07", ["2026-03-26", "2026-04-02"])
        assert False, "Expected ValueError for unavailable selected expiry"
    except ValueError as exc:
        assert "unavailable" in str(exc).lower()
