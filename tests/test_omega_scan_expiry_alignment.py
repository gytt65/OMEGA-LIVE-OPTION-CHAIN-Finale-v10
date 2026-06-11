"""OMEGA scan input alignment tests (expiry/instrument + canonical snapshot)."""

import ast
from datetime import datetime
from pathlib import Path

import pytz


def _load_namespace():
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {
        "get_ist_now",
        "_normalize_expiry_ymd",
        "_get_chain_rows",
        "_validate_chain_matches_expiry",
        "_store_chain_snapshot",
        "_get_chain_snapshot_for_scan",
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
        "st": _StreamlitStub(),
    }
    exec(code, ns)
    return ns


def test_token_present_and_matching_snapshot_accepts_scan_input():
    ns = _load_namespace()
    ns["st"].session_state = {"upstox_access_token": "token-123", "selected_expiry": "2026-03-26"}

    chain_rows = [
        {
            "strike_price": 24000,
            "call_options": {"market_data": {"ltp": 100}},
            "put_options": {"market_data": {"ltp": 95}},
        }
    ]
    ns["_store_chain_snapshot"]({"data": chain_rows}, "NSE_INDEX|Nifty 50", "2026-03-26", "omega_auto_fetch")
    rows, ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-03-26", "NSE_INDEX|Nifty 50")
    assert err is None
    assert len(rows) == 1
    assert ctx.get("source") == "omega_auto_fetch"


def test_selected_expiry_mismatch_blocks_scan_input():
    ns = _load_namespace()
    ns["st"].session_state = {"upstox_access_token": "token-123", "selected_expiry": "2026-04-02"}

    chain_rows = [
        {
            "strike_price": 24000,
            "call_options": {"market_data": {"ltp": 100}},
            "put_options": {"market_data": {"ltp": 95}},
        }
    ]
    ns["_store_chain_snapshot"]({"data": chain_rows}, "NSE_INDEX|Nifty 50", "2026-03-26", "omega_auto_fetch")
    _rows, _ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-04-02", "NSE_INDEX|Nifty 50")
    assert err is not None
    assert "Expiry mismatch" in err


def test_missing_canonical_snapshot_blocks_even_if_legacy_key_exists():
    ns = _load_namespace()
    ns["st"].session_state = {
        "upstox_access_token": "token-123",
        "selected_expiry": "2026-03-26",
        # Legacy key should not be treated as authoritative snapshot.
        "option_chain_data": [{"strike_price": 24000, "ltp": 100, "option_type": "CE"}],
    }
    _rows, _ctx, err = ns["_get_chain_snapshot_for_scan"]("2026-03-26", "NSE_INDEX|Nifty 50")
    assert err is not None
    assert "No canonical option-chain snapshot" in err
