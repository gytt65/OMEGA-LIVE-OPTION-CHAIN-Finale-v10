"""Deep OTM scan profile tests for helper functions and multi-expiry scanner."""

import ast
import types
from datetime import datetime
from pathlib import Path

import numpy as np


def _load_namespace():
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {
        "_safe_float",
        "_normalize_scan_profile",
        "_resolve_scan_profile",
        "_default_moneyness_bounds",
        "_resolve_moneyness_bounds",
        "_extract_chain_strikes",
        "_derive_scan_strikes",
        "_option_moneyness_bucket",
        "_extract_chain_spot",
    }
    wanted_classes = {"MultiExpiryScanner"}

    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SCAN_RANGE_PROFILES":
                    selected.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in wanted_classes:
            selected.append(node)

    module = ast.Module(body=selected, type_ignores=[])
    code = compile(module, str(app_path), "exec")
    ns = {"np": np, "datetime": datetime}
    exec(code, ns)
    return ns


def _chain_row(strike, ltp=10.0, bid=9.8, ask=10.2, volume=1000, oi=10000):
    md = {"ltp": ltp, "bid_price": bid, "ask_price": ask, "volume": volume, "oi": oi}
    return {
        "strike_price": strike,
        "underlying_spot_price": 24000,
        "call_options": {"market_data": dict(md), "option_greeks": {"iv": 0.2}},
        "put_options": {"market_data": dict(md), "option_greeks": {"iv": 0.2}},
    }


def _build_scanner(ns):
    cls = ns["MultiExpiryScanner"]
    scanner = cls.__new__(cls)
    scanner.fetcher = None
    scanner.instrument_key = "NSE_INDEX|Nifty 50"
    scanner.spot_price = 24000.0
    scanner.lot_size = 50
    scanner.all_expiry_data = {
        "2026-03-26": {
            "data": [
                _chain_row(18000),
                _chain_row(24000),
                _chain_row(30000),
                _chain_row(33000),
            ]
        }
    }
    scanner.expiry_spot_map = {"2026-03-26": 24000.0}
    scanner.scan_results = []
    scanner.angel_api = None

    def _fake_analyze(self, opt_data, strike, opt_type, expiry, dte, T, r, q, spot_used):
        vol = float(opt_data.get("market_data", {}).get("volume", 1000) or 0)
        oi = float(opt_data.get("market_data", {}).get("oi", 10000) or 0)
        return {
            "expiry": expiry,
            "dte": dte,
            "strike": strike,
            "spot_used": spot_used,
            "type": opt_type,
            "ltp": 10.0,
            "mid_price": 10.0,
            "spread_pct": 1.0,
            "theoretical_price": 9.5,
            "mispricing_pct": 4.0,
            "net_mispricing_pct": 3.0,
            "iv": 20.0,
            "volume": vol,
            "oi": oi,
            "liquidity_score": 55,
            "moneyness": "OTM",
            "signal": "BUY",
            "expected_edge": 120.0,
            "risk_adjusted_mispricing": 0.0,
        }

    scanner._analyze_option_enhanced = types.MethodType(_fake_analyze, scanner)
    return scanner


def test_profile_strike_universe_monotonic():
    ns = _load_namespace()
    rows = [
        _chain_row(16000),
        _chain_row(18000),
        _chain_row(22000),
        _chain_row(24000),
        _chain_row(26000),
        _chain_row(30000),
        _chain_row(33000),
    ]
    focused = ns["_derive_scan_strikes"](rows, 24000.0, scan_range_profile="focused", focused_steps=1)
    wide = ns["_derive_scan_strikes"](rows, 24000.0, scan_range_profile="wide_guarded")
    all_strikes = ns["_derive_scan_strikes"](rows, 24000.0, scan_range_profile="all_strikes")

    assert focused == [22000.0, 24000.0, 26000.0]
    assert len(focused) < len(wide) < len(all_strikes)
    assert min(wide) >= 18000.0 and max(wide) <= 30000.0


def test_multi_expiry_profiles_include_deep_otm_when_enabled():
    ns = _load_namespace()
    scanner = _build_scanner(ns)

    focused = scanner.scan_all_expiries(
        min_mispricing_pct=0.0,
        min_liquidity=0,
        scan_range_profile="focused",
    )
    assert len(focused) == 2
    assert scanner.scan_diagnostics["filtered_by_moneyness"] == 6

    wide = scanner.scan_all_expiries(
        min_mispricing_pct=0.0,
        min_liquidity=0,
        scan_range_profile="wide_guarded",
    )
    assert len(wide) == 6
    assert any(r.get("moneyness_bucket") == "deep_otm" for r in wide)
    assert scanner.scan_diagnostics["filtered_by_moneyness"] == 2

    all_strikes = scanner.scan_all_expiries(
        min_mispricing_pct=0.0,
        min_liquidity=0,
        scan_range_profile="all_strikes",
    )
    assert len(all_strikes) == 8
    assert scanner.scan_diagnostics["filtered_by_moneyness"] == 0
    assert all(r.get("scan_profile") == "all_strikes" for r in all_strikes)
    assert all(r.get("filtered_reason") == "PASS" for r in all_strikes)


def test_wide_guardrails_filter_illiquid_wings_with_reason():
    ns = _load_namespace()
    scanner = _build_scanner(ns)

    def _spready_analyze(self, opt_data, strike, opt_type, expiry, dte, T, r, q, spot_used):
        spread = 9.0 if strike >= 30000 else 1.0
        return {
            "expiry": expiry,
            "dte": dte,
            "strike": strike,
            "spot_used": spot_used,
            "type": opt_type,
            "ltp": 10.0,
            "mid_price": 10.0,
            "spread_pct": spread,
            "theoretical_price": 9.0,
            "mispricing_pct": 4.0,
            "net_mispricing_pct": 3.0,
            "iv": 20.0,
            "volume": 1200,
            "oi": 15000,
            "liquidity_score": 55,
            "moneyness": "OTM",
            "signal": "BUY",
            "expected_edge": 100.0,
            "risk_adjusted_mispricing": 0.0,
        }

    scanner._analyze_option_enhanced = types.MethodType(_spready_analyze, scanner)
    results = scanner.scan_all_expiries(
        min_mispricing_pct=0.0,
        min_liquidity=0,
        scan_range_profile="wide_guarded",
        max_spread_pct=6.0,
    )

    assert len(results) == 4
    assert scanner.scan_diagnostics["filtered_by_wide_spread"] == 2
    assert any(r.get("filtered_reason") == "wide_spread" for r in scanner.filtered_out_rows)
