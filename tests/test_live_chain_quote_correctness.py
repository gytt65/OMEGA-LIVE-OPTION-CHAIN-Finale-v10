"""Live-chain quote correctness tests for source selection and NSE filtering."""

import ast
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytz
import re
import time


def _load_namespace():
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {
        "_safe_float",
        "_normalize_expiry_ymd",
        "_get_chain_rows",
        "_validate_chain_matches_expiry",
        "_extract_chain_spot",
        "_resolve_nse_option_chain_target",
        "_fetch_nse_option_chain",
        "_fetch_live_chain_data",
    }

    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)

    module = ast.Module(body=selected, type_ignores=[])
    code = compile(module, str(app_path), "exec")

    class _StreamlitStub:
        session_state = {}

    class _RequestsStub:
        @staticmethod
        def Session():
            raise RuntimeError("requests.Session should be mocked in test")

    ns = {
        "datetime": datetime,
        "pytz": pytz,
        "np": np,
        "pd": pd,
        "st": _StreamlitStub(),
        "re": re,
        "time": time,
        "Optional": Optional,
        "requests": _RequestsStub(),
        "UpstoxDataFetcher": None,
    }
    exec(code, ns)
    return ns


class _DummyResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _DummySession:
    def __init__(self, payload):
        self.payload = payload
        self.urls = []

    def get(self, url, headers=None, timeout=None, params=None):
        self.urls.append((url, params))
        if "api/option-chain-" in url:
            return _DummyResponse(200, self.payload)
        return _DummyResponse(200, {})


class _DummyRequests:
    def __init__(self, payload):
        self.payload = payload
        self.sessions = []

    def Session(self):
        sess = _DummySession(self.payload)
        self.sessions.append(sess)
        return sess


def test_resolve_nse_target_index_and_stock():
    ns = _load_namespace()
    fn = ns["_resolve_nse_option_chain_target"]

    assert fn("NSE_INDEX|Nifty 50") == ("indices", "NIFTY")
    assert fn("NSE_INDEX|Nifty Bank") == ("indices", "BANKNIFTY")
    assert fn("NSE_INDEX|NIFTY MID SELECT") == ("indices", "MIDCPNIFTY")
    assert fn("NSE_FO|RELIANCE") == ("equities", "RELIANCE")


def test_fetch_nse_option_chain_filters_selected_expiry_and_dedupes_strikes():
    ns = _load_namespace()
    payload = {
        "records": {
            "underlyingValue": 24123.5,
            "data": [
                {
                    "strikePrice": 24000,
                    "expiryDate": "27-Mar-2026",
                    "CE": {"lastPrice": 101, "openInterest": 1000, "totalTradedVolume": 100},
                    "PE": {"lastPrice": 99, "openInterest": 900, "totalTradedVolume": 80},
                },
                {
                    "strikePrice": 24000,
                    "expiryDate": "03-Apr-2026",
                    "CE": {"lastPrice": 501, "openInterest": 1000, "totalTradedVolume": 100},
                    "PE": {"lastPrice": 499, "openInterest": 900, "totalTradedVolume": 80},
                },
                {
                    "strikePrice": 24100,
                    "expiryDate": "27-Mar-2026",
                    "CE": {"lastPrice": 95, "openInterest": 1100, "totalTradedVolume": 130},
                    "PE": {"lastPrice": 106, "openInterest": 870, "totalTradedVolume": 70},
                },
            ]
        }
    }
    ns["requests"] = _DummyRequests(payload)
    out = ns["_fetch_nse_option_chain"](
        symbol="NIFTY",
        selected_expiry="2026-03-27",
        segment="indices",
        timeout=1.0,
    )

    assert out is not None
    assert out.get("status") == "success"
    rows = out.get("data", [])
    assert len(rows) == 2
    assert sorted(r["strike_price"] for r in rows) == [24000, 24100]
    assert all(r.get("expiry") == "2026-03-27" for r in rows)


def test_fetch_nse_option_chain_uses_equities_endpoint_for_stock_segment():
    ns = _load_namespace()
    payload = {"records": {"underlyingValue": 2500.0, "data": []}}
    req = _DummyRequests(payload)
    ns["requests"] = req
    _ = ns["_fetch_nse_option_chain"](
        symbol="RELIANCE",
        selected_expiry=None,
        segment="equities",
        timeout=1.0,
    )

    urls = [u for sess in req.sessions for (u, _p) in sess.urls]
    assert any("option-chain-equities" in u for u in urls)


def test_fetch_live_chain_builds_fetcher_on_demand_and_uses_spot_fallback():
    ns = _load_namespace()
    ctor_calls = []

    class _Fetcher:
        def __init__(self, token):
            ctor_calls.append(token)

        def get_option_chain(self, instrument_key, expiry_date):
            assert instrument_key == "NSE_INDEX|Nifty 50"
            assert expiry_date == "2026-03-27"
            return {
                "status": "success",
                "data": [
                    {
                        "strike_price": 24000,
                        "call_options": {
                            "market_data": {
                                "ltp": 100,
                                "bid_price": 99,
                                "ask_price": 101,
                                "oi": 1200,
                                "volume": 100,
                                "underlying_spot_price": 24200,
                            },
                            "option_greeks": {"iv": 0.2, "delta": 0.45},
                        },
                        "put_options": {
                            "market_data": {
                                "ltp": 90,
                                "bid_price": 89,
                                "ask_price": 91,
                                "oi": 1100,
                                "volume": 95,
                            },
                            "option_greeks": {"iv": 0.22, "delta": -0.45},
                        },
                    }
                ],
            }

    ns["UpstoxDataFetcher"] = _Fetcher
    ns["_fetch_nse_option_chain"] = lambda **_kwargs: None
    ns["st"].session_state = {
        "upstox_access_token": "tok-123",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "selected_expiry": "2026-03-27",
        "omega_auto_data": {},
        "_live_chain_last_fetch_ts": 0,
        "_live_chain_df": None,
        "_live_chain_spot": 0,
        "_live_chain_source": "",
        "_live_chain_last_error": "",
    }

    df, spot, source = ns["_fetch_live_chain_data"]()
    assert ctor_calls == ["tok-123"]
    assert source == "Upstox (Live)"
    assert isinstance(df, pd.DataFrame) and len(df) == 1
    assert spot == 24200


def test_fetch_live_chain_rejects_mismatched_omega_cache():
    ns = _load_namespace()

    class _Fetcher:
        def get_option_chain(self, instrument_key, expiry_date):
            return None

    ns["_fetch_nse_option_chain"] = lambda **_kwargs: None
    ns["st"].session_state = {
        "upstox_fetcher": _Fetcher(),
        "instrument_key": "NSE_INDEX|Nifty Bank",
        "selected_expiry": "2026-03-27",
        "omega_auto_data": {
            "instrument_key": "NSE_INDEX|Nifty 50",
            "expiry": "2026-04-03",
            "option_chain": [
                {
                    "strike_price": 24000,
                    "call_options": {"market_data": {"ltp": 100}},
                    "put_options": {"market_data": {"ltp": 90}},
                }
            ],
        },
        "_live_chain_last_fetch_ts": 0,
        "_live_chain_df": None,
        "_live_chain_spot": 0,
        "_live_chain_source": "",
        "_live_chain_last_error": "",
    }

    df, spot, source = ns["_fetch_live_chain_data"]()
    assert df is None
    assert spot == 0
    assert source == ""
    assert "Rejected OMEGA cache" in ns["st"].session_state.get("_live_chain_last_error", "")


def test_fetch_live_chain_rejects_omega_cache_when_metadata_missing():
    ns = _load_namespace()

    class _Fetcher:
        def get_option_chain(self, instrument_key, expiry_date):
            return None

    ns["_fetch_nse_option_chain"] = lambda **_kwargs: None
    ns["st"].session_state = {
        "upstox_fetcher": _Fetcher(),
        "instrument_key": "NSE_INDEX|Nifty Bank",
        "selected_expiry": "2026-03-27",
        "omega_auto_data": {
            "option_chain": [
                {
                    "strike_price": 52000,
                    "call_options": {"market_data": {"ltp": 200}},
                    "put_options": {"market_data": {"ltp": 180}},
                }
            ],
        },
        "_live_chain_last_fetch_ts": 0,
        "_live_chain_df": None,
        "_live_chain_spot": 0,
        "_live_chain_source": "",
        "_live_chain_last_error": "",
    }

    df, spot, source = ns["_fetch_live_chain_data"]()
    assert df is None
    assert spot == 0
    assert source == ""
    assert "Rejected OMEGA cache" in ns["st"].session_state.get("_live_chain_last_error", "")


def test_fetch_live_chain_uses_banknifty_target_for_nse_fallback():
    ns = _load_namespace()
    called = {}

    def _fake_nse(symbol=None, selected_expiry=None, segment=None, timeout=0):
        called["symbol"] = symbol
        called["selected_expiry"] = selected_expiry
        called["segment"] = segment
        return {
            "status": "success",
            "data": [
                {
                    "strike_price": 52000,
                    "underlying_spot_price": 52100,
                    "call_options": {"market_data": {"ltp": 200, "oi": 1000, "volume": 50}, "option_greeks": {"iv": 15}},
                    "put_options": {"market_data": {"ltp": 180, "oi": 900, "volume": 40}, "option_greeks": {"iv": 16}},
                }
            ],
        }

    ns["_fetch_nse_option_chain"] = _fake_nse
    ns["st"].session_state = {
        "upstox_access_token": "",
        "instrument_key": "NSE_INDEX|Nifty Bank",
        "selected_expiry": "2026-03-27",
        "omega_auto_data": {},
        "_live_chain_last_fetch_ts": 0,
        "_live_chain_df": None,
        "_live_chain_spot": 0,
        "_live_chain_source": "",
        "_live_chain_last_error": "",
    }

    df, spot, source = ns["_fetch_live_chain_data"]()
    assert called["symbol"] == "BANKNIFTY"
    assert called["segment"] == "indices"
    assert called["selected_expiry"] == "2026-03-27"
    assert isinstance(df, pd.DataFrame) and not df.empty
    assert spot == 52100
    assert source.startswith("NSE India")


def test_fetch_live_chain_skips_rate_limited_cache_when_selection_changes():
    ns = _load_namespace()
    called = {}

    def _fake_nse(symbol=None, selected_expiry=None, segment=None, timeout=0):
        called["symbol"] = symbol
        called["selected_expiry"] = selected_expiry
        called["segment"] = segment
        return {
            "status": "success",
            "data": [
                {
                    "strike_price": 52000,
                    "underlying_spot_price": 52110,
                    "call_options": {
                        "market_data": {"ltp": 210, "oi": 1000, "volume": 50},
                        "option_greeks": {"iv": 15},
                    },
                    "put_options": {
                        "market_data": {"ltp": 170, "oi": 900, "volume": 40},
                        "option_greeks": {"iv": 16},
                    },
                }
            ],
        }

    ns["_fetch_nse_option_chain"] = _fake_nse
    cached_df = pd.DataFrame([{"STRIKE": 24000, "Call LTP": 100, "Put LTP": 90}])
    ns["st"].session_state = {
        "upstox_access_token": "",
        "instrument_key": "NSE_INDEX|Nifty Bank",
        "selected_expiry": "2026-03-27",
        "omega_auto_data": {},
        "_live_chain_last_fetch_ts": time.time(),
        "_live_chain_df": cached_df,
        "_live_chain_spot": 24100,
        "_live_chain_source": "Upstox (Live)",
        "_live_chain_selected_instrument": "NSE_INDEX|Nifty 50",
        "_live_chain_selected_expiry": "2026-03-27",
        "_live_chain_last_error": "",
    }

    df, spot, source = ns["_fetch_live_chain_data"]()
    assert called["symbol"] == "BANKNIFTY"
    assert called["segment"] == "indices"
    assert isinstance(df, pd.DataFrame) and not df.empty
    assert int(df.iloc[0]["STRIKE"]) == 52000
    assert spot == 52110
    assert source.startswith("NSE India")
