"""Tests API-first market-status fallback logic extracted from opmAI_app.py.

opmAI_app.py is a large Streamlit app with heavy runtime setup, so importing it
directly in tests is brittle. We extract and execute only the relevant helper
functions here.
"""

import ast
from datetime import datetime
from pathlib import Path

import pytz


def _load_market_status_namespace():
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    wanted_funcs = {
        "get_ist_now",
        "_local_market_status",
        "_get_upstox_meta_client",
        "_normalize_market_open_flag",
        "_iter_dict_nodes",
        "_status_tuple_from_upstox_payload",
        "_market_status_from_upstox_api",
        "get_market_status",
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
        "build_upstox_learning_client": None,
    }
    exec(code, ns)
    return ns


def test_market_status_uses_api_when_token_and_payload_available():
    ns = _load_market_status_namespace()

    class _Client:
        @staticmethod
        def get_market_status():
            return [{"exchange": "NSE", "status": "open"}]

    ns["st"].session_state = {"upstox_access_token": "token-1"}
    ns["build_upstox_learning_client"] = lambda access_token: _Client()
    ns["_local_market_status"] = lambda: ("LOCAL_FALLBACK", False)

    msg, is_open = ns["get_market_status"]()
    assert is_open is True
    assert "OPEN" in msg
    assert "LOCAL_FALLBACK" not in msg


def test_market_status_falls_back_when_api_errors():
    ns = _load_market_status_namespace()

    class _Client:
        @staticmethod
        def get_market_status():
            raise RuntimeError("boom")

    ns["st"].session_state = {"upstox_access_token": "token-2"}
    ns["build_upstox_learning_client"] = lambda access_token: _Client()
    ns["_local_market_status"] = lambda: ("LOCAL_FALLBACK", False)

    assert ns["get_market_status"]() == ("LOCAL_FALLBACK", False)


def test_market_status_falls_back_when_no_token():
    ns = _load_market_status_namespace()
    ns["st"].session_state = {}
    ns["build_upstox_learning_client"] = lambda access_token: (_ for _ in ()).throw(
        AssertionError("builder must not be called without token")
    )
    ns["_local_market_status"] = lambda: ("LOCAL_FALLBACK", False)

    assert ns["get_market_status"]() == ("LOCAL_FALLBACK", False)
