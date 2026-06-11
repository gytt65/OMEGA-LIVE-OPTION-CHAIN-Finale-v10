import ast
from pathlib import Path
from types import SimpleNamespace


APP_PATH = Path(__file__).resolve().parents[1] / "opmAI_app.py"
APP_SOURCE = APP_PATH.read_text(encoding="utf-8")
APP_TREE = ast.parse(APP_SOURCE)


def _load_symbols(*names):
    wanted = set(names)
    namespace = {}
    for node in APP_TREE.body:
        node_name = getattr(node, "name", None)
        if node_name not in wanted:
            continue
        source = ast.get_source_segment(APP_SOURCE, node)
        exec(source, namespace)
    missing = wanted.difference(namespace)
    assert not missing, f"Missing symbols in opmAI_app.py: {sorted(missing)}"
    return namespace


def test_normalize_angel_connection_error_detects_rate_limit():
    ns = _load_symbols("_normalize_angel_connection_error")
    normalize = ns["_normalize_angel_connection_error"]

    info = normalize(
        "Couldn't parse the JSON response received from the server: "
        "b'Access denied because of exceeding access rate'"
    )

    assert info["rate_limited"] is True
    assert info["retry_after_seconds"] > 0
    assert "rate limit" in info["message"].lower()
    assert "json response" not in info["message"].lower()


def test_connect_all_does_not_repeat_forced_session_login_after_core_failure():
    ns = _load_symbols("AngelOneAPIManager")

    session_calls = []

    class DummySharedSession:
        @classmethod
        def get(cls):
            return cls

        @classmethod
        def connect(cls, force=False):
            session_calls.append(force)
            return False, "session retry should not happen"

    ns["_SharedSmartSession"] = DummySharedSession
    ns["ANGEL_ONE_CONFIG"] = {}

    manager_cls = ns["AngelOneAPIManager"]
    manager = manager_cls.__new__(manager_cls)
    manager.core = SimpleNamespace(connect=lambda: (False, "Rate limit hit"))
    manager.historical = SimpleNamespace()
    manager.market_feed = SimpleNamespace()
    manager.trading = SimpleNamespace()
    manager.publisher = SimpleNamespace()
    manager.status = {
        "historical": False,
        "market_feed": False,
        "trading": False,
        "publisher": False,
    }

    results = manager.connect_all()

    assert session_calls == []
    assert results["core"] == {"success": False, "message": "Rate limit hit"}
    assert results["historical"]["success"] is False
    assert results["trading"]["success"] is False
    assert results["market_feed"]["success"] is False


def test_auto_reconnect_throttles_after_rate_limit_failure():
    ns = _load_symbols(
        "_normalize_angel_connection_error",
        "_sync_angel_session_state",
        "_try_auto_reconnect",
    )

    class FakeTime:
        def __init__(self):
            self.now = 1_000.0

        def time(self):
            return self.now

    fake_time = FakeTime()
    configure_calls = []
    connect_calls = []

    class FakeAngelAPI:
        def __init__(self):
            self.core = SimpleNamespace(is_connected=False)
            self.historical = object()

        def configure(self, **kwargs):
            configure_calls.append(kwargs)

        def connect_all(self):
            connect_calls.append("connect_all")
            return {
                "core": {
                    "success": False,
                    "message": (
                        "Couldn't parse the JSON response received from the server: "
                        "b'Access denied because of exceeding access rate'"
                    ),
                },
                "historical": {
                    "success": False,
                    "message": (
                        "Couldn't parse the JSON response received from the server: "
                        "b'Access denied because of exceeding access rate'"
                    ),
                },
                "trading": {
                    "success": False,
                    "message": (
                        "Couldn't parse the JSON response received from the server: "
                        "b'Access denied because of exceeding access rate'"
                    ),
                },
                "market_feed": {
                    "success": False,
                    "message": (
                        "Couldn't parse the JSON response received from the server: "
                        "b'Access denied because of exceeding access rate'"
                    ),
                },
            }

        def get_status(self):
            return {}

    fake_st = SimpleNamespace(
        session_state={
            "_ao_client_id": "C123",
            "_ao_password": "pw",
            "_ao_totp_secret": "totp",
            "_ao_hist_key": "hist",
        }
    )

    ns["time"] = fake_time
    ns["st"] = fake_st
    ns["warnings"] = SimpleNamespace(warn=lambda *_args, **_kwargs: None)
    ns["angel_api"] = FakeAngelAPI()
    ns["shared_session"] = SimpleNamespace(is_connected=False)
    ns["ANGEL_ONE_CONFIG"] = {}

    try_auto_reconnect = ns["_try_auto_reconnect"]

    try_auto_reconnect()
    first_retry_at = fake_st.session_state.get("_ao_auto_retry_not_before")

    assert len(configure_calls) == 1
    assert len(connect_calls) == 1
    assert first_retry_at is not None
    assert first_retry_at > fake_time.time()

    try_auto_reconnect()

    assert len(configure_calls) == 1
    assert len(connect_calls) == 1
