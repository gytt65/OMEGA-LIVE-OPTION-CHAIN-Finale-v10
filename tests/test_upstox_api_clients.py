import pandas as pd
import pytest

from upstox_api_clients import RetryConfig, UpstoxAPIClients, UpstoxAPIError


class _DummyResponse:
    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)
        self.headers = headers or {}

    def json(self):
        return self._payload


class _DummySession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(
            {"url": url, "params": params or {}, "headers": headers or {}, "timeout": timeout}
        )
        if not self._responses:
            raise RuntimeError("No dummy responses left")
        return self._responses.pop(0)


def test_get_option_contracts_returns_list():
    payload = {"status": "success", "data": [{"instrument_key": "NSE_FO|ABC", "expiry": "2026-03-31"}]}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    out = client.get_option_contracts("NSE_INDEX|Nifty 50")
    assert isinstance(out, list)
    assert out[0]["instrument_key"] == "NSE_FO|ABC"
    assert session.calls[0]["url"].endswith("/v2/option/contract")


def test_expired_instruments_read_only_token_error_is_classified():
    payload = {
        "status": "error",
        "errors": [
            {
                "errorCode": "UDAPI100067",
                "message": "The API you are trying to access is not permitted with a read only token.",
            }
        ],
    }
    session = _DummySession([_DummyResponse(401, payload)])
    client = UpstoxAPIClients(
        access_token="test-token",
        session=session,
        retry=RetryConfig(retries=0),
    )

    with pytest.raises(UpstoxAPIError) as err:
        client.get_expiries(instrument_key="NSE_INDEX|Nifty 50")

    assert getattr(err.value, "permission_denied", False) is True
    assert getattr(err.value, "error_code", None) == "UDAPI100067"
    assert getattr(err.value, "path", None) == "/v2/expired-instruments/expiries"


def test_expired_historical_candles_parse_to_dataframe():
    payload = {
        "status": "success",
        "data": {
            "candles": [
                ["2024-01-01T09:15:00+05:30", 100, 110, 95, 102, 1200, 3000],
                ["2024-01-02T09:15:00+05:30", 102, 111, 100, 109, 1400, 3200],
            ]
        },
    }
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    df = client.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|ABC24012520000CE",
        interval="day",
        to_date="2024-01-10",
        from_date="2024-01-01",
    )
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "open_interest",
    ]
    assert df["timestamp"].dt.tz is not None
    assert df["close"].iloc[-1] == 109


def test_quote_limits_and_interval_validation():
    session = _DummySession([])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    with pytest.raises(ValueError):
        client.get_full_market_quote(["K"] * 501)
    with pytest.raises(ValueError):
        client.get_option_greek(["K"] * 51)
    with pytest.raises(ValueError):
        client.get_market_quote_ohlc(["NSE_INDEX|Nifty 50"], interval="5m")


def test_expired_option_contracts_converts_date_format_and_raises_on_error():
    ok_payload = {"status": "success", "data": [{"instrument_key": "NSE_FO|X"}]}
    err_payload = {"status": "error", "message": "failed"}
    session = _DummySession([_DummyResponse(200, ok_payload), _DummyResponse(200, err_payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    out = client.get_expired_option_contracts(
        instrument_key="NSE_INDEX|Nifty 50",
        expiry_date="2024-01-25",
        page=1,
    )
    assert len(out) == 1
    assert session.calls[0]["params"]["expiry_date"] == "2024-01-25"

    with pytest.raises(UpstoxAPIError):
        client.get_option_contracts("NSE_INDEX|Nifty 50")


def test_expired_option_contracts_rejects_dd_mm_yyyy():
    """Docs specify YYYY-MM-DD only; DD-MM-YYYY must be rejected."""
    session = _DummySession([])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    with pytest.raises(ValueError):
        client.get_expired_option_contracts(
            instrument_key="NSE_INDEX|Nifty 50",
            expiry_date="25-01-2024",
        )
    # No API calls should have been made
    assert len(session.calls) == 0


def test_ohlc_uses_v3_endpoint():
    """OHLC endpoint must use /v3/market-quote/ohlc per V3 docs."""
    payload = {"status": "success", "data": {"NSE_INDEX:Nifty 50": {"last_price": 23500}}}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    client.get_market_quote_ohlc(["NSE_INDEX|Nifty 50"], interval="1d")
    assert "/v3/market-quote/ohlc" in session.calls[0]["url"]
    assert "/v2/" not in session.calls[0]["url"]


def test_expired_candle_intervals_match_docs():
    """Expired candle intervals must match API docs: 1m, 3m, 5m, 15m, 30m, day."""
    session = _DummySession([])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    # These should be accepted (validated before API call)
    for valid in ("1minute", "3minute", "5minute", "15minute", "30minute", "day"):
        assert valid in client.EXPIRED_CANDLE_INTERVALS

    # These must be rejected
    for invalid in ("week", "month", "hour", "1hour"):
        with pytest.raises(ValueError):
            client.get_expired_historical_candle_data(
                expired_instrument_key="NSE_FO|ABC24012520000CE",
                interval=invalid,
                to_date="2024-01-10",
                from_date="2024-01-01",
            )


def test_market_holidays_uses_v2_endpoint():
    payload = {"status": "success", "data": [{"date": "2026-03-10", "description": "Holiday"}]}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    out = client.get_market_holidays()
    assert isinstance(out, list)
    assert out and out[0]["date"] == "2026-03-10"
    assert session.calls[0]["url"].endswith("/v2/market/holidays")


def test_market_timings_uses_v2_endpoint_with_date_path():
    payload = {"status": "success", "data": {"date": "2026-03-04", "timings": [{"segment": "NSE_EQ"}]}}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    out = client.get_market_timings("2026-03-04")
    assert isinstance(out, dict)
    assert out.get("date") == "2026-03-04"
    assert session.calls[0]["url"].endswith("/v2/market/timings/2026-03-04")


def test_market_status_uses_v2_endpoint():
    payload = {"status": "success", "data": [{"exchange": "NSE", "status": "open"}]}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    out = client.get_market_status()
    assert isinstance(out, list)
    assert out and out[0]["status"] == "open"
    assert session.calls[0]["url"].endswith("/v2/market/status")


def test_market_data_feed_authorize_uses_v3_endpoint():
    payload = {"status": "success", "data": {"authorized_redirect_uri": "wss://stream.example/ws"}}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    out = client.get_market_data_feed_authorize()
    assert isinstance(out, dict)
    assert out.get("authorized_redirect_uri") == "wss://stream.example/ws"
    assert session.calls[0]["url"].endswith("/v3/feed/market-data-feed/authorize")


def test_market_data_feed_ws_url_extraction_variants():
    payloads = [
        {"status": "success", "data": {"authorized_redirect_uri": "wss://a.example/ws"}},
        {"status": "success", "data": {"redirect_uri": "wss://b.example/ws"}},
        {"status": "success", "data": {"auth": {"uri": "wss://c.example/ws"}}},
    ]

    for payload in payloads:
        session = _DummySession([_DummyResponse(200, payload)])
        client = UpstoxAPIClients(access_token="test-token", session=session)
        ws_url = client.get_market_data_feed_ws_url()
        assert ws_url.startswith("wss://")


def test_market_data_feed_ws_url_raises_when_missing():
    payload = {"status": "success", "data": {"token": "abc"}}
    session = _DummySession([_DummyResponse(200, payload)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    with pytest.raises(UpstoxAPIError):
        client.get_market_data_feed_ws_url()


def test_legacy_interval_mapping_for_v3_historical():
    session = _DummySession([])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    assert client._legacy_interval_to_v3("1minute") == ("minutes", 1)
    assert client._legacy_interval_to_v3("3minute") == ("minutes", 3)
    assert client._legacy_interval_to_v3("5minute") == ("minutes", 5)
    assert client._legacy_interval_to_v3("15minute") == ("minutes", 15)
    assert client._legacy_interval_to_v3("30minute") == ("minutes", 30)
    assert client._legacy_interval_to_v3("day") == ("days", 1)


def test_v3_historical_chunked_stitches_and_dedups():
    payload1 = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-01-01T09:15:00+05:30", 100, 110, 95, 101, 1000, 10],
                ["2026-01-02T09:15:00+05:30", 101, 111, 96, 102, 1100, 11],
            ]
        },
    }
    payload2 = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-01-02T09:15:00+05:30", 200, 210, 195, 202, 2000, 20],
                ["2026-01-03T09:15:00+05:30", 103, 113, 98, 104, 1200, 12],
            ]
        },
    }
    session = _DummySession([_DummyResponse(200, payload1), _DummyResponse(200, payload2)])
    client = UpstoxAPIClients(access_token="test-token", session=session)

    df = client.get_historical_candle_data_v3_chunked(
        instrument_key="NSE_INDEX|Nifty 50",
        interval="1minute",
        from_date="2026-01-01",
        to_date="2026-02-05",
    )

    assert len(df) == 3
    jan2 = pd.Timestamp("2026-01-02T03:45:00+00:00")
    assert float(df.loc[df["timestamp"] == jan2, "close"].iloc[0]) == 202.0
    assert all("/v3/historical-candle/" in call["url"] for call in session.calls)
    assert len(session.calls) == 2


def test_option_historical_candles_v3_fallback_to_v2():
    v2_payload = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-01-01T09:15:00+05:30", 100, 101, 99, 100.5, 1000, 50],
            ]
        },
    }
    session = _DummySession(
        [
            _DummyResponse(500, {"status": "error", "message": "v3 failed"}),
            _DummyResponse(200, v2_payload),
        ]
    )
    client = UpstoxAPIClients(
        access_token="test-token",
        session=session,
        retry=RetryConfig(retries=0),
    )

    df, source = client.get_option_historical_candles_v3_with_fallback(
        instrument_key="NSE_FO|64810|24-02-2026",
        interval="day",
        from_date="2026-01-01",
        to_date="2026-01-15",
    )

    assert source == "v2_fallback"
    assert not df.empty
    assert "/v3/historical-candle/" in session.calls[0]["url"]
    assert "/v2/expired-instruments/historical-candle/" in session.calls[1]["url"]


def test_option_historical_candles_transient_v3_error_still_reports_v3():
    v3_payload = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-01-01T09:15:00+05:30", 100, 101, 99, 100.5, 1000, 50],
            ]
        },
    }
    session = _DummySession(
        [
            _DummyResponse(500, {"status": "error", "message": "v3 failed"}),
            _DummyResponse(200, v3_payload),
        ]
    )
    client = UpstoxAPIClients(access_token="test-token", session=session)

    df, source = client.get_option_historical_candles_v3_with_fallback(
        instrument_key="NSE_FO|64810|24-02-2026",
        interval="day",
        from_date="2026-01-01",
        to_date="2026-01-15",
    )

    assert source == "v3"
    assert not df.empty
    assert len(session.calls) == 2
    assert all("/v3/historical-candle/" in call["url"] for call in session.calls)


def test_v3_historical_chunked_best_effort_keeps_successful_chunks():
    payload1 = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-01-01T09:15:00+05:30", 100, 110, 95, 101, 1000, 10],
                ["2026-01-31T09:15:00+05:30", 101, 111, 96, 102, 1100, 11],
            ]
        },
    }
    payload3 = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-03-05T09:15:00+05:30", 103, 113, 98, 104, 1200, 12],
            ]
        },
    }
    session = _DummySession(
        [
            _DummyResponse(200, payload1),
            _DummyResponse(500, {"status": "error", "message": "chunk failed"}),
            _DummyResponse(200, payload3),
        ]
    )
    client = UpstoxAPIClients(
        access_token="test-token",
        session=session,
        retry=RetryConfig(retries=0),
    )

    df, diag = client.get_historical_candle_data_v3_chunked_best_effort(
        instrument_key="NSE_INDEX|Nifty 50",
        interval="1minute",
        from_date="2026-01-01",
        to_date="2026-03-10",
    )

    assert len(df) == 3
    assert diag["total_chunks"] == 3
    assert diag["successful_chunks"] == 2
    assert diag["failed_chunks"] == 1
    assert "HTTP 500" in str(diag["last_error"])
