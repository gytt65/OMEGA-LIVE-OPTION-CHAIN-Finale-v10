import pandas as pd

from backtester import RealDataMarketGenerator


def _candles(
    closes,
    *,
    ts_col="datetime",
    oi_col="oi",
):
    ts = pd.date_range("2025-12-01", periods=len(closes), freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            ts_col: ts,
            "open": [float(c) - 1.0 for c in closes],
            "high": [float(c) + 1.0 for c in closes],
            "low": [float(c) - 2.0 for c in closes],
            "close": [float(c) for c in closes],
            "volume": [1000.0 for _ in closes],
            oi_col: [2500.0 for _ in closes],
        }
    )
    return df


class _FetchOnlyClient:
    def __init__(self):
        self.regular_calls = []
        self.expired_candle_calls = []
        self.contract_calls = []
        self.expiry_calls = 0

    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        self.regular_calls.append(instrument_key)
        if "VIX" in instrument_key:
            return _candles([14.0, 14.5, 15.0])
        return _candles([22000.0, 22050.0, 22100.0])

    def fetch_expired_expiries(self, instrument_key):
        self.expiry_calls += 1
        return ["2025-12-04"]

    def fetch_expired_option_contracts(self, instrument_key, expiry_date):
        self.contract_calls.append((instrument_key, expiry_date))
        return [
            {"instrument_key": "NSE_FO|OPT22000CE", "strike_price": 22000, "instrument_type": "CE"},
            {"instrument_key": "NSE_FO|OPT22000PE", "strike_price": 22000, "instrument_type": "PE"},
            {"instrument_key": "NSE_FO|OPT22100CE", "strike_price": 22100, "instrument_type": "CE"},
            {"instrument_key": "NSE_FO|OPT22100PE", "strike_price": 22100, "instrument_type": "PE"},
        ]

    def fetch_expired_historical_candles(self, expired_instrument_key, interval="day", to_date=None, from_date=None):
        self.expired_candle_calls.append(expired_instrument_key)
        if expired_instrument_key.endswith("22000PE"):
            return _candles([95.0, 90.0, 80.0])
        if expired_instrument_key.endswith("22000CE"):
            return _candles([105.0, 110.0, 120.0])
        if expired_instrument_key.endswith("22100PE"):
            return _candles([120.0, 115.0, 108.0])
        return _candles([85.0, 90.0, 98.0])


class _GetOnlyClient:
    def __init__(self):
        self.expired_calls = []

    def get_expiries(self, *, instrument_key):
        return ["2025-12-04"]

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        _ = page
        return [
            {"instrument_key": "NSE_FO|GOPT22000CE", "strike_price": "22000", "option_type": "CE"},
            {"instrument_key": "NSE_FO|GOPT22000PE", "strike_price": "22000", "option_type": "PE"},
            {"instrument_key": "NSE_FO|GOPT22100CE", "strike_price": "22100", "option_type": "CE"},
            {"instrument_key": "NSE_FO|GOPT22100PE", "strike_price": "22100", "option_type": "PE"},
        ]

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval, to_date, from_date):
        self.expired_calls.append(expired_instrument_key)
        if "VIX" in expired_instrument_key:
            return _candles([13.5, 14.0, 14.5], ts_col="timestamp", oi_col="open_interest")
        if expired_instrument_key.endswith("22000PE"):
            return _candles([92.0, 88.0, 85.0], ts_col="timestamp", oi_col="open_interest")
        if expired_instrument_key.endswith("22000CE"):
            return _candles([108.0, 112.0, 115.0], ts_col="timestamp", oi_col="open_interest")
        if expired_instrument_key.endswith("22100PE"):
            return _candles([122.0, 119.0, 110.0], ts_col="timestamp", oi_col="open_interest")
        if expired_instrument_key.endswith("22100CE"):
            return _candles([88.0, 92.0, 99.0], ts_col="timestamp", oi_col="open_interest")
        return _candles([21990.0, 22040.0, 22080.0], ts_col="timestamp", oi_col="open_interest")


class _DualClient(_FetchOnlyClient):
    def __init__(self):
        super().__init__()
        self.get_expired_calls = []

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval, to_date, from_date):
        self.get_expired_calls.append(expired_instrument_key)
        return self.fetch_expired_historical_candles(
            expired_instrument_key=expired_instrument_key,
            interval=interval,
            to_date=to_date,
            from_date=from_date,
        )


def test_generate_with_fetch_only_client_produces_snapshots():
    client = _FetchOnlyClient()
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-03")

    assert len(snapshots) > 0
    assert "NSE_INDEX|Nifty 50" in client.regular_calls
    assert "NSE_INDEX|India VIX" in client.regular_calls
    assert client.expiry_calls == 1
    assert all(not key.startswith("NSE_INDEX|") for key in client.expired_candle_calls)


def test_generate_with_get_only_client_and_timestamp_open_interest_columns():
    client = _GetOnlyClient()
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-03")

    assert len(snapshots) > 0
    first = snapshots[0]
    assert isinstance(first.spot, float)
    assert isinstance(first.india_vix, float)
    assert first.option_prices_ce or first.option_prices_pe


def test_regular_spot_vix_path_is_preferred_when_available():
    client = _DualClient()
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-03")

    assert len(snapshots) > 0
    assert "NSE_INDEX|Nifty 50" in client.regular_calls
    assert "NSE_INDEX|India VIX" in client.regular_calls
    assert all(not key.startswith("NSE_INDEX|") for key in client.get_expired_calls)
    assert any(key.startswith("NSE_FO|") for key in client.get_expired_calls)
