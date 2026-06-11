import pandas as pd

from backtester import RealDataMarketGenerator


def _candles(rows):
    return pd.DataFrame(rows)


class _WindowClient:
    def __init__(self):
        self.option_calls = []

    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        _ = (instrument_key, unit, interval, to_date, from_date)
        if "VIX" in instrument_key:
            return _candles(
                [
                    {"datetime": pd.Timestamp("2025-02-20", tz="UTC"), "open": 14.0, "high": 14.5, "low": 13.8, "close": 14.2, "volume": 1000.0, "oi": 0.0},
                    {"datetime": pd.Timestamp("2025-03-05", tz="UTC"), "open": 15.0, "high": 15.4, "low": 14.9, "close": 15.1, "volume": 1000.0, "oi": 0.0},
                ]
            )
        return _candles(
            [
                {"datetime": pd.Timestamp("2025-02-20", tz="UTC"), "open": 22000.0, "high": 22100.0, "low": 21900.0, "close": 22050.0, "volume": 1000.0, "oi": 0.0},
                {"datetime": pd.Timestamp("2025-03-05", tz="UTC"), "open": 22100.0, "high": 22200.0, "low": 22000.0, "close": 22120.0, "volume": 1000.0, "oi": 0.0},
            ]
        )

    def fetch_expired_expiries(self, instrument_key):
        _ = instrument_key
        return ["2025-02-27", "2025-03-27"]

    def fetch_expired_option_contracts(self, instrument_key, expiry_date):
        _ = instrument_key
        return [
            {"instrument_key": f"NSE_FO|{expiry_date}|22000CE", "strike_price": 22000, "instrument_type": "CE"},
            {"instrument_key": f"NSE_FO|{expiry_date}|22000PE", "strike_price": 22000, "instrument_type": "PE"},
            {"instrument_key": f"NSE_FO|{expiry_date}|22100CE", "strike_price": 22100, "instrument_type": "CE"},
            {"instrument_key": f"NSE_FO|{expiry_date}|22100PE", "strike_price": 22100, "instrument_type": "PE"},
        ]

    def fetch_expired_historical_candles(self, expired_instrument_key, interval="day", to_date=None, from_date=None):
        _ = interval
        self.option_calls.append(
            {
                "expired_instrument_key": expired_instrument_key,
                "to_date": to_date,
                "from_date": from_date,
            }
        )
        is_put = expired_instrument_key.endswith("PE")
        base = 90.0 if is_put else 100.0
        return _candles(
            [
                {"datetime": pd.Timestamp("2025-02-20", tz="UTC"), "open": base - 2.0, "high": base + 1.0, "low": base - 3.0, "close": base, "volume": 1000.0, "oi": 500.0},
                {"datetime": pd.Timestamp("2025-03-05", tz="UTC"), "open": base - 1.0, "high": base + 2.0, "low": base - 2.0, "close": base + 1.0, "volume": 1000.0, "oi": 550.0},
            ]
        )


def test_option_candle_fetch_uses_per_expiry_bounded_window():
    client = _WindowClient()
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-01-01", "2025-03-10")

    assert len(snapshots) == 2
    assert client.option_calls

    calls_feb = [c for c in client.option_calls if c["to_date"] == "2025-02-27"]
    calls_mar = [c for c in client.option_calls if c["to_date"] == "2025-03-27"]
    assert calls_feb
    assert calls_mar
    assert all(c["from_date"] == "2025-01-01" for c in calls_feb)
    assert all(c["from_date"] == "2025-01-11" for c in calls_mar)
    assert any(c["from_date"] != "2025-01-01" for c in calls_mar)
