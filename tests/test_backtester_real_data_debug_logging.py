import pandas as pd

from backtester import RealDataMarketGenerator


def _candles(closes):
    ts = pd.date_range("2025-12-01", periods=len(closes), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "datetime": ts,
            "open": [float(c) - 1.0 for c in closes],
            "high": [float(c) + 1.0 for c in closes],
            "low": [float(c) - 2.0 for c in closes],
            "close": [float(c) for c in closes],
            "volume": [1000.0 for _ in closes],
            "oi": [2500.0 for _ in closes],
        }
    )


class _DebugClient:
    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        _ = (unit, interval, to_date, from_date)
        if "VIX" in instrument_key:
            return _candles([14.0, 14.2, 14.1, 14.4, 14.6, 14.5, 14.7, 14.9, 15.0, 15.1])
        return _candles([22000, 22020, 22030, 22050, 22040, 22080, 22100, 22120, 22110, 22150])

    def fetch_expired_expiries(self, instrument_key):
        _ = instrument_key
        return ["2025-12-04", "2025-12-11"]

    def fetch_expired_option_contracts(self, instrument_key, expiry_date):
        _ = (instrument_key, expiry_date)
        return [
            {"instrument_key": f"NSE_FO|{expiry_date}|22000CE", "strike_price": 22000, "instrument_type": "CE"},
            {"instrument_key": f"NSE_FO|{expiry_date}|22000PE", "strike_price": 22000, "instrument_type": "PE"},
            {"instrument_key": f"NSE_FO|{expiry_date}|22100CE", "strike_price": 22100, "instrument_type": "CE"},
            {"instrument_key": f"NSE_FO|{expiry_date}|22100PE", "strike_price": 22100, "instrument_type": "PE"},
        ]

    def fetch_expired_historical_candles(self, expired_instrument_key, interval="day", to_date=None, from_date=None):
        _ = (expired_instrument_key, interval, to_date, from_date)
        if expired_instrument_key.endswith("PE"):
            return _candles([95.0, 93.0, 91.0, 90.0, 89.0, 88.0, 87.0, 86.0, 85.0, 84.0])
        return _candles([105.0, 107.0, 108.0, 110.0, 111.0, 112.0, 114.0, 115.0, 116.0, 118.0])


def test_option_fetch_window_policy_logs_once_per_run():
    client = _DebugClient()
    gen = RealDataMarketGenerator(client)
    logs = []

    snapshots = gen.generate(
        "NSE_INDEX|Nifty 50",
        "2025-12-01",
        "2025-12-10",
        debug_cb=logs.append,
    )

    assert snapshots
    assert sum("Option candle fetch policy:" in msg for msg in logs) == 1
    assert sum("Option candle fetch window for" in msg for msg in logs) == 0
    assert gen.last_coverage_report["option_window_log_mode"] == "single_run_line"
