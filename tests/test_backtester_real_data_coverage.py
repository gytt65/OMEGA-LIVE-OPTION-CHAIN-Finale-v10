import pandas as pd

from backtester import RealDataMarketGenerator
from data_providers import DataProviderBase, MultiSourceDataProvider


def _candles_for_days(
    closes,
    days,
    *,
    ts_col="datetime",
    oi_col="oi",
):
    ts = [pd.Timestamp("2025-12-01", tz="UTC") + pd.Timedelta(days=int(d)) for d in days]
    return pd.DataFrame(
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


class _CoverageClient:
    def __init__(self, available_days):
        self.available_days = list(available_days)

    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        if "VIX" in instrument_key:
            return _candles_for_days([14.0, 14.3, 14.1, 14.5, 15.0], [0, 1, 2, 3, 4])
        return _candles_for_days([22000.0, 22050.0, 22100.0, 22120.0, 22140.0], [0, 1, 2, 3, 4])

    def fetch_expired_expiries(self, instrument_key):
        return ["2025-12-11"]

    def fetch_expired_option_contracts(self, instrument_key, expiry_date):
        return [
            {"instrument_key": "NSE_FO|OPT22000CE", "strike_price": 22000, "instrument_type": "CE"},
            {"instrument_key": "NSE_FO|OPT22000PE", "strike_price": 22000, "instrument_type": "PE"},
            {"instrument_key": "NSE_FO|OPT22100CE", "strike_price": 22100, "instrument_type": "CE"},
            {"instrument_key": "NSE_FO|OPT22100PE", "strike_price": 22100, "instrument_type": "PE"},
        ]

    def fetch_expired_historical_candles(self, expired_instrument_key, interval="day", to_date=None, from_date=None):
        # same day-availability profile for all contracts in this synthetic test client
        if "PE" in expired_instrument_key:
            closes = [90.0 + i for i in range(len(self.available_days))]
        else:
            closes = [100.0 + i for i in range(len(self.available_days))]
        return _candles_for_days(closes, self.available_days)


class _CoverageProvider(DataProviderBase):
    name = "coverage_provider"

    def __init__(self, available_days):
        self.available_days = list(available_days)

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        return [
            {"instrument_key": "NSE_FO|OPT22000CE", "strike_price": 22000, "instrument_type": "CE"},
            {"instrument_key": "NSE_FO|OPT22000PE", "strike_price": 22000, "instrument_type": "PE"},
            {"instrument_key": "NSE_FO|OPT22100CE", "strike_price": 22100, "instrument_type": "CE"},
            {"instrument_key": "NSE_FO|OPT22100PE", "strike_price": 22100, "instrument_type": "PE"},
        ]

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        if "PE" in expired_instrument_key:
            closes = [90.0 + i for i in range(len(self.available_days))]
        else:
            closes = [100.0 + i for i in range(len(self.available_days))]
        return _candles_for_days(closes, self.available_days)

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (unit, interval, to_date, from_date, kwargs)
        if "VIX" in instrument_key:
            return _candles_for_days([14.0, 14.3, 14.1, 14.5, 15.0], [0, 1, 2, 3, 4])
        return _candles_for_days([22000.0, 22050.0, 22100.0, 22120.0, 22140.0], [0, 1, 2, 3, 4])


def test_real_data_generator_truncates_tail_when_option_coverage_drops():
    # Spot/VIX for 5 days; option quotes only for first 3 days.
    client = _CoverageClient(available_days=[0, 1, 2])
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-05")
    report = gen.last_coverage_report

    assert len(snapshots) == 3
    assert report["requested_days"] == 5
    assert report["valid_days"] == 3
    assert report["dropped_days"] == 2
    assert abs(report["coverage_ratio"] - 0.6) < 1e-9
    assert report["executed_start"] == "2025-12-01"
    assert report["executed_end"] == "2025-12-03"
    assert report["status"] == "ok"
    assert report["aborted"] is False


def test_real_data_generator_reports_middle_gaps_and_keeps_valid_days():
    # Missing coverage on days 2 and 4 (non-contiguous valid set).
    client = _CoverageClient(available_days=[0, 2, 4])
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-05")
    report = gen.last_coverage_report

    assert len(snapshots) == 3
    assert report["requested_days"] == 5
    assert report["valid_days"] == 3
    assert report["first_drop_segment"] == "2025-12-02 → 2025-12-02"
    assert report["last_drop_segment"] == "2025-12-04 → 2025-12-04"


def test_real_data_generator_aborts_when_coverage_ratio_too_low():
    # Option quotes on 1/5 days => 0.20 ratio, should hard-stop.
    client = _CoverageClient(available_days=[0])
    gen = RealDataMarketGenerator(client)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-05")
    report = gen.last_coverage_report

    assert snapshots == []
    assert report["requested_days"] == 5
    assert report["valid_days"] == 1
    assert report["coverage_ratio"] < 0.35
    assert report["aborted"] is True
    assert report["status"] == "insufficient_coverage"


def test_coverage_report_includes_lookback_and_provider_diagnostics_with_multisource():
    provider = MultiSourceDataProvider([_CoverageProvider(available_days=[0, 1, 2])])
    gen = RealDataMarketGenerator(upstox_engine=None, data_provider=provider)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-05")
    report = gen.last_coverage_report

    assert len(snapshots) == 3
    assert report["option_fetch_lookback_days"] == 75
    assert report["option_window_log_mode"] == "single_run_line"
    assert isinstance(report.get("cross_source_retry_attempts"), int)
    assert isinstance(report.get("cross_source_retry_success"), int)
    assert isinstance(report.get("cross_source_retry_miss"), int)
    assert isinstance(report.get("provider_diagnostics"), dict)
    assert report["provider_diagnostics"].get("active_providers") == ["coverage_provider"]
    assert "method_stats" in report["provider_diagnostics"]


class _FallbackPrimaryProvider(DataProviderBase):
    name = "upstox"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        rows = []
        for strike in (22000, 22100):
            for option_type in ("CE", "PE"):
                rows.append(
                    {
                        "instrument_key": f"NSE_FO|UP|{strike}|{option_type}",
                        "strike_price": strike,
                        "instrument_type": option_type,
                        "expiry_date": "2025-12-11",
                    }
                )
        return rows

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        closes = [100.0, 101.0, 102.0] if expired_instrument_key.endswith("CE") else [90.0, 91.0, 92.0]
        return _candles_for_days(closes, [0, 2, 4])

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (unit, interval, to_date, from_date, kwargs)
        if "VIX" in instrument_key:
            return _candles_for_days([14.0, 14.3, 14.1, 14.5, 15.0], [0, 1, 2, 3, 4])
        return _candles_for_days([22000.0, 22050.0, 22100.0, 22120.0, 22140.0], [0, 1, 2, 3, 4])


class _FallbackAngelProvider(DataProviderBase):
    name = "angel_one"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        rows = []
        for strike in (22000, 22100):
            for option_type in ("CE", "PE"):
                rows.append(
                    {
                        "instrument_key": f"NSE_FO|ANGEL|{strike}|{option_type}",
                        "strike_price": strike,
                        "instrument_type": option_type,
                        "expiry_date": "2025-12-11",
                    }
                )
        return rows

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        closes = [110.0] if expired_instrument_key.endswith("CE") else [95.0]
        return _candles_for_days(closes, [1])

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _FallbackBhavProvider(DataProviderBase):
    name = "nse_bhavcopy"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        rows = []
        for strike in (22000, 22100):
            for option_type in ("CE", "PE"):
                rows.append(
                    {
                        "instrument_key": f"NSE_FO|BHAV|{strike}|{option_type}",
                        "strike_price": strike,
                        "instrument_type": option_type,
                        "expiry_date": "2025-12-11",
                    }
                )
        return rows

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        closes = [120.0] if expired_instrument_key.endswith("CE") else [97.0]
        return _candles_for_days(closes, [3])

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _MismatchPrimaryProvider(DataProviderBase):
    name = "upstox"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        rows = []
        for strike in (22000, 22100):
            for option_type in ("CE", "PE"):
                rows.append(
                    {
                        "instrument_key": f"NSE_FO|MUP|{strike}|{option_type}",
                        "strike_price": strike,
                        "instrument_type": option_type,
                        "expiry_date": "2025-12-11",
                    }
                )
        return rows

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        closes = [100.0, 101.0, 102.0] if expired_instrument_key.endswith("CE") else [90.0, 91.0, 92.0]
        return _candles_for_days(closes, [0, 1, 2])

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (unit, interval, to_date, from_date, kwargs)
        if "VIX" in instrument_key:
            return _candles_for_days([14.0, 14.3, 14.1], [0, 1, 2])
        return _candles_for_days([22000.0, 22050.0, 22100.0], [0, 1, 2])


class _MismatchAngelProvider(DataProviderBase):
    name = "angel_one"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        rows = []
        for strike in (22000, 22100):
            for option_type in ("CE", "PE"):
                rows.append(
                    {
                        "instrument_key": f"NSE_FO|MANGEL|{strike}|{option_type}",
                        "strike_price": strike,
                        "instrument_type": option_type,
                        "expiry_date": "2025-12-11",
                    }
                )
        return rows

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        closes = [105.0, 106.0, 107.0] if expired_instrument_key.endswith("CE") else [96.0, 97.0, 98.0]
        return _candles_for_days(closes, [0, 1, 2])

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


def test_coverage_report_tracks_upstox_primary_angel_fill_and_bhavcopy_fill():
    provider = MultiSourceDataProvider(
        [
            _FallbackPrimaryProvider(),
            _FallbackAngelProvider(),
            _FallbackBhavProvider(),
        ]
    )
    gen = RealDataMarketGenerator(upstox_engine=None, angel_api=None, data_provider=provider)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-05")
    report = gen.last_coverage_report

    assert len(snapshots) == 5
    assert report["primary_source"] == "upstox"
    assert report["fallback_fill_counts"]["angel_one"] == 1
    assert report["fallback_fill_counts"]["nse_bhavcopy"] == 1


def test_coverage_report_marks_overlap_mismatch_without_overriding_upstox():
    provider = MultiSourceDataProvider(
        [
            _MismatchPrimaryProvider(),
            _MismatchAngelProvider(),
        ]
    )
    gen = RealDataMarketGenerator(upstox_engine=None, angel_api=None, data_provider=provider)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-03")
    report = gen.last_coverage_report

    assert len(snapshots) == 3
    assert report["primary_source"] == "upstox"
    assert report["overlap_mismatch_count"] >= 1
