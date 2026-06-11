import pandas as pd

from backtester import RealDataMarketGenerator


def _candles_for_dates(dates, base_price):
    ts = [pd.Timestamp(d, tz="UTC") for d in dates]
    return pd.DataFrame(
        {
            "datetime": ts,
            "open": [base_price - 1.0 for _ in ts],
            "high": [base_price + 1.0 for _ in ts],
            "low": [base_price - 2.0 for _ in ts],
            "close": [base_price for _ in ts],
            "volume": [1000.0 for _ in ts],
            "oi": [2500.0 for _ in ts],
        }
    )


class _SourceRetryProvider:
    def __init__(self):
        self.method_stats = {}

    def _record(self, method, provider, field):
        self.method_stats.setdefault(method, {}).setdefault(
            provider, {"attempts": 0, "success": 0, "empty_or_none": 0, "errors": 0}
        )
        self.method_stats[method][provider][field] += 1

    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        _ = (unit, interval, to_date, from_date)
        if "VIX" in instrument_key:
            return _candles_for_dates(["2025-12-01", "2025-12-02", "2025-12-03"], 14.5)
        return _candles_for_dates(["2025-12-01", "2025-12-02", "2025-12-03"], 22050.0)

    def get_expiries(self, *, instrument_key):
        _ = instrument_key
        return ["2025-12-04"]

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        _ = (instrument_key, page)
        return [
            {"instrument_key": "NSE_FO|UP|22000CE", "strike_price": 22000, "instrument_type": "CE", "expiry_date": expiry_date},
            {"instrument_key": "NSE_FO|UP|22000PE", "strike_price": 22000, "instrument_type": "PE", "expiry_date": expiry_date},
            {"instrument_key": "NSE_FO|UP|22100CE", "strike_price": 22100, "instrument_type": "CE", "expiry_date": expiry_date},
            {"instrument_key": "NSE_FO|UP|22100PE", "strike_price": 22100, "instrument_type": "PE", "expiry_date": expiry_date},
        ]

    def get_expired_option_contracts_all_sources(self, instrument_key, expiry_date):
        _ = instrument_key
        return {
            "upstox": [
                {"instrument_key": "NSE_FO|UP|22000CE", "strike_price": 22000, "instrument_type": "CE", "expiry_date": expiry_date},
                {"instrument_key": "NSE_FO|UP|22000PE", "strike_price": 22000, "instrument_type": "PE", "expiry_date": expiry_date},
                {"instrument_key": "NSE_FO|UP|22100CE", "strike_price": 22100, "instrument_type": "CE", "expiry_date": expiry_date},
                {"instrument_key": "NSE_FO|UP|22100PE", "strike_price": 22100, "instrument_type": "PE", "expiry_date": expiry_date},
            ],
            "nse_bhavcopy": [
                {"instrument_key": "NSE_BHAV|NIFTY|22000|CE|2025-12-04", "strike_price": 22000, "instrument_type": "CE", "expiry_date": expiry_date},
                {"instrument_key": "NSE_BHAV|NIFTY|22000|PE|2025-12-04", "strike_price": 22000, "instrument_type": "PE", "expiry_date": expiry_date},
                {"instrument_key": "NSE_BHAV|NIFTY|22100|CE|2025-12-04", "strike_price": 22100, "instrument_type": "CE", "expiry_date": expiry_date},
                {"instrument_key": "NSE_BHAV|NIFTY|22100|PE|2025-12-04", "strike_price": 22100, "instrument_type": "PE", "expiry_date": expiry_date},
            ],
        }

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval="day", to_date=None, from_date=None):
        _ = (interval, to_date, from_date)
        self._record("get_expired_historical_candle_data", "upstox", "attempts")
        # Primary source has candles outside requested days -> forces per-day source retry.
        if expired_instrument_key.startswith("NSE_FO|UP|"):
            self._record("get_expired_historical_candle_data", "upstox", "success")
            return _candles_for_dates(["2025-12-31"], 100.0)
        self._record("get_expired_historical_candle_data", "upstox", "empty_or_none")
        return None

    def get_expired_historical_candle_data_for_source(
        self,
        source_name,
        *,
        expired_instrument_key,
        interval,
        to_date,
        from_date,
        normalized_meta=None,
    ):
        _ = (interval, to_date, from_date, normalized_meta)
        self._record("get_expired_historical_candle_data_source_retry", source_name, "attempts")
        if source_name == "nse_bhavcopy" and expired_instrument_key.startswith("NSE_BHAV|"):
            self._record("get_expired_historical_candle_data_source_retry", source_name, "success")
            base = 90.0 if "|PE|" in expired_instrument_key else 110.0
            return _candles_for_dates(["2025-12-01", "2025-12-02", "2025-12-03"], base)
        self._record("get_expired_historical_candle_data_source_retry", source_name, "empty_or_none")
        return None

    def get_source_summary(self):
        return {"upstox": 1, "nse_bhavcopy": 1}

    def get_diagnostics_summary(self):
        return {"active_providers": ["upstox", "nse_bhavcopy"], "source_summary": self.get_source_summary(), "method_stats": self.method_stats}


def test_source_retry_recovers_quotes_when_primary_has_no_day_rows():
    provider = _SourceRetryProvider()
    gen = RealDataMarketGenerator(upstox_engine=None, data_provider=provider)

    snapshots = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-03")
    report = gen.last_coverage_report

    assert snapshots
    assert report["cross_source_retry_attempts"] > 0
    assert report["cross_source_retry_success"] > 0
    assert report["valid_days"] == 3
