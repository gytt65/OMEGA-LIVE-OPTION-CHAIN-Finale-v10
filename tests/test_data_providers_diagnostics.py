import pandas as pd

from data_providers import DataProviderBase, MultiSourceDataProvider


class _EmptyProvider(DataProviderBase):
    name = "empty"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        return []

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        return None

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _ErrorProvider(DataProviderBase):
    name = "error"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        raise RuntimeError("boom")

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        return []

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        return None

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _SuccessProvider(DataProviderBase):
    name = "success"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        return []

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        return None

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _ContractsProvider(DataProviderBase):
    name = "contracts"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return ["2025-12-11"]

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, page)
        return [
            {
                "instrument_key": "NSE_FO|K1",
                "strike_price": 22000.0,
                "instrument_type": "CE",
                "expiry_date": expiry_date,
            }
        ]

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        return None

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _FallbackCandleProvider(DataProviderBase):
    name = "fallback"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        return []

    def get_expired_historical_candle_data(
        self,
        *,
        expired_instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
        _normalized_strike=None,
        _normalized_otype=None,
        _normalized_expiry=None,
    ):
        _ = (expired_instrument_key, interval, to_date, from_date)
        if (
            _normalized_strike is not None
            and _normalized_otype == "CE"
            and _normalized_expiry == "2025-12-11"
        ):
            return pd.DataFrame(
                {
                    "datetime": [pd.Timestamp("2025-12-10")],
                    "open": [1.0],
                    "high": [1.2],
                    "low": [0.9],
                    "close": [1.1],
                    "volume": [100.0],
                    "oi": [50.0],
                }
            )
        return None

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _SourceRetryCandleProvider(DataProviderBase):
    name = "source_retry"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, expiry_date, page)
        return []

    def get_expired_historical_candle_data(
        self,
        *,
        expired_instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
        _normalized_strike=None,
        _normalized_otype=None,
        _normalized_expiry=None,
    ):
        _ = (
            expired_instrument_key,
            interval,
            to_date,
            from_date,
            _normalized_strike,
            _normalized_otype,
            _normalized_expiry,
        )
        return pd.DataFrame(
            {
                "datetime": [pd.Timestamp("2025-12-10")],
                "open": [1.0],
                "high": [1.2],
                "low": [0.9],
                "close": [1.1],
                "volume": [100.0],
                "oi": [50.0],
            }
        )

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


def test_try_providers_tracks_attempt_success_empty_and_errors():
    provider = MultiSourceDataProvider([_EmptyProvider(), _ErrorProvider(), _SuccessProvider()])
    expiries = provider.get_expiries(instrument_key="NSE_INDEX|Nifty 50")
    assert expiries == ["2025-12-11"]

    diag = provider.get_diagnostics_summary()
    stats = diag["method_stats"]["get_expiries"]
    assert stats["empty"]["attempts"] == 1
    assert stats["empty"]["empty_or_none"] == 1
    assert stats["error"]["attempts"] == 1
    assert stats["error"]["errors"] == 1
    assert stats["success"]["attempts"] == 1
    assert stats["success"]["success"] == 1


def test_fallback_method_stats_are_recorded():
    provider = MultiSourceDataProvider([_ContractsProvider(), _FallbackCandleProvider()])
    contracts = provider.get_expired_option_contracts(
        instrument_key="NSE_INDEX|Nifty 50",
        expiry_date="2025-12-11",
    )
    assert contracts

    candles = provider.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|K1",
        interval="day",
        to_date="2025-12-11",
        from_date="2025-12-01",
    )
    assert isinstance(candles, pd.DataFrame)
    assert not candles.empty

    diag = provider.get_diagnostics_summary()
    method_stats = diag["method_stats"]
    assert "get_expired_historical_candle_data" in method_stats
    assert "get_expired_historical_candle_data_fallback" in method_stats
    fb_stats = method_stats["get_expired_historical_candle_data_fallback"]["fallback"]
    assert fb_stats["attempts"] >= 1
    assert fb_stats["success"] >= 1


def test_source_retry_method_stats_are_recorded():
    provider = MultiSourceDataProvider([_SourceRetryCandleProvider()])
    candles = provider.get_expired_historical_candle_data_for_source(
        source_name="source_retry",
        expired_instrument_key="NSE_BHAV|NIFTY|22000|CE|2025-12-11",
        interval="day",
        to_date="2025-12-11",
        from_date="2025-12-01",
        normalized_meta={"strike_price": 22000, "instrument_type": "CE", "expiry_date": "2025-12-11"},
    )
    assert isinstance(candles, pd.DataFrame)
    assert not candles.empty

    diag = provider.get_diagnostics_summary()
    method_stats = diag["method_stats"]
    assert "get_expired_historical_candle_data_source_retry" in method_stats
    sr = method_stats["get_expired_historical_candle_data_source_retry"]["source_retry"]
    assert sr["attempts"] == 1
    assert sr["success"] == 1
