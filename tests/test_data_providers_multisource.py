import datetime as dt

import pandas as pd

import data_providers as dp
from data_providers import CSVFileProvider, DataProviderBase, MultiSourceDataProvider, NSEBhavCopyProvider


def _candle_df(close=100.0):
    return pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2025-09-01")],
            "open": [close - 1.0],
            "high": [close + 1.0],
            "low": [close - 2.0],
            "close": [close],
            "volume": [1000.0],
            "oi": [2500.0],
        }
    )


def _nse_day_df(expiry_value: str, close: float = 100.0):
    return pd.DataFrame(
        {
            "INSTRUMENT": ["OPTIDX"],
            "SYMBOL": ["NIFTY"],
            "STRIKE_PR": [22000.0],
            "OPTION_TYP": ["CE"],
            "EXPIRY_DT": [expiry_value],
            "OPEN": [close - 1.0],
            "HIGH": [close + 1.0],
            "LOW": [close - 2.0],
            "CLOSE": [close],
            "CONTRACTS": [1000],
            "OPEN_INT": [5000],
        }
    )


class _ContractDiscoveryProvider(DataProviderBase):
    name = "contracts_only"

    def get_expiries(self, *, instrument_key: str):
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, page)
        return [
            {
                "instrument_key": "NSE_FO|TOKEN|X",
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


class _ExpiryAwareFallbackProvider(DataProviderBase):
    name = "expiry_aware"

    def __init__(self):
        self.calls = []

    def get_expiries(self, *, instrument_key: str):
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
        self.calls.append(
            {
                "key": expired_instrument_key,
                "interval": interval,
                "to_date": to_date,
                "from_date": from_date,
                "strike": _normalized_strike,
                "otype": _normalized_otype,
                "expiry": _normalized_expiry,
            }
        )
        if (
            expired_instrument_key == "NSE_FO|TOKEN|X"
            and float(_normalized_strike) == 22000.0
            and str(_normalized_otype).upper() == "CE"
            and str(_normalized_expiry) == "2025-09-09"
        ):
            return _candle_df(123.0)
        return None

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


def test_cross_provider_fallback_filters_by_expiry():
    provider = MultiSourceDataProvider([_ContractDiscoveryProvider(), _ExpiryAwareFallbackProvider()])
    contracts = provider.get_expired_option_contracts(
        instrument_key="NSE_INDEX|Nifty 50",
        expiry_date="2025-09-09",
    )
    assert contracts

    df = provider.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|TOKEN|X",
        interval="day",
        to_date="2025-09-09",
        from_date="2025-09-01",
    )
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert float(df["close"].iloc[-1]) == 123.0


def test_nse_provider_foreign_key_fallback_requires_expiry(tmp_path):
    class _StubNSEProvider(NSEBhavCopyProvider):
        def _load_bhavcopy_for_date(self, d):
            d = pd.Timestamp(d).date()
            date_key = d.strftime("%Y-%m-%d")
            df = pd.DataFrame(
                {
                    "INSTRUMENT": ["OPTIDX", "OPTIDX"],
                    "SYMBOL": ["NIFTY", "NIFTY"],
                    "STRIKE_PR": [22000.0, 22000.0],
                    "OPTION_TYP": ["CE", "CE"],
                    "EXPIRY_DT": ["09-Sep-2025", "16-Sep-2025"],
                    "OPEN": [99.0, 199.0],
                    "HIGH": [101.0, 201.0],
                    "LOW": [98.0, 198.0],
                    "CLOSE": [100.0, 200.0],
                    "CONTRACTS": [1000, 1000],
                    "OPEN_INT": [5000, 5000],
                }
            )
            self._day_cache[date_key] = df
            return df

    p = _StubNSEProvider(cache_dir=str(tmp_path))
    out_missing = p.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|FOREIGN",
        interval="day",
        to_date="2025-09-09",
        from_date="2025-09-09",
        _normalized_strike=22000,
        _normalized_otype="CE",
    )
    assert out_missing is None

    out_ok = p.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|FOREIGN",
        interval="day",
        to_date="2025-09-09",
        from_date="2025-09-09",
        _normalized_strike=22000,
        _normalized_otype="CE",
        _normalized_expiry="2025-09-09",
    )
    assert isinstance(out_ok, pd.DataFrame)
    assert not out_ok.empty
    assert float(out_ok["close"].iloc[-1]) == 100.0


def test_csv_provider_foreign_key_fallback_uses_expiry(tmp_path):
    csv_root = tmp_path / "csv_import"
    options_dir = csv_root / "options"
    options_dir.mkdir(parents=True)

    f1 = options_dir / "NIFTY_22000_CE_2025-09-09.csv"
    f2 = options_dir / "NIFTY_22000_CE_2025-09-16.csv"
    pd.DataFrame(
        {
            "date": ["2025-09-09"],
            "open": [100],
            "high": [110],
            "low": [90],
            "close": [111],
            "volume": [1000],
            "oi": [5000],
        }
    ).to_csv(f1, index=False)
    pd.DataFrame(
        {
            "date": ["2025-09-16"],
            "open": [200],
            "high": [210],
            "low": [190],
            "close": [222],
            "volume": [1000],
            "oi": [5000],
        }
    ).to_csv(f2, index=False)

    p = CSVFileProvider(csv_dir=str(csv_root))

    missing = p.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|FOREIGN",
        interval="day",
        to_date="2025-09-16",
        from_date="2025-09-01",
        _normalized_strike=22000,
        _normalized_otype="CE",
    )
    assert missing is None

    out = p.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|FOREIGN",
        interval="day",
        to_date="2025-09-16",
        from_date="2025-09-01",
        _normalized_strike=22000,
        _normalized_otype="CE",
        _normalized_expiry="2025-09-16",
    )
    assert isinstance(out, pd.DataFrame)
    assert not out.empty
    assert float(out["close"].iloc[-1]) == 222.0


def test_regime_aware_expiry_discovery_pre_sep2025_uses_thursday_anchor(monkeypatch, tmp_path):
    class _PreProvider(NSEBhavCopyProvider):
        def __init__(self, cache_dir: str):
            super().__init__(cache_dir=cache_dir)
            self.calls = []

        def _load_bhavcopy_for_date(self, d):
            d = pd.Timestamp(d).date()
            self.calls.append(d)
            self._day_cache[d.strftime("%Y-%m-%d")] = _nse_day_df("07-Aug-2025", 105.0)
            return self._day_cache[d.strftime("%Y-%m-%d")]

    monkeypatch.setattr(dp, "JUGAAD_AVAILABLE", True)
    p = _PreProvider(cache_dir=str(tmp_path))
    expiries = p.get_expiries_in_range("NSE_INDEX|Nifty 50", "2025-08-01", "2025-08-31")
    assert expiries
    assert p.calls
    assert all(d.weekday() == 3 for d in p.calls)  # Thursday


def test_regime_aware_expiry_discovery_post_sep2025_uses_tuesday_anchor(monkeypatch, tmp_path):
    class _PostProvider(NSEBhavCopyProvider):
        def __init__(self, cache_dir: str):
            super().__init__(cache_dir=cache_dir)
            self.calls = []

        def _load_bhavcopy_for_date(self, d):
            d = pd.Timestamp(d).date()
            self.calls.append(d)
            self._day_cache[d.strftime("%Y-%m-%d")] = _nse_day_df("09-Sep-2025", 106.0)
            return self._day_cache[d.strftime("%Y-%m-%d")]

    monkeypatch.setattr(dp, "JUGAAD_AVAILABLE", True)
    p = _PostProvider(cache_dir=str(tmp_path))
    expiries = p.get_expiries_in_range("NSE_INDEX|Nifty 50", "2025-09-01", "2025-09-30")
    assert expiries
    assert p.calls
    assert all(d.weekday() == 1 for d in p.calls)  # Tuesday


class _PriorityContractsProvider(DataProviderBase):
    name = "upstox"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, page)
        return [
            {
                "instrument_key": "NSE_FO|TOKEN|X",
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


class _PriorityBhavProvider(DataProviderBase):
    name = "nse_bhavcopy"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, page)
        return [
            {
                "instrument_key": "NSE_FO|TOKEN|X",
                "strike_price": 22000.0,
                "instrument_type": "CE",
                "expiry_date": expiry_date,
            }
        ]

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        return _candle_df(222.0)

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


class _PriorityAngelProvider(DataProviderBase):
    name = "angel_one"

    def get_expiries(self, *, instrument_key: str):
        _ = instrument_key
        return []

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page=None):
        _ = (instrument_key, page)
        return [
            {
                "instrument_key": "NSE_FO|TOKEN|X",
                "strike_price": 22000.0,
                "instrument_type": "CE",
                "expiry_date": expiry_date,
            }
        ]

    def get_expired_historical_candle_data(self, *, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        _ = (expired_instrument_key, interval, to_date, from_date)
        return _candle_df(123.0)

    def fetch_historical_candles(self, instrument_key: str, unit: str = "days", interval: str = "1", to_date: str = None, from_date: str = None, **kwargs):
        _ = (instrument_key, unit, interval, to_date, from_date, kwargs)
        return None


def test_multisource_provider_priority_prefers_angel_before_bhavcopy_for_missing_coverage():
    provider = MultiSourceDataProvider(
        [
            _PriorityContractsProvider(),
            _PriorityBhavProvider(),
            _PriorityAngelProvider(),
        ]
    )

    contracts = provider.get_expired_option_contracts(
        instrument_key="NSE_INDEX|Nifty 50",
        expiry_date="2025-09-09",
    )
    assert contracts

    df = provider.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|TOKEN|X",
        interval="day",
        to_date="2025-09-09",
        from_date="2025-09-01",
    )

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert float(df["close"].iloc[-1]) == 123.0
    summary = provider.get_source_summary()
    assert summary.get("angel_one", 0) >= 1
    assert summary.get("nse_bhavcopy", 0) == 0


def test_regime_aware_discovery_holiday_shift_backtracks(monkeypatch, tmp_path):
    class _HolidayProvider(NSEBhavCopyProvider):
        def __init__(self, cache_dir: str):
            super().__init__(cache_dir=cache_dir)
            self.calls = []

        def _load_bhavcopy_for_date(self, d):
            d = pd.Timestamp(d).date()
            self.calls.append(d)
            date_key = d.strftime("%Y-%m-%d")
            if d == dt.date(2025, 9, 2):
                self._day_cache[date_key] = None
                return None
            if d == dt.date(2025, 9, 1):
                self._day_cache[date_key] = _nse_day_df("02-Sep-2025", 107.0)
                return self._day_cache[date_key]
            self._day_cache[date_key] = None
            return None

    monkeypatch.setattr(dp, "JUGAAD_AVAILABLE", True)
    p = _HolidayProvider(cache_dir=str(tmp_path))
    expiries = p.get_expiries_in_range("NSE_INDEX|Nifty 50", "2025-09-01", "2025-09-03")
    assert p.calls[:2] == [dt.date(2025, 9, 2), dt.date(2025, 9, 1)]
    assert "2025-09-02" in expiries
