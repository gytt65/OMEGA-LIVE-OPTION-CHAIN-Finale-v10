from datetime import date

import pandas as pd

import data_providers as dp
from data_providers import NseIndiaApiProvider


class _StubNSEClient:
    def __init__(self, download_folder=None):
        self.download_folder = download_folder

    def fetch_historical_index_data(self, index, from_date, to_date):
        _ = (index, from_date, to_date)
        return [
            {
                "TIMESTAMP": "2025-12-01",
                "OPEN": 22000,
                "HIGH": 22100,
                "LOW": 21900,
                "CLOSE": 22050,
                "CONTRACTS": 1000,
            },
            {
                "TIMESTAMP": "2025-12-02",
                "OPEN": 22050,
                "HIGH": 22150,
                "LOW": 22000,
                "CLOSE": 22100,
                "CONTRACTS": 1200,
            },
        ]

    def fetch_historical_vix_data(self, from_date, to_date):
        _ = (from_date, to_date)
        return [
            {
                "TIMESTAMP": "2025-12-01",
                "OPEN": 14.2,
                "HIGH": 15.0,
                "LOW": 14.0,
                "CLOSE": 14.7,
                "CONTRACTS": 0,
            }
        ]

    def fetch_historical_fno_data(
        self,
        symbol,
        from_date,
        to_date,
        instrument,
        option_type=None,
        expiry=None,
        strike_price=None,
    ):
        _ = (symbol, from_date, to_date, instrument)
        expiry_val = expiry or date(2025, 12, 4)
        expiry_str = expiry_val.strftime("%Y-%m-%d") if hasattr(expiry_val, "strftime") else str(expiry_val)
        if strike_price is not None:
            otype = option_type or "CE"
            return [
                {
                    "TIMESTAMP": "2025-12-01",
                    "EXPIRY_DT": expiry_str,
                    "STRIKE_PR": float(strike_price),
                    "OPTION_TYP": otype,
                    "OPEN": 100.0,
                    "HIGH": 110.0,
                    "LOW": 95.0,
                    "CLOSE": 108.0,
                    "CONTRACTS": 500,
                    "OPEN_INT": 2500,
                },
                {
                    "TIMESTAMP": "2025-12-02",
                    "EXPIRY_DT": expiry_str,
                    "STRIKE_PR": float(strike_price),
                    "OPTION_TYP": otype,
                    "OPEN": 108.0,
                    "HIGH": 112.0,
                    "LOW": 101.0,
                    "CLOSE": 109.0,
                    "CONTRACTS": 520,
                    "OPEN_INT": 2550,
                },
            ]
        otype = option_type or "CE"
        return [
            {
                "TIMESTAMP": "2025-12-01",
                "EXPIRY_DT": expiry_str,
                "STRIKE_PR": 22000.0,
                "OPTION_TYP": otype,
                "OPEN": 100.0,
                "HIGH": 110.0,
                "LOW": 95.0,
                "CLOSE": 108.0,
                "CONTRACTS": 500,
                "OPEN_INT": 2500,
            },
            {
                "TIMESTAMP": "2025-12-01",
                "EXPIRY_DT": expiry_str,
                "STRIKE_PR": 22100.0,
                "OPTION_TYP": otype,
                "OPEN": 90.0,
                "HIGH": 98.0,
                "LOW": 88.0,
                "CLOSE": 95.0,
                "CONTRACTS": 450,
                "OPEN_INT": 2400,
            },
        ]


def test_nseindia_provider_spot_and_vix(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "NSEINDIAAPI_AVAILABLE", True)
    monkeypatch.setattr(dp, "NSEIndiaClient", _StubNSEClient)

    p = NseIndiaApiProvider(cache_dir=str(tmp_path))
    assert p.is_available()

    spot = p.fetch_historical_candles(
        "NSE_INDEX|Nifty 50",
        to_date="2025-12-02",
        from_date="2025-12-01",
    )
    vix = p.fetch_historical_candles(
        "NSE_INDEX|India VIX",
        to_date="2025-12-02",
        from_date="2025-12-01",
    )

    assert isinstance(spot, pd.DataFrame) and not spot.empty
    assert isinstance(vix, pd.DataFrame) and not vix.empty
    assert list(spot.columns) == ["datetime", "open", "high", "low", "close", "volume", "oi"]
    assert float(vix["close"].iloc[-1]) == 14.7


def test_nseindia_provider_expiry_contracts_and_candles(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "NSEINDIAAPI_AVAILABLE", True)
    monkeypatch.setattr(dp, "NSEIndiaClient", _StubNSEClient)

    p = NseIndiaApiProvider(cache_dir=str(tmp_path))

    expiries = p.get_expiries_in_range("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-10")
    assert "2025-12-04" in expiries

    contracts = p.get_expired_option_contracts(
        instrument_key="NSE_INDEX|Nifty 50",
        expiry_date="2025-12-04",
    )
    assert len(contracts) >= 2

    candles = p.get_expired_historical_candle_data(
        expired_instrument_key="NSEAPI|NIFTY|22000|CE|2025-12-04",
        interval="day",
        to_date="2025-12-02",
        from_date="2025-12-01",
    )
    assert isinstance(candles, pd.DataFrame)
    assert not candles.empty
    assert float(candles["close"].iloc[-1]) == 109.0

    foreign = p.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|FOREIGN",
        interval="day",
        to_date="2025-12-02",
        from_date="2025-12-01",
        _normalized_strike=22000,
        _normalized_otype="CE",
        _normalized_expiry="2025-12-04",
    )
    assert isinstance(foreign, pd.DataFrame)
    assert not foreign.empty
