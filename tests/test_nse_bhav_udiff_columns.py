import pandas as pd

from data_providers import NSEBhavCopyProvider


class _UDiFFProvider(NSEBhavCopyProvider):
    def _load_bhavcopy_for_date(self, dt):
        d = pd.Timestamp(dt).date()
        date_key = d.strftime("%Y-%m-%d")
        df = pd.DataFrame(
            [
                {
                    "FinInstrmTp": "OPTIDX",
                    "TckrSymb": "NIFTY",
                    "StrkPric": 22000,
                    "OptnTp": "CE",
                    "XpryDt": "2025-09-09",
                    "OpnPric": 100,
                    "HghPric": 110,
                    "LwPric": 95,
                    "ClsPric": 108,
                    "TtlTradgVol": 1200,
                    "OpnIntrst": 5000,
                },
                {
                    "FinInstrmTp": "OPTIDX",
                    "TckrSymb": "NIFTY",
                    "StrkPric": 22000,
                    "OptnTp": "PE",
                    "XpryDt": "2025-09-09",
                    "OpnPric": 90,
                    "HghPric": 96,
                    "LwPric": 85,
                    "ClsPric": 88,
                    "TtlTradgVol": 1000,
                    "OpnIntrst": 4800,
                },
                {
                    "FinInstrmTp": "OPTIDX",
                    "TckrSymb": "BANKNIFTY",
                    "StrkPric": 52000,
                    "OptnTp": "CE",
                    "XpryDt": "2025-09-09",
                    "OpnPric": 200,
                    "HghPric": 220,
                    "LwPric": 180,
                    "ClsPric": 210,
                    "TtlTradgVol": 900,
                    "OpnIntrst": 3000,
                },
            ]
        )
        self._day_cache[date_key] = df
        return df


def test_udiff_columns_are_supported_for_contract_discovery(tmp_path):
    p = _UDiFFProvider(cache_dir=str(tmp_path))
    contracts = p.get_expired_option_contracts(
        instrument_key="NSE_INDEX|Nifty 50",
        expiry_date="2025-09-09",
    )

    assert len(contracts) == 2
    keys = {c["instrument_key"] for c in contracts}
    assert "NSE_BHAV|NIFTY|22000.0|CE|2025-09-09" in keys
    assert "NSE_BHAV|NIFTY|22000.0|PE|2025-09-09" in keys


def test_udiff_columns_are_supported_for_candle_stitching(tmp_path):
    p = _UDiFFProvider(cache_dir=str(tmp_path))
    df = p.get_expired_historical_candle_data(
        expired_instrument_key="NSE_BHAV|NIFTY|22000|CE|2025-09-09",
        interval="day",
        to_date="2025-09-09",
        from_date="2025-09-09",
    )

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert float(df["close"].iloc[-1]) == 108.0
    assert int(df["oi"].iloc[-1]) == 5000
