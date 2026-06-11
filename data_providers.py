"""
data_providers.py -- Multi-Source Historical Data Providers for Backtesting
===========================================================================

Provides a unified adapter that tries multiple data sources in priority order
to maximize coverage for historical backtests. Each provider conforms to the
same interface consumed by RealDataMarketGenerator.

All external libraries are optional imports (graceful degradation).

Sources supported:
    1. Upstox API (v2/v3) -- existing, wraps UpstoxV3Engine
    2. NSE Bhav Copy via jugaad-data -- FREE, daily EOD, 15+ years
    3. Dhan API (dhanhq) -- Rs 499/mo, 5yr intraday, expired options with OI
    4. CSV/Kaggle import -- offline datasets from disk
"""

from __future__ import annotations

import logging
import os
import re
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, date as _date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Optional dependency flags ──────────────────────────────────────────────
try:
    from jugaad_data.nse import bhavcopy_fo_save
    JUGAAD_AVAILABLE = True
except ImportError:
    JUGAAD_AVAILABLE = False

try:
    from dhanhq import dhanhq as DhanHQ
    DHAN_AVAILABLE = True
except ImportError:
    DHAN_AVAILABLE = False

try:
    from nse import NSE as NSEIndiaClient
    NSEINDIAAPI_AVAILABLE = True
except ImportError:
    NSEINDIAAPI_AVAILABLE = False
    NSEIndiaClient = None


# ═══════════════════════════════════════════════════════════════════════════
#  Abstract Base
# ═══════════════════════════════════════════════════════════════════════════

class DataProviderBase(ABC):
    """
    Abstract protocol for a historical data provider.
    Every provider must implement these 4 methods with the same signatures
    that RealDataMarketGenerator._call_first_available() dispatches to.
    """

    name: str = "base"

    @abstractmethod
    def get_expiries(self, *, instrument_key: str) -> List[str]:
        """Return list of expiry date strings (YYYY-MM-DD)."""
        ...

    @abstractmethod
    def get_expired_option_contracts(
        self, *, instrument_key: str, expiry_date: str, page: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Return list of contract dicts with keys:
        instrument_key, strike_price, instrument_type, expiry_date."""
        ...

    @abstractmethod
    def get_expired_historical_candle_data(
        self, *, expired_instrument_key: str, interval: str,
        to_date: str, from_date: str
    ) -> Optional[pd.DataFrame]:
        """Return DataFrame[datetime, open, high, low, close, volume, oi]."""
        ...

    @abstractmethod
    def fetch_historical_candles(
        self, instrument_key: str, unit: str = 'days', interval: str = '1',
        to_date: str = None, from_date: str = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Return spot/index candle DataFrame[datetime, open, high, low, close, volume, oi]."""
        ...

    def is_available(self) -> bool:
        """Check whether this provider's dependencies are installed and configured."""
        return True


# ═══════════════════════════════════════════════════════════════════════════
#  1. Upstox Provider  (wraps existing UpstoxV3Engine)
# ═══════════════════════════════════════════════════════════════════════════

class UpstoxProvider(DataProviderBase):
    """Thin wrapper around UpstoxV3Engine / UpstoxAPIClients."""
    name = "upstox"

    def __init__(self, engine):
        self._engine = engine

    def is_available(self) -> bool:
        return self._engine is not None

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        for method_name in ['get_expiries', 'fetch_expired_expiries']:
            fn = getattr(self._engine, method_name, None)
            if callable(fn):
                try:
                    result = fn(instrument_key=instrument_key)
                    if result:
                        return result
                except Exception:
                    continue
        return []

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        for method_name in ['get_expired_option_contracts', 'fetch_expired_option_contracts']:
            fn = getattr(self._engine, method_name, None)
            if callable(fn):
                try:
                    result = fn(instrument_key=instrument_key, expiry_date=expiry_date)
                    if result:
                        return result
                except TypeError:
                    continue
                except Exception:
                    continue
        return []

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval,
                                            to_date, from_date):
        for method_name in ['get_expired_historical_candle_data', 'fetch_expired_historical_candles']:
            fn = getattr(self._engine, method_name, None)
            if callable(fn):
                try:
                    result = fn(expired_instrument_key=expired_instrument_key,
                                interval=interval, to_date=to_date, from_date=from_date)
                    if result is not None and (not isinstance(result, pd.DataFrame) or not result.empty):
                        return result
                except TypeError:
                    continue
                except Exception:
                    continue
        return None

    def fetch_historical_candles(self, instrument_key, unit='days', interval='1',
                                  to_date=None, from_date=None, **kwargs):
        fn = getattr(self._engine, 'fetch_historical_candles', None)
        if callable(fn):
            try:
                return fn(instrument_key=instrument_key, unit=unit, interval=interval,
                          to_date=to_date, from_date=from_date)
            except Exception:
                return None
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  2. NseIndiaApi Provider  (nse package)
# ═══════════════════════════════════════════════════════════════════════════

class NseIndiaApiProvider(DataProviderBase):
    """
    Uses the `nse` (NseIndiaApi) package for historical index/FnO data.
    Best used as a secondary source after broker APIs.
    """
    name = "nseindia_api"

    INDEX_MAP = {
        'NSE_INDEX|Nifty 50': 'NIFTY 50',
        'NSE_INDEX|Nifty Bank': 'NIFTY BANK',
    }
    FNO_MAP = {
        'NSE_INDEX|Nifty 50': 'NIFTY',
        'NSE_INDEX|Nifty Bank': 'BANKNIFTY',
    }

    DATE_COLS = ['TIMESTAMP', 'timestamp', 'Date', 'date', 'FH_TIMESTAMP', 'HistoricalDate', 'EOD_TIMESTAMP']
    EXPIRY_COLS = ['EXPIRY_DT', 'expiry_date', 'ExpiryDate', 'XpryDt', 'EXPIRY', 'FH_EXPIRY_DT', 'expiry']
    STRIKE_COLS = ['STRIKE_PR', 'strike_price', 'StrkPric', 'STRIKE', 'strike', 'strikePrice']
    OTYPE_COLS = ['OPTION_TYP', 'option_type', 'OptnTp', 'OPTION_TYPE', 'optionType']
    OPEN_COLS = ['OPEN', 'open', 'Open', 'OpnPric', 'FH_OPENING_PRICE']
    HIGH_COLS = ['HIGH', 'high', 'High', 'HghPric', 'FH_TRADE_HIGH_PRICE']
    LOW_COLS = ['LOW', 'low', 'Low', 'LwPric', 'FH_TRADE_LOW_PRICE']
    CLOSE_COLS = ['CLOSE', 'close', 'Close', 'ClsPric', 'FH_CLOSING_PRICE']
    VOLUME_COLS = ['CONTRACTS', 'contracts', 'Volume', 'volume', 'TtlTradgVol', 'TradQty', 'FH_TRADED_QTY']
    OI_COLS = ['OPEN_INT', 'open_interest', 'OI', 'oi', 'OpnIntrst', 'FH_OPEN_INT']

    def __init__(self, cache_dir: str = "omega_data/nseindia_cache"):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None
        if NSEINDIAAPI_AVAILABLE:
            try:
                self._client = NSEIndiaClient(download_folder=str(self._cache_dir))
            except TypeError:
                # Backward compatibility for older constructor signatures
                try:
                    self._client = NSEIndiaClient()
                except Exception:
                    self._client = None
            except Exception:
                self._client = None

    def is_available(self) -> bool:
        return self._client is not None

    @staticmethod
    def _normalize_date_ymd(value: Any) -> Optional[str]:
        try:
            parsed = pd.to_datetime(str(value).strip(), errors='coerce')
            if pd.isna(parsed):
                return None
            return parsed.strftime('%Y-%m-%d')
        except Exception:
            return None

    @staticmethod
    def _normalize_option_type(value: Any) -> Optional[str]:
        raw = str(value or '').strip().upper()
        if raw in {'CE', 'CALL', 'C'}:
            return 'CE'
        if raw in {'PE', 'PUT', 'P'}:
            return 'PE'
        return None

    @staticmethod
    def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        return None

    @staticmethod
    def _safe_num(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    def _to_dataframe(self, rows: Any) -> pd.DataFrame:
        if rows is None:
            return pd.DataFrame()
        if isinstance(rows, pd.DataFrame):
            return rows.copy()
        if isinstance(rows, list):
            return pd.DataFrame(rows)
        if isinstance(rows, dict):
            # Some APIs return {"data": [...]} style.
            payload = rows.get('data')
            if isinstance(payload, list):
                return pd.DataFrame(payload)
            return pd.DataFrame([rows])
        return pd.DataFrame()

    def _normalize_ohlc_df(
        self,
        df: pd.DataFrame,
        *,
        date_candidates: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi'])
        date_col = self._find_column(df, date_candidates or self.DATE_COLS)
        open_col = self._find_column(df, self.OPEN_COLS)
        high_col = self._find_column(df, self.HIGH_COLS)
        low_col = self._find_column(df, self.LOW_COLS)
        close_col = self._find_column(df, self.CLOSE_COLS)
        volume_col = self._find_column(df, self.VOLUME_COLS)
        oi_col = self._find_column(df, self.OI_COLS)

        if date_col is None or close_col is None:
            return pd.DataFrame(columns=['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi'])

        out = pd.DataFrame()
        out['datetime'] = pd.to_datetime(df[date_col], errors='coerce')
        out['open'] = pd.to_numeric(df[open_col], errors='coerce') if open_col else pd.to_numeric(df[close_col], errors='coerce')
        out['high'] = pd.to_numeric(df[high_col], errors='coerce') if high_col else pd.to_numeric(df[close_col], errors='coerce')
        out['low'] = pd.to_numeric(df[low_col], errors='coerce') if low_col else pd.to_numeric(df[close_col], errors='coerce')
        out['close'] = pd.to_numeric(df[close_col], errors='coerce')
        out['volume'] = pd.to_numeric(df[volume_col], errors='coerce') if volume_col else 0.0
        out['oi'] = pd.to_numeric(df[oi_col], errors='coerce') if oi_col else 0.0

        out = out.dropna(subset=['datetime', 'close'])
        if out.empty:
            return pd.DataFrame(columns=['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi'])
        for col in ['open', 'high', 'low', 'close', 'volume', 'oi']:
            out[col] = out[col].fillna(0.0)
        return out.sort_values('datetime').reset_index(drop=True)

    def _fetch_fno_rows(
        self,
        *,
        symbol: str,
        from_date: _date,
        to_date: _date,
        option_type: Optional[str] = None,
        expiry_date: Optional[_date] = None,
        strike_price: Optional[float] = None,
    ):
        if not self.is_available():
            return []
        fn = getattr(self._client, 'fetch_historical_fno_data', None)
        if not callable(fn):
            return []
        kwargs: Dict[str, Any] = {
            'symbol': symbol,
            'from_date': from_date,
            'to_date': to_date,
            'instrument': 'OPTIDX',
        }
        if option_type is not None:
            kwargs['option_type'] = option_type
        if expiry_date is not None:
            kwargs['expiry'] = expiry_date
        if strike_price is not None:
            kwargs['strike_price'] = strike_price
        try:
            rows = fn(**kwargs)
            return rows or []
        except Exception:
            return []

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        # Use range-aware route for robust discovery.
        _ = instrument_key
        return []

    def get_expiries_in_range(self, instrument_key: str, start_date: str, end_date: str) -> List[str]:
        if not self.is_available():
            return []
        symbol = self.FNO_MAP.get(instrument_key, 'NIFTY')
        try:
            from_dt = datetime.strptime(str(start_date)[:10], '%Y-%m-%d').date()
            to_dt = datetime.strptime(str(end_date)[:10], '%Y-%m-%d').date()
        except Exception:
            return []

        expiries = set()
        for otype in ('CE', 'PE'):
            rows = self._fetch_fno_rows(
                symbol=symbol,
                from_date=from_dt,
                to_date=to_dt,
                option_type=otype,
            )
            df = self._to_dataframe(rows)
            if df.empty:
                continue
            exp_col = self._find_column(df, self.EXPIRY_COLS)
            if exp_col is None:
                continue
            for val in df[exp_col].dropna().tolist():
                ymd = self._normalize_date_ymd(val)
                if ymd:
                    expiries.add(ymd)
        return sorted(expiries)

    def get_expired_option_contracts(self, *, instrument_key: str, expiry_date: str, page: Optional[int] = None) -> List[Dict[str, Any]]:
        _ = page
        if not self.is_available():
            return []
        symbol = self.FNO_MAP.get(instrument_key, 'NIFTY')
        expiry_ymd = self._normalize_date_ymd(expiry_date)
        if not expiry_ymd:
            return []
        try:
            exp_dt = datetime.strptime(expiry_ymd, '%Y-%m-%d').date()
        except Exception:
            return []
        from_dt = exp_dt - timedelta(days=7)

        contracts: List[Dict[str, Any]] = []
        seen = set()
        for otype in ('CE', 'PE'):
            rows = self._fetch_fno_rows(
                symbol=symbol,
                from_date=from_dt,
                to_date=exp_dt,
                option_type=otype,
                expiry_date=exp_dt,
            )
            df = self._to_dataframe(rows)
            if df.empty:
                continue
            strike_col = self._find_column(df, self.STRIKE_COLS)
            otype_col = self._find_column(df, self.OTYPE_COLS)
            exp_col = self._find_column(df, self.EXPIRY_COLS)
            if strike_col is None:
                continue
            for _, row in df.iterrows():
                strike = self._safe_num(row.get(strike_col), default=np.nan)
                if np.isnan(strike):
                    continue
                row_type = self._normalize_option_type(
                    row.get(otype_col) if otype_col else otype
                )
                if row_type is None:
                    continue
                row_expiry = self._normalize_date_ymd(row.get(exp_col) if exp_col else expiry_ymd)
                if row_expiry != expiry_ymd:
                    continue
                k = (strike, row_type)
                if k in seen:
                    continue
                seen.add(k)
                contracts.append({
                    'instrument_key': f"NSEAPI|{symbol}|{strike}|{row_type}|{expiry_ymd}",
                    'strike_price': float(strike),
                    'instrument_type': row_type,
                    'expiry_date': expiry_ymd,
                })
        return contracts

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
    ) -> Optional[pd.DataFrame]:
        _ = interval  # NseIndiaApi historical fetch here is effectively daily.
        if not self.is_available():
            return None
        parts = str(expired_instrument_key).split('|')
        symbol = 'NIFTY'
        strike = None
        otype = None
        expiry_ymd = None
        if len(parts) >= 5 and parts[0] == 'NSEAPI':
            symbol = parts[1]
            strike = self._safe_num(parts[2], default=np.nan)
            otype = self._normalize_option_type(parts[3])
            expiry_ymd = self._normalize_date_ymd(parts[4])
        else:
            strike = self._safe_num(_normalized_strike, default=np.nan)
            otype = self._normalize_option_type(_normalized_otype)
            expiry_ymd = self._normalize_date_ymd(_normalized_expiry)
        if np.isnan(strike) or otype is None or expiry_ymd is None:
            return None
        try:
            from_dt = datetime.strptime(str(from_date)[:10], '%Y-%m-%d').date()
            to_dt = datetime.strptime(str(to_date)[:10], '%Y-%m-%d').date()
            expiry_dt = datetime.strptime(expiry_ymd, '%Y-%m-%d').date()
        except Exception:
            return None

        rows = self._fetch_fno_rows(
            symbol=symbol,
            from_date=from_dt,
            to_date=to_dt,
            option_type=otype,
            expiry_date=expiry_dt,
            strike_price=float(strike),
        )
        df = self._normalize_ohlc_df(self._to_dataframe(rows))
        if df.empty:
            return None

        # Enforce expiry-safe rows when expiry column exists.
        raw_df = self._to_dataframe(rows)
        exp_col = self._find_column(raw_df, self.EXPIRY_COLS) if not raw_df.empty else None
        if exp_col is not None and not raw_df.empty:
            expiry_series = pd.to_datetime(raw_df[exp_col], errors='coerce').dt.strftime('%Y-%m-%d')
            mask = (expiry_series == expiry_ymd)
            raw_df = raw_df.loc[mask]
            filtered = self._normalize_ohlc_df(raw_df)
            if not filtered.empty:
                return filtered
        return df

    def fetch_historical_candles(
        self,
        instrument_key: str,
        unit: str = 'days',
        interval: str = '1',
        to_date: str = None,
        from_date: str = None,
        **kwargs
    ) -> Optional[pd.DataFrame]:
        _ = (unit, interval, kwargs)
        if not self.is_available():
            return None
        if to_date is None or from_date is None:
            return None
        try:
            from_dt = datetime.strptime(str(from_date)[:10], '%Y-%m-%d').date()
            to_dt = datetime.strptime(str(to_date)[:10], '%Y-%m-%d').date()
        except Exception:
            return None

        if instrument_key == 'NSE_INDEX|India VIX':
            fn = getattr(self._client, 'fetch_historical_vix_data', None)
            if not callable(fn):
                return None
            try:
                rows = fn(from_date=from_dt, to_date=to_dt)
            except Exception:
                return None
            df = self._normalize_ohlc_df(self._to_dataframe(rows))
            return df if not df.empty else None

        index_name = self.INDEX_MAP.get(instrument_key)
        if not index_name:
            return None
        fn = getattr(self._client, 'fetch_historical_index_data', None)
        if not callable(fn):
            return None
        try:
            rows = fn(index=index_name, from_date=from_dt, to_date=to_dt)
        except Exception:
            return None
        df = self._normalize_ohlc_df(self._to_dataframe(rows))
        return df if not df.empty else None


# ═══════════════════════════════════════════════════════════════════════════
#  3. NSE Bhav Copy Provider  (jugaad-data)
# ═══════════════════════════════════════════════════════════════════════════

class NSEBhavCopyProvider(DataProviderBase):
    """
    Uses jugaad-data to download NSE F&O Bhav Copy CSV files.
    Provides daily EOD data for all listed option contracts.

    Coverage: 15+ years of history, FREE, authoritative NSE source.
    Limitation: Daily granularity only (no intraday).
    """
    name = "nse_bhavcopy"
    INSTRUMENT_COLS = ['INSTRUMENT', 'instrument', 'Instrument', 'FinInstrmTp', 'FinInstrmType']
    SYMBOL_COLS = ['SYMBOL', 'symbol', 'Symbol', 'TckrSymb', 'Underlying', 'Undrlyg']
    STRIKE_COLS = ['STRIKE_PR', 'strike_price', 'StrkPric', 'STRIKE']
    OPTION_TYPE_COLS = ['OPTION_TYP', 'option_type', 'OptnTp', 'OPTION_TYPE']
    EXPIRY_COLS = ['EXPIRY_DT', 'expiry_date', 'ExpiryDate', 'XpryDt', 'EXPIRY', 'FinInstrmActlXpryDt']
    OPEN_COLS = ['OPEN', 'open', 'Open', 'OpnPric']
    HIGH_COLS = ['HIGH', 'high', 'High', 'HghPric']
    LOW_COLS = ['LOW', 'low', 'Low', 'LwPric']
    CLOSE_COLS = ['CLOSE', 'close', 'Close', 'ClsPric']
    VOLUME_COLS = ['CONTRACTS', 'contracts', 'Volume', 'volume', 'TtlTradgVol', 'TradQty']
    OI_COLS = ['OPEN_INT', 'open_interest', 'OI', 'oi', 'OpnIntrst']

    # Maximum number of full DataFrames to keep in memory at once.
    # Each UDiFF file expands to ~20 MB in RAM; 150 entries ≈ 3 GB.
    _DAY_CACHE_MAXSIZE = 150

    def __init__(self, cache_dir: str = "omega_data/bhavcopy_cache"):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        # In-memory caches — use OrderedDict for LRU eviction
        from collections import OrderedDict
        self._day_cache: "OrderedDict[str, Optional[pd.DataFrame]]" = OrderedDict()
        self._contract_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._failed_dates: set = set()  # Dates that already failed (avoid retries)
        self._failed_attempts: Dict[str, int] = {}
        # Persistent accumulator of all expiry dates seen — never evicted so
        # _discover_expiries_from_cache works even after LRU eviction.
        self._expiry_set: set = set()

    def is_available(self) -> bool:
        # jugaad is only needed for downloading new files; local cache is
        # always usable.  Return True so the validator does not skip us.
        return True

    # ── Internal helpers ───────────────────────────────────────────────

    def _load_bhavcopy_for_date(self, dt) -> Optional[pd.DataFrame]:
        """Download and cache the F&O bhav copy for a single date."""
        if isinstance(dt, datetime):
            dt_date = dt.date()
        elif isinstance(dt, _date):
            dt_date = dt
        else:
            dt_date = datetime.strptime(str(dt), '%Y-%m-%d').date()

        date_str = dt_date.strftime('%Y-%m-%d')
        if date_str in self._day_cache:
            return self._day_cache[date_str]
        if date_str in self._failed_dates:
            return None

        # Build glob patterns once — locale-independent via calendar.month_abbr
        import calendar as _cal
        _mon = _cal.month_abbr[dt_date.month]   # 'Jan', 'Jun', etc.
        patterns = [
            f"fo{dt_date.strftime('%d')}{_mon}{dt_date.strftime('%Y')}bhav*",  # fo25Jun2024bhav.csv
            f"fo{dt_date.strftime('%d%m%Y')}bhav*",                            # numeric fallback
            f"*{dt_date.strftime('%d%m%Y')}*bhav*",
            f"*{dt_date.strftime('%d-%m-%Y')}*",
            # Post-2024 UDiFF naming: BhavCopy_NSE_FO_0_0_0_YYYYMMDD_*.csv
            f"BhavCopy*{dt_date.strftime('%Y%m%d')}*",
        ]

        def _find_local() -> List[Path]:
            for pat in patterns:
                found = sorted(self._cache_dir.glob(pat))
                if found:
                    return found
            return []

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                # ── 1. Check local cache first (avoids unnecessary network call) ──
                files = _find_local()

                # ── 2. Only fetch from network if nothing cached locally ──
                if not files:
                    bhavcopy_fo_save(dt_date, str(self._cache_dir))
                    files = _find_local()

                if not files:
                    raise FileNotFoundError(f"No bhavcopy file matched date {date_str}")

                df = pd.read_csv(files[0])
                df.columns = [c.strip() for c in df.columns]

                # ── LRU eviction: keep memory bounded ──────────────────
                if date_str in self._day_cache:
                    self._day_cache.move_to_end(date_str)
                else:
                    self._day_cache[date_str] = df
                    while len(self._day_cache) > self._DAY_CACHE_MAXSIZE:
                        self._day_cache.popitem(last=False)
                self._day_cache[date_str] = df

                # ── Accumulate expiry dates (persistent, never evicted) ─
                nifty = self._filter_nifty_options(df)
                exp_col = self._find_column(nifty, self.EXPIRY_COLS)
                if exp_col is not None:
                    for val in nifty[exp_col].dropna().unique():
                        parsed = self._normalize_expiry_value(val)
                        if parsed:
                            self._expiry_set.add(parsed)

                self._failed_attempts.pop(date_str, None)
                return df
            except Exception as e:
                logger.debug(f"NSE BhavCopy fetch failed for {date_str} (attempt {attempt + 1}): {e}")
                if attempt < max_retries:
                    time.sleep(0.1 * (attempt + 1))
                    continue
                self._failed_attempts[date_str] = self._failed_attempts.get(date_str, 0) + 1
                self._failed_dates.add(date_str)
                self._day_cache[date_str] = None
                return None

    def _filter_nifty_options(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter bhav copy DataFrame to NIFTY index options only."""
        if df is None or df.empty:
            return pd.DataFrame()

        inst_col = self._find_column(df, self.INSTRUMENT_COLS)
        sym_col = self._find_column(df, self.SYMBOL_COLS)
        if inst_col is None or sym_col is None:
            return pd.DataFrame()

        inst_vals = df[inst_col].astype(str).str.strip().str.upper()
        sym_vals = df[sym_col].astype(str).str.strip().str.upper()

        # Accept only NIFTY index options, explicitly exclude other Nifty derivatives.
        # Old bhavcopy format uses 'OPTIDX'; post-Jul-2024 UDiFF format uses 'IDO'.
        valid_nifty = sym_vals.isin({'NIFTY', 'NIFTY 50', 'NIFTY50'})
        excluded = sym_vals.str.contains('BANKNIFTY|FINNIFTY|MIDCPNIFTY|NIFTYBANK', regex=True, na=False)
        mask = (inst_vals.isin({'OPTIDX', 'IDO'})) & valid_nifty & (~excluded)
        return df.loc[mask].copy()

    @staticmethod
    def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def _get_column(self, df: pd.DataFrame, candidates: List[str], default=None):
        """Find the first matching column name from candidates."""
        col = self._find_column(df, candidates)
        if col is not None:
            return df[col]
        return default

    @staticmethod
    def _normalize_expiry_value(value: Any) -> Optional[str]:
        try:
            parsed = pd.to_datetime(str(value).strip(), errors='coerce')
            if pd.isna(parsed):
                return None
            return parsed.strftime('%Y-%m-%d')
        except Exception:
            return None

    @staticmethod
    def _normalize_option_type(value: Any) -> Optional[str]:
        raw = str(value or '').strip().upper()
        if raw in {'CE', 'CALL', 'C'}:
            return 'CE'
        if raw in {'PE', 'PUT', 'P'}:
            return 'PE'
        return None

    @staticmethod
    def _iter_weekly_anchors(start_dt: datetime, end_dt: datetime, weekday: int) -> List[datetime]:
        if start_dt > end_dt:
            return []
        delta = (weekday - start_dt.weekday()) % 7
        first = start_dt + timedelta(days=delta)
        out: List[datetime] = []
        cur = first
        while cur <= end_dt:
            out.append(cur)
            cur += timedelta(days=7)
        return out

    # ── Provider interface ─────────────────────────────────────────────

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        # BhavCopy doesn't have a listing endpoint, but we can discover expiries
        # from cached bhav copies. Return whatever we've seen so far.
        # For full discovery, use get_expiries_in_range() instead.
        return self._discover_expiries_from_cache()

    def _discover_expiries_from_cache(self) -> List[str]:
        """Return all NIFTY expiry dates seen across loaded bhav copies.

        Uses the lightweight _expiry_set accumulator (populated on every file
        load) so this method is O(1) even after LRU eviction of DataFrames.
        Falls back to scanning _day_cache if _expiry_set is empty (cold start).
        """
        if self._expiry_set:
            return sorted(self._expiry_set)

        # Cold-start fallback: scan whatever is still in the LRU cache
        expiries: set = set()
        for date_str, df in self._day_cache.items():
            if df is None:
                continue
            nifty = self._filter_nifty_options(df)
            if nifty.empty:
                continue
            exp_col = self._find_column(nifty, self.EXPIRY_COLS)
            if exp_col is None:
                continue
            for val in nifty[exp_col].dropna().unique():
                parsed = self._normalize_expiry_value(val)
                if parsed is not None:
                    expiries.add(parsed)
        return sorted(expiries)

    def get_expiries_in_range(self, instrument_key: str,
                               start_date: str, end_date: str) -> List[str]:
        """
        Discover expiries using regime-aware weekly anchors:
          - Up to 2025-08-31: Thursday anchors
          - From 2025-09-01: Tuesday anchors
        For each anchor, probe anchor and up to 4 previous days to handle
        holiday-shifted expiries.
        """
        # jugaad is only needed for *downloading* missing files; local cache is
        # readable regardless.  Do NOT return early here — probe anchor dates
        # via _load_bhavcopy_for_date (which reads from the local cache first).
        from_dt = datetime.strptime(str(start_date)[:10], '%Y-%m-%d')
        to_dt = datetime.strptime(str(end_date)[:10], '%Y-%m-%d')
        if from_dt > to_dt:
            return []

        transition_cutoff = datetime(2025, 8, 31)
        transition_start = datetime(2025, 9, 1)
        anchors: List[datetime] = []

        pre_end = min(to_dt, transition_cutoff)
        if from_dt <= pre_end:
            anchors.extend(self._iter_weekly_anchors(from_dt, pre_end, weekday=3))  # Thursday

        post_start = max(from_dt, transition_start)
        if post_start <= to_dt:
            anchors.extend(self._iter_weekly_anchors(post_start, to_dt, weekday=1))  # Tuesday

        for anchor in anchors:
            # Probe anchor and previous 4 calendar days (holiday handling).
            for back in range(0, 5):
                probe = anchor - timedelta(days=back)
                probe_key = probe.strftime('%Y-%m-%d')
                self._load_bhavcopy_for_date(probe)
                if probe_key in self._day_cache and self._day_cache[probe_key] is not None:
                    break

        return self._discover_expiries_from_cache()

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        if expiry_date in self._contract_cache:
            return self._contract_cache[expiry_date]

        try:
            exp_dt = datetime.strptime(str(expiry_date)[:10], '%Y-%m-%d')
        except ValueError:
            return []

        df = self._load_bhavcopy_for_date(exp_dt)
        if df is None:
            return []
        nifty = self._filter_nifty_options(df)
        if nifty.empty:
            return []

        strike_col = self._find_column(nifty, self.STRIKE_COLS)
        otype_col = self._find_column(nifty, self.OPTION_TYPE_COLS)
        exp_col = self._find_column(nifty, self.EXPIRY_COLS)
        if strike_col is None or otype_col is None or exp_col is None:
            return []

        expiry_ymd = self._normalize_expiry_value(expiry_date)
        if expiry_ymd is None:
            return []
        expiry_series = pd.to_datetime(nifty[exp_col], errors='coerce').dt.strftime('%Y-%m-%d')

        contracts = []
        seen = set()
        for _, row in nifty.iterrows():
            try:
                otype = self._normalize_option_type(row[otype_col])
                if otype is None:
                    continue
                strike = float(row[strike_col])
                row_expiry = self._normalize_expiry_value(row[exp_col])
                if row_expiry != expiry_ymd:
                    continue
                key = (strike, otype)
                if key in seen:
                    continue
                seen.add(key)
                contracts.append({
                    'instrument_key': f"NSE_BHAV|NIFTY|{strike}|{otype}|{expiry_ymd}",
                    'strike_price': strike,
                    'instrument_type': otype,
                    'expiry_date': expiry_ymd,
                })
            except Exception:
                continue

        self._contract_cache[expiry_date] = contracts
        return contracts

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval,
                                            to_date, from_date,
                                            _normalized_strike=None,
                                            _normalized_otype=None,
                                            _normalized_expiry=None):
        """
        Build a candle DataFrame by stitching together daily bhav copies.
        Each day's bhav copy provides one EOD row for each contract.

        Accepts both NSE_BHAV|... keys and foreign keys when _normalized_strike
        and _normalized_otype are provided by the MultiSourceDataProvider
        fallback mechanism. To avoid ambiguous joins across expiries, expiry
        is mandatory for foreign-key fallback.
        """
        parts = expired_instrument_key.split('|')

        # Try to extract strike/type/expiry from key or normalized params
        strike = _normalized_strike
        option_type = _normalized_otype
        expiry_ymd = self._normalize_expiry_value(_normalized_expiry)

        if parts[0] == 'NSE_BHAV' and len(parts) >= 5:
            try:
                strike = float(parts[2])
            except Exception:
                return None
            option_type = self._normalize_option_type(parts[3])
            expiry_ymd = self._normalize_expiry_value(parts[4])
        elif strike is None or option_type is None or expiry_ymd is None:
            # Cannot resolve this key safely — foreign key requires normalized expiry
            return None
        else:
            try:
                strike = float(strike)
            except Exception:
                return None

        option_type = self._normalize_option_type(option_type)
        if expiry_ymd is None or option_type is None:
            return None

        from_dt = datetime.strptime(str(from_date)[:10], '%Y-%m-%d')
        to_dt = datetime.strptime(str(to_date)[:10], '%Y-%m-%d')

        rows = []
        current = from_dt
        while current <= to_dt:
            if current.weekday() < 5:  # Skip weekends
                df = self._load_bhavcopy_for_date(current)
                if df is not None:
                    nifty = self._filter_nifty_options(df)
                    if not nifty.empty:
                        strike_col = self._find_column(nifty, self.STRIKE_COLS)
                        otype_col = self._find_column(nifty, self.OPTION_TYPE_COLS)
                        exp_col = self._find_column(nifty, self.EXPIRY_COLS)
                        if not (strike_col and otype_col and exp_col):
                            # Without expiry column we cannot guarantee expiry-safe fallback.
                            current += timedelta(days=1)
                            continue

                        expiry_series = pd.to_datetime(nifty[exp_col], errors='coerce').dt.strftime('%Y-%m-%d')
                        otype_series = nifty[otype_col].astype(str).map(self._normalize_option_type)
                        if strike_col and otype_col:
                            match = nifty[
                                (nifty[strike_col].astype(float).sub(strike).abs() < 0.01) &
                                (otype_series == option_type) &
                                (expiry_series == expiry_ymd)
                            ]
                            if not match.empty:
                                r = match.iloc[0]
                                o_col = self._get_column(nifty, self.OPEN_COLS)
                                h_col = self._get_column(nifty, self.HIGH_COLS)
                                l_col = self._get_column(nifty, self.LOW_COLS)
                                c_col = self._get_column(nifty, self.CLOSE_COLS)
                                v_col = self._get_column(nifty, self.VOLUME_COLS)
                                oi_col = self._get_column(nifty, self.OI_COLS)
                                rows.append({
                                    'datetime': current,
                                    'open': float(r.get(o_col.name if o_col is not None else 'OPEN', 0)) if o_col is not None else float(r.get('OPEN', 0)),
                                    'high': float(r.get(h_col.name if h_col is not None else 'HIGH', 0)) if h_col is not None else float(r.get('HIGH', 0)),
                                    'low': float(r.get(l_col.name if l_col is not None else 'LOW', 0)) if l_col is not None else float(r.get('LOW', 0)),
                                    'close': float(r.get(c_col.name if c_col is not None else 'CLOSE', 0)) if c_col is not None else float(r.get('CLOSE', 0)),
                                    'volume': int(float(r.get(v_col.name if v_col is not None else 'CONTRACTS', 0) if v_col is not None else r.get('CONTRACTS', 0))),
                                    'oi': int(float(r.get(oi_col.name if oi_col is not None else 'OPEN_INT', 0) if oi_col is not None else r.get('OPEN_INT', 0))),
                                })
            current += timedelta(days=1)

        if not rows:
            return None
        return pd.DataFrame(rows).sort_values('datetime').reset_index(drop=True)

    def _spot_from_futures(
        self, from_dt: '_date', to_dt: '_date'
    ) -> Optional[pd.DataFrame]:
        """
        Build a Nifty spot proxy series from the near-month FUTIDX rows already
        cached in the local bhav copy files.  NSE's jugaad index_df API broke in
        2025 (KeyError: 'd'), so this offline path is the primary spot source.

        Uses near-month Nifty futures close as a ~0.1% accurate spot proxy.
        """
        rows = []
        current = from_dt
        while current <= to_dt:
            if current.weekday() < 5:   # skip weekends
                df = self._load_bhavcopy_for_date(current)
                if df is not None:
                    inst_col = self._find_column(df, self.INSTRUMENT_COLS)
                    sym_col = self._find_column(df, self.SYMBOL_COLS)
                    exp_col = self._find_column(df, self.EXPIRY_COLS)
                    close_col = self._find_column(df, self.CLOSE_COLS)
                    open_col = self._find_column(df, self.OPEN_COLS)
                    high_col = self._find_column(df, self.HIGH_COLS)
                    low_col = self._find_column(df, self.LOW_COLS)
                    if inst_col and sym_col and exp_col and close_col:
                        # Old format: 'FUTIDX'; post-Jul-2024 UDiFF format: 'IDF'
                        futs = df[
                            df[inst_col].astype(str).str.strip().isin({'FUTIDX', 'IDF'})
                        ]
                        nifty_futs = futs[
                            futs[sym_col].astype(str).str.upper().str.strip().isin(
                                {'NIFTY', 'NIFTY 50', 'NIFTY50'}
                            )
                        ]
                        if not nifty_futs.empty:
                            # Nearest expiry = smallest expiry date
                            exp_parsed = pd.to_datetime(
                                nifty_futs[exp_col], errors='coerce'
                            )
                            nifty_futs = nifty_futs.copy()
                            nifty_futs['_exp_parsed'] = exp_parsed
                            nifty_futs = nifty_futs.dropna(subset=['_exp_parsed'])
                            if not nifty_futs.empty:
                                near = nifty_futs.loc[
                                    nifty_futs['_exp_parsed'].idxmin()
                                ]
                                def _flt(col):
                                    try:
                                        return float(near[col]) if col and col in near else 0.0
                                    except Exception:
                                        return 0.0
                                c = _flt(close_col)
                                if c > 0:
                                    rows.append({
                                        'datetime': current,
                                        'open': _flt(open_col) or c,
                                        'high': _flt(high_col) or c,
                                        'low': _flt(low_col) or c,
                                        'close': c,
                                        'volume': 0,
                                        'oi': 0,
                                    })
            current += timedelta(days=1)

        if not rows:
            return None
        return (
            pd.DataFrame(rows)
            .sort_values('datetime')
            .reset_index(drop=True)
        )

    def get_daily_option_snapshot(
        self,
        trade_date,
        instrument_key: str = "NSE_INDEX|Nifty 50",
    ) -> pd.DataFrame:
        """
        Return a normalized same-day option snapshot from a single bhavcopy file.

        This is the live-scan path for paper trading: it reads the day's bhavcopy
        directly instead of routing through expired-contract discovery APIs.
        """
        if instrument_key not in {"NSE_INDEX|Nifty 50", "NIFTY"}:
            raise ValueError(f"Unsupported instrument_key {instrument_key!r}; only Nifty 50 is supported.")

        trade_dt = pd.Timestamp(trade_date).date()
        df = self._load_bhavcopy_for_date(trade_dt)
        if df is None:
            return pd.DataFrame(
                columns=[
                    "trade_date", "expiry_date", "strike_price", "option_type",
                    "open", "high", "low", "close", "volume", "oi", "spot_close",
                ]
            )

        nifty = self._filter_nifty_options(df)
        if nifty.empty:
            return pd.DataFrame(
                columns=[
                    "trade_date", "expiry_date", "strike_price", "option_type",
                    "open", "high", "low", "close", "volume", "oi", "spot_close",
                ]
            )

        strike_col = self._find_column(nifty, self.STRIKE_COLS)
        otype_col = self._find_column(nifty, self.OPTION_TYPE_COLS)
        exp_col = self._find_column(nifty, self.EXPIRY_COLS)
        open_col = self._find_column(nifty, self.OPEN_COLS)
        high_col = self._find_column(nifty, self.HIGH_COLS)
        low_col = self._find_column(nifty, self.LOW_COLS)
        close_col = self._find_column(nifty, self.CLOSE_COLS)
        volume_col = self._find_column(nifty, self.VOLUME_COLS)
        oi_col = self._find_column(nifty, self.OI_COLS)
        if not all([strike_col, otype_col, exp_col, open_col, high_col, low_col, close_col, volume_col, oi_col]):
            return pd.DataFrame(
                columns=[
                    "trade_date", "expiry_date", "strike_price", "option_type",
                    "open", "high", "low", "close", "volume", "oi", "spot_close",
                ]
            )

        spot_close = np.nan
        spot_df = self._spot_from_futures(trade_dt, trade_dt)
        if spot_df is not None and not spot_df.empty:
            spot_close = float(spot_df.iloc[-1]["close"])

        out = pd.DataFrame(
            {
                "trade_date": [trade_dt] * len(nifty),
                "expiry_date": pd.to_datetime(nifty[exp_col], errors="coerce").dt.date,
                "strike_price": pd.to_numeric(nifty[strike_col], errors="coerce"),
                "option_type": nifty[otype_col].map(self._normalize_option_type),
                "open": pd.to_numeric(nifty[open_col], errors="coerce"),
                "high": pd.to_numeric(nifty[high_col], errors="coerce"),
                "low": pd.to_numeric(nifty[low_col], errors="coerce"),
                "close": pd.to_numeric(nifty[close_col], errors="coerce"),
                "volume": pd.to_numeric(nifty[volume_col], errors="coerce"),
                "oi": pd.to_numeric(nifty[oi_col], errors="coerce"),
                "spot_close": [spot_close] * len(nifty),
            }
        )
        out = out.dropna(subset=["expiry_date", "strike_price", "option_type"])
        out["expiry_date"] = out["expiry_date"].map(lambda d: d.isoformat())
        return out.reset_index(drop=True)

    def fetch_historical_candles(self, instrument_key, unit='days', interval='1',
                                  to_date=None, from_date=None, **kwargs):
        """Fetch Nifty 50 spot index data.

        Primary path: derives spot from near-month Nifty FUTIDX rows already
        cached in local bhav copy files (offline, no network required).
        Fallback: jugaad index_df (requires network; broken on some NSE API versions).
        """
        # Only handle Nifty 50 index
        if instrument_key and 'Nifty 50' not in instrument_key and 'NIFTY' not in instrument_key.upper():
            return None

        from_dt = datetime.strptime(str(from_date)[:10], '%Y-%m-%d').date()
        to_dt = datetime.strptime(str(to_date)[:10], '%Y-%m-%d').date()

        # ── 1. Try local bhav copy cache (futures-based spot proxy) ──
        df = self._spot_from_futures(from_dt, to_dt)
        if df is not None and not df.empty:
            return df

        # ── 2. Fall back to jugaad network fetch ──
        if not JUGAAD_AVAILABLE:
            return None
        try:
            from jugaad_data.nse import index_df
            df = index_df(symbol="NIFTY 50", from_date=from_dt, to_date=to_dt)
            if df is None or df.empty:
                return None
            col_map = {'Date': 'datetime', 'Open': 'open', 'High': 'high',
                        'Low': 'low', 'Close': 'close', 'Volume': 'volume',
                        'Turnover': 'volume'}
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            if 'datetime' not in df.columns:
                df = df.rename(columns={df.columns[0]: 'datetime'})
            if 'oi' not in df.columns:
                df['oi'] = 0
            if 'volume' not in df.columns:
                df['volume'] = 0
            df['datetime'] = pd.to_datetime(df['datetime'])
            return df[['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi']].sort_values('datetime').reset_index(drop=True)
        except Exception as e:
            logger.warning(f"NSE BhavCopy spot fetch failed: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════
#  4. Dhan Provider  (dhanhq API)
# ═══════════════════════════════════════════════════════════════════════════

class DhanProvider(DataProviderBase):
    """
    Uses Dhan API v2 for expired option data.
    Coverage: 5 years intraday, per-strike OHLCV+IV+OI.
    Cost: Rs 499/mo, free with 25 F&O trades/month.
    """
    name = "dhan"

    INSTRUMENT_MAP = {
        'NSE_INDEX|Nifty 50': ('13', 'NSE_FNO', 'OPTIDX'),
        'NSE_INDEX|Nifty Bank': ('25', 'NSE_FNO', 'OPTIDX'),
    }

    def __init__(self, access_token: str = ''):
        self._token = access_token or os.environ.get('DHAN_ACCESS_TOKEN', '')
        self._client = None
        if DHAN_AVAILABLE and self._token:
            try:
                self._client = DhanHQ("", self._token)
            except Exception:
                pass

    def is_available(self) -> bool:
        return DHAN_AVAILABLE and self._client is not None

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        # Dhan does not have a direct "list expiries" endpoint
        return []

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        # Dhan uses relative strike notation -- discovery must come from another source
        return []

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval,
                                            to_date, from_date):
        """Fetch expired option candles from Dhan's rollingoption endpoint."""
        if not self.is_available():
            return None
        # Only handle Dhan-prefixed keys (generated by MultiSourceDataProvider)
        # or Upstox-style keys (we try to parse strike/type)
        parts = expired_instrument_key.split('|')
        if len(parts) < 2:
            return None

        # For Upstox-style keys like NSE_FO|TOKEN|DD-MM-YYYY, we can't map them
        # Dhan works best when MultiSourceDataProvider constructs DHAN| keys
        if parts[0] == 'DHAN' and len(parts) >= 6:
            sec_id = parts[1]
            strike = parts[2]      # e.g. ATM, ATM+1, or absolute strike
            opt_type = parts[3]    # CALL or PUT
            expiry_flag = parts[4]  # WEEK, MONTH
            expiry_code = int(parts[5])
        else:
            return None

        try:
            import requests as _requests
            from_dt = datetime.strptime(str(from_date)[:10], '%Y-%m-%d')
            to_dt = datetime.strptime(str(to_date)[:10], '%Y-%m-%d')
            all_rows = []
            chunk_start = from_dt

            while chunk_start < to_dt:
                chunk_end = min(chunk_start + timedelta(days=29), to_dt)
                payload = {
                    "exchangeSegment": "NSE_FNO",
                    "interval": "1" if interval in ('1minute', '1min') else "D",
                    "securityId": sec_id,
                    "instrument": "OPTIDX",
                    "expiryFlag": expiry_flag,
                    "expiryCode": expiry_code,
                    "strike": strike,
                    "drvOptionType": opt_type,
                    "requiredData": ["open", "high", "low", "close", "volume", "oi"],
                    "fromDate": chunk_start.strftime('%Y-%m-%d'),
                    "toDate": chunk_end.strftime('%Y-%m-%d'),
                }
                resp = _requests.post(
                    "https://api.dhan.co/v2/charts/rollingoption",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                        "access-token": self._token
                    },
                    json=payload, timeout=20
                )
                if resp.status_code != 200:
                    chunk_start = chunk_end + timedelta(days=1)
                    continue

                data = resp.json().get('data', {})
                timestamps = data.get('timestamp', [])
                opens = data.get('open', [])
                highs = data.get('high', [])
                lows = data.get('low', [])
                closes = data.get('close', [])
                volumes = data.get('volume', [])
                ois = data.get('oi', [])

                for i, ts in enumerate(timestamps):
                    all_rows.append({
                        'datetime': pd.Timestamp(ts, unit='s'),
                        'open': opens[i] if i < len(opens) else 0,
                        'high': highs[i] if i < len(highs) else 0,
                        'low': lows[i] if i < len(lows) else 0,
                        'close': closes[i] if i < len(closes) else 0,
                        'volume': volumes[i] if i < len(volumes) else 0,
                        'oi': ois[i] if i < len(ois) else 0,
                    })
                chunk_start = chunk_end + timedelta(days=1)

            if not all_rows:
                return None
            return pd.DataFrame(all_rows).sort_values('datetime').reset_index(drop=True)
        except Exception as e:
            logger.warning(f"Dhan expired candle fetch failed: {e}")
            return None

    def fetch_historical_candles(self, instrument_key, unit='days', interval='1',
                                  to_date=None, from_date=None, **kwargs):
        """Fetch spot/index daily candles from Dhan historical endpoint."""
        if not self.is_available():
            return None
        mapping = self.INSTRUMENT_MAP.get(instrument_key)
        if not mapping:
            return None
        sec_id = mapping[0]

        try:
            import requests as _requests
            payload = {
                "securityId": sec_id,
                "exchangeSegment": "NSE_EQ",
                "instrument": "INDEX",
                "fromDate": str(from_date)[:10],
                "toDate": str(to_date)[:10],
            }
            resp = _requests.post(
                "https://api.dhan.co/v2/charts/historical",
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "access-token": self._token
                },
                json=payload, timeout=20
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if 'close' not in data or not data['close']:
                return None
            n = len(data['close'])
            df = pd.DataFrame({
                'datetime': [pd.Timestamp(ts, unit='s') for ts in data.get('timestamp', [0] * n)],
                'open': data.get('open', [0] * n),
                'high': data.get('high', [0] * n),
                'low': data.get('low', [0] * n),
                'close': data.get('close', [0] * n),
                'volume': data.get('volume', [0] * n),
                'oi': [0] * n,
            })
            return df.sort_values('datetime').reset_index(drop=True)
        except Exception as e:
            logger.warning(f"Dhan spot candle fetch failed: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════
#  5. CSV / Kaggle File Provider
# ═══════════════════════════════════════════════════════════════════════════

class CSVFileProvider(DataProviderBase):
    """
    Loads historical data from CSV files on disk.
    Supports Kaggle datasets, NSE bhav copy exports, etc.

    Expected directory structure:
        csv_dir/
            spot/                   # Spot/index candle CSVs
                nifty50_daily.csv   # [date, open, high, low, close, volume]
                india_vix_daily.csv
            options/                # Option contract candle CSVs  (per-contract)
                NIFTY_23500.0_CE_2025-03-27.csv
            bhav/                   # Raw NSE bhav copy CSVs (per-date, all contracts)
                fo01012025bhav.csv
            contracts/              # Contract list CSVs per expiry
                2025-03-27.csv      # [strike_price, instrument_type, ...]
            expiries.csv            # [expiry_date]  (optional)
    """
    name = "csv_file"

    def __init__(self, csv_dir: str = "omega_data/csv_import"):
        self._dir = Path(csv_dir)
        self._bhav_cache: Dict[str, Optional[pd.DataFrame]] = {}

    def is_available(self) -> bool:
        return self._dir.exists()

    # ── Internal helpers ───────────────────────────────────────────────

    def _load_bhav_csv_for_date(self, dt) -> Optional[pd.DataFrame]:
        """Load a raw bhav copy CSV from the bhav/ subdirectory for a given date."""
        if isinstance(dt, datetime):
            dt_date = dt.date()
        elif isinstance(dt, _date):
            dt_date = dt
        else:
            dt_date = datetime.strptime(str(dt)[:10], '%Y-%m-%d').date()

        date_str = dt_date.strftime('%Y-%m-%d')
        if date_str in self._bhav_cache:
            return self._bhav_cache[date_str]

        bhav_dir = self._dir / "bhav"
        if not bhav_dir.exists():
            return None

        # Try common naming patterns
        patterns = [
            f"fo{dt_date.strftime('%d%m%Y')}bhav*",
            f"*{dt_date.strftime('%d%m%Y')}*",
            f"*{dt_date.strftime('%Y-%m-%d')}*",
        ]
        files = []
        for pat in patterns:
            files = list(bhav_dir.glob(pat))
            if files:
                break
        if not files:
            self._bhav_cache[date_str] = None
            return None

        try:
            df = pd.read_csv(files[0])
            df.columns = [c.strip() for c in df.columns]
            self._bhav_cache[date_str] = df
            return df
        except Exception:
            self._bhav_cache[date_str] = None
            return None

    # ── Provider interface ─────────────────────────────────────────────

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        expiry_file = self._dir / "expiries.csv"
        if expiry_file.exists():
            df = pd.read_csv(expiry_file)
            col = df.columns[0]
            return sorted(df[col].dropna().astype(str).tolist())
        # Infer from contracts/ subdirectory
        contracts_dir = self._dir / "contracts"
        if contracts_dir.exists():
            return sorted([f.stem for f in contracts_dir.glob("*.csv")])
        return []

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        contracts_file = self._dir / "contracts" / f"{expiry_date}.csv"
        if not contracts_file.exists():
            return []
        try:
            df = pd.read_csv(contracts_file)
            contracts = []
            for _, row in df.iterrows():
                strike_col = None
                for c in ['strike_price', 'STRIKE_PR', 'strike', 'StrkPric']:
                    if c in df.columns:
                        strike_col = c
                        break
                otype_col = None
                for c in ['instrument_type', 'OPTION_TYP', 'option_type', 'OptnTp']:
                    if c in df.columns:
                        otype_col = c
                        break
                if strike_col is None or otype_col is None:
                    continue
                contracts.append({
                    'instrument_key': f"CSV|NIFTY|{row[strike_col]}|{row[otype_col]}|{expiry_date}",
                    'strike_price': float(row[strike_col]),
                    'instrument_type': str(row[otype_col]).strip(),
                    'expiry_date': expiry_date,
                })
            return contracts
        except Exception:
            return []

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval,
                                            to_date, from_date,
                                            _normalized_strike=None,
                                            _normalized_otype=None,
                                            _normalized_expiry=None):
        parts = expired_instrument_key.split('|')

        # Accept our own keys or foreign keys with normalized metadata
        if parts[0] == 'CSV' and len(parts) >= 5:
            symbol, strike, otype, expiry = parts[1], parts[2], parts[3], parts[4]
        elif (
            _normalized_strike is not None
            and _normalized_otype is not None
            and _normalized_expiry is not None
        ):
            symbol = 'NIFTY'
            strike = str(_normalized_strike)
            otype = _normalized_otype
            expiry = str(_normalized_expiry)[:10]
        else:
            return None

        expiry = str(expiry)[:10]

        # Strategy 1: Per-contract CSV file
        fname = f"{symbol}_{strike}_{otype}_{expiry}.csv"
        fpath = self._dir / "options" / fname
        if fpath.exists():
            try:
                df = pd.read_csv(fpath, parse_dates=[0])
                col_map = {
                    'date': 'datetime', 'Date': 'datetime', 'timestamp': 'datetime',
                    'open_interest': 'oi', 'OI': 'oi', 'OPEN_INT': 'oi',
                }
                df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
                for c in ['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi']:
                    if c not in df.columns:
                        df[c] = pd.NaT if c == 'datetime' else 0
                df['datetime'] = pd.to_datetime(df['datetime'])
                if from_date:
                    df = df[df['datetime'] >= str(from_date)[:10]]
                if to_date:
                    df = df[df['datetime'] <= str(to_date)[:10]]
                return df[['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi']].sort_values('datetime').reset_index(drop=True)
            except Exception:
                pass

        # Strategy 2: Stitch from daily bhav CSVs in bhav/ directory
        from_dt = datetime.strptime(str(from_date)[:10], '%Y-%m-%d')
        to_dt = datetime.strptime(str(to_date)[:10], '%Y-%m-%d')
        strike_val = float(strike)
        rows = []
        current = from_dt
        while current <= to_dt:
            if current.weekday() < 5:
                df = self._load_bhav_csv_for_date(current)
                if df is not None:
                    # Filter to NIFTY OPTIDX and matching strike/type
                    for inst_col in ['INSTRUMENT', 'instrument']:
                        if inst_col in df.columns:
                            break
                    else:
                        current += timedelta(days=1)
                        continue
                    for sym_col in ['SYMBOL', 'symbol']:
                        if sym_col in df.columns:
                            break
                    else:
                        current += timedelta(days=1)
                        continue
                    for stk_col in ['STRIKE_PR', 'strike_price']:
                        if stk_col in df.columns:
                            break
                    else:
                        current += timedelta(days=1)
                        continue
                    for opt_col in ['OPTION_TYP', 'option_type']:
                        if opt_col in df.columns:
                            break
                    else:
                        current += timedelta(days=1)
                        continue
                    for exp_col in ['EXPIRY_DT', 'expiry_date', 'ExpiryDate', 'XpryDt', 'EXPIRY']:
                        if exp_col in df.columns:
                            break
                    else:
                        current += timedelta(days=1)
                        continue

                    expiry_series = pd.to_datetime(df[exp_col], errors='coerce').dt.strftime('%Y-%m-%d')

                    match = df[
                        (df[inst_col].astype(str).str.strip() == 'OPTIDX') &
                        (df[sym_col].astype(str).str.strip() == 'NIFTY') &
                        (df[stk_col].astype(float).sub(strike_val).abs() < 0.01) &
                        (df[opt_col].astype(str).str.strip() == otype) &
                        (expiry_series == expiry)
                    ]
                    if not match.empty:
                        r = match.iloc[0]
                        rows.append({
                            'datetime': current,
                            'open': float(r.get('OPEN', r.get('open', 0))),
                            'high': float(r.get('HIGH', r.get('high', 0))),
                            'low': float(r.get('LOW', r.get('low', 0))),
                            'close': float(r.get('CLOSE', r.get('close', 0))),
                            'volume': int(float(r.get('CONTRACTS', r.get('volume', 0)))),
                            'oi': int(float(r.get('OPEN_INT', r.get('oi', 0)))),
                        })
            current += timedelta(days=1)

        if not rows:
            return None
        return pd.DataFrame(rows).sort_values('datetime').reset_index(drop=True)

    def fetch_historical_candles(self, instrument_key, unit='days', interval='1',
                                  to_date=None, from_date=None, **kwargs):
        name_map = {
            'NSE_INDEX|Nifty 50': 'nifty50_daily.csv',
            'NSE_INDEX|India VIX': 'india_vix_daily.csv',
        }
        fname = name_map.get(instrument_key)
        if not fname:
            return None
        fpath = self._dir / "spot" / fname
        if not fpath.exists():
            return None
        try:
            df = pd.read_csv(fpath, parse_dates=[0])
            col_map = {
                'date': 'datetime', 'Date': 'datetime', 'timestamp': 'datetime',
                'open_interest': 'oi', 'OI': 'oi',
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            for c in ['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi']:
                if c not in df.columns:
                    df[c] = pd.NaT if c == 'datetime' else 0
            df['datetime'] = pd.to_datetime(df['datetime'])
            if from_date:
                df = df[df['datetime'] >= str(from_date)[:10]]
            if to_date:
                df = df[df['datetime'] <= str(to_date)[:10]]
            return df[['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi']].sort_values('datetime').reset_index(drop=True)
        except Exception:
            return None


# ═══════════════════════════════════════════════════════════════════════════
#  6. Multi-Source Adapter (the orchestrator)
# ═══════════════════════════════════════════════════════════════════════════

class MultiSourceDataProvider:
    """
    Adapter that tries multiple data sources in priority order.

    Implements the same interface as a single provider but delegates
    to the first successful source. Logs which source served each request.

    Usage:
        provider = MultiSourceDataProvider([
            UpstoxProvider(v3_engine),
            DhanProvider(dhan_token),
            NSEBhavCopyProvider(),
            CSVFileProvider("omega_data/csv_import"),
        ])

        # Pass to RealDataMarketGenerator instead of raw v3_engine
        gen = RealDataMarketGenerator(upstox_engine=None, data_provider=provider)
    """

    @staticmethod
    def _provider_priority(provider: DataProviderBase) -> tuple:
        name = str(getattr(provider, "name", "") or "").strip().lower()
        priority = {
            "upstox": 0,
            "angel_one": 1,
            "nse_bhavcopy": 2,
        }.get(name, 100)
        return (priority, name)

    def __init__(self, providers: List[DataProviderBase], debug_cb=None):
        available = [p for p in providers if p.is_available()]
        self.providers = sorted(available, key=self._provider_priority)
        self._source_log: List[Dict[str, str]] = []
        self._debug_cb = debug_cb
        # Maps any instrument_key → normalized contract metadata for cross-provider fallback
        self._contract_meta_map: Dict[str, Dict[str, Any]] = {}
        # Method-level provider diagnostics:
        # {method_name: {provider_name: {attempts, success, empty_or_none, errors}}}
        self._method_stats: Dict[str, Dict[str, Dict[str, int]]] = {}
        logger.info(
            f"MultiSourceDataProvider initialized with {len(self.providers)} providers: "
            f"{[p.name for p in self.providers]}"
        )

    @property
    def source_log(self) -> List[Dict[str, str]]:
        return self._source_log

    def _log(self, method: str, source: str, detail: str = ''):
        entry = {'method': method, 'source': source, 'detail': detail,
                 'timestamp': datetime.now().isoformat()}
        self._source_log.append(entry)

    @staticmethod
    def _normalize_date_ymd(value: Any) -> Optional[str]:
        try:
            parsed = pd.to_datetime(str(value).strip(), errors='coerce')
            if pd.isna(parsed):
                return None
            return parsed.strftime('%Y-%m-%d')
        except Exception:
            return None

    @staticmethod
    def _normalize_option_type(value: Any) -> Optional[str]:
        raw = str(value or '').strip().upper()
        if raw in {'CE', 'CALL', 'C'}:
            return 'CE'
        if raw in {'PE', 'PUT', 'P'}:
            return 'PE'
        return None

    @staticmethod
    def _is_non_empty_result(result: Any) -> bool:
        if result is None:
            return False
        if isinstance(result, pd.DataFrame):
            return not result.empty
        if isinstance(result, list):
            return len(result) > 0
        return True

    def _normalize_contract_entry(self, contract: Dict[str, Any], fallback_expiry: str) -> Optional[Dict[str, Any]]:
        if not isinstance(contract, dict):
            return None
        ckey = contract.get('instrument_key')
        if not ckey:
            return None
        strike = contract.get('strike_price')
        try:
            strike = float(strike) if strike is not None else None
        except Exception:
            strike = None
        otype = self._normalize_option_type(contract.get('instrument_type') or contract.get('option_type'))
        expiry = self._normalize_date_ymd(contract.get('expiry_date', fallback_expiry))
        normalized = dict(contract)
        normalized['instrument_key'] = ckey
        normalized['strike_price'] = strike
        normalized['instrument_type'] = otype
        normalized['expiry_date'] = expiry
        return normalized

    def _record_method_stat(self, method_name: str, provider_name: str, field: str) -> None:
        method_bucket = self._method_stats.setdefault(method_name, {})
        provider_bucket = method_bucket.setdefault(
            provider_name,
            {"attempts": 0, "success": 0, "empty_or_none": 0, "errors": 0},
        )
        provider_bucket[field] = int(provider_bucket.get(field, 0)) + 1

    def _try_providers(self, method_name: str, **kwargs):
        """Try each provider in order; return first non-empty result."""
        for provider in self.providers:
            fn = getattr(provider, method_name, None)
            if not callable(fn):
                continue
            provider_name = getattr(provider, "name", provider.__class__.__name__)
            self._record_method_stat(method_name, provider_name, "attempts")
            try:
                result = fn(**kwargs)
                if result is None:
                    self._record_method_stat(method_name, provider_name, "empty_or_none")
                    continue
                if isinstance(result, pd.DataFrame) and result.empty:
                    self._record_method_stat(method_name, provider_name, "empty_or_none")
                    continue
                if isinstance(result, list) and len(result) == 0:
                    self._record_method_stat(method_name, provider_name, "empty_or_none")
                    continue
                self._record_method_stat(method_name, provider_name, "success")
                self._log(method_name, provider_name, 'ok')
                return result
            except Exception as e:
                self._record_method_stat(method_name, provider_name, "errors")
                logger.debug(f"Provider {provider_name}.{method_name} failed: {e}")
                continue
        self._log(method_name, 'NONE', 'all providers failed')
        return None

    # ── Interface methods (consumed by RealDataMarketGenerator) ────────

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        result = self._try_providers('get_expiries', instrument_key=instrument_key)
        return result or []

    def fetch_expired_expiries(self, instrument_key: str) -> List[str]:
        """Alias for backward compatibility with _call_first_available."""
        return self.get_expiries(instrument_key=instrument_key)

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        result = self._try_providers(
            'get_expired_option_contracts',
            instrument_key=instrument_key, expiry_date=expiry_date, page=page
        )
        # Populate contract metadata map for cross-provider candle fallback
        if result:
            for c in result:
                normalized = self._normalize_contract_entry(c, fallback_expiry=expiry_date)
                if normalized is None:
                    continue
                self._contract_meta_map[normalized['instrument_key']] = {
                    'strike_price': normalized.get('strike_price'),
                    'instrument_type': normalized.get('instrument_type'),
                    'expiry_date': normalized.get('expiry_date'),
                }
        return result or []

    def fetch_expired_option_contracts(self, instrument_key, expiry_date):
        """Alias for backward compatibility."""
        return self.get_expired_option_contracts(
            instrument_key=instrument_key, expiry_date=expiry_date
        )

    def get_expired_option_contracts_all_sources(self, instrument_key: str, expiry_date: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Return normalized contracts from all available providers (in provider priority order).
        This is additive and used by coverage-first backtester retry logic.
        """
        out: Dict[str, List[Dict[str, Any]]] = {}
        method_name = 'get_expired_option_contracts_all_sources'
        for provider in self.providers:
            fn = getattr(provider, 'get_expired_option_contracts', None)
            if not callable(fn):
                continue
            provider_name = getattr(provider, "name", provider.__class__.__name__)
            self._record_method_stat(method_name, provider_name, "attempts")
            try:
                raw = fn(instrument_key=instrument_key, expiry_date=expiry_date, page=None)
                if not isinstance(raw, list) or len(raw) == 0:
                    self._record_method_stat(method_name, provider_name, "empty_or_none")
                    continue
                normalized_rows = []
                for row in raw:
                    normalized = self._normalize_contract_entry(row, fallback_expiry=expiry_date)
                    if normalized is None:
                        continue
                    normalized['_source'] = provider_name
                    normalized_rows.append(normalized)
                    ckey = normalized.get('instrument_key')
                    if ckey:
                        self._contract_meta_map[ckey] = {
                            'strike_price': normalized.get('strike_price'),
                            'instrument_type': normalized.get('instrument_type'),
                            'expiry_date': normalized.get('expiry_date'),
                        }
                if not normalized_rows:
                    self._record_method_stat(method_name, provider_name, "empty_or_none")
                    continue
                self._record_method_stat(method_name, provider_name, "success")
                out[provider_name] = normalized_rows
            except Exception:
                self._record_method_stat(method_name, provider_name, "errors")
                continue
        return out

    def get_expired_historical_candle_data_for_source(
        self,
        source_name: str,
        *,
        expired_instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
        normalized_meta: Optional[Dict[str, Any]] = None,
    ):
        """
        Fetch expired historical candles from a specific provider by name.
        Used for source-targeted retries in the backtester.
        """
        method_name = 'get_expired_historical_candle_data_source_retry'
        provider = next(
            (p for p in self.providers if getattr(p, 'name', p.__class__.__name__) == source_name),
            None,
        )
        if provider is None:
            return None

        fn = getattr(provider, 'get_expired_historical_candle_data', None)
        if not callable(fn):
            return None

        provider_name = getattr(provider, 'name', provider.__class__.__name__)
        self._record_method_stat(method_name, provider_name, "attempts")
        try:
            kwargs = {
                'expired_instrument_key': expired_instrument_key,
                'interval': interval,
                'to_date': to_date,
                'from_date': from_date,
            }
            if isinstance(normalized_meta, dict):
                strike = normalized_meta.get('strike_price')
                try:
                    strike = float(strike) if strike is not None else None
                except Exception:
                    strike = None
                otype = self._normalize_option_type(normalized_meta.get('instrument_type'))
                expiry = self._normalize_date_ymd(normalized_meta.get('expiry_date'))
                if strike is not None and otype is not None and expiry is not None:
                    kwargs['_normalized_strike'] = strike
                    kwargs['_normalized_otype'] = otype
                    kwargs['_normalized_expiry'] = expiry
            try:
                result = fn(**kwargs)
            except TypeError:
                # Provider may not support normalized fallback kwargs.
                kwargs.pop('_normalized_strike', None)
                kwargs.pop('_normalized_otype', None)
                kwargs.pop('_normalized_expiry', None)
                result = fn(**kwargs)
            if not self._is_non_empty_result(result):
                self._record_method_stat(method_name, provider_name, "empty_or_none")
                return None
            self._record_method_stat(method_name, provider_name, "success")
            self._log(method_name, provider_name, 'ok')
            return result
        except Exception:
            self._record_method_stat(method_name, provider_name, "errors")
            return None

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval,
                                            to_date, from_date):
        # Phase 1: Try all providers with the original key (fast path)
        result = self._try_providers(
            'get_expired_historical_candle_data',
            expired_instrument_key=expired_instrument_key,
            interval=interval, to_date=to_date, from_date=from_date
        )
        if result is not None:
            return result

        # Phase 2: Cross-provider fallback using normalized contract metadata.
        # When a contract was discovered by Upstox (key = NSE_FO|TOKEN) but
        # Upstox can't serve candles, we reconstruct the strike/type from the
        # contract metadata map and retry fallback providers with that info.
        meta = self._contract_meta_map.get(expired_instrument_key)
        if meta is None:
            return None

        strike = meta.get('strike_price')
        otype = self._normalize_option_type(meta.get('instrument_type'))
        expiry_date = meta.get('expiry_date')
        if strike is None or otype is None or expiry_date is None:
            return None

        fallback_method_name = 'get_expired_historical_candle_data_fallback'
        for provider in self.providers:
            fn = getattr(provider, 'get_expired_historical_candle_data', None)
            if not callable(fn):
                continue
            provider_name = getattr(provider, "name", provider.__class__.__name__)
            self._record_method_stat(fallback_method_name, provider_name, "attempts")
            try:
                result = fn(
                    expired_instrument_key=expired_instrument_key,
                    interval=interval, to_date=to_date, from_date=from_date,
                    _normalized_strike=strike,
                    _normalized_otype=otype,
                    _normalized_expiry=expiry_date,
                )
                if result is None:
                    self._record_method_stat(fallback_method_name, provider_name, "empty_or_none")
                    continue
                if isinstance(result, pd.DataFrame) and result.empty:
                    self._record_method_stat(fallback_method_name, provider_name, "empty_or_none")
                    continue
                self._record_method_stat(fallback_method_name, provider_name, "success")
                if result is not None and (not isinstance(result, pd.DataFrame) or not result.empty):
                    self._log('get_expired_historical_candle_data', provider_name,
                              f'fallback ok (strike={strike}, {otype}, expiry={expiry_date})')
                    return result
            except TypeError:
                # Provider doesn't accept fallback kwargs.
                self._record_method_stat(fallback_method_name, provider_name, "errors")
                continue
            except Exception as e:
                self._record_method_stat(fallback_method_name, provider_name, "errors")
                logger.debug(f"Provider {provider_name} fallback failed: {e}")
                continue

        self._log('get_expired_historical_candle_data', 'NONE',
                   f'all providers+fallback failed for {expired_instrument_key}')
        return None

    def fetch_expired_historical_candles(self, expired_instrument_key, interval='day',
                                          to_date=None, from_date=None):
        """Alias for backward compatibility."""
        return self.get_expired_historical_candle_data(
            expired_instrument_key=expired_instrument_key,
            interval=interval, to_date=to_date, from_date=from_date
        )

    def fetch_historical_candles(self, instrument_key, unit='days', interval='1',
                                  to_date=None, from_date=None, **kwargs):
        return self._try_providers(
            'fetch_historical_candles',
            instrument_key=instrument_key, unit=unit, interval=interval,
            to_date=to_date, from_date=from_date
        )

    def get_source_summary(self) -> Dict[str, int]:
        """Return counts of requests served by each source."""
        counts: Dict[str, int] = {}
        for entry in self._source_log:
            src = entry.get('source', 'unknown')
            counts[src] = counts.get(src, 0) + 1
        return counts

    def get_diagnostics_summary(self) -> Dict[str, Any]:
        """Return expanded provider diagnostics for debugging coverage issues."""
        return {
            "active_providers": self.get_active_providers(),
            "source_summary": self.get_source_summary(),
            "method_stats": self._method_stats,
        }

    def get_active_providers(self) -> List[str]:
        """Return names of active providers."""
        return [p.name for p in self.providers]

    def get_expiries_in_range(self, instrument_key: str,
                               start_date: str, end_date: str) -> List[str]:
        """
        Range-aware expiry discovery. First tries normal get_expiries(),
        then falls back to providers that support date-range scanning
        (e.g. NSEBhavCopyProvider.get_expiries_in_range).
        """
        result = self.get_expiries(instrument_key=instrument_key)
        if result:
            return result

        # Try range-aware methods on each provider
        for provider in self.providers:
            fn = getattr(provider, 'get_expiries_in_range', None)
            if callable(fn):
                try:
                    result = fn(instrument_key, start_date, end_date)
                    if result:
                        self._log('get_expiries_in_range', provider.name,
                                  f'{len(result)} expiries discovered')
                        return result
                except Exception as e:
                    logger.debug(f"Provider {provider.name}.get_expiries_in_range failed: {e}")
                    continue

        self._log('get_expiries_in_range', 'NONE', 'no expiries found')
        return []
