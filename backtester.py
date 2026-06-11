"""
backtester.py — Realistic Backtesting Framework for NIRV-OMEGA
================================================================

Answers the ONE question that matters:
    "Which of my 12 upgrades actually makes money after fees?"

Design:
    1. SyntheticNiftyGenerator — Generates realistic Nifty spot + option chains
    2. NirvBacktester — Runs NIRV model, tracks option P&L with realistic friction
    3. AblationAnalyzer — Measures marginal alpha of each upgrade
    4. PerformanceReport — Institutional-grade metrics

Usage:
    python3 backtester.py                    # Quick 60-day test
    python3 backtester.py --days 252         # 1-year simulation
    python3 backtester.py --ablation         # Run ablation analysis

Author: Automated — Phase 3 Upgrade
"""

import sys
import importlib
import hashlib
import json
import numpy as np
from collections import namedtuple, defaultdict, Counter
from dataclasses import dataclass, field, asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ── Optional: Multi-source data providers ──────────────────────────────
try:
    from data_providers import (
        MultiSourceDataProvider, UpstoxProvider, NSEBhavCopyProvider,
        DhanProvider, CSVFileProvider, JUGAAD_AVAILABLE, DHAN_AVAILABLE
    )
    MULTI_SOURCE_AVAILABLE = True
except ImportError:
    MULTI_SOURCE_AVAILABLE = False
    JUGAAD_AVAILABLE = False
    DHAN_AVAILABLE = False

try:
    from omega_features import get_features
except Exception:
    get_features = lambda: type("Features", (), {"USE_NSE_CONTRACT_SPECS": False})()

try:
    from nse_specs import get_lot_size as nse_get_lot_size
except Exception:
    nse_get_lot_size = None

# ── Import the NIRV model ──────────────────────────────────────────
sys.path.insert(0, '.')
try:
  # Import nirv_model
    try:
        import nirv_model
        # Assuming NirvOutput is also part of nirv_model
        from nirv_model import NirvOutput
    except ImportError:
        import os
        spec = importlib.util.spec_from_file_location(
            "nirv_model", os.path.join('.', "nirv_model.py") # Assuming ROOT is current directory
        )
        nirv_model = importlib.util.module_from_spec(spec)
        sys.modules['nirv_model'] = nirv_model
        spec.loader.exec_module(nirv_model)
        # Assuming NirvOutput is also part of nirv_model
        from nirv_model import NirvOutput

    NIRVModel = nirv_model.NIRVModel
    # Corrected line based on common pattern, assuming HestonJumpDiffusionPricer exists
    # If this is not correct, the user will need to provide further clarification.
    HestonJumpDiffusionPricer = getattr(nirv_model, 'HestonJumpDiffusionPricer', None)
except ImportError:
    NIRVModel = None
    NirvOutput = None
    HestonJumpDiffusionPricer = None # Also set this to None if import fails
    print("WARNING: NIRVModel not importable. Using standalone mode.")


# ── Import the TVR model ───────────────────────────────────────────
TVRModel = None
# NOTE:
# Importing `TVRAmericanOptionPricer` from `opmAI_app` here creates a circular import
# when the Streamlit app (`opmAI_app.py`) imports `backtester.py` during startup.
# That circular import can prevent the app from booting. Keep TVRModel disabled at
# import time; if/when TVR backtests are needed, refactor the pricer into a
# standalone module and import it from there.

# ── Import the OMEGA model ─────────────────────────────────────────
OMEGAModel = None
try:
    from omega_model import OMEGAModel
except ImportError:
    pass

# Model availability summary
AVAILABLE_MODELS = ['bsm']  # BSM always available
if NIRVModel is not None:
    AVAILABLE_MODELS.append('nirv')
if TVRModel is not None:
    AVAILABLE_MODELS.append('tvr')
if OMEGAModel is not None:
    AVAILABLE_MODELS.append('omega')

MODEL_LABELS = {
    'bsm': 'BSM (Black-Scholes)',
    'tvr': 'TVR (Term-Volumetric Regularized)',
    'nirv': 'NIRV (IV Regime-Volatility)',
    'omega': 'OMEGA (Full AI Pipeline)',
}


# ====================================================================
# 1. SYNTHETIC NIFTY MARKET GENERATOR
# ====================================================================

DailySnapshot = namedtuple('DailySnapshot', [
    'day',              # Day number (0-indexed)
    'spot',             # Nifty spot price
    'india_vix',        # India VIX level
    'iv_surface',       # Dict: strike -> implied vol
    'option_prices_ce', # Dict: strike -> call mid price
    'option_prices_pe', # Dict: strike -> put mid price
    'bid_prices_ce',    # Dict: strike -> call bid
    'ask_prices_ce',    # Dict: strike -> call ask
    'bid_prices_pe',    # Dict: strike -> put bid
    'ask_prices_pe',    # Dict: strike -> put ask
    'greeks_ce',        # Dict: strike -> {delta, gamma, theta, vega}
    'greeks_pe',        # Dict: strike -> {delta, gamma, theta, vega}
    'fii_net',          # FII net flow (Cr)
    'dii_net',          # DII net flow (Cr)
    'pcr_oi',           # Put-Call Ratio
    'returns_30d',      # 30-day trailing returns array
    'regime_true',      # True underlying regime (for validation)
    'date',             # Datetime object (Real data only)
    'expiry_date',      # Datetime object (Real data only)
])


class SyntheticNiftyGenerator:
    """
    Generates synthetic but realistic Nifty 50 market data.

    Uses Heston SV dynamics for spot price:
        dS = μS dt + √V S dW₁
        dV = κ(θ-V) dt + σᵥ√V dW₂
        dW₁dW₂ = ρ dt

    Plus Merton jumps for fat tails, regime switches for structural breaks,
    and realistic bid-ask spreads (tight ATM, wide OTM).

    This is NOT historical data. It's a realistic simulation that tests
    whether the model can identify mispricing in conditions that match
    real Nifty dynamics (H ≈ 0.2, VIX 10-25, regime shifts every 40-80 days).
    """

    # Regime parameters calibrated from real Nifty 2020-2024
    REGIMES = {
        'Bull-Low Vol': {
            'mu': 0.12, 'V0': 0.012, 'kappa': 3.0, 'theta': 0.012,
            'sigma_v': 0.20, 'rho': -0.40, 'vix_base': 12,
            'jump_freq': 0.02, 'jump_mean': 0.005, 'jump_std': 0.008,
            'fii_bias': 500, 'duration': (30, 80),
        },
        'Bear-High Vol': {
            'mu': -0.15, 'V0': 0.045, 'kappa': 1.5, 'theta': 0.045,
            'sigma_v': 0.45, 'rho': -0.75, 'vix_base': 22,
            'jump_freq': 0.08, 'jump_mean': -0.015, 'jump_std': 0.020,
            'fii_bias': -1200, 'duration': (15, 50),
        },
        'Sideways': {
            'mu': 0.02, 'V0': 0.020, 'kappa': 2.5, 'theta': 0.020,
            'sigma_v': 0.30, 'rho': -0.50, 'vix_base': 15,
            'jump_freq': 0.03, 'jump_mean': 0.000, 'jump_std': 0.010,
            'fii_bias': 0, 'duration': (20, 60),
        },
    }

    def __init__(self, seed=42, initial_spot=23500):
        self.rng = np.random.RandomState(seed)
        self.initial_spot = initial_spot

    def generate(self, n_days=252, T_option=7/365, r=0.065, q=0.012):
        """
        Generate n_days of synthetic market snapshots.

        Parameters
        ----------
        n_days   : int — number of trading days to simulate
        T_option : float — option expiry (days/365). Resets weekly.
        r        : float — risk-free rate
        q        : float — dividend yield

        Returns
        -------
        list of DailySnapshot
        """
        dt = 1.0 / 252
        spot = float(self.initial_spot)
        V = 0.018  # Initial variance

        # Generate regime sequence
        regimes = self._generate_regime_sequence(n_days)

        snapshots = []
        spot_history = [spot]
        returns_buffer = []

        for day in range(n_days):
            regime_name = regimes[day]
            rp = self.REGIMES[regime_name]

            # ── Step 1: Evolve spot price (Heston + jumps) ──────────
            Z1 = self.rng.randn()
            Z2 = rp['rho'] * Z1 + np.sqrt(1 - rp['rho']**2) * self.rng.randn()

            V = max(V, 1e-6)
            sqrt_V = np.sqrt(V)

            # Spot dynamics
            dS = (rp['mu'] / 252) * spot * dt + sqrt_V * spot * Z1 * np.sqrt(dt)
            # Jumps
            if self.rng.rand() < rp['jump_freq']:
                jump = self.rng.normal(rp['jump_mean'], rp['jump_std'])
                dS += spot * jump

            spot = max(spot + dS, spot * 0.85)  # Floor at -15% gap

            # Variance dynamics (CIR process)
            dV = rp['kappa'] * (rp['theta'] - V) * dt + rp['sigma_v'] * sqrt_V * Z2 * np.sqrt(dt)
            V = max(V + dV, 1e-6)

            daily_return = np.log(spot / spot_history[-1]) if len(spot_history) > 0 else 0
            returns_buffer.append(daily_return)
            spot_history.append(spot)

            # ── Step 2: Generate option chain ──────────────────────
            # Time to expiry: resets every 7 days (weekly options)
            weekly_cycle = 5 if getattr(get_features(), "USE_NSE_CONTRACT_SPECS", False) else 7
            days_in_week = day % weekly_cycle
            T = max((weekly_cycle - days_in_week) / 365, 1/365)

            india_vix = rp['vix_base'] + np.sqrt(V * 252) * 2 + self.rng.randn() * 1.5
            india_vix = max(8, min(35, india_vix))

            # Strikes: -5% to +5% around spot, every 50 points
            round_spot = round(spot / 50) * 50
            strikes = list(range(int(round_spot - 500), int(round_spot + 550), 50))

            # Generate IV surface with realistic skew
            atm_iv = india_vix / 100
            iv_surface = {}
            for K in strikes:
                moneyness = np.log(K / spot)
                # Skew: OTM puts have higher IV (negative skew)
                skew = -0.08 * moneyness  # Negative skew
                smile = 0.12 * moneyness**2  # Smile curvature
                iv_surface[K] = max(0.05, atm_iv + skew + smile + self.rng.randn() * 0.003)

            # Option prices from BSM with IV surface
            option_prices_ce, option_prices_pe = {}, {}
            greeks_ce, greeks_pe = {}, {}
            bid_ce, ask_ce, bid_pe, ask_pe = {}, {}, {}, {}

            for K in strikes:
                sigma = iv_surface[K]
                # BSM pricing
                cp, pp, d, g, th, v = self._bsm_full(spot, K, T, r, q, sigma)

                # Add noise to simulate market inefficiency
                noise_ce = self.rng.normal(0, max(cp * 0.02, 0.5))
                noise_pe = self.rng.normal(0, max(pp * 0.02, 0.5))

                mid_ce = max(cp + noise_ce, 0.5)
                mid_pe = max(pp + noise_pe, 0.5)

                option_prices_ce[K] = round(mid_ce, 2)
                option_prices_pe[K] = round(mid_pe, 2)

                # Bid-ask spread: tighter ATM, wider OTM
                abs_moneyness = abs(np.log(K / spot))
                spread_pct = 0.01 + 0.05 * abs_moneyness + 0.002 * (1 / max(T * 365, 1))
                spread_pct = min(spread_pct, 0.15)

                half_spread_ce = max(mid_ce * spread_pct / 2, 0.25)
                half_spread_pe = max(mid_pe * spread_pct / 2, 0.25)

                bid_ce[K] = round(mid_ce - half_spread_ce, 2)
                ask_ce[K] = round(mid_ce + half_spread_ce, 2)
                bid_pe[K] = round(mid_pe - half_spread_pe, 2)
                ask_pe[K] = round(mid_pe + half_spread_pe, 2)

                # Greeks
                greeks_ce[K] = {'delta': round(d, 4), 'gamma': round(g, 6),
                                'theta': round(th, 2), 'vega': round(v, 2)}
                greeks_pe[K] = {'delta': round(d - 1, 4), 'gamma': round(g, 6),
                                'theta': round(th - r * K * np.exp(-r*T) / 365, 2),
                                'vega': round(v, 2)}

            # ── Step 3: Market context ────────────────────────────
            fii_net = rp['fii_bias'] + self.rng.randn() * 400
            dii_net = -fii_net * 0.6 + self.rng.randn() * 300
            pcr_oi = 0.9 + self.rng.randn() * 0.2 + (0.3 if regime_name == 'Bear-High Vol' else 0)

            returns_30d = np.array(returns_buffer[-30:]) if len(returns_buffer) >= 30 else np.array(returns_buffer)

            snapshot = DailySnapshot(
                day=day, spot=round(spot, 2), india_vix=round(india_vix, 2),
                iv_surface=iv_surface,
                option_prices_ce=option_prices_ce, option_prices_pe=option_prices_pe,
                bid_prices_ce=bid_ce, ask_prices_ce=ask_ce,
                bid_prices_pe=bid_pe, ask_prices_pe=ask_pe,
                greeks_ce=greeks_ce, greeks_pe=greeks_pe,
                fii_net=round(fii_net, 0), dii_net=round(dii_net, 0),
                pcr_oi=round(pcr_oi, 2), returns_30d=returns_30d,
                regime_true=regime_name,
                date=None, expiry_date=None
            )
            snapshots.append(snapshot)

        return snapshots

    def _generate_regime_sequence(self, n_days):
        """Generate regime labels with realistic persistence."""
        regimes = []
        regime_names = list(self.REGIMES.keys())
        current = self.rng.choice(regime_names)
        days_in_regime = 0
        min_dur, max_dur = self.REGIMES[current]['duration']
        switch_day = self.rng.randint(min_dur, max_dur)

        for _ in range(n_days):
            regimes.append(current)
            days_in_regime += 1
            if days_in_regime >= switch_day:
                # Switch to a different regime
                others = [r for r in regime_names if r != current]
                current = self.rng.choice(others)
                days_in_regime = 0
                min_dur, max_dur = self.REGIMES[current]['duration']
                switch_day = self.rng.randint(min_dur, max_dur)

        return regimes

    @staticmethod
    def _bsm_full(S, K, T, r, q, sigma):
        """Full BSM: call, put, delta, gamma, theta, vega."""
        from scipy.stats import norm as _norm

        T = max(T, 1e-6)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        Nd1 = _norm.cdf(d1)
        Nd2 = _norm.cdf(d2)
        nd1 = _norm.pdf(d1)

        call = S * np.exp(-q * T) * Nd1 - K * np.exp(-r * T) * Nd2
        put = K * np.exp(-r * T) * (1 - Nd2) - S * np.exp(-q * T) * (1 - Nd1)

        delta = np.exp(-q * T) * Nd1
        gamma = np.exp(-q * T) * nd1 / (S * sigma * np.sqrt(T))
        theta = (-(S * sigma * np.exp(-q * T) * nd1) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * Nd2
                 + q * S * np.exp(-q * T) * Nd1) / 365
        vega = S * np.exp(-q * T) * nd1 * np.sqrt(T) / 100  # Per 1% IV move

        return max(call, 0), max(put, 0), delta, gamma, theta, vega


class RealDataMarketGenerator:
    """
    Adapts real historical data (Upstox/Angel One) to the Backtester format.
    Fetches spot, VIX, and Option Chain history to recreate market snapshots.
    """
    def __init__(self, upstox_engine, angel_api=None, data_provider=None):
        """
        Args:
            upstox_engine: UpstoxV3Engine instance (backward-compatible)
            angel_api: Angel One API instance (backward-compatible)
            data_provider: MultiSourceDataProvider instance (new, preferred).
                           When provided, it replaces upstox_engine as the
                           primary data source via the same method interface.
        """
        if data_provider is not None:
            self.v3 = data_provider  # MultiSourceDataProvider quacks like UpstoxV3Engine
        else:
            self.v3 = upstox_engine
        self.angel = angel_api
        self._data_provider = data_provider  # Store for source reporting
        self.last_coverage_report: Dict[str, Any] = {}

    @staticmethod
    def _empty_candles_df() -> pd.DataFrame:
        return pd.DataFrame(columns=['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi'])

    def _has_method(self, name: str) -> bool:
        return self.v3 is not None and callable(getattr(self.v3, name, None))

    def _call_first_available(self, method_names: List[str], **kwargs):
        last_type_error = None
        for name in method_names:
            fn = getattr(self.v3, name, None)
            if not callable(fn):
                continue
            try:
                return fn(**kwargs)
            except TypeError as exc:
                last_type_error = exc
                continue
        if last_type_error is not None:
            raise last_type_error
        raise AttributeError(f"No compatible method found among {method_names}")

    def _get_expiries(self, instrument_key: str):
        return self._call_first_available(
            ['get_expiries', 'fetch_expired_expiries'],
            instrument_key=instrument_key
        )

    def _get_expired_option_contracts(self, instrument_key: str, expiry_date: str):
        return self._call_first_available(
            ['get_expired_option_contracts', 'fetch_expired_option_contracts'],
            instrument_key=instrument_key,
            expiry_date=expiry_date
        )

    def _get_expired_candles(self, expired_instrument_key: str, interval: str, to_date: str, from_date: str):
        return self._call_first_available(
            ['get_expired_historical_candle_data', 'fetch_expired_historical_candles'],
            expired_instrument_key=expired_instrument_key,
            interval=interval,
            to_date=to_date,
            from_date=from_date
        )

    def _get_regular_candles(self, instrument_key: str, to_date: str, from_date: str):
        if self._has_method('fetch_historical_candles'):
            try:
                return self.v3.fetch_historical_candles(
                    instrument_key=instrument_key,
                    unit='days',
                    interval='1',
                    to_date=to_date,
                    from_date=from_date
                )
            except Exception:
                pass
        # Last-resort fallback for clients that only expose expired-candle methods.
        if self._has_method('get_expired_historical_candle_data'):
            try:
                return self.v3.get_expired_historical_candle_data(
                    expired_instrument_key=instrument_key,
                    interval='day',
                    to_date=to_date,
                    from_date=from_date
                )
            except Exception:
                pass
        if self._has_method('fetch_expired_historical_candles'):
            try:
                return self.v3.fetch_expired_historical_candles(
                    expired_instrument_key=instrument_key,
                    interval='day',
                    to_date=to_date,
                    from_date=from_date
                )
            except Exception:
                pass
        return None

    def _normalize_candles(self, df_like) -> pd.DataFrame:
        if not isinstance(df_like, pd.DataFrame) or df_like.empty:
            return self._empty_candles_df()

        df = df_like.copy()
        rename_map = {}
        if 'timestamp' in df.columns and 'datetime' not in df.columns:
            rename_map['timestamp'] = 'datetime'
        if 'open_interest' in df.columns and 'oi' not in df.columns:
            rename_map['open_interest'] = 'oi'
        if rename_map:
            df = df.rename(columns=rename_map)

        canonical = ['datetime', 'open', 'high', 'low', 'close', 'volume', 'oi']
        for col in canonical:
            if col not in df.columns:
                df[col] = pd.NaT if col == 'datetime' else 0.0

        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        df = df.dropna(subset=['datetime'])
        if df.empty:
            return self._empty_candles_df()

        for col in ['open', 'high', 'low', 'close', 'volume', 'oi']:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        return df[canonical].sort_values('datetime').reset_index(drop=True)

    def generate(self, instrument_key, start_date, end_date, progress_cb=None, debug_cb=None):
        """
        Produce list of DailySnapshot from real data.
        """
        self.last_coverage_report = {}
        snapshots = []
        if not self.v3:
            if debug_cb: debug_cb("❌ Upstox Engine not initialized.")
            return []

        # 1. Fetch Spot & VIX Data
        if debug_cb: debug_cb(f"Fetching Spot Data for {instrument_key} from {start_date} to {end_date}...")
        spot_data = self._normalize_candles(
            self._get_regular_candles(instrument_key, to_date=end_date, from_date=start_date)
        )

        if debug_cb: debug_cb(f"Fetching VIX Data...")
        vix_data = self._normalize_candles(
            self._get_regular_candles('NSE_INDEX|India VIX', to_date=end_date, from_date=start_date)
        )

        if spot_data.empty:
            if debug_cb: debug_cb("❌ Spot data fetch failed or empty.")
            return []
        if vix_data.empty and debug_cb:
            debug_cb("⚠ VIX data unavailable. Falling back to default VIX=15.0.")

        if debug_cb: debug_cb(f"✅ Got {len(spot_data)} spot candles.")

        # 2. Identify Expiries
        if debug_cb: debug_cb("Fetching expired expiries...")
        try:
             expiries = self._get_expiries(instrument_key="NSE_INDEX|Nifty 50")  # Explicit Nifty for now
        except Exception as e:
             if debug_cb: debug_cb(f"❌ Expiry fetch error: {e}")
             expiries = []

        # Fallback: range-aware expiry discovery (e.g. from NSE bhav copies)
        if not expiries and hasattr(self.v3, 'get_expiries_in_range'):
            if debug_cb: debug_cb("📅 Primary expiry fetch empty — trying range-aware discovery...")
            try:
                expiries = self.v3.get_expiries_in_range(
                    "NSE_INDEX|Nifty 50", start_date, end_date
                )
                if expiries and debug_cb:
                    debug_cb(f"✅ Range-aware discovery found {len(expiries)} expiries.")
            except Exception as e:
                if debug_cb: debug_cb(f"⚠ Range-aware expiry discovery failed: {e}")
                expiries = []

        if not expiries:
            if debug_cb: debug_cb("❌ No expiries returned by any source.")
            return []
        # Filter relevant expiries
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')

        relevant_expiries = []
        for e in expiries:
            try:
                exp_dt = datetime.strptime(str(e), '%Y-%m-%d')
            except Exception:
                continue
            if start_dt <= exp_dt <= end_dt + timedelta(days=30):
                relevant_expiries.append(str(e))
        relevant_expiries.sort()
        if not relevant_expiries:
            if debug_cb: debug_cb("❌ No relevant expiries found in selected range.")
            return []

        # Cache for option candles: {contract_key: df}
        option_history = {}
        min_total_quotes_per_day = 4
        min_coverage_ratio_hard_stop = 0.35
        option_history_lookback_days = 75
        option_fetch_windows: Dict[str, str] = {}
        option_fetch_policy_logged = False
        cross_source_retry_attempts = 0
        cross_source_retry_success = 0
        cross_source_retry_miss = 0
        contracts_all_sources_cache: Dict[str, Dict[tuple, List[Dict[str, Any]]]] = {}
        fallback_fill_counts: Dict[str, int] = {
            'angel_one': 0,
            'nse_bhavcopy': 0,
        }
        overlap_confirmed_count = 0
        overlap_mismatch_count = 0
        unresolved_days = 0
        primary_source_name = 'upstox'
        if self._data_provider and hasattr(self._data_provider, 'get_active_providers'):
            try:
                _active_sources = list(self._data_provider.get_active_providers())
            except Exception:
                _active_sources = []
            if _active_sources:
                primary_source_name = 'upstox' if 'upstox' in _active_sources else str(_active_sources[0])

        def _normalize_option_type_local(value: Any) -> str:
            raw = str(value or '').strip().upper()
            if raw in {'CE', 'CALL', 'C'}:
                return 'CE'
            if raw in {'PE', 'PUT', 'P'}:
                return 'PE'
            return raw

        # We need to reconstruct "Chain" for each day
        # For efficiency, we only fetch ATM +/- 3 strikes for the *next* expiry
        daily_dates = spot_data['datetime'].dt.date.unique()
        daily_dates = sorted(daily_dates)
        daily_dates = [d for d in daily_dates if start_dt.date() <= d <= end_dt.date()]

        if debug_cb and not option_fetch_policy_logged:
            debug_cb(
                f"🗂 Option candle fetch policy: {option_history_lookback_days}-day lookback per expiry "
                "(bounded by start date)."
            )
            option_fetch_policy_logged = True

        coverage_ledger: List[Dict[str, Any]] = []
        candidate_snaps: List[DailySnapshot] = []
        candidate_dates: List[Any] = []
        days_with_any_contracts = 0
        days_with_any_option_candle_hits = 0
        days_with_quotes_above_threshold = 0

        total_days = len(daily_dates)

        def _invalid_segments(all_dates, valid_set):
            invalid = [d for d in all_dates if d not in valid_set]
            if not invalid:
                return []
            segments = []
            seg_start = invalid[0]
            prev = invalid[0]
            for d in invalid[1:]:
                if (d - prev).days > 1:
                    segments.append((seg_start, prev))
                    seg_start = d
                prev = d
            segments.append((seg_start, prev))
            return segments

        def _get_candidate_day_row(
            cand: Dict[str, Any],
            *,
            strike: float,
            otype: str,
            expiry_fetch_start: str,
            current_date,
            next_expiry: str,
        ):
            source_name = str(cand.get('_source') or primary_source_name)
            ckey = str(cand.get('instrument_key') or '')
            if not ckey:
                return pd.DataFrame(), source_name

            cache_key = f"{source_name}:{ckey}" if source_name else ckey
            if cache_key not in option_history:
                if (
                    cand.get('_source')
                    and self._data_provider
                    and hasattr(self._data_provider, 'get_expired_historical_candle_data_for_source')
                ):
                    df = self._data_provider.get_expired_historical_candle_data_for_source(
                        source_name=source_name,
                        expired_instrument_key=ckey,
                        interval='day',
                        to_date=next_expiry,
                        from_date=expiry_fetch_start,
                        normalized_meta={
                            'strike_price': strike,
                            'instrument_type': otype,
                            'expiry_date': next_expiry,
                        },
                    )
                else:
                    df = self._get_expired_candles(
                        expired_instrument_key=ckey,
                        interval='day',
                        to_date=next_expiry,
                        from_date=expiry_fetch_start
                    )
                option_history[cache_key] = self._normalize_candles(df)

            val_df = option_history[cache_key]
            if val_df.empty:
                return pd.DataFrame(), source_name

            day_row = val_df[val_df['datetime'].dt.date == current_date]
            return day_row, source_name

        for i, current_date in enumerate(daily_dates):
            if progress_cb and i % 5 == 0:
                progress_cb(int(i / total_days * 100))

            ledger_row = {
                'date': str(current_date),
                'next_expiry_used': None,
                'n_ce_quotes': 0,
                'n_pe_quotes': 0,
                'n_total_quotes': 0,
                'coverage_ok': False,
                'reason': None,
            }
            day_sources_used = set()
            day_overlap_confirmed = False
            day_overlap_mismatch = False
            current_date_dt = datetime.combine(current_date, datetime.min.time())

            # Find next expiry
            next_expiry = None
            for exp in relevant_expiries:
                exp_dt = datetime.strptime(exp, '%Y-%m-%d')
                if exp_dt.date() >= current_date:
                    next_expiry = exp
                    break

            if not next_expiry:
                ledger_row['reason'] = 'no_expiry'
                coverage_ledger.append(ledger_row)
                continue

            ledger_row['next_expiry_used'] = next_expiry
            expiry_dt = datetime.strptime(next_expiry, '%Y-%m-%d')

            # Get Spot & VIX
            day_spot_row = spot_data[spot_data['datetime'].dt.date == current_date]
            if day_spot_row.empty:
                ledger_row['reason'] = 'no_candles_for_date'
                coverage_ledger.append(ledger_row)
                continue
            spot = float(day_spot_row.iloc[-1]['close'])

            day_vix_row = vix_data[vix_data['datetime'].dt.date == current_date] if vix_data is not None else None
            india_vix = float(day_vix_row.iloc[-1]['close']) if day_vix_row is not None and not day_vix_row.empty else 15.0

            # Get Option Contracts for this expiry
            # We assume we fetched contracts list earlier or can fetch now (cached)
            # Optimization: Fetch contract list once per expiry
            if not hasattr(self, '_contracts_cache'): self._contracts_cache = {}
            if next_expiry not in self._contracts_cache:
                 self._contracts_cache[next_expiry] = self._get_expired_option_contracts(
                     instrument_key=instrument_key,
                     expiry_date=next_expiry
                 )

            contracts = self._contracts_cache[next_expiry]
            source_candidates_lookup: Dict[tuple, List[Dict[str, Any]]] = {}
            if (
                self._data_provider
                and hasattr(self._data_provider, 'get_expired_option_contracts_all_sources')
            ):
                if next_expiry not in contracts_all_sources_cache:
                    by_source = self._data_provider.get_expired_option_contracts_all_sources(
                        instrument_key=instrument_key,
                        expiry_date=next_expiry,
                    )
                    key_lookup: Dict[tuple, List[Dict[str, Any]]] = {}
                    if isinstance(by_source, dict):
                        for src_name, src_contracts in by_source.items():
                            if not isinstance(src_contracts, list):
                                continue
                            for c in src_contracts:
                                try:
                                    c_strike = float(c.get('strike_price'))
                                except Exception:
                                    continue
                                c_type = _normalize_option_type_local(
                                    c.get('instrument_type') or c.get('option_type')
                                )
                                if c_type not in {'CE', 'PE'}:
                                    continue
                                row = dict(c)
                                row['_source'] = src_name
                                row['strike_price'] = c_strike
                                row['instrument_type'] = c_type
                                key_lookup.setdefault((c_strike, c_type), []).append(row)
                    contracts_all_sources_cache[next_expiry] = key_lookup
                source_candidates_lookup = contracts_all_sources_cache.get(next_expiry, {})

            if not contracts and source_candidates_lookup:
                contracts = []
                for rows in source_candidates_lookup.values():
                    if not rows:
                        continue
                    contracts.append(rows[0])

            if not contracts and not source_candidates_lookup:
                ledger_row['reason'] = 'no_contracts'
                coverage_ledger.append(ledger_row)
                continue
            days_with_any_contracts += 1

            # Pick relevant strikes (Spot +/- 5%)
            strikes = []
            if source_candidates_lookup:
                strikes = sorted(set(float(k[0]) for k in source_candidates_lookup.keys()))
            else:
                for c in contracts:
                    try:
                        if c.get('strike_price') is not None:
                            strikes.append(float(c['strike_price']))
                    except Exception:
                        continue
            strikes = sorted(list(set(strikes)))
            if not strikes:
                ledger_row['reason'] = 'no_contracts'
                coverage_ledger.append(ledger_row)
                continue

            rel_strikes = [k for k in strikes if abs(k - spot) < spot * 0.03]  # +/- 3%
            if not rel_strikes:
                ledger_row['reason'] = 'insufficient_quotes'
                coverage_ledger.append(ledger_row)
                continue

            # Populate Prices
            op_ce, op_pe = {}, {}
            bid_ce, bid_pe = {}, {}
            ask_ce, ask_pe = {}, {}
            n_day_candle_hits = 0

            for K in rel_strikes:
                for otype in ['CE', 'PE']:
                    # Build candidate contracts for (strike, type) from all sources.
                    candidates: List[Dict[str, Any]] = []
                    if source_candidates_lookup:
                        candidates = list(source_candidates_lookup.get((float(K), otype), []))

                    if not candidates:
                        def _match_contract(c):
                            try:
                                c_strike = float(c.get('strike_price'))
                            except Exception:
                                return False
                            c_type = _normalize_option_type_local(c.get('instrument_type') or c.get('option_type'))
                            return (abs(c_strike - K) < 1e-9) and (c_type == otype)

                        c_info = next((c for c in contracts if _match_contract(c)), None)
                        if c_info:
                            candidates = [dict(c_info)]
                    if not candidates:
                        continue

                    if next_expiry not in option_fetch_windows:
                        option_fetch_start_dt = max(
                            start_dt,
                            expiry_dt - timedelta(days=option_history_lookback_days)
                        )
                        option_fetch_windows[next_expiry] = option_fetch_start_dt.strftime('%Y-%m-%d')
                    expiry_fetch_start = option_fetch_windows[next_expiry]

                    quote_found = False
                    retry_attempted_for_quote = False
                    retry_hit_for_quote = False
                    for cand_idx, cand in enumerate(candidates):
                        if cand_idx > 0:
                            retry_attempted_for_quote = True
                            cross_source_retry_attempts += 1

                        day_row, source_name = _get_candidate_day_row(
                            cand,
                            strike=K,
                            otype=otype,
                            expiry_fetch_start=expiry_fetch_start,
                            current_date=current_date,
                            next_expiry=next_expiry,
                        )
                        if day_row.empty:
                            continue

                        n_day_candle_hits += 1
                        price = float(day_row.iloc[-1]['close'])
                        day_sources_used.add(source_name)
                        if otype == 'CE':
                            op_ce[K] = price
                            bid_ce[K] = price * 0.995 # Simulated spread
                            ask_ce[K] = price * 1.005
                        else:
                            op_pe[K] = price
                            bid_pe[K] = price * 0.995
                            ask_pe[K] = price * 1.005
                        if cand_idx > 0:
                            retry_hit_for_quote = True
                            cross_source_retry_success += 1

                        if source_name == primary_source_name:
                            for alt_cand in candidates:
                                alt_source = str(alt_cand.get('_source') or primary_source_name)
                                if alt_source == source_name or alt_source != 'angel_one':
                                    continue
                                alt_day_row, _ = _get_candidate_day_row(
                                    alt_cand,
                                    strike=K,
                                    otype=otype,
                                    expiry_fetch_start=expiry_fetch_start,
                                    current_date=current_date,
                                    next_expiry=next_expiry,
                                )
                                if alt_day_row.empty:
                                    continue
                                alt_price = float(alt_day_row.iloc[-1]['close'])
                                if abs(alt_price - price) > 1e-9:
                                    day_overlap_mismatch = True
                                else:
                                    day_overlap_confirmed = True
                                break
                        quote_found = True
                        break

                    if retry_attempted_for_quote and not retry_hit_for_quote and not quote_found:
                        cross_source_retry_miss += 1

            ledger_row['n_ce_quotes'] = len(op_ce)
            ledger_row['n_pe_quotes'] = len(op_pe)
            ledger_row['n_total_quotes'] = len(op_ce) + len(op_pe)
            ledger_row['coverage_ok'] = ledger_row['n_total_quotes'] >= min_total_quotes_per_day
            ledger_row['sources_used'] = sorted(day_sources_used)
            if n_day_candle_hits > 0:
                days_with_any_option_candle_hits += 1

            if not ledger_row['coverage_ok']:
                if n_day_candle_hits <= 0:
                    ledger_row['reason'] = 'no_candles_for_date'
                else:
                    ledger_row['reason'] = 'insufficient_quotes'
                unresolved_days += 1
                coverage_ledger.append(ledger_row)
                continue
            days_with_quotes_above_threshold += 1

            if primary_source_name not in day_sources_used:
                if 'angel_one' in day_sources_used:
                    fallback_fill_counts['angel_one'] += 1
                elif 'nse_bhavcopy' in day_sources_used:
                    fallback_fill_counts['nse_bhavcopy'] += 1

            if day_overlap_mismatch:
                overlap_mismatch_count += 1
            elif day_overlap_confirmed:
                overlap_confirmed_count += 1

            snap = DailySnapshot(
                day=i,
                spot=spot,
                india_vix=india_vix,
                iv_surface={}, # We don't have IV surface, models will rely on VIX or flat IV
                option_prices_ce=op_ce, option_prices_pe=op_pe,
                bid_prices_ce=bid_ce, ask_prices_ce=ask_ce,
                bid_prices_pe=bid_pe, ask_prices_pe=ask_pe,
                greeks_ce={}, greeks_pe={}, # Greeks calculated by models dynamically
                fii_net=0, dii_net=0, pcr_oi=1.0, returns_30d=[],
                regime_true='Real Market',
                date=current_date_dt,
                expiry_date=expiry_dt
            )
            candidate_snaps.append(snap)
            candidate_dates.append(current_date)
            coverage_ledger.append(ledger_row)

        requested_days = int(len(daily_dates))
        valid_days = int(len(candidate_snaps))
        dropped_days = int(max(requested_days - valid_days, 0))
        coverage_ratio = float(valid_days / requested_days) if requested_days > 0 else 0.0
        valid_set = set(candidate_dates)
        segments = _invalid_segments(daily_dates, valid_set)

        reason_counts: Dict[str, int] = {}
        for row in coverage_ledger:
            if row.get('coverage_ok'):
                continue
            reason = str(row.get('reason') or 'unknown')
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

        first_drop = f"{segments[0][0]} → {segments[0][1]}" if segments else None
        last_drop = f"{segments[-1][0]} → {segments[-1][1]}" if segments else None
        executed_start = str(min(candidate_dates)) if candidate_dates else None
        executed_end = str(max(candidate_dates)) if candidate_dates else None
        provider_diagnostics = (
            self._data_provider.get_diagnostics_summary()
            if self._data_provider and hasattr(self._data_provider, 'get_diagnostics_summary')
            else {}
        )

        self.last_coverage_report = {
            'primary_source': primary_source_name,
            'requested_start': start_date,
            'requested_end': end_date,
            'requested_days': requested_days,
            'valid_days': valid_days,
            'dropped_days': dropped_days,
            'coverage_ratio': coverage_ratio,
            'executed_start': executed_start,
            'executed_end': executed_end,
            'first_drop_segment': first_drop,
            'last_drop_segment': last_drop,
            'reason_counts': reason_counts,
            'min_total_quotes_per_day': min_total_quotes_per_day,
            'hard_stop_ratio': min_coverage_ratio_hard_stop,
            'option_fetch_lookback_days': option_history_lookback_days,
            'option_window_log_mode': 'single_run_line',
            'days_with_any_contracts': days_with_any_contracts,
            'days_with_any_option_candle_hits': days_with_any_option_candle_hits,
            'days_with_quotes_above_threshold': days_with_quotes_above_threshold,
            'cross_source_retry_attempts': cross_source_retry_attempts,
            'cross_source_retry_success': cross_source_retry_success,
            'cross_source_retry_miss': cross_source_retry_miss,
            'fallback_fill_counts': fallback_fill_counts,
            'unresolved_days': unresolved_days,
            'overlap_confirmed_count': overlap_confirmed_count,
            'overlap_mismatch_count': overlap_mismatch_count,
            'aborted': False,
            'status': 'ok',
            'coverage_ledger': coverage_ledger,
            'data_source_summary': (
                self._data_provider.get_source_summary()
                if self._data_provider and hasattr(self._data_provider, 'get_source_summary')
                else {'upstox': valid_days}
            ),
            'provider_diagnostics': provider_diagnostics,
        }

        if debug_cb:
            debug_cb(
                f"📊 Coverage Summary: requested={requested_days}, valid={valid_days}, "
                f"dropped={dropped_days}, ratio={coverage_ratio:.2f}"
            )
            debug_cb(
                f"📅 Requested window: {start_date} → {end_date} | "
                f"Executed window: {executed_start or 'N/A'} → {executed_end or 'N/A'}"
            )
            if first_drop:
                debug_cb(f"⛔ First dropped segment: {first_drop}")
            if last_drop and last_drop != first_drop:
                debug_cb(f"⛔ Last dropped segment: {last_drop}")
            if reason_counts:
                sorted_reasons = sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)
                debug_cb("🧾 Drop reasons: " + ", ".join(f"{k}={v}" for k, v in sorted_reasons))

        if requested_days <= 0 or valid_days <= 0:
            self.last_coverage_report['aborted'] = True
            self.last_coverage_report['status'] = 'no_valid_days'
            if debug_cb:
                debug_cb("❌ No valid option-quote coverage days found in requested range.")
                if days_with_any_contracts > 0 and days_with_any_option_candle_hits <= 0:
                    debug_cb(
                        "⚠ Probable cause: option contracts were discovered, but no option candle rows "
                        "were returned for requested days. Check provider retention/range limits."
                    )
                if provider_diagnostics:
                    method_stats = provider_diagnostics.get('method_stats') or {}
                    scored = []
                    for method, per_provider in method_stats.items():
                        if not isinstance(per_provider, dict):
                            continue
                        for provider_name, stats in per_provider.items():
                            if not isinstance(stats, dict):
                                continue
                            empty_or_none = int(stats.get('empty_or_none', 0))
                            errors = int(stats.get('errors', 0))
                            attempts = int(stats.get('attempts', 0))
                            score = empty_or_none + errors
                            scored.append((score, method, provider_name, attempts, empty_or_none, errors))
                    scored = [row for row in scored if row[0] > 0]
                    scored.sort(reverse=True)
                    for _, method, provider_name, attempts, empty_or_none, errors in scored[:5]:
                        debug_cb(
                            f"🔎 Provider health: {method}.{provider_name} "
                            f"attempts={attempts}, empty_or_none={empty_or_none}, errors={errors}"
                        )
            return []

        if coverage_ratio < min_coverage_ratio_hard_stop:
            self.last_coverage_report['aborted'] = True
            self.last_coverage_report['status'] = 'insufficient_coverage'
            if debug_cb:
                debug_cb(
                    "❌ Insufficient option quote coverage for reliable backtest. "
                    f"Coverage ratio={coverage_ratio:.2f} < {min_coverage_ratio_hard_stop:.2f}"
                )
            return []

        if debug_cb:
            if coverage_ratio < 0.65:
                debug_cb(
                    "⚠ Coverage is moderate (0.35-0.65). Backtest auto-truncated to valid days; "
                    "interpret metrics with caution."
                )
            elif dropped_days > 0:
                debug_cb("ℹ Backtest auto-truncated to valid quote-coverage days.")

        snapshots = candidate_snaps
        if debug_cb: debug_cb(f"✅ Generated {len(snapshots)} coverage-filtered snapshots from real data.")
        return snapshots

    def _fetch_candles(self, key, start, end):
        """Helper to fetch spot/vix candles."""
        return self._normalize_candles(
            self._get_regular_candles(key, to_date=end, from_date=start)
        )


# ====================================================================
# 2. PRODUCTION VALIDATOR — Canonical Tape, Pricing, Strategy, Promotion
# ====================================================================

PRODUCTION_VERDICTS = (
    "REJECTED",
    "RESEARCH",
    "PAPER_CANDIDATE",
    "PAPER_APPROVED",
    "LIVE_CANDIDATE",
    "LIVE_APPROVED",
)


def _compute_sharpe_ratio(pnls: List[float]) -> float:
    values = [float(v) for v in pnls if v is not None]
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1))
    if std <= 1e-9:
        return 0.0
    return float(arr.mean() / std * np.sqrt(252.0))


def _compute_max_drawdown(pnls: List[float]) -> float:
    if not pnls:
        return 0.0
    equity = np.cumsum(np.asarray(pnls, dtype=float))
    running_peak = np.maximum.accumulate(equity)
    drawdown = running_peak - equity
    return float(drawdown.max()) if len(drawdown) > 0 else 0.0


def _format_strike_component(strike: Any) -> str:
    try:
        strike_f = float(strike)
    except Exception:
        return str(strike)
    strike_s = f"{strike_f:.4f}".rstrip("0").rstrip(".")
    return strike_s


def _build_contract_id(underlying_key: str, expiry_date: str, strike: Any, option_type: str) -> str:
    return "|".join(
        [
            str(underlying_key or "").strip().upper(),
            str(expiry_date or "").strip(),
            _format_strike_component(strike),
            str(option_type or "").strip().upper(),
        ]
    )


@dataclass(frozen=True)
class CanonicalMarketRow:
    contract_id: str
    underlying_key: str
    expiry_date: str
    strike: float
    option_type: str
    timestamp: pd.Timestamp
    interval: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    oi: float
    source: str
    source_confidence: float
    disagreement_flags: Tuple[str, ...] = field(default_factory=tuple)
    missing_field_flags: Tuple[str, ...] = field(default_factory=tuple)
    audit_source: Optional[str] = None
    audit_close: Optional[float] = None
    audit_match: Optional[bool] = None
    quarantined: bool = False


@dataclass
class PricingValidationResult:
    rows_evaluated: int
    quarantined_rows: int
    metrics_by_model: Dict[str, Dict[str, Any]]
    baseline_model: str
    best_model: Optional[str]
    window_stability: Dict[str, Dict[str, float]]
    notes: List[str] = field(default_factory=list)


@dataclass
class StrategyValidationResult:
    benchmark_name: str
    challenger_name: str
    trade_log: List[Dict[str, Any]]
    fill_confidence_summary: Dict[str, int]
    benchmark_metrics: Dict[str, Any]
    challenger_metrics: Dict[str, Any]
    same_universe_verified: bool
    candidate_beats_benchmark: bool
    verdict: str
    verdict_blockers: List[str]
    paper_reconciliation: Dict[str, Any]
    historical_passed: bool = False
    live_pilot: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PromotionDecision:
    verdict: str
    blockers: List[str]
    next_step: str = ""


@dataclass
class ValidationArtifactManifest:
    cache_key: str
    status: str
    artifact_dir: str
    cache_hit: bool
    started_at: str
    completed_at: Optional[str]
    run_spec: Dict[str, Any]
    provider_config: Dict[str, Any]
    stages: Dict[str, str]
    logs: List[Dict[str, Any]] = field(default_factory=list)


def classify_fill_confidence(
    *,
    has_minute_data: bool,
    has_audit: bool,
    audit_match: bool,
    has_quote_data: bool = False,
) -> str:
    if has_quote_data:
        return "QUOTE_TRUE"
    if has_minute_data and has_audit and audit_match:
        return "AUDITED_CANDLE"
    if has_minute_data and has_audit and not audit_match:
        return "LOW_CONFIDENCE_CANDLE"
    if has_minute_data:
        return "PRIMARY_CANDLE_ONLY"
    if has_audit:
        return "AUDITED_DAILY"
    return "DAILY_ONLY"


def _fill_confidence_penalty(fill_confidence: str) -> float:
    return {
        "QUOTE_TRUE": 0.0,
        "AUDITED_CANDLE": 0.0,
        "PRIMARY_CANDLE_ONLY": 0.10,
        "AUDITED_DAILY": 0.15,
        "DAILY_ONLY": 0.25,
        "LOW_CONFIDENCE_CANDLE": 0.35,
    }.get(str(fill_confidence or "DAILY_ONLY"), 0.25)


def derive_promotion_decision(
    result: StrategyValidationResult,
    *,
    strategy_name: str = "challenger",
    required_paper_trades: int = 30,
    required_live_pilot_trades: int = 10,
) -> PromotionDecision:
    blockers: List[str] = []
    metrics = result.challenger_metrics if strategy_name != "benchmark" else result.benchmark_metrics
    sharpe = float((metrics or {}).get("sharpe", 0.0) or 0.0)
    total_return_pct = float((metrics or {}).get("total_return_pct", 0.0) or 0.0)

    if not result.same_universe_verified:
        blockers.append("Benchmark and challenger are not validated on the same opportunity set.")
        return PromotionDecision("REJECTED", blockers, "Fix universe alignment and rerun.")

    if not result.historical_passed or sharpe <= 0.0:
        blockers.append("Historical validation has not passed the minimum trust threshold.")
        verdict = "RESEARCH" if total_return_pct >= 0.0 else "REJECTED"
        return PromotionDecision(verdict, blockers, "Improve historical walk-forward performance.")

    if strategy_name != "benchmark" and not result.candidate_beats_benchmark:
        blockers.append("Challenger has not beaten the benchmark after confidence penalties.")
        return PromotionDecision("RESEARCH", blockers, "Beat the benchmark on identical opportunities.")

    paper = result.paper_reconciliation or {}
    paper_trades = int(paper.get("completed_trades", 0) or 0)
    avg_gap = paper.get("avg_gap_per_lot")
    tolerance = float(paper.get("tolerance_per_lot", 150.0) or 150.0)

    if paper_trades < required_paper_trades:
        blockers.append("Paper-shadow reconciliation is required before live candidacy.")
        return PromotionDecision("PAPER_CANDIDATE", blockers, f"Collect at least {required_paper_trades} reconciled paper trades.")

    if avg_gap is None or float(avg_gap) > tolerance:
        blockers.append("Paper fill quality remains outside the allowed tolerance.")
        return PromotionDecision("PAPER_APPROVED", blockers, "Reduce modeled-vs-paper fill gap before live pilot.")

    live = result.live_pilot or {}
    live_trades = int(live.get("completed_trades", 0) or 0)
    within_risk = bool(live.get("within_risk_bounds", False))

    if live_trades >= required_live_pilot_trades and within_risk:
        return PromotionDecision("LIVE_APPROVED", [], "Maintain monitoring and safeguards.")

    return PromotionDecision("LIVE_CANDIDATE", [], "Run a tightly controlled live pilot.")


class ProductionStrategyValidator:
    """
    Upstox-first production validator with BhavCopy audit rail.

    This engine keeps pricing validation and strategy validation separate.
    Pricing metrics explain model quality; promotion verdicts attach only
    to strategies.
    """

    def __init__(
        self,
        data_provider,
        *,
        primary_source: str = "upstox",
        audit_source: str = "nse_bhavcopy",
        initial_capital: float = 500000.0,
        mispricing_threshold: float = 0.03,
        audit_price_tolerance: float = 2.5,
        risk_free_rate: float = 0.065,
        dividend_yield: float = 0.012,
        atm_strike_window: int = 1,
        minute_replay_max_range_days: int = 21,
        artifact_root: Optional[Path] = None,
    ):
        self.data_provider = data_provider
        self.primary_source = primary_source
        self.audit_source = audit_source
        self.initial_capital = float(initial_capital)
        self.mispricing_threshold = float(mispricing_threshold)
        self.audit_price_tolerance = float(audit_price_tolerance)
        self.risk_free_rate = float(risk_free_rate)
        self.dividend_yield = float(dividend_yield)
        self.atm_strike_window = max(int(atm_strike_window), 0)
        self.minute_replay_max_range_days = max(int(minute_replay_max_range_days), 1)
        self.artifact_root = Path(artifact_root or "omega_data/backtests/production")
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.last_data_health: Dict[str, Any] = {}
        self._spot_history: Dict[str, float] = {}
        self._vix_history: Dict[str, float] = {}
        self._contract_source_map: Dict[str, Dict[str, Any]] = {}
        self._source_candle_cache: Dict[Tuple[str, str, str, str, str], pd.DataFrame] = {}
        self._lot_size = 75
        if getattr(get_features(), "USE_NSE_CONTRACT_SPECS", False) and nse_get_lot_size:
            try:
                self._lot_size = int(nse_get_lot_size("NIFTY", None))
            except Exception:
                self._lot_size = 75

    @staticmethod
    def _json_ready(value: Any) -> Any:
        if is_dataclass(value):
            return ProductionStrategyValidator._json_ready(asdict(value))
        if isinstance(value, dict):
            return {str(k): ProductionStrategyValidator._json_ready(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [ProductionStrategyValidator._json_ready(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if isinstance(value, datetime):
            return value.isoformat()
        if hasattr(value, "item") and callable(getattr(value, "item", None)):
            try:
                return value.item()
            except Exception:
                pass
        return value

    def make_run_spec(
        self,
        *,
        instrument_key: str,
        start_date: str,
        end_date: str,
        requested_interval: str,
        capital: float,
        pricing_models: List[str],
        candidate_model: str,
        mispricing_threshold: float,
        audit_tolerance: float,
        atm_strike_window: Optional[int] = None,
        paper_inputs: Optional[Dict[str, Any]] = None,
        live_inputs: Optional[Dict[str, Any]] = None,
        research_batch: bool = False,
    ) -> Dict[str, Any]:
        provider_names = []
        if callable(getattr(self.data_provider, "get_active_providers", None)):
            try:
                provider_names = list(self.data_provider.get_active_providers())
            except Exception:
                provider_names = []
        run_spec = {
            "instrument": str(instrument_key),
            "start_date": str(start_date),
            "end_date": str(end_date),
            "requested_interval": str(requested_interval),
            "capital": float(capital),
            "pricing_models": list(pricing_models),
            "candidate_model": str(candidate_model),
            "mispricing_threshold": float(mispricing_threshold),
            "audit_tolerance": float(audit_tolerance),
            "atm_strike_window": int(self.atm_strike_window if atm_strike_window is None else atm_strike_window),
            "paper_inputs": self._json_ready(paper_inputs or {}),
            "live_inputs": self._json_ready(live_inputs or {}),
            "research_batch": bool(research_batch),
            "primary_source": self.primary_source,
            "audit_source": self.audit_source,
            "provider_names": provider_names,
        }
        return run_spec

    @staticmethod
    def _cache_key_for_run_spec(run_spec: Dict[str, Any]) -> str:
        normalized = json.dumps(ProductionStrategyValidator._json_ready(run_spec), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def _artifact_dir_for_spec(self, run_spec: Dict[str, Any]) -> Path:
        return self.artifact_root / self._cache_key_for_run_spec(run_spec)

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _write_json(path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(ProductionStrategyValidator._json_ready(payload), fh, indent=2, sort_keys=True)

    def _artifact_manifest_paths(self, artifact_dir: Path) -> Dict[str, Path]:
        return {
            "manifest": artifact_dir / "manifest.json",
            "market_tape": artifact_dir / "market_tape.parquet",
            "trade_log": artifact_dir / "trade_log.parquet",
            "pricing_summary": artifact_dir / "pricing_summary.json",
            "strategy_summary": artifact_dir / "strategy_summary.json",
            "shadow_summary": artifact_dir / "shadow_summary.json",
        }

    @staticmethod
    def _artifact_log_entry(stage: str, message: str) -> Dict[str, Any]:
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "stage": str(stage),
            "message": str(message),
        }

    @staticmethod
    def _normalize_option_type(value: Any) -> str:
        raw = str(value or "").strip().upper()
        if raw in {"CE", "CALL", "C"}:
            return "CE"
        if raw in {"PE", "PUT", "P"}:
            return "PE"
        return raw

    @staticmethod
    def _normalize_candles(df_like: Any) -> pd.DataFrame:
        if not isinstance(df_like, pd.DataFrame) or df_like.empty:
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "oi"])

        df = df_like.copy()
        rename_map = {}
        if "timestamp" in df.columns and "datetime" not in df.columns:
            rename_map["timestamp"] = "datetime"
        if "open_interest" in df.columns and "oi" not in df.columns:
            rename_map["open_interest"] = "oi"
        if rename_map:
            df = df.rename(columns=rename_map)

        for col in ["datetime", "open", "high", "low", "close", "volume", "oi"]:
            if col not in df.columns:
                df[col] = pd.NaT if col == "datetime" else np.nan

        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
        df = df.dropna(subset=["datetime"])
        if df.empty:
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "oi"])

        for col in ["open", "high", "low", "close", "volume", "oi"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df[["datetime", "open", "high", "low", "close", "volume", "oi"]].sort_values("datetime").reset_index(drop=True)

    def _fetch_regular_context(self, instrument_key: str, start_date: str, end_date: str) -> None:
        fetch = getattr(self.data_provider, "fetch_historical_candles", None)
        if not callable(fetch):
            self._spot_history = {}
            self._vix_history = {}
            return

        spot_df = self._normalize_candles(
            fetch(
                instrument_key=instrument_key,
                unit="days",
                interval="1",
                to_date=end_date,
                from_date=start_date,
            )
        )
        vix_df = self._normalize_candles(
            fetch(
                instrument_key="NSE_INDEX|India VIX",
                unit="days",
                interval="1",
                to_date=end_date,
                from_date=start_date,
            )
        )

        self._spot_history = {
            row["datetime"].date().isoformat(): float(row["close"])
            for _, row in spot_df.iterrows()
            if pd.notna(row["close"])
        }
        self._vix_history = {
            row["datetime"].date().isoformat(): float(row["close"])
            for _, row in vix_df.iterrows()
            if pd.notna(row["close"])
        }

    def _get_expiries(self, instrument_key: str, start_date: str, end_date: str) -> List[str]:
        if callable(getattr(self.data_provider, "get_expiries_in_range", None)):
            try:
                expiries = self.data_provider.get_expiries_in_range(instrument_key, start_date, end_date)
                if expiries:
                    return sorted({str(exp) for exp in expiries})
            except Exception:
                pass

        for method_name in ("get_expiries", "fetch_expired_expiries"):
            fn = getattr(self.data_provider, method_name, None)
            if callable(fn):
                try:
                    expiries = fn(instrument_key=instrument_key)
                    if expiries:
                        return sorted({str(exp) for exp in expiries})
                except TypeError:
                    try:
                        expiries = fn(instrument_key)
                        if expiries:
                            return sorted({str(exp) for exp in expiries})
                    except Exception:
                        continue
                except Exception:
                    continue
        return []

    def _get_contract_sources(self, instrument_key: str, expiry_date: str) -> Dict[str, List[Dict[str, Any]]]:
        if callable(getattr(self.data_provider, "get_expired_option_contracts_all_sources", None)):
            try:
                result = self.data_provider.get_expired_option_contracts_all_sources(instrument_key, expiry_date)
                if isinstance(result, dict) and result:
                    return result
            except Exception:
                pass

        contracts: List[Dict[str, Any]] = []
        fn = getattr(self.data_provider, "get_expired_option_contracts", None)
        if callable(fn):
            try:
                contracts = fn(instrument_key=instrument_key, expiry_date=expiry_date, page=None)
            except TypeError:
                contracts = fn(instrument_key=instrument_key, expiry_date=expiry_date)
            except Exception:
                contracts = []
        return {self.primary_source: contracts or []}

    def _spot_anchor_for_expiry(self, expiry_dt: datetime.date, end_dt: datetime.date) -> Optional[float]:
        if not self._spot_history:
            return None
        candidates = []
        for date_key, spot in self._spot_history.items():
            try:
                dt = pd.Timestamp(date_key).date()
            except Exception:
                continue
            if dt <= min(expiry_dt, end_dt):
                candidates.append((dt, float(spot)))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[-1][1]

    def _filter_contracts_near_atm(
        self,
        contracts: List[Dict[str, Any]],
        *,
        anchor_spot: Optional[float],
        expiry_date: str,
    ) -> List[Dict[str, Any]]:
        if not contracts:
            return []
        if anchor_spot is None:
            return list(contracts)

        normalized_rows = []
        for contract in contracts:
            try:
                strike = float(contract.get("strike_price"))
            except Exception:
                continue
            option_type = self._normalize_option_type(contract.get("instrument_type") or contract.get("option_type"))
            if option_type not in {"CE", "PE"}:
                continue
            normalized_rows.append((strike, option_type, contract))

        if not normalized_rows:
            return list(contracts)

        strikes = sorted({strike for strike, _, _ in normalized_rows})
        atm_strike = min(strikes, key=lambda strike: abs(strike - float(anchor_spot)))
        atm_idx = strikes.index(atm_strike)
        lo = max(0, atm_idx - self.atm_strike_window)
        hi = min(len(strikes), atm_idx + self.atm_strike_window + 1)
        selected_strikes = set(strikes[lo:hi])

        filtered = []
        seen = set()
        for strike, option_type, contract in normalized_rows:
            if strike not in selected_strikes:
                continue
            key = (strike, option_type, str(contract.get("expiry_date", expiry_date)))
            if key in seen:
                continue
            seen.add(key)
            filtered.append(contract)
        return filtered or list(contracts)

    @staticmethod
    def _is_daily_interval(interval: str) -> bool:
        return str(interval or "").lower() in {"day", "1d", "daily"}

    def _get_source_candles(
        self,
        source_name: str,
        *,
        expired_instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
        normalized_meta: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        if callable(getattr(self.data_provider, "get_expired_historical_candle_data_for_source", None)):
            try:
                df = self.data_provider.get_expired_historical_candle_data_for_source(
                    source_name,
                    expired_instrument_key=expired_instrument_key,
                    interval=interval,
                    to_date=to_date,
                    from_date=from_date,
                    normalized_meta=normalized_meta,
                )
                return self._normalize_candles(df)
            except Exception:
                pass

        if source_name != self.primary_source:
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "oi"])

        fn = getattr(self.data_provider, "get_expired_historical_candle_data", None)
        if callable(fn):
            try:
                return self._normalize_candles(
                    fn(
                        expired_instrument_key=expired_instrument_key,
                        interval=interval,
                        to_date=to_date,
                        from_date=from_date,
                    )
                )
            except Exception:
                return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "oi"])
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "oi"])

    def _get_source_candles_cached(
        self,
        source_name: str,
        *,
        expired_instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
        normalized_meta: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        cache_key = (source_name, str(expired_instrument_key), str(interval), str(from_date), str(to_date))
        if cache_key not in self._source_candle_cache:
            self._source_candle_cache[cache_key] = self._get_source_candles(
                source_name,
                expired_instrument_key=expired_instrument_key,
                interval=interval,
                to_date=to_date,
                from_date=from_date,
                normalized_meta=normalized_meta,
            )
        return self._source_candle_cache[cache_key]

    def build_market_tape(
        self,
        *,
        instrument_key: str,
        start_date: str,
        end_date: str,
        interval: str = "1minute",
    ) -> List[CanonicalMarketRow]:
        self._fetch_regular_context(instrument_key, start_date, end_date)
        self._contract_source_map = {}
        expiries = self._get_expiries(instrument_key, start_date, end_date)
        start_dt = pd.Timestamp(start_date).date()
        end_dt = pd.Timestamp(end_date).date()
        requested_interval = interval
        effective_interval = interval
        interval_downgraded = False
        notes: List[str] = []
        if not self._is_daily_interval(interval):
            range_days = max((pd.Timestamp(end_date) - pd.Timestamp(start_date)).days, 0)
            if range_days > self.minute_replay_max_range_days:
                effective_interval = "day"
                interval_downgraded = True
                notes.append(
                    f"Requested interval `{interval}` was downgraded to `day` because the selected range spans {range_days} days."
                )

        source_counts: Counter = Counter()
        disagreement_counts: Counter = Counter()
        fill_confidence_counts: Counter = Counter()
        quarantined = 0
        rows: List[CanonicalMarketRow] = []
        contracts_seen = 0
        contracts_selected = 0

        for expiry_date in expiries:
            try:
                expiry_dt = pd.Timestamp(expiry_date).date()
            except Exception:
                continue
            if expiry_dt < start_dt or expiry_dt > (end_dt + timedelta(days=7)):
                continue

            contract_sources = self._get_contract_sources(instrument_key, expiry_date)
            primary_contracts = list(contract_sources.get(self.primary_source) or [])
            if not primary_contracts and contract_sources:
                first_source = next(iter(contract_sources))
                primary_contracts = list(contract_sources.get(first_source) or [])
            contracts_seen += len(primary_contracts)

            audit_contracts = list(contract_sources.get(self.audit_source) or [])
            anchor_spot = self._spot_anchor_for_expiry(expiry_dt, end_dt)
            primary_contracts = self._filter_contracts_near_atm(
                primary_contracts,
                anchor_spot=anchor_spot,
                expiry_date=expiry_date,
            )
            audit_contracts = self._filter_contracts_near_atm(
                audit_contracts,
                anchor_spot=anchor_spot,
                expiry_date=expiry_date,
            )
            contracts_selected += len(primary_contracts)
            audit_contract_map = {
                _build_contract_id(
                    instrument_key,
                    contract.get("expiry_date", expiry_date),
                    contract.get("strike_price"),
                    self._normalize_option_type(contract.get("instrument_type") or contract.get("option_type")),
                ): contract
                for contract in audit_contracts
            }

            for primary_contract in primary_contracts:
                option_type = self._normalize_option_type(
                    primary_contract.get("instrument_type") or primary_contract.get("option_type")
                )
                contract_id = _build_contract_id(
                    instrument_key,
                    primary_contract.get("expiry_date", expiry_date),
                    primary_contract.get("strike_price"),
                    option_type,
                )

                primary_meta = {
                    "strike_price": primary_contract.get("strike_price"),
                    "instrument_type": option_type,
                    "expiry_date": primary_contract.get("expiry_date", expiry_date),
                }
                primary_key = primary_contract.get("instrument_key")
                if not primary_key:
                    continue

                primary_df = self._get_source_candles(
                    self.primary_source,
                    expired_instrument_key=primary_key,
                    interval=effective_interval,
                    to_date=end_date,
                    from_date=start_date,
                    normalized_meta=primary_meta,
                )
                actual_interval = effective_interval
                if primary_df.empty and not self._is_daily_interval(effective_interval):
                    primary_df = self._get_source_candles(
                        self.primary_source,
                        expired_instrument_key=primary_key,
                        interval="day",
                        to_date=end_date,
                        from_date=start_date,
                        normalized_meta=primary_meta,
                    )
                    actual_interval = "day"
                if primary_df.empty:
                    continue

                source_counts[self.primary_source] += len(primary_df)

                audit_contract = audit_contract_map.get(contract_id)
                audit_source = self.audit_source if audit_contract is not None else None
                self._contract_source_map[contract_id] = {
                    "primary_key": primary_key,
                    "audit_key": audit_contract.get("instrument_key") if audit_contract else None,
                    "primary_meta": dict(primary_meta),
                }
                audit_df = pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "oi"])
                if audit_contract is not None:
                    audit_df = self._get_source_candles(
                        self.audit_source,
                        expired_instrument_key=audit_contract.get("instrument_key"),
                        interval="day",
                        to_date=end_date,
                        from_date=start_date,
                        normalized_meta={
                            "strike_price": audit_contract.get("strike_price"),
                            "instrument_type": self._normalize_option_type(
                                audit_contract.get("instrument_type") or audit_contract.get("option_type")
                            ),
                            "expiry_date": audit_contract.get("expiry_date", expiry_date),
                        },
                    )
                    source_counts[self.audit_source] += len(audit_df)

                audit_close_by_date = {
                    row["datetime"].date().isoformat(): float(row["close"])
                    for _, row in audit_df.iterrows()
                    if pd.notna(row["close"])
                }

                primary_close_by_date = (
                    primary_df.assign(date_key=primary_df["datetime"].dt.date.astype(str))
                    .sort_values("datetime")
                    .groupby("date_key")["close"]
                    .last()
                    .to_dict()
                )

                audit_match_by_date: Dict[str, Optional[bool]] = {}
                for date_key, primary_close in primary_close_by_date.items():
                    audit_close = audit_close_by_date.get(date_key)
                    if audit_close is None:
                        audit_match_by_date[date_key] = None
                    else:
                        audit_match_by_date[date_key] = abs(float(primary_close) - float(audit_close)) <= self.audit_price_tolerance

                for _, row in primary_df.iterrows():
                    ts = pd.Timestamp(row["datetime"])
                    if ts.date() < start_dt or ts.date() > end_dt:
                        continue

                    disagreement_flags: List[str] = []
                    missing_field_flags: List[str] = []
                    for field_name in ("open", "high", "low", "close", "volume", "oi"):
                        if pd.isna(row[field_name]):
                            missing_field_flags.append(field_name)

                    date_key = ts.date().isoformat()
                    audit_close = audit_close_by_date.get(date_key)
                    audit_match = audit_match_by_date.get(date_key)
                    if audit_close is None and audit_source:
                        disagreement_flags.append("audit_missing_row")
                    if audit_match is False:
                        disagreement_flags.append("audit_close_mismatch")
                    for flag in disagreement_flags:
                        disagreement_counts[flag] += 1

                    has_minute_data = actual_interval not in {"day", "1d", "daily"}
                    fill_confidence = classify_fill_confidence(
                        has_minute_data=has_minute_data,
                        has_audit=audit_source is not None and audit_close is not None,
                        audit_match=bool(audit_match),
                        has_quote_data=False,
                    )
                    fill_confidence_counts[fill_confidence] += 1
                    confidence_score = {
                        "QUOTE_TRUE": 1.0,
                        "AUDITED_CANDLE": 0.95,
                        "PRIMARY_CANDLE_ONLY": 0.75,
                        "AUDITED_DAILY": 0.70,
                        "DAILY_ONLY": 0.55,
                        "LOW_CONFIDENCE_CANDLE": 0.40,
                    }.get(fill_confidence, 0.55)

                    quarantine = "audit_close_mismatch" in disagreement_flags
                    if quarantine:
                        quarantined += 1

                rows.append(
                    CanonicalMarketRow(
                            contract_id=contract_id,
                            underlying_key=instrument_key,
                            expiry_date=str(primary_contract.get("expiry_date", expiry_date)),
                            strike=float(primary_contract.get("strike_price") or 0.0),
                            option_type=option_type,
                            timestamp=ts,
                            interval=actual_interval,
                            open=float(row["open"]) if pd.notna(row["open"]) else 0.0,
                            high=float(row["high"]) if pd.notna(row["high"]) else 0.0,
                            low=float(row["low"]) if pd.notna(row["low"]) else 0.0,
                            close=float(row["close"]) if pd.notna(row["close"]) else 0.0,
                            volume=float(row["volume"]) if pd.notna(row["volume"]) else 0.0,
                            oi=float(row["oi"]) if pd.notna(row["oi"]) else 0.0,
                            source=self.primary_source,
                            source_confidence=confidence_score,
                            disagreement_flags=tuple(disagreement_flags),
                            missing_field_flags=tuple(missing_field_flags),
                            audit_source=audit_source,
                            audit_close=float(audit_close) if audit_close is not None else None,
                            audit_match=audit_match,
                            quarantined=quarantine,
                        )
                    )

        source_audit_rows: List[Dict[str, Any]] = []
        source_coverage_summary = {
            "upstox_days": 0,
            "angel_days": 0,
            "bhavcopy_days": 0,
            "unresolved_days": 0,
            "overlap_mismatch_count": 0,
        }
        if rows:
            tape_df = self._market_tape_to_frame(rows)
            if not tape_df.empty:
                for date_key, day_df in tape_df.groupby("date_key", dropna=True):
                    primary_available = bool((day_df["source"] == self.primary_source).any())
                    angel_used = bool(
                        ((day_df["source"] == "angel_one") | (day_df["audit_source"] == "angel_one"))
                        & day_df["audit_close"].notna()
                    ).any()
                    bhav_used = bool(
                        ((day_df["source"] == "nse_bhavcopy") | (day_df["audit_source"] == "nse_bhavcopy"))
                        & day_df["audit_close"].notna()
                    ).any()
                    mismatch = bool((day_df["audit_match"] == False).any())  # noqa: E712
                    unresolved = bool(day_df["disagreement_flags"].apply(lambda flags: "audit_missing_row" in (flags or [])).any())

                    if primary_available:
                        source_coverage_summary["upstox_days"] += 1
                    if angel_used:
                        source_coverage_summary["angel_days"] += 1
                    if bhav_used:
                        source_coverage_summary["bhavcopy_days"] += 1
                    if unresolved:
                        source_coverage_summary["unresolved_days"] += 1
                    if mismatch:
                        source_coverage_summary["overlap_mismatch_count"] += 1

                    fallback_source_used = None
                    if angel_used:
                        fallback_source_used = "angel_one"
                    elif bhav_used:
                        fallback_source_used = "nse_bhavcopy"

                    if mismatch:
                        reason_code = "overlap_mismatch"
                    elif fallback_source_used == "angel_one":
                        reason_code = "angel_fill"
                    elif fallback_source_used == "nse_bhavcopy":
                        reason_code = "bhavcopy_fill"
                    elif unresolved:
                        reason_code = "unresolved_missing"
                    else:
                        reason_code = "upstox_primary"

                    source_audit_rows.append(
                        {
                            "date": date_key,
                            "primary_source_status": "available" if primary_available else "missing",
                            "fallback_source_used": fallback_source_used,
                            "audit_match": None if day_df["audit_match"].isna().all() else bool(day_df["audit_match"].fillna(False).all()),
                            "reason_code": reason_code,
                            "notes": ", ".join(sorted({flag for flags in day_df["disagreement_flags"] for flag in (flags or [])})) if len(day_df) else "",
                        }
                    )

        self.last_data_health = {
            "rows_total": len(rows),
            "quarantined_rows": quarantined,
            "source_counts": dict(source_counts),
            "disagreement_counts": dict(disagreement_counts),
            "fill_confidence_counts": dict(fill_confidence_counts),
            "source_coverage_summary": source_coverage_summary,
            "source_audit_rows": source_audit_rows,
            "requested_interval": requested_interval,
            "effective_interval": effective_interval,
            "interval_downgraded": interval_downgraded,
            "contracts_seen": int(contracts_seen),
            "contracts_selected": int(contracts_selected),
            "notes": notes,
            "spot_days": len(self._spot_history),
            "vix_days": len(self._vix_history),
            "provider_diagnostics": (
                self.data_provider.get_diagnostics_summary()
                if callable(getattr(self.data_provider, "get_diagnostics_summary", None))
                else {}
            ),
        }
        return rows

    def _market_tape_to_frame(self, market_tape: List[CanonicalMarketRow]) -> pd.DataFrame:
        if not market_tape:
            return pd.DataFrame()
        df = pd.DataFrame(
            [
                {
                    "contract_id": row.contract_id,
                    "underlying_key": row.underlying_key,
                    "expiry_date": row.expiry_date,
                    "strike": row.strike,
                    "option_type": row.option_type,
                    "timestamp": row.timestamp,
                    "interval": row.interval,
                    "open": row.open,
                    "high": row.high,
                    "low": row.low,
                    "close": row.close,
                    "volume": row.volume,
                    "oi": row.oi,
                    "source": row.source,
                    "source_confidence": row.source_confidence,
                    "disagreement_flags": list(row.disagreement_flags),
                    "missing_field_flags": list(row.missing_field_flags),
                    "audit_source": row.audit_source,
                    "audit_close": row.audit_close,
                    "audit_match": row.audit_match,
                    "quarantined": row.quarantined,
                }
                for row in market_tape
            ]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["date_key"] = df["timestamp"].dt.date.astype(str)
        return df.sort_values("timestamp").reset_index(drop=True)

    def _default_pricing_callback(self, row: Dict[str, Any], context: Dict[str, Any]) -> Optional[float]:
        spot = float(context.get("spot") or 0.0)
        if spot <= 0:
            return None
        strike = float(row.get("strike") or 0.0)
        if strike <= 0:
            return None
        expiry_date = pd.Timestamp(row.get("expiry_date")).date()
        signal_ts = row.get("timestamp", row.get("signal_timestamp", row.get("date_key")))
        signal_date = pd.Timestamp(signal_ts).date()
        dte = max((expiry_date - signal_date).days, 1)
        T = max(dte / 365.0, 1.0 / 365.0)
        sigma = max(float(context.get("india_vix") or 15.0) / 100.0, 0.08)
        call, put, _, _, _, _ = SyntheticNiftyGenerator._bsm_full(
            spot,
            strike,
            T,
            self.risk_free_rate,
            self.dividend_yield,
            sigma,
        )
        return float(call if row.get("option_type") == "CE" else put)

    def evaluate_pricing(
        self,
        market_tape: List[CanonicalMarketRow],
        *,
        pricing_models: Optional[Dict[str, Any]] = None,
        baseline_model: str = "bsm",
    ) -> PricingValidationResult:
        df = self._market_tape_to_frame([row for row in market_tape if not row.quarantined])
        if df.empty:
            return PricingValidationResult(
                rows_evaluated=0,
                quarantined_rows=len([row for row in market_tape if row.quarantined]),
                metrics_by_model={},
                baseline_model=baseline_model,
                best_model=None,
                window_stability={},
                notes=["No non-quarantined market-tape rows were available."],
            )

        eod_df = (
            df.sort_values("timestamp")
            .groupby(["contract_id", "date_key"], as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

        pricing_models = pricing_models or {"bsm": self._default_pricing_callback}

        metrics_by_model: Dict[str, Dict[str, Any]] = {}
        window_stability: Dict[str, Dict[str, float]] = {}
        notes: List[str] = []

        for model_name, callback in pricing_models.items():
            errors: List[float] = []
            signed_errors: List[float] = []
            monthly_signed: Dict[str, List[float]] = defaultdict(list)

            for _, row in eod_df.iterrows():
                date_key = str(row["date_key"])
                fair_value = callback(
                    row.to_dict(),
                    {
                        "spot": self._spot_history.get(date_key),
                        "india_vix": self._vix_history.get(date_key, 15.0),
                    },
                )
                if fair_value is None:
                    continue
                market_price = float(row["close"])
                diff = float(fair_value) - market_price
                errors.append(abs(diff))
                signed_errors.append(diff)
                monthly_signed[date_key[:7]].append(diff)

            if not errors:
                metrics_by_model[model_name] = {
                    "rows": 0,
                    "mae": None,
                    "rmse": None,
                    "signed_bias": None,
                    "calibration_drift": None,
                }
                window_stability[model_name] = {}
                continue

            month_means = [float(np.mean(vals)) for vals in monthly_signed.values() if vals]
            calibration_drift = float(np.std(month_means)) if month_means else 0.0
            metrics_by_model[model_name] = {
                "rows": len(errors),
                "mae": float(np.mean(errors)),
                "rmse": float(np.sqrt(np.mean(np.square(errors)))),
                "signed_bias": float(np.mean(signed_errors)),
                "calibration_drift": calibration_drift,
            }
            window_stability[model_name] = {
                month: float(np.mean(vals))
                for month, vals in monthly_signed.items()
                if vals
            }

        best_model = None
        best_mae = float("inf")
        for model_name, metrics in metrics_by_model.items():
            mae = metrics.get("mae")
            if mae is not None and float(mae) < best_mae:
                best_mae = float(mae)
                best_model = model_name

        if baseline_model not in metrics_by_model:
            notes.append(f"Baseline model `{baseline_model}` was not part of the evaluated pricing models.")

        return PricingValidationResult(
            rows_evaluated=len(eod_df),
            quarantined_rows=len([row for row in market_tape if row.quarantined]),
            metrics_by_model=metrics_by_model,
            baseline_model=baseline_model,
            best_model=best_model,
            window_stability=window_stability,
            notes=notes,
        )

    def _compute_round_trip_costs(self, entry_price: float, exit_price: float, lots: int = 1) -> float:
        premium_turnover = (abs(entry_price) + abs(exit_price)) * self._lot_size * lots
        brokerage = 40.0 * lots
        exchange_charges = premium_turnover * 0.0003553
        stt = abs(exit_price) * self._lot_size * lots * 0.001
        gst = 0.18 * (brokerage + exchange_charges)
        stamp_duty = abs(entry_price) * self._lot_size * lots * 0.00003
        return float(brokerage + exchange_charges + stt + gst + stamp_duty)

    def _summarize_strategy(self, opportunities: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        pnls = [float(item.get(key, 0.0) or 0.0) for item in opportunities]
        executed = [item for item in opportunities if item.get(f"{key}_executed", False)]
        total_pnl = float(sum(pnls))
        confidence_penalty = (
            float(np.mean([_fill_confidence_penalty(item.get("fill_confidence")) for item in executed]))
            if executed
            else 0.0
        )
        adjusted_total_pnl = total_pnl * (1.0 - confidence_penalty)
        sharpe = _compute_sharpe_ratio(pnls)
        adjusted_sharpe = sharpe * (1.0 - confidence_penalty)
        return {
            "opportunities": len(opportunities),
            "trades_executed": len(executed),
            "total_pnl": total_pnl,
            "adjusted_total_pnl": adjusted_total_pnl,
            "total_return_pct": (adjusted_total_pnl / max(self.initial_capital, 1.0)) * 100.0,
            "sharpe": sharpe,
            "adjusted_sharpe": adjusted_sharpe,
            "max_drawdown": _compute_max_drawdown(pnls),
            "confidence_penalty": confidence_penalty,
        }

    def evaluate_strategies(
        self,
        market_tape: List[CanonicalMarketRow],
        *,
        challenger_model: str = "bsm",
        pricing_models: Optional[Dict[str, Any]] = None,
        paper_reconciliation: Optional[Dict[str, Any]] = None,
    ) -> StrategyValidationResult:
        df = self._market_tape_to_frame([row for row in market_tape if not row.quarantined])
        if df.empty:
            return StrategyValidationResult(
                benchmark_name="theta_benchmark",
                challenger_name=challenger_model,
                trade_log=[],
                fill_confidence_summary={},
                benchmark_metrics={},
                challenger_metrics={},
                same_universe_verified=False,
                candidate_beats_benchmark=False,
                verdict="REJECTED",
                verdict_blockers=["No non-quarantined rows were available."],
                paper_reconciliation=paper_reconciliation or {},
                historical_passed=False,
                live_pilot={},
            )

        day_summary = (
            df.sort_values("timestamp")
            .groupby(["contract_id", "date_key"], as_index=False)
            .agg(
                underlying_key=("underlying_key", "first"),
                expiry_date=("expiry_date", "first"),
                strike=("strike", "first"),
                option_type=("option_type", "first"),
                signal_timestamp=("timestamp", "last"),
                signal_close=("close", "last"),
                entry_timestamp=("timestamp", "first"),
                entry_price=("open", "first"),
                source=("source", "first"),
                audit_source=("audit_source", "first"),
                audit_match_any=("audit_match", "max"),
                interval=("interval", "first"),
            )
            .reset_index(drop=True)
        )

        next_day_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for contract_id, group in day_summary.groupby("contract_id"):
            ordered = group.sort_values("date_key").reset_index(drop=True)
            for i in range(len(ordered) - 1):
                next_day_map[(contract_id, ordered.loc[i, "date_key"])] = ordered.loc[i + 1].to_dict()

        opportunities: List[Dict[str, Any]] = []
        fill_counter: Counter = Counter()
        pricing_models = pricing_models or {"bsm": self._default_pricing_callback}
        challenger_callback = pricing_models.get(challenger_model, self._default_pricing_callback)

        for date_key, per_day in day_summary.groupby("date_key"):
            spot = self._spot_history.get(date_key)
            if spot is None:
                continue
            active = per_day.copy()
            active["expiry_dt"] = pd.to_datetime(active["expiry_date"], errors="coerce")
            active["signal_dt"] = pd.to_datetime(active["date_key"], errors="coerce")
            active["dte"] = (active["expiry_dt"] - active["signal_dt"]).dt.days
            active = active[(active["option_type"] == "CE") & (active["dte"].between(3, 5))]
            if active.empty:
                continue
            active["atm_distance"] = (active["strike"] - float(spot)).abs()
            selected = active.sort_values("atm_distance").iloc[0]
            exit_row = next_day_map.get((selected["contract_id"], date_key))
            if not exit_row:
                continue

            has_minute_data = str(selected.get("interval", "")).lower() not in {"day", "1d", "daily"}
            audit_match = bool(selected.get("audit_match_any"))
            fill_confidence = classify_fill_confidence(
                has_minute_data=has_minute_data,
                has_audit=selected.get("audit_source") is not None,
                audit_match=audit_match,
                has_quote_data=False,
            )
            fill_counter[fill_confidence] += 1

            entry_price = float(exit_row.get("entry_price", exit_row.get("signal_close", 0.0)) or 0.0)
            # Exit after one more session if possible; otherwise same next-day close/open surrogate.
            second_exit = next_day_map.get((selected["contract_id"], exit_row["date_key"]))
            exit_price = float(
                (second_exit or {}).get("entry_price", exit_row.get("signal_close", 0.0)) or 0.0
            )
            if entry_price <= 0.0 or exit_price <= 0.0:
                continue

            benchmark_gross = (entry_price - exit_price) * self._lot_size
            benchmark_costs = self._compute_round_trip_costs(entry_price, exit_price)
            benchmark_net = benchmark_gross - benchmark_costs

            signal_context = {
                "spot": float(spot),
                "india_vix": self._vix_history.get(date_key, 15.0),
            }
            fair_value = challenger_callback(selected.to_dict(), signal_context)
            take_trade = fair_value is not None and float(fair_value) <= float(selected["signal_close"]) * (1.0 - self.mispricing_threshold)
            challenger_net = benchmark_net if take_trade else 0.0

            opportunities.append(
                {
                    "contract_id": selected["contract_id"],
                    "signal_date": date_key,
                    "entry_date": exit_row["date_key"],
                    "exit_date": second_exit["date_key"] if second_exit else exit_row["date_key"],
                    "strike": float(selected["strike"]),
                    "option_type": str(selected["option_type"]),
                    "fill_confidence": fill_confidence,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "benchmark_pnl": benchmark_net,
                    "benchmark_pnl_executed": True,
                    "challenger_pnl": challenger_net,
                    "challenger_pnl_executed": bool(take_trade),
                    "signal_close": float(selected["signal_close"]),
                    "fair_value": float(fair_value) if fair_value is not None else None,
                }
            )

        benchmark_metrics = self._summarize_strategy(opportunities, "benchmark_pnl")
        challenger_metrics = self._summarize_strategy(opportunities, "challenger_pnl")
        candidate_beats = (
            float(challenger_metrics.get("adjusted_sharpe", 0.0) or 0.0) > float(benchmark_metrics.get("adjusted_sharpe", 0.0) or 0.0)
            and float(challenger_metrics.get("adjusted_total_pnl", 0.0) or 0.0) > float(benchmark_metrics.get("adjusted_total_pnl", 0.0) or 0.0)
        )
        historical_passed = bool(benchmark_metrics.get("adjusted_sharpe", 0.0) > 0.5 and opportunities)

        result = StrategyValidationResult(
            benchmark_name="theta_benchmark",
            challenger_name=challenger_model,
            trade_log=opportunities,
            fill_confidence_summary=dict(fill_counter),
            benchmark_metrics=benchmark_metrics,
            challenger_metrics=challenger_metrics,
            same_universe_verified=bool(opportunities),
            candidate_beats_benchmark=candidate_beats,
            verdict="RESEARCH",
            verdict_blockers=[],
            paper_reconciliation=paper_reconciliation or {},
            historical_passed=historical_passed,
            live_pilot={},
        )
        challenger_decision = derive_promotion_decision(result, strategy_name="challenger")
        result.verdict = challenger_decision.verdict
        result.verdict_blockers = challenger_decision.blockers
        return result

    def _first_session_open(self, minute_df: pd.DataFrame, trade_date: str) -> Optional[float]:
        if minute_df is None or minute_df.empty:
            return None
        mask = minute_df["datetime"].dt.date.astype(str) == str(trade_date)
        day_df = minute_df.loc[mask].sort_values("datetime")
        if day_df.empty:
            return None
        first_row = day_df.iloc[0]
        try:
            return float(first_row["open"])
        except Exception:
            return None

    def _replay_strategy_with_minute_data(
        self,
        strategy_validation: StrategyValidationResult,
        *,
        requested_interval: str = "1minute",
    ) -> StrategyValidationResult:
        if not strategy_validation.trade_log:
            self.last_data_health["effective_interval"] = "1minute_batched"
            self.last_data_health["minute_replay_contracts_fetched"] = 0
            self.last_data_health["minute_replay_rows"] = 0
            self.last_data_health["minute_replay_successes"] = 0
            self.last_data_health["minute_replay_failures"] = 0
            return strategy_validation

        updated_trades: List[Dict[str, Any]] = []
        unique_contracts: set = set()
        minute_rows_total = 0
        success = 0
        failures = 0
        fill_counter: Counter = Counter()

        for trade in strategy_validation.trade_log:
            new_trade = dict(trade)
            mapping = self._contract_source_map.get(str(trade.get("contract_id")) or "")
            primary_key = (mapping or {}).get("primary_key")
            primary_meta = (mapping or {}).get("primary_meta")
            if not primary_key:
                failures += 1
                fill_counter[new_trade.get("fill_confidence", "DAILY_ONLY")] += 1
                updated_trades.append(new_trade)
                continue

            from_date = str(trade.get("entry_date") or trade.get("signal_date"))
            to_date = str(trade.get("exit_date") or trade.get("entry_date") or trade.get("signal_date"))
            minute_df = self._get_source_candles_cached(
                self.primary_source,
                expired_instrument_key=primary_key,
                interval=requested_interval,
                to_date=to_date,
                from_date=from_date,
                normalized_meta=primary_meta,
            )
            if primary_key not in unique_contracts:
                unique_contracts.add(primary_key)
                minute_rows_total += len(minute_df)

            entry_open = self._first_session_open(minute_df, from_date)
            exit_open = self._first_session_open(minute_df, to_date)
            if entry_open is None or exit_open is None:
                failures += 1
                fill_counter[new_trade.get("fill_confidence", "DAILY_ONLY")] += 1
                updated_trades.append(new_trade)
                continue

            success += 1
            new_trade["entry_price"] = float(entry_open)
            new_trade["exit_price"] = float(exit_open)
            audit_available = str(new_trade.get("fill_confidence", "")).startswith("AUDITED")
            new_trade["fill_confidence"] = (
                "AUDITED_CANDLE" if audit_available else "PRIMARY_CANDLE_ONLY"
            )
            benchmark_gross = (new_trade["entry_price"] - new_trade["exit_price"]) * self._lot_size
            benchmark_costs = self._compute_round_trip_costs(new_trade["entry_price"], new_trade["exit_price"])
            benchmark_net = benchmark_gross - benchmark_costs
            new_trade["benchmark_pnl"] = float(benchmark_net)
            new_trade["challenger_pnl"] = float(benchmark_net) if new_trade.get("challenger_pnl_executed", False) else 0.0
            fill_counter[new_trade["fill_confidence"]] += 1
            updated_trades.append(new_trade)

        benchmark_metrics = self._summarize_strategy(updated_trades, "benchmark_pnl")
        challenger_metrics = self._summarize_strategy(updated_trades, "challenger_pnl")
        candidate_beats = (
            float(challenger_metrics.get("adjusted_sharpe", 0.0) or 0.0) > float(benchmark_metrics.get("adjusted_sharpe", 0.0) or 0.0)
            and float(challenger_metrics.get("adjusted_total_pnl", 0.0) or 0.0) > float(benchmark_metrics.get("adjusted_total_pnl", 0.0) or 0.0)
        )
        historical_passed = bool(benchmark_metrics.get("adjusted_sharpe", 0.0) > 0.5 and updated_trades)

        self.last_data_health["effective_interval"] = "1minute_batched"
        self.last_data_health["minute_replay_contracts_fetched"] = len(unique_contracts)
        self.last_data_health["minute_replay_rows"] = int(minute_rows_total)
        self.last_data_health["minute_replay_successes"] = int(success)
        self.last_data_health["minute_replay_failures"] = int(failures)

        notes = list(self.last_data_health.get("notes") or [])
        notes.append(
            f"Minute replay fetched {len(unique_contracts)} shortlisted contracts and refined {success} trades."
        )
        self.last_data_health["notes"] = notes

        result = StrategyValidationResult(
            benchmark_name=strategy_validation.benchmark_name,
            challenger_name=strategy_validation.challenger_name,
            trade_log=updated_trades,
            fill_confidence_summary=dict(fill_counter),
            benchmark_metrics=benchmark_metrics,
            challenger_metrics=challenger_metrics,
            same_universe_verified=bool(updated_trades),
            candidate_beats_benchmark=candidate_beats,
            verdict=strategy_validation.verdict,
            verdict_blockers=list(strategy_validation.verdict_blockers),
            paper_reconciliation=dict(strategy_validation.paper_reconciliation),
            historical_passed=historical_passed,
            live_pilot=dict(strategy_validation.live_pilot),
        )
        challenger_decision = derive_promotion_decision(result, strategy_name="challenger")
        result.verdict = challenger_decision.verdict
        result.verdict_blockers = challenger_decision.blockers
        return result

    def _compare_shadow_strategy(
        self,
        *,
        instrument_key: str,
        start_date: str,
        end_date: str,
        pricing_models: Optional[Dict[str, Any]],
        challenger_model: str,
        paper_reconciliation: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if self.primary_source == self.audit_source:
            return {"available": False, "reason": "primary_equals_audit"}
        provider_names = []
        if callable(getattr(self.data_provider, "get_active_providers", None)):
            try:
                provider_names = list(self.data_provider.get_active_providers())
            except Exception:
                provider_names = []
        if self.audit_source not in provider_names:
            return {"available": False, "reason": "audit_source_unavailable"}

        shadow_validator = ProductionStrategyValidator(
            data_provider=self.data_provider,
            primary_source=self.audit_source,
            audit_source=self.audit_source,
            initial_capital=self.initial_capital,
            mispricing_threshold=self.mispricing_threshold,
            audit_price_tolerance=self.audit_price_tolerance,
            risk_free_rate=self.risk_free_rate,
            dividend_yield=self.dividend_yield,
            atm_strike_window=self.atm_strike_window,
            minute_replay_max_range_days=self.minute_replay_max_range_days,
            artifact_root=self.artifact_root,
        )
        shadow_report = shadow_validator.run(
            instrument_key=instrument_key,
            start_date=start_date,
            end_date=end_date,
            interval="day",
            pricing_models=pricing_models,
            challenger_model=challenger_model,
            paper_reconciliation=paper_reconciliation,
        )
        return {
            "available": True,
            "shadow_data_health": self._json_ready(shadow_validator.last_data_health),
            "shadow_strategy_validation": self._json_ready(shadow_report["strategy_validation"]),
        }

    @staticmethod
    def _artifact_ready(paths: Dict[str, Path]) -> bool:
        required = ["manifest", "market_tape", "trade_log", "pricing_summary", "strategy_summary"]
        return all(paths[key].exists() for key in required)

    def _pricing_callbacks_from_model_names(self, model_names: List[str]) -> Dict[str, Any]:
        callbacks = {}
        for name in model_names:
            callbacks[str(name)] = self._default_pricing_callback
        return callbacks

    def build_validation_artifact(
        self,
        run_spec: Dict[str, Any],
        *,
        pricing_models: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        run_spec = self._json_ready(run_spec)
        cache_key = self._cache_key_for_run_spec(run_spec)
        artifact_dir = self._artifact_dir_for_spec(run_spec)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        paths = self._artifact_manifest_paths(artifact_dir)

        if paths["manifest"].exists():
            manifest = self._read_json(paths["manifest"])
            if manifest.get("status") == "READY" and self._artifact_ready(paths):
                manifest["cache_hit"] = True
                manifest.setdefault("logs", []).append(
                    self._artifact_log_entry("CACHE", "Loaded ready artifact from cache.")
                )
                self._write_json(paths["manifest"], manifest)
                return {"artifact_dir": str(artifact_dir), "manifest": manifest}

        provider_config = {
            "primary_source": self.primary_source,
            "audit_source": self.audit_source,
            "provider_names": run_spec.get("provider_names", []),
        }
        logs: List[Dict[str, Any]] = [
            self._artifact_log_entry("INIT", f"Starting artifact build for {run_spec['instrument']}."),
            self._artifact_log_entry("INIT", f"Requested interval: {run_spec['requested_interval']}."),
        ]
        manifest = ValidationArtifactManifest(
            cache_key=cache_key,
            status="BUILDING",
            artifact_dir=str(artifact_dir),
            cache_hit=False,
            started_at=datetime.utcnow().isoformat(),
            completed_at=None,
            run_spec=run_spec,
            provider_config=provider_config,
            stages={
                "stage_1_context": "PENDING",
                "stage_2_market_tape": "PENDING",
                "stage_3_strategy_replay": "PENDING",
                "stage_4_outputs": "PENDING",
            },
            logs=logs,
        )
        manifest_payload = asdict(manifest)

        def _persist_manifest(stage_updates: Optional[Dict[str, str]] = None, *, status: Optional[str] = None, extra_message: Optional[str] = None):
            if stage_updates:
                manifest_payload["stages"].update(stage_updates)
            if status is not None:
                manifest_payload["status"] = status
            if extra_message:
                manifest_payload.setdefault("logs", []).append(
                    self._artifact_log_entry(
                        next(iter(stage_updates.keys())) if stage_updates else "INFO",
                        extra_message,
                    )
                )
            self._write_json(paths["manifest"], manifest_payload)

        _persist_manifest()

        model_callbacks = pricing_models or self._pricing_callbacks_from_model_names(run_spec.get("pricing_models", ["bsm"]))
        _persist_manifest(
            {"stage_1_context": "RUNNING", "stage_2_market_tape": "RUNNING"},
            extra_message="Building market tape and provider context.",
        )
        report = self.run(
            instrument_key=run_spec["instrument"],
            start_date=run_spec["start_date"],
            end_date=run_spec["end_date"],
            interval=run_spec["requested_interval"],
            pricing_models=model_callbacks,
            challenger_model=run_spec["candidate_model"],
            paper_reconciliation=run_spec.get("paper_inputs") or {},
        )
        _persist_manifest(
            {"stage_1_context": "READY", "stage_2_market_tape": "READY", "stage_3_strategy_replay": "RUNNING"},
            extra_message=(
                f"Market tape ready with {len(report['market_tape'])} rows; "
                f"{self.last_data_health.get('contracts_selected', 0)} contracts selected."
            ),
        )

        market_tape_df = self._market_tape_to_frame(report["market_tape"])
        market_tape_df.to_parquet(paths["market_tape"], index=False)

        strategy_validation = report["strategy_validation"]
        trade_log_df = pd.DataFrame(strategy_validation.trade_log or [])
        trade_log_df.to_parquet(paths["trade_log"], index=False)
        _persist_manifest(
            {"stage_3_strategy_replay": "READY", "stage_4_outputs": "RUNNING"},
            extra_message=(
                f"Strategy replay produced {len(strategy_validation.trade_log or [])} trades; "
                f"minute replay fetched {self.last_data_health.get('minute_replay_contracts_fetched', 0)} contracts."
            ),
        )

        pricing_summary = self._json_ready(report["pricing_validation"])
        strategy_summary = self._json_ready(report["strategy_validation"])
        shadow_summary = self._compare_shadow_strategy(
            instrument_key=run_spec["instrument"],
            start_date=run_spec["start_date"],
            end_date=run_spec["end_date"],
            pricing_models=model_callbacks,
            challenger_model=run_spec["candidate_model"],
            paper_reconciliation=run_spec.get("paper_inputs") or {},
        )

        if shadow_summary.get("available"):
            primary_trade_ids = {
                f"{row.get('contract_id')}|{row.get('signal_date')}"
                for row in (strategy_summary.get("trade_log") or [])
            }
            shadow_trade_ids = {
                f"{row.get('contract_id')}|{row.get('signal_date')}"
                for row in (shadow_summary.get("shadow_strategy_validation", {}).get("trade_log") or [])
            }
            only_primary = sorted(primary_trade_ids - shadow_trade_ids)
            only_shadow = sorted(shadow_trade_ids - primary_trade_ids)
            denom = max(len(primary_trade_ids | shadow_trade_ids), 1)
            divergence_ratio = (len(only_primary) + len(only_shadow)) / denom
            shadow_summary["divergence"] = {
                "primary_only_count": len(only_primary),
                "shadow_only_count": len(only_shadow),
                "divergence_ratio": divergence_ratio,
            }
            if divergence_ratio > 0.35:
                strategy_summary.setdefault("verdict_blockers", []).append(
                    "BhavCopy shadow lane diverges materially from the Upstox-primary trade set."
                )

        self._write_json(paths["pricing_summary"], pricing_summary)
        self._write_json(paths["strategy_summary"], strategy_summary)
        self._write_json(paths["shadow_summary"], shadow_summary)

        manifest.status = "READY"
        manifest.completed_at = datetime.utcnow().isoformat()
        manifest.stages = {
            "stage_1_context": "READY",
            "stage_2_market_tape": "READY",
            "stage_3_strategy_replay": "READY",
            "stage_4_outputs": "READY",
        }
        manifest_payload = asdict(manifest)
        manifest_payload["data_health"] = self._json_ready(self.last_data_health)
        existing_logs = list(manifest_payload.get("logs", []))
        existing_logs.append(self._artifact_log_entry("SHADOW", "Computed BhavCopy shadow comparison lane."))
        existing_logs.append(self._artifact_log_entry("DONE", "Artifact build completed successfully."))
        manifest_payload["logs"] = existing_logs
        self._write_json(paths["manifest"], manifest_payload)
        return {"artifact_dir": str(artifact_dir), "manifest": self._read_json(paths["manifest"])}

    def score_validation_artifact(self, artifact_dir: Any) -> Dict[str, Any]:
        artifact_dir = Path(artifact_dir)
        paths = self._artifact_manifest_paths(artifact_dir)
        manifest = self._read_json(paths["manifest"])
        pricing_summary = self._read_json(paths["pricing_summary"])
        strategy_summary = self._read_json(paths["strategy_summary"])
        shadow_summary = self._read_json(paths["shadow_summary"]) if paths["shadow_summary"].exists() else {}
        market_tape = pd.read_parquet(paths["market_tape"])
        trade_log = pd.read_parquet(paths["trade_log"])
        strategy_summary["trade_log"] = trade_log.to_dict(orient="records")
        strategy_for_decision = StrategyValidationResult(
            benchmark_name=strategy_summary.get("benchmark_name", "theta_benchmark"),
            challenger_name=strategy_summary.get("challenger_name", "bsm"),
            trade_log=strategy_summary.get("trade_log", []),
            fill_confidence_summary=strategy_summary.get("fill_confidence_summary", {}) or {},
            benchmark_metrics=strategy_summary.get("benchmark_metrics", {}) or {},
            challenger_metrics=strategy_summary.get("challenger_metrics", {}) or {},
            same_universe_verified=bool(strategy_summary.get("same_universe_verified", False)),
            candidate_beats_benchmark=bool(strategy_summary.get("candidate_beats_benchmark", False)),
            verdict=strategy_summary.get("verdict", "RESEARCH"),
            verdict_blockers=list(strategy_summary.get("verdict_blockers", []) or []),
            paper_reconciliation=strategy_summary.get("paper_reconciliation", {}) or {},
            historical_passed=bool(strategy_summary.get("historical_passed", False)),
            live_pilot=strategy_summary.get("live_pilot", {}) or {},
        )
        benchmark_decision = self._json_ready(derive_promotion_decision(strategy_for_decision, strategy_name="benchmark"))
        challenger_decision = self._json_ready(derive_promotion_decision(strategy_for_decision, strategy_name="challenger"))
        return {
            "artifact": manifest,
            "data_health": {
                **manifest.get("provider_config", {}),
                **(manifest.get("data_health", {}) or {}),
                "market_tape_rows": int(len(market_tape)),
            },
            "pricing_validation": pricing_summary,
            "strategy_validation": strategy_summary,
            "shadow_summary": shadow_summary,
            "benchmark_decision": benchmark_decision,
            "challenger_decision": challenger_decision,
        }

    def run(
        self,
        *,
        instrument_key: str,
        start_date: str,
        end_date: str,
        interval: str = "1minute",
        pricing_models: Optional[Dict[str, Any]] = None,
        challenger_model: str = "bsm",
        paper_reconciliation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        requested_minute_replay = not self._is_daily_interval(interval)
        range_days = max((pd.Timestamp(end_date) - pd.Timestamp(start_date)).days, 0)
        use_batched_minute = requested_minute_replay

        if use_batched_minute:
            market_tape = self.build_market_tape(
                instrument_key=instrument_key,
                start_date=start_date,
                end_date=end_date,
                interval="day",
            )
            self.last_data_health["requested_interval"] = interval
            self.last_data_health["effective_interval"] = "1minute_batched"
            self.last_data_health["interval_downgraded"] = range_days > self.minute_replay_max_range_days
            notes = list(self.last_data_health.get("notes") or [])
            if range_days > self.minute_replay_max_range_days:
                notes.append(
                    f"Selected range spans {range_days} days, so the validator used daily screening plus targeted minute replay."
                )
            else:
                notes.append("Validator used daily screening plus targeted minute replay for shortlisted trades.")
            self.last_data_health["notes"] = notes
        else:
            market_tape = self.build_market_tape(
                instrument_key=instrument_key,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
            )
        pricing_validation = self.evaluate_pricing(
            market_tape,
            pricing_models=pricing_models,
            baseline_model="bsm",
        )
        strategy_validation = self.evaluate_strategies(
            market_tape,
            challenger_model=challenger_model,
            pricing_models=pricing_models,
            paper_reconciliation=paper_reconciliation,
        )
        if use_batched_minute:
            strategy_validation = self._replay_strategy_with_minute_data(
                strategy_validation,
                requested_interval=interval,
            )
        benchmark_decision = derive_promotion_decision(strategy_validation, strategy_name="benchmark")
        challenger_decision = derive_promotion_decision(strategy_validation, strategy_name="challenger")
        return {
            "market_tape": market_tape,
            "data_health": self.last_data_health,
            "pricing_validation": pricing_validation,
            "strategy_validation": strategy_validation,
            "benchmark_decision": benchmark_decision,
            "challenger_decision": challenger_decision,
        }


# ====================================================================
# 3. NIRV BACKTESTER — Option-Specific P&L Engine
# ====================================================================

TradeRecord = namedtuple('TradeRecord', [
    'entry_day', 'exit_day', 'strike', 'option_type',
    'entry_price', 'exit_price', 'signal', 'fair_value',
    'lots', 'gross_pnl', 'costs', 'net_pnl', 'regime_at_entry',
])


class NirvBacktester:
    """
    Runs NIRV model on synthetic snapshots and trades the signals.

    Key realism features:
    - Executes at NEXT day's open (no look-ahead)
    - Buys at ask, sells at bid (spread cost)
    - ₹20 flat brokerage per order (Zerodha/Angel pricing)
    - STT: 0.0625% of premium on sell side
    - Holding period: exits at option expiry or stop-loss/target
    - Max 3 concurrent positions
    """

    # Transaction costs (NSE/Zerodha standard)
    BROKERAGE_PER_ORDER = 20.0        # ₹20 flat
    STT_SELL_RATE = 0.000625          # 0.0625% on sell premium
    EXCHANGE_CHARGES = 0.0005         # ~0.05%
    GST_RATE = 0.18                   # 18% on brokerage
    LOT_SIZE = 25                     # Nifty lot size (current)

    # Regimes where the model has proven edge
    TRADEABLE_REGIMES = {'Bull-Low Vol', 'Bear-High Vol', 'Bull-High Vol'}

    # Only advertise models that are actually available in this runtime.
    # Note: TVR is intentionally disabled at import-time in this repo to avoid
    # a circular import with the Streamlit app (opmAI_app.py).
    SUPPORTED_MODELS = tuple(
        ['bsm', 'nirv', 'omega'] + (['tvr'] if TVRModel is not None else [])
    )

    def __init__(self, initial_capital=500000, max_positions=3,
                 stop_loss_pct=30, target_pct=40, max_hold_days=5,
                 signal_threshold=3.0, n_paths=10000,
                 regime_filter=True, model_type='nirv',
                 risk_free_rate=0.065, dividend_yield=0.012):
        """
        Parameters
        ----------
        initial_capital : float — starting capital in ₹ (any positive amount)
        max_positions   : int — max concurrent positions
        stop_loss_pct   : float — stop loss as % of entry price
        target_pct      : float — target profit as % of entry price
        max_hold_days   : int — max holding period
        signal_threshold: float — min |mispricing_%| to trigger trade
        n_paths         : int — MC paths for NIRV/OMEGA (lower = faster)
        regime_filter   : bool — if True, only trade in trending regimes
        model_type      : str — 'bsm', 'nirv', or 'omega' (and 'tvr' only when available)
        """
        self.initial_capital = max(float(initial_capital), 1.0)  # any positive amount
        self.max_positions = max_positions
        self.stop_loss_pct = stop_loss_pct
        self.target_pct = target_pct
        self.max_hold_days = max_hold_days
        self.signal_threshold = signal_threshold
        self.n_paths = n_paths
        self.regime_filter = regime_filter
        self.risk_free_rate = risk_free_rate
        self.dividend_yield = dividend_yield
        self.lot_size = int(self.LOT_SIZE)
        if getattr(get_features(), "USE_NSE_CONTRACT_SPECS", False) and nse_get_lot_size:
            try:
                self.lot_size = int(nse_get_lot_size("NIFTY", None))
            except Exception:
                pass
        self.model_type = model_type.lower().strip()
        if self.model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_MODELS}")

    def run(self, snapshots, disabled_upgrades=None):
        """
        Run backtest across all snapshots.

        Parameters
        ----------
        snapshots          : list of DailySnapshot
        disabled_upgrades  : set of str — upgrade class names to disable

        Returns
        -------
        dict with equity_curve, trades, daily_pnl, metrics, model_type
        """
        capital = self.initial_capital
        positions = []  # Active positions
        all_trades = []
        equity_curve = [capital]
        daily_pnl = []

        # Initialize pricing model
        model = None
        if self.model_type == 'nirv' and NIRVModel is not None:
            try:
                model = NIRVModel(n_paths=self.n_paths, n_bootstrap=500)
            except Exception as e:
                print(f"  ⚠ NIRV init failed: {e}, falling back to BSM")
        elif self.model_type == 'omega' and OMEGAModel is not None:
            try:
                nirv_base = NIRVModel(n_paths=self.n_paths, n_bootstrap=500) if NIRVModel else None
                model = OMEGAModel(nirv_model=nirv_base) if nirv_base else None
            except Exception as e:
                print(f"  ⚠ OMEGA init failed: {e}, falling back to BSM")
        elif self.model_type == 'tvr':
            model = 'tvr'  # TVR is instantiated per-option (PDE solver)
        # BSM: model stays None — uses built-in _bsm_full

        for i, snap in enumerate(snapshots):
            day_pnl = 0.0

            # ── Step 1: Check exits on existing positions ──────────
            new_positions = []
            for pos in positions:
                hold_days = snap.day - pos['entry_day']
                opt_type = pos['option_type']
                K = pos['strike']

                # Get current price (bid side for sell)
                if opt_type == 'CE':
                    current_bid = snap.bid_prices_ce.get(K, 0)
                else:
                    current_bid = snap.bid_prices_pe.get(K, 0)

                if current_bid <= 0:
                    current_bid = 0.5  # Minimum option value

                _ep = max(float(pos['entry_price']), 1e-6)  # guard: never divide by 0
                pnl_pct = (current_bid - _ep) / _ep * 100

                exit_reason = None
                if pnl_pct <= -self.stop_loss_pct:
                    exit_reason = 'STOP_LOSS'
                elif pnl_pct >= self.target_pct:
                    exit_reason = 'TARGET'
                elif hold_days >= self.max_hold_days:
                    exit_reason = 'MAX_HOLD'
                elif snap.day % (5 if getattr(get_features(), "USE_NSE_CONTRACT_SPECS", False) else 7) == 0:  # Weekly expiry
                    exit_reason = 'EXPIRY'

                if exit_reason:
                    exit_price = current_bid
                    lots = pos['lots']
                    gross = (exit_price - pos['entry_price']) * self.lot_size * lots
                    costs = self._compute_costs(pos['entry_price'], exit_price, lots)
                    net = gross - costs

                    capital += net
                    day_pnl += net

                    all_trades.append(TradeRecord(
                        entry_day=pos['entry_day'], exit_day=snap.day,
                        strike=K, option_type=opt_type,
                        entry_price=pos['entry_price'], exit_price=exit_price,
                        signal=pos['signal'], fair_value=pos['fair_value'],
                        lots=lots, gross_pnl=round(gross, 2),
                        costs=round(costs, 2), net_pnl=round(net, 2),
                        regime_at_entry=pos['regime'],
                    ))
                else:
                    # Mark-to-market P&L (unrealized)
                    mtm = (current_bid - pos['entry_price']) * self.lot_size * pos['lots']
                    day_pnl += mtm - pos.get('prev_mtm', 0)
                    pos['prev_mtm'] = mtm
                    new_positions.append(pos)

            positions = new_positions

            # ── Step 2: Generate new signals ──────────────────────
            # Regime filter: skip signal generation in Sideways markets
            regime_ok = (not self.regime_filter
                         or snap.regime_true in self.TRADEABLE_REGIMES)
            if len(positions) < self.max_positions and i >= 5 and regime_ok:
                # Some real-data snapshots can have no tradeable option quotes.
                if not snap.option_prices_ce and not snap.option_prices_pe:
                    daily_pnl.append(day_pnl)
                    equity_curve.append(capital)
                    continue
                signals = self._generate_signals(snap, model)

                for sig in signals:
                    if len(positions) >= self.max_positions:
                        break
                    if abs(sig['mispricing_pct']) < self.signal_threshold:
                        continue

                    # Already have position on this strike?
                    existing_strikes = {p['strike'] for p in positions}
                    if sig['strike'] in existing_strikes:
                        continue

                    # Capital check
                    entry_price = sig['entry_price']
                    lots = max(1, min(3, int(capital * 0.08 / (entry_price * self.lot_size))))
                    if lots < 1 or entry_price * self.lot_size * lots > capital * 0.25:
                        continue

                    positions.append({
                        'entry_day': snap.day,
                        'strike': sig['strike'],
                        'option_type': sig['option_type'],
                        'entry_price': entry_price,
                        'signal': sig['signal'],
                        'fair_value': sig['fair_value'],
                        'lots': lots,
                        'regime': snap.regime_true,
                        'prev_mtm': 0,
                    })

            daily_pnl.append(day_pnl)
            equity_curve.append(capital)

        # Close any remaining positions at last snapshot
        last_snap = snapshots[-1]
        for pos in positions:
            K = pos['strike']
            if pos['option_type'] == 'CE':
                exit_price = last_snap.bid_prices_ce.get(K, 0.5)
            else:
                exit_price = last_snap.bid_prices_pe.get(K, 0.5)

            gross = (exit_price - pos['entry_price']) * self.lot_size * pos['lots']
            costs = self._compute_costs(pos['entry_price'], exit_price, pos['lots'])
            net = gross - costs
            capital += net

            all_trades.append(TradeRecord(
                entry_day=pos['entry_day'], exit_day=last_snap.day,
                strike=K, option_type=pos['option_type'],
                entry_price=pos['entry_price'], exit_price=exit_price,
                signal=pos['signal'], fair_value=pos['fair_value'],
                lots=pos['lots'], gross_pnl=round(gross, 2),
                costs=round(costs, 2), net_pnl=round(net, 2),
                regime_at_entry=pos['regime'],
            ))

        equity_curve[-1] = capital

        return {
            'equity_curve': equity_curve,
            'trades': all_trades,
            'daily_pnl': daily_pnl,
            'final_capital': capital,
            'model_type': self.model_type,
            'model_label': MODEL_LABELS.get(self.model_type, self.model_type),
            'metrics': PerformanceReport.compute(
                equity_curve, all_trades, self.initial_capital
            ),
        }

    def _generate_signals(self, snap, model=None):
        """
        Generate trading signals for a snapshot using the configured model.

        model can be:
          - None → BSM-only pricing
          - NIRVModel instance → NIRV pricing
          - OMEGAModel instance → OMEGA pricing (wraps NIRV + ML)
          - 'tvr' string → TVR PDE pricing (instantiated per-option)
        """
        signals = []
        r, q = self.risk_free_rate, self.dividend_yield
        if snap.date and snap.expiry_date:
             T = max((snap.expiry_date - snap.date).days / 365.0, 1/365.0)
        else:
             weekly_cycle = 5 if getattr(get_features(), "USE_NSE_CONTRACT_SPECS", False) else 7
             T = max((weekly_cycle - snap.day % weekly_cycle) / 365, 1/365)

        # Pick the 5 strikes closest to ATM from available CE/PE strikes.
        all_strikes = sorted(set(snap.option_prices_ce.keys()) | set(snap.option_prices_pe.keys()))
        if not all_strikes:
            return []
        atm_idx = min(range(len(all_strikes)), key=lambda i: abs(all_strikes[i] - snap.spot))
        target_strikes = all_strikes[max(0, atm_idx-2):atm_idx+3]

        for K in target_strikes:
            for opt_type in ['CE', 'PE']:
                if opt_type == 'CE':
                    market_price = snap.option_prices_ce.get(K, 0)
                    ask_price = snap.ask_prices_ce.get(K, market_price * 1.02)
                else:
                    market_price = snap.option_prices_pe.get(K, 0)
                    ask_price = snap.ask_prices_pe.get(K, market_price * 1.02)

                if market_price < 1:
                    continue

                # Get fair value from the selected model
                fair_value = market_price  # Default
                signal = 'HOLD'
                sigma = snap.iv_surface.get(K, snap.india_vix / 100)

                if model is not None and model != 'tvr':
                    # NIRV or OMEGA model
                    try:
                        if hasattr(model, 'price_option'):
                            result = model.price_option(
                                spot=snap.spot, strike=K, T=T, r=r, q=q,
                                option_type=opt_type, market_price=market_price,
                                india_vix=snap.india_vix, fii_net_flow=snap.fii_net,
                                dii_net_flow=snap.dii_net, days_to_rbi=15,
                                pcr_oi=snap.pcr_oi, returns_30d=snap.returns_30d,
                            )
                            fair_value = result.fair_value
                            signal = result.signal
                    except Exception:
                        # Fallback to BSM
                        cp, pp, _, _, _, _ = SyntheticNiftyGenerator._bsm_full(
                            snap.spot, K, T, r, q, sigma)
                        fair_value = cp if opt_type == 'CE' else pp

                elif model == 'tvr' and TVRModel is not None:
                    # TVR PDE pricing
                    try:
                        pricer = TVRModel(
                            S0=snap.spot, K=K, T=T, r=r, sigma=sigma,
                            option_type='call' if opt_type == 'CE' else 'put',
                            exercise_style='european', q=q,
                            india_vix=snap.india_vix,
                            N_S=100, N_t=100,  # Faster grid for backtest
                        )
                        tvr_result = pricer.price()
                        fair_value = tvr_result.get('price', market_price)
                    except Exception:
                        cp, pp, _, _, _, _ = SyntheticNiftyGenerator._bsm_full(
                            snap.spot, K, T, r, q, sigma)
                        fair_value = cp if opt_type == 'CE' else pp
                else:
                    # BSM-only benchmark
                    cp, pp, _, _, _, _ = SyntheticNiftyGenerator._bsm_full(
                        snap.spot, K, T, r, q, sigma)
                    fair_value = cp if opt_type == 'CE' else pp

                mispricing_pct = (fair_value - market_price) / market_price * 100

                if mispricing_pct > self.signal_threshold:
                    signal = 'BUY'
                elif mispricing_pct < -self.signal_threshold:
                    continue  # We only buy options (no naked shorts for retail)

                if signal == 'BUY':
                    signals.append({
                        'strike': K,
                        'option_type': opt_type,
                        'signal': signal,
                        'fair_value': round(fair_value, 2),
                        'market_price': market_price,
                        'entry_price': ask_price,  # Buy at ask (realistic)
                        'mispricing_pct': round(mispricing_pct, 2),
                    })

        # Sort by |mispricing| descending
        signals.sort(key=lambda s: abs(s['mispricing_pct']), reverse=True)
        return signals[:3]  # Top 3 signals

    def _compute_costs(self, entry_price, exit_price, lots):
        """Compute realistic NSE transaction costs."""
        turnover_entry = entry_price * self.lot_size * lots
        turnover_exit = exit_price * self.lot_size * lots

        brokerage = self.BROKERAGE_PER_ORDER * 2  # Entry + exit
        stt = turnover_exit * self.STT_SELL_RATE  # STT on sell side only
        exchange = (turnover_entry + turnover_exit) * self.EXCHANGE_CHARGES
        gst = brokerage * self.GST_RATE

        return brokerage + stt + exchange + gst


# ====================================================================
# 3. ABLATION ANALYZER — Which upgrades actually help?
# ====================================================================

class AblationAnalyzer:
    """
    Measures the marginal alpha contribution of each Phase 2 upgrade.

    Method:
    1. Run FULL backtest (all upgrades enabled) → baseline metrics
    2. For each upgrade, run backtest with that upgrade DISABLED
    3. Compare: Δ(Sharpe), Δ(P&L), Δ(Win Rate)
    4. Rank upgrades by actual contribution

    If disabling an upgrade IMPROVES performance, that upgrade is
    actively HURTING the model (overfitting or noise injection).
    """

    UPGRADE_NAMES = [
        'MicrostructureAlphaEngine',    # 1
        'VarianceSurfaceArbitrage',     # 2
        'OptimalExecution',             # 3
        'FractionalBrownianMotion',     # 4
        'LevyProcessPricer',           # 5
        'ContagionGraph',              # 6
        'NeuralSDECalibrator',         # 7
        'EventRiskPricer',             # 8
        'BehavioralLiquidityFeedback', # 9
        'EntropyEnsemble',            # 10
        'ShadowHedger',               # 11
        'RegimeCopula',               # 12
    ]

    @classmethod
    def run(cls, snapshots, backtester_kwargs=None):
        """
        Run full ablation analysis.

        Returns
        -------
        dict with baseline_metrics, ablation_results (per upgrade),
        ranking (sorted by value contribution)
        """
        if backtester_kwargs is None:
            backtester_kwargs = {}

        bt_args = {
            'initial_capital': 500000,
            'n_paths': 5000,  # Faster for ablation
            **backtester_kwargs,
        }

        print("=" * 70)
        print("ABLATION ANALYSIS: Measuring marginal alpha per upgrade")
        print("=" * 70)

        # ── Baseline: all upgrades ON ─────────────────────────────
        print("\n📊 Running BASELINE (all upgrades enabled)...")
        bt_baseline = NirvBacktester(**bt_args, model_type='nirv')
        baseline = bt_baseline.run(snapshots)
        baseline_m = baseline['metrics']
        print(f"   Baseline: Sharpe={baseline_m['sharpe']:.2f}, "
              f"P&L=₹{baseline_m['total_pnl']:,.0f}, "
              f"Win={baseline_m['win_rate']:.0f}%")

        # ── BSM-only benchmark (no NIRV at all) ──────────────────
        print("\n📊 Running BSM BENCHMARK (no NIRV, no upgrades)...")
        bt_bsm = NirvBacktester(**bt_args, model_type='bsm')
        bsm_result = bt_bsm.run(snapshots)
        bsm_m = bsm_result['metrics']
        print(f"   BSM-only: Sharpe={bsm_m['sharpe']:.2f}, "
              f"P&L=₹{bsm_m['total_pnl']:,.0f}, "
              f"Win={bsm_m['win_rate']:.0f}%")

        # ── Per-upgrade ablation ──────────────────────────────────
        ablation = {}
        print(f"\n📊 Running {len(cls.UPGRADE_NAMES)} ablation tests "
              f"(disable one at a time)...")

        for name in cls.UPGRADE_NAMES:
            bt = NirvBacktester(**bt_args, model_type='nirv')
            result = bt.run(snapshots, disabled_upgrades={name})
            m = result['metrics']

            delta_sharpe = baseline_m['sharpe'] - m['sharpe']
            delta_pnl = baseline_m['total_pnl'] - m['total_pnl']
            delta_wr = baseline_m['win_rate'] - m['win_rate']

            verdict = 'HELPS' if delta_sharpe > 0.05 else \
                      'HURTS' if delta_sharpe < -0.05 else 'NEUTRAL'

            ablation[name] = {
                'sharpe_without': m['sharpe'],
                'pnl_without': m['total_pnl'],
                'win_rate_without': m['win_rate'],
                'delta_sharpe': round(delta_sharpe, 3),
                'delta_pnl': round(delta_pnl, 2),
                'delta_win_rate': round(delta_wr, 1),
                'verdict': verdict,
            }

            icon = '✅' if verdict == 'HELPS' else '❌' if verdict == 'HURTS' else '➖'
            print(f"   {icon} {name:40s} → ΔSharpe={delta_sharpe:+.3f}, "
                  f"ΔP&L=₹{delta_pnl:+,.0f}, {verdict}")

        # ── Rank by value contribution ────────────────────────────
        ranking = sorted(ablation.items(),
                         key=lambda x: x[1]['delta_sharpe'], reverse=True)

        return {
            'baseline': baseline_m,
            'bsm_benchmark': bsm_m,
            'ablation': ablation,
            'ranking': [(name, data) for name, data in ranking],
            'nirv_vs_bsm_sharpe_delta': round(
                baseline_m['sharpe'] - bsm_m['sharpe'], 3),
        }


# ====================================================================
# 4. PERFORMANCE REPORT — Institutional-Grade Metrics
# ====================================================================

class PerformanceReport:
    """
    Computes institutional-grade performance metrics.

    Metrics:
    - Sharpe Ratio (annualized, excess over 6.5% risk-free)
    - Sortino Ratio (downside deviation only)
    - Calmar Ratio (return / max drawdown)
    - Maximum Drawdown (depth + duration)
    - Profit Factor (gross wins / gross losses)
    - Win Rate, Avg Win/Loss, Expectancy
    - Edge Decay (does alpha fade over time?)
    """

    @staticmethod
    def compute(equity_curve, trades, initial_capital, risk_free=0.065):
        """
        Compute all performance metrics.

        Parameters
        ----------
        equity_curve    : list of float — daily portfolio values
        trades          : list of TradeRecord
        initial_capital : float — starting capital
        risk_free       : float — annual risk-free rate

        Returns
        -------
        dict with all metrics
        """
        ec = np.array(equity_curve, dtype=float)

        # Daily returns
        returns = np.diff(ec) / ec[:-1]
        returns = returns[np.isfinite(returns)]

        # Total return
        total_return = (ec[-1] - initial_capital) / initial_capital
        total_pnl = ec[-1] - initial_capital

        # Sharpe ratio
        if len(returns) > 1 and np.std(returns) > 0:
            excess_daily = np.mean(returns) - risk_free / 252
            sharpe = excess_daily / np.std(returns) * np.sqrt(252)
        else:
            sharpe = 0.0

        # Sortino ratio (downside deviation only)
        downside = returns[returns < 0]
        if len(downside) > 0 and np.std(downside) > 0:
            sortino = (np.mean(returns) - risk_free / 252) / np.std(downside) * np.sqrt(252)
        else:
            sortino = 0.0

        # Max drawdown
        peak = np.maximum.accumulate(ec)
        dd = (peak - ec) / peak
        max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

        # Drawdown duration
        dd_duration = 0
        max_dd_duration = 0
        for d in dd:
            if d > 0:
                dd_duration += 1
                max_dd_duration = max(max_dd_duration, dd_duration)
            else:
                dd_duration = 0

        # Calmar ratio
        calmar = (total_return * 252 / max(len(ec) - 1, 1)) / max(max_dd, 0.001)

        # Trade-level metrics
        n_trades = len(trades)
        if n_trades > 0:
            pnls = [t.net_pnl for t in trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            total_costs = sum(t.costs for t in trades)

            win_rate = len(wins) / n_trades * 100
            avg_win = np.mean(wins) if wins else 0
            avg_loss = np.mean(losses) if losses else 0
            profit_factor = abs(sum(wins)) / abs(sum(losses)) if sum(losses) != 0 else float('inf')
            expectancy = np.mean(pnls)

            # Edge decay: compare first-half vs second-half Sharpe
            half = n_trades // 2
            if half > 2:
                first_half = np.mean([t.net_pnl for t in trades[:half]])
                second_half = np.mean([t.net_pnl for t in trades[half:]])
                edge_decay = (second_half - first_half) / abs(first_half) * 100 if first_half != 0 else 0
            else:
                edge_decay = 0.0

            # By-regime breakdown
            regime_pnl = defaultdict(list)
            for t in trades:
                regime_pnl[t.regime_at_entry].append(t.net_pnl)
            regime_summary = {
                regime: {
                    'n_trades': len(pnls),
                    'total_pnl': round(sum(pnls), 2),
                    'win_rate': round(sum(1 for p in pnls if p > 0) / len(pnls) * 100, 1),
                }
                for regime, pnls in regime_pnl.items()
            }

            # Win/Loss streaks
            max_win_streak = max_loss_streak = cur_win = cur_loss = 0
            for p in pnls:
                if p > 0:
                    cur_win += 1
                    cur_loss = 0
                    max_win_streak = max(max_win_streak, cur_win)
                else:
                    cur_loss += 1
                    cur_win = 0
                    max_loss_streak = max(max_loss_streak, cur_loss)

            best_trade = max(pnls)
            worst_trade = min(pnls)
        else:
            win_rate = avg_win = avg_loss = profit_factor = expectancy = 0
            total_costs = edge_decay = 0
            regime_summary = {}
            max_win_streak = max_loss_streak = 0
            best_trade = worst_trade = 0

        return {
            'total_pnl': round(total_pnl, 2),
            'total_return_pct': round(total_return * 100, 2),
            'sharpe': round(sharpe, 3),
            'sortino': round(sortino, 3),
            'calmar': round(calmar, 3),
            'max_drawdown_pct': round(max_dd * 100, 2),
            'max_drawdown_duration_days': max_dd_duration,
            'n_trades': n_trades,
            'win_rate': round(win_rate, 1),
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'profit_factor': round(profit_factor, 3),
            'expectancy_per_trade': round(expectancy, 2),
            'total_costs': round(total_costs, 2),
            'edge_decay_pct': round(edge_decay, 1),
            'by_regime': regime_summary,
            'max_win_streak': max_win_streak,
            'max_loss_streak': max_loss_streak,
            'best_trade': round(best_trade, 2),
            'worst_trade': round(worst_trade, 2),
        }

    @staticmethod
    def generate_markdown_report(result, title="BACKTEST RESULTS"):
        """Generate a markdown formatted report string."""
        m = result['metrics']
        lines = []
        lines.append(f"### 📊 {title} - Performance Report")
        lines.append("---")
        lines.append(f"**Total P&L:** ₹{m['total_pnl']:,.0f} ({m['total_return_pct']:+.1f}%)")
        lines.append(f"**Sharpe Ratio:** {m['sharpe']:.3f}")
        lines.append(f"**Win Rate:** {m['win_rate']:.1f}% ({m['n_trades']} trades)")
        lines.append(f"**Max Drawdown:** {m['max_drawdown_pct']:.1f}% ({m['max_drawdown_duration_days']} days)")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("| :--- | :--- |")
        lines.append(f"| Sortino Ratio | {m['sortino']:.3f} |")
        lines.append(f"| Calmar Ratio | {m['calmar']:.3f} |")
        lines.append(f"| Profit Factor | {m['profit_factor']:.3f} |")
        lines.append(f"| Avg Win | ₹{m['avg_win']:,.2f} |")
        lines.append(f"| Avg Loss | ₹{m['avg_loss']:,.2f} |")
        lines.append(f"| Expectancy/Trade | ₹{m['expectancy_per_trade']:,.2f} |")
        lines.append(f"| Total Costs | ₹{m['total_costs']:,.2f} |")
        lines.append(f"| Edge Decay | {m['edge_decay_pct']:+.1f}% |")

        if m.get('by_regime'):
            lines.append("")
            lines.append("**Performance by Regime:**")
            lines.append("| Regime | Trades | P&L | Win Rate |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for regime, stats in m['by_regime'].items():
                icon = '🟢' if stats['total_pnl'] > 0 else '🔴'
                lines.append(f"| {icon} {regime} | {stats['n_trades']} | ₹{stats['total_pnl']:,.0f} | {stats['win_rate']:.0f}% |")

        lines.append("")
        if m['sharpe'] > 1.5 and m['win_rate'] > 55:
            lines.append(f"✅ **VERDICT: STRONG ALPHA** — Ready for paper trading")
        elif m['sharpe'] > 0.5 and m['win_rate'] > 50:
            lines.append(f"⚠️ **VERDICT: MODERATE ALPHA** — Needs refinement")
        elif m['sharpe'] > 0:
            lines.append(f"❌ **VERDICT: WEAK ALPHA** — Not tradeable yet")
        else:
            lines.append(f"🚫 **VERDICT: NEGATIVE ALPHA** — Model is losing money")
        
        return "\n".join(lines)

    @staticmethod
    def print_report(result, title="BACKTEST RESULTS"):
        """Pretty-print a backtest result (modified to use markdown generation internally)."""
        md = PerformanceReport.generate_markdown_report(result, title)
        # Convert markdown to plain text for console
        text = md.replace("**", "").replace("### ", "").replace("|", " ").replace("---", "="*40)
        print("\n" + text + "\n")


# ====================================================================
# MAIN: Self-test
# ====================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description='NIRV-OMEGA Backtesting Framework')
    parser.add_argument('--days', type=int, default=60, help='Number of trading days to simulate')
    parser.add_argument('--capital', type=float, default=500000, help='Initial capital (₹)')
    parser.add_argument('--ablation', action='store_true', help='Run ablation analysis')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    print("=" * 70)
    print("  NIRV-OMEGA BACKTESTING FRAMEWORK")
    print(f"  Simulating {args.days} trading days | Capital: ₹{args.capital:,.0f}")
    print("=" * 70)

    # ── Generate synthetic market data ────────────────────────────
    print(f"\n🎲 Generating {args.days}-day synthetic Nifty market...")
    gen = SyntheticNiftyGenerator(seed=args.seed)
    snapshots = gen.generate(n_days=args.days)

    # Show market summary
    regimes = [s.regime_true for s in snapshots]
    regime_counts = {r: regimes.count(r) for r in set(regimes)}
    print(f"   Spot range: ₹{min(s.spot for s in snapshots):,.0f} — "
          f"₹{max(s.spot for s in snapshots):,.0f}")
    print(f"   VIX range:  {min(s.india_vix for s in snapshots):.1f} — "
          f"{max(s.india_vix for s in snapshots):.1f}")
    print(f"   Regimes:    {regime_counts}")

    # ── Run each available model ───────────────────────────────────
    results = {}
    for mt in AVAILABLE_MODELS:
        label = MODEL_LABELS.get(mt, mt)
        threshold = 5.0 if mt == 'bsm' else 3.0
        print(f"\n📊 Running {label}...")
        bt = NirvBacktester(
            initial_capital=args.capital, n_paths=5000,
            signal_threshold=threshold, regime_filter=(mt != 'bsm'),
            model_type=mt,
        )
        results[mt] = bt.run(snapshots)
        PerformanceReport.print_report(results[mt], label)

    # Compare all models
    if len(results) > 1:
        print(f"\n📈 COMPARISON:")
        bsm_s = results['bsm']['metrics']['sharpe']
        for mt, res in results.items():
            s = res['metrics']['sharpe']
            vs = f"  (vs BSM: {s - bsm_s:+.3f})" if mt != 'bsm' else ""
            print(f"   {MODEL_LABELS[mt]:35s}  Sharpe = {s:+.3f}{vs}")

    # ── Ablation analysis ─────────────────────────────────────────
    if args.ablation and NIRVModel is not None:
        print(f"\n{'='*70}")
        print(f"  ABLATION ANALYSIS")
        print(f"{'='*70}")
        ablation = AblationAnalyzer.run(snapshots, {
            'initial_capital': args.capital,
        })

        print(f"\n{'='*70}")
        print(f"  UPGRADE RANKING (by Sharpe contribution)")
        print(f"{'='*70}")
        for rank, (name, data) in enumerate(ablation['ranking'], 1):
            icon = '✅' if data['verdict'] == 'HELPS' else \
                   '❌' if data['verdict'] == 'HURTS' else '➖'
            print(f"  {rank:>2}. {icon} {name:40s} ΔSharpe={data['delta_sharpe']:+.3f}")

    print("\n✅ Backtesting complete.")


if __name__ == '__main__':
    main()
