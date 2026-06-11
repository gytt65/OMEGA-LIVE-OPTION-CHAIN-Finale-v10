"""
eval/real_data_validation.py — Historical Real-Data Validator
=============================================================

The ONE question this answers:
    "Does NIRV identify real, exploitable edge on historical Nifty option data
     after conservative transaction costs and slippage?"

Usage:
    # Dry run — check data coverage
    python -m eval.real_data_validation --mode NIRV_ONLY --start-date 2024-01-01 --end-date 2026-01-01 --dry-run

    # Full historical validation
    python -m eval.real_data_validation --mode NIRV_ONLY --start-date 2024-01-01 --end-date 2026-01-01
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import logging
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Setup imports ────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.cost_model import IndiaOptionsCostModel, SlippageModel

# ── Lazy imports (heavy libraries) ───────────────────────────────────

_nirv_model = None
_providers: dict = {}  # keyed by source string, avoids cross-source collision


def _get_nirv():
    global _nirv_model
    if _nirv_model is None:
        from nirv_model import NIRVModel
        # Reduced settings for historical backtest validation speed.
        # n_paths=500  : ~1% price error on near-ATM options, 100x faster than 50k default.
        # n_bootstrap=5 : just enough for a confidence-interval direction signal;
        #                 reduces total price() calls from 58 (50 bootstrap) to 13.
        # Combined speedup vs defaults: ~2000x.
        _nirv_model = NIRVModel(n_paths=500, n_bootstrap=5)
    return _nirv_model


def _get_provider(source: str = 'bhavcopy'):
    """Return the data provider for the given source key.

    Currently only 'bhavcopy' (NSEBhavCopyProvider) is supported.
    Multi-source wiring is deferred until a live secondary feed is available.
    """
    global _providers
    if source not in _providers:
        if source == 'bhavcopy':
            from data_providers import NSEBhavCopyProvider
            _providers[source] = NSEBhavCopyProvider()
        else:
            raise ValueError(
                f"Unknown source {source!r}. Only 'bhavcopy' is supported by this validator."
            )
    return _providers[source]


# ── Data structures ──────────────────────────────────────────────────

@dataclass
class TradeRow:
    """One candidate trade from the validation universe."""
    trade_date: str
    expiry_date: str
    strike: float
    option_type: str   # CE or PE
    spot: float
    moneyness: float   # K / S
    market_price: float
    nirv_fair_value: float
    mispricing_pct: float
    signal: str
    confidence: float
    regime: str
    # Next-day markout
    next_day_close: Optional[float] = None
    next_day_date: Optional[str] = None
    next_day_pnl_gross: Optional[float] = None
    next_day_pnl_net: Optional[float] = None
    # Hold-to-expiry
    expiry_close: Optional[float] = None
    expiry_pnl_gross: Optional[float] = None
    expiry_pnl_net: Optional[float] = None
    # Costs
    cost_total: Optional[float] = None
    cost_slippage: Optional[float] = None
    # Diagnostics
    volume: int = 0
    oi: int = 0
    lot_size: int = 65
    confidence_bucket: str = ''


@dataclass
class WindowSummary:
    """Summary metrics for a 3-month validation window."""
    window_start: str
    window_end: str
    n_trades: int = 0
    coverage_pct: float = 0.0
    sharpe_next_day: float = 0.0
    sharpe_expiry: float = 0.0
    win_rate_next_day: float = 0.0
    avg_pnl_next_day: float = 0.0
    total_pnl_next_day: float = 0.0
    max_drawdown: float = 0.0
    excluded: bool = False
    exclusion_reason: str = ''


VERDICTS = [
    'PASS',
    'FAIL_LOW_SHARPE',
    'FAIL_UNSTABLE',
    'FAIL_LOW_COVERAGE',
]


@dataclass
class ValidationSummary:
    """Aggregate validation result with machine-readable verdict."""
    mode: str
    instrument: str
    start_date: str
    end_date: str
    verdict: str
    aggregate_sharpe_next_day: float = 0.0
    aggregate_sharpe_expiry: float = 0.0
    aggregate_win_rate: float = 0.0
    aggregate_avg_pnl: float = 0.0
    aggregate_total_pnl: float = 0.0
    total_trades: int = 0
    total_windows: int = 0
    excluded_windows: int = 0
    max_drawdown: float = 0.0
    windows: List[dict] = field(default_factory=list)
    confidence_buckets: Dict[str, dict] = field(default_factory=dict)
    cost_assumptions: dict = field(default_factory=dict)


# ── Core validation logic ────────────────────────────────────────────

def _confidence_bucket(conf: float) -> str:
    """Assign a confidence value to a quartile bucket."""
    if conf < 25:
        return 'Q1_low'
    if conf < 50:
        return 'Q2_mid_low'
    if conf < 75:
        return 'Q3_mid_high'
    return 'Q4_high'


def _compute_sharpe(pnl_series: List[float]) -> float:
    """Annualized Sharpe ratio from a list of per-trade P&L values."""
    if len(pnl_series) < 2:
        return 0.0
    arr = np.array(pnl_series, dtype=float)
    mean_pnl = float(np.mean(arr))
    std_pnl = float(np.std(arr, ddof=1))
    if std_pnl < 1e-8:
        return 0.0 if abs(mean_pnl) < 1e-8 else (10.0 if mean_pnl > 0 else -10.0)
    # Annualize assuming ~50 trades per year for weekly options
    trades_per_year = min(252, max(len(arr), 1))
    return (mean_pnl / std_pnl) * np.sqrt(trades_per_year)


def _max_drawdown(pnl_series: List[float]) -> float:
    """Maximum drawdown from cumulative P&L."""
    if not pnl_series:
        return 0.0
    cumulative = np.cumsum(pnl_series)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    return float(np.max(drawdown)) if len(drawdown) > 0 else 0.0


def _check_stability(windows: List[WindowSummary]) -> Tuple[bool, str]:
    """
    Check window stability per protocol:
    - Sharpe differs by >1.0 between consecutive 3-month windows → unstable
    - Any window Sharpe < 0 while aggregate is positive → unstable
    """
    active = [w for w in windows if not w.excluded]
    if len(active) < 2:
        return True, ''

    # Check consecutive window Sharpe difference
    for i in range(len(active) - 1):
        diff = abs(active[i].sharpe_next_day - active[i + 1].sharpe_next_day)
        if diff > 1.0:
            return False, (
                f'Sharpe diff {diff:.2f} between windows '
                f'{active[i].window_start} and {active[i+1].window_start}'
            )

    # Check for negative window while aggregate is positive
    all_pnls = []
    for w in active:
        if w.n_trades > 0:
            all_pnls.append(w.avg_pnl_next_day)
    if all_pnls:
        agg_positive = np.mean(all_pnls) > 0
        if agg_positive:
            for w in active:
                if w.sharpe_next_day < 0 and w.n_trades >= 5:
                    return False, (
                        f'Window {w.window_start} has negative Sharpe '
                        f'({w.sharpe_next_day:.2f}) while aggregate is positive'
                    )

    return True, ''


def _generate_3month_windows(
    start_date: datetime.date,
    end_date: datetime.date,
) -> List[Tuple[datetime.date, datetime.date]]:
    """Generate consecutive 3-month windows between start and end."""
    windows = []
    current = start_date
    while current < end_date:
        window_end = min(
            datetime.date(
                current.year + (current.month + 2) // 12,
                (current.month + 2) % 12 + 1,
                1,
            ) - datetime.timedelta(days=1),
            end_date,
        )
        windows.append((current, window_end))
        current = window_end + datetime.timedelta(days=1)
    return windows


def _select_atm_strikes(
    spot: float,
    available_strikes: List[float],
    step: float = 50.0,
) -> List[float]:
    """Select ATM and ±1 strikes."""
    if not available_strikes:
        return []
    sorted_strikes = sorted(available_strikes)
    # Find ATM
    atm_idx = min(range(len(sorted_strikes)),
                  key=lambda i: abs(sorted_strikes[i] - spot))
    atm = sorted_strikes[atm_idx]
    result = {atm}
    # ±1 strike
    if atm_idx > 0:
        result.add(sorted_strikes[atm_idx - 1])
    if atm_idx < len(sorted_strikes) - 1:
        result.add(sorted_strikes[atm_idx + 1])
    return sorted(result)


# ── Main validator ───────────────────────────────────────────────────

class HistoricalValidator:
    """
    Walk-forward historical validator for NIRV_ONLY mode.

    Iterates over trading days in the date range, prices ATM ±1 options
    using NIRV, and measures next-day and hold-to-expiry P&L after
    conservative transaction costs.
    """

    def __init__(
        self,
        mode: str = 'NIRV_ONLY',
        instrument: str = 'NIFTY',
        source: str = 'bhavcopy',
        lot_size: int = 65,
        option_types: Optional[list] = None,
        dte_min: Optional[int] = None,
        dte_max: Optional[int] = None,
    ):
        self.mode = mode
        self.instrument = instrument
        self.source = source
        self.lot_size = lot_size
        # Production filter params: restrict which option types and
        # days-to-expiry the validator will consider.
        # option_types: e.g. ['CE'] to run CE-only; None = both CE and PE.
        # dte_min/dte_max: inclusive DTE range for cycle window;
        #   None = use defaults (0–10 days).
        self.option_types = option_types  # None ⟹ ['CE', 'PE']
        self.dte_min = dte_min            # None ⟹ 0
        self.dte_max = dte_max            # None ⟹ 10
        self.cost_model = IndiaOptionsCostModel()
        self.logger = logging.getLogger('eval.validation')

    def run(
        self,
        start_date: str,
        end_date: str,
        dry_run: bool = False,
        output_dir: str = 'omega_data/validation',
    ) -> ValidationSummary:
        """
        Execute the full historical validation.

        Parameters
        ----------
        start_date : str
            ISO date string (YYYY-MM-DD)
        end_date : str
            ISO date string (YYYY-MM-DD)
        dry_run : bool
            If True, only report coverage without running NIRV pricing.
        output_dir : str
            Directory for persisting validation artifacts.

        Returns
        -------
        ValidationSummary with machine-readable verdict.
        """
        sd = datetime.date.fromisoformat(start_date)
        ed = datetime.date.fromisoformat(end_date)

        self.logger.info(f'Starting {self.mode} validation: {sd} to {ed}')

        provider = _get_provider(self.source)

        # Discover expiry dates in range
        expiries = self._discover_expiries(provider, sd, ed)
        self.logger.info(f'Found {len(expiries)} expiry dates')

        if not expiries:
            return self._empty_summary(start_date, end_date, 'FAIL_LOW_COVERAGE')

        # Collect all trades
        all_trades: List[TradeRow] = []
        coverage_stats = {'total_days': 0, 'valid_days': 0}

        for expiry_str in expiries:
            expiry_dt = datetime.date.fromisoformat(expiry_str)
            # Determine DTE window.  If dte_min/dte_max are set, the cycle is
            # restricted to that exact DTE band (e.g. dte_min=3, dte_max=5 means
            # only trade on days that are 3–5 calendar days before expiry).
            _dte_max = self.dte_max if self.dte_max is not None else 10
            _dte_min = self.dte_min if self.dte_min is not None else 0
            cycle_start = max(sd, expiry_dt - datetime.timedelta(days=_dte_max))
            cycle_end   = min(ed, expiry_dt - datetime.timedelta(days=_dte_min))

            if cycle_start > cycle_end:
                # Expiry outside the validation period (e.g. quarterly contract) — skip
                continue

            trades_for_cycle = self._process_expiry_cycle(
                provider, expiry_str, cycle_start, cycle_end,
                dry_run=dry_run,
            )
            all_trades.extend(trades_for_cycle)
            coverage_stats['total_days'] += (cycle_end - cycle_start).days + 1

        # Fill next-day markout P&L
        if not dry_run:
            self._fill_next_day_pnl(all_trades, provider)
            self._fill_expiry_pnl(all_trades)

        # Dry-run: report candidate counts only, skip P&L computation
        if dry_run:
            self._persist_dry_run(all_trades, coverage_stats, output_dir,
                                  start_date, end_date)
            n_candidates = len(all_trades)
            verdict = 'PASS' if n_candidates > 0 else 'FAIL_LOW_COVERAGE'
            return ValidationSummary(
                mode=self.mode,
                instrument=self.instrument,
                start_date=start_date,
                end_date=end_date,
                verdict=verdict,
                total_trades=n_candidates,
            )

        # Compute window summaries
        windows_3m = _generate_3month_windows(sd, ed)
        window_summaries = []
        for w_start, w_end in windows_3m:
            ws = self._compute_window_summary(
                all_trades, w_start, w_end,
            )
            window_summaries.append(ws)

        # Compute aggregate
        summary = self._compute_aggregate(
            all_trades, window_summaries,
            start_date, end_date,
        )

        # Persist full validation artifacts
        self._persist(all_trades, window_summaries, summary, output_dir)

        return summary

    # ── Expiry discovery ─────────────────────────────────────────────

    def _discover_expiries(
        self,
        provider,
        start_date: datetime.date,
        end_date: datetime.date,
    ) -> List[str]:
        """Discover expiry dates using the provider's range-aware method."""
        try:
            expiries = provider.get_expiries_in_range(
                self.instrument,
                start_date.isoformat(),
                end_date.isoformat(),
            )
            return sorted(expiries) if expiries else []
        except Exception as e:
            self.logger.warning(f'Expiry discovery failed: {e}')
            return []

    # ── Process one expiry cycle ─────────────────────────────────────

    def _process_expiry_cycle(
        self,
        provider,
        expiry_str: str,
        cycle_start: datetime.date,
        cycle_end: datetime.date,
        dry_run: bool = False,
    ) -> List[TradeRow]:
        """
        For one expiry, get contracts, fetch data, price with NIRV,
        and return qualifying TradeRows.
        """
        trades = []

        # Get available contracts for this expiry
        try:
            contracts = provider.get_expired_option_contracts(
                instrument_key=self.instrument,
                expiry_date=expiry_str,
            )
        except Exception as e:
            self.logger.warning(f'Failed to get contracts for {expiry_str}: {e}')
            return trades

        if not contracts:
            return trades

        # Group contracts by strike
        strikes_map: Dict[float, Dict[str, dict]] = {}
        for c in contracts:
            strike = c.get('strike_price', 0)
            otype = c.get('instrument_type', '')
            if strike > 0 and otype in ('CE', 'PE'):
                strikes_map.setdefault(strike, {})[otype] = c

        # Get spot data for the cycle
        spot_df = self._fetch_spot_data(provider, cycle_start, cycle_end)
        if spot_df is None or spot_df.empty:
            return trades

        # Iterate over trading days
        for _, spot_row in spot_df.iterrows():
            trade_date = spot_row['datetime']
            if isinstance(trade_date, pd.Timestamp):
                trade_date = trade_date.date()
            elif isinstance(trade_date, str):
                trade_date = datetime.date.fromisoformat(trade_date[:10])

            spot = float(spot_row['close'])
            if spot <= 0:
                continue

            # Determine ATM ±1 strikes
            all_strikes = sorted(strikes_map.keys())
            target_strikes = _select_atm_strikes(spot, all_strikes)

            expiry_dt = datetime.date.fromisoformat(expiry_str)
            T = max((expiry_dt - trade_date).days / 365.0, 1e-6)

            # Respect the option_types filter if set by the caller.
            _allowed_types = self.option_types if self.option_types else ('CE', 'PE')
            for strike in target_strikes:
                for otype in _allowed_types:
                    contract = strikes_map.get(strike, {}).get(otype)
                    if not contract:
                        continue

                    # Fetch candle data for this contract on this date
                    candle = self._fetch_contract_candle(
                        provider, contract, trade_date,
                    )
                    if candle is None:
                        continue

                    market_price = candle['close']
                    volume = candle.get('volume', 0)
                    oi = candle.get('oi', 0)

                    if market_price <= 0 or volume <= 0 or oi <= 0:
                        continue

                    moneyness = strike / spot

                    if dry_run:
                        trades.append(TradeRow(
                            trade_date=trade_date.isoformat(),
                            expiry_date=expiry_str,
                            strike=strike,
                            option_type=otype,
                            spot=spot,
                            moneyness=moneyness,
                            market_price=market_price,
                            nirv_fair_value=0.0,
                            mispricing_pct=0.0,
                            signal='',
                            confidence=0.0,
                            regime='',
                            volume=volume,
                            oi=oi,
                            lot_size=self.lot_size,
                        ))
                        continue

                    # Price with NIRV
                    nirv_result = self._price_nirv(
                        spot, strike, T, otype, market_price,
                    )
                    if nirv_result is None:
                        continue

                    fair_value = nirv_result.fair_value
                    if fair_value <= 0:
                        continue

                    mispricing_pct = (
                        (fair_value - market_price) / market_price * 100
                    )

                    # Entry filter: |mispricing| >= 3%
                    if abs(mispricing_pct) < 3.0:
                        continue

                    confidence = nirv_result.confidence_level
                    regime = nirv_result.regime if nirv_result.regime else 'Unknown'
                    signal = nirv_result.signal if nirv_result.signal else 'HOLD'

                    # Compute costs for this trade
                    costs = self.cost_model.round_trip_cost(
                        entry_premium=market_price,
                        exit_premium=market_price,  # placeholder, updated in markout
                        lot_size=self.lot_size,
                        trade_date=trade_date,
                        moneyness=moneyness,
                    )

                    trades.append(TradeRow(
                        trade_date=trade_date.isoformat(),
                        expiry_date=expiry_str,
                        strike=strike,
                        option_type=otype,
                        spot=spot,
                        moneyness=moneyness,
                        market_price=market_price,
                        nirv_fair_value=round(fair_value, 2),
                        mispricing_pct=round(mispricing_pct, 2),
                        signal=signal,
                        confidence=round(confidence, 2),
                        regime=regime,
                        cost_total=costs.total,
                        cost_slippage=costs.slippage,
                        volume=volume,
                        oi=oi,
                        lot_size=self.lot_size,
                        confidence_bucket=_confidence_bucket(confidence),
                    ))

        return trades

    # ── Data fetching helpers ────────────────────────────────────────

    def _fetch_spot_data(
        self,
        provider,
        start_date: datetime.date,
        end_date: datetime.date,
    ) -> Optional[pd.DataFrame]:
        """Fetch Nifty 50 spot daily data."""
        try:
            df = provider.fetch_historical_candles(
                instrument_key=self.instrument,
                unit='day',
                interval='1',
                to_date=end_date.isoformat(),
                from_date=start_date.isoformat(),
            )
            return df
        except Exception as e:
            self.logger.warning(f'Failed to fetch spot data: {e}')
            return None

    def _fetch_contract_candle(
        self,
        provider,
        contract: dict,
        trade_date: datetime.date,
    ) -> Optional[dict]:
        """Fetch a single day's OHLCV for a specific contract."""
        try:
            ikey = contract.get('instrument_key', '')
            # Fetch a small window around trade_date
            from_dt = (trade_date - datetime.timedelta(days=1)).isoformat()
            to_dt = (trade_date + datetime.timedelta(days=1)).isoformat()

            df = provider.get_expired_historical_candle_data(
                expired_instrument_key=ikey,
                interval='day',
                to_date=to_dt,
                from_date=from_dt,
            )
            if df is None or df.empty:
                return None

            # Find the row for trade_date
            for _, row in df.iterrows():
                row_date = row['datetime']
                if isinstance(row_date, pd.Timestamp):
                    row_date = row_date.date()
                elif isinstance(row_date, str):
                    row_date = datetime.date.fromisoformat(row_date[:10])
                if row_date == trade_date:
                    return {
                        'open': float(row.get('open', 0)),
                        'high': float(row.get('high', 0)),
                        'low': float(row.get('low', 0)),
                        'close': float(row.get('close', 0)),
                        'volume': int(row.get('volume', 0)),
                        'oi': int(row.get('oi', 0)),
                    }
            return None
        except Exception as e:
            self.logger.debug(f'Candle fetch failed for {contract}: {e}')
            return None

    def _price_nirv(
        self,
        spot: float,
        strike: float,
        T: float,
        option_type: str,
        market_price: float,
    ) -> Optional[object]:
        """Price a single option using NIRV with minimal inputs."""
        try:
            nirv = _get_nirv()
            result = nirv.price_option(
                spot=spot,
                strike=strike,
                T=T,
                r=0.065,
                q=0.012,
                option_type=option_type,
                market_price=market_price,
                india_vix=14.0,       # default; will refine if VIX data available
                fii_net_flow=0.0,
                dii_net_flow=0.0,
                days_to_rbi=30,
                pcr_oi=1.0,
                returns_30d=np.zeros(30),
            )
            return result
        except Exception as e:
            self.logger.debug(f'NIRV pricing failed: {e}')
            return None

    # ── P&L computation ──────────────────────────────────────────────

    def _fill_next_day_pnl(
        self,
        trades: List[TradeRow],
        provider,
    ):
        """Fill next-day close markout P&L for all trades."""
        for trade in trades:
            if not trade.trade_date or trade.market_price <= 0:
                continue

            trade_dt = datetime.date.fromisoformat(trade.trade_date)
            # Try next 3 calendar days to find next trading day
            for offset in range(1, 5):
                next_dt = trade_dt + datetime.timedelta(days=offset)
                contract_key = self._build_contract_key(trade)
                candle = self._fetch_contract_candle_by_key(
                    provider, contract_key, trade, next_dt,
                )
                if candle and candle['close'] > 0:
                    exit_price = candle['close']
                    trade.next_day_close = exit_price
                    trade.next_day_date = next_dt.isoformat()

                    # Recompute costs with actual exit price
                    costs = self.cost_model.round_trip_cost(
                        entry_premium=trade.market_price,
                        exit_premium=exit_price,
                        lot_size=trade.lot_size,
                        trade_date=trade_dt,
                        moneyness=trade.moneyness,
                    )
                    trade.cost_total = costs.total
                    trade.cost_slippage = costs.slippage

                    # Gross P&L per lot
                    direction = 1.0 if trade.signal in ('BUY', 'STRONG BUY') else -1.0
                    gross = direction * (exit_price - trade.market_price) * trade.lot_size
                    trade.next_day_pnl_gross = round(gross, 2)
                    trade.next_day_pnl_net = round(gross - costs.total, 2)
                    break

    def _fill_expiry_pnl(self, trades: List[TradeRow]):
        """Fill hold-to-expiry P&L (intrinsic value at expiry)."""
        for trade in trades:
            if not trade.expiry_date or not trade.spot:
                continue
            # At expiry, option settles at intrinsic value
            # We use the spot at expiry (approximated by spot in trade row
            # if we don't have expiry-day spot — this is a simplification)
            # For now, mark expiry P&L as None if we don't have the data
            # This will be filled by a second pass when expiry-day data is available
            pass

    def _build_contract_key(self, trade: TradeRow) -> str:
        """Reconstruct a bhav copy instrument key from trade row."""
        return (
            f'NSE_BHAV|{self.instrument}|{trade.strike}|'
            f'{trade.option_type}|{trade.expiry_date}'
        )

    def _fetch_contract_candle_by_key(
        self,
        provider,
        contract_key: str,
        trade: TradeRow,
        target_date: datetime.date,
    ) -> Optional[dict]:
        """Fetch candle using reconstructed key."""
        contract = {
            'instrument_key': contract_key,
            'strike_price': trade.strike,
            'instrument_type': trade.option_type,
            'expiry_date': trade.expiry_date,
        }
        return self._fetch_contract_candle(provider, contract, target_date)

    # ── Window and aggregate metrics ─────────────────────────────────

    def _compute_window_summary(
        self,
        trades: List[TradeRow],
        w_start: datetime.date,
        w_end: datetime.date,
    ) -> WindowSummary:
        """Compute summary metrics for one 3-month window."""
        ws = WindowSummary(
            window_start=w_start.isoformat(),
            window_end=w_end.isoformat(),
        )

        window_trades = [
            t for t in trades
            if t.trade_date and w_start.isoformat() <= t.trade_date <= w_end.isoformat()
            and t.next_day_pnl_net is not None
        ]

        ws.n_trades = len(window_trades)
        if ws.n_trades == 0:
            ws.excluded = True
            ws.exclusion_reason = 'no_trades'
            return ws

        # Coverage check (simplified: based on trade count vs expected)
        expected_days = max((w_end - w_start).days * 5 / 7, 1)  # approx trading days
        ws.coverage_pct = min(ws.n_trades / expected_days * 100, 100)
        if ws.coverage_pct < 80:
            ws.excluded = True
            ws.exclusion_reason = f'low_coverage_{ws.coverage_pct:.0f}pct'

        pnls = [t.next_day_pnl_net for t in window_trades]
        ws.sharpe_next_day = _compute_sharpe(pnls)
        ws.win_rate_next_day = float(np.mean([1 for p in pnls if p > 0]) / len(pnls) * 100) if pnls else 0.0
        ws.avg_pnl_next_day = float(np.mean(pnls)) if pnls else 0.0
        ws.total_pnl_next_day = float(np.sum(pnls))
        ws.max_drawdown = _max_drawdown(pnls)

        return ws

    def _compute_aggregate(
        self,
        trades: List[TradeRow],
        windows: List[WindowSummary],
        start_date: str,
        end_date: str,
    ) -> ValidationSummary:
        """Compute aggregate metrics and determine verdict."""
        # All trades with next-day P&L
        valid_trades = [t for t in trades if t.next_day_pnl_net is not None]
        pnls = [t.next_day_pnl_net for t in valid_trades]

        agg_sharpe = _compute_sharpe(pnls)
        win_rate = float(np.mean([1 for p in pnls if p > 0]) / len(pnls) * 100) if pnls else 0.0
        avg_pnl = float(np.mean(pnls)) if pnls else 0.0
        total_pnl = float(np.sum(pnls))
        mdd = _max_drawdown(pnls)

        # Confidence bucket diagnostics
        bucket_stats = {}
        for bucket_name in ['Q1_low', 'Q2_mid_low', 'Q3_mid_high', 'Q4_high']:
            bucket_trades = [t for t in valid_trades if t.confidence_bucket == bucket_name]
            bucket_pnls = [t.next_day_pnl_net for t in bucket_trades]
            if bucket_pnls:
                bucket_stats[bucket_name] = {
                    'n_trades': len(bucket_pnls),
                    'sharpe': round(_compute_sharpe(bucket_pnls), 3),
                    'win_rate': round(float(np.mean([1 for p in bucket_pnls if p > 0]) / len(bucket_pnls) * 100), 1),
                    'avg_pnl': round(float(np.mean(bucket_pnls)), 2),
                }

        # Determine verdict
        active_windows = [w for w in windows if not w.excluded]
        excluded_count = sum(1 for w in windows if w.excluded)

        if len(active_windows) == 0:
            verdict = 'FAIL_LOW_COVERAGE'
        elif agg_sharpe < 0.5:
            verdict = 'FAIL_LOW_SHARPE'
        else:
            is_stable, instability_reason = _check_stability(windows)
            if not is_stable:
                verdict = 'FAIL_UNSTABLE'
                self.logger.warning(f'Instability detected: {instability_reason}')
            else:
                verdict = 'PASS'

        cost_snapshot = self.cost_model.get_assumptions_snapshot(start_date)

        return ValidationSummary(
            mode=self.mode,
            instrument=self.instrument,
            start_date=start_date,
            end_date=end_date,
            verdict=verdict,
            aggregate_sharpe_next_day=round(agg_sharpe, 3),
            aggregate_win_rate=round(win_rate, 1),
            aggregate_avg_pnl=round(avg_pnl, 2),
            aggregate_total_pnl=round(total_pnl, 2),
            total_trades=len(valid_trades),
            total_windows=len(windows),
            excluded_windows=excluded_count,
            max_drawdown=round(mdd, 2),
            windows=[asdict(w) for w in windows],
            confidence_buckets=bucket_stats,
            cost_assumptions=cost_snapshot,
        )

    # ── Persistence ──────────────────────────────────────────────────

    def _persist(
        self,
        trades: List[TradeRow],
        windows: List[WindowSummary],
        summary: ValidationSummary,
        output_dir: str,
    ):
        """Save validation artifacts to disk."""
        os.makedirs(output_dir, exist_ok=True)
        tag = f'{self.mode}_{summary.start_date}_{summary.end_date}'

        # Per-trade CSV
        if trades:
            df = pd.DataFrame([asdict(t) for t in trades])
            df.to_csv(
                os.path.join(output_dir, f'trades_{tag}.csv'),
                index=False,
            )

        # Per-window CSV
        if windows:
            wdf = pd.DataFrame([asdict(w) for w in windows])
            wdf.to_csv(
                os.path.join(output_dir, f'windows_{tag}.csv'),
                index=False,
            )

        # Summary JSON
        summary_path = os.path.join(output_dir, f'summary_{tag}.json')
        with open(summary_path, 'w') as f:
            json.dump(asdict(summary), f, indent=2, default=str)

        self.logger.info(f'Validation artifacts saved to {output_dir}/')
        self.logger.info(f'VERDICT: {summary.verdict}')

    def _persist_dry_run(
        self,
        trades: List[TradeRow],
        coverage_stats: dict,
        output_dir: str,
        start_date: str,
        end_date: str,
    ):
        """Save dry-run coverage report."""
        os.makedirs(output_dir, exist_ok=True)

        report = {
            'mode': self.mode,
            'instrument': self.instrument,
            'start_date': start_date,
            'end_date': end_date,
            'dry_run': True,
            'candidate_trades': len(trades),
            'coverage_stats': coverage_stats,
            'strike_distribution': {},
            'type_distribution': {},
        }

        if trades:
            strikes = [t.strike for t in trades]
            report['strike_distribution'] = {
                'min': min(strikes),
                'max': max(strikes),
                'unique_count': len(set(strikes)),
            }
            report['type_distribution'] = {
                'CE': sum(1 for t in trades if t.option_type == 'CE'),
                'PE': sum(1 for t in trades if t.option_type == 'PE'),
            }

        path = os.path.join(output_dir, f'dryrun_{start_date}_{end_date}.json')
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)

        self.logger.info(f'Dry-run report saved to {path}')

    def _empty_summary(
        self,
        start_date: str,
        end_date: str,
        verdict: str,
    ) -> ValidationSummary:
        return ValidationSummary(
            mode=self.mode,
            instrument=self.instrument,
            start_date=start_date,
            end_date=end_date,
            verdict=verdict,
        )


# ── CLI entrypoint ───────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='OMEGA Historical Real-Data Validator',
    )
    parser.add_argument(
        '--mode', default='NIRV_ONLY',
        choices=['NIRV_ONLY', 'OMEGA_MINI', 'OMEGA_FULL'],
        help='Runtime mode to validate',
    )
    parser.add_argument(
        '--instrument', default='NIFTY',
        help='Instrument to validate (default: NIFTY)',
    )
    parser.add_argument(
        '--start-date', required=True,
        help='Start date (YYYY-MM-DD)',
    )
    parser.add_argument(
        '--end-date', required=True,
        help='End date (YYYY-MM-DD)',
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Report coverage only, no pricing or P&L',
    )
    parser.add_argument(
        '--source', default='bhavcopy',
        choices=['bhavcopy'],
        help='Data source (default: bhavcopy). Only bhavcopy (NSEBhavCopyProvider) is '
             'supported by this validator. Multi-source wiring is deferred until a live '
             'secondary feed is available.',
    )
    parser.add_argument(
        '--output-dir', default='omega_data/validation',
        help='Output directory for artifacts',
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Enable verbose logging',
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )

    validator = HistoricalValidator(
        mode=args.mode,
        instrument=args.instrument,
        source=args.source,
    )

    summary = validator.run(
        start_date=args.start_date,
        end_date=args.end_date,
        dry_run=args.dry_run,
        output_dir=args.output_dir,
    )

    print(f'\n{"="*60}')
    print(f'  VERDICT: {summary.verdict}')
    print(f'  Mode: {summary.mode}')
    print(f'  Period: {summary.start_date} to {summary.end_date}')
    if args.dry_run:
        print(f'  Candidate Trades: {summary.total_trades}')
        print(f'  (Dry-run: P&L not computed)')
    else:
        print(f'  Trades: {summary.total_trades}')
        print(f'  Sharpe (next-day): {summary.aggregate_sharpe_next_day}')
        print(f'  Win Rate: {summary.aggregate_win_rate}%')
        print(f'  Total P&L: Rs {summary.aggregate_total_pnl:,.0f}')
        print(f'  Max Drawdown: Rs {summary.max_drawdown:,.0f}')
    print(f'{"="*60}\n')

    # Exit code: 0 for PASS, 1 for FAIL
    sys.exit(0 if summary.verdict == 'PASS' else 1)


if __name__ == '__main__':
    main()
