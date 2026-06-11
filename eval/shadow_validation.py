"""
eval/shadow_validation.py — Live Morning-to-EOD Shadow Validator
================================================================

Captures morning scan snapshots and settles them at EOD to measure
real-time model performance without committing real capital.

Only built because NIRV_ONLY passed the historical gate.

Usage:
    # Morning snapshot (09:30-09:45 IST)
    from eval.shadow_validation import ShadowValidator
    sv = ShadowValidator()
    sv.save_morning_snapshot(scan_results, mode='NIRV_ONLY', spot=23500)

    # EOD settlement (15:20-15:29 IST)
    sv.run_eod_settlement(scan_results_eod)
"""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np

# ── Constants ────────────────────────────────────────────────────────

DEFAULT_MORNING_WINDOW = ('09:30', '09:45')   # IST
DEFAULT_SETTLEMENT_WINDOW = ('15:20', '15:29')  # IST
ROLLBACK_SHARPE_THRESHOLD = 0.0
ROLLBACK_CONSECUTIVE_DAYS = 10
ROLLING_TRADE_WINDOW = 30


# ── Data structures ──────────────────────────────────────────────────

@dataclass
class SnapshotRow:
    """One contract captured in the morning snapshot."""
    timestamp: str
    contract_key: str
    expiry_date: str
    strike: float
    option_type: str
    mode: str
    market_price: float
    nirv_fair_value: float
    omega_fair_value: Optional[float]
    signal: str
    confidence: float
    regime: str
    chain_completeness: float   # 0-1, what fraction of chain was populated
    cost_assumptions: dict = field(default_factory=dict)


@dataclass
class SettlementRow:
    """One contract settled at EOD."""
    contract_key: str
    morning_price: float
    eod_price: float
    signal: str
    direction: float          # +1 for BUY, -1 for SELL
    lot_size: int
    gross_pnl: float
    net_pnl: float
    cost_total: float
    is_executable: bool       # passed liquidity/spread filters


@dataclass
class DailyShadowSummary:
    """Summary of one day's shadow validation."""
    date: str
    mode: str
    n_snapshots: int
    n_settled: int
    n_executable: int
    hit_rate_raw: float        # % correct direction (all)
    hit_rate_exec: float       # % correct direction (executable only)
    gross_pnl: float
    net_pnl: float
    rolling_sharpe: float      # Rolling 30-trade Sharpe
    rollback_triggered: bool
    rollback_consecutive_days: int


# ── Shadow validator ─────────────────────────────────────────────────

class ShadowValidator:
    """
    Morning-to-EOD shadow validator.

    Morning: captures model outputs for ATM ±1 contracts.
    EOD: matches same contracts and computes realized P&L.
    Rollback: if rolling 30-trade Sharpe < 0 for 10 consecutive days,
    forces mode back to NIRV_ONLY.
    """

    def __init__(
        self,
        output_dir: str = 'omega_data/validation',
        lot_size: int = 65,
    ):
        self.output_dir = output_dir
        self.lot_size = lot_size
        self._morning_snapshots: Dict[str, SnapshotRow] = {}  # keyed by contract_key
        self._trade_history: List[float] = []   # rolling net P&L per trade
        self._negative_sharpe_days: int = 0
        self._rollback_triggered: bool = False
        self._load_state()

    # ── Morning snapshot ─────────────────────────────────────────────

    def save_morning_snapshot(
        self,
        scan_results: list,
        mode: str,
        spot: float,
        chain_completeness: float = 1.0,
        cost_assumptions: Optional[dict] = None,
    ) -> int:
        """
        Save morning scan results as a shadow snapshot.

        Parameters
        ----------
        scan_results : list
            List of (option_type, strike, OMEGAOutput) tuples from scan_chain.
        mode : str
            Active runtime mode.
        spot : float
            Current spot price.
        chain_completeness : float
            Fraction of chain with valid quotes (0-1).
        cost_assumptions : dict or None
            Cost model snapshot to persist.

        Returns
        -------
        int — number of snapshots saved.
        """
        now = datetime.datetime.now()
        timestamp = now.isoformat()
        self._morning_snapshots.clear()

        count = 0
        for item in scan_results:
            if len(item) < 3:
                continue
            otype, strike, output = item[0], item[1], item[2]

            contract_key = f"{otype}_{int(strike)}"

            row = SnapshotRow(
                timestamp=timestamp,
                contract_key=contract_key,
                expiry_date=getattr(output, 'expiry_date', ''),
                strike=float(strike),
                option_type=str(otype),
                mode=mode,
                market_price=float(getattr(output, 'market_price', 0)),
                nirv_fair_value=float(getattr(output, 'nirv_fair_value', 0)),
                omega_fair_value=float(getattr(output, 'fair_value', 0)),
                signal=str(getattr(output, 'signal', 'HOLD')),
                confidence=float(getattr(output, 'confidence_level', 0)),
                regime=str(getattr(output, 'regime', 'Unknown')),
                chain_completeness=chain_completeness,
                cost_assumptions=cost_assumptions or {},
            )
            self._morning_snapshots[contract_key] = row
            count += 1

        # Persist snapshot
        self._persist_morning(timestamp)
        return count

    # ── EOD settlement ───────────────────────────────────────────────

    def run_eod_settlement(
        self,
        eod_prices: Dict[str, float],
        cost_per_trade: float = 100.0,
    ) -> DailyShadowSummary:
        """
        Settle morning snapshots against EOD prices.

        Parameters
        ----------
        eod_prices : dict
            Mapping of contract_key → EOD closing price.
        cost_per_trade : float
            Estimated round-trip cost per trade (from cost model).

        Returns
        -------
        DailyShadowSummary
        """
        today = datetime.date.today().isoformat()
        settlements: List[SettlementRow] = []

        for key, snap in self._morning_snapshots.items():
            eod_price = eod_prices.get(key)
            if eod_price is None or eod_price <= 0:
                continue

            direction = 1.0 if snap.signal in ('BUY', 'STRONG BUY') else -1.0
            if snap.signal == 'HOLD':
                continue

            gross = direction * (eod_price - snap.market_price) * self.lot_size
            net = gross - cost_per_trade

            # Simple executability check: chain was reasonably complete
            is_exec = snap.chain_completeness >= 0.7 and snap.market_price > 0

            settlements.append(SettlementRow(
                contract_key=key,
                morning_price=snap.market_price,
                eod_price=eod_price,
                signal=snap.signal,
                direction=direction,
                lot_size=self.lot_size,
                gross_pnl=round(gross, 2),
                net_pnl=round(net, 2),
                cost_total=cost_per_trade,
                is_executable=is_exec,
            ))

        # Compute summary
        all_pnls = [s.net_pnl for s in settlements]
        exec_settlements = [s for s in settlements if s.is_executable]
        exec_pnls = [s.net_pnl for s in exec_settlements]

        # Update rolling trade history
        self._trade_history.extend(all_pnls)

        # Rolling Sharpe
        rolling_sharpe = self._compute_rolling_sharpe()

        # Hit rate
        hit_raw = 0.0
        if all_pnls:
            hit_raw = sum(1 for p in all_pnls if p > 0) / len(all_pnls) * 100
        hit_exec = 0.0
        if exec_pnls:
            hit_exec = sum(1 for p in exec_pnls if p > 0) / len(exec_pnls) * 100

        # Rollback check
        if rolling_sharpe < ROLLBACK_SHARPE_THRESHOLD and len(self._trade_history) >= ROLLING_TRADE_WINDOW:
            self._negative_sharpe_days += 1
        else:
            self._negative_sharpe_days = 0

        rollback = self._negative_sharpe_days >= ROLLBACK_CONSECUTIVE_DAYS
        if rollback:
            self._rollback_triggered = True

        summary = DailyShadowSummary(
            date=today,
            mode=list(self._morning_snapshots.values())[0].mode if self._morning_snapshots else 'UNKNOWN',
            n_snapshots=len(self._morning_snapshots),
            n_settled=len(settlements),
            n_executable=len(exec_settlements),
            hit_rate_raw=round(hit_raw, 1),
            hit_rate_exec=round(hit_exec, 1),
            gross_pnl=round(sum(s.gross_pnl for s in settlements), 2),
            net_pnl=round(sum(s.net_pnl for s in settlements), 2),
            rolling_sharpe=round(rolling_sharpe, 3),
            rollback_triggered=rollback,
            rollback_consecutive_days=self._negative_sharpe_days,
        )

        # Persist
        self._persist_settlement(today, settlements, summary)
        self._save_state()

        return summary

    # ── Rollback status ──────────────────────────────────────────────

    @property
    def rollback_triggered(self) -> bool:
        return self._rollback_triggered

    @property
    def negative_sharpe_days(self) -> int:
        return self._negative_sharpe_days

    def get_rolling_summary(self) -> dict:
        """Return current rolling validation state."""
        return {
            'total_trades': len(self._trade_history),
            'rolling_sharpe': round(self._compute_rolling_sharpe(), 3),
            'negative_sharpe_days': self._negative_sharpe_days,
            'rollback_triggered': self._rollback_triggered,
            'rollback_threshold_days': ROLLBACK_CONSECUTIVE_DAYS,
        }

    # ── Internal helpers ─────────────────────────────────────────────

    def _compute_rolling_sharpe(self) -> float:
        """Compute Sharpe over the last ROLLING_TRADE_WINDOW trades."""
        window = self._trade_history[-ROLLING_TRADE_WINDOW:]
        if len(window) < 2:
            return 0.0
        arr = np.array(window, dtype=float)
        mean_pnl = float(np.mean(arr))
        std_pnl = float(np.std(arr, ddof=1))
        if std_pnl < 1e-8:
            return 0.0 if abs(mean_pnl) < 1e-8 else (10.0 if mean_pnl > 0 else -10.0)
        return (mean_pnl / std_pnl) * np.sqrt(min(252, len(window)))

    def _persist_morning(self, timestamp: str):
        """Save morning snapshots to disk."""
        os.makedirs(self.output_dir, exist_ok=True)
        date_tag = timestamp[:10]
        path = os.path.join(self.output_dir, f'shadow_morning_{date_tag}.json')
        data = {
            'timestamp': timestamp,
            'snapshots': [asdict(s) for s in self._morning_snapshots.values()],
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def _persist_settlement(
        self,
        date: str,
        settlements: List[SettlementRow],
        summary: DailyShadowSummary,
    ):
        """Save EOD settlement to disk."""
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, f'shadow_eod_{date}.json')
        data = {
            'summary': asdict(summary),
            'settlements': [asdict(s) for s in settlements],
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def _save_state(self):
        """Persist rolling state across sessions."""
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, 'shadow_state.json')
        state = {
            'trade_history': self._trade_history[-500:],  # cap storage
            'negative_sharpe_days': self._negative_sharpe_days,
            'rollback_triggered': self._rollback_triggered,
        }
        with open(path, 'w') as f:
            json.dump(state, f, default=str)

    def _load_state(self):
        """Load rolling state from disk."""
        path = os.path.join(self.output_dir, 'shadow_state.json')
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    state = json.load(f)
                self._trade_history = list(state.get('trade_history', []))
                self._negative_sharpe_days = int(state.get('negative_sharpe_days', 0))
                self._rollback_triggered = bool(state.get('rollback_triggered', False))
            except Exception:
                pass
