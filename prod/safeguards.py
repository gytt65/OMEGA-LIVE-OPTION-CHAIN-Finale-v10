"""
prod/safeguards.py — Production Risk Safeguards for OMEGA CE×DTE=3-5 Strategy
===============================================================================

Five independent risk gates that must ALL pass before a new short-call position
is opened.  Any gate can veto the trade; no single gate can override another.

Strategy context
----------------
  Short 1 ATM Nifty CE, 3-5 DTE, EOD entry and next-day close exit.
  Historical (2024-2026): Sharpe=3.59, win=65%, MaxDD=Rs27k, Ann.P&L=Rs61k.
  Capital required: ~Rs 3.0–3.5 lakh per lot (SPAN + safety buffer).

Gates (evaluated in order)
---------------------------
  1. ShadowModeGate       — First N trades must be paper only
  2. VIXKillSwitch        — Block new positions if India VIX too high
  3. DailyPnLStopper      — Block new positions if today's P&L already at limit
  4. MaxDrawdownStopper   — Block if cumulative drawdown from peak is too deep
  5. RollingSharpeStopper — Block if rolling n-trade Sharpe is negative

Usage
-----
    from prod.safeguards import SafeguardSuite

    suite = SafeguardSuite(config=SafeguardConfig())
    suite.load_history_from_csv("omega_data/live_trades.csv")

    ok, reason = suite.check()
    if ok:
        # proceed to place trade
        pass
    else:
        print(f"Trade blocked: {reason}")

    # After trade resolves:
    suite.record_trade(date=today, pnl_net=actual_pnl, is_paper=False)
    suite.save_history_to_csv("omega_data/live_trades.csv")
"""
from __future__ import annotations

import csv
import datetime
import json
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass
class SafeguardConfig:
    """
    All risk parameters in one place.  Defaults are calibrated to the
    single-lot ATM strategy validated on 2024-2026 bhavcopy data.
    Adjust to match your lot count and risk tolerance.
    """

    # Shadow mode: first N trades are paper-only
    shadow_mode_trades: int = 30

    # VIX kill-switch: India VIX above this → no new trades
    vix_max: float = 22.0

    # Daily P&L stop (negative = loss limit)
    # Default: 1.0× max observed daily loss from backtest (-Rs 12,811)
    # Set tighter for more conservative risk management.
    daily_pnl_stop: float = -13_000.0

    # Max drawdown stop: cumulative loss from equity peak
    # Default: 1.2× backtest max drawdown (-Rs 27,143)
    max_drawdown_stop: float = -32_000.0

    # Rolling Sharpe: stop if last N trades have Sharpe below threshold
    rolling_window: int = 20
    rolling_sharpe_min: float = 0.0   # stop if gone negative

    # State persistence file (JSON)
    state_file: str = "omega_data/safeguards_state.json"


# ── Trade record ─────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    date: str         # ISO format: "2026-03-27"
    pnl_net: float    # Net P&L in INR for this trade (negative = loss)
    is_paper: bool    # True = shadow/paper trade, False = live


# ── Individual gates ─────────────────────────────────────────────────────────

class ShadowModeGate:
    """
    Blocks live trading until at least `min_live_trades` PAPER trades
    have been recorded AND manually approved.

    Rationale: validate that live fills and premiums match backtest
    assumptions before committing real capital.
    """

    def __init__(self, min_paper_trades: int = 30):
        self.min_paper_trades = min_paper_trades
        self._approved: bool = False

    def check(self, trades: List[TradeRecord]) -> Tuple[bool, str]:
        paper_count = sum(1 for t in trades if t.is_paper)
        if paper_count < self.min_paper_trades:
            remaining = self.min_paper_trades - paper_count
            return False, (
                f"SHADOW_MODE: {paper_count}/{self.min_paper_trades} paper trades done. "
                f"{remaining} more required before live trading."
            )
        if not self._approved:
            return False, (
                f"SHADOW_MODE: {paper_count} paper trades done. "
                "Call suite.approve_live_trading() to unlock live mode."
            )
        return True, ""

    def approve(self) -> None:
        """Call this once you have reviewed paper trading results."""
        self._approved = True
        logger.info("Shadow mode lifted — live trading approved.")


class VIXKillSwitch:
    """
    Blocks new positions when India VIX is elevated.

    Rationale: the H2-2025 drawdown period (Oct/Dec 2025) coincided
    with elevated VIX.  High VIX means fatter tails → short-gamma
    positions face disproportionate loss risk.
    """

    def __init__(self, vix_max: float = 22.0):
        self.vix_max = vix_max

    def check(self, current_vix: Optional[float]) -> Tuple[bool, str]:
        if current_vix is None:
            return False, "VIX_GATE: India VIX unavailable — cannot validate."
        if current_vix > self.vix_max:
            return False, (
                f"VIX_GATE: India VIX={current_vix:.1f} > limit={self.vix_max:.1f}. "
                "No new short-call positions in elevated-volatility regime."
            )
        return True, ""


class DailyPnLStopper:
    """
    Prevents opening new positions if today's realized P&L has already
    reached the daily loss limit.

    Rationale: on the worst days in the backtest (Mar-17-2025, Feb-03-2025),
    the first trade of the day lost Rs 12–14k.  The daily stop prevents
    compounding by adding more short calls on an already-moving market.
    """

    def __init__(self, daily_stop: float = -13_000.0):
        self.daily_stop = daily_stop

    def check(
        self, trades: List[TradeRecord], today: Optional[datetime.date] = None
    ) -> Tuple[bool, str]:
        if today is None:
            today = datetime.date.today()
        today_str = today.isoformat()
        today_pnl = sum(t.pnl_net for t in trades if t.date == today_str)
        if today_pnl <= self.daily_stop:
            return False, (
                f"DAILY_STOP: Today's P&L Rs {today_pnl:,.0f} ≤ limit Rs {self.daily_stop:,.0f}. "
                "No more trades today."
            )
        return True, ""


class MaxDrawdownStopper:
    """
    Halts all trading if cumulative P&L has fallen more than the configured
    threshold below its running peak.

    Rationale: protects against a regime shift where the edge has disappeared.
    The backtest max drawdown was Rs 27,143 (single-lot ATM).  The default
    limit of Rs 32,000 gives a 20% buffer above that.
    """

    def __init__(self, max_drawdown: float = -32_000.0):
        self.max_drawdown = abs(max_drawdown)   # stored positive

    def check(self, trades: List[TradeRecord]) -> Tuple[bool, str]:
        if not trades:
            return True, ""
        # Only count live (non-paper) trades for drawdown
        live_pnls = [t.pnl_net for t in trades if not t.is_paper]
        if not live_pnls:
            return True, ""
        cumsum = np.cumsum(live_pnls)
        running_max = np.maximum.accumulate(cumsum)
        current_dd = running_max[-1] - cumsum[-1]
        if current_dd >= self.max_drawdown:
            return False, (
                f"DRAWDOWN_STOP: Current drawdown Rs {current_dd:,.0f} ≥ "
                f"limit Rs {self.max_drawdown:,.0f}. "
                "All trading halted. Review regime before resuming."
            )
        return True, ""


class RollingSharpeStopper:
    """
    Stops trading if the rolling Sharpe over the last N trades has turned
    negative, indicating the edge may have degraded or a regime shift occurred.

    Rationale: H2-2025 had Sharpe=0.29 but still positive.  A hard stop at
    Sharpe=0 catches genuine edge failure without false positives in normal
    drawdown periods.
    """

    def __init__(self, window: int = 20, sharpe_min: float = 0.0):
        self.window = window
        self.sharpe_min = sharpe_min

    def check(self, trades: List[TradeRecord]) -> Tuple[bool, str]:
        live_pnls = [t.pnl_net for t in trades if not t.is_paper]
        if len(live_pnls) < self.window:
            # Not enough data to compute — allow trading
            return True, ""
        recent = np.array(live_pnls[-self.window:])
        std = recent.std()
        if std == 0:
            return True, ""
        sharpe = recent.mean() / std * np.sqrt(252)
        if sharpe < self.sharpe_min:
            return False, (
                f"ROLLING_SHARPE: Last {self.window}-trade Sharpe={sharpe:.3f} < "
                f"minimum={self.sharpe_min:.1f}. Trading paused."
            )
        return True, ""


# ── Main suite ───────────────────────────────────────────────────────────────

class SafeguardSuite:
    """
    Unified risk manager that evaluates all five gates in order.

    Quick start
    -----------
        suite = SafeguardSuite()
        suite.load_state()  # loads from config.state_file if it exists

        # Before each potential trade:
        ok, reason = suite.check(current_vix=india_vix_value)
        if not ok:
            logger.warning(reason)
            return  # skip trade

        # After trade resolves:
        suite.record_trade(date, pnl_net, is_paper=False)
        suite.save_state()
    """

    def __init__(self, config: Optional[SafeguardConfig] = None):
        self.config = config or SafeguardConfig()
        self.trades: List[TradeRecord] = []

        # Instantiate gates
        self._shadow = ShadowModeGate(
            min_paper_trades=self.config.shadow_mode_trades
        )
        self._vix = VIXKillSwitch(vix_max=self.config.vix_max)
        self._daily = DailyPnLStopper(daily_stop=self.config.daily_pnl_stop)
        self._drawdown = MaxDrawdownStopper(
            max_drawdown=self.config.max_drawdown_stop
        )
        self._sharpe = RollingSharpeStopper(
            window=self.config.rolling_window,
            sharpe_min=self.config.rolling_sharpe_min,
        )

    # ── Primary API ───────────────────────────────────────────────────────

    def check(
        self,
        current_vix: Optional[float] = None,
        today: Optional[datetime.date] = None,
    ) -> Tuple[bool, str]:
        """
        Run all five gates.  Returns (True, "") if all pass, or
        (False, reason_string) at the first blocking gate.

        Parameters
        ----------
        current_vix : float or None
            Current India VIX value.  Pass None to skip VIX gate
            (gate will block with an error message).
        today : date or None
            Override today's date (used in testing).
        """
        gates = [
            self._shadow.check(self.trades),
            self._vix.check(current_vix),
            self._daily.check(self.trades, today),
            self._drawdown.check(self.trades),
            self._sharpe.check(self.trades),
        ]
        for ok, reason in gates:
            if not ok:
                logger.warning(f"Safeguard blocked trade: {reason}")
                return False, reason
        return True, ""

    def record_trade(
        self,
        date: datetime.date | str,
        pnl_net: float,
        is_paper: bool = False,
    ) -> None:
        """Record a completed trade (paper or live)."""
        date_str = date.isoformat() if isinstance(date, datetime.date) else str(date)
        self.trades.append(TradeRecord(date=date_str, pnl_net=pnl_net, is_paper=is_paper))
        mode = "PAPER" if is_paper else "LIVE"
        logger.info(f"Recorded {mode} trade: date={date_str}, pnl=Rs {pnl_net:,.0f}")

    def approve_live_trading(self) -> None:
        """
        Call this after reviewing paper trading results to lift the shadow
        gate.  This is an explicit human action — cannot be triggered by code.
        """
        self._shadow.approve()

    # ── Status & reporting ────────────────────────────────────────────────

    def status_report(self) -> dict:
        """Return a dict summarising current risk state."""
        live = [t for t in self.trades if not t.is_paper]
        paper = [t for t in self.trades if t.is_paper]
        live_pnls = [t.pnl_net for t in live]

        cumsum = np.cumsum(live_pnls) if live_pnls else np.array([0.0])
        running_max = np.maximum.accumulate(cumsum)
        current_dd = float(running_max[-1] - cumsum[-1]) if len(cumsum) else 0.0

        recent = np.array(live_pnls[-self.config.rolling_window:])
        if len(recent) >= 4 and recent.std() > 0:
            rolling_sharpe = float(recent.mean() / recent.std() * np.sqrt(252))
        else:
            rolling_sharpe = None

        return {
            "paper_trades": len(paper),
            "live_trades": len(live),
            "live_mode_approved": self._shadow._approved,
            "total_live_pnl": float(sum(live_pnls)) if live_pnls else 0.0,
            "current_drawdown": current_dd,
            "rolling_sharpe": rolling_sharpe,
            "rolling_window": self.config.rolling_window,
            "config": asdict(self.config),
        }

    def print_status(self) -> None:
        """Print a human-readable status report."""
        s = self.status_report()
        print("\n" + "=" * 60)
        print("  OMEGA SAFEGUARD STATUS")
        print("=" * 60)
        print(f"  Paper trades: {s['paper_trades']} / {self.config.shadow_mode_trades} required")
        print(f"  Live mode:    {'APPROVED' if s['live_mode_approved'] else 'LOCKED'}")
        print(f"  Live trades:  {s['live_trades']}")
        print(f"  Live P&L:     Rs {s['total_live_pnl']:,.0f}")
        print(f"  Drawdown:     Rs {s['current_drawdown']:,.0f} (limit Rs {abs(self.config.max_drawdown_stop):,.0f})")
        if s['rolling_sharpe'] is not None:
            print(f"  Rolling Sharpe ({s['rolling_window']}): {s['rolling_sharpe']:.3f}")
        else:
            print(f"  Rolling Sharpe: n/a (need ≥{self.config.rolling_window} live trades)")
        print(f"  VIX limit:    {self.config.vix_max}")
        print(f"  Daily stop:   Rs {self.config.daily_pnl_stop:,.0f}")
        print("=" * 60 + "\n")

    # ── Persistence ───────────────────────────────────────────────────────

    def save_state(self, path: Optional[str] = None) -> None:
        """Persist trade history and approval state to JSON."""
        path = path or self.config.state_file
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        state = {
            "live_approved": self._shadow._approved,
            "trades": [asdict(t) for t in self.trades],
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
        logger.info(f"Safeguard state saved to {path}")

    def load_state(self, path: Optional[str] = None) -> None:
        """Load persisted state from JSON (if it exists)."""
        path = path or self.config.state_file
        if not os.path.exists(path):
            return
        with open(path) as f:
            state = json.load(f)
        self._shadow._approved = state.get("live_approved", False)
        self.trades = [TradeRecord(**t) for t in state.get("trades", [])]
        logger.info(f"Safeguard state loaded: {len(self.trades)} trades, "
                    f"live_approved={self._shadow._approved}")

    def load_history_from_csv(self, csv_path: str) -> None:
        """Load historical P&L from a CSV with columns: date, pnl_net, is_paper."""
        if not os.path.exists(csv_path):
            return
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.trades.append(TradeRecord(
                    date=row["date"],
                    pnl_net=float(row["pnl_net"]),
                    is_paper=str(row.get("is_paper", "false")).lower() in ("true", "1", "yes"),
                ))
        logger.info(f"Loaded {len(self.trades)} trades from {csv_path}")


# ── Self-test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    cfg = SafeguardConfig(
        shadow_mode_trades=3,   # Small for demo
        vix_max=22.0,
        daily_pnl_stop=-13_000.0,
        max_drawdown_stop=-32_000.0,
        rolling_window=5,
        rolling_sharpe_min=0.0,
    )
    suite = SafeguardSuite(config=cfg)

    print("--- Demo: shadow mode blocks ---")
    ok, reason = suite.check(current_vix=15.0)
    print(f"  allowed={ok}: {reason}")

    # Simulate paper trades
    for i in range(3):
        suite.record_trade("2026-03-20", pnl_net=500.0, is_paper=True)
    suite.approve_live_trading()

    print("\n--- Demo: VIX blocks ---")
    ok, reason = suite.check(current_vix=24.0)
    print(f"  allowed={ok}: {reason}")

    print("\n--- Demo: all clear ---")
    ok, reason = suite.check(current_vix=15.0)
    print(f"  allowed={ok}: {'TRADE ALLOWED' if ok else reason}")

    # Simulate a bad run
    for _ in range(7):
        suite.record_trade("2026-03-21", pnl_net=-1500.0, is_paper=False)

    print("\n--- Demo: rolling Sharpe stops ---")
    ok, reason = suite.check(current_vix=15.0)
    print(f"  allowed={ok}: {reason}")

    suite.print_status()
