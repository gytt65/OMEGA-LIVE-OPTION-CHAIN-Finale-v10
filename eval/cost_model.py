"""
eval/cost_model.py — Canonical India Options Transaction Cost Model
===================================================================

Single source of truth for all transaction costs on NSE equity options.
Used by both the historical validator and the existing backtester.

All rates are dated: the correct schedule is selected based on the trade date.

Sources:
    - NSE circular dated 2026-02-27 (equity-options transaction charge)
    - Budget 2026 FAQ (STT rate change effective 2026-04-01)
    - SEBI / NSE published schedules for GST, stamp duty

Usage:
    from eval.cost_model import IndiaOptionsCostModel

    model = IndiaOptionsCostModel()
    costs = model.round_trip_cost(
        entry_premium=150.0,
        exit_premium=180.0,
        lot_size=65,
        trade_date=datetime.date(2026, 4, 15),
    )
    print(costs)  # CostBreakdown namedtuple
"""

from __future__ import annotations

import datetime
from typing import NamedTuple, Optional, Union

DateLike = Union[str, datetime.date, datetime.datetime]


# ── Cost breakdown container ────────────────────────────────────────

class CostBreakdown(NamedTuple):
    """All costs in INR for a single round-trip (entry + exit)."""
    brokerage: float          # Flat per-order × 2
    stt: float                # STT on sell-side premium only
    exchange_charges: float   # NSE transaction charge on both legs
    gst: float                # 18% on (brokerage + exchange charges)
    stamp_duty: float         # Buy-side stamp duty
    slippage: float           # Estimated slippage (both legs)
    total: float              # Sum of all above


# ── Slippage estimation ─────────────────────────────────────────────

class SlippageModel:
    """
    Conservative per-side slippage on premium for historical validation.

    Bhav copy does not provide bid/ask quotes, so slippage is estimated
    from moneyness brackets.  These are deliberately conservative
    (high-end estimates) so that any surviving edge is credible.
    """

    ATM_THRESHOLD = 0.02       # |K/S - 1| < 0.02
    NEAR_OTM_THRESHOLD = 0.05  # |K/S - 1| < 0.05

    ATM_SLIPPAGE = 0.004       # 0.4% per side
    NEAR_OTM_SLIPPAGE = 0.008  # 0.8% per side
    FAR_OTM_SLIPPAGE = 0.015   # 1.5% per side

    @classmethod
    def per_side_pct(cls, moneyness: float) -> float:
        """
        Return per-side slippage as a fraction of premium.

        Parameters
        ----------
        moneyness : float
            K / S ratio.  ATM ≈ 1.0.
        """
        deviation = abs(moneyness - 1.0)
        if deviation < cls.ATM_THRESHOLD:
            return cls.ATM_SLIPPAGE
        if deviation < cls.NEAR_OTM_THRESHOLD:
            return cls.NEAR_OTM_SLIPPAGE
        return cls.FAR_OTM_SLIPPAGE

    @classmethod
    def round_trip_inr(
        cls,
        entry_premium: float,
        exit_premium: float,
        lot_size: int,
        moneyness: float,
    ) -> float:
        """Total slippage in INR for entry + exit."""
        entry_slip = entry_premium * cls.per_side_pct(moneyness) * lot_size
        exit_slip = exit_premium * cls.per_side_pct(moneyness) * lot_size
        return entry_slip + exit_slip


# ── Dated cost schedules ────────────────────────────────────────────

# STT schedule (sell-side only for options)
_STT_SCHEDULE = [
    # (effective_from, rate)  — most recent first
    (datetime.date(2026, 4, 1), 0.0015),   # 0.15% — Budget 2026
    (datetime.date(2024, 10, 1), 0.0010),   # 0.10% — Budget 2024
    (datetime.date(2000, 1, 1), 0.000625),  # 0.0625% — legacy
]

# NSE equity-options transaction charge (on premium, both legs)
_EXCHANGE_CHARGE_SCHEDULE = [
    # (effective_from, rate)
    (datetime.date(2026, 3, 1), 0.0003553),  # 0.03553% — NSE circular 2026-02-27
    (datetime.date(2000, 1, 1), 0.00050),     # 0.05% — prior rate
]

# Brokerage (flat per executed order)
_BROKERAGE_PER_ORDER = 20.0  # Rs 20 — Zerodha/Upstox standard

# GST on (brokerage + exchange charges)
_GST_RATE = 0.18  # 18%

# Stamp duty (buy-side only, on premium)
_STAMP_DUTY_RATE = 0.00003  # 0.003%


def _to_date(d: DateLike) -> datetime.date:
    """Normalize any date-like to datetime.date."""
    if isinstance(d, datetime.datetime):
        return d.date()
    if isinstance(d, datetime.date):
        return d
    if isinstance(d, str):
        return datetime.date.fromisoformat(d)
    raise TypeError(f"Cannot convert {type(d)} to date")


def _lookup_rate(schedule: list, trade_date: datetime.date) -> float:
    """Look up the applicable rate from a descending-date schedule."""
    for effective_from, rate in schedule:
        if trade_date >= effective_from:
            return rate
    # Fallback to last entry
    return schedule[-1][1]


# ── Main cost model ─────────────────────────────────────────────────

class IndiaOptionsCostModel:
    """
    Canonical transaction cost model for NSE equity options.

    Computes all-in round-trip costs including brokerage, STT,
    exchange charges, GST, stamp duty, and slippage.

    Parameters
    ----------
    brokerage_per_order : float
        Flat brokerage per executed order in INR.  Default Rs 20.
    """

    def __init__(self, brokerage_per_order: float = _BROKERAGE_PER_ORDER):
        self.brokerage_per_order = brokerage_per_order

    def stt_rate(self, trade_date: DateLike) -> float:
        """STT rate applicable on the given date."""
        return _lookup_rate(_STT_SCHEDULE, _to_date(trade_date))

    def exchange_charge_rate(self, trade_date: DateLike) -> float:
        """NSE equity-options transaction charge rate on the given date."""
        return _lookup_rate(_EXCHANGE_CHARGE_SCHEDULE, _to_date(trade_date))

    def round_trip_cost(
        self,
        entry_premium: float,
        exit_premium: float,
        lot_size: int,
        trade_date: DateLike,
        moneyness: float = 1.0,
        include_slippage: bool = True,
    ) -> CostBreakdown:
        """
        Compute all-in round-trip transaction cost for one lot.

        Parameters
        ----------
        entry_premium : float
            Option premium at entry (per unit).
        exit_premium : float
            Option premium at exit (per unit).
        lot_size : int
            Contract lot size.
        trade_date : DateLike
            Trade date for looking up applicable rates.
        moneyness : float
            K / S ratio for slippage estimation.  Default 1.0 (ATM).
        include_slippage : bool
            Whether to include estimated slippage.  Default True.

        Returns
        -------
        CostBreakdown
            Named tuple with itemized costs and total in INR.
        """
        dt = _to_date(trade_date)

        entry_turnover = entry_premium * lot_size
        exit_turnover = exit_premium * lot_size

        # Brokerage: flat per order, entry + exit
        brokerage = self.brokerage_per_order * 2

        # STT: sell-side only, on exit premium
        stt_rate = _lookup_rate(_STT_SCHEDULE, dt)
        stt = exit_turnover * stt_rate

        # Exchange charges: on both legs
        exch_rate = _lookup_rate(_EXCHANGE_CHARGE_SCHEDULE, dt)
        exchange_charges = (entry_turnover + exit_turnover) * exch_rate

        # GST: 18% on (brokerage + exchange charges)
        gst = (brokerage + exchange_charges) * _GST_RATE

        # Stamp duty: buy-side only
        stamp_duty = entry_turnover * _STAMP_DUTY_RATE

        # Slippage
        slippage = 0.0
        if include_slippage:
            slippage = SlippageModel.round_trip_inr(
                entry_premium, exit_premium, lot_size, moneyness,
            )

        total = brokerage + stt + exchange_charges + gst + stamp_duty + slippage

        return CostBreakdown(
            brokerage=round(brokerage, 2),
            stt=round(stt, 2),
            exchange_charges=round(exchange_charges, 2),
            gst=round(gst, 2),
            stamp_duty=round(stamp_duty, 2),
            slippage=round(slippage, 2),
            total=round(total, 2),
        )

    def cost_pct_of_premium(
        self,
        premium: float,
        lot_size: int,
        trade_date: DateLike,
        moneyness: float = 1.0,
    ) -> float:
        """
        Convenience: total round-trip cost as a percentage of entry premium.

        Assumes exit_premium == entry_premium (conservative for cost estimation).
        """
        if premium <= 0:
            return 0.0
        costs = self.round_trip_cost(
            entry_premium=premium,
            exit_premium=premium,
            lot_size=lot_size,
            trade_date=trade_date,
            moneyness=moneyness,
        )
        return (costs.total / (premium * lot_size)) * 100

    def get_assumptions_snapshot(self, trade_date: DateLike) -> dict:
        """
        Return a JSON-serializable dict of cost assumptions for the given date.

        Useful for persisting alongside validation artifacts.
        """
        dt = _to_date(trade_date)
        return {
            'trade_date': dt.isoformat(),
            'brokerage_per_order_inr': self.brokerage_per_order,
            'stt_rate': _lookup_rate(_STT_SCHEDULE, dt),
            'exchange_charge_rate': _lookup_rate(_EXCHANGE_CHARGE_SCHEDULE, dt),
            'gst_rate': _GST_RATE,
            'stamp_duty_rate': _STAMP_DUTY_RATE,
            'slippage_model': {
                'atm_threshold': SlippageModel.ATM_THRESHOLD,
                'near_otm_threshold': SlippageModel.NEAR_OTM_THRESHOLD,
                'atm_pct': SlippageModel.ATM_SLIPPAGE,
                'near_otm_pct': SlippageModel.NEAR_OTM_SLIPPAGE,
                'far_otm_pct': SlippageModel.FAR_OTM_SLIPPAGE,
            },
        }
