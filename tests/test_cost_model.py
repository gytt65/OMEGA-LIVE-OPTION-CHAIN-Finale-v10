"""
Tests for eval/cost_model.py — India Options Transaction Cost Model.

Covers:
- Dated STT schedule around 2026-03-31 / 2026-04-01 boundary
- Dated exchange charge schedule around 2026-03-01 boundary
- Slippage model moneyness brackets
- Round-trip cost computation
- Assumptions snapshot
"""

import datetime
import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.cost_model import (
    CostBreakdown,
    IndiaOptionsCostModel,
    SlippageModel,
)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def model():
    return IndiaOptionsCostModel()


# ── STT schedule tests ───────────────────────────────────────────────

class TestSTTSchedule:
    def test_stt_before_budget_2024(self, model):
        """Legacy STT rate before 2024-10-01."""
        rate = model.stt_rate(datetime.date(2024, 9, 30))
        assert rate == pytest.approx(0.000625)

    def test_stt_after_budget_2024(self, model):
        """STT rate from 2024-10-01 through 2026-03-31."""
        rate = model.stt_rate(datetime.date(2024, 10, 1))
        assert rate == pytest.approx(0.0010)

    def test_stt_march_2026(self, model):
        """STT still 0.10% on 2026-03-31."""
        rate = model.stt_rate(datetime.date(2026, 3, 31))
        assert rate == pytest.approx(0.0010)

    def test_stt_april_2026(self, model):
        """STT jumps to 0.15% on 2026-04-01."""
        rate = model.stt_rate(datetime.date(2026, 4, 1))
        assert rate == pytest.approx(0.0015)

    def test_stt_late_2026(self, model):
        """STT remains 0.15% well after effective date."""
        rate = model.stt_rate(datetime.date(2026, 12, 15))
        assert rate == pytest.approx(0.0015)

    def test_stt_string_date(self, model):
        """Accept ISO string dates."""
        rate = model.stt_rate("2026-04-01")
        assert rate == pytest.approx(0.0015)


# ── Exchange charge schedule tests ───────────────────────────────────

class TestExchangeChargeSchedule:
    def test_exchange_charge_before_march_2026(self, model):
        """Legacy rate before 2026-03-01."""
        rate = model.exchange_charge_rate(datetime.date(2026, 2, 28))
        assert rate == pytest.approx(0.00050)

    def test_exchange_charge_from_march_2026(self, model):
        """New rate from 2026-03-01 (NSE circular)."""
        rate = model.exchange_charge_rate(datetime.date(2026, 3, 1))
        assert rate == pytest.approx(0.0003553)

    def test_exchange_charge_boundary(self, model):
        """Day before vs day of transition."""
        feb28 = model.exchange_charge_rate(datetime.date(2026, 2, 28))
        mar01 = model.exchange_charge_rate(datetime.date(2026, 3, 1))
        assert feb28 > mar01  # old rate is higher


# ── Slippage model tests ────────────────────────────────────────────

class TestSlippageModel:
    def test_atm_slippage(self):
        """ATM option (K/S = 1.0) gets 0.4% slippage."""
        pct = SlippageModel.per_side_pct(1.0)
        assert pct == pytest.approx(0.004)

    def test_slightly_itm_slippage(self):
        """Slightly ITM (K/S = 0.99) still ATM bracket."""
        pct = SlippageModel.per_side_pct(0.99)
        assert pct == pytest.approx(0.004)

    def test_near_otm_slippage(self):
        """Near OTM (K/S = 1.03) gets 0.8% slippage."""
        pct = SlippageModel.per_side_pct(1.03)
        assert pct == pytest.approx(0.008)

    def test_far_otm_slippage(self):
        """Far OTM (K/S = 1.08) gets 1.5% slippage."""
        pct = SlippageModel.per_side_pct(1.08)
        assert pct == pytest.approx(0.015)

    def test_deep_itm_slippage(self):
        """Deep ITM (K/S = 0.90) gets 1.5% slippage."""
        pct = SlippageModel.per_side_pct(0.90)
        assert pct == pytest.approx(0.015)

    def test_round_trip_inr(self):
        """Round-trip slippage in INR for ATM, 1 lot of 65."""
        slip = SlippageModel.round_trip_inr(
            entry_premium=150.0,
            exit_premium=160.0,
            lot_size=65,
            moneyness=1.0,
        )
        # Entry: 150 * 0.004 * 65 = 39.0
        # Exit:  160 * 0.004 * 65 = 41.6
        expected = 39.0 + 41.6
        assert slip == pytest.approx(expected, rel=1e-6)


# ── Round-trip cost computation ──────────────────────────────────────

class TestRoundTripCost:
    def test_basic_round_trip_march_2026(self, model):
        """Full cost computation in March 2026."""
        costs = model.round_trip_cost(
            entry_premium=150.0,
            exit_premium=180.0,
            lot_size=65,
            trade_date=datetime.date(2026, 3, 15),
            moneyness=1.0,
        )
        assert isinstance(costs, CostBreakdown)

        # Brokerage: 20 * 2 = 40
        assert costs.brokerage == pytest.approx(40.0)

        # STT: 180 * 65 * 0.001 = 11.7
        assert costs.stt == pytest.approx(11.7)

        # Exchange: (150*65 + 180*65) * 0.0003553
        entry_turnover = 150.0 * 65
        exit_turnover = 180.0 * 65
        expected_exch = (entry_turnover + exit_turnover) * 0.0003553
        assert costs.exchange_charges == pytest.approx(expected_exch, rel=1e-3)

        # GST: 18% on (brokerage + exchange)
        expected_gst = (40.0 + expected_exch) * 0.18
        assert costs.gst == pytest.approx(expected_gst, rel=1e-2)

        # Stamp duty: entry_turnover * 0.00003
        expected_stamp = entry_turnover * 0.00003
        assert costs.stamp_duty == pytest.approx(expected_stamp, abs=0.01)

        # Total is sum of all components
        expected_total = (
            costs.brokerage + costs.stt + costs.exchange_charges
            + costs.gst + costs.stamp_duty + costs.slippage
        )
        assert costs.total == pytest.approx(expected_total, rel=1e-2)

    def test_stt_difference_across_april_boundary(self, model):
        """STT cost should be higher in April 2026 than March 2026."""
        march = model.round_trip_cost(
            entry_premium=200.0, exit_premium=200.0,
            lot_size=65, trade_date=datetime.date(2026, 3, 31),
            moneyness=1.0, include_slippage=False,
        )
        april = model.round_trip_cost(
            entry_premium=200.0, exit_premium=200.0,
            lot_size=65, trade_date=datetime.date(2026, 4, 1),
            moneyness=1.0, include_slippage=False,
        )
        assert april.stt > march.stt
        assert april.total > march.total

    def test_no_slippage_option(self, model):
        """include_slippage=False zeroes slippage."""
        costs = model.round_trip_cost(
            entry_premium=100.0, exit_premium=100.0,
            lot_size=65, trade_date=datetime.date(2026, 3, 15),
            moneyness=1.0, include_slippage=False,
        )
        assert costs.slippage == 0.0

    def test_far_otm_higher_slippage(self, model):
        """Far OTM trades have higher slippage than ATM."""
        atm = model.round_trip_cost(
            entry_premium=100.0, exit_premium=100.0,
            lot_size=65, trade_date=datetime.date(2026, 3, 15),
            moneyness=1.0,
        )
        otm = model.round_trip_cost(
            entry_premium=100.0, exit_premium=100.0,
            lot_size=65, trade_date=datetime.date(2026, 3, 15),
            moneyness=1.10,
        )
        assert otm.slippage > atm.slippage
        assert otm.total > atm.total


# ── Cost percentage convenience ──────────────────────────────────────

class TestCostPct:
    def test_cost_pct_positive_premium(self, model):
        """Cost percentage is positive for valid inputs."""
        pct = model.cost_pct_of_premium(
            premium=150.0, lot_size=65,
            trade_date=datetime.date(2026, 3, 15),
        )
        assert pct > 0

    def test_cost_pct_zero_premium(self, model):
        """Zero premium returns zero cost pct."""
        pct = model.cost_pct_of_premium(
            premium=0.0, lot_size=65,
            trade_date=datetime.date(2026, 3, 15),
        )
        assert pct == 0.0


# ── Assumptions snapshot ─────────────────────────────────────────────

class TestAssumptionsSnapshot:
    def test_snapshot_march_2026(self, model):
        snap = model.get_assumptions_snapshot(datetime.date(2026, 3, 15))
        assert snap['stt_rate'] == pytest.approx(0.0010)
        assert snap['exchange_charge_rate'] == pytest.approx(0.0003553)
        assert snap['gst_rate'] == pytest.approx(0.18)
        assert snap['trade_date'] == '2026-03-15'
        assert 'slippage_model' in snap

    def test_snapshot_april_2026(self, model):
        snap = model.get_assumptions_snapshot(datetime.date(2026, 4, 15))
        assert snap['stt_rate'] == pytest.approx(0.0015)
