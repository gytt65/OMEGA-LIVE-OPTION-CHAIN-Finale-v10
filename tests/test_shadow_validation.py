"""
Tests for eval/shadow_validation.py — Live Morning-to-EOD Shadow Validator.

Covers:
- Morning snapshot persistence
- Same-contract EOD matching
- Raw vs executable performance summaries
- Rollback trigger after sustained negative rolling Sharpe
- Rolling state persistence and reload
"""

import datetime
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.shadow_validation import (
    ShadowValidator,
    SnapshotRow,
    SettlementRow,
    DailyShadowSummary,
    ROLLBACK_CONSECUTIVE_DAYS,
    ROLLBACK_SHARPE_THRESHOLD,
    ROLLING_TRADE_WINDOW,
)


# ── Fake OMEGAOutput for scan_results ────────────────────────────────

@dataclass
class FakeOutput:
    market_price: float = 200.0
    nirv_fair_value: float = 210.0
    fair_value: float = 215.0
    signal: str = 'BUY'
    confidence_level: float = 72.0
    regime: str = 'Bull-Low Vol'
    expiry_date: str = '2024-04-04'


def _make_scan_results(n=3, signal='BUY', market_price=200.0):
    """Generate fake scan results: list of (option_type, strike, FakeOutput)."""
    results = []
    base_strike = 23400
    for i in range(n):
        otype = 'CE' if i % 2 == 0 else 'PE'
        strike = base_strike + i * 50
        out = FakeOutput(
            market_price=market_price + i * 5,
            signal=signal,
        )
        results.append((otype, strike, out))
    return results


# ── Morning snapshot tests ───────────────────────────────────────────

class TestMorningSnapshot:
    def test_save_returns_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            results = _make_scan_results(4)
            count = sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            assert count == 4

    def test_snapshot_persisted_to_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            results = _make_scan_results(2)
            sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)

            files = os.listdir(tmpdir)
            morning_files = [f for f in files if f.startswith('shadow_morning_')]
            assert len(morning_files) == 1

            with open(os.path.join(tmpdir, morning_files[0])) as f:
                data = json.load(f)
            assert 'snapshots' in data
            assert len(data['snapshots']) == 2

    def test_snapshot_contract_keys(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            results = [
                ('CE', 23500, FakeOutput(signal='BUY')),
                ('PE', 23400, FakeOutput(signal='SELL')),
            ]
            sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            assert 'CE_23500' in sv._morning_snapshots
            assert 'PE_23400' in sv._morning_snapshots

    def test_snapshot_clears_previous(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv.save_morning_snapshot(
                _make_scan_results(5), mode='NIRV_ONLY', spot=23500
            )
            assert len(sv._morning_snapshots) == 5

            sv.save_morning_snapshot(
                _make_scan_results(2), mode='NIRV_ONLY', spot=23500
            )
            assert len(sv._morning_snapshots) == 2

    def test_snapshot_with_cost_assumptions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            costs = {'brokerage': 20, 'stt_rate': 0.001}
            sv.save_morning_snapshot(
                _make_scan_results(1), mode='NIRV_ONLY', spot=23500,
                cost_assumptions=costs,
            )
            snap = list(sv._morning_snapshots.values())[0]
            assert snap.cost_assumptions == costs

    def test_snapshot_skips_short_items(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            results = [
                ('CE', 23500),  # only 2 elements — should be skipped
                ('PE', 23400, FakeOutput()),
            ]
            count = sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            assert count == 1

    def test_chain_completeness_stored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv.save_morning_snapshot(
                _make_scan_results(1), mode='NIRV_ONLY', spot=23500,
                chain_completeness=0.85,
            )
            snap = list(sv._morning_snapshots.values())[0]
            assert snap.chain_completeness == 0.85


# ── EOD settlement tests ────────────────────────────────────────────

class TestEODSettlement:
    def _setup_and_settle(self, tmpdir, scan_signal='BUY', eod_prices=None,
                          market_price=200.0, chain_completeness=1.0):
        sv = ShadowValidator(output_dir=tmpdir, lot_size=65)
        results = [
            ('CE', 23500, FakeOutput(signal=scan_signal, market_price=market_price)),
        ]
        sv.save_morning_snapshot(
            results, mode='NIRV_ONLY', spot=23500,
            chain_completeness=chain_completeness,
        )
        if eod_prices is None:
            eod_prices = {'CE_23500': 210.0}
        summary = sv.run_eod_settlement(eod_prices, cost_per_trade=100.0)
        return sv, summary

    def test_basic_settlement(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(tmpdir)
            assert isinstance(summary, DailyShadowSummary)
            assert summary.n_snapshots == 1
            assert summary.n_settled == 1

    def test_buy_signal_positive_move(self):
        """BUY signal + price goes up → positive gross P&L."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, scan_signal='BUY',
                eod_prices={'CE_23500': 220.0}, market_price=200.0,
            )
            # gross = +1 * (220 - 200) * 65 = 1300
            assert summary.gross_pnl == 1300.0
            # net = 1300 - 100 = 1200
            assert summary.net_pnl == 1200.0

    def test_sell_signal_positive_move(self):
        """SELL signal + price goes up → negative gross P&L."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, scan_signal='SELL',
                eod_prices={'CE_23500': 220.0}, market_price=200.0,
            )
            # gross = -1 * (220 - 200) * 65 = -1300
            assert summary.gross_pnl == -1300.0

    def test_hold_signal_skipped(self):
        """HOLD signals should not produce settlements."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, scan_signal='HOLD',
                eod_prices={'CE_23500': 220.0},
            )
            assert summary.n_settled == 0

    def test_missing_eod_price_skipped(self):
        """Contracts without EOD price should be skipped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, eod_prices={'CE_99999': 210.0},
            )
            assert summary.n_settled == 0

    def test_zero_eod_price_skipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, eod_prices={'CE_23500': 0.0},
            )
            assert summary.n_settled == 0

    def test_executable_filter_low_completeness(self):
        """Chain completeness < 0.7 → not executable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, chain_completeness=0.5,
            )
            assert summary.n_executable == 0

    def test_executable_filter_high_completeness(self):
        """Chain completeness >= 0.7 → executable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, chain_completeness=0.9,
            )
            assert summary.n_executable == 1

    def test_hit_rate_all_positive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir, lot_size=65)
            results = [
                ('CE', 23500, FakeOutput(signal='BUY', market_price=100.0)),
                ('PE', 23400, FakeOutput(signal='BUY', market_price=100.0)),
            ]
            sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            summary = sv.run_eod_settlement(
                {'CE_23500': 200.0, 'PE_23400': 200.0},
                cost_per_trade=10.0,
            )
            assert summary.hit_rate_raw == 100.0

    def test_settlement_persisted_to_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_and_settle(tmpdir)
            files = os.listdir(tmpdir)
            eod_files = [f for f in files if f.startswith('shadow_eod_')]
            assert len(eod_files) == 1

    def test_strong_buy_treated_as_buy(self):
        """STRONG BUY should be direction +1."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _, summary = self._setup_and_settle(
                tmpdir, scan_signal='STRONG BUY',
                eod_prices={'CE_23500': 220.0}, market_price=200.0,
            )
            assert summary.gross_pnl > 0


# ── Rolling Sharpe and rollback tests ────────────────────────────────

class TestRollbackLogic:
    def test_no_rollback_initially(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            assert sv.rollback_triggered is False
            assert sv.negative_sharpe_days == 0

    def test_rolling_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            summary = sv.get_rolling_summary()
            assert 'total_trades' in summary
            assert 'rolling_sharpe' in summary
            assert 'rollback_triggered' in summary
            assert summary['rollback_threshold_days'] == ROLLBACK_CONSECUTIVE_DAYS

    def test_negative_sharpe_increments(self):
        """Sustained negative Sharpe should increment counter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir, lot_size=65)

            # Seed enough negative trades to get Sharpe < 0
            sv._trade_history = [-100.0] * ROLLING_TRADE_WINDOW

            # Run a settlement that adds more negative trades
            results = [('CE', 23500, FakeOutput(signal='BUY', market_price=200.0))]
            sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            sv.run_eod_settlement({'CE_23500': 190.0}, cost_per_trade=100.0)

            assert sv.negative_sharpe_days >= 1

    def test_rollback_triggers_after_consecutive_days(self):
        """Rollback should trigger after ROLLBACK_CONSECUTIVE_DAYS of negative Sharpe."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir, lot_size=65)

            # Pre-seed state just below threshold
            sv._trade_history = [-500.0] * ROLLING_TRADE_WINDOW
            sv._negative_sharpe_days = ROLLBACK_CONSECUTIVE_DAYS - 1

            # One more day of negative Sharpe
            results = [('CE', 23500, FakeOutput(signal='BUY', market_price=200.0))]
            sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            summary = sv.run_eod_settlement({'CE_23500': 180.0}, cost_per_trade=100.0)

            assert sv.rollback_triggered is True
            assert summary.rollback_triggered is True

    def test_positive_sharpe_resets_counter(self):
        """A day with positive Sharpe should reset the consecutive counter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir, lot_size=65)
            sv._negative_sharpe_days = 5

            # Seed positive trades so Sharpe > 0
            sv._trade_history = [500.0] * ROLLING_TRADE_WINDOW

            results = [('CE', 23500, FakeOutput(signal='BUY', market_price=100.0))]
            sv.save_morning_snapshot(results, mode='NIRV_ONLY', spot=23500)
            sv.run_eod_settlement({'CE_23500': 200.0}, cost_per_trade=10.0)

            assert sv.negative_sharpe_days == 0


# ── State persistence tests ─────────────────────────────────────────

class TestStatePersistence:
    def test_state_saved_and_loaded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create validator, add trades, settle
            sv1 = ShadowValidator(output_dir=tmpdir, lot_size=65)
            sv1._trade_history = [100.0, -50.0, 200.0]
            sv1._negative_sharpe_days = 3
            sv1._rollback_triggered = False
            sv1._save_state()

            # Load in a new instance
            sv2 = ShadowValidator(output_dir=tmpdir, lot_size=65)
            assert sv2._trade_history == [100.0, -50.0, 200.0]
            assert sv2._negative_sharpe_days == 3
            assert sv2._rollback_triggered is False

    def test_state_caps_trade_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv._trade_history = list(range(600))
            sv._save_state()

            sv2 = ShadowValidator(output_dir=tmpdir)
            assert len(sv2._trade_history) == 500  # capped at 500

    def test_corrupted_state_handled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write corrupted state file
            path = os.path.join(tmpdir, 'shadow_state.json')
            with open(path, 'w') as f:
                f.write('not valid json{{{')

            # Should not raise
            sv = ShadowValidator(output_dir=tmpdir)
            assert sv._trade_history == []
            assert sv._negative_sharpe_days == 0


# ── Rolling Sharpe computation tests ─────────────────────────────────

class TestRollingSharpe:
    def test_empty_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            assert sv._compute_rolling_sharpe() == 0.0

    def test_single_trade(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv._trade_history = [100.0]
            assert sv._compute_rolling_sharpe() == 0.0

    def test_all_same_positive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv._trade_history = [100.0] * 30
            sharpe = sv._compute_rolling_sharpe()
            assert sharpe == 10.0  # capped positive

    def test_all_same_negative(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv._trade_history = [-100.0] * 30
            sharpe = sv._compute_rolling_sharpe()
            assert sharpe == -10.0  # capped negative

    def test_mixed_returns_sharpe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sv = ShadowValidator(output_dir=tmpdir)
            sv._trade_history = [100.0, -50.0] * 15
            sharpe = sv._compute_rolling_sharpe()
            assert isinstance(sharpe, float)
            # mean=25, std>0 → finite Sharpe
            assert abs(sharpe) < 100
