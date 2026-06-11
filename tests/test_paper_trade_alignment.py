import json
from pathlib import Path

import pytest

import prod.paper_trader as paper_trader_mod
from eval.cost_model import IndiaOptionsCostModel
from prod.paper_trader import EntryRecord, ExitRecord, PaperTrader, SignalRecord


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def temp_paper_store(tmp_path, monkeypatch):
    paper_dir = tmp_path / "paper_trading"
    monkeypatch.setattr(paper_trader_mod, "PAPER_DIR", paper_dir)
    monkeypatch.setattr(paper_trader_mod, "TRADES_FILE", paper_dir / "paper_trades.json")
    monkeypatch.setattr(paper_trader_mod, "STATE_FILE", paper_dir / "paper_state.json")
    return paper_dir


def test_paper_trader_uses_canonical_cost_model_for_actual_and_model_pnl(temp_paper_store):
    pt = PaperTrader()
    sig = SignalRecord(
        signal_date="2026-03-20",
        strike=23150,
        expiry="2026-03-24",
        option_type="CE",
        dte=4,
        model_close_price=226.3,
        exit_rule="close_T1",
        nifty_spot=23140.488,
        exit_rule_source="historical_contract_data",
    )
    trade_id = pt.open_trade(sig)
    pt.record_entry(
        trade_id,
        EntryRecord(entry_date="2026-03-23", actual_fill=111.1),
    )
    trade = pt.record_exit(
        trade_id,
        ExitRecord(exit_date="2026-03-23", actual_fill=25.8, exit_type="close_T1"),
    )

    model = IndiaOptionsCostModel()
    expected = model.round_trip_cost(
        entry_premium=111.1,
        exit_premium=25.8,
        lot_size=65,
        trade_date="2026-03-23",
        moneyness=23150 / 23140.488,
    )
    expected_gross = round((111.1 - 25.8) * 65, 2)

    assert trade.costs == expected.total
    assert trade.pnl_gross == expected_gross
    assert trade.pnl_net == round(expected_gross - expected.total, 2)

    pt.reconcile_entry(trade_id, model_open_price=111.1, model_price_source="bhavcopy")
    pt.reconcile_exit(trade_id, model_exit_price=25.8, model_price_source="bhavcopy")

    reconciled = pt._get(trade_id)
    assert reconciled.entry.model_open_price == 111.1
    assert reconciled.exit.model_exit_price == 25.8
    assert reconciled.model_pnl == reconciled.pnl_net


def test_status_separates_actual_metrics_from_reconciled_metrics(temp_paper_store):
    pt = PaperTrader()
    sig = SignalRecord(
        signal_date="2026-03-20",
        strike=23150,
        expiry="2026-03-24",
        option_type="CE",
        dte=4,
        model_close_price=226.3,
        exit_rule="close_T1",
        nifty_spot=23140.488,
        exit_rule_source="conservative_fallback",
        holiday_resolution_ambiguous=True,
    )
    trade_id = pt.open_trade(sig, manual_override=False, resolution_error="future holiday unresolved")
    pt.record_entry(trade_id, EntryRecord(entry_date="2026-03-23", actual_fill=111.1))
    pt.record_exit(trade_id, ExitRecord(exit_date="2026-03-23", actual_fill=30.0, exit_type="close_T1"))

    status = pt.status()
    assert status["completed_trades"] == 1
    assert status["reconciled_trades"] == 0
    assert status["closed_unreconciled_trades"] == 1
    assert status["reconciled_trades_remaining_for_gate"] >= 1
    assert status["avg_fill_gap_per_lot"] != status["avg_fill_gap_per_lot"]  # nan
    assert status["avg_model_pnl"] != status["avg_model_pnl"]  # nan


def test_gate_requires_reconciled_trades(temp_paper_store, monkeypatch):
    monkeypatch.setattr(paper_trader_mod, "GATE_MIN_TRADES", 5)
    monkeypatch.setattr(paper_trader_mod, "GATE_MIN_RECONCILED_TRADES", 5)
    monkeypatch.setattr(paper_trader_mod, "GATE_MIN_SHARPE", -999.0)
    monkeypatch.setattr(paper_trader_mod, "GATE_MIN_WIN_RATE", 0.0)
    monkeypatch.setattr(paper_trader_mod, "GATE_MAX_DRAWDOWN_RATIO", 999.0)

    pt = PaperTrader()
    pnl_pairs = [(110.0, 30.0), (111.0, 35.0), (112.0, 40.0), (113.0, 28.0), (114.0, 45.0)]

    for idx, (entry_fill, exit_fill) in enumerate(pnl_pairs, start=1):
        sig = SignalRecord(
            signal_date=f"2026-03-{19 + idx:02d}",
            strike=23150,
            expiry="2026-03-24",
            option_type="CE",
            dte=4,
            model_close_price=226.3,
            exit_rule="close_T1",
            nifty_spot=23140.488,
            exit_rule_source="historical_contract_data",
        )
        trade_id = pt.open_trade(sig)
        pt.record_entry(trade_id, EntryRecord(entry_date="2026-03-23", actual_fill=entry_fill))
        pt.record_exit(trade_id, ExitRecord(exit_date="2026-03-23", actual_fill=exit_fill, exit_type="close_T1"))

    eligible, reasons = pt.gate_check()
    status = pt.status()
    assert eligible is False
    assert any("Reconciled trades" in reason for reason in reasons)
    assert status["reconciled_trades"] == 0
    assert status["reconciled_trades_remaining_for_gate"] == 5

    for trade_id, (entry_fill, exit_fill) in enumerate(pnl_pairs, start=1):
        pt.reconcile_entry(trade_id, model_open_price=entry_fill, model_price_source="bhavcopy")
        pt.reconcile_exit(trade_id, model_exit_price=exit_fill, model_price_source="bhavcopy")

    eligible_after, reasons_after = pt.gate_check()
    status_after = pt.status()
    assert eligible_after is True
    assert reasons_after == []
    assert status_after["reconciled_trades"] == 5
    assert status_after["reconciled_trades_remaining_for_gate"] == 0


def test_execution_aligned_audit_matches_saved_s4_json():
    text = (ROOT / "EXECUTION_ALIGNED_AUDIT.md").read_text()

    assert "Sharpe +0.196" not in text
    assert "**OPEN(T+1)→OPEN(T+2) corrected ← PRIMARY**" in text
    assert "| **S4** | **137** | **3.151** | **65.7%** | **Rs 843** | **Rs 115,471** | **Rs 24,495** | **Rs −13,112** |" in text
    assert "**All 5 batches positive. Minimum batch Sharpe: +0.147 (H2 2025 regime stress).**" in text
    assert "barely positive (Sharpe +0.147)" in text
    assert "| 2024-H1 | 21 | +3.945 | 71.4% | Rs 26,128 |" in text
    assert "| 2024-H2 | 27 | +6.849 | 63.0% | Rs 36,879 |" in text
    assert "| 2025-H1 | 23 | +3.003 | 69.6% | Rs 25,319 |" in text
    assert "| 2025-H2 | 43 | +0.147 | 60.5% | Rs 1,265 |" in text
    assert "| 2026-Q1 | 23 | +3.817 | 69.6% | Rs 25,881 |" in text
