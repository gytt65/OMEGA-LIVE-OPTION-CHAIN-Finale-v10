from pathlib import Path

from paper_portfolio import OrderTicketDraft, PaperPortfolio


def _draft(**overrides):
    base = {
        "underlying": "Nifty 50",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "expiry": "2026-04-09",
        "strike": 24000.0,
        "option_type": "CE",
        "intent": "BUY_TO_OPEN",
        "lots": 2,
        "lot_size": 50,
        "entry_price": 100.0,
        "fair_value_current": 120.0,
        "source_scan": "NIRV Chain Scan",
        "source_model": "NIRV",
        "signal": "BUY",
        "quote_source": "canonical_snapshot",
        "quote_timestamp": "2026-04-03T10:00:00+05:30",
    }
    base.update(overrides)
    return OrderTicketDraft(**base)


def test_long_open_and_close_updates_cash_and_realized_pnl(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)

    open_result = portfolio.submit_basket([_draft()])
    assert open_result["success"] is True
    assert open_result["basket_id"]

    summary_after_open = portfolio.get_summary({})
    assert round(summary_after_open["cash_balance"], 2) == 490000.0
    assert round(summary_after_open["blocked_margin"], 2) == 0.0
    assert round(summary_after_open["free_cash"], 2) == 490000.0
    assert len(summary_after_open["open_positions"]) == 1

    position = summary_after_open["open_positions"][0]
    close_draft = _draft(
        intent="SELL_TO_CLOSE",
        lots=1,
        entry_price=115.0,
        fair_value_current=110.0,
        signal="SELL",
    )
    close_result = portfolio.submit_basket([close_draft])

    assert close_result["success"] is True

    summary_after_close = portfolio.get_summary(
        {position["contract_key"]: {"current_price": 118.0, "quote_source": "live_chain"}}
    )
    assert round(summary_after_close["cash_balance"], 2) == 495750.0
    assert round(summary_after_close["realized_pnl"], 2) == 750.0
    assert len(summary_after_close["open_positions"]) == 1
    assert summary_after_close["open_positions"][0]["open_lots"] == 1
    assert round(summary_after_close["open_positions"][0]["unrealized_pnl"], 2) == 900.0


def test_short_open_blocks_margin_and_buy_to_close_releases_it(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)

    sell_open = _draft(
        option_type="PE",
        strike=23800.0,
        intent="SELL_TO_OPEN",
        lots=1,
        lot_size=50,
        entry_price=80.0,
        fair_value_current=70.0,
        signal="SELL",
        source_scan="OMEGA Chain Scan",
        source_model="OMEGA",
        spot_price=23950.0,
    )

    open_result = portfolio.submit_basket([sell_open])
    assert open_result["success"] is True

    summary_open = portfolio.get_summary({})
    assert round(summary_open["cash_balance"], 2) == 504000.0
    assert summary_open["blocked_margin"] > 0.0
    assert summary_open["free_cash"] < summary_open["cash_balance"]
    assert summary_open["open_positions"][0]["side"] == "SHORT"

    buy_close = _draft(
        option_type="PE",
        strike=23800.0,
        intent="BUY_TO_CLOSE",
        lots=1,
        lot_size=50,
        entry_price=60.0,
        fair_value_current=65.0,
        signal="BUY",
        source_scan="Paper Trade",
        source_model="OMEGA",
        spot_price=23950.0,
    )
    close_result = portfolio.submit_basket([buy_close])

    assert close_result["success"] is True

    summary_close = portfolio.get_summary({})
    assert round(summary_close["realized_pnl"], 2) == 1000.0
    assert round(summary_close["blocked_margin"], 2) == 0.0
    assert round(summary_close["free_cash"], 2) == round(summary_close["cash_balance"], 2)
    assert summary_close["open_positions"] == []


def test_basket_validation_is_atomic_when_margin_or_cash_is_insufficient(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=10000)

    expensive_buy = _draft(lots=3, lot_size=50, entry_price=100.0)
    sell_open = _draft(
        option_type="PE",
        strike=23800.0,
        intent="SELL_TO_OPEN",
        lots=1,
        lot_size=50,
        entry_price=80.0,
        fair_value_current=70.0,
        signal="SELL",
        source_scan="OMEGA Chain Scan",
        source_model="OMEGA",
        spot_price=23950.0,
    )

    result = portfolio.submit_basket([expensive_buy, sell_open])

    assert result["success"] is False
    assert "Insufficient" in result["error"]
    summary = portfolio.get_summary({})
    assert round(summary["cash_balance"], 2) == 10000.0
    assert round(summary["blocked_margin"], 2) == 0.0
    assert summary["open_positions"] == []


def test_legacy_state_migrates_without_importing_positions_tracker_state(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    state_file.write_text(
        """
{
  "cash": 490000,
  "starting_capital": 500000,
  "positions": [
    {
      "id": "abc123",
      "underlying": "Nifty 50",
      "strike": 24000,
      "option_type": "CE",
      "quantity": 2,
      "avg_price": 100,
      "lot_size": 50,
      "entry_time": "2026-04-03T10:00:00+05:30",
      "omega_prediction_id": "pred-1"
    }
  ],
  "trade_history": [
    {
      "underlying": "Nifty 50",
      "strike": 23900,
      "option_type": "PE",
      "action": "SELL",
      "quantity": 1,
      "entry_price": 90,
      "exit_price": 75,
      "pnl": 750,
      "timestamp": "2026-04-03T11:00:00+05:30"
    }
  ]
}
        """.strip()
    )

    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)
    summary = portfolio.get_summary({})

    assert round(summary["cash_balance"], 2) == 490000.0
    assert round(summary["realized_pnl"], 2) == 750.0
    assert len(summary["open_positions"]) == 1
    assert summary["open_positions"][0]["side"] == "LONG"
    assert summary["open_positions"][0]["open_lots"] == 2


def test_suggested_intent_prefers_reducing_existing_positions(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)
    portfolio.submit_basket([_draft(lots=1)])

    contract = {
        "underlying": "Nifty 50",
        "expiry": "2026-04-09",
        "strike": 24000.0,
        "option_type": "CE",
        "signal": "SELL",
    }
    suggested = portfolio.suggest_intents(contract)

    assert suggested["default_intent"] == "SELL_TO_CLOSE"
    assert "SELL_TO_OPEN" not in suggested["allowed_intents"]


def test_workspace_state_persists_across_reload(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)

    portfolio.set_workspace_state(
        {
            "basket_legs": [
                {
                    "source_row_id": "row-a",
                    "underlying": "Nifty 50",
                    "expiry": "2026-04-09",
                    "strike": 24000.0,
                    "option_type": "CE",
                    "intent": "BUY_TO_OPEN",
                    "lots": 1,
                    "lot_size": 50,
                    "entry_price": 100.0,
                }
            ],
            "basket_analysis": {"strategy_label": "Long Call"},
            "expiry_mode": "same_expiry",
        }
    )

    reloaded = PaperPortfolio(state_file=state_file, starting_capital=500000)
    workspace = reloaded.get_workspace_state()

    assert workspace["expiry_mode"] == "same_expiry"
    assert workspace["basket_analysis"]["strategy_label"] == "Long Call"
    assert len(workspace["basket_legs"]) == 1


def test_submit_basket_open_position_retains_basket_add_snapshot_and_execution_snapshot(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)

    # Execution snapshot (what actually gets persisted today).
    draft = _draft(
        entry_price=95.0,
        fair_value_entry=118.0,
        fair_value_current=121.0,
        quote_source="live_chain",
        quote_timestamp="2026-04-03T10:05:00+05:30",
    )

    # Basket-add snapshot should be preserved separately from execution snapshot.
    draft.basket_add_price = 100.0
    draft.basket_add_fair_value = 120.0
    draft.basket_add_source_model = "NIRV"
    draft.basket_add_quote_timestamp = "2026-04-03T10:00:00+05:30"

    open_result = portfolio.submit_basket([draft])
    assert open_result["success"] is True

    summary = portfolio.get_summary({})
    assert len(summary["open_positions"]) == 1
    position = summary["open_positions"][0]

    assert position.get("basket_add_price") == 100.0
    assert position.get("basket_add_fair_value") == 120.0
    assert position.get("basket_add_source_model") == "NIRV"
    assert position.get("basket_add_quote_timestamp") == "2026-04-03T10:00:00+05:30"

    assert position["entry_price"] == 95.0
    assert position["fair_value_entry"] == 118.0
    assert position["fair_value_current"] == 121.0


def test_weekly_review_summarizes_recent_closed_trades_only(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)

    portfolio.closed_trades = [
        {
            "trade_id": "t1",
            "closed_at": "2026-04-03T10:00:00+05:30",
            "realized_pnl": 1500.0,
            "strategy_label": "Bull Call Spread",
            "source_model": "OMEGA",
            "underlying": "Nifty 50",
            "intent": "SELL_TO_CLOSE",
            "entry_price": 100.0,
            "exit_price": 130.0,
            "side": "LONG",
        },
        {
            "trade_id": "t2",
            "closed_at": "2026-04-01T10:00:00+05:30",
            "realized_pnl": -700.0,
            "strategy_label": "Long Straddle",
            "source_model": "NIRV",
            "underlying": "Nifty 50",
            "intent": "SELL_TO_CLOSE",
            "entry_price": 120.0,
            "exit_price": 106.0,
            "side": "LONG",
        },
        {
            "trade_id": "t3",
            "closed_at": "2026-03-20T10:00:00+05:30",
            "realized_pnl": 999.0,
            "strategy_label": "Old Trade",
            "source_model": "OMEGA",
            "underlying": "Nifty 50",
            "intent": "SELL_TO_CLOSE",
            "entry_price": 90.0,
            "exit_price": 110.0,
            "side": "LONG",
        },
    ]

    review = portfolio.get_weekly_review(as_of="2026-04-04T12:00:00+05:30", days=7)

    assert review["review_trade_count"] == 2
    assert review["winning_trades"] == 1
    assert review["losing_trades"] == 1
    assert review["realized_pnl"] == 800.0
    assert review["best_trade"]["trade_id"] == "t1"
    assert review["worst_trade"]["trade_id"] == "t2"
    assert review["strategy_breakdown"][0]["strategy_label"] in {"Bull Call Spread", "Long Straddle"}


def test_apply_pending_learning_marks_trade_as_applied(tmp_path):
    state_file = tmp_path / "paper_trading_state.json"
    portfolio = PaperPortfolio(state_file=state_file, starting_capital=500000)
    portfolio.closed_trades = [
        {
            "trade_id": "t1",
            "closed_at": "2026-04-03T10:00:00+05:30",
            "realized_pnl": 1500.0,
            "entry_price": 100.0,
            "exit_price": 130.0,
            "side": "LONG",
            "omega_prediction_id": "pred-123",
        }
    ]

    class _OmegaStub:
        def __init__(self):
            self.calls = []

        def learn_from_outcome(self, prediction_id, actual_return, actual_price=None):
            self.calls.append((prediction_id, actual_return, actual_price))

    omega = _OmegaStub()
    result = portfolio.apply_pending_learning(omega)

    assert result["applied_count"] == 1
    assert omega.calls == [("pred-123", 0.3, 130.0)]
    assert portfolio.closed_trades[0]["learning_applied"] is True
