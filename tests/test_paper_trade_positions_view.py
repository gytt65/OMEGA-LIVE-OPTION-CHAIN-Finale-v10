from paper_trade_ui import (
    build_open_positions_display_rows,
    build_position_snapshot_display,
    build_open_positions_summary_stats,
    build_quote_freshness_summary,
    should_auto_refresh_positions_view,
)


def test_build_open_positions_display_rows_includes_labels_and_pnl_fields():
    open_positions = [
        {
            "position_id": "pos-1",
            "underlying": "Nifty 50",
            "strike": 24300.0,
            "option_type": "CE",
            "basket_id": "basket-1",
            "strategy_label": "Iron Condor",
            "side": "LONG",
            "open_lots": 1,
            "expiry": "2026-04-09",
            "entry_price": 122.4,
            "current_price": 138.55,
            "current_value": 6927.5,
            "unrealized_pnl": 807.5,
            "realized_pnl_to_date": 50.0,
            "quote_source": "live_chain",
            "quote_timestamp": "2026-04-04T09:27:14+05:30",
        }
    ]

    rows = build_open_positions_display_rows(open_positions)

    assert rows[0]["instrument_label"] == "Nifty 50 24300 CE"
    assert rows[0]["basket_label"] == "basket-1"
    assert rows[0]["strategy_label"] == "Iron Condor"
    assert rows[0]["unrealized_pnl"] == 807.5
    assert rows[0]["total_pnl"] == 857.5


def test_build_open_positions_summary_stats_rolls_up_positions_baskets_and_pnl():
    open_positions = [
        {
            "position_id": "pos-1",
            "basket_id": "basket-1",
            "unrealized_pnl": 807.5,
            "realized_pnl_to_date": 50.0,
        },
        {
            "position_id": "pos-2",
            "basket_id": "basket-1",
            "unrealized_pnl": -120.0,
            "realized_pnl_to_date": 25.0,
        },
        {
            "position_id": "pos-3",
            "basket_id": "",
            "unrealized_pnl": 10.0,
            "realized_pnl_to_date": -5.0,
        },
    ]

    summary = build_open_positions_summary_stats(open_positions)

    assert summary["positions_count"] == 3
    assert summary["baskets_count"] == 2
    assert summary["unrealized_pnl"] == 697.5
    assert summary["realized_pnl"] == 70.0
    assert summary["total_pnl"] == 767.5


def test_build_quote_freshness_summary_reports_live_snapshot_and_stale_counts():
    open_positions = [
        {"quote_source": "live_chain", "quote_timestamp": "2026-04-04T09:27:14+05:30"},
        {
            "quote_source": "canonical_snapshot",
            "quote_timestamp": "2026-04-04T09:27:10+05:30",
        },
        {"quote_source": "last_entry", "quote_timestamp": ""},
    ]

    summary = build_quote_freshness_summary(open_positions)

    assert summary["live_count"] == 1
    assert summary["snapshot_count"] == 1
    assert summary["stale_count"] == 1
    assert summary["badge"] == "MIXED"


def test_build_position_snapshot_display_uses_true_basket_add_snapshot_when_present():
    snapshot = build_position_snapshot_display(
        {
            "entry_price": 95.0,
            "fair_value_entry": 118.0,
            "fair_value_current": 121.0,
            "basket_add_price": 100.0,
            "basket_add_fair_value": 120.0,
            "basket_add_source_model": "OMEGA",
            "basket_add_quote_source": "canonical_snapshot",
            "basket_add_quote_timestamp": "2026-04-03T10:00:00+05:30",
            "source_model": "OMEGA",
            "last_quote_source": "live_chain",
            "last_quote_timestamp": "2026-04-03T10:05:00+05:30",
        }
    )

    assert snapshot["added_price"] == 100.0
    assert snapshot["added_model"] == 120.0
    assert snapshot["added_source_model"] == "OMEGA"
    assert snapshot["added_is_backfilled"] is False


def test_build_position_snapshot_display_backfills_added_snapshot_from_buy_snapshot_when_missing():
    snapshot = build_position_snapshot_display(
        {
            "entry_price": 32.0,
            "fair_value_entry": 46.76,
            "fair_value_current": 46.76,
            "basket_add_price": None,
            "basket_add_fair_value": None,
            "basket_add_source_model": None,
            "basket_add_quote_source": None,
            "basket_add_quote_timestamp": None,
            "source_model": "OMEGA",
            "last_quote_source": "canonical_snapshot",
            "last_quote_timestamp": "2026-04-03T01:23:09.741148+05:30",
        }
    )

    assert snapshot["added_price"] == 32.0
    assert snapshot["added_model"] == 46.76
    assert snapshot["added_source_model"] == "OMEGA"
    assert snapshot["added_is_backfilled"] is True
    assert snapshot["added_note"] == "Backfilled from buy snapshot"


def test_should_auto_refresh_positions_view_returns_true_when_interval_elapsed_and_open():
    assert should_auto_refresh_positions_view(
        market_is_open=True,
        auto_refresh_enabled=True,
        interval_sec=5,
        last_refresh_ts=100.0,
        now_ts=106.0,
        has_open_positions=True,
    ) is True


def test_should_auto_refresh_positions_view_returns_false_when_market_closed():
    assert should_auto_refresh_positions_view(
        market_is_open=False,
        auto_refresh_enabled=True,
        interval_sec=5,
        last_refresh_ts=100.0,
        now_ts=106.0,
        has_open_positions=True,
    ) is False


def test_should_auto_refresh_positions_view_returns_false_when_auto_refresh_disabled():
    assert should_auto_refresh_positions_view(
        market_is_open=True,
        auto_refresh_enabled=False,
        interval_sec=5,
        last_refresh_ts=100.0,
        now_ts=106.0,
        has_open_positions=True,
    ) is False


def test_should_auto_refresh_positions_view_returns_false_when_interval_not_elapsed():
    assert should_auto_refresh_positions_view(
        market_is_open=True,
        auto_refresh_enabled=True,
        interval_sec=10,
        last_refresh_ts=100.0,
        now_ts=105.0,
        has_open_positions=True,
    ) is False


def test_should_auto_refresh_positions_view_returns_false_when_no_open_positions():
    assert should_auto_refresh_positions_view(
        market_is_open=True,
        auto_refresh_enabled=True,
        interval_sec=5,
        last_refresh_ts=100.0,
        now_ts=106.0,
        has_open_positions=False,
    ) is False


def test_should_auto_refresh_positions_view_returns_false_when_last_refresh_missing():
    assert should_auto_refresh_positions_view(
        market_is_open=True,
        auto_refresh_enabled=True,
        interval_sec=5,
        last_refresh_ts=None,
        now_ts=106.0,
        has_open_positions=True,
    ) is False
