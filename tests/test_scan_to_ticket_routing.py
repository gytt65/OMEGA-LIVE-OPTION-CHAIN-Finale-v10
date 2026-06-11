from types import SimpleNamespace

from paper_trade_ui import (
    analyze_basket_workbench,
    build_basket_payoff_figure,
    build_basket_risk_zoom_figure,
    build_portfolio_basket_analysis,
    build_strategy_overview_items,
    group_open_positions_by_basket,
    normalize_nirv_scan_rows,
    normalize_omega2_scan_rows,
    normalize_omega_scan_rows,
    resolve_quote_snapshot,
    sync_scan_selection_to_basket_legs,
)
from omega2_types import Omega2ScanResult


def test_normalize_nirv_scan_rows_produces_broker_ticket_metadata():
    scan_rows = [
        (
            "CE",
            24000.0,
            SimpleNamespace(
                fair_value=123.4,
                market_price=100.0,
                mispricing_pct=23.4,
                signal="BUY",
                confidence_level=88.0,
                physical_profit_prob=67.0,
            ),
        )
    ]

    rows = normalize_nirv_scan_rows(
        scan_rows,
        underlying="Nifty 50",
        instrument_key="NSE_INDEX|Nifty 50",
        expiry="2026-04-09",
        lot_size=50,
        source_scan="NIRV Chain Scan",
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["source_model"] == "NIRV"
    assert row["source_scan"] == "NIRV Chain Scan"
    assert row["default_intent"] == "BUY_TO_OPEN"
    assert row["option_type"] == "CE"
    assert row["fair_value"] == 123.4
    assert row["market_price"] == 100.0
    assert row["lot_size"] == 50


def test_normalize_omega_scan_rows_maps_sell_signal_to_short_open_default():
    scan_rows = [
        (
            "PE",
            23800.0,
            SimpleNamespace(
                fair_value=80.0,
                market_price=100.0,
                mispricing_pct=-20.0,
                signal="SELL",
                confidence_level=72.0,
                physical_profit_prob=58.0,
                nirv_fair_value=84.0,
            ),
        )
    ]

    rows = normalize_omega_scan_rows(
        scan_rows,
        underlying="Nifty 50",
        instrument_key="NSE_INDEX|Nifty 50",
        expiry="2026-04-09",
        lot_size=50,
        source_scan="OMEGA Chain Scan",
    )

    row = rows[0]
    assert row["source_model"] == "OMEGA"
    assert row["default_intent"] == "SELL_TO_OPEN"
    assert row["option_type"] == "PE"
    assert row["nirv_fair_value"] == 84.0


def test_normalize_omega2_scan_rows_preserves_expected_edge_fields():
    scan_rows = [
        (
            "CE",
            24050.0,
            Omega2ScanResult(
                signal="BUY",
                action="BUY CALL",
                conviction_score=81,
                expected_edge_pct=9.5,
                expected_edge_abs=11.0,
                fair_value=121.0,
                market_price=110.0,
                mispricing_pct=10.0,
                option_type="CE",
                strike=24050.0,
                why="Edge is positive.",
            ),
        )
    ]

    rows = normalize_omega2_scan_rows(
        scan_rows,
        underlying="Nifty 50",
        instrument_key="NSE_INDEX|Nifty 50",
        expiry="2026-04-09",
        lot_size=50,
        source_scan="OMEGA 2.0 Chain Scan",
    )

    row = rows[0]
    assert row["source_model"] == "OMEGA2"
    assert row["default_intent"] == "BUY_TO_OPEN"
    assert row["expected_edge_pct"] == 9.5
    assert row["expected_edge_abs"] == 11.0
    assert row["conviction_score"] == 81


def test_resolve_quote_snapshot_prefers_live_then_snapshot_then_entry_price():
    contract = {
        "underlying": "Nifty 50",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "expiry": "2026-04-09",
        "strike": 24000.0,
        "option_type": "CE",
    }

    live = resolve_quote_snapshot(
        contract,
        live_quote={"current_price": 111.0, "quote_source": "live_chain", "quote_timestamp": "live-ts"},
        snapshot_quote={"current_price": 109.0, "quote_source": "canonical_snapshot", "quote_timestamp": "snap-ts"},
        fallback_price=105.0,
    )
    assert live["current_price"] == 111.0
    assert live["quote_source"] == "live_chain"
    assert live["is_stale"] is False

    snap = resolve_quote_snapshot(
        contract,
        live_quote=None,
        snapshot_quote={"current_price": 109.0, "quote_source": "canonical_snapshot", "quote_timestamp": "snap-ts"},
        fallback_price=105.0,
    )
    assert snap["current_price"] == 109.0
    assert snap["quote_source"] == "canonical_snapshot"
    assert snap["is_stale"] is False

    stale = resolve_quote_snapshot(
        contract,
        live_quote=None,
        snapshot_quote=None,
        fallback_price=105.0,
    )
    assert stale["current_price"] == 105.0
    assert stale["quote_source"] == "last_entry"
    assert stale["is_stale"] is True


def test_sync_scan_selection_to_basket_legs_preserves_multiple_selected_rows():
    selected_rows = [
        {
            "row_id": "row-a",
            "underlying": "Nifty 50",
            "instrument_key": "NSE_INDEX|Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24000.0,
            "option_type": "CE",
            "market_price": 100.0,
            "fair_value": 120.0,
            "default_intent": "BUY_TO_OPEN",
            "lot_size": 50,
            "signal": "BUY",
            "source_scan": "NIRV Chain Scan",
            "source_model": "NIRV",
            "spot_price": 24020.0,
        },
        {
            "row_id": "row-b",
            "underlying": "Nifty 50",
            "instrument_key": "NSE_INDEX|Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24100.0,
            "option_type": "CE",
            "market_price": 60.0,
            "fair_value": 55.0,
            "default_intent": "SELL_TO_OPEN",
            "lot_size": 50,
            "signal": "SELL",
            "source_scan": "OMEGA Chain Scan",
            "source_model": "OMEGA",
            "spot_price": 24020.0,
        },
    ]

    legs = sync_scan_selection_to_basket_legs(selected_rows, existing_legs=[])

    assert len(legs) == 2
    assert {leg["source_row_id"] for leg in legs} == {"row-a", "row-b"}
    assert {leg["intent"] for leg in legs} == {"BUY_TO_OPEN", "SELL_TO_OPEN"}


def test_sync_scan_selection_to_basket_legs_captures_basket_add_snapshot_once_and_preserves_it_on_refresh():
    first_row = {
        "row_id": "row-a",
        "underlying": "Nifty 50",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "expiry": "2026-04-09",
        "strike": 24000.0,
        "option_type": "CE",
        "market_price": 100.0,
        "fair_value": 120.0,
        "default_intent": "BUY_TO_OPEN",
        "lot_size": 50,
        "signal": "BUY",
        "source_scan": "NIRV Chain Scan",
        "source_model": "NIRV",
        "spot_price": 24020.0,
        # Quote metadata is a useful time-ish marker for preserving the basket-add moment.
        "quote_source": "canonical_snapshot",
        "quote_timestamp": "2026-04-03T10:00:00+05:30",
    }

    legs_first = sync_scan_selection_to_basket_legs([first_row], existing_legs=[])
    assert len(legs_first) == 1
    leg_first = legs_first[0]

    assert leg_first.get("basket_add_price") == 100.0
    assert leg_first.get("basket_add_fair_value") == 120.0
    assert leg_first.get("basket_add_source_model") == "NIRV"
    assert leg_first.get("basket_add_quote_timestamp") == "2026-04-03T10:00:00+05:30"

    refreshed_row = dict(first_row)
    refreshed_row.update(
        {
            "market_price": 105.0,
            "fair_value": 125.0,
            "quote_source": "live_chain",
            "quote_timestamp": "2026-04-03T10:05:00+05:30",
        }
    )

    legs_second = sync_scan_selection_to_basket_legs([refreshed_row], existing_legs=legs_first)
    assert len(legs_second) == 1
    leg_second = legs_second[0]

    # Market refreshes should update the working values...
    assert leg_second["entry_price"] == 105.0
    assert leg_second["fair_value"] == 125.0
    # ...but should not overwrite the basket-add snapshot values captured on first selection.
    assert leg_second.get("basket_add_price") == 100.0
    assert leg_second.get("basket_add_fair_value") == 120.0
    assert leg_second.get("basket_add_source_model") == "NIRV"
    assert leg_second.get("basket_add_quote_timestamp") == "2026-04-03T10:00:00+05:30"


def test_analyze_basket_workbench_detects_bull_call_spread_and_payoff_shape():
    basket_legs = [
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
            "spot_price": 24020.0,
        },
        {
            "source_row_id": "row-b",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24100.0,
            "option_type": "CE",
            "intent": "SELL_TO_OPEN",
            "lots": 1,
            "lot_size": 50,
            "entry_price": 60.0,
            "spot_price": 24020.0,
        },
    ]

    analysis = analyze_basket_workbench(basket_legs, spot_price=24020.0)

    assert analysis["expiry_mode"] == "same_expiry"
    assert analysis["strategy_label"] == "Bull Call Spread"
    assert analysis["net_premium_type"] == "Debit"
    assert analysis["max_profit"] == 3000.0
    assert analysis["max_loss"] == -2000.0
    assert len(analysis["breakevens"]) == 1
    assert round(analysis["breakevens"][0], 2) == 24040.0
    assert len(analysis["payoff_curve"]["spot_range"]) == len(analysis["payoff_curve"]["pnl_values"])
    assert analysis["payoff_curve"]["pnl_values"][0] == -2000.0


def test_analyze_basket_workbench_detects_long_straddle():
    basket_legs = [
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
            "spot_price": 24000.0,
        },
        {
            "source_row_id": "row-b",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24000.0,
            "option_type": "PE",
            "intent": "BUY_TO_OPEN",
            "lots": 1,
            "lot_size": 50,
            "entry_price": 80.0,
            "spot_price": 24000.0,
        },
    ]

    analysis = analyze_basket_workbench(basket_legs, spot_price=24000.0)

    assert analysis["strategy_label"] == "Long Straddle"
    assert analysis["net_premium_type"] == "Debit"
    assert analysis["max_loss"] == -9000.0
    assert len(analysis["breakevens"]) == 2


def test_analyze_basket_workbench_marks_mixed_expiry_as_advanced():
    basket_legs = [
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
            "spot_price": 24020.0,
        },
        {
            "source_row_id": "row-b",
            "underlying": "Nifty 50",
            "expiry": "2026-04-16",
            "strike": 24100.0,
            "option_type": "CE",
            "intent": "SELL_TO_OPEN",
            "lots": 1,
            "lot_size": 50,
            "entry_price": 60.0,
            "spot_price": 24020.0,
        },
    ]

    analysis = analyze_basket_workbench(basket_legs, spot_price=24020.0)

    assert analysis["expiry_mode"] == "mixed_expiry"
    assert analysis["strategy_label"] == "Advanced / Mixed Expiry"
    assert analysis["payoff_available"] is False


def test_build_basket_payoff_figure_adds_clear_reference_annotations():
    basket_legs = [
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
            "spot_price": 24020.0,
        },
        {
            "source_row_id": "row-b",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24100.0,
            "option_type": "CE",
            "intent": "SELL_TO_OPEN",
            "lots": 1,
            "lot_size": 50,
            "entry_price": 60.0,
            "spot_price": 24020.0,
        },
    ]
    analysis = analyze_basket_workbench(basket_legs, spot_price=24020.0)

    fig = build_basket_payoff_figure(analysis)

    assert fig.layout.height == 520
    assert fig.layout.hovermode == "x unified"
    assert len(fig.data) >= 4
    annotation_texts = {annotation.text for annotation in fig.layout.annotations}
    assert any("Spot" in text for text in annotation_texts)
    assert any("BE" in text for text in annotation_texts)


def test_build_strategy_overview_items_groups_repo_style_metrics():
    basket_legs = [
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
            "spot_price": 24020.0,
        },
        {
            "source_row_id": "row-b",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24100.0,
            "option_type": "CE",
            "intent": "SELL_TO_OPEN",
            "lots": 1,
            "lot_size": 50,
            "entry_price": 60.0,
            "spot_price": 24020.0,
        },
    ]
    analysis = analyze_basket_workbench(basket_legs, spot_price=24020.0)

    items = build_strategy_overview_items(analysis)

    assert len(items) >= 6
    assert items[0]["label"] == "Strategy"
    labels = {item["label"] for item in items}
    assert "Net Debit" in labels
    assert "Max Profit" in labels
    assert "Max Loss" in labels
    assert "Breakeven(s)" in labels
    assert "Mode" in labels


def test_build_basket_payoff_figure_keeps_zero_floor_visible_for_non_negative_payoff():
    analysis = {
        "strategy_label": "No Loss Example",
        "spot_price": 22713.10,
        "breakevens": [20609.08],
        "payoff_curve": {
            "spot_range": [18805.30, 20000.0, 20609.08, 24000.0, 26000.0],
            "pnl_values": [116301.10, 40000.0, 0.0, 0.0, 0.0],
        },
    }

    fig = build_basket_payoff_figure(analysis)

    assert fig.layout.yaxis.range[0] < 0
    floor_trace = next(trace for trace in fig.data if trace.name == "Loss Floor")
    assert floor_trace.line.width >= 4


def test_build_basket_risk_zoom_figure_exists_for_highly_skewed_payoff():
    analysis = {
        "strategy_label": "Skewed Basket",
        "spot_price": 22713.10,
        "breakevens": [20567.0, 23584.0],
        "max_loss": -2181.0,
        "max_profit": float("inf"),
        "payoff_curve": {
            "spot_range": [18805.30, 20000.0, 20567.0, 22713.10, 23584.0, 26000.0],
            "pnl_values": [116301.10, 40000.0, -2181.0, -2181.0, -2181.0, 160000.0],
        },
    }

    fig = build_basket_risk_zoom_figure(analysis)

    assert fig is not None
    assert fig.layout.height == 240
    assert fig.layout.yaxis.range[0] < 0


def test_group_open_positions_by_basket_collects_strategy_groups():
    open_positions = [
        {
            "position_id": "p1",
            "basket_id": "basket-1",
            "strategy_label": "Bull Call Spread",
            "source_model": "OMEGA",
            "source_scan": "OMEGA Chain Scan",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24000.0,
            "option_type": "CE",
            "side": "LONG",
            "open_lots": 1,
            "lot_size": 50,
            "entry_price": 100.0,
            "current_price": 120.0,
            "unrealized_pnl": 1000.0,
            "realized_pnl_to_date": 0.0,
            "current_model_gap": 400.0,
            "current_value": 6000.0,
            "blocked_margin": 0.0,
            "quote_source": "canonical_snapshot",
            "quote_timestamp": "ts",
            "spot_reference": 24020.0,
        },
        {
            "position_id": "p2",
            "basket_id": "basket-1",
            "strategy_label": "Bull Call Spread",
            "source_model": "OMEGA",
            "source_scan": "OMEGA Chain Scan",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 24100.0,
            "option_type": "CE",
            "side": "SHORT",
            "open_lots": 1,
            "lot_size": 50,
            "entry_price": 60.0,
            "current_price": 50.0,
            "unrealized_pnl": 500.0,
            "realized_pnl_to_date": 0.0,
            "current_model_gap": -100.0,
            "current_value": 2500.0,
            "blocked_margin": 5000.0,
            "quote_source": "canonical_snapshot",
            "quote_timestamp": "ts",
            "spot_reference": 24020.0,
        },
        {
            "position_id": "p3",
            "basket_id": "",
            "strategy_label": "",
            "source_model": "NIRV",
            "source_scan": "Analyzer",
            "underlying": "Nifty 50",
            "expiry": "2026-04-09",
            "strike": 23900.0,
            "option_type": "PE",
            "side": "LONG",
            "open_lots": 1,
            "lot_size": 50,
            "entry_price": 80.0,
            "current_price": 76.0,
            "unrealized_pnl": -200.0,
            "realized_pnl_to_date": 0.0,
            "current_model_gap": 50.0,
            "current_value": 3800.0,
            "blocked_margin": 0.0,
            "quote_source": "canonical_snapshot",
            "quote_timestamp": "ts",
            "spot_reference": 24020.0,
        },
    ]

    grouped = group_open_positions_by_basket(open_positions)

    assert len(grouped) == 2
    first = grouped[0]
    assert first["basket_id"] == "basket-1"
    assert first["strategy_label"] == "Bull Call Spread"
    assert first["legs_count"] == 2
    assert first["unrealized_pnl"] == 1500.0
    assert first["current_model_gap"] == 300.0
    assert first["source_models"] == ["OMEGA"]


def test_build_portfolio_basket_analysis_reuses_same_expiry_payoff_engine():
    basket_group = {
        "basket_id": "basket-1",
        "strategy_label": "Bull Call Spread",
        "positions": [
            {
                "position_id": "p1",
                "underlying": "Nifty 50",
                "expiry": "2026-04-09",
                "strike": 24000.0,
                "option_type": "CE",
                "side": "LONG",
                "open_lots": 1,
                "lot_size": 50,
                "entry_price": 100.0,
                "current_price": 120.0,
                "spot_reference": 24020.0,
                "quote_source": "canonical_snapshot",
                "quote_timestamp": "ts",
            },
            {
                "position_id": "p2",
                "underlying": "Nifty 50",
                "expiry": "2026-04-09",
                "strike": 24100.0,
                "option_type": "CE",
                "side": "SHORT",
                "open_lots": 1,
                "lot_size": 50,
                "entry_price": 60.0,
                "current_price": 50.0,
                "spot_reference": 24020.0,
                "quote_source": "canonical_snapshot",
                "quote_timestamp": "ts",
            },
        ],
    }
    quote_map = {
        "dummy1": {"current_price": 120.0, "quote_source": "canonical_snapshot", "quote_timestamp": "ts", "fair_value_current": 128.0},
        "dummy2": {"current_price": 50.0, "quote_source": "canonical_snapshot", "quote_timestamp": "ts", "fair_value_current": 45.0},
    }

    analysis = build_portfolio_basket_analysis(basket_group, quote_map)

    assert analysis["expiry_mode"] == "same_expiry"
    assert analysis["strategy_label"] == "Bull Call Spread"
    assert analysis["max_profit"] == 3000.0
    assert analysis["max_loss"] == -2000.0
    assert len(analysis["breakevens"]) == 1
