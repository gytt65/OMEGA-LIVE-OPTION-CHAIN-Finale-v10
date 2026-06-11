import datetime as dt
import json
from pathlib import Path

import pandas as pd

from data_providers import NSEBhavCopyProvider
from eval.exec_aligned_reference import (
    load_known_nse_holiday_dates,
    load_s4_baseline_metrics,
    reconcile_entry_model_price,
    reconcile_exit_model_price,
    resolve_historical_schedule,
    resolve_projected_schedule,
    select_daily_signal_from_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_official_atm_row(trade_date: str) -> pd.Series:
    filtered_root = ROOT / "omega_data" / "validation" / "filtered_CE_DTE3-5"
    frames = [pd.read_csv(path) for path in sorted(filtered_root.glob("*/trades_*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["atm_dist"] = (df["moneyness"] - 1.0).abs()
    atm_only = df.loc[df.groupby("trade_date")["atm_dist"].idxmin()].copy()
    row = atm_only.loc[atm_only["trade_date"] == pd.Timestamp(trade_date)]
    assert len(row) == 1
    return row.iloc[0]


def test_signal_scan_matches_official_atm_selection_for_historical_date():
    provider = NSEBhavCopyProvider()
    snapshot = provider.get_daily_option_snapshot("2026-03-20")

    signal = select_daily_signal_from_snapshot(snapshot, signal_date=dt.date(2026, 3, 20))
    official = _load_official_atm_row("2026-03-20")

    assert signal["signal_date"] == "2026-03-20"
    assert signal["strike"] == int(official["strike"])
    assert signal["expiry"] == str(official["expiry_date"])
    assert signal["option_type"] == "CE"
    assert signal["model_close_price"] == official["market_price"]


def test_historical_schedule_uses_close_t1_when_t2_is_missing():
    provider = NSEBhavCopyProvider()

    schedule = resolve_historical_schedule(
        provider=provider,
        signal_date=dt.date(2025, 10, 17),
        strike=25750.0,
        option_type="CE",
        expiry_date="2025-10-20",
    )

    assert schedule["t1_date"] == "2025-10-20"
    assert schedule["t2_date"] is None
    assert schedule["exit_rule"] == "close_T1"
    assert schedule["holiday_resolution_ambiguous"] is False
    assert schedule["exit_rule_source"] == "historical_contract_data"


def test_projected_schedule_uses_open_t2_when_future_trade_is_safe():
    holiday_dates = load_known_nse_holiday_dates("2026-04-02", "2026-04-07")
    schedule = resolve_projected_schedule(
        signal_date=dt.date(2026, 4, 2),
        expiry_date="2026-04-07",
        holiday_dates=holiday_dates,
    )

    assert schedule["t1_date"] == "2026-04-03"
    assert schedule["t2_date"] == "2026-04-06"
    assert schedule["exit_rule"] == "open_T2"
    assert schedule["holiday_resolution_ambiguous"] is False
    assert schedule["exit_rule_source"] == "projected_calendar"


def test_projected_schedule_uses_close_t1_when_known_holiday_makes_open_t2_unsafe():
    holiday_dates = load_known_nse_holiday_dates("2026-04-08", "2026-04-13")
    schedule = resolve_projected_schedule(
        signal_date=dt.date(2026, 4, 8),
        expiry_date="2026-04-13",
        holiday_dates=holiday_dates,
    )

    assert schedule["t1_date"] == "2026-04-09"
    assert schedule["t2_date"] == "2026-04-13"
    assert schedule["exit_rule"] == "close_T1"
    assert schedule["holiday_resolution_ambiguous"] is False
    assert schedule["exit_rule_source"] == "projected_calendar"


def test_reconciliation_prices_match_saved_exec_aligned_trade():
    provider = NSEBhavCopyProvider()
    trades = pd.read_csv(ROOT / "omega_data" / "validation" / "exec_aligned" / "exec_aligned_trades.csv")
    row = trades.loc[trades["trade_date"] == "2026-03-20"].iloc[0]

    signal = {
        "signal_date": row["trade_date"],
        "strike": int(row["strike"]),
        "expiry": row["expiry"],
        "option_type": "CE",
        "exit_rule": row["corr_exit_used"],
    }

    entry_price = reconcile_entry_model_price(provider, signal=signal, entry_date=row["t1_date"])
    exit_price = reconcile_exit_model_price(
        provider,
        signal=signal,
        exit_date=row["t1_date"] if row["corr_exit_used"] == "close_T1" else row["t2_date"],
        exit_rule=row["corr_exit_used"],
    )

    assert entry_price == row["open_T1"]
    assert exit_price == row["corr_exit_price"]


def test_s4_baseline_metrics_are_loaded_from_saved_json():
    metrics = load_s4_baseline_metrics()
    summary = json.loads((ROOT / "omega_data" / "validation" / "exec_aligned" / "exec_summary.json").read_text())
    s4 = summary["scenarios"]["S4_corrected_exec_aligned"]

    assert metrics["sharpe"] == s4["sharpe"]
    assert metrics["win_rate"] == s4["win_rate"] / 100.0
    assert metrics["avg_pnl"] == s4["avg_pnl"]
    assert metrics["worst_trade"] == abs(s4["worst_trade"])
