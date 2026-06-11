#!/usr/bin/env python3
"""
Daily operator CLI for the CE DTE=3-5 paper-trading workflow.

Design:
- `signal` scans the same-day bhavcopy snapshot after market close.
- `entry` and `exit` record actual fills only.
- `reconcile-entry` and `reconcile-exit` fetch official bhavcopy model prices
  later, once the relevant bhavcopy exists.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Optional


_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from data_providers import NSEBhavCopyProvider
except Exception:  # pragma: no cover - exercised via runtime fallback
    NSEBhavCopyProvider = None

from eval.exec_aligned_reference import (
    load_known_nse_holiday_dates,
    reconcile_entry_model_price,
    reconcile_exit_model_price,
    resolve_historical_schedule,
    resolve_projected_schedule,
    select_daily_signal_from_snapshot,
)
from prod.paper_trader import EntryRecord, ExitRecord, PaperTrader, SignalRecord


def _fail(message: str, code: int = 1) -> None:
    print(f"\nERROR: {message}\n", file=sys.stderr)
    raise SystemExit(code)


def _load_provider() -> tuple[object | None, Optional[str]]:
    if NSEBhavCopyProvider is None:
        return None, "NSEBhavCopyProvider could not be imported from data_providers."
    try:
        return NSEBhavCopyProvider(), None
    except Exception as exc:  # pragma: no cover - depends on local environment
        return None, str(exc)


def _next_weekday(day: date) -> date:
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _fmt_rs(value: float) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    sign = "+" if value >= 0 else ""
    return f"Rs {sign}{value:,.0f}"


def _fmt_pct(value: float) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value * 100:.1f}%"


def _fmt_sharpe(value: float) -> str:
    if value is None or math.isnan(value):
        return "n/a (need >=5 trades)"
    return f"{value:.3f}"


def _signal_as_dict(signal: SignalRecord) -> dict:
    return {
        "signal_date": signal.signal_date,
        "strike": signal.strike,
        "expiry": signal.expiry,
        "option_type": signal.option_type,
        "dte": signal.dte,
        "model_close_price": signal.model_close_price,
        "nifty_spot": signal.nifty_spot,
    }


def _resolve_signal_schedule(signal_date: date, signal_data: dict, provider) -> dict:
    if signal_date < date.today():
        if provider is None:
            raise ValueError("Historical schedule resolution requires the bhavcopy provider.")
        schedule = resolve_historical_schedule(
            provider=provider,
            signal_date=signal_date,
            strike=signal_data["strike"],
            option_type=signal_data["option_type"],
            expiry_date=signal_data["expiry"],
        )
        if schedule["t1_date"] is None:
            raise ValueError(f"No bhavcopy-backed T+1 session found for {signal_date.isoformat()}.")
        return schedule

    holiday_dates = load_known_nse_holiday_dates(signal_date + timedelta(days=1), signal_data["expiry"])
    return resolve_projected_schedule(
        signal_date=signal_date,
        expiry_date=signal_data["expiry"],
        holiday_dates=holiday_dates,
    )


def _prompt_text(prompt: str, current: Optional[str] = None) -> str:
    suffix = f" [{current}]" if current else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or (current or "")


def _prompt_float(prompt: str, current: Optional[float] = None) -> float:
    suffix = f" [{current}]" if current is not None else ""
    raw = input(f"{prompt}{suffix}: ").strip()
    if not raw and current is not None:
        return float(current)
    return float(raw)


def _prompt_int(prompt: str, current: Optional[int] = None) -> int:
    suffix = f" [{current}]" if current is not None else ""
    raw = input(f"{prompt}{suffix}: ").strip()
    if not raw and current is not None:
        return int(current)
    return int(raw)


def _manual_signal_data(args, signal_dt: date, provider) -> tuple[dict, dict]:
    signal_data = {
        "signal_date": signal_dt.isoformat(),
        "strike": args.strike,
        "expiry": args.expiry,
        "option_type": "CE",
        "dte": args.dte,
        "model_close_price": args.model_close,
        "nifty_spot": args.nifty_spot,
    }

    if signal_data["strike"] is None:
        signal_data["strike"] = _prompt_int("Strike")
    if signal_data["expiry"] is None:
        signal_data["expiry"] = _prompt_text("Expiry YYYY-MM-DD")
    if signal_data["dte"] is None:
        signal_data["dte"] = _prompt_int("DTE")
    if signal_data["model_close_price"] is None:
        signal_data["model_close_price"] = _prompt_float("Bhavcopy close")
    if signal_data["nifty_spot"] is None:
        spot_raw = _prompt_text("Nifty spot (optional)")
        signal_data["nifty_spot"] = float(spot_raw) if spot_raw else None

    try:
        schedule = _resolve_signal_schedule(signal_dt, signal_data, provider)
    except ValueError:
        schedule = {
            "t1_date": _next_weekday(signal_dt).isoformat(),
            "t2_date": _next_weekday(_next_weekday(signal_dt)).isoformat(),
            "exit_rule": "close_T1",
            "holiday_resolution_ambiguous": True,
            "exit_rule_source": "manual_without_provider",
        }
    if args.exit_rule:
        schedule["exit_rule"] = args.exit_rule
        schedule["exit_rule_source"] = "manual_override"
        schedule["holiday_resolution_ambiguous"] = False

    return signal_data, schedule


def _scan_signal(signal_dt: date, provider) -> tuple[dict, dict]:
    snapshot = provider.get_daily_option_snapshot(signal_dt)
    signal_data = select_daily_signal_from_snapshot(snapshot, signal_date=signal_dt)
    schedule = _resolve_signal_schedule(signal_dt, signal_data, provider)
    return signal_data, schedule


def _print_status(status: dict, gate_eligible: bool, gate_reasons: list[str]) -> None:
    print()
    print("=" * 64)
    print(" PAPER TRADING STATUS - CE DTE=3-5 SHORT THETA")
    print("=" * 64)
    print(f" Closed trades        : {status['completed_trades']}")
    print(f" Open trades          : {status['open_trades']}")
    print(f" Reconciled trades    : {status['reconciled_trades']}")
    print(f" Closed unreconciled  : {status['closed_unreconciled_trades']}")
    if status["trades_remaining_for_gate"] > 0:
        print(f" Trades to gate       : {status['trades_remaining_for_gate']}")
    if status["reconciled_trades_remaining_for_gate"] > 0:
        print(f" Reconciliations to gate: {status['reconciled_trades_remaining_for_gate']}")
    print()
    print(" Actual performance")
    print(f"   Total P&L          : {_fmt_rs(status['total_pnl'])}")
    print(f"   Avg P&L / trade    : {_fmt_rs(status['avg_pnl_per_trade'])}")
    print(f"   Sharpe             : {_fmt_sharpe(status['sharpe'])}")
    print(f"   Win rate           : {_fmt_pct(status['win_rate'])}")
    print(f"   Max drawdown       : {_fmt_rs(status['max_drawdown'])}")
    print()
    print(" Reconciled model comparison")
    avg_gap = status["avg_fill_gap_per_lot"]
    gap_text = f"Rs {avg_gap:+.0f}/lot" if not math.isnan(avg_gap) else "n/a"
    print(f"   Avg fill gap       : {gap_text}")
    avg_model = status["avg_model_pnl"]
    print(f"   Avg model P&L      : {_fmt_rs(avg_model) if not math.isnan(avg_model) else 'n/a'}")
    print()
    print(" Saved S4 baseline")
    print(f"   Sharpe             : {status['backtest_baseline_sharpe']:.3f}")
    print(f"   Win rate           : {_fmt_pct(status['backtest_baseline_win_rate'])}")
    print(f"   Avg P&L / trade    : {_fmt_rs(status['backtest_baseline_avg_pnl'])}")
    print()
    print(" Promotion gate")
    print(
        f"   Completed req      : {status['completed_trades']}/"
        f"{status['min_trades_for_gate']}"
    )
    print(
        f"   Reconciliation req : {status['reconciled_trades']}/"
        f"{status['min_reconciled_trades_for_gate']} (both required)"
    )
    if gate_eligible:
        print("   READY for live trial")
    else:
        print("   NOT YET ELIGIBLE")
        for reason in gate_reasons:
            print(f"   - {reason}")
    print("=" * 64)
    print()


def _print_trades_table(trades) -> None:
    if not trades:
        print("No closed trades yet.")
        return
    header = (
        f"{'ID':>4}  {'Signal':>10}  {'Strike':>7}  {'Exit':>8}  "
        f"{'Actual':>10}  {'Model':>10}  {'Status':>12}"
    )
    print(header)
    print("-" * len(header))
    for trade in trades:
        print(
            f"{trade.trade_id:>4}  {trade.signal.signal_date:>10}  {trade.signal.strike:>7}  "
            f"{trade.signal.exit_rule:>8}  {_fmt_rs(trade.pnl_net):>10}  "
            f"{_fmt_rs(trade.model_pnl):>10}  {trade.status:>12}"
        )


def _print_fillgap_table(series: list[dict]) -> None:
    if not series:
        print("No reconciled fill-gap data yet.")
        return
    header = (
        f"{'ID':>4}  {'Date':>10}  {'Entry gap':>10}  {'Exit gap':>10}  "
        f"{'Total Rs':>10}  {'Actual':>10}  {'Model':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in series:
        print(
            f"{row['trade_id']:>4}  {row['date']:>10}  "
            f"{row['entry_gap']:>+10.2f}  {row['exit_gap']:>+10.2f}  "
            f"{row['total_gap_rs']:>+10.0f}  {_fmt_rs(row['pnl_net']):>10}  {_fmt_rs(row['model_pnl']):>10}"
        )


def cmd_signal(args, pt: PaperTrader, provider, provider_error: Optional[str]) -> None:
    signal_dt = date.fromisoformat(args.date) if args.date else date.today()

    if args.manual:
        signal_data, schedule = _manual_signal_data(args, signal_dt, provider)
        manual_override = True
        resolution_error = provider_error or ""
    else:
        if provider is None:
            _fail(
                "Automatic bhavcopy scan is unavailable because the provider could not be loaded. "
                "Retry with --manual for an explicit manual fallback."
                + (f" Provider error: {provider_error}" if provider_error else "")
            )
        try:
            signal_data, schedule = _scan_signal(signal_dt, provider)
        except Exception as exc:
            _fail(
                "Automatic bhavcopy signal scan failed. "
                "Use --manual only if you want an explicit manual fallback. "
                f"Details: {exc}"
            )
        manual_override = False
        resolution_error = ""

    signal_data["exit_rule"] = schedule["exit_rule"]
    signal_data["exit_rule_source"] = schedule["exit_rule_source"]
    signal_data["holiday_resolution_ambiguous"] = bool(schedule.get("holiday_resolution_ambiguous", False))

    print()
    print("SIGNAL")
    print("-" * 64)
    print(f" Signal date              : {signal_data['signal_date']}")
    print(f" Strike                   : {signal_data['strike']} CE")
    print(f" Expiry                   : {signal_data['expiry']}")
    print(f" DTE                      : {signal_data['dte']}")
    print(f" Bhavcopy close           : Rs {signal_data['model_close_price']:.2f}")
    if signal_data.get("nifty_spot") is not None:
        print(f" Nifty spot               : {signal_data['nifty_spot']:.2f}")
    print(f" Planned T+1 session      : {schedule.get('t1_date') or 'n/a'}")
    print(f" Planned T+2 session      : {schedule.get('t2_date') or 'n/a'}")
    print(f" Exit rule                : {signal_data['exit_rule']}")
    print(f" Exit rule source         : {signal_data['exit_rule_source']}")
    if signal_data["holiday_resolution_ambiguous"]:
        print(" Holiday resolution       : ambiguous -> conservative close_T1")
    print()

    t1_display = schedule.get("t1_date") or _next_weekday(signal_dt).isoformat()
    if signal_data["exit_rule"] == "open_T2":
        t2_display = schedule.get("t2_date") or _next_weekday(date.fromisoformat(t1_display)).isoformat()
        print(f" Entry action             : SELL 1 lot at {t1_display} market open")
        print(f" Exit action              : BUY 1 lot at {t2_display} market open")
    else:
        print(f" Entry action             : SELL 1 lot at {t1_display} market open")
        print(f" Exit action              : BUY 1 lot at {t1_display} close")
    print()

    if args.record:
        signal = SignalRecord(**signal_data)
        trade_id = pt.open_trade(signal, manual_override=manual_override, resolution_error=resolution_error)
        print(f" Recorded as trade_id     : {trade_id}")
        print(f" Next step                : python scripts/paper_trade.py entry {trade_id} <fill_price>")
        print()


def cmd_entry(args, pt: PaperTrader) -> None:
    trade_id = int(args.trade_id)
    trade = pt._get(trade_id)
    entry = EntryRecord(
        entry_date=args.date or date.today().isoformat(),
        actual_fill=float(args.fill_price),
        model_open_price=float(args.model_open) if args.model_open is not None else None,
        model_price_source="manual_override" if args.model_open is not None else None,
    )
    pt.record_entry(trade_id, entry)

    print()
    print(f"ENTRY RECORDED - trade {trade_id}")
    print("-" * 64)
    print(f" Entry date               : {entry.entry_date}")
    print(f" Actual fill              : Rs {entry.actual_fill:.2f}")
    if entry.model_open_price is not None:
        print(f" Manual model open        : Rs {entry.model_open_price:.2f}")
        print(f" Entry fill gap           : Rs {entry.fill_gap:+.2f}/unit")
    else:
        print(" Model open               : pending reconciliation")
        print(" Reconcile later with     : reconcile-entry")
    if trade.signal.exit_rule == "close_T1":
        print(f" Planned exit             : same session close ({entry.entry_date})")
    else:
        print(f" Planned exit             : next trading session open after {entry.entry_date}")
    print()


def cmd_exit(args, pt: PaperTrader) -> None:
    trade_id = int(args.trade_id)
    trade = pt._get(trade_id)
    exit_type = args.exit_type or trade.signal.exit_rule
    exit_record = ExitRecord(
        exit_date=args.date or date.today().isoformat(),
        actual_fill=float(args.fill_price),
        exit_type=exit_type,
        model_exit_price=float(args.model_exit) if args.model_exit is not None else None,
        model_price_source="manual_override" if args.model_exit is not None else None,
    )
    closed = pt.record_exit(trade_id, exit_record, notes=args.notes or "")
    if args.model_pnl is not None:
        closed = pt.override_model_pnl(
            trade_id,
            model_pnl=float(args.model_pnl),
            model_price_source="manual_override",
        )

    print()
    print(f"EXIT RECORDED - trade {trade_id}")
    print("-" * 64)
    print(f" Exit date                : {exit_record.exit_date}")
    print(f" Exit type                : {exit_type}")
    print(f" Actual exit fill         : Rs {exit_record.actual_fill:.2f}")
    print(f" Gross P&L                : {_fmt_rs(closed.pnl_gross)}")
    print(f" Costs                    : {_fmt_rs(closed.costs)}")
    print(f" Net P&L                  : {_fmt_rs(closed.pnl_net)}")
    if exit_record.model_exit_price is not None:
        print(f" Manual model exit        : Rs {exit_record.model_exit_price:.2f}")
        print(f" Exit fill gap            : Rs {exit_record.fill_gap:+.2f}/unit")
    else:
        print(" Model exit               : pending reconciliation")
        print(" Reconcile later with     : reconcile-exit")
    if closed.model_pnl is not None:
        print(f" Model P&L                : {_fmt_rs(closed.model_pnl)}")
    print()


def cmd_reconcile_entry(args, pt: PaperTrader, provider, provider_error: Optional[str]) -> None:
    trade_id = int(args.trade_id)
    trade = pt._get(trade_id)
    if trade.entry is None:
        _fail(f"Trade {trade_id} has no entry to reconcile yet.")
    entry_date = args.date or trade.entry.entry_date

    resolution_error = ""
    if args.model_open is not None:
        model_open = float(args.model_open)
        source = "manual_override"
    else:
        if provider is None:
            if args.manual:
                model_open = _prompt_float("Manual model OPEN(T+1)")
                source = "manual_override"
            else:
                _fail(
                    "Bhavcopy reconciliation is unavailable because the provider could not be loaded. "
                    "Use --manual or --model-open for an explicit override."
                    + (f" Provider error: {provider_error}" if provider_error else "")
                )
        else:
            model_open = reconcile_entry_model_price(provider, signal=_signal_as_dict(trade.signal), entry_date=entry_date)
            if model_open is None:
                if args.manual:
                    resolution_error = f"Automatic bhavcopy OPEN(T+1) resolution failed for {entry_date}."
                    model_open = _prompt_float("Manual model OPEN(T+1)")
                    source = "manual_override"
                else:
                    _fail(
                        f"Automatic bhavcopy OPEN(T+1) resolution failed for trade {trade_id} on {entry_date}. "
                        "Use --manual or --model-open only if you want an explicit override."
                    )
            else:
                source = "bhavcopy"

    trade = pt.reconcile_entry(
        trade_id,
        model_open_price=model_open,
        model_price_source=source,
        resolution_error=resolution_error,
    )

    print()
    print(f"ENTRY RECONCILED - trade {trade_id}")
    print("-" * 64)
    print(f" Entry date               : {entry_date}")
    print(f" Actual fill              : Rs {trade.entry.actual_fill:.2f}")
    print(f" Model OPEN(T+1)          : Rs {trade.entry.model_open_price:.2f}")
    print(f" Entry fill gap           : Rs {trade.entry.fill_gap:+.2f}/unit")
    print(f" Price source             : {trade.entry.model_price_source}")
    if trade.entry.resolution_error:
        print(f" Resolution note          : {trade.entry.resolution_error}")
    print()


def cmd_reconcile_exit(args, pt: PaperTrader, provider, provider_error: Optional[str]) -> None:
    trade_id = int(args.trade_id)
    trade = pt._get(trade_id)
    if trade.exit is None:
        _fail(f"Trade {trade_id} has no exit to reconcile yet.")

    exit_date = args.date or trade.exit.exit_date
    exit_rule = args.exit_type or trade.exit.exit_type or trade.signal.exit_rule
    resolution_error = ""

    if args.model_exit is not None:
        model_exit = float(args.model_exit)
        source = "manual_override"
    else:
        if provider is None:
            if args.manual:
                model_exit = _prompt_float(f"Manual model {'OPEN(T+2)' if exit_rule == 'open_T2' else 'CLOSE(T+1)'}")
                source = "manual_override"
            else:
                _fail(
                    "Bhavcopy reconciliation is unavailable because the provider could not be loaded. "
                    "Use --manual or --model-exit for an explicit override."
                    + (f" Provider error: {provider_error}" if provider_error else "")
                )
        else:
            model_exit = reconcile_exit_model_price(
                provider,
                signal=_signal_as_dict(trade.signal),
                exit_date=exit_date,
                exit_rule=exit_rule,
            )
            if model_exit is None:
                if args.manual:
                    resolution_error = (
                        f"Automatic bhavcopy {'OPEN(T+2)' if exit_rule == 'open_T2' else 'CLOSE(T+1)'} "
                        f"resolution failed for {exit_date}."
                    )
                    model_exit = _prompt_float(f"Manual model {'OPEN(T+2)' if exit_rule == 'open_T2' else 'CLOSE(T+1)'}")
                    source = "manual_override"
                else:
                    _fail(
                        f"Automatic bhavcopy reconciliation failed for trade {trade_id} on {exit_date}. "
                        "Use --manual or --model-exit only if you want an explicit override."
                    )
            else:
                source = "bhavcopy"

    trade = pt.reconcile_exit(
        trade_id,
        model_exit_price=model_exit,
        model_price_source=source,
        resolution_error=resolution_error,
    )

    print()
    print(f"EXIT RECONCILED - trade {trade_id}")
    print("-" * 64)
    print(f" Exit date                : {exit_date}")
    print(f" Exit rule                : {exit_rule}")
    print(f" Actual fill              : Rs {trade.exit.actual_fill:.2f}")
    print(f" Model exit price         : Rs {trade.exit.model_exit_price:.2f}")
    print(f" Exit fill gap            : Rs {trade.exit.fill_gap:+.2f}/unit")
    print(f" Price source             : {trade.exit.model_price_source}")
    if trade.exit.resolution_error:
        print(f" Resolution note          : {trade.exit.resolution_error}")
    if trade.model_pnl is not None:
        print(f" Reconciled model P&L     : {_fmt_rs(trade.model_pnl)}")
        print(f" Actual vs model diff     : {_fmt_rs(trade.pnl_net - trade.model_pnl)}")
    print()


def cmd_status(args, pt: PaperTrader) -> None:
    status = pt.status()
    eligible, reasons = pt.gate_check()
    if args.json:
        status["gate_eligible"] = eligible
        status["gate_reasons"] = reasons
        print(json.dumps(status, indent=2, default=str))
        return
    _print_status(status, eligible, reasons)


def cmd_trades(args, pt: PaperTrader) -> None:
    trades = pt.recent_trades(int(args.n or 10))
    if args.json:
        print(json.dumps([trade.to_dict() for trade in trades], indent=2, default=str))
        return
    print()
    _print_trades_table(trades)
    print()


def cmd_fillgap(args, pt: PaperTrader) -> None:
    series = pt.fill_gap_series()
    if args.json:
        print(json.dumps(series, indent=2, default=str))
        return
    print()
    _print_fillgap_table(series)
    print()


def cmd_cancel(args, pt: PaperTrader) -> None:
    pt.cancel_trade(int(args.trade_id), reason=args.reason or "")
    print()
    print(f"Cancelled trade {args.trade_id}.")
    if args.reason:
        print(f"Reason: {args.reason}")
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper_trade",
        description="Daily CLI for the CE DTE=3-5 paper-trading workflow",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_signal = sub.add_parser("signal", help="Scan same-day bhavcopy for the signal")
    p_signal.add_argument("--record", action="store_true", help="Persist the signal as an open trade")
    p_signal.add_argument("--date", metavar="YYYY-MM-DD", help="Signal date override")
    p_signal.add_argument("--manual", action="store_true", help="Use explicit manual fallback instead of automatic scan")
    p_signal.add_argument("--strike", type=int, help="Manual strike")
    p_signal.add_argument("--expiry", help="Manual expiry YYYY-MM-DD")
    p_signal.add_argument("--dte", type=int, help="Manual DTE")
    p_signal.add_argument("--model-close", type=float, help="Manual bhavcopy close")
    p_signal.add_argument("--nifty-spot", type=float, help="Manual spot")
    p_signal.add_argument("--exit-rule", choices=["open_T2", "close_T1"], help="Manual exit-rule override")

    p_entry = sub.add_parser("entry", help="Record actual entry fill")
    p_entry.add_argument("trade_id")
    p_entry.add_argument("fill_price")
    p_entry.add_argument("--date", metavar="YYYY-MM-DD", help="Entry date override")
    p_entry.add_argument("--model-open", type=float, help="Explicit manual model OPEN(T+1) override")

    p_exit = sub.add_parser("exit", help="Record actual exit fill")
    p_exit.add_argument("trade_id")
    p_exit.add_argument("fill_price")
    p_exit.add_argument("--date", metavar="YYYY-MM-DD", help="Exit date override")
    p_exit.add_argument("--exit-type", choices=["open_T2", "close_T1"], help="Explicit exit type override")
    p_exit.add_argument("--model-exit", type=float, help="Explicit manual model exit price override")
    p_exit.add_argument("--model-pnl", type=float, help="Explicit manual model P&L override")
    p_exit.add_argument("--notes", help="Free-text note")

    p_re_entry = sub.add_parser("reconcile-entry", help="Fetch or record official bhavcopy OPEN(T+1)")
    p_re_entry.add_argument("trade_id")
    p_re_entry.add_argument("--date", metavar="YYYY-MM-DD", help="Entry date override")
    p_re_entry.add_argument("--manual", action="store_true", help="Allow explicit manual fallback")
    p_re_entry.add_argument("--model-open", type=float, help="Explicit manual model OPEN(T+1) override")

    p_re_exit = sub.add_parser("reconcile-exit", help="Fetch or record official bhavcopy exit price")
    p_re_exit.add_argument("trade_id")
    p_re_exit.add_argument("--date", metavar="YYYY-MM-DD", help="Exit date override")
    p_re_exit.add_argument("--exit-type", choices=["open_T2", "close_T1"], help="Override exit rule for reconciliation")
    p_re_exit.add_argument("--manual", action="store_true", help="Allow explicit manual fallback")
    p_re_exit.add_argument("--model-exit", type=float, help="Explicit manual model exit override")

    p_status = sub.add_parser("status", help="Show rolling metrics and gate status")
    p_status.add_argument("--json", action="store_true")

    p_trades = sub.add_parser("trades", help="Show recent closed trades")
    p_trades.add_argument("--n", default="10")
    p_trades.add_argument("--json", action="store_true")

    p_fillgap = sub.add_parser("fillgap", help="Show reconciled fill-gap series")
    p_fillgap.add_argument("--json", action="store_true")

    p_cancel = sub.add_parser("cancel", help="Cancel an open trade")
    p_cancel.add_argument("trade_id")
    p_cancel.add_argument("--reason")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    provider, provider_error = _load_provider()
    pt = PaperTrader()

    if args.command == "signal":
        cmd_signal(args, pt, provider, provider_error)
    elif args.command == "entry":
        cmd_entry(args, pt)
    elif args.command == "exit":
        cmd_exit(args, pt)
    elif args.command == "reconcile-entry":
        cmd_reconcile_entry(args, pt, provider, provider_error)
    elif args.command == "reconcile-exit":
        cmd_reconcile_exit(args, pt, provider, provider_error)
    elif args.command == "status":
        cmd_status(args, pt)
    elif args.command == "trades":
        cmd_trades(args, pt)
    elif args.command == "fillgap":
        cmd_fillgap(args, pt)
    elif args.command == "cancel":
        cmd_cancel(args, pt)


if __name__ == "__main__":
    main()
