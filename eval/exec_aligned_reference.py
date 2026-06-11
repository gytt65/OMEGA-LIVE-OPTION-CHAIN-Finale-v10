"""
Shared execution-aligned reference helpers for paper trading and validation.

This module centralizes the contract-aware bhavcopy lookup logic used by the
execution-aligned validator and the paper-trading workflow so the two cannot
silently drift apart.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Optional

from eval.cost_model import IndiaOptionsCostModel


_ROOT = Path(__file__).resolve().parents[1]
_EXEC_SUMMARY_PATH = _ROOT / "omega_data" / "validation" / "exec_aligned" / "exec_summary.json"
_BACKFILL_LOG_PATH = _ROOT / "logs" / "backfill_bhavcopy.log"
_CURATED_NSE_HOLIDAYS = {
    dt.date(2026, 1, 26),
    dt.date(2026, 3, 3),
    dt.date(2026, 3, 31),
    dt.date(2026, 4, 10),
    dt.date(2026, 4, 14),
    dt.date(2026, 5, 1),
}
_HOLIDAY_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_KNOWN_HOLIDAY_CACHE: Optional[set[dt.date]] = None


def _to_date(value: dt.date | dt.datetime | str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value)[:10])


def _iso_date(value: dt.date | dt.datetime | str | None) -> Optional[str]:
    if value is None:
        return None
    return _to_date(value).isoformat()


def _next_weekday(day: dt.date) -> dt.date:
    nxt = day + dt.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += dt.timedelta(days=1)
    return nxt


def _select_atm_strikes(spot: float, available_strikes: list[float]) -> list[float]:
    if not available_strikes:
        return []
    strikes = sorted(set(float(s) for s in available_strikes))
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    result = {strikes[atm_idx]}
    if atm_idx > 0:
        result.add(strikes[atm_idx - 1])
    if atm_idx < len(strikes) - 1:
        result.add(strikes[atm_idx + 1])
    return sorted(result)


def load_known_nse_holiday_dates(
    start: dt.date | dt.datetime | str | None = None,
    end: dt.date | dt.datetime | str | None = None,
) -> set[dt.date]:
    global _KNOWN_HOLIDAY_CACHE
    if _KNOWN_HOLIDAY_CACHE is None:
        dates = set(_CURATED_NSE_HOLIDAYS)
        if _BACKFILL_LOG_PATH.exists():
            for line in _BACKFILL_LOG_PATH.read_text().splitlines():
                if "NOT_FOUND" not in line or "holiday" not in line.lower():
                    continue
                matches = _HOLIDAY_DATE_RE.findall(line)
                if len(matches) >= 2:
                    dates.add(dt.date.fromisoformat(matches[1]))
        _KNOWN_HOLIDAY_CACHE = dates

    dates = set(_KNOWN_HOLIDAY_CACHE)
    if start is not None:
        start_dt = _to_date(start)
        dates = {day for day in dates if day >= start_dt}
    if end is not None:
        end_dt = _to_date(end)
        dates = {day for day in dates if day <= end_dt}
    return dates


def load_s4_baseline_metrics(summary_path: Path | None = None) -> dict[str, float]:
    path = summary_path or _EXEC_SUMMARY_PATH
    summary = json.loads(Path(path).read_text())
    s4 = summary["scenarios"]["S4_corrected_exec_aligned"]
    return {
        "sharpe": float(s4["sharpe"]),
        "win_rate": float(s4["win_rate"]) / 100.0,
        "avg_pnl": float(s4["avg_pnl"]),
        "total_pnl": float(s4["total_pnl"]),
        "max_drawdown": float(s4["max_drawdown"]),
        "worst_trade": abs(float(s4["worst_trade"])),
    }


def compute_short_call_pnl(
    entry_price: float,
    exit_price: float,
    lot_size: int,
    trade_date: dt.date | dt.datetime | str,
    moneyness: float,
    cost_model: IndiaOptionsCostModel | None = None,
) -> tuple[float, float, float]:
    model = cost_model or IndiaOptionsCostModel()
    gross = round((entry_price - exit_price) * lot_size, 2)
    costs = model.round_trip_cost(
        entry_premium=entry_price,
        exit_premium=exit_price,
        lot_size=lot_size,
        trade_date=_to_date(trade_date),
        moneyness=moneyness,
    )
    return gross, round(gross - costs.total, 2), round(costs.total, 2)


def fetch_contract_price(
    provider,
    *,
    strike: float,
    option_type: str,
    expiry_date: str,
    target_date: dt.date | dt.datetime | str,
    price_field: str,
) -> Optional[float]:
    target = _to_date(target_date)
    key = f"NSE_BHAV|NIFTY|{float(strike)}|{str(option_type).upper()}|{str(expiry_date)[:10]}"
    from_dt = (target - dt.timedelta(days=2)).isoformat()
    to_dt = (target + dt.timedelta(days=2)).isoformat()
    df = provider.get_expired_historical_candle_data(
        expired_instrument_key=key,
        interval="day",
        from_date=from_dt,
        to_date=to_dt,
    )
    if df is None or df.empty:
        return None
    for _, row in df.iterrows():
        row_date = _to_date(row["datetime"])
        if row_date == target:
            value = float(row.get(price_field, 0) or 0)
            return value if value > 0 else None
    return None


def find_next_contract_trading_day(
    provider,
    *,
    strike: float,
    option_type: str,
    expiry_date: str,
    from_date: dt.date | dt.datetime | str,
    max_lookahead: int = 5,
) -> dict[str, Any]:
    start = _to_date(from_date)
    for offset in range(max_lookahead):
        candidate = start + dt.timedelta(days=offset)
        if candidate.weekday() >= 5:
            continue
        open_price = fetch_contract_price(
            provider,
            strike=strike,
            option_type=option_type,
            expiry_date=expiry_date,
            target_date=candidate,
            price_field="open",
        )
        if open_price is None:
            continue
        close_price = fetch_contract_price(
            provider,
            strike=strike,
            option_type=option_type,
            expiry_date=expiry_date,
            target_date=candidate,
            price_field="close",
        )
        return {
            "date": candidate,
            "open": open_price,
            "close": close_price,
        }
    return {"date": None, "open": None, "close": None}


def resolve_historical_schedule(
    *,
    provider,
    signal_date: dt.date | dt.datetime | str,
    strike: float,
    option_type: str,
    expiry_date: str,
    max_lookahead: int = 5,
) -> dict[str, Any]:
    signal_dt = _to_date(signal_date)
    expiry_dt = _to_date(expiry_date)
    t1 = find_next_contract_trading_day(
        provider,
        strike=strike,
        option_type=option_type,
        expiry_date=expiry_dt.isoformat(),
        from_date=signal_dt + dt.timedelta(days=1),
        max_lookahead=max_lookahead,
    )
    t2 = {"date": None, "open": None, "close": None}
    if t1["date"] is not None:
        t2 = find_next_contract_trading_day(
            provider,
            strike=strike,
            option_type=option_type,
            expiry_date=expiry_dt.isoformat(),
            from_date=t1["date"] + dt.timedelta(days=1),
            max_lookahead=max_lookahead,
        )

    t2_spans_expiry = (t2["date"] is not None and t2["date"] >= expiry_dt)
    if t2["date"] is None and t1["date"] is not None:
        t2_spans_expiry = True

    exit_rule = "close_T1" if t2_spans_expiry else "open_T2"
    return {
        "t1_date": _iso_date(t1["date"]),
        "t2_date": _iso_date(t2["date"]),
        "t1_open": t1["open"],
        "t1_close": t1["close"],
        "t2_open": t2["open"],
        "exit_rule": exit_rule,
        "holiday_resolution_ambiguous": False,
        "exit_rule_source": "historical_contract_data",
    }


def resolve_projected_schedule(
    *,
    signal_date: dt.date | dt.datetime | str,
    expiry_date: str,
    holiday_dates: Optional[set[dt.date]] = None,
) -> dict[str, Any]:
    signal_dt = _to_date(signal_date)
    expiry_dt = _to_date(expiry_date)
    holidays = {
        _to_date(day) for day in (
            holiday_dates
            if holiday_dates is not None
            else load_known_nse_holiday_dates(signal_dt + dt.timedelta(days=1), expiry_dt)
        )
    }

    def next_trading_day(day: dt.date) -> dt.date:
        nxt = day + dt.timedelta(days=1)
        while nxt.weekday() >= 5 or nxt in holidays:
            nxt += dt.timedelta(days=1)
        return nxt

    t1 = next_trading_day(signal_dt)
    t2 = next_trading_day(t1)
    exit_rule = "close_T1" if t2 >= expiry_dt else "open_T2"
    if holiday_dates is not None or holidays:
        return {
            "t1_date": t1.isoformat(),
            "t2_date": t2.isoformat(),
            "exit_rule": exit_rule,
            "holiday_resolution_ambiguous": False,
            "exit_rule_source": "projected_calendar",
        }

    return {
        "t1_date": t1.isoformat(),
        "t2_date": t2.isoformat(),
        "exit_rule": exit_rule,
        "holiday_resolution_ambiguous": False,
        "exit_rule_source": "projected_weekdays",
    }


def select_daily_signal_from_snapshot(
    snapshot,
    *,
    signal_date: dt.date | dt.datetime | str,
    allowed_dte: tuple[int, ...] = (3, 4, 5),
) -> dict[str, Any]:
    if snapshot is None or snapshot.empty:
        raise ValueError("No bhavcopy option snapshot available for signal scan.")

    signal_dt = _to_date(signal_date)
    df = snapshot.copy()
    df["trade_date"] = df["trade_date"].map(_to_date)
    df["expiry_date"] = df["expiry_date"].map(lambda v: _to_date(v).isoformat())
    df = df.loc[
        (df["trade_date"] == signal_dt)
        & (df["option_type"].astype(str).str.upper() == "CE")
        & (df["close"].astype(float) > 0)
        & (df["volume"].astype(float) > 0)
        & (df["oi"].astype(float) > 0)
    ].copy()
    if df.empty:
        raise ValueError(f"No liquid CE rows found in the bhavcopy snapshot for {signal_dt.isoformat()}.")

    df["dte"] = df["expiry_date"].map(lambda x: (_to_date(x) - signal_dt).days)
    df = df.loc[df["dte"].isin(allowed_dte)].copy()
    if df.empty:
        raise ValueError(f"No CE candidates with DTE in {allowed_dte} for {signal_dt.isoformat()}.")

    candidates = []
    for expiry, expiry_df in df.groupby("expiry_date"):
        spot = float(expiry_df["spot_close"].iloc[0])
        if spot <= 0:
            continue
        atm_strikes = _select_atm_strikes(spot, expiry_df["strike_price"].astype(float).tolist())
        scoped = expiry_df.loc[expiry_df["strike_price"].astype(float).isin(atm_strikes)].copy()
        if scoped.empty:
            continue
        scoped["moneyness"] = scoped["strike_price"].astype(float) / spot
        candidates.extend(scoped.to_dict("records"))

    if not candidates:
        raise ValueError(f"No ATM CE candidates survived the daily snapshot scan for {signal_dt.isoformat()}.")

    best = min(
        candidates,
        key=lambda row: (
            abs(float(row["moneyness"]) - 1.0),
            int(row["dte"]),
            str(row["expiry_date"]),
            float(row["strike_price"]),
        ),
    )
    return {
        "signal_date": signal_dt.isoformat(),
        "strike": int(float(best["strike_price"])),
        "expiry": str(best["expiry_date"]),
        "option_type": "CE",
        "dte": int(best["dte"]),
        "model_close_price": float(best["close"]),
        "nifty_spot": float(best["spot_close"]),
    }


def reconcile_entry_model_price(provider, *, signal: dict[str, Any], entry_date: dt.date | dt.datetime | str) -> Optional[float]:
    return fetch_contract_price(
        provider,
        strike=float(signal["strike"]),
        option_type=str(signal["option_type"]),
        expiry_date=str(signal["expiry"]),
        target_date=entry_date,
        price_field="open",
    )


def reconcile_exit_model_price(
    provider,
    *,
    signal: dict[str, Any],
    exit_date: dt.date | dt.datetime | str,
    exit_rule: str,
) -> Optional[float]:
    field = "open" if str(exit_rule) == "open_T2" else "close"
    return fetch_contract_price(
        provider,
        strike=float(signal["strike"]),
        option_type=str(signal["option_type"]),
        expiry_date=str(signal["expiry"]),
        target_date=exit_date,
        price_field=field,
    )
