from __future__ import annotations

from dataclasses import asdict
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from paper_portfolio import OrderTicketDraft, PaperPortfolio


def _signal_to_default_intent(signal: str) -> str:
    sig = str(signal or "").upper()
    if "SELL" in sig:
        return "SELL_TO_OPEN"
    return "BUY_TO_OPEN"


def resolve_quote_snapshot(
    contract: Dict[str, Any],
    *,
    live_quote: Dict[str, Any] | None,
    snapshot_quote: Dict[str, Any] | None,
    fallback_price: float,
) -> Dict[str, Any]:
    _ = contract
    if live_quote and float(live_quote.get("current_price", 0.0) or 0.0) > 0:
        return {
            "current_price": float(live_quote["current_price"]),
            "quote_source": str(live_quote.get("quote_source") or "live_chain"),
            "quote_timestamp": str(live_quote.get("quote_timestamp") or ""),
            "is_stale": False,
        }
    if snapshot_quote and float(snapshot_quote.get("current_price", 0.0) or 0.0) > 0:
        return {
            "current_price": float(snapshot_quote["current_price"]),
            "quote_source": str(snapshot_quote.get("quote_source") or "canonical_snapshot"),
            "quote_timestamp": str(snapshot_quote.get("quote_timestamp") or ""),
            "is_stale": False,
        }
    return {
        "current_price": float(fallback_price),
        "quote_source": "last_entry",
        "quote_timestamp": "",
        "is_stale": True,
    }


def _leg_direction(intent: str) -> int:
    intent_up = str(intent or "").upper()
    return -1 if "SELL" in intent_up else 1


def _leg_intrinsic(spot: float, strike: float, option_type: str) -> float:
    opt_type = str(option_type or "").upper()
    if opt_type == "CE":
        return max(float(spot) - float(strike), 0.0)
    return max(float(strike) - float(spot), 0.0)


def _leg_quantity_units(leg: Mapping[str, Any]) -> int:
    return int(float(leg.get("lots", 0) or 0) * float(leg.get("lot_size", 0) or 0))


def _payoff_for_leg(leg: Mapping[str, Any], spot: float) -> float:
    qty_units = _leg_quantity_units(leg)
    intrinsic = _leg_intrinsic(float(spot), float(leg.get("strike") or 0.0), str(leg.get("option_type") or ""))
    premium = float(leg.get("entry_price") or 0.0)
    direction = _leg_direction(str(leg.get("intent") or "BUY_TO_OPEN"))
    if direction > 0:
        return (intrinsic - premium) * qty_units
    return (premium - intrinsic) * qty_units


def _strategy_label_same_expiry(legs: Sequence[Mapping[str, Any]]) -> str:
    if not legs:
        return "Empty Basket"

    normalized = [
        {
            "option_type": str(leg.get("option_type") or "").upper(),
            "intent": str(leg.get("intent") or "").upper(),
            "strike": float(leg.get("strike") or 0.0),
            "lots": int(float(leg.get("lots") or 0)),
        }
        for leg in legs
    ]

    if len(normalized) == 2:
        a, b = normalized
        if a["strike"] == b["strike"] and {a["option_type"], b["option_type"]} == {"CE", "PE"}:
            if all("BUY" in item["intent"] for item in normalized):
                return "Long Straddle"
            if all("SELL" in item["intent"] for item in normalized):
                return "Short Straddle"
        if a["strike"] != b["strike"] and {a["option_type"], b["option_type"]} == {"CE", "PE"}:
            if all("BUY" in item["intent"] for item in normalized):
                return "Long Strangle"
            if all("SELL" in item["intent"] for item in normalized):
                return "Short Strangle"
        if a["option_type"] == b["option_type"] and a["lots"] == b["lots"]:
            lower, upper = sorted(normalized, key=lambda item: item["strike"])
            if lower["option_type"] == "CE":
                if "BUY" in lower["intent"] and "SELL" in upper["intent"]:
                    return "Bull Call Spread"
                if "SELL" in lower["intent"] and "BUY" in upper["intent"]:
                    return "Bear Call Spread"
            if lower["option_type"] == "PE":
                if "SELL" in lower["intent"] and "BUY" in upper["intent"]:
                    return "Bull Put Spread"
                if "BUY" in lower["intent"] and "SELL" in upper["intent"]:
                    return "Bear Put Spread"

    return "Custom Same-Expiry Basket"


def _spot_range_for_basket(legs: Sequence[Mapping[str, Any]], spot_price: float) -> np.ndarray:
    strikes = [float(leg.get("strike") or 0.0) for leg in legs if float(leg.get("strike") or 0.0) > 0.0]
    base_spot = float(spot_price or 0.0)
    if base_spot <= 0.0 and strikes:
        base_spot = float(np.mean(strikes))
    if base_spot <= 0.0:
        base_spot = 100.0
    lo = min(base_spot * 0.85, min(strikes) * 0.9 if strikes else base_spot * 0.85)
    hi = max(base_spot * 1.15, max(strikes) * 1.1 if strikes else base_spot * 1.15)
    return np.linspace(lo, hi, 201)


def _breakevens_from_curve(spot_range: np.ndarray, pnl_values: np.ndarray) -> List[float]:
    breakevens: List[float] = []
    for idx in range(1, len(pnl_values)):
        prev_pnl = float(pnl_values[idx - 1])
        curr_pnl = float(pnl_values[idx])
        if prev_pnl == 0:
            breakevens.append(float(spot_range[idx - 1]))
        elif (prev_pnl < 0 <= curr_pnl) or (prev_pnl > 0 >= curr_pnl):
            x0 = float(spot_range[idx - 1])
            x1 = float(spot_range[idx])
            if curr_pnl == prev_pnl:
                breakevens.append(x0)
            else:
                be = x0 + (x1 - x0) * (-prev_pnl) / (curr_pnl - prev_pnl)
                breakevens.append(float(be))
    unique = []
    for value in breakevens:
        if not any(abs(value - seen) < 1e-6 for seen in unique):
            unique.append(value)
    return unique


def analyze_same_expiry_basket(
    basket_legs: Sequence[Mapping[str, Any]],
    *,
    spot_price: float | None = None,
) -> Dict[str, Any]:
    legs = list(basket_legs or [])
    if not legs:
        return {
            "expiry_mode": "same_expiry",
            "payoff_available": False,
            "strategy_label": "Empty Basket",
            "diagnostics": ["No basket legs selected."],
        }

    ref_spot = float(
        spot_price
        if spot_price is not None
        else next((float(leg.get("spot_price")) for leg in legs if leg.get("spot_price") is not None), 0.0)
    )
    spot_range = _spot_range_for_basket(legs, ref_spot)
    pnl_values = np.array([sum(_payoff_for_leg(leg, spot) for leg in legs) for spot in spot_range], dtype=float)
    cash_flows = [(-1 if _leg_direction(str(leg.get("intent") or "")) > 0 else 1) * float(leg.get("entry_price") or 0.0) * _leg_quantity_units(leg) for leg in legs]
    net_premium = float(sum(cash_flows))
    net_premium_type = "Credit" if net_premium > 0 else "Debit"
    max_profit = float(np.max(pnl_values))
    max_loss = float(np.min(pnl_values))
    net_call_exposure = sum(
        _leg_direction(str(leg.get("intent") or "")) * _leg_quantity_units(leg)
        for leg in legs
        if str(leg.get("option_type") or "").upper() == "CE"
    )
    if net_call_exposure > 0:
        max_profit = float("inf")
    elif net_call_exposure < 0:
        max_loss = float("-inf")
    breakevens = _breakevens_from_curve(spot_range, pnl_values)

    checkpoint_spots = [spot_range[0], ref_spot * 0.95 if ref_spot else spot_range[len(spot_range)//4], ref_spot or spot_range[len(spot_range)//2], ref_spot * 1.05 if ref_spot else spot_range[(3*len(spot_range))//4], spot_range[-1]]
    payoff_table_rows = []
    for spot in checkpoint_spots:
        pnl = float(sum(_payoff_for_leg(leg, float(spot)) for leg in legs))
        payoff_table_rows.append({"spot": round(float(spot), 2), "pnl": round(pnl, 2)})

    return {
        "expiry_mode": "same_expiry",
        "payoff_available": True,
        "strategy_label": _strategy_label_same_expiry(legs),
        "net_premium_total": round(abs(net_premium), 2),
        "net_premium_type": net_premium_type,
        "max_profit": round(max_profit, 2) if np.isfinite(max_profit) else float("inf"),
        "max_loss": round(max_loss, 2) if np.isfinite(max_loss) else float("-inf"),
        "breakevens": [round(value, 2) for value in breakevens],
        "payoff_curve": {
            "spot_range": [round(float(x), 2) for x in spot_range.tolist()],
            "pnl_values": [round(float(y), 2) for y in pnl_values.tolist()],
        },
        "payoff_table_rows": payoff_table_rows,
        "diagnostics": [],
        "spot_price": round(ref_spot, 2),
    }


def analyze_basket_workbench(
    basket_legs: Sequence[Mapping[str, Any]],
    *,
    spot_price: float | None = None,
) -> Dict[str, Any]:
    legs = list(basket_legs or [])
    expiries = {str(leg.get("expiry") or "").strip() for leg in legs if str(leg.get("expiry") or "").strip()}
    if len(expiries) <= 1:
        return analyze_same_expiry_basket(legs, spot_price=spot_price)
    cash_flows = [(-1 if _leg_direction(str(leg.get("intent") or "")) > 0 else 1) * float(leg.get("entry_price") or 0.0) * _leg_quantity_units(leg) for leg in legs]
    net_premium = float(sum(cash_flows))
    return {
        "expiry_mode": "mixed_expiry",
        "payoff_available": False,
        "strategy_label": "Advanced / Mixed Expiry",
        "net_premium_total": round(abs(net_premium), 2),
        "net_premium_type": "Credit" if net_premium > 0 else "Debit",
        "diagnostics": ["Mixed-expiry payoff and strategy recognition are disabled in v1."],
        "breakevens": [],
        "payoff_curve": {"spot_range": [], "pnl_values": []},
        "payoff_table_rows": [],
        "spot_price": round(float(spot_price or 0.0), 2),
    }


def sync_scan_selection_to_basket_legs(
    selected_rows: Sequence[Mapping[str, Any]],
    *,
    existing_legs: Sequence[Mapping[str, Any]] | None = None,
    muted_row_ids: Sequence[str] | None = None,
) -> List[Dict[str, Any]]:
    muted = set(muted_row_ids or [])
    by_row_id: Dict[str, Dict[str, Any]] = {
        str(leg.get("source_row_id") or ""): dict(leg)
        for leg in (existing_legs or [])
        if str(leg.get("source_row_id") or "")
    }

    for row in selected_rows or []:
        row_id = str(row.get("row_id") or "")
        if not row_id or row_id in muted:
            continue
        existing = by_row_id.get(row_id)
        if existing is not None:
            existing.update(
                {
                    "entry_price": float(row.get("market_price") or existing.get("entry_price") or 0.0),
                    "fair_value": float(row.get("fair_value") or existing.get("fair_value") or 0.0),
                    "signal": str(row.get("signal") or existing.get("signal") or ""),
                    "quote_source": str(row.get("quote_source") or existing.get("quote_source") or row.get("source_scan") or ""),
                    "quote_timestamp": str(row.get("quote_timestamp") or existing.get("quote_timestamp") or ""),
                }
            )
            if existing.get("basket_add_price") is None:
                existing["basket_add_price"] = float(existing.get("entry_price") or row.get("market_price") or 0.0)
            if existing.get("basket_add_fair_value") is None:
                existing["basket_add_fair_value"] = float(existing.get("fair_value") or row.get("fair_value") or 0.0)
            if not str(existing.get("basket_add_source_model") or "").strip():
                existing["basket_add_source_model"] = str(existing.get("source_model") or row.get("source_model") or "")
            if not str(existing.get("basket_add_quote_source") or "").strip():
                existing["basket_add_quote_source"] = str(existing.get("quote_source") or row.get("quote_source") or row.get("source_scan") or "")
            if not str(existing.get("basket_add_quote_timestamp") or "").strip():
                existing["basket_add_quote_timestamp"] = str(row.get("quote_timestamp") or existing.get("quote_timestamp") or "")
            continue
        by_row_id[row_id] = {
            "source_row_id": row_id,
            "underlying": str(row.get("underlying") or ""),
            "instrument_key": str(row.get("instrument_key") or ""),
            "expiry": str(row.get("expiry") or ""),
            "strike": float(row.get("strike") or 0.0),
            "option_type": str(row.get("option_type") or ""),
            "intent": str(row.get("default_intent") or "BUY_TO_OPEN"),
            "lots": 1,
            "lot_size": int(row.get("lot_size") or 1),
            "entry_price": float(row.get("market_price") or 0.0),
            "fair_value": float(row.get("fair_value") or 0.0),
            "signal": str(row.get("signal") or ""),
            "source_scan": str(row.get("source_scan") or ""),
            "source_model": str(row.get("source_model") or ""),
            "quote_source": str(row.get("quote_source") or row.get("source_scan") or ""),
            "quote_timestamp": str(row.get("quote_timestamp") or ""),
            "spot_price": float(row.get("spot_price") or 0.0),
            "omega_prediction_id": row.get("omega_prediction_id"),
            "basket_add_price": float(row.get("market_price") or 0.0),
            "basket_add_fair_value": float(row.get("fair_value") or 0.0),
            "basket_add_source_model": str(row.get("source_model") or ""),
            "basket_add_quote_source": str(row.get("quote_source") or row.get("source_scan") or ""),
            "basket_add_quote_timestamp": str(row.get("quote_timestamp") or ""),
        }
    return list(by_row_id.values())


def _base_scan_row(
    *,
    underlying: str,
    instrument_key: str,
    expiry: str,
    lot_size: int,
    source_scan: str,
    source_model: str,
    option_type: str,
    strike: float,
    market_price: float,
    fair_value: float,
    mispricing_pct: float,
    signal: str,
) -> Dict[str, Any]:
    return {
        "underlying": underlying,
        "instrument_key": instrument_key,
        "expiry": expiry,
        "lot_size": int(lot_size),
        "source_scan": source_scan,
        "source_model": source_model,
        "option_type": str(option_type).upper(),
        "strike": float(strike),
        "market_price": float(market_price),
        "fair_value": float(fair_value),
        "mispricing_pct": float(mispricing_pct),
        "signal": str(signal),
        "default_intent": _signal_to_default_intent(signal),
        "contract_label": f"{underlying} {float(strike):.0f} {str(option_type).upper()} {expiry}",
        "row_id": "|".join([source_model, source_scan, instrument_key, expiry, f"{float(strike):.2f}", str(option_type).upper()]),
    }


def normalize_nirv_scan_rows(
    scan_rows: Sequence[Tuple[str, float, Any]],
    *,
    underlying: str,
    instrument_key: str,
    expiry: str,
    lot_size: int,
    source_scan: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for option_type, strike, result in scan_rows or []:
        row = _base_scan_row(
            underlying=underlying,
            instrument_key=instrument_key,
            expiry=expiry,
            lot_size=lot_size,
            source_scan=source_scan,
            source_model="NIRV",
            option_type=option_type,
            strike=strike,
            market_price=float(getattr(result, "market_price", 0.0)),
            fair_value=float(getattr(result, "fair_value", 0.0)),
            mispricing_pct=float(getattr(result, "mispricing_pct", 0.0)),
            signal=str(getattr(result, "signal", "HOLD")),
        )
        row["confidence_level"] = float(getattr(result, "confidence_level", 0.0))
        row["physical_profit_prob"] = float(getattr(result, "physical_profit_prob", 0.0))
        rows.append(row)
    return rows


def normalize_omega_scan_rows(
    scan_rows: Sequence[Tuple[str, float, Any]],
    *,
    underlying: str,
    instrument_key: str,
    expiry: str,
    lot_size: int,
    source_scan: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for option_type, strike, result in scan_rows or []:
        row = _base_scan_row(
            underlying=underlying,
            instrument_key=instrument_key,
            expiry=expiry,
            lot_size=lot_size,
            source_scan=source_scan,
            source_model="OMEGA",
            option_type=option_type,
            strike=strike,
            market_price=float(getattr(result, "market_price", 0.0)),
            fair_value=float(getattr(result, "fair_value", 0.0)),
            mispricing_pct=float(getattr(result, "mispricing_pct", 0.0)),
            signal=str(getattr(result, "signal", "HOLD")),
        )
        row["confidence_level"] = float(getattr(result, "confidence_level", 0.0))
        row["physical_profit_prob"] = float(getattr(result, "physical_profit_prob", 0.0))
        row["nirv_fair_value"] = float(getattr(result, "nirv_fair_value", 0.0))
        row["omega_prediction_id"] = getattr(result, "prediction_id", None)
        rows.append(row)
    return rows


def normalize_omega2_scan_rows(
    scan_rows: Sequence[Tuple[str, float, Any]],
    *,
    underlying: str,
    instrument_key: str,
    expiry: str,
    lot_size: int,
    source_scan: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for option_type, strike, result in scan_rows or []:
        row = _base_scan_row(
            underlying=underlying,
            instrument_key=instrument_key,
            expiry=expiry,
            lot_size=lot_size,
            source_scan=source_scan,
            source_model="OMEGA2",
            option_type=option_type,
            strike=strike,
            market_price=float(getattr(result, "market_price", 0.0)),
            fair_value=float(getattr(result, "fair_value", 0.0)),
            mispricing_pct=float(getattr(result, "mispricing_pct", 0.0)),
            signal=str(getattr(result, "signal", "HOLD")),
        )
        row["action"] = str(getattr(result, "action", "HOLD / NO EDGE"))
        row["conviction_score"] = int(getattr(result, "conviction_score", 0) or 0)
        row["expected_edge_pct"] = float(getattr(result, "expected_edge_pct", 0.0))
        row["expected_edge_abs"] = float(getattr(result, "expected_edge_abs", 0.0))
        row["why"] = str(getattr(result, "why", ""))
        rows.append(row)
    return rows


def ensure_paper_trade_state() -> None:
    defaults = {
        "paper_trade_basket": [],
        "paper_trade_selected_contract": {},
        "paper_trade_ticket_draft": {},
        "paper_trade_last_submit": {},
        "paper_trade_quote_snapshot": {},
        "paper_trade_selected_rows": {},
        "paper_trade_basket_legs": [],
        "paper_trade_basket_analysis": {},
        "paper_trade_expiry_mode": "",
        "paper_trade_muted_row_ids": [],
        "paper_trade_workspace_loaded": False,
        "paper_trade_last_learning": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_basket_legs() -> List[Dict[str, Any]]:
    ensure_paper_trade_state()
    return [dict(leg) for leg in (st.session_state.get("paper_trade_basket_legs") or [])]


def _save_basket_legs(legs: Sequence[Mapping[str, Any]]) -> None:
    st.session_state["paper_trade_basket_legs"] = [dict(leg) for leg in (legs or [])]


def _save_basket_analysis(analysis: Mapping[str, Any]) -> None:
    st.session_state["paper_trade_basket_analysis"] = dict(analysis or {})
    st.session_state["paper_trade_expiry_mode"] = str((analysis or {}).get("expiry_mode") or "")


def _hydrate_workspace_state(portfolio: PaperPortfolio) -> None:
    ensure_paper_trade_state()
    if st.session_state.get("paper_trade_workspace_loaded"):
        return
    workspace = portfolio.get_workspace_state() if portfolio is not None else {}
    if workspace:
        st.session_state["paper_trade_basket_legs"] = [dict(leg) for leg in (workspace.get("basket_legs") or [])]
        st.session_state["paper_trade_basket_analysis"] = dict(workspace.get("basket_analysis") or {})
        st.session_state["paper_trade_expiry_mode"] = str(workspace.get("expiry_mode") or "")
    st.session_state["paper_trade_workspace_loaded"] = True


def _persist_workspace_state(portfolio: PaperPortfolio) -> None:
    if portfolio is None:
        return
    portfolio.set_workspace_state(
        {
            "basket_legs": get_basket_legs(),
            "basket_analysis": dict(st.session_state.get("paper_trade_basket_analysis") or {}),
            "expiry_mode": str(st.session_state.get("paper_trade_expiry_mode") or ""),
        }
    )


def _apply_pending_learning_if_available(portfolio: PaperPortfolio) -> Dict[str, Any]:
    omega_model = st.session_state.get("omega_model")
    if portfolio is None or omega_model is None:
        return {"applied_count": 0, "errors": []}
    result = portfolio.apply_pending_learning(omega_model)
    st.session_state["paper_trade_last_learning"] = result
    return result


def get_staged_drafts() -> List[OrderTicketDraft]:
    ensure_paper_trade_state()
    staged: List[OrderTicketDraft] = []
    for payload in st.session_state.get("paper_trade_basket", []) or []:
        try:
            staged.append(OrderTicketDraft(**payload))
        except Exception:
            continue
    return staged


def _save_staged_drafts(drafts: Sequence[OrderTicketDraft]) -> None:
    st.session_state["paper_trade_basket"] = [asdict(draft) for draft in drafts]


def stage_draft(draft: OrderTicketDraft) -> None:
    drafts = get_staged_drafts()
    drafts.append(draft)
    _save_staged_drafts(drafts)


def remove_staged_draft(order_id: str) -> None:
    drafts = [draft for draft in get_staged_drafts() if draft.order_id != order_id]
    _save_staged_drafts(drafts)


def clear_staged_drafts() -> None:
    st.session_state["paper_trade_basket"] = []


def build_scan_selection_dataframe(scan_rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for row in scan_rows or []:
        rows.append(
            {
                "row_id": row.get("row_id"),
                "Select": False,
                "Contract": row.get("contract_label"),
                "Signal": row.get("signal"),
                "Fair Value": row.get("fair_value"),
                "Market": row.get("market_price"),
                "Mispricing %": row.get("mispricing_pct"),
                "Expected Edge %": row.get("expected_edge_pct"),
                "Confidence": row.get("confidence_level"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Expected Edge %"] = df["Expected Edge %"].fillna(0.0)
        df["Confidence"] = df["Confidence"].fillna(0.0)
        df = df.set_index("row_id", drop=True)
    return df


def select_scan_rows(scan_rows: Sequence[Dict[str, Any]], scan_key: str) -> List[Dict[str, Any]]:
    ensure_paper_trade_state()
    df = build_scan_selection_dataframe(scan_rows)
    if df.empty:
        st.info("No actionable contracts available for order entry.")
        return []

    editor_df = st.data_editor(
        df,
        hide_index=True,
        use_container_width=True,
        disabled=["Contract", "Signal", "Fair Value", "Market", "Mispricing %", "Expected Edge %", "Confidence"],
        column_config={
            "Fair Value": st.column_config.NumberColumn(format="₹%.2f"),
            "Market": st.column_config.NumberColumn(format="₹%.2f"),
            "Mispricing %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Expected Edge %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Confidence": st.column_config.NumberColumn(format="%.0f%%"),
        },
        key=f"{scan_key}_broker_table",
    )

    selected_ids = editor_df.index[editor_df["Select"] == True].tolist() if "Select" in editor_df else []
    selected_rows = [row for row in scan_rows if row.get("row_id") in selected_ids]
    st.session_state["paper_trade_selected_rows"][scan_key] = selected_ids
    return selected_rows


def select_scan_row(scan_rows: Sequence[Dict[str, Any]], scan_key: str) -> Dict[str, Any] | None:
    selected_rows = select_scan_rows(scan_rows, scan_key)
    return selected_rows[-1] if selected_rows else None


def build_ticket_draft_from_row(
    row: Mapping[str, Any],
    *,
    intent: str,
    lots: int,
    quote_snapshot: Mapping[str, Any] | None = None,
) -> OrderTicketDraft:
    quote = dict(quote_snapshot or {})
    current_price = float(quote.get("current_price", row.get("market_price", 0.0)) or 0.0)
    return OrderTicketDraft(
        underlying=str(row.get("underlying") or ""),
        instrument_key=str(row.get("instrument_key") or ""),
        expiry=str(row.get("expiry") or ""),
        strike=float(row.get("strike") or 0.0),
        option_type=str(row.get("option_type") or ""),
        intent=str(intent or row.get("default_intent") or "BUY_TO_OPEN"),
        lots=int(lots),
        lot_size=int(row.get("lot_size") or 1),
        entry_price=current_price,
        fair_value_current=row.get("fair_value"),
        fair_value_entry=row.get("fair_value"),
        source_scan=str(row.get("source_scan") or ""),
        source_model=str(row.get("source_model") or ""),
        signal=str(row.get("signal") or ""),
        quote_source=str(quote.get("quote_source") or row.get("source_scan") or "scan_table"),
        quote_timestamp=str(quote.get("quote_timestamp") or ""),
        spot_price=row.get("spot_price"),
        expected_edge_pct=row.get("expected_edge_pct"),
        expected_edge_abs=row.get("expected_edge_abs"),
        nirv_fair_value=row.get("nirv_fair_value"),
        basket_add_price=current_price,
        basket_add_fair_value=row.get("fair_value"),
        basket_add_source_model=str(row.get("source_model") or ""),
        basket_add_quote_source=str(quote.get("quote_source") or row.get("quote_source") or row.get("source_scan") or ""),
        basket_add_quote_timestamp=str(quote.get("quote_timestamp") or row.get("quote_timestamp") or ""),
        omega_prediction_id=row.get("omega_prediction_id"),
    )


def _build_draft_from_leg(leg: Mapping[str, Any], *, strategy_label: str = "") -> OrderTicketDraft:
    return OrderTicketDraft(
        underlying=str(leg.get("underlying") or ""),
        instrument_key=str(leg.get("instrument_key") or ""),
        expiry=str(leg.get("expiry") or ""),
        strike=float(leg.get("strike") or 0.0),
        option_type=str(leg.get("option_type") or ""),
        intent=str(leg.get("intent") or "BUY_TO_OPEN"),
        lots=int(float(leg.get("lots") or 0)),
        lot_size=int(float(leg.get("lot_size") or 1)),
        entry_price=float(leg.get("entry_price") or 0.0),
        fair_value_current=leg.get("fair_value"),
        fair_value_entry=leg.get("fair_value"),
        source_scan=str(leg.get("source_scan") or ""),
        source_model=str(leg.get("source_model") or ""),
        signal=str(leg.get("signal") or ""),
        quote_source=str(leg.get("quote_source") or "scan_table"),
        quote_timestamp=str(leg.get("quote_timestamp") or ""),
        spot_price=float(leg.get("spot_price") or 0.0),
        basket_add_price=leg.get("basket_add_price"),
        basket_add_fair_value=leg.get("basket_add_fair_value"),
        basket_add_source_model=str(leg.get("basket_add_source_model") or leg.get("source_model") or ""),
        basket_add_quote_source=str(leg.get("basket_add_quote_source") or leg.get("quote_source") or ""),
        basket_add_quote_timestamp=str(leg.get("basket_add_quote_timestamp") or leg.get("quote_timestamp") or ""),
        strategy_label=str(strategy_label or leg.get("strategy_label") or ""),
        omega_prediction_id=leg.get("omega_prediction_id"),
    )


def _newly_checked_row_ids(scan_key: str, selected_rows: Sequence[Mapping[str, Any]]) -> List[str]:
    current_ids = {str(row.get("row_id") or "") for row in (selected_rows or []) if str(row.get("row_id") or "")}
    previous_ids = set(st.session_state.get("paper_trade_selected_rows", {}).get(f"{scan_key}_previous", []) or [])
    st.session_state["paper_trade_selected_rows"][f"{scan_key}_previous"] = list(current_ids)
    return list(current_ids - previous_ids)


def _render_selection_header(selected_rows: Sequence[Mapping[str, Any]]) -> None:
    if not selected_rows:
        st.markdown("#### Basket Workbench")
        st.info("Check one or more contracts in the scan table to build a basket.")
        return
    ce_count = sum(1 for row in selected_rows if str(row.get("option_type") or "").upper() == "CE")
    pe_count = len(selected_rows) - ce_count
    expiries = {str(row.get("expiry") or "").strip() for row in selected_rows if str(row.get("expiry") or "").strip()}
    same_expiry = len(expiries) <= 1
    same_text = "Yes" if same_expiry else "No"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected", len(selected_rows))
    c2.metric("CE", ce_count)
    c3.metric("PE", pe_count)
    c4.metric("Same Expiry", same_text)


def render_basket_legs_grid(
    basket_legs: Sequence[Mapping[str, Any]],
    portfolio: PaperPortfolio,
    *,
    panel_key: str,
) -> List[Dict[str, Any]]:
    legs = [dict(leg) for leg in (basket_legs or [])]
    st.markdown("#### Basket Legs")
    if not legs:
        st.info("No basket legs yet.")
        return []

    rows = []
    for leg in legs:
        preview = portfolio.preview_order(_build_draft_from_leg(leg))
        rows.append(
            {
                "source_row_id": leg.get("source_row_id"),
                "Side": "Buy" if _leg_direction(str(leg.get("intent") or "")) > 0 else "Sell",
                "Type": str(leg.get("option_type") or "").upper(),
                "Strike": float(leg.get("strike") or 0.0),
                "Expiry": str(leg.get("expiry") or ""),
                "Lots": int(float(leg.get("lots") or 0)),
                "Qty": _leg_quantity_units(leg),
                "Entry": float(leg.get("entry_price") or 0.0),
                "Fair Value": float(leg.get("fair_value") or 0.0),
                "Cash / Margin": float(preview["required_cash"] or preview["blocked_margin"]),
                "Remove": False,
            }
        )

    grid_df = pd.DataFrame(rows).set_index("source_row_id", drop=True)
    edited = st.data_editor(
        grid_df,
        hide_index=True,
        use_container_width=True,
        key=f"{panel_key}_basket_grid",
        column_config={
            "Side": st.column_config.SelectboxColumn(options=["Buy", "Sell"]),
            "Lots": st.column_config.NumberColumn(min_value=1, step=1, format="%d"),
            "Strike": st.column_config.NumberColumn(format="₹%.0f"),
            "Entry": st.column_config.NumberColumn(format="₹%.2f"),
            "Fair Value": st.column_config.NumberColumn(format="₹%.2f"),
            "Cash / Margin": st.column_config.NumberColumn(format="₹%.0f"),
        },
        disabled=["Type", "Strike", "Expiry", "Qty", "Entry", "Fair Value", "Cash / Margin"],
    )

    muted = set(st.session_state.get("paper_trade_muted_row_ids", []) or [])
    updated_legs: List[Dict[str, Any]] = []
    for row_id, row in edited.iterrows():
        source = next((leg for leg in legs if str(leg.get("source_row_id") or "") == str(row_id)), None)
        if source is None:
            continue
        if bool(row.get("Remove")):
            muted.add(str(row_id))
            continue
        new_leg = dict(source)
        new_leg["intent"] = "BUY_TO_OPEN" if str(row.get("Side") or "Buy").lower() == "buy" else "SELL_TO_OPEN"
        new_leg["lots"] = max(int(float(row.get("Lots") or 1)), 1)
        updated_legs.append(new_leg)

    st.session_state["paper_trade_muted_row_ids"] = list(muted)
    _save_basket_legs(updated_legs)
    return updated_legs


def build_basket_payoff_figure(analysis: Mapping[str, Any]) -> go.Figure:
    curve = analysis.get("payoff_curve") or {}
    spot_range = curve.get("spot_range") or []
    pnl_values = curve.get("pnl_values") or []
    if not spot_range or not pnl_values:
        return go.Figure()

    pnl_arr = np.array(pnl_values, dtype=float)
    x_arr = np.array(spot_range, dtype=float)
    profit_fill = np.where(pnl_arr > 0, pnl_arr, 0.0)
    loss_fill = np.where(pnl_arr < 0, pnl_arr, 0.0)
    positive_line = np.where(pnl_arr >= 0, pnl_arr, np.nan)
    negative_line = np.where(pnl_arr <= 0, pnl_arr, np.nan)
    zero_floor_line = np.where(np.isclose(pnl_arr, 0.0), 0.0, np.nan)
    min_pnl = float(np.nanmin(pnl_arr)) if len(pnl_arr) else 0.0
    max_pnl = float(np.nanmax(pnl_arr)) if len(pnl_arr) else 0.0
    span = max(abs(max_pnl), abs(min_pnl), 1.0)
    if min_pnl >= 0:
        y_min = -max(span * 0.12, 1.0)
    else:
        y_min = min_pnl - max(span * 0.08, 1.0)
    if max_pnl <= 0:
        y_max = max(span * 0.12, 1.0)
    else:
        y_max = max_pnl + max(span * 0.08, 1.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_arr.tolist(),
            y=profit_fill.tolist(),
            fill="tozeroy",
            fillcolor="rgba(64, 187, 128, 0.18)",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="Profit Fill",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_arr.tolist(),
            y=loss_fill.tolist(),
            fill="tozeroy",
            fillcolor="rgba(224, 99, 99, 0.14)",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="Loss Fill",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_arr.tolist(),
            y=positive_line.tolist(),
            mode="lines",
            line=dict(color="#52b788", width=3),
            name="Profit Zone",
            hovertemplate="Spot: ₹%{x:.2f}<br>P&L: ₹%{y:+,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_arr.tolist(),
            y=negative_line.tolist(),
            mode="lines",
            line=dict(color="#d77a7a", width=3),
            name="Loss Zone",
            hovertemplate="Spot: ₹%{x:.2f}<br>P&L: ₹%{y:+,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_arr.tolist(),
            y=zero_floor_line.tolist(),
            mode="lines",
            line=dict(color="#d94f4f", width=4),
            name="Loss Floor",
            hovertemplate="Spot: ₹%{x:.2f}<br>P&L Floor: ₹%{y:+,.0f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="rgba(60,60,60,0.6)", line_width=1.5)
    spot_price = analysis.get("spot_price")
    if spot_price:
        fig.add_vline(x=float(spot_price), line_dash="dash", line_color="#5b8def", line_width=1.6)
        ymax = float(np.nanmax(pnl_arr)) if len(pnl_arr) else 0.0
        fig.add_annotation(
            x=float(spot_price),
            y=ymax,
            yshift=16,
            text=f"Spot {float(spot_price):.2f}",
            showarrow=False,
            bgcolor="#5b8def",
            bordercolor="#5b8def",
            font=dict(color="white", size=12),
            borderpad=4,
        )
    for be in analysis.get("breakevens", []) or []:
        fig.add_vline(x=float(be), line_dash="dot", line_color="rgba(120,120,120,0.45)", line_width=1.2)
        fig.add_annotation(
            x=float(be),
            y=0,
            yshift=-18,
            text=f"BE {float(be):.2f}",
            showarrow=False,
            bgcolor="white",
            bordercolor="rgba(0,0,0,0.12)",
            font=dict(color="#444", size=11),
            borderpad=3,
        )
    fig.update_layout(
        title=f"{analysis.get('strategy_label', 'Basket')} Payoff At Expiry",
        xaxis_title="Spot At Expiry (₹)",
        yaxis_title="P&L (₹)",
        height=520,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=36, r=24, t=68, b=36),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(120,120,120,0.12)",
            zeroline=False,
            tickformat=",.0f",
            range=[float(np.nanmin(x_arr)), float(np.nanmax(x_arr))],
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(120,120,120,0.12)",
            zeroline=False,
            tickprefix="₹",
            range=[y_min, y_max],
        ),
    )
    return fig


def build_basket_risk_zoom_figure(analysis: Mapping[str, Any]) -> go.Figure | None:
    curve = analysis.get("payoff_curve") or {}
    spot_range = curve.get("spot_range") or []
    pnl_values = curve.get("pnl_values") or []
    if not spot_range or not pnl_values:
        return None

    pnl_arr = np.array(pnl_values, dtype=float)
    x_arr = np.array(spot_range, dtype=float)
    min_pnl = float(np.nanmin(pnl_arr)) if len(pnl_arr) else 0.0
    max_pnl = float(np.nanmax(pnl_arr)) if len(pnl_arr) else 0.0
    if min_pnl >= 0:
        return None
    if max_pnl <= abs(min_pnl) * 6:
        return None

    breakevens = [float(value) for value in (analysis.get("breakevens") or [])]
    if breakevens:
        x_min = min(breakevens) - max((max(breakevens) - min(breakevens)) * 0.25, 100.0)
        x_max = max(breakevens) + max((max(breakevens) - min(breakevens)) * 0.25, 100.0)
    else:
        spot = float(analysis.get("spot_price") or np.mean(x_arr))
        x_min = spot * 0.9
        x_max = spot * 1.1

    y_min = min_pnl * 1.25
    y_max = max(abs(min_pnl) * 0.35, 500.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_arr.tolist(),
            y=pnl_arr.tolist(),
            mode="lines",
            line=dict(color="#d94f4f", width=3),
            hovertemplate="Spot: ₹%{x:.2f}<br>P&L: ₹%{y:+,.0f}<extra></extra>",
            name="Risk Zoom",
        )
    )
    fig.add_hline(y=0, line_color="rgba(60,60,60,0.55)", line_width=1.2)
    for be in breakevens:
        fig.add_vline(x=be, line_dash="dot", line_color="rgba(120,120,120,0.45)", line_width=1.0)
    fig.update_layout(
        title="Risk Zoom",
        height=240,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=36, r=24, t=42, b=24),
        showlegend=False,
        xaxis=dict(range=[x_min, x_max], showgrid=True, gridcolor="rgba(120,120,120,0.10)", tickformat=",.0f"),
        yaxis=dict(range=[y_min, y_max], showgrid=True, gridcolor="rgba(120,120,120,0.10)", tickprefix="₹"),
    )
    return fig


def render_basket_payoff_chart(analysis: Mapping[str, Any], *, panel_key: str) -> None:
    if not analysis.get("payoff_available"):
        st.info("Full payoff analysis is available for same-expiry baskets only in v1.")
        return
    fig = build_basket_payoff_figure(analysis)
    if not fig.data:
        st.info("No payoff curve available.")
        return
    left_spacer, chart_col, right_spacer = st.columns([1.1, 6.8, 1.1])
    with chart_col:
        st.plotly_chart(fig, use_container_width=True, key=f"{panel_key}_payoff_chart")
        zoom_fig = build_basket_risk_zoom_figure(analysis)
        if zoom_fig is not None:
            st.plotly_chart(zoom_fig, use_container_width=True, key=f"{panel_key}_risk_zoom_chart")


def render_basket_payoff_table(analysis: Mapping[str, Any]) -> None:
    rows = analysis.get("payoff_table_rows") or []
    if not rows:
        return
    st.markdown("#### Payoff Table")
    df = pd.DataFrame(rows)
    st.dataframe(
        df.rename(columns={"spot": "Spot", "pnl": "P&L"}),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Spot": st.column_config.NumberColumn(format="₹%.2f"),
            "P&L": st.column_config.NumberColumn(format="₹%+.2f"),
        },
    )


def group_open_positions_by_basket(open_positions: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for pos in open_positions or []:
        basket_id = str(pos.get("basket_id") or "").strip() or f"single::{pos.get('position_id')}"
        strategy_label = str(pos.get("strategy_label") or "").strip() or "Custom Basket"
        bucket = grouped.setdefault(
            basket_id,
            {
                "basket_id": basket_id,
                "strategy_label": strategy_label,
                "positions": [],
                "legs_count": 0,
                "unrealized_pnl": 0.0,
                "realized_pnl_to_date": 0.0,
                "current_model_gap": 0.0,
                "blocked_margin": 0.0,
                "reference_spot": None,
                "source_models": set(),
                "source_scans": set(),
                "quote_sources": set(),
                "quote_timestamps": [],
            },
        )
        bucket["positions"].append(dict(pos))
        bucket["legs_count"] += 1
        bucket["unrealized_pnl"] += float(pos.get("unrealized_pnl") or 0.0)
        bucket["realized_pnl_to_date"] += float(pos.get("realized_pnl_to_date") or 0.0)
        bucket["current_model_gap"] += float(pos.get("current_model_gap") or 0.0)
        bucket["blocked_margin"] += float(pos.get("blocked_margin") or 0.0)
        if pos.get("spot_reference") is not None and bucket["reference_spot"] is None:
            bucket["reference_spot"] = float(pos.get("spot_reference"))
        if pos.get("source_model"):
            bucket["source_models"].add(str(pos.get("source_model")))
        if pos.get("source_scan"):
            bucket["source_scans"].add(str(pos.get("source_scan")))
        if pos.get("quote_source"):
            bucket["quote_sources"].add(str(pos.get("quote_source")))
        if pos.get("quote_timestamp"):
            bucket["quote_timestamps"].append(str(pos.get("quote_timestamp")))

    out = []
    for bucket in grouped.values():
        if bucket["reference_spot"] is None:
            strikes = [float(pos.get("strike") or 0.0) for pos in bucket["positions"] if float(pos.get("strike") or 0.0) > 0.0]
            bucket["reference_spot"] = float(np.mean(strikes)) if strikes else 0.0
        bucket["unrealized_pnl"] = round(bucket["unrealized_pnl"], 2)
        bucket["realized_pnl_to_date"] = round(bucket["realized_pnl_to_date"], 2)
        bucket["current_model_gap"] = round(bucket["current_model_gap"], 2)
        bucket["blocked_margin"] = round(bucket["blocked_margin"], 2)
        bucket["source_models"] = sorted(bucket["source_models"])
        bucket["source_scans"] = sorted(bucket["source_scans"])
        bucket["quote_sources"] = sorted(bucket["quote_sources"])
        bucket["latest_quote_timestamp"] = max(bucket["quote_timestamps"]) if bucket["quote_timestamps"] else ""
        out.append(bucket)
    out.sort(key=lambda item: item["latest_quote_timestamp"], reverse=True)
    return out


def _format_strike(strike: Any) -> str:
    try:
        value = float(strike)
    except (TypeError, ValueError):
        return str(strike or "").strip()
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:g}"


def build_open_positions_summary_stats(open_positions: Sequence[Mapping[str, Any]]) -> Dict[str, float | int]:
    positions = list(open_positions or [])
    basket_ids = {
        str(pos.get("basket_id") or "").strip() or f"single::{pos.get('position_id')}"
        for pos in positions
    }
    unrealized_pnl = round(sum(float(pos.get("unrealized_pnl") or 0.0) for pos in positions), 2)
    realized_pnl = round(sum(float(pos.get("realized_pnl_to_date") or 0.0) for pos in positions), 2)
    return {
        "positions_count": len(positions),
        "baskets_count": len(basket_ids),
        "unrealized_pnl": unrealized_pnl,
        "realized_pnl": realized_pnl,
        "total_pnl": round(unrealized_pnl + realized_pnl, 2),
    }


def build_open_positions_display_rows(open_positions: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for pos in open_positions or []:
        underlying = str(pos.get("underlying") or "").strip()
        strike_label = _format_strike(pos.get("strike"))
        option_type = str(pos.get("option_type") or "").strip().upper()
        instrument_label = " ".join(part for part in [underlying, strike_label, option_type] if part)

        unrealized = float(pos.get("unrealized_pnl") or 0.0)
        realized = float(pos.get("realized_pnl_to_date") or 0.0)
        rows.append(
            {
                "position_id": str(pos.get("position_id") or ""),
                "instrument_label": instrument_label,
                "basket_label": str(pos.get("basket_id") or ""),
                "strategy_label": str(pos.get("strategy_label") or ""),
                "side": str(pos.get("side") or ""),
                "open_lots": int(pos.get("open_lots") or 0),
                "expiry": str(pos.get("expiry") or ""),
                "entry_price": float(pos.get("entry_price") or 0.0),
                "current_price": float(pos.get("current_price") or 0.0),
                "unrealized_pnl": unrealized,
                "realized_pnl_to_date": realized,
                "total_pnl": unrealized + realized,
                "quote_source": str(pos.get("quote_source") or ""),
                "quote_timestamp": str(pos.get("quote_timestamp") or ""),
            }
        )
    return rows


def _classify_quote_status(position: Mapping[str, Any]) -> str:
    if bool(position.get("is_stale")):
        return "stale"
    ts = str(position.get("quote_timestamp") or "").strip()
    if not ts:
        return "stale"
    source = str(position.get("quote_source") or "").strip()
    if source == "live_chain":
        return "live"
    if source == "canonical_snapshot":
        return "snapshot"
    return "stale"


def build_quote_freshness_summary(open_positions: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    live_count = 0
    snapshot_count = 0
    stale_count = 0
    for pos in open_positions or []:
        status = _classify_quote_status(pos)
        if status == "live":
            live_count += 1
        elif status == "snapshot":
            snapshot_count += 1
        else:
            stale_count += 1

    if live_count and not snapshot_count and not stale_count:
        badge = "LIVE"
    elif snapshot_count and not live_count and not stale_count:
        badge = "SNAPSHOT"
    elif stale_count and not live_count and not snapshot_count:
        badge = "STALE"
    elif not live_count and not snapshot_count and not stale_count:
        badge = "EMPTY"
    else:
        badge = "MIXED"

    return {
        "live_count": live_count,
        "snapshot_count": snapshot_count,
        "stale_count": stale_count,
        "badge": badge,
    }


def build_position_snapshot_display(position: Mapping[str, Any]) -> Dict[str, Any]:
    added_price = position.get("basket_add_price")
    added_model = position.get("basket_add_fair_value")
    added_source_model = str(position.get("basket_add_source_model") or "").strip()
    added_quote_source = str(position.get("basket_add_quote_source") or "").strip()
    added_quote_timestamp = str(position.get("basket_add_quote_timestamp") or "").strip()

    added_is_backfilled = added_price in (None, "") or added_model in (None, "")
    if added_is_backfilled:
        added_price = position.get("entry_price")
        added_model = position.get("fair_value_entry")
        added_source_model = added_source_model or str(position.get("source_model") or "N/A")
        added_quote_source = "Backfilled from buy snapshot"
        added_quote_timestamp = ""

    executed_quote_source = str(position.get("last_quote_source") or "N/A").strip()
    executed_quote_timestamp = str(position.get("last_quote_timestamp") or position.get("opened_at") or "").strip()

    return {
        "added_price": added_price,
        "added_model": added_model,
        "added_source_model": added_source_model or "N/A",
        "added_quote_source": added_quote_source or "N/A",
        "added_quote_timestamp": added_quote_timestamp,
        "added_is_backfilled": added_is_backfilled,
        "added_note": "Backfilled from buy snapshot" if added_is_backfilled else "",
        "buy_price": position.get("entry_price"),
        "buy_model": position.get("fair_value_entry"),
        "current_model": position.get("fair_value_current"),
        "buy_source_model": str(position.get("source_model") or "N/A"),
        "buy_quote_source": executed_quote_source,
        "buy_quote_timestamp": executed_quote_timestamp,
    }


def should_auto_refresh_positions_view(
    *,
    market_is_open: bool,
    auto_refresh_enabled: bool,
    interval_sec: float,
    last_refresh_ts: float | None,
    now_ts: float,
    has_open_positions: bool,
) -> bool:
    if not market_is_open:
        return False
    if not auto_refresh_enabled:
        return False
    if not has_open_positions:
        return False

    if last_refresh_ts is None:
        return False
    try:
        elapsed = float(now_ts) - float(last_refresh_ts)
    except (TypeError, ValueError):
        return False
    return elapsed >= float(interval_sec or 0.0)


def render_positions_refresh_controls(
    *,
    panel_key: str,
    market_is_open: bool,
    freshness_summary: Mapping[str, Any] | None = None,
    now_ts: float | None = None,
    default_interval_sec: int = 5,
    default_auto_refresh_enabled: bool = True,
) -> Dict[str, Any]:
    """
    Panel-scoped refresh controls for the open-positions view.

    This is intentionally minimal so Task 5 can wire it into the layout without
    forcing additional design decisions here.
    """

    auto_key = f"{panel_key}_positions_auto_refresh"
    interval_key = f"{panel_key}_positions_refresh_interval"
    last_key = f"{panel_key}_positions_last_refresh_ts"
    refresh_btn_key = f"{panel_key}_positions_refresh_btn"

    ts_now = float(time.time() if now_ts is None else now_ts)
    if auto_key not in st.session_state:
        st.session_state[auto_key] = bool(default_auto_refresh_enabled)
    if interval_key not in st.session_state:
        st.session_state[interval_key] = int(default_interval_sec)
    if last_key not in st.session_state:
        st.session_state[last_key] = None

    c1, c2, c3 = st.columns([1.6, 1.2, 1.2])
    with c1:
        if st.button("Refresh Live Prices", key=refresh_btn_key, use_container_width=True):
            # Update before rerun so downstream views can compute freshness/elapsed time.
            st.session_state[last_key] = ts_now
            st.rerun()
    with c2:
        st.toggle("Auto-refresh", key=auto_key)
    with c3:
        st.number_input(
            "Interval (sec)",
            min_value=1,
            max_value=600,
            step=1,
            key=interval_key,
        )

    summary = dict(freshness_summary or {})
    badge = str(summary.get("badge") or "N/A")
    live_count = int(summary.get("live_count") or 0)
    snapshot_count = int(summary.get("snapshot_count") or 0)
    stale_count = int(summary.get("stale_count") or 0)

    last_ts = st.session_state.get(last_key)
    if last_ts is None:
        last_label = "Last refresh: never"
    else:
        try:
            age_sec = max(0.0, ts_now - float(last_ts))
            last_label = f"Last refresh: {age_sec:.0f}s ago"
        except (TypeError, ValueError):
            last_label = "Last refresh: unknown"

    market_label = "OPEN" if market_is_open else "CLOSED"
    st.caption(
        f"Market: {market_label} | Quotes: {badge} (live {live_count}, snapshot {snapshot_count}, stale {stale_count}) | {last_label}"
    )

    return {
        "auto_refresh_enabled": bool(st.session_state.get(auto_key)),
        "interval_sec": int(st.session_state.get(interval_key) or default_interval_sec),
        "last_refresh_ts": st.session_state.get(last_key),
        "keys": {"auto_key": auto_key, "interval_key": interval_key, "last_key": last_key},
    }


def build_portfolio_basket_analysis(
    basket_group: Mapping[str, Any],
    quote_map: Mapping[str, Any],
) -> Dict[str, Any]:
    _ = quote_map
    positions = list(basket_group.get("positions") or [])
    reference_spot = basket_group.get("reference_spot")
    legs: List[Dict[str, Any]] = []
    for pos in positions:
        legs.append(
            {
                "source_row_id": str(pos.get("position_id") or ""),
                "underlying": str(pos.get("underlying") or ""),
                "instrument_key": str(pos.get("instrument_key") or ""),
                "expiry": str(pos.get("expiry") or ""),
                "strike": float(pos.get("strike") or 0.0),
                "option_type": str(pos.get("option_type") or ""),
                "intent": "BUY_TO_OPEN" if str(pos.get("side") or "").upper() == "LONG" else "SELL_TO_OPEN",
                "lots": int(pos.get("open_lots") or 0),
                "lot_size": int(pos.get("lot_size") or 1),
                "entry_price": float(pos.get("entry_price") or 0.0),
                "fair_value": float(pos.get("fair_value_current") or pos.get("entry_price") or 0.0),
                "signal": str(pos.get("signal") or ""),
                "source_scan": str(pos.get("source_scan") or ""),
                "source_model": str(pos.get("source_model") or ""),
                "spot_price": float(pos.get("spot_reference") or reference_spot or 0.0),
                "omega_prediction_id": pos.get("omega_prediction_id"),
            }
        )
    analysis = analyze_basket_workbench(legs, spot_price=float(reference_spot or 0.0))
    if basket_group.get("strategy_label"):
        analysis["strategy_label"] = str(basket_group.get("strategy_label"))
    return analysis


def build_strategy_overview_items(analysis: Mapping[str, Any]) -> List[Dict[str, str]]:
    if not analysis:
        return []
    strategy_label = str(analysis.get("strategy_label") or "Custom")
    mode = "Same Expiry" if str(analysis.get("expiry_mode") or "") == "same_expiry" else "Mixed Expiry"
    net_label = f"Net {analysis.get('net_premium_type', 'Premium')}"
    net_value = f"₹{float(analysis.get('net_premium_total') or 0.0):,.0f}"
    max_profit = analysis.get("max_profit")
    max_loss = analysis.get("max_loss")
    max_profit_value = "Unlimited" if max_profit == float("inf") else f"₹{float(max_profit or 0.0):,.0f}"
    max_loss_value = "Unlimited" if max_loss == float("-inf") else f"₹{float(max_loss or 0.0):,.0f}"
    breakevens = analysis.get("breakevens") or []
    be_value = ", ".join(f"₹{float(value):.0f}" for value in breakevens) if breakevens else "N/A"
    spot_value = f"₹{float(analysis.get('spot_price') or 0.0):,.2f}" if analysis.get("spot_price") is not None else "N/A"
    return [
        {"label": "Strategy", "value": strategy_label, "tone": "neutral"},
        {"label": net_label, "value": net_value, "tone": "credit" if analysis.get("net_premium_type") == "Credit" else "debit"},
        {"label": "Max Profit", "value": max_profit_value, "tone": "positive"},
        {"label": "Max Loss", "value": max_loss_value, "tone": "negative"},
        {"label": "Breakeven(s)", "value": be_value, "tone": "neutral"},
        {"label": "Mode", "value": mode, "tone": "neutral"},
        {"label": "Reference Spot", "value": spot_value, "tone": "accent"},
    ]


def _render_basket_strategy_summary(analysis: Mapping[str, Any]) -> None:
    st.markdown("#### Strategy Summary")
    diagnostics = list(analysis.get("diagnostics") or [])
    if not analysis:
        st.info("No basket analysis yet.")
        return
    items = build_strategy_overview_items(analysis)
    tone_map = {
        "positive": ("#edf8f1", "#2d8f64"),
        "negative": ("#fdeeee", "#c85b5b"),
        "credit": ("#eef5ff", "#3f6ed8"),
        "debit": ("#fff8ea", "#b07a22"),
        "accent": ("#eef3ff", "#506dbe"),
        "neutral": ("#f7f7f8", "#4d5562"),
    }
    rows = [items[:4], items[4:]]
    for group in rows:
        cols = st.columns(len(group))
        for col, item in zip(cols, group):
            bg, fg = tone_map.get(item["tone"], tone_map["neutral"])
            col.markdown(
                f"""
                <div style="border:1px solid rgba(15,23,42,0.07);border-radius:14px;padding:14px 16px;
                background:{bg};min-height:88px;display:flex;flex-direction:column;justify-content:center;">
                    <div style="font-size:0.82rem;letter-spacing:0.03em;color:#667085;text-transform:uppercase;">
                        {item['label']}
                    </div>
                    <div style="margin-top:6px;font-size:1.15rem;font-weight:700;color:{fg};line-height:1.3;">
                        {item['value']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    for item in diagnostics[:3]:
        st.caption(str(item))


def _render_open_position_row(
    *,
    position: Mapping[str, Any],
    display_row: Mapping[str, Any],
    portfolio: PaperPortfolio,
    panel_key: str,
) -> None:
    def _fmt_rupee(value: Any, *, decimals: int = 2) -> str:
        if value in (None, ""):
            return "N/A"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "N/A"
        return f"₹{numeric:,.{decimals}f}"

    basket_label = str(display_row.get("basket_label") or "").strip() or "Single Position"
    strategy_label = str(display_row.get("strategy_label") or "").strip() or "Custom Basket"
    quote_source = str(display_row.get("quote_source") or "").strip() or "N/A"
    quote_timestamp = str(display_row.get("quote_timestamp") or "").strip()
    quote_label = f"{quote_source} @ {quote_timestamp}" if quote_timestamp else f"{quote_source} (stale)"
    snapshot = build_position_snapshot_display(position)

    top = st.columns([2.9, 1, 1, 1, 1, 1])
    top[0].markdown(f"**{display_row.get('instrument_label') or 'Option Position'}**")
    top[0].caption(
        f"{display_row.get('side') or 'N/A'} | {int(display_row.get('open_lots') or 0)} lot(s) | "
        f"Expiry {display_row.get('expiry') or 'N/A'} | {strategy_label} | Basket {basket_label}"
    )
    top[1].metric("Entry", f"₹{float(display_row.get('entry_price') or 0.0):.2f}")
    top[2].metric("Current", f"₹{float(display_row.get('current_price') or 0.0):.2f}")
    top[3].metric("Unrealized", f"₹{float(display_row.get('unrealized_pnl') or 0.0):+,.0f}")
    top[4].metric("Realized", f"₹{float(display_row.get('realized_pnl_to_date') or 0.0):+,.0f}")
    top[5].metric("Total P&L", f"₹{float(display_row.get('total_pnl') or 0.0):+,.0f}")

    with st.expander("Details & Close", expanded=False):
        st.markdown("**Model Snapshots**")
        snapshot_top = st.columns(3)
        snapshot_top[0].metric("Added Price", _fmt_rupee(snapshot.get("added_price")))
        snapshot_top[1].metric("Added Model", _fmt_rupee(snapshot.get("added_model")))
        snapshot_top[2].metric("Buy Price", _fmt_rupee(snapshot.get("buy_price")))

        snapshot_bottom = st.columns(3)
        snapshot_bottom[0].metric("Model At Buy", _fmt_rupee(snapshot.get("buy_model")))
        snapshot_bottom[1].metric("Current Model", _fmt_rupee(snapshot.get("current_model")))
        snapshot_bottom[2].metric("Entry Edge", f"₹{float(position.get('expected_edge_at_entry') or 0.0):+,.0f}")

        basket_add_quote_label = (
            f"{snapshot.get('added_quote_source')} @ {snapshot.get('added_quote_timestamp')}"
            if str(snapshot.get("added_quote_timestamp") or "").strip()
            else str(snapshot.get("added_quote_source") or "N/A")
        )
        buy_quote_label = (
            f"{snapshot.get('buy_quote_source')} @ {snapshot.get('buy_quote_timestamp')}"
            if str(snapshot.get("buy_quote_timestamp") or "").strip()
            else str(snapshot.get("buy_quote_source") or "N/A")
        )
        st.caption(f"Basket snapshot: {snapshot.get('added_source_model') or 'N/A'} | {basket_add_quote_label}")
        if snapshot.get("added_is_backfilled"):
            st.caption(str(snapshot.get("added_note") or "Backfilled from buy snapshot"))
        st.caption(f"Buy snapshot: {snapshot.get('buy_source_model') or 'N/A'} | {buy_quote_label}")

        details = st.columns(3)
        details[0].metric("Current Value", f"₹{float(position.get('current_value') or 0.0):,.0f}")
        details[1].metric("Model Gap", f"₹{float(position.get('current_model_gap') or 0.0):+,.0f}")
        details[2].metric("Approx Margin", f"₹{float(position.get('blocked_margin') or 0.0):,.0f}")

        st.caption(
            f"Source: {position.get('source_model') or 'N/A'} / {position.get('source_scan') or 'N/A'} | "
            f"Quote: {quote_label}"
        )

        close_intent = "SELL_TO_CLOSE" if str(position.get("side") or "").upper() == "LONG" else "BUY_TO_CLOSE"
        close_cols = st.columns([2, 1, 1])
        with close_cols[0]:
            close_price = st.number_input(
                "Close Price",
                value=float(position.get("current_price") or position.get("entry_price") or 0.0),
                key=f"{panel_key}_close_px_{position.get('position_id')}",
            )
        with close_cols[1]:
            close_lots = st.number_input(
                "Lots To Close",
                min_value=1,
                max_value=max(int(position.get("open_lots") or 1), 1),
                value=max(int(position.get("open_lots") or 1), 1),
                step=1,
                key=f"{panel_key}_close_lots_{position.get('position_id')}",
            )
        with close_cols[2]:
            if st.button(close_intent.replace("_", " "), key=f"{panel_key}_close_btn_{position.get('position_id')}", use_container_width=True):
                success, _ = portfolio.close_position(str(position.get("position_id") or ""), float(close_price), lots=int(close_lots))
                if success:
                    st.rerun()


def render_ticket_panel(
    *,
    row: Mapping[str, Any] | None,
    portfolio: PaperPortfolio,
    panel_key: str,
    quote_snapshot: Mapping[str, Any] | None = None,
) -> None:
    ensure_paper_trade_state()
    st.markdown("#### Order Ticket")
    if not row:
        st.info("Select one contract from the scan table to build a ticket.")
        return

    suggestions = portfolio.suggest_intents(row)
    allowed = suggestions.get("allowed_intents", ["BUY_TO_OPEN"])
    default_intent = suggestions.get("default_intent", allowed[0] if allowed else "BUY_TO_OPEN")
    default_index = allowed.index(default_intent) if default_intent in allowed else 0

    st.caption(str(row.get("contract_label") or ""))
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Signal", str(row.get("signal") or "HOLD"))
        st.metric("Lot Size", int(row.get("lot_size") or 0))
    with c2:
        st.metric("Model Fair Value", f"₹{float(row.get('fair_value') or 0.0):.2f}")
        st.metric("Quote", f"₹{float((quote_snapshot or {}).get('current_price', row.get('market_price') or 0.0)):.2f}")

    intent = st.selectbox("Intent", allowed, index=default_index, key=f"{panel_key}_intent")
    lots = st.number_input("Lots", min_value=1, value=1, step=1, key=f"{panel_key}_lots")
    draft = build_ticket_draft_from_row(row, intent=intent, lots=int(lots), quote_snapshot=quote_snapshot)
    preview = portfolio.preview_order(draft)
    st.session_state["paper_trade_ticket_draft"][panel_key] = asdict(draft)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.metric("Quantity", int(preview["quantity_units"]))
    with p2:
        st.metric("Required Cash", f"₹{preview['required_cash']:,.0f}")
    with p3:
        st.metric("Approx Margin", f"₹{preview['blocked_margin']:,.0f}")

    p4, p5 = st.columns(2)
    with p4:
        st.metric("Projected Cash", f"₹{preview['projected_cash_balance']:,.0f}")
    with p5:
        st.metric("Projected Free Cash", f"₹{preview['projected_free_cash']:,.0f}")

    st.caption(
        f"Expected Edge At Entry: ₹{preview['expected_edge_at_entry']:,.0f} | "
        f"Quote Source: {draft.quote_source or 'scan_table'}"
    )

    if st.button("Add To Basket", key=f"{panel_key}_add_to_basket", use_container_width=True):
        stage_draft(draft)
        st.success("Contract staged in basket.")


def render_basket_panel(portfolio: PaperPortfolio, *, panel_key: str) -> bool:
    ensure_paper_trade_state()
    _hydrate_workspace_state(portfolio)
    basket_legs = get_basket_legs()
    if not basket_legs:
        return False
    basket_legs = render_basket_legs_grid(basket_legs, portfolio, panel_key=panel_key)
    if not basket_legs:
        portfolio.clear_workspace_state()
        return False

    reference_spot = next((float(leg.get("spot_price") or 0.0) for leg in basket_legs if float(leg.get("spot_price") or 0.0) > 0.0), 0.0)
    analysis = analyze_basket_workbench(basket_legs, spot_price=reference_spot)
    _save_basket_analysis(analysis)
    _persist_workspace_state(portfolio)
    drafts = [_build_draft_from_leg(leg, strategy_label=str(analysis.get("strategy_label") or "")) for leg in basket_legs]
    total_required_cash = 0.0
    total_margin = 0.0
    total_edge = 0.0
    for draft in drafts:
        preview = portfolio.preview_order(draft)
        total_required_cash += float(preview.get("required_cash", 0.0))
        total_margin += float(preview.get("blocked_margin", 0.0))
        total_edge += float(preview.get("expected_edge_at_entry", 0.0))
    _render_basket_strategy_summary(analysis)
    st.caption(
        f"Basket Cash: ₹{total_required_cash:,.0f} | "
        f"Basket Margin: ₹{total_margin:,.0f} | "
        f"Expected Edge: ₹{total_edge:,.0f}"
    )
    render_basket_payoff_chart(analysis, panel_key=panel_key)
    render_basket_payoff_table(analysis)

    submitted = False
    controls = st.columns([1, 1])
    if controls[0].button("Clear Basket", key=f"{panel_key}_clear_basket", use_container_width=True):
        muted = set(st.session_state.get("paper_trade_muted_row_ids", []) or [])
        muted.update(str(leg.get("source_row_id") or "") for leg in basket_legs if str(leg.get("source_row_id") or ""))
        st.session_state["paper_trade_muted_row_ids"] = list(muted)
        _save_basket_legs([])
        _save_basket_analysis({})
        portfolio.clear_workspace_state()
        st.rerun()
    if st.button("Submit Basket", key=f"{panel_key}_submit_basket", type="primary", use_container_width=True):
        result = portfolio.submit_basket(drafts)
        st.session_state["paper_trade_last_submit"] = result
        if result.get("success"):
            muted = set(st.session_state.get("paper_trade_muted_row_ids", []) or [])
            muted.update(str(leg.get("source_row_id") or "") for leg in basket_legs if str(leg.get("source_row_id") or ""))
            st.session_state["paper_trade_muted_row_ids"] = list(muted)
            _save_basket_legs([])
            _save_basket_analysis({})
            clear_staged_drafts()
            portfolio.clear_workspace_state()
            _apply_pending_learning_if_available(portfolio)
            st.success(f"Basket submitted: {result.get('basket_id')}")
            submitted = True
        else:
            st.error(str(result.get("error") or "Basket submission failed."))
    return submitted


def render_scan_trade_workspace(
    *,
    scan_rows: Sequence[Dict[str, Any]],
    portfolio: PaperPortfolio,
    scan_key: str,
    quote_snapshot_getter: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> bool:
    submitted = False
    _hydrate_workspace_state(portfolio)
    selected_rows = select_scan_rows(scan_rows, scan_key=scan_key)
    st.markdown("---")
    _render_selection_header(selected_rows)
    newly_checked = set(_newly_checked_row_ids(scan_key, selected_rows))
    if newly_checked:
        muted = set(st.session_state.get("paper_trade_muted_row_ids", []) or [])
        muted.difference_update(newly_checked)
        st.session_state["paper_trade_muted_row_ids"] = list(muted)
    enriched_rows = []
    for row in selected_rows:
        quote_snapshot = quote_snapshot_getter(row) if quote_snapshot_getter else None
        enriched = dict(row)
        if quote_snapshot:
            enriched["quote_source"] = quote_snapshot.get("quote_source")
            enriched["quote_timestamp"] = quote_snapshot.get("quote_timestamp")
            enriched["market_price"] = quote_snapshot.get("current_price", enriched.get("market_price"))
        enriched_rows.append(enriched)
    synced_legs = sync_scan_selection_to_basket_legs(
        enriched_rows,
        existing_legs=get_basket_legs(),
        muted_row_ids=st.session_state.get("paper_trade_muted_row_ids", []),
    )
    _save_basket_legs(synced_legs)
    submitted = render_basket_panel(portfolio, panel_key=scan_key)
    return submitted


def build_portfolio_quote_map(
    positions: Sequence[Mapping[str, Any]],
    quote_getter: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    quote_map: Dict[str, Dict[str, Any]] = {}
    for position in positions or []:
        contract_key = str(position.get("contract_key") or "")
        quote_map[contract_key] = dict(quote_getter(position) or {})
    return quote_map


def render_portfolio_views(
    portfolio: PaperPortfolio,
    *,
    quote_map: Mapping[str, Any],
    panel_key: str,
    market_is_open: bool,
) -> None:
    market_is_open = bool(market_is_open)
    _hydrate_workspace_state(portfolio)
    learning_result = _apply_pending_learning_if_available(portfolio)
    summary = portfolio.get_summary(quote_map)
    top = st.columns(5)
    top[0].metric("Starting Capital", f"₹{summary['starting_capital']:,.0f}")
    top[1].metric("Cash", f"₹{summary['cash_balance']:,.0f}")
    top[2].metric("Blocked Margin", f"₹{summary['blocked_margin']:,.0f}")
    top[3].metric("Free Cash", f"₹{summary['free_cash']:,.0f}")
    top[4].metric("Total P&L", f"₹{summary['total_pnl']:+,.0f}")

    tabs = st.tabs(["Open Positions", "Closed Trades", "Weekly Review", "Portfolio Settings"])
    with tabs[0]:
        open_positions = list(summary["open_positions"] or [])
        grouped_baskets = group_open_positions_by_basket(open_positions)
        display_rows = build_open_positions_display_rows(open_positions)
        positions_summary = build_open_positions_summary_stats(open_positions)
        freshness_summary = build_quote_freshness_summary(open_positions)
        refresh_now_ts = time.time()

        strip = st.columns(5)
        strip[0].metric("Open Positions", int(positions_summary["positions_count"]))
        strip[1].metric("Open Baskets", int(positions_summary["baskets_count"]))
        strip[2].metric("Unrealized P&L", f"₹{float(positions_summary['unrealized_pnl']):+,.0f}")
        strip[3].metric("Realized P&L", f"₹{float(positions_summary['realized_pnl']):+,.0f}")
        strip[4].metric("Total Open P&L", f"₹{float(positions_summary['total_pnl']):+,.0f}")

        refresh_state = render_positions_refresh_controls(
            panel_key=panel_key,
            market_is_open=market_is_open,
            freshness_summary=freshness_summary,
            now_ts=refresh_now_ts,
        )
        if should_auto_refresh_positions_view(
            market_is_open=market_is_open,
            auto_refresh_enabled=bool(refresh_state.get("auto_refresh_enabled")),
            interval_sec=float(refresh_state.get("interval_sec") or 0),
            last_refresh_ts=refresh_state.get("last_refresh_ts"),
            now_ts=refresh_now_ts,
            has_open_positions=bool(open_positions),
        ):
            last_key = str((refresh_state.get("keys") or {}).get("last_key") or "")
            if last_key:
                st.session_state[last_key] = refresh_now_ts
            st.rerun()

        st.markdown("#### Open Option Positions")
        if not open_positions:
            st.info("No open paper positions.")
        else:
            for position, display_row in zip(open_positions, display_rows):
                _render_open_position_row(
                    position=position,
                    display_row=display_row,
                    portfolio=portfolio,
                    panel_key=panel_key,
                )
                st.markdown("---")

        st.markdown("#### Basket Summaries")
        if not grouped_baskets:
            st.caption("Basket analytics will appear here when open positions are grouped into baskets.")
        else:
            for basket in grouped_baskets:
                analysis = build_portfolio_basket_analysis(basket, quote_map)
                header = (
                    f"{basket.get('strategy_label') or 'Custom Basket'} | "
                    f"{basket.get('legs_count')} leg(s) | Basket {basket.get('basket_id')}"
                )
                with st.expander(header, expanded=False):
                    _render_basket_strategy_summary(analysis)
                    st.caption(
                        f"Combined P&L: ₹{float(basket.get('realized_pnl_to_date') or 0.0) + float(basket.get('unrealized_pnl') or 0.0):+,.0f} | "
                        f"Unrealized: ₹{float(basket.get('unrealized_pnl') or 0.0):+,.0f} | "
                        f"Realized: ₹{float(basket.get('realized_pnl_to_date') or 0.0):+,.0f} | "
                        f"Model Gap: ₹{float(basket.get('current_model_gap') or 0.0):+,.0f} | "
                        f"Quote Source: {', '.join(basket.get('quote_sources') or []) or 'N/A'}"
                    )
                    render_basket_payoff_chart(analysis, panel_key=f"{panel_key}_{basket.get('basket_id')}")
                    render_basket_payoff_table(analysis)
    with tabs[1]:
        closed = summary["closed_trades"]
        if closed:
            df = pd.DataFrame(closed)
            if "realized_pnl" in df.columns:
                df["realized_pnl"] = df["realized_pnl"].astype(float)
            st.dataframe(
                df[
                    [
                        col
                        for col in [
                            "closed_at",
                            "underlying",
                            "expiry",
                            "strike",
                            "option_type",
                            "intent",
                            "lots_closed",
                            "entry_price",
                            "exit_price",
                            "realized_pnl",
                            "source_model",
                            "basket_id",
                        ]
                        if col in df.columns
                    ]
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No closed paper trades yet.")
    with tabs[2]:
        review = portfolio.get_weekly_review()
        rc1, rc2, rc3, rc4, rc5 = st.columns(5)
        rc1.metric("Trades This Week", review["review_trade_count"])
        rc2.metric("Winning Trades", review["winning_trades"])
        rc3.metric("Win Rate", f"{float(review['win_rate'] or 0.0):.1f}%")
        rc4.metric("Weekly Realized P&L", f"₹{float(review['realized_pnl'] or 0.0):+,.0f}")
        rc5.metric("Learned Outcomes", int(review.get("learning_applied_count") or 0))
        if learning_result.get("applied_count"):
            st.success(f"Applied {learning_result['applied_count']} pending OMEGA learning outcome(s).")
        breakdown = review.get("strategy_breakdown") or []
        if breakdown:
            st.markdown("#### Strategy Breakdown")
            st.dataframe(pd.DataFrame(breakdown), hide_index=True, use_container_width=True)
        recent = review.get("recent_trades") or []
        if recent:
            st.markdown("#### Recent Closed Trades")
            review_df = pd.DataFrame(recent)
            st.dataframe(
                review_df[
                    [
                        col
                        for col in [
                            "closed_at",
                            "underlying",
                            "strategy_label",
                            "intent",
                            "entry_price",
                            "exit_price",
                            "realized_pnl",
                            "source_model",
                            "learning_applied",
                        ]
                        if col in review_df.columns
                    ]
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No closed trades in the current weekly review window.")
    with tabs[3]:
        if st.button("Reset Paper Portfolio", key=f"{panel_key}_reset_portfolio", use_container_width=True):
            portfolio.reset()
            clear_staged_drafts()
            st.rerun()
