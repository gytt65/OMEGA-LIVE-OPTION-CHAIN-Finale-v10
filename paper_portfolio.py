from __future__ import annotations

import copy
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence


SCHEMA_VERSION = 2
DEFAULT_STATE_FILE = Path(__file__).resolve().parent / "trading_data" / "paper_trading_state.json"

SPAN_RATES = {
    "Nifty 50": 0.12,
    "Bank Nifty": 0.14,
    "Fin Nifty": 0.13,
    "Nifty Midcap Select": 0.13,
    "Sensex": 0.12,
    "Bankex": 0.14,
}
EXPOSURE_RATE = 0.03


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _coerce_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        if out != out or out in (float("inf"), float("-inf")):
            return float(default)
        return out
    except Exception:
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except Exception:
        return int(default)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _contract_key(
    *,
    underlying: str,
    instrument_key: Optional[str],
    expiry: Optional[str],
    strike: float,
    option_type: str,
) -> str:
    inst = str(instrument_key or "").strip() or str(underlying or "").strip()
    exp = str(expiry or "UNKNOWN").strip()
    strike_txt = f"{float(strike):.2f}"
    return "|".join([inst, exp, strike_txt, str(option_type or "").upper()])


def _margin_preview(
    *,
    underlying: str,
    spot_price: Optional[float],
    strike: float,
    option_type: str,
    price: float,
    quantity_units: int,
) -> float:
    spot = max(_safe_float(spot_price, _safe_float(strike, 0.0)), 1.0)
    opt_type = str(option_type or "").upper()
    span_rate = SPAN_RATES.get(str(underlying or "").strip(), 0.12)
    if opt_type == "CE":
        otm_amount = max(_safe_float(strike, 0.0) - spot, 0.0)
    else:
        otm_amount = max(spot - _safe_float(strike, 0.0), 0.0)

    span_margin = max((span_rate * spot - otm_amount * 0.5) * quantity_units, 0.05 * spot * quantity_units)
    exposure_margin = EXPOSURE_RATE * spot * quantity_units
    premium_received = _safe_float(price, 0.0) * quantity_units
    total_margin = span_margin + exposure_margin
    net_margin = total_margin - (premium_received * 0.5)
    return max(net_margin, span_margin * 0.5)


@dataclass
class OrderTicketDraft:
    underlying: str
    instrument_key: str
    expiry: str
    strike: float
    option_type: str
    intent: str
    lots: int
    lot_size: int
    entry_price: float
    fair_value_current: Optional[float] = None
    source_scan: str = ""
    source_model: str = ""
    signal: str = ""
    quote_source: str = ""
    quote_timestamp: str = ""
    spot_price: Optional[float] = None
    fair_value_entry: Optional[float] = None
    expected_edge_pct: Optional[float] = None
    expected_edge_abs: Optional[float] = None
    nirv_fair_value: Optional[float] = None
    basket_add_price: Optional[float] = None
    basket_add_fair_value: Optional[float] = None
    basket_add_source_model: str = ""
    basket_add_quote_source: str = ""
    basket_add_quote_timestamp: str = ""
    strategy_label: str = ""
    omega_prediction_id: Optional[str] = None
    created_at: str = field(default_factory=_now_iso)
    order_id: str = field(default_factory=lambda: _new_id("order"))

    def __post_init__(self) -> None:
        self.option_type = str(self.option_type or "").upper()
        self.intent = str(self.intent or "").upper()
        self.lots = max(_safe_int(self.lots, 0), 0)
        self.lot_size = max(_safe_int(self.lot_size, 1), 1)
        self.strike = _safe_float(self.strike, 0.0)
        self.entry_price = _safe_float(self.entry_price, 0.0)
        if self.fair_value_entry is None and self.fair_value_current is not None:
            self.fair_value_entry = _safe_float(self.fair_value_current, 0.0)
        if self.fair_value_current is not None:
            self.fair_value_current = _safe_float(self.fair_value_current, 0.0)
        if self.fair_value_entry is not None:
            self.fair_value_entry = _safe_float(self.fair_value_entry, 0.0)
        if self.basket_add_price is not None:
            self.basket_add_price = _safe_float(self.basket_add_price, 0.0)
        if self.basket_add_fair_value is not None:
            self.basket_add_fair_value = _safe_float(self.basket_add_fair_value, 0.0)
        self.basket_add_source_model = str(self.basket_add_source_model or "")
        self.basket_add_quote_source = str(self.basket_add_quote_source or "")
        self.basket_add_quote_timestamp = str(self.basket_add_quote_timestamp or "")
        if self.spot_price is not None:
            self.spot_price = _safe_float(self.spot_price, 0.0)

    @property
    def quantity_units(self) -> int:
        return int(self.lots * self.lot_size)

    @property
    def contract_key(self) -> str:
        return _contract_key(
            underlying=self.underlying,
            instrument_key=self.instrument_key,
            expiry=self.expiry,
            strike=self.strike,
            option_type=self.option_type,
        )


class PaperPortfolio:
    def __init__(self, state_file: Optional[Path] = None, starting_capital: float = 500000):
        self.state_file = Path(state_file) if state_file is not None else DEFAULT_STATE_FILE
        self.starting_capital = _safe_float(starting_capital, 500000.0)
        self.cash_balance = self.starting_capital
        self.open_positions: List[Dict[str, Any]] = []
        self.closed_trades: List[Dict[str, Any]] = []
        self.order_history: List[Dict[str, Any]] = []
        self.workspace_state: Dict[str, Any] = {}
        self._load_state()

    @property
    def cash(self) -> float:
        return self.cash_balance

    @property
    def positions(self) -> List[Dict[str, Any]]:
        return self.open_positions

    @property
    def trade_history(self) -> List[Dict[str, Any]]:
        return self.closed_trades

    def _load_state(self) -> None:
        if not self.state_file.exists():
            return
        try:
            raw = json.loads(self.state_file.read_text())
        except Exception:
            return

        if raw.get("schema_version") == SCHEMA_VERSION:
            self.starting_capital = _safe_float(raw.get("starting_capital"), self.starting_capital)
            self.cash_balance = _safe_float(raw.get("cash_balance"), self.starting_capital)
            self.open_positions = list(raw.get("open_positions") or [])
            self.closed_trades = list(raw.get("closed_trades") or [])
            self.order_history = list(raw.get("order_history") or [])
            self.workspace_state = dict(raw.get("workspace_state") or {})
            return

        migrated = self._migrate_legacy_state(raw)
        self.starting_capital = _safe_float(migrated.get("starting_capital"), self.starting_capital)
        self.cash_balance = _safe_float(migrated.get("cash_balance"), self.starting_capital)
        self.open_positions = list(migrated.get("open_positions") or [])
        self.closed_trades = list(migrated.get("closed_trades") or [])
        self.order_history = list(migrated.get("order_history") or [])
        self.workspace_state = dict(migrated.get("workspace_state") or {})
        self.save_state()

    def _migrate_legacy_state(self, raw: Mapping[str, Any]) -> Dict[str, Any]:
        migrated_positions: List[Dict[str, Any]] = []
        for pos in list(raw.get("positions") or []):
            underlying = str(pos.get("underlying") or "")
            expiry = str(pos.get("expiry") or "UNKNOWN")
            option_type = str(pos.get("option_type") or "CE").upper()
            strike = _safe_float(pos.get("strike"), 0.0)
            lot_size = max(_safe_int(pos.get("lot_size"), 1), 1)
            open_lots = max(_safe_int(pos.get("quantity"), 0), 0)
            entry_price = _safe_float(pos.get("avg_price"), 0.0)
            contract_key = _contract_key(
                underlying=underlying,
                instrument_key=pos.get("instrument_key"),
                expiry=expiry,
                strike=strike,
                option_type=option_type,
            )
            migrated_positions.append(
                {
                    "position_id": str(pos.get("id") or _new_id("pos")),
                    "contract_key": contract_key,
                    "underlying": underlying,
                    "instrument_key": str(pos.get("instrument_key") or ""),
                    "expiry": expiry,
                    "strike": strike,
                    "option_type": option_type,
                    "side": "LONG",
                    "open_lots": open_lots,
                    "lot_size": lot_size,
                    "avg_entry_price": entry_price,
                    "fair_value_entry": _safe_float(pos.get("fair_value_entry"), entry_price),
                    "fair_value_current": _safe_float(pos.get("fair_value_current"), entry_price),
                    "expected_edge_at_entry": 0.0,
                    "blocked_margin": 0.0,
                    "realized_pnl": _safe_float(pos.get("realized_pnl"), 0.0),
                    "basket_id": str(pos.get("basket_id") or "legacy_migration"),
                    "source_scan": str(pos.get("source_scan") or "Legacy Paper Trade"),
                    "source_model": str(pos.get("source_model") or "Legacy"),
                    "signal": str(pos.get("signal") or "BUY"),
                    "opened_at": str(pos.get("entry_time") or _now_iso()),
                    "last_quote_source": str(pos.get("quote_source") or "legacy_state"),
                    "last_quote_timestamp": str(pos.get("quote_timestamp") or pos.get("entry_time") or ""),
                    "omega_prediction_id": pos.get("omega_prediction_id"),
                }
            )

        migrated_closed: List[Dict[str, Any]] = []
        for trade in list(raw.get("trade_history") or []):
            lots = max(_safe_int(trade.get("quantity"), 0), 0)
            lot_size = max(_safe_int(trade.get("lot_size"), 50), 1)
            entry_price = _safe_float(trade.get("entry_price"), 0.0)
            exit_price = _safe_float(trade.get("exit_price"), 0.0)
            qty_units = lots * lot_size
            realized_pnl = _safe_float(trade.get("pnl"), (exit_price - entry_price) * qty_units)
            migrated_closed.append(
                {
                    "trade_id": _new_id("closed"),
                    "basket_id": str(trade.get("basket_id") or "legacy_migration"),
                    "position_id": str(trade.get("position_id") or ""),
                    "contract_key": _contract_key(
                        underlying=str(trade.get("underlying") or ""),
                        instrument_key=trade.get("instrument_key"),
                        expiry=trade.get("expiry"),
                        strike=_safe_float(trade.get("strike"), 0.0),
                        option_type=str(trade.get("option_type") or "CE").upper(),
                    ),
                    "underlying": str(trade.get("underlying") or ""),
                    "instrument_key": str(trade.get("instrument_key") or ""),
                    "expiry": str(trade.get("expiry") or "UNKNOWN"),
                    "strike": _safe_float(trade.get("strike"), 0.0),
                    "option_type": str(trade.get("option_type") or "CE").upper(),
                    "side": "LONG",
                    "intent": "SELL_TO_CLOSE",
                    "lots_closed": lots,
                    "lot_size": lot_size,
                    "quantity_units": qty_units,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "realized_pnl": realized_pnl,
                    "pnl": realized_pnl,
                    "source_scan": str(trade.get("source_scan") or "Legacy Paper Trade"),
                    "source_model": str(trade.get("source_model") or "Legacy"),
                    "signal": str(trade.get("signal") or trade.get("action") or "SELL"),
                    "opened_at": str(trade.get("entry_time") or trade.get("timestamp") or ""),
                    "closed_at": str(trade.get("timestamp") or _now_iso()),
                    "timestamp": str(trade.get("timestamp") or _now_iso()),
                    "omega_prediction_id": trade.get("omega_prediction_id"),
                }
            )

        return {
            "schema_version": SCHEMA_VERSION,
            "starting_capital": _safe_float(raw.get("starting_capital"), self.starting_capital),
            "cash_balance": _safe_float(raw.get("cash"), self.starting_capital),
            "open_positions": migrated_positions,
            "closed_trades": migrated_closed,
            "order_history": [],
            "workspace_state": {},
        }

    def save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "starting_capital": self.starting_capital,
            "cash_balance": self.cash_balance,
            "open_positions": self.open_positions,
            "closed_trades": self.closed_trades,
            "order_history": self.order_history,
            "workspace_state": self.workspace_state,
            "last_updated": _now_iso(),
        }
        self.state_file.write_text(json.dumps(payload, indent=2))

    def reset(self) -> None:
        self.cash_balance = self.starting_capital
        self.open_positions = []
        self.closed_trades = []
        self.order_history = []
        self.workspace_state = {}
        self.save_state()

    def get_workspace_state(self) -> Dict[str, Any]:
        return dict(self.workspace_state or {})

    def set_workspace_state(self, workspace_state: Mapping[str, Any]) -> None:
        self.workspace_state = dict(workspace_state or {})
        self.workspace_state["updated_at"] = _now_iso()
        self.save_state()

    def clear_workspace_state(self) -> None:
        self.workspace_state = {}
        self.save_state()

    def _find_position(self, contract_key: str) -> Optional[Dict[str, Any]]:
        for pos in self.open_positions:
            if pos.get("contract_key") == contract_key:
                return pos
        return None

    def _find_position_for_contract(self, contract: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        direct_key = _contract_key(
            underlying=str(contract.get("underlying") or ""),
            instrument_key=contract.get("instrument_key"),
            expiry=contract.get("expiry"),
            strike=_safe_float(contract.get("strike"), 0.0),
            option_type=str(contract.get("option_type") or "").upper(),
        )
        exact = self._find_position(direct_key)
        if exact is not None:
            return exact

        underlying = str(contract.get("underlying") or "").strip()
        expiry = str(contract.get("expiry") or "").strip()
        option_type = str(contract.get("option_type") or "").upper()
        strike = _safe_float(contract.get("strike"), 0.0)
        for pos in self.open_positions:
            if (
                str(pos.get("underlying") or "").strip() == underlying
                and str(pos.get("expiry") or "").strip() == expiry
                and str(pos.get("option_type") or "").upper() == option_type
                and abs(_safe_float(pos.get("strike"), 0.0) - strike) <= 1e-6
            ):
                return pos
        return None

    def suggest_intents(self, contract: Mapping[str, Any]) -> Dict[str, Any]:
        existing = self._find_position_for_contract(contract)
        signal = str(contract.get("signal") or "").upper()
        if existing and existing.get("side") == "LONG":
            if "SELL" in signal:
                return {"default_intent": "SELL_TO_CLOSE", "allowed_intents": ["SELL_TO_CLOSE"]}
            return {"default_intent": "BUY_TO_OPEN", "allowed_intents": ["BUY_TO_OPEN", "SELL_TO_CLOSE"]}
        if existing and existing.get("side") == "SHORT":
            if "BUY" in signal or "COVER" in signal:
                return {"default_intent": "BUY_TO_CLOSE", "allowed_intents": ["BUY_TO_CLOSE"]}
            return {"default_intent": "SELL_TO_OPEN", "allowed_intents": ["SELL_TO_OPEN", "BUY_TO_CLOSE"]}
        if "SELL" in signal:
            return {"default_intent": "SELL_TO_OPEN", "allowed_intents": ["SELL_TO_OPEN", "BUY_TO_OPEN"]}
        return {"default_intent": "BUY_TO_OPEN", "allowed_intents": ["BUY_TO_OPEN", "SELL_TO_OPEN"]}

    def preview_order(self, draft: OrderTicketDraft) -> Dict[str, Any]:
        quantity_units = draft.quantity_units
        blocked_margin = 0.0
        required_cash = 0.0
        if draft.intent == "BUY_TO_OPEN":
            required_cash = draft.entry_price * quantity_units
        elif draft.intent == "SELL_TO_OPEN":
            blocked_margin = _margin_preview(
                underlying=draft.underlying,
                spot_price=draft.spot_price,
                strike=draft.strike,
                option_type=draft.option_type,
                price=draft.entry_price,
                quantity_units=quantity_units,
            )
        elif draft.intent == "BUY_TO_CLOSE":
            required_cash = draft.entry_price * quantity_units

        projected_cash = self.cash_balance
        projected_blocked = sum(_safe_float(pos.get("blocked_margin"), 0.0) for pos in self.open_positions)
        if draft.intent in {"BUY_TO_OPEN", "BUY_TO_CLOSE"}:
            projected_cash -= required_cash
        elif draft.intent in {"SELL_TO_OPEN", "SELL_TO_CLOSE"}:
            projected_cash += draft.entry_price * quantity_units
        if draft.intent == "SELL_TO_OPEN":
            projected_blocked += blocked_margin
        projected_free = projected_cash - projected_blocked

        fair_value = _safe_float(draft.fair_value_current if draft.fair_value_current is not None else draft.fair_value_entry, draft.entry_price)
        if draft.intent in {"BUY_TO_OPEN", "SELL_TO_CLOSE"}:
            expected_edge = (fair_value - draft.entry_price) * quantity_units
        else:
            expected_edge = (draft.entry_price - fair_value) * quantity_units

        return {
            "quantity_units": quantity_units,
            "required_cash": round(required_cash, 2),
            "blocked_margin": round(blocked_margin, 2),
            "projected_cash_balance": round(projected_cash, 2),
            "projected_blocked_margin": round(projected_blocked, 2),
            "projected_free_cash": round(projected_free, 2),
            "expected_edge_at_entry": round(expected_edge, 2),
        }

    def submit_basket(self, drafts: Sequence[OrderTicketDraft]) -> Dict[str, Any]:
        basket = list(drafts or [])
        if not basket:
            return {"success": False, "error": "Basket is empty."}

        temp_cash = self.cash_balance
        temp_positions = copy.deepcopy(self.open_positions)
        temp_closed = copy.deepcopy(self.closed_trades)
        basket_id = _new_id("basket")
        order_records: List[Dict[str, Any]] = []

        def _temp_find(key: str) -> Optional[Dict[str, Any]]:
            for pos in temp_positions:
                if pos.get("contract_key") == key:
                    return pos
            return None

        for draft in basket:
            if draft.lots <= 0:
                return {"success": False, "error": "Lots must be positive."}
            preview = self.preview_order(draft)
            contract_key = draft.contract_key
            existing = _temp_find(contract_key)
            qty_units = draft.quantity_units

            if draft.intent == "BUY_TO_OPEN":
                if existing and existing.get("side") == "SHORT":
                    return {"success": False, "error": "Insufficient short-close intent separation for opposite-side position."}
                if temp_cash < preview["required_cash"]:
                    return {"success": False, "error": "Insufficient cash for basket."}
                temp_cash -= preview["required_cash"]
                if existing:
                    prior_lots = max(_safe_int(existing.get("open_lots"), 0), 0)
                    new_lots = prior_lots + draft.lots
                    existing["avg_entry_price"] = (
                        (_safe_float(existing.get("avg_entry_price"), 0.0) * prior_lots) + (draft.entry_price * draft.lots)
                    ) / max(new_lots, 1)
                    existing["open_lots"] = new_lots
                    existing["fair_value_entry"] = (
                        (_safe_float(existing.get("fair_value_entry"), existing.get("avg_entry_price", 0.0)) * prior_lots)
                        + (_safe_float(draft.fair_value_entry, draft.entry_price) * draft.lots)
                    ) / max(new_lots, 1)
                    existing["fair_value_current"] = _safe_float(draft.fair_value_current, existing.get("fair_value_current", draft.entry_price))
                    existing["expected_edge_at_entry"] = _safe_float(existing.get("expected_edge_at_entry"), 0.0) + preview["expected_edge_at_entry"]
                    if existing.get("basket_add_price") is None:
                        existing["basket_add_price"] = _safe_float(draft.basket_add_price, draft.entry_price)
                    if existing.get("basket_add_fair_value") is None:
                        existing["basket_add_fair_value"] = _safe_float(draft.basket_add_fair_value, draft.fair_value_entry)
                    if not existing.get("basket_add_source_model"):
                        existing["basket_add_source_model"] = str(draft.basket_add_source_model or draft.source_model or "")
                    if not existing.get("basket_add_quote_source"):
                        existing["basket_add_quote_source"] = str(draft.basket_add_quote_source or draft.quote_source or "")
                    if not existing.get("basket_add_quote_timestamp"):
                        existing["basket_add_quote_timestamp"] = str(draft.basket_add_quote_timestamp or "")
                else:
                    temp_positions.append(
                        {
                            "position_id": _new_id("pos"),
                            "contract_key": contract_key,
                            "underlying": draft.underlying,
                            "instrument_key": draft.instrument_key,
                            "expiry": draft.expiry,
                            "strike": draft.strike,
                            "option_type": draft.option_type,
                            "side": "LONG",
                            "open_lots": draft.lots,
                            "lot_size": draft.lot_size,
                            "avg_entry_price": draft.entry_price,
                            "fair_value_entry": _safe_float(draft.fair_value_entry, draft.entry_price),
                            "fair_value_current": _safe_float(draft.fair_value_current, draft.entry_price),
                            "expected_edge_at_entry": preview["expected_edge_at_entry"],
                            "basket_add_price": _safe_float(draft.basket_add_price, draft.entry_price),
                            "basket_add_fair_value": _safe_float(draft.basket_add_fair_value, draft.fair_value_entry),
                            "basket_add_source_model": str(draft.basket_add_source_model or draft.source_model or ""),
                            "basket_add_quote_source": str(draft.basket_add_quote_source or draft.quote_source or ""),
                            "basket_add_quote_timestamp": str(draft.basket_add_quote_timestamp or ""),
                            "blocked_margin": 0.0,
                            "realized_pnl": 0.0,
                            "basket_id": basket_id,
                            "source_scan": draft.source_scan,
                            "source_model": draft.source_model,
                            "signal": draft.signal,
                            "opened_at": _now_iso(),
                            "last_quote_source": draft.quote_source,
                            "last_quote_timestamp": draft.quote_timestamp,
                            "omega_prediction_id": draft.omega_prediction_id,
                            "strategy_label": str(getattr(draft, "strategy_label", "") or ""),
                        }
                    )
                order_records.append({"order_id": draft.order_id, "basket_id": basket_id, "intent": draft.intent, "contract_key": contract_key})
                continue

            if draft.intent == "SELL_TO_OPEN":
                if existing and existing.get("side") == "LONG":
                    return {"success": False, "error": "Insufficient close intent separation for opposite-side position."}
                temp_cash += draft.entry_price * qty_units
                if existing:
                    prior_lots = max(_safe_int(existing.get("open_lots"), 0), 0)
                    new_lots = prior_lots + draft.lots
                    existing["open_lots"] = new_lots
                    existing["blocked_margin"] = _safe_float(existing.get("blocked_margin"), 0.0) + preview["blocked_margin"]
                    existing["avg_entry_price"] = (
                        (_safe_float(existing.get("avg_entry_price"), 0.0) * prior_lots)
                        + (draft.entry_price * draft.lots)
                    ) / max(new_lots, 1)
                    existing["fair_value_entry"] = (
                        (_safe_float(existing.get("fair_value_entry"), existing.get("avg_entry_price", 0.0)) * prior_lots)
                        + (_safe_float(draft.fair_value_entry, draft.entry_price) * draft.lots)
                    ) / max(new_lots, 1)
                    existing["fair_value_current"] = _safe_float(draft.fair_value_current, existing.get("fair_value_current", draft.entry_price))
                    existing["expected_edge_at_entry"] = _safe_float(existing.get("expected_edge_at_entry"), 0.0) + preview["expected_edge_at_entry"]
                    if existing.get("basket_add_price") is None:
                        existing["basket_add_price"] = _safe_float(draft.basket_add_price, draft.entry_price)
                    if existing.get("basket_add_fair_value") is None:
                        existing["basket_add_fair_value"] = _safe_float(draft.basket_add_fair_value, draft.fair_value_entry)
                    if not existing.get("basket_add_source_model"):
                        existing["basket_add_source_model"] = str(draft.basket_add_source_model or draft.source_model or "")
                    if not existing.get("basket_add_quote_source"):
                        existing["basket_add_quote_source"] = str(draft.basket_add_quote_source or draft.quote_source or "")
                    if not existing.get("basket_add_quote_timestamp"):
                        existing["basket_add_quote_timestamp"] = str(draft.basket_add_quote_timestamp or "")
                else:
                    temp_positions.append(
                        {
                            "position_id": _new_id("pos"),
                            "contract_key": contract_key,
                            "underlying": draft.underlying,
                            "instrument_key": draft.instrument_key,
                            "expiry": draft.expiry,
                            "strike": draft.strike,
                            "option_type": draft.option_type,
                            "side": "SHORT",
                            "open_lots": draft.lots,
                            "lot_size": draft.lot_size,
                            "avg_entry_price": draft.entry_price,
                            "fair_value_entry": _safe_float(draft.fair_value_entry, draft.entry_price),
                            "fair_value_current": _safe_float(draft.fair_value_current, draft.entry_price),
                            "expected_edge_at_entry": preview["expected_edge_at_entry"],
                            "basket_add_price": _safe_float(draft.basket_add_price, draft.entry_price),
                            "basket_add_fair_value": _safe_float(draft.basket_add_fair_value, draft.fair_value_entry),
                            "basket_add_source_model": str(draft.basket_add_source_model or draft.source_model or ""),
                            "basket_add_quote_source": str(draft.basket_add_quote_source or draft.quote_source or ""),
                            "basket_add_quote_timestamp": str(draft.basket_add_quote_timestamp or ""),
                            "blocked_margin": preview["blocked_margin"],
                            "realized_pnl": 0.0,
                            "basket_id": basket_id,
                            "source_scan": draft.source_scan,
                            "source_model": draft.source_model,
                            "signal": draft.signal,
                            "opened_at": _now_iso(),
                            "last_quote_source": draft.quote_source,
                            "last_quote_timestamp": draft.quote_timestamp,
                            "omega_prediction_id": draft.omega_prediction_id,
                            "strategy_label": str(getattr(draft, "strategy_label", "") or ""),
                        }
                    )
                projected_free = temp_cash - sum(_safe_float(pos.get("blocked_margin"), 0.0) for pos in temp_positions)
                if projected_free < 0:
                    return {"success": False, "error": "Insufficient margin for basket."}
                order_records.append({"order_id": draft.order_id, "basket_id": basket_id, "intent": draft.intent, "contract_key": contract_key})
                continue

            if draft.intent == "SELL_TO_CLOSE":
                if not existing or existing.get("side") != "LONG" or _safe_int(existing.get("open_lots"), 0) < draft.lots:
                    return {"success": False, "error": "Insufficient long position to close."}
                temp_cash += draft.entry_price * qty_units
                realized_pnl = (draft.entry_price - _safe_float(existing.get("avg_entry_price"), 0.0)) * qty_units
                existing["realized_pnl"] = _safe_float(existing.get("realized_pnl"), 0.0) + realized_pnl
                temp_closed.append(
                    {
                        "trade_id": _new_id("closed"),
                        "basket_id": basket_id,
                        "position_id": existing.get("position_id"),
                        "contract_key": contract_key,
                        "underlying": existing.get("underlying"),
                        "instrument_key": existing.get("instrument_key"),
                        "expiry": existing.get("expiry"),
                        "strike": existing.get("strike"),
                        "option_type": existing.get("option_type"),
                        "side": existing.get("side"),
                        "intent": draft.intent,
                        "lots_closed": draft.lots,
                        "lot_size": draft.lot_size,
                        "quantity_units": qty_units,
                        "entry_price": _safe_float(existing.get("avg_entry_price"), 0.0),
                        "exit_price": draft.entry_price,
                        "realized_pnl": round(realized_pnl, 2),
                        "pnl": round(realized_pnl, 2),
                        "source_scan": draft.source_scan,
                        "source_model": draft.source_model,
                        "signal": draft.signal,
                        "opened_at": existing.get("opened_at"),
                        "closed_at": _now_iso(),
                        "timestamp": _now_iso(),
                        "omega_prediction_id": existing.get("omega_prediction_id"),
                        "strategy_label": str(existing.get("strategy_label") or getattr(draft, "strategy_label", "") or ""),
                    }
                )
                existing["open_lots"] = _safe_int(existing.get("open_lots"), 0) - draft.lots
                if _safe_int(existing.get("open_lots"), 0) <= 0:
                    temp_positions = [pos for pos in temp_positions if pos.get("contract_key") != contract_key]
                order_records.append({"order_id": draft.order_id, "basket_id": basket_id, "intent": draft.intent, "contract_key": contract_key, "pnl": round(realized_pnl, 2)})
                continue

            if draft.intent == "BUY_TO_CLOSE":
                if not existing or existing.get("side") != "SHORT" or _safe_int(existing.get("open_lots"), 0) < draft.lots:
                    return {"success": False, "error": "Insufficient short position to close."}
                cost_to_close = draft.entry_price * qty_units
                if temp_cash < cost_to_close:
                    return {"success": False, "error": "Insufficient cash to close short position."}
                prior_lots = _safe_int(existing.get("open_lots"), 0)
                release_ratio = draft.lots / max(prior_lots, 1)
                released_margin = _safe_float(existing.get("blocked_margin"), 0.0) * release_ratio
                temp_cash -= cost_to_close
                realized_pnl = (_safe_float(existing.get("avg_entry_price"), 0.0) - draft.entry_price) * qty_units
                existing["realized_pnl"] = _safe_float(existing.get("realized_pnl"), 0.0) + realized_pnl
                existing["blocked_margin"] = max(_safe_float(existing.get("blocked_margin"), 0.0) - released_margin, 0.0)
                temp_closed.append(
                    {
                        "trade_id": _new_id("closed"),
                        "basket_id": basket_id,
                        "position_id": existing.get("position_id"),
                        "contract_key": contract_key,
                        "underlying": existing.get("underlying"),
                        "instrument_key": existing.get("instrument_key"),
                        "expiry": existing.get("expiry"),
                        "strike": existing.get("strike"),
                        "option_type": existing.get("option_type"),
                        "side": existing.get("side"),
                        "intent": draft.intent,
                        "lots_closed": draft.lots,
                        "lot_size": draft.lot_size,
                        "quantity_units": qty_units,
                        "entry_price": _safe_float(existing.get("avg_entry_price"), 0.0),
                        "exit_price": draft.entry_price,
                        "realized_pnl": round(realized_pnl, 2),
                        "pnl": round(realized_pnl, 2),
                        "source_scan": draft.source_scan,
                        "source_model": draft.source_model,
                        "signal": draft.signal,
                        "opened_at": existing.get("opened_at"),
                        "closed_at": _now_iso(),
                        "timestamp": _now_iso(),
                        "omega_prediction_id": existing.get("omega_prediction_id"),
                        "strategy_label": str(existing.get("strategy_label") or getattr(draft, "strategy_label", "") or ""),
                    }
                )
                existing["open_lots"] = prior_lots - draft.lots
                if _safe_int(existing.get("open_lots"), 0) <= 0:
                    temp_positions = [pos for pos in temp_positions if pos.get("contract_key") != contract_key]
                order_records.append({"order_id": draft.order_id, "basket_id": basket_id, "intent": draft.intent, "contract_key": contract_key, "pnl": round(realized_pnl, 2)})
                continue

            return {"success": False, "error": f"Unsupported intent: {draft.intent}"}

        self.cash_balance = round(temp_cash, 2)
        self.open_positions = temp_positions
        self.closed_trades = temp_closed
        self.order_history.extend(order_records)
        self.save_state()
        return {"success": True, "basket_id": basket_id, "orders": order_records}

    def get_summary(self, current_quotes: Mapping[str, Any]) -> Dict[str, Any]:
        quotes = current_quotes or {}
        open_positions: List[Dict[str, Any]] = []
        long_market_value = 0.0
        short_market_value = 0.0
        total_unrealized = 0.0
        total_realized = sum(_safe_float(item.get("realized_pnl"), 0.0) for item in self.closed_trades)

        for pos in self.open_positions:
            contract_key = str(pos.get("contract_key") or "")
            quote = quotes.get(contract_key, {})
            if isinstance(quote, Mapping):
                current_price = _safe_float(quote.get("current_price"), _safe_float(pos.get("avg_entry_price"), 0.0))
                quote_source = str(quote.get("quote_source") or pos.get("last_quote_source") or "last_trade")
                quote_timestamp = str(quote.get("quote_timestamp") or pos.get("last_quote_timestamp") or "")
                fair_value_current = _safe_float(
                    quote.get("fair_value_current"),
                    _safe_float(pos.get("fair_value_current"), _safe_float(pos.get("fair_value_entry"), current_price)),
                )
            else:
                current_price = _safe_float(quote, _safe_float(pos.get("avg_entry_price"), 0.0))
                quote_source = str(pos.get("last_quote_source") or "last_trade")
                quote_timestamp = str(pos.get("last_quote_timestamp") or "")
                fair_value_current = _safe_float(pos.get("fair_value_current"), _safe_float(pos.get("fair_value_entry"), current_price))

            open_lots = _safe_int(pos.get("open_lots"), 0)
            lot_size = max(_safe_int(pos.get("lot_size"), 1), 1)
            qty_units = open_lots * lot_size
            avg_entry = _safe_float(pos.get("avg_entry_price"), 0.0)
            side = str(pos.get("side") or "LONG").upper()

            if side == "SHORT":
                unrealized = (avg_entry - current_price) * qty_units
                current_model_gap = (current_price - fair_value_current) * qty_units
                short_market_value += current_price * qty_units
            else:
                unrealized = (current_price - avg_entry) * qty_units
                current_model_gap = (fair_value_current - current_price) * qty_units
                long_market_value += current_price * qty_units

            total_unrealized += unrealized
            open_positions.append(
                {
                    **pos,
                    "open_lots": open_lots,
                    "quantity_units": qty_units,
                    "entry_price": avg_entry,
                    "current_price": round(current_price, 2),
                    "current_value": round(current_price * qty_units, 2),
                    "unrealized_pnl": round(unrealized, 2),
                    "realized_pnl_to_date": round(_safe_float(pos.get("realized_pnl"), 0.0), 2),
                    "expected_edge_at_entry": round(_safe_float(pos.get("expected_edge_at_entry"), 0.0), 2),
                    "current_model_gap": round(current_model_gap, 2),
                    "fair_value_current": round(fair_value_current, 2),
                    "quote_source": quote_source,
                    "quote_timestamp": quote_timestamp,
                }
            )

        blocked_margin = sum(_safe_float(pos.get("blocked_margin"), 0.0) for pos in self.open_positions)
        total_equity = self.cash_balance + long_market_value - short_market_value
        return {
            "starting_capital": round(self.starting_capital, 2),
            "cash_balance": round(self.cash_balance, 2),
            "blocked_margin": round(blocked_margin, 2),
            "free_cash": round(self.cash_balance - blocked_margin, 2),
            "long_market_value": round(long_market_value, 2),
            "short_market_value": round(short_market_value, 2),
            "total_equity": round(total_equity, 2),
            "unrealized_pnl": round(total_unrealized, 2),
            "realized_pnl": round(total_realized, 2),
            "total_pnl": round(total_realized + total_unrealized, 2),
            "open_positions": open_positions,
            "closed_trades": list(sorted(self.closed_trades, key=lambda item: str(item.get("closed_at") or ""), reverse=True)),
        }

    def get_stats(self) -> Dict[str, Any]:
        summary = self.get_summary({})
        closed = self.closed_trades
        total_trades = len(closed)
        winners = [trade for trade in closed if _safe_float(trade.get("realized_pnl"), 0.0) > 0]
        return {
            "starting_capital": summary["starting_capital"],
            "current_cash": summary["cash_balance"],
            "blocked_margin": summary["blocked_margin"],
            "free_cash": summary["free_cash"],
            "total_trades": total_trades,
            "total_pnl": summary["realized_pnl"],
            "returns_pct": round(((summary["cash_balance"] - self.starting_capital) / max(self.starting_capital, 1.0)) * 100.0, 2),
            "win_rate": round((len(winners) / max(total_trades, 1)) * 100.0, 2) if total_trades else 0.0,
            "open_positions": len(summary["open_positions"]),
        }

    def getportfoliovalue(self, current_prices: Mapping[str, Any]) -> float:
        return self.get_summary(current_prices).get("total_equity", self.cash_balance)

    def get_portfolio_value(self, current_prices: Optional[Mapping[str, Any]] = None) -> float:
        return self.getportfoliovalue(current_prices or {})

    def get_positions_with_pnl(self, current_prices: Mapping[str, Any]) -> List[Dict[str, Any]]:
        return self.get_summary(current_prices).get("open_positions", [])

    def get_open_positions(self) -> List[Dict[str, Any]]:
        return self.get_summary({}).get("open_positions", [])

    def get_closed_positions(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.get_summary({}).get("closed_trades", [])[: max(limit, 0)]

    def get_portfolio_summary(self, current_prices: Mapping[str, Any]) -> Dict[str, Any]:
        summary = self.get_summary(current_prices)
        return {
            "open_positions": summary["open_positions"],
            "total_invested": round(
                sum(
                    _safe_float(pos.get("entry_price"), 0.0) * _safe_int(pos.get("quantity_units"), 0)
                    for pos in summary["open_positions"]
                    if str(pos.get("side") or "").upper() == "LONG"
                ),
                2,
            ),
            "total_current_value": round(summary["long_market_value"] - summary["short_market_value"], 2),
            "total_unrealized_pnl": summary["unrealized_pnl"],
            "total_realized_pnl": summary["realized_pnl"],
            "total_pnl": summary["total_pnl"],
            "num_open_positions": len(summary["open_positions"]),
            "num_closed_positions": len(summary["closed_trades"]),
        }

    def close_position(self, position_id: str, exit_price: float, lots: Optional[int] = None):
        position = next((pos for pos in self.open_positions if pos.get("position_id") == position_id), None)
        if not position:
            return False, 0.0
        close_lots = lots if lots is not None else _safe_int(position.get("open_lots"), 0)
        intent = "SELL_TO_CLOSE" if str(position.get("side") or "").upper() == "LONG" else "BUY_TO_CLOSE"
        draft = OrderTicketDraft(
            underlying=str(position.get("underlying") or ""),
            instrument_key=str(position.get("instrument_key") or ""),
            expiry=str(position.get("expiry") or ""),
            strike=_safe_float(position.get("strike"), 0.0),
            option_type=str(position.get("option_type") or "CE"),
            intent=intent,
            lots=close_lots,
            lot_size=_safe_int(position.get("lot_size"), 1),
            entry_price=_safe_float(exit_price, 0.0),
            fair_value_current=_safe_float(position.get("fair_value_current"), _safe_float(exit_price, 0.0)),
            source_scan="Paper Trade",
            source_model=str(position.get("source_model") or ""),
            signal="SELL" if intent == "SELL_TO_CLOSE" else "BUY",
            quote_source="manual_close",
            quote_timestamp=_now_iso(),
        )
        result = self.submit_basket([draft])
        if not result.get("success"):
            return False, 0.0
        pnl = _safe_float(result["orders"][0].get("pnl"), 0.0) if result.get("orders") else 0.0
        return True, pnl

    def add_position(
        self,
        underlying: str,
        strike: float,
        option_type: str,
        action: str,
        quantity: int,
        entry_price: float,
        lot_size: int,
        expiry: str,
        notes: str = "",
    ) -> str:
        intent = "BUY_TO_OPEN" if str(action).upper() == "BUY" else "SELL_TO_OPEN"
        draft = OrderTicketDraft(
            underlying=underlying,
            instrument_key="",
            expiry=expiry,
            strike=strike,
            option_type="CE" if str(option_type).upper() in {"CALL", "CE"} else "PE",
            intent=intent,
            lots=quantity,
            lot_size=lot_size,
            entry_price=entry_price,
            fair_value_current=entry_price,
            source_scan=notes or "Manual Position",
            source_model="Manual",
            signal=str(action).upper(),
            quote_source="manual_add",
            quote_timestamp=_now_iso(),
            spot_price=strike,
        )
        result = self.submit_basket([draft])
        if not result.get("success"):
            raise ValueError(result.get("error", "Unable to add position"))
        position = self._find_position(draft.contract_key)
        return str(position.get("position_id") if position else "")

    def place_order(
        self,
        underlying: str,
        strike: float,
        option_type: str,
        action: str,
        quantity: int,
        price: float,
        lot_size: int,
        omega_prediction_id: Optional[str] = None,
        expiry: Optional[str] = None,
        instrument_key: Optional[str] = None,
        source_scan: str = "Paper Trade",
        source_model: str = "Manual",
        signal: Optional[str] = None,
        spot_price: Optional[float] = None,
    ):
        contract_key = _contract_key(
            underlying=underlying,
            instrument_key=instrument_key,
            expiry=expiry,
            strike=strike,
            option_type="CE" if str(option_type).upper() in {"CALL", "CE"} else "PE",
        )
        existing = self._find_position(contract_key)
        action_up = str(action or "").upper()
        if action_up == "SELL":
            intent = "SELL_TO_CLOSE" if existing and str(existing.get("side") or "").upper() == "LONG" else "SELL_TO_OPEN"
        else:
            intent = "BUY_TO_CLOSE" if existing and str(existing.get("side") or "").upper() == "SHORT" else "BUY_TO_OPEN"

        draft = OrderTicketDraft(
            underlying=underlying,
            instrument_key=str(instrument_key or ""),
            expiry=str(expiry or "UNKNOWN"),
            strike=strike,
            option_type="CE" if str(option_type).upper() in {"CALL", "CE"} else "PE",
            intent=intent,
            lots=quantity,
            lot_size=lot_size,
            entry_price=price,
            fair_value_current=price,
            source_scan=source_scan,
            source_model=source_model,
            signal=str(signal or action_up),
            quote_source="compat_place_order",
            quote_timestamp=_now_iso(),
            spot_price=spot_price,
        )
        result = self.submit_basket([draft])
        if not result.get("success"):
            return False, result.get("error", "Order failed")
        if intent in {"SELL_TO_CLOSE", "BUY_TO_CLOSE"}:
            pnl = _safe_float(result["orders"][0].get("pnl"), 0.0) if result.get("orders") else 0.0
            return True, "Order executed", {"pnl": pnl, "actual_return": 0.0, "exit_price": price, "entry_price": price, "omega_prediction_id": omega_prediction_id}
        return True, "Order executed"

    def get_weekly_review(self, *, as_of: Any = None, days: int = 7) -> Dict[str, Any]:
        anchor = _coerce_datetime(as_of) or _coerce_datetime(_now_iso())
        cutoff = anchor - timedelta(days=max(int(days), 1))
        recent = []
        for trade in self.closed_trades:
            closed_at = _coerce_datetime(trade.get("closed_at") or trade.get("timestamp"))
            if closed_at is None:
                continue
            if cutoff <= closed_at <= anchor:
                recent.append(dict(trade))

        recent.sort(key=lambda item: _safe_float(item.get("realized_pnl"), 0.0), reverse=True)
        winners = [trade for trade in recent if _safe_float(trade.get("realized_pnl"), 0.0) > 0]
        losers = [trade for trade in recent if _safe_float(trade.get("realized_pnl"), 0.0) < 0]
        realized_pnl = round(sum(_safe_float(trade.get("realized_pnl"), 0.0) for trade in recent), 2)
        strategy_totals: Dict[str, Dict[str, Any]] = {}
        for trade in recent:
            label = str(trade.get("strategy_label") or "Unlabeled")
            bucket = strategy_totals.setdefault(label, {"strategy_label": label, "trade_count": 0, "realized_pnl": 0.0, "wins": 0})
            bucket["trade_count"] += 1
            pnl = _safe_float(trade.get("realized_pnl"), 0.0)
            bucket["realized_pnl"] += pnl
            if pnl > 0:
                bucket["wins"] += 1

        breakdown = sorted(
            [
                {
                    "strategy_label": label,
                    "trade_count": item["trade_count"],
                    "realized_pnl": round(item["realized_pnl"], 2),
                    "win_rate": round((item["wins"] / max(item["trade_count"], 1)) * 100.0, 2),
                }
                for label, item in strategy_totals.items()
            ],
            key=lambda item: item["realized_pnl"],
            reverse=True,
        )

        learnable = [trade for trade in recent if str(trade.get("omega_prediction_id") or "").strip()]
        applied = [trade for trade in learnable if bool(trade.get("learning_applied"))]

        return {
            "review_trade_count": len(recent),
            "winning_trades": len(winners),
            "losing_trades": len(losers),
            "win_rate": round((len(winners) / max(len(recent), 1)) * 100.0, 2) if recent else 0.0,
            "realized_pnl": realized_pnl,
            "best_trade": max(recent, key=lambda item: _safe_float(item.get("realized_pnl"), 0.0)) if recent else None,
            "worst_trade": min(recent, key=lambda item: _safe_float(item.get("realized_pnl"), 0.0)) if recent else None,
            "strategy_breakdown": breakdown,
            "learnable_trade_count": len(learnable),
            "learning_applied_count": len(applied),
            "recent_trades": recent,
            "as_of": anchor.isoformat(),
            "days": int(days),
        }

    def apply_pending_learning(self, omega_model: Any) -> Dict[str, Any]:
        applied = 0
        errors: List[str] = []
        if omega_model is None:
            return {"applied_count": 0, "errors": ["omega_model_missing"]}
        for trade in self.closed_trades:
            prediction_id = str(trade.get("omega_prediction_id") or "").strip()
            if not prediction_id or bool(trade.get("learning_applied")):
                continue
            entry_price = _safe_float(trade.get("entry_price"), 0.0)
            exit_price = _safe_float(trade.get("exit_price"), 0.0)
            side = str(trade.get("side") or "LONG").upper()
            if entry_price <= 0:
                continue
            actual_return = (exit_price - entry_price) / entry_price if side == "LONG" else (entry_price - exit_price) / entry_price
            try:
                omega_model.learn_from_outcome(prediction_id, actual_return, exit_price)
                trade["learning_applied"] = True
                trade["learning_applied_at"] = _now_iso()
                applied += 1
            except Exception as exc:
                errors.append(str(exc))
        if applied:
            self.save_state()
        return {"applied_count": applied, "errors": errors}
