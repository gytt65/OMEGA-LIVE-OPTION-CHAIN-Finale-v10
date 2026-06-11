"""
Paper-trading log manager for the CE DTE=3-5 short-theta workflow.

Real-time entry/exit commands record actual fills immediately. Bhavcopy model
prices are reconciled later, after the relevant session's bhavcopy exists.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from eval.cost_model import IndiaOptionsCostModel
from eval.exec_aligned_reference import compute_short_call_pnl, load_s4_baseline_metrics


_BASE = Path(__file__).resolve().parent.parent
PAPER_DIR = _BASE / "omega_data" / "paper_trading"
TRADES_FILE = PAPER_DIR / "paper_trades.json"
STATE_FILE = PAPER_DIR / "paper_state.json"

GATE_MIN_TRADES = 30
GATE_MIN_RECONCILED_TRADES = 30
GATE_MIN_SHARPE = 1.0
GATE_MAX_FILL_GAP = 200.0
GATE_MIN_WIN_RATE = 0.55
GATE_MAX_DRAWDOWN_RATIO = 2.0


@dataclass
class SignalRecord:
    signal_date: str
    strike: int
    expiry: str
    option_type: str
    dte: int
    model_close_price: float
    exit_rule: str
    nifty_spot: Optional[float] = None
    exit_rule_source: str = "unknown"
    holiday_resolution_ambiguous: bool = False

    @property
    def moneyness(self) -> float:
        if self.nifty_spot and self.nifty_spot > 0:
            return float(self.strike) / float(self.nifty_spot)
        return 1.0


@dataclass
class EntryRecord:
    entry_date: str
    actual_fill: float
    model_open_price: Optional[float] = None
    fill_gap: Optional[float] = None
    model_price_source: Optional[str] = None
    resolution_error: str = ""

    def __post_init__(self):
        if self.model_open_price is not None and self.fill_gap is None:
            self.fill_gap = round(float(self.model_open_price) - float(self.actual_fill), 4)

    def reconcile(self, model_open_price: float, model_price_source: str, resolution_error: str = "") -> None:
        self.model_open_price = float(model_open_price)
        self.model_price_source = model_price_source
        self.resolution_error = resolution_error
        self.fill_gap = round(self.model_open_price - float(self.actual_fill), 4)


@dataclass
class ExitRecord:
    exit_date: str
    actual_fill: float
    exit_type: str
    model_exit_price: Optional[float] = None
    fill_gap: Optional[float] = None
    model_price_source: Optional[str] = None
    resolution_error: str = ""

    def __post_init__(self):
        if self.model_exit_price is not None and self.fill_gap is None:
            self.fill_gap = round(float(self.model_exit_price) - float(self.actual_fill), 4)

    def reconcile(self, model_exit_price: float, model_price_source: str, resolution_error: str = "") -> None:
        self.model_exit_price = float(model_exit_price)
        self.model_price_source = model_price_source
        self.resolution_error = resolution_error
        self.fill_gap = round(self.model_exit_price - float(self.actual_fill), 4)


@dataclass
class PaperTradeLog:
    trade_id: int
    signal: SignalRecord
    entry: Optional[EntryRecord] = None
    exit: Optional[ExitRecord] = None
    pnl_gross: Optional[float] = None
    pnl_net: Optional[float] = None
    costs: Optional[float] = None
    model_pnl: Optional[float] = None
    notes: str = ""
    status: str = "open"
    manual_override: bool = False
    model_price_source: Optional[str] = None
    resolution_error: str = ""
    exit_rule_source: str = "unknown"
    holiday_resolution_ambiguous: bool = False

    LOT_SIZE = 65

    def __post_init__(self):
        if self.exit_rule_source == "unknown":
            self.exit_rule_source = self.signal.exit_rule_source
        if not self.holiday_resolution_ambiguous:
            self.holiday_resolution_ambiguous = bool(self.signal.holiday_resolution_ambiguous)

    def close_trade(self, exit_record: ExitRecord, notes: str = "") -> None:
        if self.entry is None:
            raise ValueError(f"Trade {self.trade_id}: cannot close without entry.")
        if self.exit is not None:
            raise ValueError(f"Trade {self.trade_id}: already has an exit.")
        gross, net, costs = compute_short_call_pnl(
            float(self.entry.actual_fill),
            float(exit_record.actual_fill),
            self.LOT_SIZE,
            self.entry.entry_date,
            self.signal.moneyness,
        )
        self.exit = exit_record
        self.pnl_gross = gross
        self.pnl_net = net
        self.costs = costs
        self.notes = notes
        self.status = "closed"
        self._refresh_model_fields()

    def _refresh_model_fields(self) -> None:
        if self.entry and self.exit and self.entry.model_open_price is not None and self.exit.model_exit_price is not None:
            _, model_net, _ = compute_short_call_pnl(
                float(self.entry.model_open_price),
                float(self.exit.model_exit_price),
                self.LOT_SIZE,
                self.entry.entry_date,
                self.signal.moneyness,
            )
            self.model_pnl = model_net
            sources = {src for src in (self.entry.model_price_source, self.exit.model_price_source) if src}
            if len(sources) == 1:
                self.model_price_source = next(iter(sources))
            elif len(sources) > 1:
                self.model_price_source = "mixed"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("LOT_SIZE", None)
        return d


def _sharpe(pnls: list[float]) -> float:
    if len(pnls) < 2:
        return float("nan")
    mean = sum(pnls) / len(pnls)
    var = sum((p - mean) ** 2 for p in pnls) / (len(pnls) - 1)
    std = math.sqrt(var) if var > 0 else 0.0
    if std == 0:
        return float("nan")
    return round(mean / std * math.sqrt(62.0), 3)


def _win_rate(pnls: list[float]) -> float:
    if not pnls:
        return float("nan")
    return round(sum(1 for p in pnls if p > 0) / len(pnls), 4)


def _max_drawdown(pnls: list[float]) -> float:
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    return round(max_dd, 2)


def _avg_fill_gap(trades: list[PaperTradeLog]) -> float:
    gaps = []
    for trade in trades:
        if not (trade.entry and trade.exit):
            continue
        if trade.entry.fill_gap is None or trade.exit.fill_gap is None:
            continue
        gaps.append((trade.entry.fill_gap - trade.exit.fill_gap) * trade.LOT_SIZE)
    if not gaps:
        return float("nan")
    return round(sum(gaps) / len(gaps), 2)


class PaperTrader:
    def __init__(self):
        PAPER_DIR.mkdir(parents=True, exist_ok=True)
        self.trades: list[PaperTradeLog] = []
        self._baseline = load_s4_baseline_metrics()
        self._load()

    def _load(self) -> None:
        if not TRADES_FILE.exists():
            return
        raw = json.loads(TRADES_FILE.read_text())
        self.trades = [self._from_dict(item) for item in raw]

    def _save(self) -> None:
        PAPER_DIR.mkdir(parents=True, exist_ok=True)
        TRADES_FILE.write_text(json.dumps([trade.to_dict() for trade in self.trades], indent=2, default=str))
        self._save_state()

    def _save_state(self) -> None:
        status = self.status()
        eligible, reasons = self.gate_check()
        status["last_updated"] = datetime.utcnow().isoformat()
        status["gate_eligible"] = eligible
        status["gate_reasons"] = reasons
        STATE_FILE.write_text(json.dumps(status, indent=2, default=str))

    @staticmethod
    def _from_dict(data: dict) -> PaperTradeLog:
        signal = SignalRecord(**data["signal"])
        entry = EntryRecord(**data["entry"]) if data.get("entry") else None
        exit_record = ExitRecord(**data["exit"]) if data.get("exit") else None
        trade = PaperTradeLog(
            trade_id=data["trade_id"],
            signal=signal,
            entry=entry,
            exit=exit_record,
            pnl_gross=data.get("pnl_gross"),
            pnl_net=data.get("pnl_net"),
            costs=data.get("costs"),
            model_pnl=data.get("model_pnl"),
            notes=data.get("notes", ""),
            status=data.get("status", "open"),
            manual_override=data.get("manual_override", False),
            model_price_source=data.get("model_price_source"),
            resolution_error=data.get("resolution_error", ""),
            exit_rule_source=data.get("exit_rule_source", signal.exit_rule_source),
            holiday_resolution_ambiguous=data.get(
                "holiday_resolution_ambiguous",
                signal.holiday_resolution_ambiguous,
            ),
        )
        trade._refresh_model_fields()
        return trade

    def open_trade(self, signal: SignalRecord, manual_override: bool = False, resolution_error: str = "") -> int:
        trade_id = len(self.trades) + 1
        trade = PaperTradeLog(
            trade_id=trade_id,
            signal=signal,
            manual_override=manual_override,
            resolution_error=resolution_error,
            exit_rule_source=signal.exit_rule_source,
            holiday_resolution_ambiguous=signal.holiday_resolution_ambiguous,
        )
        self.trades.append(trade)
        self._save()
        return trade_id

    def record_entry(self, trade_id: int, entry: EntryRecord) -> None:
        trade = self._get(trade_id)
        if trade.status != "open":
            raise ValueError(f"Trade {trade_id} status={trade.status!r}; expected 'open'.")
        if trade.entry is not None:
            raise ValueError(f"Trade {trade_id} already has an entry record.")
        trade.entry = entry
        trade._refresh_model_fields()
        self._save()

    def reconcile_entry(
        self,
        trade_id: int,
        *,
        model_open_price: float,
        model_price_source: str,
        resolution_error: str = "",
    ) -> PaperTradeLog:
        trade = self._get(trade_id)
        if trade.entry is None:
            raise ValueError(f"Trade {trade_id} has no entry to reconcile.")
        trade.entry.reconcile(model_open_price, model_price_source, resolution_error)
        trade._refresh_model_fields()
        self._save()
        return trade

    def record_exit(self, trade_id: int, exit_record: ExitRecord, notes: str = "") -> PaperTradeLog:
        trade = self._get(trade_id)
        if trade.status != "open":
            raise ValueError(f"Trade {trade_id} status={trade.status!r}; expected 'open'.")
        trade.close_trade(exit_record, notes=notes)
        self._save()
        return trade

    def reconcile_exit(
        self,
        trade_id: int,
        *,
        model_exit_price: float,
        model_price_source: str,
        resolution_error: str = "",
    ) -> PaperTradeLog:
        trade = self._get(trade_id)
        if trade.exit is None:
            raise ValueError(f"Trade {trade_id} has no exit to reconcile.")
        trade.exit.reconcile(model_exit_price, model_price_source, resolution_error)
        trade._refresh_model_fields()
        self._save()
        return trade

    def override_model_pnl(
        self,
        trade_id: int,
        *,
        model_pnl: float,
        model_price_source: str = "manual_override",
    ) -> PaperTradeLog:
        trade = self._get(trade_id)
        trade.model_pnl = round(float(model_pnl), 2)
        trade.model_price_source = model_price_source
        self._save()
        return trade

    def cancel_trade(self, trade_id: int, reason: str = "") -> None:
        trade = self._get(trade_id)
        if trade.status != "open":
            raise ValueError(f"Trade {trade_id} is not open.")
        trade.status = "cancelled"
        trade.notes = reason
        self._save()

    def _get(self, trade_id: int) -> PaperTradeLog:
        for trade in self.trades:
            if trade.trade_id == trade_id:
                return trade
        raise KeyError(f"Trade ID {trade_id} not found.")

    def closed_trades(self) -> list[PaperTradeLog]:
        return [trade for trade in self.trades if trade.status == "closed"]

    def open_trades(self) -> list[PaperTradeLog]:
        return [trade for trade in self.trades if trade.status == "open"]

    def reconciled_trades(self) -> list[PaperTradeLog]:
        return [
            trade for trade in self.closed_trades()
            if trade.entry and trade.exit and trade.entry.fill_gap is not None and trade.exit.fill_gap is not None
        ]

    def status(self) -> dict:
        closed = self.closed_trades()
        actual_pnls = [trade.pnl_net for trade in closed if trade.pnl_net is not None]
        reconciled = self.reconciled_trades()
        model_pnls = [trade.model_pnl for trade in reconciled if trade.model_pnl is not None]

        n_actual = len(actual_pnls)
        win_rate = _win_rate(actual_pnls)
        return {
            "completed_trades": n_actual,
            "open_trades": len(self.open_trades()),
            "total_trades": len(self.trades),
            "reconciled_trades": len(reconciled),
            "closed_unreconciled_trades": len(closed) - len(reconciled),
            "min_reconciled_trades_for_gate": GATE_MIN_RECONCILED_TRADES,
            "reconciled_trades_remaining_for_gate": max(0, GATE_MIN_RECONCILED_TRADES - len(reconciled)),
            "gate_reconciliation_ready": len(reconciled) >= GATE_MIN_RECONCILED_TRADES,
            "total_pnl": round(sum(actual_pnls), 2) if actual_pnls else 0.0,
            "avg_pnl_per_trade": round(sum(actual_pnls) / n_actual, 2) if actual_pnls else 0.0,
            "sharpe": _sharpe(actual_pnls) if n_actual >= 5 else float("nan"),
            "win_rate": win_rate,
            "win_rate_pct": round(win_rate * 100, 1) if not math.isnan(win_rate) else float("nan"),
            "max_drawdown": _max_drawdown(actual_pnls),
            "avg_fill_gap_per_lot": _avg_fill_gap(reconciled),
            "avg_model_pnl": round(sum(model_pnls) / len(model_pnls), 2) if model_pnls else float("nan"),
            "backtest_baseline_sharpe": self._baseline["sharpe"],
            "backtest_baseline_win_rate": self._baseline["win_rate"],
            "backtest_baseline_avg_pnl": self._baseline["avg_pnl"],
            "min_trades_for_gate": GATE_MIN_TRADES,
            "trades_remaining_for_gate": max(0, GATE_MIN_TRADES - n_actual),
        }

    def gate_check(self) -> tuple[bool, list[str]]:
        pnls = [trade.pnl_net for trade in self.closed_trades() if trade.pnl_net is not None]
        reconciled = self.reconciled_trades()
        reasons: list[str] = []
        if len(pnls) < GATE_MIN_TRADES:
            reasons.append(
                f"Insufficient trades: {len(pnls)}/{GATE_MIN_TRADES} completed. "
                f"Need {GATE_MIN_TRADES - len(pnls)} more."
            )
        if len(reconciled) < GATE_MIN_RECONCILED_TRADES:
            reasons.append(
                f"Reconciled trades required: {len(reconciled)}/{GATE_MIN_RECONCILED_TRADES}. "
                f"Need {GATE_MIN_RECONCILED_TRADES - len(reconciled)} more reconciled trades before promotion."
            )
        if len(pnls) < GATE_MIN_TRADES:
            return False, reasons

        sharpe = _sharpe(pnls)
        if math.isnan(sharpe) or sharpe < GATE_MIN_SHARPE:
            reasons.append(f"Sharpe too low: {sharpe:.3f} < {GATE_MIN_SHARPE:.1f}.")

        win_rate = _win_rate(pnls)
        if math.isnan(win_rate) or win_rate < GATE_MIN_WIN_RATE:
            reasons.append(f"Win rate too low: {win_rate*100:.1f}% < {GATE_MIN_WIN_RATE*100:.0f}%.")

        avg_gap = _avg_fill_gap(reconciled)
        if not math.isnan(avg_gap) and avg_gap < -GATE_MAX_FILL_GAP:
            reasons.append(
                f"Fill gap too wide: avg Rs {avg_gap:.0f}/lot "
                f"(limit: Rs -{GATE_MAX_FILL_GAP:.0f}/lot)."
            )

        max_dd = _max_drawdown(pnls)
        dd_limit = GATE_MAX_DRAWDOWN_RATIO * self._baseline["worst_trade"]
        if max_dd > dd_limit:
            reasons.append(
                f"Max drawdown Rs {max_dd:.0f} exceeds "
                f"{GATE_MAX_DRAWDOWN_RATIO:.0f}× backtest worst (Rs {dd_limit:.0f})."
            )
        return len(reasons) == 0, reasons

    def recent_trades(self, n: int = 10) -> list[PaperTradeLog]:
        return self.closed_trades()[-n:]

    def fill_gap_series(self) -> list[dict]:
        result = []
        for trade in self.reconciled_trades():
            result.append(
                {
                    "trade_id": trade.trade_id,
                    "date": trade.entry.entry_date,
                    "entry_gap": round(trade.entry.fill_gap, 2),
                    "exit_gap": round(trade.exit.fill_gap, 2),
                    "total_gap_rs": round((trade.entry.fill_gap - trade.exit.fill_gap) * trade.LOT_SIZE, 2),
                    "pnl_net": trade.pnl_net,
                    "model_pnl": trade.model_pnl,
                }
            )
        return result
