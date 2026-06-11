"""
Manual backtest-to-learning loop for OMEGA.

This module keeps backtest learning opt-in and auditable:
1) extract supervised rows from a finished backtest run
2) append rows into a persistent learning pool
3) retrain OMEGA's ML corrector with anti-overfitting gates
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


DEFAULT_OUTPUT_ROOT = "omega_data"
POOL_SUBDIR = "backtest"
RUNS_FILE = "runs.jsonl"
POOL_FILE = "learning_pool.parquet"
REPORTS_SUBDIR = "training_reports"

POOL_DEDUP_KEYS = ["run_id", "timestamp", "strike_price", "option_type"]

POOL_COLUMNS = [
    "run_id",
    "run_ts",
    "source_mode",
    "is_synthetic",
    "model_version",
    "instrument_key",
    "timestamp",
    "expiry_date",
    "strike_price",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "open_interest",
    "underlying_spot_price",
    "spot",
    "rv_20",
    "model_fair_value",
    "residual_label",
    "spread_pct",
    "run_omega_sharpe",
    "run_omega_win_rate",
    "run_omega_max_drawdown_pct",
]


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
        if np.isfinite(out):
            return out
    except Exception:
        pass
    return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except Exception:
        return int(default)


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _parse_ts(value: Any) -> pd.Timestamp:
    out = pd.to_datetime(value, utc=True, errors="coerce")
    if isinstance(out, pd.Timestamp) and not pd.isna(out):
        return out
    return _utc_now()


def _output_paths(output_root: str = DEFAULT_OUTPUT_ROOT) -> Dict[str, Path]:
    root = Path(str(output_root) or DEFAULT_OUTPUT_ROOT)
    bt_dir = root / POOL_SUBDIR
    reports_dir = bt_dir / REPORTS_SUBDIR
    return {
        "output_root": root,
        "bt_dir": bt_dir,
        "pool_path": bt_dir / POOL_FILE,
        "runs_path": bt_dir / RUNS_FILE,
        "reports_dir": reports_dir,
        "model_path": root / "pricing_model.joblib",
        "backups_dir": root / "models" / "backups",
    }


def _ensure_dirs(output_root: str = DEFAULT_OUTPUT_ROOT) -> Dict[str, Path]:
    paths = _output_paths(output_root)
    paths["bt_dir"].mkdir(parents=True, exist_ok=True)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)
    return paths


def _empty_pool_df() -> pd.DataFrame:
    return pd.DataFrame(columns=POOL_COLUMNS)


def _normalize_pool_df(df_like: Any) -> pd.DataFrame:
    if not isinstance(df_like, pd.DataFrame) or df_like.empty:
        return _empty_pool_df()

    df = df_like.copy()

    rename_map = {}
    if "spot_price" in df.columns and "underlying_spot_price" not in df.columns:
        rename_map["spot_price"] = "underlying_spot_price"
    if "market_price" in df.columns and "close" not in df.columns:
        rename_map["market_price"] = "close"
    if "fair_value" in df.columns and "model_fair_value" not in df.columns:
        rename_map["fair_value"] = "model_fair_value"
    if rename_map:
        df = df.rename(columns=rename_map)

    defaults: Dict[str, Any] = {
        "run_id": "",
        "run_ts": pd.NaT,
        "source_mode": "unknown",
        "is_synthetic": False,
        "model_version": "unknown",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "timestamp": pd.NaT,
        "expiry_date": "",
        "strike_price": np.nan,
        "option_type": "",
        "open": 0.0,
        "high": 0.0,
        "low": 0.0,
        "close": 0.0,
        "volume": 0.0,
        "open_interest": 0.0,
        "underlying_spot_price": np.nan,
        "spot": np.nan,
        "rv_20": np.nan,
        "model_fair_value": np.nan,
        "residual_label": np.nan,
        "spread_pct": np.nan,
        "run_omega_sharpe": np.nan,
        "run_omega_win_rate": np.nan,
        "run_omega_max_drawdown_pct": np.nan,
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    df["run_id"] = df["run_id"].astype(str).str.strip()
    df["source_mode"] = df["source_mode"].astype(str)
    df["model_version"] = df["model_version"].astype(str)
    df["instrument_key"] = df["instrument_key"].astype(str)
    df["option_type"] = df["option_type"].astype(str).str.upper().str.strip()
    df["is_synthetic"] = df["is_synthetic"].astype(bool)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["run_ts"] = pd.to_datetime(df["run_ts"], utc=True, errors="coerce")
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    df["expiry_date"] = df["expiry_date"].fillna("")

    numeric_cols = [
        "strike_price",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "open_interest",
        "underlying_spot_price",
        "spot",
        "rv_20",
        "model_fair_value",
        "residual_label",
        "spread_pct",
        "run_omega_sharpe",
        "run_omega_win_rate",
        "run_omega_max_drawdown_pct",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["run_id"] != ""]
    df = df[df["option_type"].isin({"CE", "PE"})]
    df = df.dropna(subset=["timestamp", "strike_price", "close", "model_fair_value", "residual_label"])
    df = df[df["strike_price"] > 0]
    df = df[df["close"] > 0]
    df = df[np.isfinite(df["residual_label"])]
    if df.empty:
        return _empty_pool_df()

    return df[POOL_COLUMNS].sort_values(["timestamp", "strike_price", "option_type"]).reset_index(drop=True)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            if isinstance(payload, dict):
                out.append(payload)
    return out


def _read_pool(path: Path) -> pd.DataFrame:
    if not path.exists():
        return _empty_pool_df()
    try:
        raw = pd.read_parquet(path)
    except Exception:
        return _empty_pool_df()
    return _normalize_pool_df(raw)


def _snapshot_timestamp(snap: Any, default_start: pd.Timestamp, idx: int) -> pd.Timestamp:
    raw = getattr(snap, "date", None)
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    if isinstance(ts, pd.Timestamp) and not pd.isna(ts):
        return ts
    day_idx = _safe_int(getattr(snap, "day", idx), idx)
    return default_start + pd.Timedelta(days=day_idx)


def _snapshot_expiry_date(snap: Any, ts: pd.Timestamp) -> pd.Timestamp:
    raw = getattr(snap, "expiry_date", None)
    ex = pd.to_datetime(raw, utc=True, errors="coerce")
    if isinstance(ex, pd.Timestamp) and not pd.isna(ex):
        return ex
    return ts + pd.Timedelta(days=7)


def _time_to_expiry_years(ts: pd.Timestamp, ex: pd.Timestamp) -> float:
    delta = (ex - ts).total_seconds()
    return max(delta / (365.0 * 24 * 3600.0), 1.0 / 365.0)


def _pick_target_strikes(all_strikes: Iterable[float], spot: float, max_strikes_per_day: int) -> List[float]:
    strikes = sorted(float(x) for x in all_strikes if np.isfinite(_safe_float(x, np.nan)))
    if not strikes:
        return []
    max_window = max(1, int(max_strikes_per_day))
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - float(spot)))
    half = max_window // 2
    left = max(0, atm_idx - half)
    right = min(len(strikes), left + max_window)
    left = max(0, right - max_window)
    return strikes[left:right]


def _normalize_direction_hit(value: Any) -> float:
    hit = _safe_float(value, np.nan)
    if not np.isfinite(hit):
        return 0.0
    if hit > 1.0:
        hit /= 100.0
    return float(np.clip(hit, 0.0, 1.0))


def _get_omega_pricer(backtest_payload: Dict[str, Any]) -> Tuple[Optional[Any], str, Optional[str]]:
    try:
        from nirv_model import NIRVModel  # noqa: WPS433
        from omega_model import OMEGAModel  # noqa: WPS433
    except Exception as exc:
        return None, "unknown", f"OMEGA imports failed: {exc}"

    n_paths = max(500, _safe_int(backtest_payload.get("n_paths", 1200), 1200))
    n_bootstrap = max(50, _safe_int(backtest_payload.get("n_bootstrap", 120), 120))
    risk_free_rate = _safe_float(backtest_payload.get("risk_free_rate", 0.065), 0.065)
    dividend_yield = _safe_float(backtest_payload.get("dividend_yield", 0.012), 0.012)

    try:
        nirv = NIRVModel(n_paths=n_paths, n_bootstrap=n_bootstrap)
        omega = OMEGAModel(nirv_model=nirv)
    except Exception as exc:
        return None, "unknown", f"OMEGA init failed: {exc}"

    model_version = (
        str(getattr(omega, "model_version", "")).strip()
        or str(getattr(omega, "version", "")).strip()
        or "omega"
    )

    def _price(
        *,
        spot: float,
        strike: float,
        T: float,
        option_type: str,
        market_price: float,
        india_vix: float,
        fii_net: float,
        dii_net: float,
        pcr_oi: float,
        returns_30d: np.ndarray,
    ) -> float:
        out = omega.price_option(
            spot=float(spot),
            strike=float(strike),
            T=float(T),
            r=float(risk_free_rate),
            q=float(dividend_yield),
            option_type=str(option_type),
            market_price=float(market_price),
            india_vix=float(india_vix),
            fii_net_flow=float(fii_net),
            dii_net_flow=float(dii_net),
            days_to_rbi=15,
            pcr_oi=float(pcr_oi),
            returns_30d=returns_30d,
        )
        return _safe_float(getattr(out, "fair_value", np.nan), np.nan)

    return _price, model_version, None


def extract_learning_rows(backtest_payload: Dict[str, Any], source_mode: str) -> pd.DataFrame:
    """
    Extract supervised rows from a completed backtest payload.

    Returns a canonical DataFrame with residual labels for OMEGA retraining.
    """
    payload = backtest_payload if isinstance(backtest_payload, dict) else {}
    snapshots = payload.get("snapshots") or []
    if not snapshots:
        return _empty_pool_df()

    run_ts = _parse_ts(payload.get("run_ts"))
    run_id = str(payload.get("run_id") or run_ts.strftime("%Y%m%dT%H%M%S%f")).strip()
    src_mode = str(source_mode or payload.get("source_mode") or "unknown")
    src_mode_l = src_mode.lower()
    is_synthetic = bool("synthetic" in src_mode_l)
    instrument_key = str(payload.get("instrument_key") or "NSE_INDEX|Nifty 50")
    max_strikes_per_day = max(3, min(_safe_int(payload.get("max_strikes_per_day", 10), 10), 30))

    all_results = payload.get("all_results", {})
    omega_metrics = {}
    if isinstance(all_results, dict):
        omega_metrics = ((all_results.get("omega") or {}).get("metrics") or {}) if "omega" in all_results else {}

    run_omega_sharpe = _safe_float(omega_metrics.get("sharpe"), np.nan)
    run_omega_win_rate = _safe_float(omega_metrics.get("win_rate"), np.nan)
    run_omega_max_dd = _safe_float(omega_metrics.get("max_drawdown_pct"), np.nan)

    price_fn, model_version, err = _get_omega_pricer(payload)
    if price_fn is None:
        return _empty_pool_df()

    rows: List[Dict[str, Any]] = []
    for idx, snap in enumerate(snapshots):
        spot = _safe_float(getattr(snap, "spot", np.nan), np.nan)
        if not np.isfinite(spot) or spot <= 0:
            continue

        ts = _snapshot_timestamp(snap, run_ts, idx)
        expiry_ts = _snapshot_expiry_date(snap, ts)
        T = _time_to_expiry_years(ts, expiry_ts)
        india_vix = _safe_float(getattr(snap, "india_vix", 15.0), 15.0)
        fii_net = _safe_float(getattr(snap, "fii_net", 0.0), 0.0)
        dii_net = _safe_float(getattr(snap, "dii_net", 0.0), 0.0)
        pcr_oi = _safe_float(getattr(snap, "pcr_oi", 1.0), 1.0)
        returns_30d = np.asarray(getattr(snap, "returns_30d", []), dtype=float)
        if returns_30d.size == 0:
            returns_30d = np.zeros(30, dtype=float)

        ce_map = dict(getattr(snap, "option_prices_ce", {}) or {})
        pe_map = dict(getattr(snap, "option_prices_pe", {}) or {})
        all_strikes = sorted(set(ce_map.keys()) | set(pe_map.keys()))
        target_strikes = _pick_target_strikes(all_strikes, spot=spot, max_strikes_per_day=max_strikes_per_day)

        bid_ce = dict(getattr(snap, "bid_prices_ce", {}) or {})
        ask_ce = dict(getattr(snap, "ask_prices_ce", {}) or {})
        bid_pe = dict(getattr(snap, "bid_prices_pe", {}) or {})
        ask_pe = dict(getattr(snap, "ask_prices_pe", {}) or {})

        for strike in target_strikes:
            for option_type in ("CE", "PE"):
                if option_type == "CE":
                    market_price = _safe_float(ce_map.get(strike), np.nan)
                    bid = _safe_float(bid_ce.get(strike), market_price * 0.995)
                    ask = _safe_float(ask_ce.get(strike), market_price * 1.005)
                else:
                    market_price = _safe_float(pe_map.get(strike), np.nan)
                    bid = _safe_float(bid_pe.get(strike), market_price * 0.995)
                    ask = _safe_float(ask_pe.get(strike), market_price * 1.005)

                if not np.isfinite(market_price) or market_price <= 0:
                    continue

                mid = (bid + ask) / 2.0 if np.isfinite(bid) and np.isfinite(ask) else market_price
                spread_pct = abs(ask - bid) / max(abs(mid), 1e-6)
                if np.isfinite(spread_pct) and spread_pct > 0.35:
                    continue

                try:
                    fair_value = price_fn(
                        spot=spot,
                        strike=float(strike),
                        T=T,
                        option_type=option_type,
                        market_price=market_price,
                        india_vix=india_vix,
                        fii_net=fii_net,
                        dii_net=dii_net,
                        pcr_oi=pcr_oi,
                        returns_30d=returns_30d,
                    )
                except Exception:
                    continue

                if not np.isfinite(fair_value) or fair_value <= 0:
                    continue

                residual = (market_price - fair_value) / max(fair_value, 1e-6)
                if not np.isfinite(residual):
                    continue

                rows.append(
                    {
                        "run_id": run_id,
                        "run_ts": run_ts,
                        "source_mode": src_mode,
                        "is_synthetic": is_synthetic,
                        "model_version": model_version,
                        "instrument_key": instrument_key,
                        "timestamp": ts,
                        "expiry_date": expiry_ts,
                        "strike_price": float(strike),
                        "option_type": option_type,
                        "open": market_price,
                        "high": market_price,
                        "low": market_price,
                        "close": market_price,
                        "volume": 0.0,
                        "open_interest": 0.0,
                        "underlying_spot_price": spot,
                        "spot": spot,
                        "rv_20": max(india_vix / 100.0, 0.01),
                        "model_fair_value": float(fair_value),
                        "residual_label": float(residual),
                        "spread_pct": float(spread_pct) if np.isfinite(spread_pct) else np.nan,
                        "run_omega_sharpe": run_omega_sharpe,
                        "run_omega_win_rate": run_omega_win_rate,
                        "run_omega_max_drawdown_pct": run_omega_max_dd,
                    }
                )

    if not rows:
        return _empty_pool_df()
    out = pd.DataFrame(rows)
    out = _normalize_pool_df(out)
    out = out.drop_duplicates(subset=POOL_DEDUP_KEYS, keep="last").reset_index(drop=True)
    return out


def append_learning_pool(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Append extracted rows into omega_data/backtest/learning_pool.parquet.
    Also writes one run summary per run_id into runs.jsonl.
    """
    paths = _ensure_dirs(DEFAULT_OUTPUT_ROOT)
    incoming = _normalize_pool_df(df)
    if incoming.empty:
        return {
            "ok": False,
            "message": "No valid rows to append.",
            "rows_incoming": 0,
            "rows_added": 0,
            "rows_total": int(len(_read_pool(paths["pool_path"]))),
            "pool_path": str(paths["pool_path"]),
            "runs_path": str(paths["runs_path"]),
            "runs_added": 0,
        }

    existing = _read_pool(paths["pool_path"])
    merged = pd.concat([existing, incoming], ignore_index=True) if not existing.empty else incoming.copy()
    before = 0 if existing.empty else len(existing)
    merged = merged.drop_duplicates(subset=POOL_DEDUP_KEYS, keep="last").sort_values("timestamp").reset_index(drop=True)
    merged.to_parquet(paths["pool_path"], index=False)
    rows_added = int(len(merged) - before)

    run_entries = _read_jsonl(paths["runs_path"])
    existing_run_ids = {str(r.get("run_id")) for r in run_entries}
    runs_added = 0
    with paths["runs_path"].open("a", encoding="utf-8") as f:
        for run_id, grp in incoming.groupby("run_id"):
            rid = str(run_id).strip()
            if not rid or rid in existing_run_ids:
                continue
            row0 = grp.iloc[0]
            record = {
                "run_id": rid,
                "run_ts": str(pd.to_datetime(row0.get("run_ts"), utc=True, errors="coerce")),
                "source_mode": str(row0.get("source_mode", "unknown")),
                "is_synthetic": bool(row0.get("is_synthetic", False)),
                "rows_saved": int(len(grp)),
                "omega_sharpe": _safe_float(row0.get("run_omega_sharpe"), np.nan),
                "omega_win_rate": _safe_float(row0.get("run_omega_win_rate"), np.nan),
                "omega_max_drawdown_pct": _safe_float(row0.get("run_omega_max_drawdown_pct"), np.nan),
                "saved_at": datetime.now(tz=timezone.utc).isoformat(),
            }
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            existing_run_ids.add(rid)
            runs_added += 1

    return {
        "ok": True,
        "rows_incoming": int(len(incoming)),
        "rows_added": rows_added,
        "rows_total": int(len(merged)),
        "pool_path": str(paths["pool_path"]),
        "runs_path": str(paths["runs_path"]),
        "runs_added": int(runs_added),
    }


def _aggregate_omega_run_context(allow_synthetic: bool) -> Dict[str, float]:
    paths = _output_paths(DEFAULT_OUTPUT_ROOT)
    runs = _read_jsonl(paths["runs_path"])
    if not runs:
        return {
            "signal_hit_rate": 0.5,
            "sharpe": 0.0,
            "max_drawdown_pct": 100.0,
        }

    filtered = []
    for r in runs:
        if not allow_synthetic and bool(r.get("is_synthetic", False)):
            continue
        sharpe = _safe_float(r.get("omega_sharpe"), np.nan)
        win_rate = _safe_float(r.get("omega_win_rate"), np.nan)
        max_dd = _safe_float(r.get("omega_max_drawdown_pct"), np.nan)
        if np.isfinite(sharpe) or np.isfinite(win_rate) or np.isfinite(max_dd):
            filtered.append({"sharpe": sharpe, "win_rate": win_rate, "max_dd": max_dd})

    if not filtered:
        return {
            "signal_hit_rate": 0.5,
            "sharpe": 0.0,
            "max_drawdown_pct": 100.0,
        }

    sharpe_vals = np.array([x["sharpe"] for x in filtered], dtype=float)
    win_vals = np.array([x["win_rate"] for x in filtered], dtype=float)
    dd_vals = np.array([x["max_dd"] for x in filtered], dtype=float)

    sharpe = float(np.nanmean(sharpe_vals)) if np.isfinite(sharpe_vals).any() else 0.0
    signal_hit = float(np.nanmean(win_vals)) if np.isfinite(win_vals).any() else 50.0
    max_dd = float(np.nanmean(dd_vals)) if np.isfinite(dd_vals).any() else 100.0
    signal_hit = signal_hit / 100.0 if signal_hit > 1.0 else signal_hit

    return {
        "signal_hit_rate": float(np.clip(signal_hit, 0.0, 1.0)),
        "sharpe": sharpe,
        "max_drawdown_pct": float(np.clip(max_dd, 0.0, 100.0)),
    }


def _normalize_sharpe(sharpe: float) -> float:
    s = float(np.clip(sharpe, -5.0, 5.0))
    return float(np.clip(0.5 + 0.5 * np.tanh(s / 2.0), 0.0, 1.0))


def _normalize_mae(mae: float) -> float:
    m = max(float(mae), 0.0)
    return float(1.0 / (1.0 + m))


def _balanced_score(metrics: Optional[Dict[str, Any]], context: Dict[str, float]) -> Optional[float]:
    if not isinstance(metrics, dict):
        return None
    mae = _safe_float(metrics.get("mae"), np.nan)
    if not np.isfinite(mae):
        return None
    hit = _normalize_direction_hit(metrics.get("direction_hit_rate"))
    sharpe_norm = _normalize_sharpe(_safe_float(context.get("sharpe"), 0.0))
    draw_score = 1.0 - float(np.clip(_safe_float(context.get("max_drawdown_pct"), 100.0) / 100.0, 0.0, 1.0))
    return float(0.35 * _normalize_mae(mae) + 0.25 * hit + 0.20 * sharpe_norm + 0.20 * draw_score)


def _load_historical_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()
    if "residual_label" not in df.columns:
        return pd.DataFrame()
    return df[np.isfinite(pd.to_numeric(df["residual_label"], errors="coerce"))].copy()


def _train_with_historical_learning(labeled_df: pd.DataFrame, config: Any) -> Dict[str, Any]:
    from historical_learning import train_or_update_ml_corrector  # noqa: WPS433

    return train_or_update_ml_corrector(labeled_df, config)


def train_omega_from_pool(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Retrain OMEGA ML corrector from learning_pool with anti-overfitting gating.
    """
    cfg = dict(config or {})
    output_root = str(cfg.get("output_root") or DEFAULT_OUTPUT_ROOT)
    model_path = str(cfg.get("model_path") or (Path(output_root) / "pricing_model.joblib"))
    allow_synthetic = bool(cfg.get("allow_synthetic", False))
    include_historical = bool(cfg.get("include_historical", True))
    min_rows = max(1, _safe_int(cfg.get("min_rows", 120), 120))
    walk_forward_splits = max(1, _safe_int(cfg.get("walk_forward_splits", 3), 3))
    mae_tolerance_pct = max(0.0, _safe_float(cfg.get("mae_tolerance_pct", 2.0), 2.0))

    paths = _ensure_dirs(output_root)
    pool_df = _read_pool(paths["pool_path"])

    rows_total = int(len(pool_df))
    rows_synthetic = int(pool_df["is_synthetic"].sum()) if not pool_df.empty else 0
    rows_real = int(rows_total - rows_synthetic)
    synth_ratio = float(rows_synthetic / rows_total) if rows_total > 0 else 0.0

    warnings: List[str] = []
    if rows_total == 0:
        return {
            "trained": False,
            "message": "Learning pool is empty.",
            "pool_health": {
                "rows_total": 0,
                "rows_real": 0,
                "rows_synthetic": 0,
                "synthetic_ratio": 0.0,
            },
            "warnings": warnings,
        }

    if synth_ratio > 0.6:
        warnings.append("Learning pool is synthetic-heavy (>60%).")

    train_df = pool_df.copy()
    if not allow_synthetic:
        train_df = train_df[~train_df["is_synthetic"]].copy()

    if len(train_df) < min_rows:
        warnings.append(f"Pool rows below minimum threshold ({len(train_df)} < {min_rows}).")
        return {
            "trained": False,
            "message": "Not enough rows to retrain.",
            "pool_health": {
                "rows_total": rows_total,
                "rows_real": rows_real,
                "rows_synthetic": rows_synthetic,
                "synthetic_ratio": synth_ratio,
            },
            "rows_train_input": int(len(train_df)),
            "warnings": warnings,
        }

    train_df = train_df.copy()
    if "instrument_key" not in train_df.columns:
        train_df["instrument_key"] = "NSE_INDEX|Nifty 50"
    if "close" not in train_df.columns and "market_price" in train_df.columns:
        train_df["close"] = train_df["market_price"]
    if "open_interest" not in train_df.columns:
        train_df["open_interest"] = 0.0
    if "underlying_spot_price" not in train_df.columns:
        train_df["underlying_spot_price"] = train_df.get("spot", np.nan)

    merged = train_df.copy()
    historical_features_path = Path(
        str(cfg.get("historical_features_path") or (Path(output_root) / "historical" / "processed" / "features.parquet"))
    )
    hist_rows = 0
    if include_historical:
        hist_df = _load_historical_features(historical_features_path)
        hist_rows = int(len(hist_df))
        if not hist_df.empty:
            merged = pd.concat([hist_df, merged], ignore_index=True, sort=False)

    merged["timestamp"] = pd.to_datetime(merged.get("timestamp"), utc=True, errors="coerce")
    merged = merged.dropna(subset=["timestamp"])
    dedup_keys = [k for k in ["instrument_key", "timestamp", "strike_price", "option_type"] if k in merged.columns]
    if dedup_keys:
        merged = merged.drop_duplicates(subset=dedup_keys, keep="last")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    from historical_learning import HistoricalLearningConfig  # noqa: WPS433

    hl_cfg = HistoricalLearningConfig(
        output_root=str(output_root),
        model_path=str(model_path),
        walk_forward_splits=int(walk_forward_splits),
        rollback_on_degradation=True,
        degradation_tolerance_pct=float(mae_tolerance_pct),
        train_model=True,
    )
    training = _train_with_historical_learning(merged, hl_cfg)

    baseline_metrics = training.get("baseline_metrics") if isinstance(training, dict) else None
    candidate_metrics = training.get("candidate_metrics") if isinstance(training, dict) else None

    context = _aggregate_omega_run_context(allow_synthetic=allow_synthetic)
    baseline_score = _balanced_score(baseline_metrics, context)
    candidate_score = _balanced_score(candidate_metrics, context)

    b_mae = _safe_float((baseline_metrics or {}).get("mae"), np.nan)
    c_mae = _safe_float((candidate_metrics or {}).get("mae"), np.nan)
    mae_guard_passed = True
    mae_threshold = None
    if np.isfinite(b_mae) and np.isfinite(c_mae):
        mae_threshold = b_mae * (1.0 + mae_tolerance_pct / 100.0)
        mae_guard_passed = bool(c_mae <= mae_threshold)

    training_promoted = None
    if isinstance(training, dict) and "promoted" in training:
        training_promoted = bool(training.get("promoted"))

    if training_promoted is not None:
        promote = training_promoted
    elif baseline_score is None and candidate_score is not None:
        promote = bool(mae_guard_passed)
    elif baseline_score is not None and candidate_score is not None:
        promote = bool(candidate_score > baseline_score and mae_guard_passed)
    else:
        promote = False

    rolled_back = bool(training.get("rolled_back")) if isinstance(training, dict) else False
    backup_model_path = str(training.get("backup_model_path") or "")
    if not promote and not rolled_back and backup_model_path and Path(backup_model_path).exists():
        try:
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_model_path, model_path)
            rolled_back = True
        except Exception:
            rolled_back = False

    if isinstance(training, dict):
        training["rolled_back"] = bool(rolled_back)

    report = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "trained": bool(training.get("trained", False)) if isinstance(training, dict) else False,
        "config": {
            "output_root": output_root,
            "model_path": model_path,
            "allow_synthetic": allow_synthetic,
            "include_historical": include_historical,
            "min_rows": min_rows,
            "walk_forward_splits": walk_forward_splits,
            "mae_tolerance_pct": mae_tolerance_pct,
        },
        "pool_health": {
            "rows_total": rows_total,
            "rows_real": rows_real,
            "rows_synthetic": rows_synthetic,
            "synthetic_ratio": synth_ratio,
        },
        "rows_train_input": int(len(train_df)),
        "rows_train_merged": int(len(merged)),
        "rows_historical_added": hist_rows,
        "run_context": context,
        "balanced_gate": {
            "baseline_score": baseline_score,
            "candidate_score": candidate_score,
            "promoted": bool(promote and not rolled_back),
            "mae_guard_passed": bool(mae_guard_passed),
            "mae_threshold": mae_threshold,
        },
        "training": training,
        "warnings": warnings,
        "artifacts": {
            "pool_path": str(paths["pool_path"]),
            "runs_path": str(paths["runs_path"]),
            "model_path": str(model_path),
            "backup_model_path": backup_model_path or None,
        },
    }

    report_ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = paths["reports_dir"] / f"report_{report_ts}.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    report["artifacts"]["training_report_path"] = str(report_path)
    return report


def get_latest_training_report_path(output_root: str = DEFAULT_OUTPUT_ROOT) -> Optional[str]:
    paths = _output_paths(output_root)
    if not paths["reports_dir"].exists():
        return None
    reports = sorted(paths["reports_dir"].glob("report_*.json"), key=lambda p: p.stat().st_mtime)
    if not reports:
        return None
    return str(reports[-1])


def get_pool_health(output_root: str = DEFAULT_OUTPUT_ROOT) -> Dict[str, Any]:
    paths = _ensure_dirs(output_root)
    pool_df = _read_pool(paths["pool_path"])

    rows_total = int(len(pool_df))
    rows_synthetic = int(pool_df["is_synthetic"].sum()) if rows_total > 0 else 0
    rows_real = int(rows_total - rows_synthetic)
    pct_real = float(rows_real / rows_total * 100.0) if rows_total > 0 else 0.0

    runs = _read_jsonl(paths["runs_path"])
    latest_run_ts = None
    if runs:
        try:
            latest_run_ts = max(
                pd.to_datetime(r.get("run_ts"), utc=True, errors="coerce") for r in runs
            )
            if pd.isna(latest_run_ts):
                latest_run_ts = None
            else:
                latest_run_ts = str(latest_run_ts)
        except Exception:
            latest_run_ts = None

    latest_report_path = get_latest_training_report_path(output_root)
    latest_retrain_at = None
    if latest_report_path:
        try:
            with Path(latest_report_path).open("r", encoding="utf-8") as f:
                payload = json.load(f)
            latest_retrain_at = payload.get("generated_at")
        except Exception:
            latest_retrain_at = None

    return {
        "rows_total": rows_total,
        "rows_real": rows_real,
        "rows_synthetic": rows_synthetic,
        "pct_real": pct_real,
        "latest_run_ts": latest_run_ts,
        "latest_retrain_at": latest_retrain_at,
        "latest_report_path": latest_report_path,
        "pool_path": str(paths["pool_path"]),
        "runs_path": str(paths["runs_path"]),
        "active_model_path": str(paths["model_path"]),
    }


def rollback_to_last_stable(output_root: str = DEFAULT_OUTPUT_ROOT, model_path: Optional[str] = None) -> Dict[str, Any]:
    paths = _output_paths(output_root)
    target_model_path = Path(model_path) if model_path else paths["model_path"]
    backup_dir = paths["backups_dir"]
    if not backup_dir.exists():
        return {"ok": False, "message": "No backup directory found.", "model_path": str(target_model_path)}

    backups = sorted(backup_dir.glob("pricing_model_*.joblib"), key=lambda p: p.stat().st_mtime)
    if not backups:
        return {"ok": False, "message": "No backup model found.", "model_path": str(target_model_path)}

    latest = backups[-1]
    try:
        target_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latest, target_model_path)
        return {
            "ok": True,
            "message": "Rollback successful.",
            "backup_used": str(latest),
            "model_path": str(target_model_path),
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Rollback failed: {exc}",
            "backup_used": str(latest),
            "model_path": str(target_model_path),
        }
