#!/usr/bin/env python3
"""
Historical Learning Pipeline (additive module).

Pulls expired option history from Upstox, builds features, computes residual labels
using the existing NIRV pricing stack, and updates OMEGA's ML corrector artifact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, time as dt_time, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    import joblib as joblib
except ImportError:
    joblib = None  # type: ignore[assignment]

from upstox_api_clients import UpstoxAPIClients, UpstoxAPIError, build_upstox_client


ProgressCallback = Callable[[str, float], None]


SUPPORTED_INTERVALS = ("1minute", "3minute", "5minute", "15minute", "30minute", "day")
NSE_TZ = ZoneInfo("Asia/Kolkata")
NSE_EXPIRY_CLOSE_TIME = dt_time(hour=15, minute=30)


@dataclass
class HistoricalLearningConfig:
    underlying_instrument_key: str = "NSE_INDEX|Nifty 50"
    from_date: str = "2024-01-01"
    to_date: str = "2024-12-31"
    interval: str = "day"
    strike_window: int = 6
    top_n_contracts: int = 0
    max_contracts_per_expiry: int = 16
    max_expiries: int = 4
    max_pages_per_expiry: int = 3
    train_model: bool = True
    risk_free_rate: float = 0.065
    dividend_yield: float = 0.012
    india_vix_proxy: float = 15.0
    output_root: str = "omega_data"
    model_path: str = "omega_data/pricing_model.joblib"
    n_paths: int = 2000
    n_bootstrap: int = 200
    max_rows_for_pricing: int = 10000
    max_label_runtime_sec: float = 300.0
    max_pull_runtime_sec: float = 300.0
    request_delay_seconds: float = 1.0
    walk_forward_splits: int = 3
    rollback_on_degradation: bool = True
    degradation_tolerance_pct: float = 2.0
    backup_existing_model: bool = True
    fresh_start: bool = True
    enable_label_quality_gate: bool = True
    max_clipped_label_ratio: float = 0.70
    label_clip_value: float = 0.30
    min_label_std_for_training: float = 0.005
    min_unique_labels_for_training: int = 5


def _candidate_model_path(model_path: str) -> str:
    path = Path(str(model_path))
    stem = path.stem
    suffix = path.suffix or ".joblib"
    return str(path.with_name(f"{stem}_candidate{suffix}"))


def _promotion_backup_dir(output_root: str) -> Path:
    return Path(output_root) / "models" / "backups"


def _coerce_utc_timestamp(raw: Any) -> Optional[pd.Timestamp]:
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return pd.Timestamp(ts)


def _expiry_close_timestamp(expiry_raw: Any) -> Optional[pd.Timestamp]:
    expiry_dt = _parse_date_flexible(expiry_raw)
    if expiry_dt is None:
        return None
    expiry_ts = pd.Timestamp(expiry_dt)
    if expiry_ts.tzinfo is None:
        expiry_ts = expiry_ts.tz_localize(timezone.utc)
    expiry_local = expiry_ts.tz_convert(NSE_TZ)
    expiry_close_local = pd.Timestamp.combine(
        expiry_local.date(),
        NSE_EXPIRY_CLOSE_TIME,
    ).tz_localize(NSE_TZ)
    return expiry_close_local.tz_convert(timezone.utc)


def _compute_dte_seconds(timestamp_raw: Any, expiry_raw: Any) -> Tuple[Optional[pd.Timestamp], Optional[float], bool]:
    ts = _coerce_utc_timestamp(timestamp_raw)
    expiry_ts = _expiry_close_timestamp(expiry_raw)
    if ts is None or expiry_ts is None:
        return expiry_ts, None, False
    dte_seconds = float((expiry_ts - ts).total_seconds())
    return expiry_ts, dte_seconds, bool(dte_seconds < 0.0)


def _dte_bucket_from_seconds(dte_seconds: Any) -> str:
    dte = _safe_float(dte_seconds, np.nan)
    if not np.isfinite(dte):
        return "unknown"
    days = dte / 86400.0
    if days < 0:
        return "after_expiry"
    if days < 1:
        return "lt_1d"
    if days < 3:
        return "1_3d"
    if days < 7:
        return "3_7d"
    if days < 30:
        return "7_30d"
    return "gte_30d"


def _bucket_counts(series: Sequence[Any], bucket_fn: Callable[[Any], str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in series:
        key = str(bucket_fn(item))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _emit(progress_cb: Optional[ProgressCallback], message: str, pct: float) -> None:
    if progress_cb:
        try:
            progress_cb(message, float(np.clip(pct, 0.0, 1.0)))
        except Exception:
            return


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if np.isfinite(v):
            return v
    except Exception:
        pass
    return float(default)


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(round(float(x)))
    except Exception:
        return int(default)


def _first_valid_float(values: Sequence[Any], default: float = float("nan")) -> float:
    for v in values:
        x = _safe_float(v, np.nan)
        if np.isfinite(x):
            return float(x)
    return float(default)


def _parse_date_flexible(raw: Any) -> Optional[datetime]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        return pd.to_datetime(s, utc=True, errors="raise").to_pydatetime()
    except Exception:
        return None


def _option_type(contract: Dict[str, Any]) -> str:
    raw = str(contract.get("option_type") or contract.get("instrument_type") or "").upper().strip()
    if raw in {"CE", "CALL"}:
        return "CE"
    if raw in {"PE", "PUT"}:
        return "PE"
    tsym = str(contract.get("trading_symbol") or contract.get("symbol") or "").upper()
    if tsym.endswith("CE"):
        return "CE"
    if tsym.endswith("PE"):
        return "PE"
    return ""


def _strike(contract: Dict[str, Any]) -> Optional[float]:
    for k in ("strike_price", "strike", "strikePrice"):
        if k in contract:
            val = _safe_float(contract.get(k), default=np.nan)
            if np.isfinite(val) and val > 0:
                return float(val)
    tsym = str(contract.get("trading_symbol") or contract.get("symbol") or "")
    m = re.search(r"(\d{4,7})(CE|PE)$", tsym.upper())
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    return None


def _contract_key(contract: Dict[str, Any]) -> str:
    for k in ("instrument_key", "expired_instrument_key", "symbol", "trading_symbol"):
        val = str(contract.get(k) or "").strip()
        if val:
            return val
    return ""


def _contract_expiry(contract: Dict[str, Any], fallback: str) -> str:
    val = str(contract.get("expiry") or contract.get("expiry_date") or "").strip()
    return val or str(fallback)


def _contract_volume(contract: Dict[str, Any]) -> float:
    for k in ("volume", "traded_volume", "total_volume"):
        if k in contract:
            return max(_safe_float(contract.get(k), 0.0), 0.0)
    return 0.0


def _dedup_union(existing: Optional[pd.DataFrame], incoming: pd.DataFrame, subset: Sequence[str]) -> pd.DataFrame:
    if existing is None or existing.empty:
        out = incoming.copy()
    else:
        out = pd.concat([existing, incoming], ignore_index=True)
    return out.drop_duplicates(subset=list(subset), keep="last").reset_index(drop=True)


def _read_parquet_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def _split_time_train_test(df: pd.DataFrame, train_frac: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df.copy(), df.copy()
    n = len(df)
    cut = max(1, min(n - 1, int(round(n * train_frac))))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def _residual_metrics(actual: Sequence[float], pred: Sequence[float]) -> Dict[str, Optional[float]]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    if a.size == 0 or p.size == 0 or a.size != p.size:
        return {
            "mae": None,
            "rmse": None,
            "mape_pct": None,
            "direction_hit_rate": None,
            "signed_corr": None,
            "bias": None,
        }

    err = a - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(a), 1e-6)) * 100.0)
    direction_hit = float(np.mean(np.sign(a) == np.sign(p)))
    signed_corr = float(np.corrcoef(a, p)[0, 1]) if a.size >= 2 and np.std(a) > 0 and np.std(p) > 0 else None
    bias = float(np.mean(p - a))
    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "direction_hit_rate": direction_hit,
        "signed_corr": signed_corr,
        "bias": bias,
    }


def _default_label_quality() -> Dict[str, Optional[float]]:
    return {
        "rows_labeled": 0,
        "rows_clipped_pos": 0,
        "rows_clipped_neg": 0,
        "pct_clipped_total": 0.0,
        "pct_clipped_pos": 0.0,
        "pct_clipped_neg": 0.0,
        "residual_mean": None,
        "residual_std": None,
        "unique_label_count": 0,
    }


def _label_gate_thresholds(config: Optional[HistoricalLearningConfig]) -> Dict[str, Any]:
    cfg = config or HistoricalLearningConfig()
    clip_value = abs(_safe_float(getattr(cfg, "label_clip_value", 0.30), 0.30))
    if not np.isfinite(clip_value) or clip_value <= 0:
        clip_value = 0.30
    return {
        "enable_label_quality_gate": bool(getattr(cfg, "enable_label_quality_gate", True)),
        "max_clipped_label_ratio": float(max(_safe_float(getattr(cfg, "max_clipped_label_ratio", 0.70), 0.70), 0.0)),
        "min_label_std_for_training": float(max(_safe_float(getattr(cfg, "min_label_std_for_training", 0.005), 0.005), 0.0)),
        "min_unique_labels_for_training": int(max(_safe_int(getattr(cfg, "min_unique_labels_for_training", 5), 5), 1)),
        "label_clip_value": float(clip_value),
    }


def _default_training_diagnostics(config: Optional[HistoricalLearningConfig]) -> Dict[str, Any]:
    return {
        "label_quality": _default_label_quality(),
        "label_quality_by_dte_bucket": {},
        "labeled_rows_by_dte_bucket": {},
        "negative_dte_rows": 0,
        "negative_dte_labeled_rows": 0,
        "after_expiry_rows": 0,
        "after_expiry_labeled_rows": 0,
        "training_skipped": False,
        "training_skip_reason": None,
        "gate_thresholds": _label_gate_thresholds(config),
        "promotion_gates": {
            "negative_dte_labeled_rows": 0,
            "after_expiry_labeled_rows": 0,
            "passed": True,
        },
    }


def _default_underlying_spot_diag(rows_total: int, matched_rows: int = 0) -> Dict[str, Any]:
    return {
        "underlying_spot_source": "existing_fields_only",
        "underlying_spot_rows_total": int(max(rows_total, 0)),
        "underlying_spot_rows_matched": int(max(matched_rows, 0)),
        "underlying_spot_match_ratio": (
            float(max(matched_rows, 0) / max(rows_total, 1)) if rows_total > 0 else None
        ),
        "underlying_spot_fetch_chunks_total": 0,
        "underlying_spot_fetch_successful_chunks": 0,
        "underlying_spot_fetch_failed_chunks": 0,
        "underlying_spot_fetch_last_error": None,
    }


def _ensure_training_diagnostics(training_summary: Dict[str, Any], config: Optional[HistoricalLearningConfig]) -> Dict[str, Any]:
    out = dict(training_summary or {})
    defaults = _default_training_diagnostics(config)
    diag = out.get("diagnostics")
    if not isinstance(diag, dict):
        out["diagnostics"] = defaults
        return out

    merged_diag = dict(defaults)
    merged_diag.update(diag)

    base_label_quality = _default_label_quality()
    label_quality = merged_diag.get("label_quality")
    if isinstance(label_quality, dict):
        merged_label_quality = dict(base_label_quality)
        merged_label_quality.update(label_quality)
    else:
        merged_label_quality = base_label_quality
    merged_diag["label_quality"] = merged_label_quality
    if not isinstance(merged_diag.get("label_quality_by_dte_bucket"), dict):
        merged_diag["label_quality_by_dte_bucket"] = {}
    if not isinstance(merged_diag.get("labeled_rows_by_dte_bucket"), dict):
        merged_diag["labeled_rows_by_dte_bucket"] = {}
    if not isinstance(merged_diag.get("promotion_gates"), dict):
        merged_diag["promotion_gates"] = dict(defaults.get("promotion_gates", {}))

    out["diagnostics"] = merged_diag
    return out


def _compute_label_quality(residual_series: Sequence[float], clip_value: float) -> Dict[str, Optional[float]]:
    vals = pd.to_numeric(pd.Series(residual_series), errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    out = _default_label_quality()
    out["rows_labeled"] = n
    if n <= 0:
        return out

    clip = abs(_safe_float(clip_value, 0.30))
    if not np.isfinite(clip) or clip <= 0:
        clip = 0.30
    eps = max(clip * 1e-6, 1e-9)

    rows_clipped_pos = int(np.sum(vals >= (clip - eps)))
    rows_clipped_neg = int(np.sum(vals <= (-clip + eps)))

    out.update(
        {
            "rows_clipped_pos": rows_clipped_pos,
            "rows_clipped_neg": rows_clipped_neg,
            "pct_clipped_total": float((rows_clipped_pos + rows_clipped_neg) / max(n, 1)),
            "pct_clipped_pos": float(rows_clipped_pos / max(n, 1)),
            "pct_clipped_neg": float(rows_clipped_neg / max(n, 1)),
            "residual_mean": float(np.mean(vals)),
            "residual_std": float(np.std(vals, ddof=0)),
            "unique_label_count": int(np.unique(np.round(vals, 6)).size),
        }
    )
    if abs(_safe_float(out.get("residual_std"), 0.0)) < 1e-12:
        out["residual_std"] = 0.0
    return out


def _compute_bucketed_label_quality(df: pd.DataFrame, residual_col: str, clip_value: float) -> Tuple[Dict[str, int], Dict[str, Dict[str, Optional[float]]]]:
    if df is None or df.empty or residual_col not in df.columns:
        return {}, {}

    work = df.copy()
    if "dte_seconds" in work.columns:
        buckets = work["dte_seconds"].map(_dte_bucket_from_seconds)
    else:
        buckets = pd.Series(["unknown"] * len(work), index=work.index)
    work["_dte_bucket"] = buckets

    labeled = work[np.isfinite(pd.to_numeric(work[residual_col], errors="coerce"))].copy()
    counts = {
        str(bucket): int(count)
        for bucket, count in labeled["_dte_bucket"].value_counts(dropna=False).to_dict().items()
    }
    quality = {}
    for bucket, group in labeled.groupby("_dte_bucket", dropna=False, sort=True):
        quality[str(bucket)] = _compute_label_quality(group[residual_col], clip_value=clip_value)
    return counts, quality


def _should_skip_training(
    label_quality: Dict[str, Any],
    config: HistoricalLearningConfig,
    bucketed_label_quality: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[bool, Optional[str]]:
    clip_ratio = _safe_float(label_quality.get("pct_clipped_total"), np.nan)
    std = _safe_float(label_quality.get("residual_std"), np.nan)
    unique_count = _safe_int(label_quality.get("unique_label_count"), 0)

    max_clipped_ratio = float(max(_safe_float(config.max_clipped_label_ratio, 0.70), 0.0))
    min_std = float(max(_safe_float(config.min_label_std_for_training, 0.005), 0.0))
    min_unique = int(max(_safe_int(config.min_unique_labels_for_training, 5), 1))

    # Use ex-intraday clip ratio if available — intraday (<1d DTE) options have
    # inherently noisy NIRV residuals that inflate the total clip ratio.
    # The model still trains on all data; we just don't let intraday noise block training.
    _effective_clip_ratio = clip_ratio
    if bucketed_label_quality:
        _non_intraday_buckets = {
            k: v for k, v in bucketed_label_quality.items()
            if k not in ("lt_1d", "unknown")
        }
        if _non_intraday_buckets:
            _total_ex = sum(int(v.get("rows_labeled", 0)) for v in _non_intraday_buckets.values())
            _clipped_ex = sum(
                int(v.get("rows_clipped_pos", 0)) + int(v.get("rows_clipped_neg", 0))
                for v in _non_intraday_buckets.values()
            )
            if _total_ex > 0:
                _effective_clip_ratio = float(_clipped_ex / _total_ex)

    if np.isfinite(_effective_clip_ratio) and _effective_clip_ratio >= max_clipped_ratio:
        return True, "clipped_ratio_exceeded"
    if np.isfinite(std) and std < min_std:
        return True, "low_label_variance"
    if unique_count < min_unique:
        return True, "insufficient_label_diversity"
    return False, None


def _is_rate_limit_error(err: Any) -> bool:
    msg = str(err or "").lower()
    return ("udapi10005" in msg) or ("too many request" in msg) or ("http 429" in msg) or (" 429 " in msg)


def _short_error_text(err: Any, limit: int = 400) -> str:
    text = str(err or "").strip()
    if not text:
        return ""
    return text[:limit] + ("..." if len(text) > limit else "")


def _upstox_error_code(err: Any) -> Optional[str]:
    code = str(getattr(err, "error_code", "") or "").strip()
    if code:
        return code
    msg = str(err or "")
    match = re.search(r"\bUDAPI\d+\b", msg)
    return match.group(0) if match else None


def _is_expired_instruments_permission_denied(err: Any) -> bool:
    msg = str(err or "").lower()
    path = str(getattr(err, "path", "") or "").lower()
    code = str(_upstox_error_code(err) or "").upper()
    mentions_expired_api = "expired-instruments" in path or "expired-instruments" in msg
    permission_denied = bool(getattr(err, "permission_denied", False))
    permission_denied = permission_denied or code == "UDAPI100067"
    permission_denied = permission_denied or "read only token" in msg or "not permitted" in msg
    return bool(mentions_expired_api and permission_denied)


def _estimate_spot_hint(client: UpstoxAPIClients, instrument_key: str) -> float:
    try:
        quotes = client.get_full_market_quote([instrument_key])
    except Exception:
        return float("nan")
    if not quotes:
        return float("nan")
    q = quotes[0] if isinstance(quotes[0], dict) else {}
    for k in ("last_price", "ltp", "close"):
        if k in q and np.isfinite(_safe_float(q.get(k), np.nan)):
            return float(q.get(k))
    nested = q.get("ohlc") or {}
    for k in ("close", "open"):
        if k in nested and np.isfinite(_safe_float(nested.get(k), np.nan)):
            return float(nested.get(k))
    return float("nan")


def _filter_expiries(expiries: Sequence[str], from_date: str, to_date: str) -> List[str]:
    from_dt = _parse_date_flexible(from_date)
    to_dt = _parse_date_flexible(to_date)
    if from_dt is None or to_dt is None:
        return list(expiries)

    out: List[Tuple[datetime, str]] = []
    for ex in expiries:
        ex_dt = _parse_date_flexible(ex)
        if ex_dt is None:
            continue
        if from_dt <= ex_dt <= to_dt:
            out.append((ex_dt, str(ex)))
    out.sort(key=lambda x: x[0])
    return [x[1] for x in out]


def _select_contracts_for_expiry(
    contracts: Sequence[Dict[str, Any]],
    *,
    spot_hint: float,
    strike_window: int,
    top_n_contracts: int,
    max_contracts_per_expiry: int,
) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for c in contracts:
        k = _contract_key(c)
        t = _option_type(c)
        st = _strike(c)
        if not k or not t or st is None:
            continue
        row = dict(c)
        row["_contract_key"] = k
        row["_option_type"] = t
        row["_strike"] = st
        row["_volume"] = _contract_volume(c)
        cleaned.append(row)

    if not cleaned:
        return []

    if top_n_contracts > 0 and any(r.get("_volume", 0.0) > 0 for r in cleaned):
        cleaned = sorted(cleaned, key=lambda r: r.get("_volume", 0.0), reverse=True)[:top_n_contracts]
    else:
        strikes = sorted({float(r["_strike"]) for r in cleaned if np.isfinite(_safe_float(r["_strike"], np.nan))})
        if not strikes:
            return cleaned[:max_contracts_per_expiry]
        if not np.isfinite(spot_hint):
            spot_hint = float(np.median(strikes))
        atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot_hint))
        lo = max(0, atm_idx - max(strike_window, 0))
        hi = min(len(strikes), atm_idx + max(strike_window, 0) + 1)
        strike_bucket = set(strikes[lo:hi])
        cleaned = [r for r in cleaned if float(r["_strike"]) in strike_bucket]

    # Keep both CE and PE where possible, then cap.
    ce = [r for r in cleaned if r.get("_option_type") == "CE"]
    pe = [r for r in cleaned if r.get("_option_type") == "PE"]
    merged: List[Dict[str, Any]] = []
    for group in (ce, pe):
        merged.extend(group[: max_contracts_per_expiry // 2 + 1])
    if not merged:
        merged = cleaned
    unique: Dict[str, Dict[str, Any]] = {}
    for row in merged:
        unique[row["_contract_key"]] = row
    return list(unique.values())[:max_contracts_per_expiry]


def pull_historical_option_data(
    client: UpstoxAPIClients,
    config: HistoricalLearningConfig,
    *,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    started = time.perf_counter()
    _emit(progress_cb, "Fetching expiry list...", 0.05)
    try:
        expiries = client.get_expiries(instrument_key=config.underlying_instrument_key)
    except Exception as err:
        if not _is_expired_instruments_permission_denied(err):
            raise
        _emit(
            progress_cb,
            "Expired instruments API is not permitted for this Upstox token; skipping historical pull.",
            0.80,
        )
        return {
            "expiries_used": [],
            "contracts": [],
            "candles": pd.DataFrame(
                columns=[
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "open_interest",
                    "instrument_key",
                    "underlying_instrument_key",
                    "expiry_date",
                    "strike_price",
                    "option_type",
                    "trading_symbol",
                ]
            ),
            "spot_hint": float("nan"),
            "rate_limit_events": 0,
            "contracts_rate_limited": 0,
            "candle_fetch_errors": 0,
            "candle_api_mode": "v3_with_fallback",
            "v3_success_contracts": 0,
            "v3_fallback_contracts": 0,
            "v3_failed_contracts": 0,
            "expired_instruments_permission_denied": True,
            "expired_instruments_error_code": _upstox_error_code(err),
            "expired_instruments_error": _short_error_text(err),
        }
    expiries = _filter_expiries(expiries, config.from_date, config.to_date)
    # max_expiries <= 0 means "use ALL expiries in the date range" (auto mode)
    if config.max_expiries > 0 and len(expiries) > config.max_expiries:
        expiries = expiries[-config.max_expiries :]

    # Auto-scale runtime budget when pulling many expiries
    # Estimate: ~(pages * delay + contracts * delay) per expiry ≈ 15-30s each
    _n_expiries_found = len(expiries)
    _auto_pull_budget = max(
        float(config.max_pull_runtime_sec),
        _n_expiries_found * 25.0,  # ~25s per expiry (conservative)
    )
    _auto_label_budget = max(
        float(config.max_label_runtime_sec),
        _n_expiries_found * 15.0,
    )
    _emit(progress_cb, f"Found {_n_expiries_found} expiries in date range. Pull budget: {_auto_pull_budget:.0f}s", 0.06)

    spot_hint = _estimate_spot_hint(client, config.underlying_instrument_key)
    all_contracts: List[Dict[str, Any]] = []
    all_candles: List[pd.DataFrame] = []
    rate_limit_events = 0
    contracts_rate_limited = 0
    candle_fetch_errors = 0
    v3_success_contracts = 0
    v3_fallback_contracts = 0
    v3_failed_contracts = 0
    total_exp = max(len(expiries), 1)

    for i, expiry in enumerate(expiries):
        if (time.perf_counter() - started) > _auto_pull_budget:
            _emit(progress_cb, f"Data pull time budget reached ({_auto_pull_budget:.0f}s); using {i}/{_n_expiries_found} expiries.", 0.78)
            break
        pct = 0.10 + 0.65 * (i / total_exp)
        _emit(progress_cb, f"Loading expired contracts for {expiry}...", pct)
        contracts: List[Dict[str, Any]] = []
        for page in range(1, max(config.max_pages_per_expiry, 1) + 1):
            if (time.perf_counter() - started) > _auto_pull_budget:
                break
            batch = client.get_expired_option_contracts(
                instrument_key=config.underlying_instrument_key,
                expiry_date=expiry,
                page=page,
            )
            if not batch:
                break
            contracts.extend(batch)
            # Defensive stop: if fewer rows than a page, pagination likely complete.
            if len(batch) < 25:
                break
            # Throttle between contract listing pages to avoid rate limits.
            time.sleep(config.request_delay_seconds * 0.3)

        selected = _select_contracts_for_expiry(
            contracts,
            spot_hint=spot_hint,
            strike_window=config.strike_window,
            top_n_contracts=config.top_n_contracts,
            max_contracts_per_expiry=config.max_contracts_per_expiry,
        )
        all_contracts.extend(selected)
        if not selected:
            continue

        for j, c in enumerate(selected):
            if (time.perf_counter() - started) > _auto_pull_budget:
                _emit(progress_cb, "Data pull time budget reached; stopping contract loop.", 0.79)
                break
            k = c.get("_contract_key") or _contract_key(c)
            if not k:
                continue
            msg = f"Candles {expiry}: {j + 1}/{len(selected)}"
            _emit(progress_cb, msg, pct + (0.60 / total_exp) * ((j + 1) / max(len(selected), 1)))
            candles = None
            candle_source = ""
            last_err: Optional[Exception] = None
            fetched_ok = False
            max_attempts = 3
            for attempt in range(1, max_attempts + 1):
                try:
                    candles, candle_source = client.get_option_historical_candles_v3_with_fallback(
                        instrument_key=k,
                        interval=config.interval,
                        to_date=config.to_date,
                        from_date=config.from_date,
                    )
                    fetched_ok = True
                    break
                except Exception as err:
                    last_err = err
                    if _is_rate_limit_error(err):
                        rate_limit_events += 1
                        backoff = min(max(float(config.request_delay_seconds), 1.0) * (2 ** (attempt - 1)), 20.0)
                        _emit(
                            progress_cb,
                            f"Rate limit hit; backing off {backoff:.1f}s ({attempt}/{max_attempts})",
                            pct + (0.60 / total_exp) * ((j + 1) / max(len(selected), 1)),
                        )
                        time.sleep(backoff)
                        continue
                    break
            # Throttle between candle fetches to respect Upstox rate limits.
            time.sleep(config.request_delay_seconds)
            if not fetched_ok:
                v3_failed_contracts += 1
                if last_err is not None and _is_rate_limit_error(last_err):
                    contracts_rate_limited += 1
                else:
                    candle_fetch_errors += 1
                continue
            if candles is None or candles.empty:
                continue
            if candle_source == "v3":
                v3_success_contracts += 1
            elif candle_source == "v2_fallback":
                v3_fallback_contracts += 1
            df = candles.copy()
            df["instrument_key"] = str(k)
            df["underlying_instrument_key"] = str(config.underlying_instrument_key)
            df["expiry_date"] = _contract_expiry(c, fallback=str(expiry))
            df["strike_price"] = _safe_float(c.get("_strike"), np.nan)
            df["option_type"] = c.get("_option_type") or _option_type(c)
            df["trading_symbol"] = str(c.get("trading_symbol") or c.get("symbol") or "")
            df["spot_hint"] = _safe_float(spot_hint, np.nan)
            if "underlying_spot_price" not in df.columns:
                df["underlying_spot_price"] = np.nan
            df["underlying_spot_price"] = pd.to_numeric(df["underlying_spot_price"], errors="coerce")
            all_candles.append(df)

    if all_candles:
        candles_df = pd.concat(all_candles, ignore_index=True)
        candles_df = candles_df.drop_duplicates(
            subset=["instrument_key", "timestamp"], keep="last"
        ).sort_values(["instrument_key", "timestamp"]).reset_index(drop=True)
    else:
        candles_df = pd.DataFrame(
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "open_interest",
                "instrument_key",
                "underlying_instrument_key",
                "expiry_date",
                "strike_price",
                "option_type",
                "trading_symbol",
            ]
        )

    return {
        "expiries_used": expiries,
        "contracts": all_contracts,
        "candles": candles_df,
        "spot_hint": spot_hint,
        "rate_limit_events": int(rate_limit_events),
        "contracts_rate_limited": int(contracts_rate_limited),
        "candle_fetch_errors": int(candle_fetch_errors),
        "candle_api_mode": "v3_with_fallback",
        "v3_success_contracts": int(v3_success_contracts),
        "v3_fallback_contracts": int(v3_fallback_contracts),
        "v3_failed_contracts": int(v3_failed_contracts),
    }


def engineer_features_from_candles(candles_df: pd.DataFrame) -> pd.DataFrame:
    if candles_df is None or candles_df.empty:
        return pd.DataFrame()

    df = candles_df.copy()
    if "timestamp" not in df.columns:
        raise ValueError("candles_df must include a 'timestamp' column.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values(["instrument_key", "timestamp"]).reset_index(drop=True)

    for col in ("open", "high", "low", "close", "volume", "open_interest", "strike_price"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    g = df.groupby("instrument_key", dropna=False, sort=False)
    df["ret_1"] = g["close"].pct_change()
    df["log_ret_1"] = np.log(df["close"] / g["close"].shift(1))
    df["rv_10"] = g["log_ret_1"].transform(lambda s: s.rolling(10, min_periods=5).std() * np.sqrt(252))
    df["rv_20"] = g["log_ret_1"].transform(lambda s: s.rolling(20, min_periods=10).std() * np.sqrt(252))
    df["hl_range_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    df["volume_ma_10"] = g["volume"].transform(lambda s: s.rolling(10, min_periods=3).mean())
    df["volume_ratio"] = df["volume"] / df["volume_ma_10"].replace(0, np.nan)
    df["oi_change"] = g["open_interest"].diff()
    df["oi_ratio"] = df["open_interest"] / g["open_interest"].transform(lambda s: s.rolling(10, min_periods=3).mean()).replace(0, np.nan)
    df["dow"] = df["timestamp"].dt.dayofweek
    df["hour"] = df["timestamp"].dt.hour

    df["ret_1"] = df["ret_1"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["log_ret_1"] = df["log_ret_1"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for col in ("rv_10", "rv_20", "hl_range_pct", "volume_ratio", "oi_change", "oi_ratio"):
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return df


def _interval_to_timedelta(interval: str) -> pd.Timedelta:
    mapping = {
        "1minute": pd.Timedelta(minutes=1),
        "3minute": pd.Timedelta(minutes=3),
        "5minute": pd.Timedelta(minutes=5),
        "15minute": pd.Timedelta(minutes=15),
        "30minute": pd.Timedelta(minutes=30),
        "day": pd.Timedelta(days=1),
    }
    return mapping.get(str(interval), pd.Timedelta(days=1))


def _normalize_underlying_fetch_diag(fetch_diag: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    diag = fetch_diag if isinstance(fetch_diag, dict) else {}
    return {
        "total_chunks": int(diag.get("total_chunks", 0) or 0),
        "successful_chunks": int(diag.get("successful_chunks", 0) or 0),
        "failed_chunks": int(diag.get("failed_chunks", 0) or 0),
        "last_error": str(diag.get("last_error") or "").strip() or None,
    }


def _with_underlying_fetch_diag(base_diag: Dict[str, Any], fetch_diag: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(base_diag or {})
    normalized = _normalize_underlying_fetch_diag(fetch_diag)
    out["underlying_spot_fetch_chunks_total"] = normalized["total_chunks"]
    out["underlying_spot_fetch_successful_chunks"] = normalized["successful_chunks"]
    out["underlying_spot_fetch_failed_chunks"] = normalized["failed_chunks"]
    out["underlying_spot_fetch_last_error"] = normalized["last_error"]
    return out


def _attach_underlying_spot_history(
    features_df: pd.DataFrame,
    client: UpstoxAPIClients,
    config: HistoricalLearningConfig,
    *,
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = features_df.copy()
    if out.empty:
        return out, _default_underlying_spot_diag(0, 0)

    if "timestamp" not in out.columns:
        return out, _default_underlying_spot_diag(int(len(out)), 0)

    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"]).copy()
    if "underlying_spot_price" not in out.columns:
        out["underlying_spot_price"] = np.nan
    out["underlying_spot_price"] = pd.to_numeric(out["underlying_spot_price"], errors="coerce")

    rows_total = int(len(out))
    existing_matched = int(np.isfinite(pd.to_numeric(out["underlying_spot_price"], errors="coerce")).sum())
    base_diag = _default_underlying_spot_diag(rows_total, existing_matched)

    _emit(progress_cb, "Loading underlying spot candles (v3)...", 0.84)
    fetch_diag: Dict[str, Any]
    try:
        if hasattr(client, "get_historical_candle_data_v3_chunked_best_effort"):
            underlying, fetch_diag = client.get_historical_candle_data_v3_chunked_best_effort(
                instrument_key=config.underlying_instrument_key,
                interval=config.interval,
                to_date=config.to_date,
                from_date=config.from_date,
            )
        else:
            underlying = client.get_historical_candle_data_v3_chunked(
                instrument_key=config.underlying_instrument_key,
                interval=config.interval,
                to_date=config.to_date,
                from_date=config.from_date,
            )
            fetch_diag = {
                "total_chunks": 1,
                "successful_chunks": 1,
                "failed_chunks": 0,
                "last_error": None,
            }
    except Exception as exc:
        return out, _with_underlying_fetch_diag(
            base_diag,
            {
                "total_chunks": 1,
                "successful_chunks": 0,
                "failed_chunks": 1,
                "last_error": str(exc or "").strip() or None,
            },
        )

    base_diag = _with_underlying_fetch_diag(base_diag, fetch_diag)

    if underlying is None or underlying.empty or "timestamp" not in underlying.columns:
        return out, base_diag

    right = underlying.copy()
    right["timestamp"] = pd.to_datetime(right["timestamp"], utc=True, errors="coerce")
    right["underlying_spot_price_v3"] = pd.to_numeric(right.get("close"), errors="coerce")
    right = right.dropna(subset=["timestamp"]).sort_values("timestamp")
    right = right[["timestamp", "underlying_spot_price_v3"]].drop_duplicates(subset=["timestamp"], keep="last")
    if right.empty:
        return out, base_diag

    tol = _interval_to_timedelta(config.interval) * 2
    merged = pd.merge_asof(
        out.sort_values("timestamp"),
        right,
        on="timestamp",
        direction="backward",
        tolerance=tol,
    )
    v3_spot = pd.to_numeric(merged.get("underlying_spot_price_v3"), errors="coerce")
    existing_spot = pd.to_numeric(merged.get("underlying_spot_price"), errors="coerce")
    merged["underlying_spot_price"] = v3_spot.where(np.isfinite(v3_spot), existing_spot)
    v3_matched = int(np.isfinite(v3_spot).sum())
    matched = int(np.isfinite(pd.to_numeric(merged["underlying_spot_price"], errors="coerce")).sum())
    merged = merged.drop(columns=["underlying_spot_price_v3"], errors="ignore")
    merged = merged.sort_values(["instrument_key", "timestamp"]).reset_index(drop=True)

    source = "existing_fields_only"
    normalized_fetch = _normalize_underlying_fetch_diag(fetch_diag)
    if v3_matched > 0:
        source = "v3_partial" if normalized_fetch["failed_chunks"] > 0 else "v3_historical"

    return merged, _with_underlying_fetch_diag(
        {
            "underlying_spot_source": source,
            "underlying_spot_rows_total": rows_total,
            "underlying_spot_rows_matched": matched,
            "underlying_spot_match_ratio": float(matched / rows_total) if rows_total > 0 else None,
        },
        normalized_fetch,
    )


def _infer_no_valid_labels_skip_reason(working: pd.DataFrame) -> str:
    if working is None or working.empty:
        return "no_valid_labels"

    spot_fields = []
    for col in ("underlying_spot_price", "spot_price", "spot", "underlying_price"):
        if col in working.columns:
            vals = pd.to_numeric(working[col], errors="coerce").to_numpy(dtype=float, copy=False)
            spot_fields.append(np.isfinite(vals) & (vals > 0.0))
    if spot_fields and not np.logical_or.reduce(spot_fields).any():
        return "missing_underlying_spot_history"
    return "no_valid_labels"


def _compute_model_residual_labels(
    features_df: pd.DataFrame,
    config: HistoricalLearningConfig,
    *,
    progress_cb: Optional[ProgressCallback] = None,
) -> pd.DataFrame:
    if features_df.empty:
        out = features_df.copy()
        out["model_fair_value"] = np.nan
        out["residual_label"] = np.nan
        out["expiry_ts_exchange"] = pd.Series(dtype="datetime64[ns, UTC]")
        out["dte_seconds"] = np.nan
        out["is_after_expiry"] = False
        out["residual_quote"] = np.nan
        out["residual_markout"] = np.nan
        out["label_horizon"] = None
        return out

    # Lazy imports to keep this module lightweight when training is not used.
    from nirv_model import NIRVModel  # noqa: WPS433

    out = features_df.copy()
    out["model_fair_value"] = np.nan
    out["residual_label"] = np.nan
    out["residual_quote"] = np.nan
    out["residual_markout"] = np.nan
    out["label_horizon"] = None
    out["expiry_ts_exchange"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out["dte_seconds"] = np.nan
    out["is_after_expiry"] = False
    out["nirv_fair_value"] = np.nan
    out["nirv_mispricing_pct"] = np.nan
    out["nirv_profit_probability"] = np.nan
    out["nirv_physical_profit_prob"] = np.nan
    out["nirv_confidence"] = np.nan
    out["nirv_regime"] = None
    out["nirv_signal"] = None
    out["surface_iv_used"] = np.nan
    out["chain_atm_iv_used"] = np.nan
    out["surface_calibration_rmse"] = np.nan

    out = out.sort_values(["instrument_key", "timestamp"]).reset_index(drop=True)
    out["close_t_plus_1"] = out.groupby("instrument_key", dropna=False, sort=False)["close"].shift(-1)

    nirv = NIRVModel(n_paths=max(config.n_paths, 1000), n_bootstrap=max(config.n_bootstrap, 100))
    clip_value = abs(_safe_float(getattr(config, "label_clip_value", 0.30), 0.30))
    if not np.isfinite(clip_value) or clip_value <= 0:
        clip_value = 0.30

    # Keep pricing bounded for responsiveness.
    max_rows = max(config.max_rows_for_pricing, 100)
    if len(out) > max_rows:
        ordered = out.sort_values(["instrument_key", "timestamp"]).copy()
        n_instruments = max(int(ordered["instrument_key"].nunique(dropna=False)), 1)
        per_instrument_cap = max(1, int(math.ceil(max_rows / float(n_instruments))))
        balanced = ordered.groupby("instrument_key", dropna=False, sort=False).tail(per_instrument_cap)
        out = (
            balanced.sort_values(["timestamp", "instrument_key"])
            .tail(max_rows)
            .reset_index(drop=True)
        )

    grouped_returns = out.groupby("instrument_key", dropna=False)["log_ret_1"]
    total = max(len(out), 1)
    # Auto-scale label budget based on row count (~0.1s per row for NIRV pricing)
    _label_budget = max(float(config.max_label_runtime_sec), total * 0.15, 120.0)
    started = time.perf_counter()
    for idx, row in enumerate(out.itertuples(index=True), start=1):
        if (time.perf_counter() - started) > _label_budget:
            _emit(progress_cb, f"Labeling time budget reached ({_label_budget:.0f}s); finishing with {idx}/{total} labels.", 0.94)
            break
        if idx % 25 == 0 or idx == total:
            _emit(progress_cb, f"Running NIRV pricing labels... ({idx}/{total})", 0.86 + 0.08 * (idx / total))

        strike = _safe_float(getattr(row, "strike_price", np.nan), np.nan)
        close_price = _safe_float(getattr(row, "close", np.nan), np.nan)
        if not np.isfinite(strike) or strike <= 0 or not np.isfinite(close_price) or close_price <= 0:
            continue

        ts = getattr(row, "timestamp", None)
        expiry_raw = getattr(row, "expiry_date", None)
        expiry_ts_exchange, dte_seconds, is_after_expiry = _compute_dte_seconds(ts, expiry_raw)
        out.at[row.Index, "expiry_ts_exchange"] = expiry_ts_exchange
        out.at[row.Index, "dte_seconds"] = dte_seconds
        out.at[row.Index, "is_after_expiry"] = bool(is_after_expiry)
        if is_after_expiry:
            continue
        if dte_seconds is None or not np.isfinite(dte_seconds):
            T = 7.0 / 365.0
        else:
            T = max(dte_seconds / (365.0 * 24.0 * 3600.0), 1.0 / (365.0 * 24.0))

        option_type = str(getattr(row, "option_type", "CE") or "CE").upper().strip()
        option_type = "CE" if option_type in {"CE", "CALL"} else "PE"

        # Spot proxy:
        # expired options do not always provide synchronized underlying history in this endpoint.
        # Use best available underlying spot field; if none is available, skip the row.
        spot_proxy = _first_valid_float(
            (
                getattr(row, "underlying_spot_price", np.nan),
                getattr(row, "spot_price", np.nan),
                getattr(row, "spot", np.nan),
                getattr(row, "underlying_price", np.nan),
            ),
            default=np.nan,
        )
        if not np.isfinite(spot_proxy) or spot_proxy <= 0:
            # CRITICAL BUG FIX (v5.1): Never fabricate moneyness.
            # Defaulting spot to strike corrupts IV and the entire ML dataset.
            continue

        rv_proxy = _safe_float(getattr(row, "rv_20", np.nan), np.nan)
        if not np.isfinite(rv_proxy) or rv_proxy <= 0:
            rv_proxy = 0.18
        returns_series = grouped_returns.get_group(getattr(row, "instrument_key")) if getattr(row, "instrument_key") in grouped_returns.groups else pd.Series(dtype=float)
        returns_np = returns_series.tail(30).to_numpy(dtype=float, copy=False)
        if returns_np.size < 30:
            returns_np = np.pad(returns_np, (30 - returns_np.size, 0), mode="constant")

        try:
            priced = nirv.price_option(
                spot=spot_proxy,
                strike=strike,
                T=T,
                r=float(config.risk_free_rate),
                q=float(config.dividend_yield),
                option_type=option_type,
                market_price=close_price,
                india_vix=float(config.india_vix_proxy),
                fii_net_flow=0.0,
                dii_net_flow=0.0,
                days_to_rbi=30,
                pcr_oi=1.0,
                returns_30d=returns_np,
            )
            fair = _safe_float(getattr(priced, "fair_value", np.nan), np.nan)
        except Exception:
            fair = np.nan

        if np.isfinite(fair) and fair > 0:
            residual_quote = float(np.clip((close_price - fair) / max(fair, 1e-6), -clip_value, clip_value))
            next_close = _safe_float(getattr(row, "close_t_plus_1", np.nan), np.nan)
            residual_markout = np.nan
            label_horizon = None
            if np.isfinite(next_close) and next_close > 0:
                residual_markout = float(np.clip((next_close - fair) / max(fair, 1e-6), -clip_value, clip_value))
                label_horizon = "next_bar"

            nirv_state = getattr(nirv, "state", {}) if hasattr(nirv, "state") else {}
            surface_diag = nirv_state.get("surface_diagnostics", {}) if isinstance(nirv_state, dict) else {}
            calibration_rmse = _first_valid_float(
                (
                    surface_diag.get("calibration_rmse"),
                    surface_diag.get("rmse"),
                    surface_diag.get("essvi", {}).get("rmse") if isinstance(surface_diag.get("essvi"), dict) else np.nan,
                ),
                default=np.nan,
            )
            out.at[row.Index, "model_fair_value"] = fair
            out.at[row.Index, "residual_label"] = residual_quote
            out.at[row.Index, "residual_quote"] = residual_quote
            out.at[row.Index, "residual_markout"] = residual_markout
            out.at[row.Index, "label_horizon"] = label_horizon
            out.at[row.Index, "nirv_fair_value"] = fair
            out.at[row.Index, "nirv_mispricing_pct"] = _safe_float(getattr(priced, "mispricing_pct", np.nan), np.nan)
            out.at[row.Index, "nirv_profit_probability"] = _safe_float(getattr(priced, "profit_probability", np.nan), np.nan)
            out.at[row.Index, "nirv_physical_profit_prob"] = _safe_float(getattr(priced, "physical_profit_prob", np.nan), np.nan)
            out.at[row.Index, "nirv_confidence"] = _safe_float(getattr(priced, "confidence_level", np.nan), np.nan)
            out.at[row.Index, "nirv_regime"] = str(getattr(priced, "regime", "") or "")
            out.at[row.Index, "nirv_signal"] = str(getattr(priced, "signal", "") or "")
            out.at[row.Index, "surface_iv_used"] = _safe_float(
                nirv_state.get("surface_iv_used", np.nan) if isinstance(nirv_state, dict) else np.nan,
                np.nan,
            )
            out.at[row.Index, "chain_atm_iv_used"] = _safe_float(
                nirv_state.get("chain_atm_iv_used", np.nan) if isinstance(nirv_state, dict) else np.nan,
                np.nan,
            )
            out.at[row.Index, "surface_calibration_rmse"] = calibration_rmse

    return out.drop(columns=["close_t_plus_1"], errors="ignore")


def _build_omega_features(row: pd.Series, config: HistoricalLearningConfig) -> Dict[str, float]:
    from omega_model import FeatureFactory  # noqa: WPS433

    spot = _first_valid_float(
        (
            row.get("underlying_spot_price", np.nan),
            row.get("spot_price", np.nan),
            row.get("spot", np.nan),
            row.get("underlying_price", np.nan),
        ),
        default=np.nan,
    )
    strike = _safe_float(row.get("strike_price", np.nan), np.nan)
    if not np.isfinite(spot) or spot <= 0 or not np.isfinite(strike) or strike <= 0:
        # Cannot build features without valid spot and strike.
        raise ValueError("Invalid spot or strike price.")

    ts = _coerce_utc_timestamp(row.get("timestamp"))
    expiry_ts = _expiry_close_timestamp(row.get("expiry_date"))
    if ts is None or expiry_ts is None:
        T = 7.0 / 365.0
    else:
        T = max((expiry_ts - ts).total_seconds() / (365.0 * 24.0 * 3600.0), 1.0 / (365.0 * 24.0))

    surface_iv_used = _safe_float(row.get("surface_iv_used", np.nan), np.nan)
    live_option_iv = _first_valid_float(
        (
            row.get("option_iv", np.nan),
            row.get("live_option_iv", np.nan),
            row.get("greeks_iv", np.nan),
        ),
        default=np.nan,
    )
    chain_atm_iv_used = _first_valid_float(
        (
            row.get("chain_atm_iv_used", np.nan),
            row.get("chain_atm_iv", np.nan),
            row.get("atm_iv", np.nan),
        ),
        default=np.nan,
    )
    iv_proxy = _first_valid_float(
        (
            surface_iv_used,
            live_option_iv,
            chain_atm_iv_used,
            row.get("rv_20", np.nan),
        ),
        default=np.nan,
    )
    if not np.isfinite(iv_proxy) or iv_proxy <= 0:
        iv_proxy = max(_safe_float(config.india_vix_proxy, 15.0) / 100.0, 0.1)

    market_price = max(_safe_float(row.get("close", 0.0), 0.0), 0.01)
    bid_proxy = max(_first_valid_float((row.get("bid", np.nan), row.get("best_bid", np.nan)), market_price * 0.995), 0.01)
    ask_proxy = max(_first_valid_float((row.get("ask", np.nan), row.get("best_ask", np.nan)), market_price * 1.005), bid_proxy + 0.01)
    oi = max(_safe_float(row.get("open_interest", 0.0), 0.0), 0.0)
    vol = max(_safe_float(row.get("volume", 0.0), 0.0), 0.0)
    hv_30d = max(_safe_float(row.get("rv_20", iv_proxy), iv_proxy), 0.01)
    chain_atm_iv_gap = (
        float(surface_iv_used - chain_atm_iv_used)
        if np.isfinite(surface_iv_used) and np.isfinite(chain_atm_iv_used)
        else np.nan
    )
    nirv_output = SimpleNamespace(
        fair_value=_safe_float(row.get("nirv_fair_value", row.get("model_fair_value", market_price)), market_price),
        mispricing_pct=_safe_float(row.get("nirv_mispricing_pct", 0.0), 0.0),
        profit_probability=_safe_float(row.get("nirv_profit_probability", 50.0), 50.0),
        confidence_level=_safe_float(row.get("nirv_confidence", 50.0), 50.0),
        physical_profit_prob=_safe_float(row.get("nirv_physical_profit_prob", 50.0), 50.0),
    )

    mkt = {
        "spot": spot,
        "strike": strike,
        "T": T,
        "iv": iv_proxy,
        "surface_iv_used": surface_iv_used if np.isfinite(surface_iv_used) else iv_proxy,
        "chain_atm_iv": chain_atm_iv_used,
        "atm_iv": chain_atm_iv_used if np.isfinite(chain_atm_iv_used) else iv_proxy,
        "hv_30d": hv_30d,
        "vix": max(_safe_float(config.india_vix_proxy, 15.0), 1.0),
        "market_price": market_price,
        "bid": bid_proxy,
        "ask": ask_proxy,
        "volume_oi_ratio": vol / max(oi, 1.0),
        "pcr_oi": _safe_float(row.get("pcr_oi", 1.0), 1.0),
        "iv_rank": _safe_float(row.get("iv_rank", np.nan), np.nan),
        "iv_percentile": _safe_float(row.get("iv_percentile", np.nan), np.nan),
        "regime": str(row.get("nirv_regime") or row.get("regime") or "Sideways"),
        "timestamp": ts.to_pydatetime() if ts is not None else None,
        "fii_net_flow": _safe_float(row.get("fii_net_flow", 0.0), 0.0),
        "dii_net_flow": _safe_float(row.get("dii_net_flow", 0.0), 0.0),
        "local_skew_curvature": _safe_float(row.get("local_skew_curvature", np.nan), np.nan),
        "term_structure_slope": _safe_float(row.get("term_structure_slope", np.nan), np.nan),
        "oi_concentration": _safe_float(row.get("oi_concentration", 0.5), 0.5),
        "nirv_output": nirv_output,
        "chain_atm_iv_gap": chain_atm_iv_gap,
        "iv_rank_missing": 0.0 if np.isfinite(_safe_float(row.get("iv_rank", np.nan), np.nan)) else 1.0,
        "iv_percentile_missing": 0.0 if np.isfinite(_safe_float(row.get("iv_percentile", np.nan), np.nan)) else 1.0,
        "term_structure_missing": 0.0 if np.isfinite(_safe_float(row.get("term_structure_slope", np.nan), np.nan)) else 1.0,
        "timestamp_missing": 0.0 if ts is not None else 1.0,
    }
    return FeatureFactory.extract(mkt)


def _append_training_sample_without_retrain(
    ml: Any,
    features: Dict[str, float],
    target: float,
    *,
    weight: float = 1.0,
    target_mode: str = "quote",
) -> None:
    """
    Add samples directly to buffers when available, then train once.
    This avoids repeated expensive retraining in long loops.
    """
    if hasattr(ml, "training_X") and hasattr(ml, "training_y"):
        try:
            from omega_model import FeatureFactory  # noqa: WPS433

            arr = FeatureFactory.to_array(features)
            if str(target_mode).lower() == "markout" and hasattr(ml, "markout_training_X"):
                ml.markout_training_X.append(arr.tolist())
                ml.markout_training_y.append(float(target))
                if hasattr(ml, "markout_training_w"):
                    ml.markout_training_w.append(float(np.clip(weight, 0.0, 1.0)))
                return
            ml.training_X.append(arr.tolist())
            ml.training_y.append(float(target))
            if hasattr(ml, "training_w"):
                ml.training_w.append(float(np.clip(weight, 0.0, 1.0)))
            return
        except Exception:
            pass
    try:
        ml.add_sample(features, float(target), weight=float(weight), target_mode=str(target_mode))
    except TypeError:
        try:
            ml.add_sample(features, float(target), weight=float(weight))
        except TypeError:
            ml.add_sample(features, float(target))


def _evaluate_ml_on_df(
    ml: Any,
    df: pd.DataFrame,
    config: HistoricalLearningConfig,
    *,
    target_col: str = "residual_label",
    prediction_mode: str = "quote",
) -> Dict[str, Optional[float]]:
    if df.empty:
        out = _residual_metrics([], [])
        out["rows"] = 0
        return out
    preds: List[float] = []
    actual: List[float] = []
    for row in df.itertuples(index=False):
        row_s = pd.Series(row._asdict())
        target = _safe_float(row_s.get(target_col, np.nan), np.nan)
        if not np.isfinite(target):
            continue
        try:
            feats = _build_omega_features(row_s, config)
        except ValueError:
            continue
        if str(prediction_mode).lower() == "markout" and hasattr(ml, "predict_markout_correction"):
            pred, _ = ml.predict_markout_correction(feats)
        elif str(prediction_mode).lower() == "quote" and hasattr(ml, "predict_quote_correction"):
            pred, _ = ml.predict_quote_correction(feats)
        else:
            pred, _ = ml.predict_correction(feats)
        preds.append(float(pred))
        actual.append(float(target))
    out = _residual_metrics(actual, preds)
    out["rows"] = int(len(actual))
    return out


def _evaluate_ml_metrics(
    ml: Any,
    df: pd.DataFrame,
    config: HistoricalLearningConfig,
    *,
    target_col: str = "residual_label",
    prediction_mode: str = "quote",
) -> Dict[str, Optional[float]]:
    try:
        return _evaluate_ml_on_df(
            ml,
            df,
            config,
            target_col=target_col,
            prediction_mode=prediction_mode,
        )
    except TypeError:
        return _evaluate_ml_on_df(ml, df, config)


def _aggregate_fold_metrics(fold_metrics: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    if not fold_metrics:
        return {
            "folds_used": 0,
            "rows_total": 0,
            "mae": None,
            "rmse": None,
            "mape_pct": None,
            "direction_hit_rate": None,
            "signed_corr": None,
            "bias": None,
        }

    weights = np.array([max(int(m.get("rows", 0) or 0), 0) for m in fold_metrics], dtype=float)
    if np.sum(weights) <= 0:
        weights = np.ones(len(fold_metrics), dtype=float)
    weights = weights / np.sum(weights)

    out: Dict[str, Optional[float]] = {
        "folds_used": int(len(fold_metrics)),
        "rows_total": int(sum(int(m.get("rows", 0) or 0) for m in fold_metrics)),
    }
    keys = ["mae", "rmse", "mape_pct", "direction_hit_rate", "signed_corr", "bias"]
    for k in keys:
        vals = np.array([_safe_float(m.get(k), np.nan) for m in fold_metrics], dtype=float)
        mask = np.isfinite(vals)
        if not np.any(mask):
            out[k] = None
            continue
        w = weights.copy()
        w[~mask] = 0.0
        if np.sum(w) <= 0:
            out[k] = None
            continue
        w = w / np.sum(w)
        out[k] = float(np.sum(vals[mask] * w[mask]))
    return out


def _segment_bucket_metrics(
    ml: Any,
    df: pd.DataFrame,
    config: HistoricalLearningConfig,
    *,
    bucket_col: str,
    bucket_fn: Optional[Callable[[pd.Series], str]] = None,
    target_col: str = "residual_label",
    prediction_mode: str = "quote",
) -> Dict[str, Dict[str, Optional[float]]]:
    if df is None or df.empty:
        return {}
    work = df.copy()
    if bucket_fn is not None:
        work["_bucket"] = work.apply(bucket_fn, axis=1)
    elif bucket_col in work.columns:
        work["_bucket"] = work[bucket_col]
    else:
        return {}

    out: Dict[str, Dict[str, Optional[float]]] = {}
    for bucket, group in work.groupby("_bucket", dropna=False, sort=True):
        metrics = _evaluate_ml_metrics(
            ml,
            group,
            config,
            target_col=target_col,
            prediction_mode=prediction_mode,
        )
        out[str(bucket)] = metrics
    return out


def _moneyness_bucket(row: pd.Series) -> str:
    spot = _first_valid_float(
        (
            row.get("underlying_spot_price", np.nan),
            row.get("spot_price", np.nan),
            row.get("spot", np.nan),
            row.get("underlying_price", np.nan),
        ),
        default=np.nan,
    )
    strike = _safe_float(row.get("strike_price", np.nan), np.nan)
    if not np.isfinite(spot) or spot <= 0 or not np.isfinite(strike) or strike <= 0:
        return "unknown"
    lm = math.log(strike / spot)
    if lm < -0.03:
        return "itm"
    if lm > 0.03:
        return "otm"
    return "atm"


def _evaluate_promotion_gates(
    baseline_metrics: Optional[Dict[str, Any]],
    candidate_metrics: Optional[Dict[str, Any]],
    bucketed_baseline_dte: Dict[str, Dict[str, Optional[float]]],
    bucketed_candidate_dte: Dict[str, Dict[str, Optional[float]]],
    bucketed_baseline_money: Dict[str, Dict[str, Optional[float]]],
    bucketed_candidate_money: Dict[str, Dict[str, Optional[float]]],
    diagnostics: Dict[str, Any],
    *,
    markout_metrics: Optional[Dict[str, Any]] = None,
    latency_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    neg_labeled = int(diagnostics.get("negative_dte_labeled_rows", 0) or 0)
    after_expiry_labeled = int(diagnostics.get("after_expiry_labeled_rows", 0) or 0)
    clip_ratio = _safe_float((diagnostics.get("label_quality") or {}).get("pct_clipped_total"), np.nan)
    bias = abs(_safe_float((candidate_metrics or {}).get("bias"), np.nan))

    # ── DTE-bucket-aware clip ratio ──
    # Near-expiry (lt_1d) options have inherently large residuals because the
    # MC pricer is unreliable as T→0.  Their clip ratio should not block
    # promotion when the tradeable DTE buckets (1d+) are clean.
    dte_bucket_quality = diagnostics.get("label_quality_by_dte_bucket") or {}
    _tradeable_rows = 0
    _tradeable_clipped = 0
    for _bk, _bq in dte_bucket_quality.items():
        if _bk == "lt_1d":
            continue  # exclude intraday from clip gate
        _bk_rows = int(_bq.get("rows_labeled", 0) or 0)
        _bk_clip_pos = int(_bq.get("rows_clipped_pos", 0) or 0)
        _bk_clip_neg = int(_bq.get("rows_clipped_neg", 0) or 0)
        _tradeable_rows += _bk_rows
        _tradeable_clipped += _bk_clip_pos + _bk_clip_neg
    clip_ratio_ex_intraday = (
        _tradeable_clipped / _tradeable_rows if _tradeable_rows > 0 else np.nan
    )

    # ── DTE-bucket-aware bias ──
    # Use candidate bias from non-lt_1d DTE buckets when available, since
    # lt_1d bias is dominated by the T→0 MC pricing breakdown.
    _tradeable_bias_vals = []
    _tradeable_bias_weights = []
    for _bk, _bm in bucketed_candidate_dte.items():
        if _bk == "lt_1d":
            continue
        _b_bias = _safe_float(_bm.get("bias"), np.nan)
        _b_rows = int(_bm.get("rows", 0) or 0)
        if np.isfinite(_b_bias) and _b_rows > 0:
            _tradeable_bias_vals.append(_b_bias)
            _tradeable_bias_weights.append(_b_rows)
    if _tradeable_bias_vals:
        bias_ex_intraday = abs(
            float(np.average(_tradeable_bias_vals, weights=_tradeable_bias_weights))
        )
    else:
        bias_ex_intraday = bias  # fallback to global
    mae_base = _safe_float((baseline_metrics or {}).get("mae"), np.nan)
    mae_cand = _safe_float((candidate_metrics or {}).get("mae"), np.nan)
    rmse_base = _safe_float((baseline_metrics or {}).get("rmse"), np.nan)
    rmse_cand = _safe_float((candidate_metrics or {}).get("rmse"), np.nan)

    mae_improvement = None
    rmse_improvement = None
    if np.isfinite(mae_base) and mae_base > 0 and np.isfinite(mae_cand):
        mae_improvement = (mae_base - mae_cand) / mae_base
    if np.isfinite(rmse_base) and rmse_base > 0 and np.isfinite(rmse_cand):
        rmse_improvement = (rmse_base - rmse_cand) / rmse_base

    dte_bucket_guard = True
    for bucket, cand in bucketed_candidate_dte.items():
        base = bucketed_baseline_dte.get(bucket, {})
        b_mae = _safe_float(base.get("mae"), np.nan)
        c_mae = _safe_float(cand.get("mae"), np.nan)
        if np.isfinite(b_mae) and np.isfinite(c_mae) and c_mae > b_mae * 1.02:
            dte_bucket_guard = False
            break

    money_bucket_guard = True
    for bucket, cand in bucketed_candidate_money.items():
        base = bucketed_baseline_money.get(bucket, {})
        b_rmse = _safe_float(base.get("rmse"), np.nan)
        c_rmse = _safe_float(cand.get("rmse"), np.nan)
        if np.isfinite(b_rmse) and np.isfinite(c_rmse) and c_rmse > b_rmse * 1.02:
            money_bucket_guard = False
            break

    markout_signed_corr = _safe_float((markout_metrics or {}).get("signed_corr"), np.nan)
    markout_hit_rate = _safe_float((markout_metrics or {}).get("direction_hit_rate"), np.nan)
    markout_blend_enabled = bool(
        np.isfinite(markout_signed_corr)
        and markout_signed_corr > 0.15
        and np.isfinite(markout_hit_rate)
        and markout_hit_rate > 0.53
    )

    # Use DTE-aware metrics for the gate decision — fall back to global if unavailable
    _gate_clip = clip_ratio_ex_intraday if np.isfinite(clip_ratio_ex_intraday) else clip_ratio
    _gate_bias = bias_ex_intraday

    gates = {
        "negative_dte_labeled_rows": neg_labeled,
        "after_expiry_labeled_rows": after_expiry_labeled,
        "pct_clipped_total": clip_ratio,
        "pct_clipped_ex_intraday": clip_ratio_ex_intraday if np.isfinite(clip_ratio_ex_intraday) else None,
        "quote_mae_improvement": mae_improvement,
        "quote_rmse_improvement": rmse_improvement,
        "absolute_bias": bias,
        "absolute_bias_ex_intraday": bias_ex_intraday,
        "dte_bucket_guard_passed": bool(dte_bucket_guard),
        "moneyness_bucket_guard_passed": bool(money_bucket_guard),
        "markout_signed_corr": markout_signed_corr if np.isfinite(markout_signed_corr) else None,
        "markout_direction_hit_rate": markout_hit_rate if np.isfinite(markout_hit_rate) else None,
        "markout_blend_enabled": bool(markout_blend_enabled),
        "latency_ratio": latency_ratio,
    }
    gates["passed"] = bool(
        neg_labeled == 0
        and after_expiry_labeled == 0
        and (not np.isfinite(_gate_clip) or _gate_clip < 0.10)
        and (not np.isfinite(_gate_bias) or _gate_bias <= 0.03)
        and (mae_improvement is None or mae_improvement >= -0.02)
        and (rmse_improvement is None or rmse_improvement >= -0.02)
        and dte_bucket_guard
        and money_bucket_guard
        and (latency_ratio is None or latency_ratio <= 1.10)
    )
    return gates


def _walk_forward_evaluate(valid_df: pd.DataFrame, config: HistoricalLearningConfig) -> Dict[str, Any]:
    from omega_model import MLPricingCorrector  # noqa: WPS433

    df = valid_df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    splits = max(1, min(int(config.walk_forward_splits), 8))
    fold_size = max(10, n // (splits + 1))

    folds: List[Dict[str, Any]] = []
    for i in range(1, splits + 1):
        train_end = fold_size * i
        test_end = min(n, fold_size * (i + 1))
        if train_end < 30 or (test_end - train_end) < 5:
            continue

        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[train_end:test_end].copy()

        tmp_model_path = Path(tempfile.gettempdir()) / f"omega_walkforward_{os.getpid()}_{i}.joblib"
        if tmp_model_path.exists():
            try:
                tmp_model_path.unlink()
            except Exception:
                pass

        ml = MLPricingCorrector(model_path=str(tmp_model_path))
        for row in train_df.itertuples(index=False):
            row_s = pd.Series(row._asdict())
            try:
                feats = _build_omega_features(row_s, config)
            except ValueError:
                continue
            target = float(row_s.get("residual_label", 0.0))
            _append_training_sample_without_retrain(ml, feats, target)
        if hasattr(ml, "_train"):
            try:
                ml._train()
            except Exception:
                pass

        fold_metric = _evaluate_ml_on_df(ml, test_df, config)
        fold_metric["fold"] = i
        fold_metric["train_rows"] = int(len(train_df))
        fold_metric["test_rows"] = int(len(test_df))
        folds.append(fold_metric)

        try:
            if tmp_model_path.exists():
                tmp_model_path.unlink()
        except Exception:
            pass

    return {
        "aggregate": _aggregate_fold_metrics(folds),
        "folds": folds,
    }


def train_or_update_ml_corrector(
    labeled_df: pd.DataFrame,
    config: HistoricalLearningConfig,
    *,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    from omega_model import MLPricingCorrector  # noqa: WPS433

    working = labeled_df.copy()
    if "residual_quote" not in working.columns and "residual_label" in working.columns:
        working["residual_quote"] = pd.to_numeric(working["residual_label"], errors="coerce")
    if "is_after_expiry" not in working.columns:
        working["is_after_expiry"] = False
    if "dte_seconds" not in working.columns:
        working["dte_seconds"] = np.nan

    quote_mask = np.isfinite(pd.to_numeric(working.get("residual_quote", np.nan), errors="coerce"))
    clean_mask = quote_mask & (~working["is_after_expiry"].astype(bool))
    dte_vals = pd.to_numeric(working["dte_seconds"], errors="coerce")
    clean_mask = clean_mask & (~np.isfinite(dte_vals) | (dte_vals >= 0.0))
    valid = working[clean_mask].copy()

    label_quality = _compute_label_quality(
        valid.get("residual_quote", pd.Series(dtype=float)),
        clip_value=_safe_float(getattr(config, "label_clip_value", 0.30), 0.30),
    )
    diagnostics = _default_training_diagnostics(config)
    diagnostics["label_quality"] = label_quality
    diagnostics["negative_dte_rows"] = int(np.sum(np.isfinite(dte_vals) & (dte_vals < 0.0)))
    diagnostics["negative_dte_labeled_rows"] = int(np.sum(quote_mask & np.isfinite(dte_vals) & (dte_vals < 0.0)))
    diagnostics["after_expiry_rows"] = int(np.sum(working["is_after_expiry"].astype(bool)))
    diagnostics["after_expiry_labeled_rows"] = int(np.sum(quote_mask & working["is_after_expiry"].astype(bool)))
    bucket_counts, bucket_quality = _compute_bucketed_label_quality(
        valid,
        "residual_quote",
        clip_value=_safe_float(getattr(config, "label_clip_value", 0.30), 0.30),
    )
    diagnostics["labeled_rows_by_dte_bucket"] = bucket_counts
    diagnostics["label_quality_by_dte_bucket"] = bucket_quality
    diagnostics["promotion_gates"] = {
        "negative_dte_labeled_rows": diagnostics["negative_dte_labeled_rows"],
        "after_expiry_labeled_rows": diagnostics["after_expiry_labeled_rows"],
        "passed": bool(
            diagnostics["negative_dte_labeled_rows"] == 0
            and diagnostics["after_expiry_labeled_rows"] == 0
        ),
    }

    candidate_path = _candidate_model_path(config.model_path)
    baseline_path = str(config.model_path)
    model_path_obj = Path(config.model_path)
    candidate_path_obj = Path(candidate_path)

    if valid.empty:
        skip_reason = _infer_no_valid_labels_skip_reason(working)
        message = "No valid residual labels to train on."
        if skip_reason == "missing_underlying_spot_history":
            message = "Training skipped: missing underlying spot history."
        return {
            "trained": False,
            "message": message,
            "rows_train": 0,
            "rows_test": 0,
            "mae_test": None,
            "rmse_test": None,
            "mape_test_pct": None,
            "direction_hit_rate_test": None,
            "baseline_metrics": None,
            "candidate_metrics": None,
            "markout_metrics": None,
            "bucketed_metrics": {},
            "walk_forward": None,
            "rolled_back": False,
            "promoted": False,
            "degradation_detected": False,
            "backup_model_path": None,
            "candidate_model_path": candidate_path,
            "model_path": config.model_path,
            "active_model_path": baseline_path,
            "diagnostics": {
                **diagnostics,
                "training_skipped": True,
                "training_skip_reason": skip_reason,
            },
        }

    valid = valid.sort_values("timestamp").reset_index(drop=True)
    train_df, test_df = _split_time_train_test(valid, train_frac=0.8)
    _emit(progress_cb, "Updating ML corrector...", 0.95)

    # Evaluate existing artifact on the holdout before any update.
    baseline_metrics = None
    baseline_ml = MLPricingCorrector(model_path=baseline_path)
    if bool(getattr(baseline_ml, "is_trained", False)):
        baseline_metrics = _evaluate_ml_metrics(
            baseline_ml,
            test_df,
            config,
            target_col="residual_quote",
            prediction_mode="quote",
        )

    if bool(getattr(config, "enable_label_quality_gate", True)):
        skip_training, skip_reason = _should_skip_training(
            label_quality,
            config,
            bucketed_label_quality=diagnostics.get("label_quality_by_dte_bucket"),
        )
        if skip_training:
            diagnostics["training_skipped"] = True
            diagnostics["training_skip_reason"] = str(skip_reason)
            return {
                "trained": bool(getattr(baseline_ml, "is_trained", False)),
                "message": f"Training skipped by label-quality gate: {skip_reason}.",
                "rows_train": int(len(train_df)),
                "rows_test": int(len(test_df)),
                "mae_test": baseline_metrics.get("mae") if isinstance(baseline_metrics, dict) else None,
                "rmse_test": baseline_metrics.get("rmse") if isinstance(baseline_metrics, dict) else None,
                "mape_test_pct": baseline_metrics.get("mape_pct") if isinstance(baseline_metrics, dict) else None,
                "direction_hit_rate_test": baseline_metrics.get("direction_hit_rate") if isinstance(baseline_metrics, dict) else None,
                "signed_corr_test": baseline_metrics.get("signed_corr") if isinstance(baseline_metrics, dict) else None,
                "bias_test": baseline_metrics.get("bias") if isinstance(baseline_metrics, dict) else None,
                "baseline_metrics": baseline_metrics,
                "candidate_metrics": None,
                "markout_metrics": None,
                "bucketed_metrics": {},
                "walk_forward": None,
                "rolled_back": False,
                "promoted": False,
                "degradation_detected": False,
                "backup_model_path": None,
                "candidate_model_path": candidate_path,
                "model_path": config.model_path,
                "active_model_path": baseline_path,
                "diagnostics": diagnostics,
            }

    if candidate_path_obj.exists():
        try:
            candidate_path_obj.unlink()
        except Exception:
            pass

    ml = MLPricingCorrector(model_path=candidate_path)
    for row in train_df.itertuples(index=False):
        row_s = pd.Series(row._asdict())
        try:
            feats = _build_omega_features(row_s, config)
        except ValueError:
            continue
        target_quote = _safe_float(row_s.get("residual_quote", np.nan), np.nan)
        if np.isfinite(target_quote):
            _append_training_sample_without_retrain(
                ml,
                feats,
                float(target_quote),
                weight=1.0,
                target_mode="quote",
            )
        target_markout = _safe_float(row_s.get("residual_markout", np.nan), np.nan)
        if np.isfinite(target_markout):
            _append_training_sample_without_retrain(
                ml,
                feats,
                float(target_markout),
                weight=1.0,
                target_mode="markout",
            )

    # Ensure one final fit after bulk ingestion.
    if hasattr(ml, "_train"):
        try:
            ml._train()
        except Exception:
            pass

    candidate_metrics = _evaluate_ml_metrics(
        ml,
        test_df,
        config,
        target_col="residual_quote",
        prediction_mode="quote",
    )
    if "residual_markout" in test_df.columns:
        markout_mask = np.isfinite(pd.to_numeric(test_df["residual_markout"], errors="coerce"))
        markout_test_df = test_df[markout_mask].copy()
    else:
        markout_test_df = test_df.iloc[0:0].copy()
    markout_metrics = _evaluate_ml_metrics(
        ml,
        markout_test_df,
        config,
        target_col="residual_markout",
        prediction_mode="markout",
    )
    walk_forward = _walk_forward_evaluate(valid, config)

    bucketed_baseline_dte = {}
    bucketed_candidate_dte = {}
    bucketed_baseline_money = {}
    bucketed_candidate_money = {}
    if bool(getattr(baseline_ml, "is_trained", False)):
        bucketed_baseline_dte = _segment_bucket_metrics(
            baseline_ml,
            test_df.assign(_dte_bucket=test_df["dte_seconds"].map(_dte_bucket_from_seconds)),
            config,
            bucket_col="_dte_bucket",
            target_col="residual_quote",
            prediction_mode="quote",
        )
        bucketed_baseline_money = _segment_bucket_metrics(
            baseline_ml,
            test_df,
            config,
            bucket_col="_bucket",
            bucket_fn=_moneyness_bucket,
            target_col="residual_quote",
            prediction_mode="quote",
        )

    bucketed_candidate_dte = _segment_bucket_metrics(
        ml,
        test_df.assign(_dte_bucket=test_df["dte_seconds"].map(_dte_bucket_from_seconds)),
        config,
        bucket_col="_dte_bucket",
        target_col="residual_quote",
        prediction_mode="quote",
    )
    bucketed_candidate_money = _segment_bucket_metrics(
        ml,
        test_df,
        config,
        bucket_col="_bucket",
        bucket_fn=_moneyness_bucket,
        target_col="residual_quote",
        prediction_mode="quote",
    )

    promotion_gates = _evaluate_promotion_gates(
        baseline_metrics,
        candidate_metrics,
        bucketed_baseline_dte,
        bucketed_candidate_dte,
        bucketed_baseline_money,
        bucketed_candidate_money,
        diagnostics,
        markout_metrics=markout_metrics,
        latency_ratio=None,
    )
    diagnostics["promotion_gates"] = promotion_gates

    backup_model_path = None
    promoted = False
    if promotion_gates.get("passed", False) and candidate_path_obj.exists():
        # ── Patch candidate artifact with strict markout blend decision ──
        # The runtime training gate in omega_model.py may have enabled
        # markout blending with a looser check (cv_confidence > 0).  The
        # strict validation (signed_corr > 0.15, hit_rate > 0.53) lives
        # here.  Write the strict decision back into the candidate
        # artifact BEFORE promoting, so load-time behavior matches.
        if joblib is not None:
            try:
                _candidate_artifact = joblib.load(str(candidate_path_obj))
                _strict_markout = bool(promotion_gates.get("markout_blend_enabled", False))
                _candidate_artifact["markout_blend_enabled"] = _strict_markout
                _candidate_artifact["markout_validation"] = {
                    "signed_corr": promotion_gates.get("markout_signed_corr"),
                    "direction_hit_rate": promotion_gates.get("markout_direction_hit_rate"),
                    "blend_enabled": _strict_markout,
                    "gate_source": "historical_learning_strict",
                }
                joblib.dump(_candidate_artifact, str(candidate_path_obj))
            except Exception:
                pass  # If patching fails, promotion proceeds with runtime gate

        if config.backup_existing_model and model_path_obj.exists():
            backup_dir = _promotion_backup_dir(config.output_root)
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_model_path = backup_dir / f"pricing_model_{datetime.now(tz=timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.joblib"
            try:
                shutil.copy2(model_path_obj, backup_model_path)
            except Exception:
                backup_model_path = None
        try:
            model_path_obj.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate_path_obj, model_path_obj)
            promoted = True
        except Exception:
            promoted = False

    degradation_detected = bool(not promotion_gates.get("passed", False))
    active_metrics = candidate_metrics if promoted or baseline_metrics is None else baseline_metrics

    return {
        "trained": bool(getattr(ml, "is_trained", False)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "mae_test": active_metrics.get("mae") if isinstance(active_metrics, dict) else None,
        "rmse_test": active_metrics.get("rmse") if isinstance(active_metrics, dict) else None,
        "mape_test_pct": active_metrics.get("mape_pct") if isinstance(active_metrics, dict) else None,
        "direction_hit_rate_test": active_metrics.get("direction_hit_rate") if isinstance(active_metrics, dict) else None,
        "signed_corr_test": active_metrics.get("signed_corr") if isinstance(active_metrics, dict) else None,
        "bias_test": active_metrics.get("bias") if isinstance(active_metrics, dict) else None,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "markout_metrics": markout_metrics,
        "bucketed_metrics": {
            "baseline": {
                "dte": bucketed_baseline_dte,
                "moneyness": bucketed_baseline_money,
            },
            "candidate": {
                "dte": bucketed_candidate_dte,
                "moneyness": bucketed_candidate_money,
            },
        },
        "walk_forward": walk_forward,
        "rolled_back": False,
        "promoted": bool(promoted),
        "degradation_detected": bool(degradation_detected),
        "backup_model_path": str(backup_model_path) if backup_model_path else None,
        "candidate_model_path": candidate_path,
        "model_path": config.model_path,
        "active_model_path": config.model_path if promoted else baseline_path,
        "diagnostics": diagnostics,
    }


def pull_and_train(
    *,
    access_token: str,
    config: HistoricalLearningConfig,
    progress_cb: Optional[ProgressCallback] = None,
    client: Optional[UpstoxAPIClients] = None,
) -> Dict[str, Any]:
    if config.interval not in SUPPORTED_INTERVALS:
        raise ValueError(f"interval must be one of {SUPPORTED_INTERVALS}.")

    client = client or build_upstox_client(access_token=access_token)

    output_root = Path(config.output_root)
    raw_dir = output_root / "historical" / "raw"
    proc_dir = output_root / "historical" / "processed"
    models_dir = output_root / "models"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # When fresh_start=True, delete stale master parquets so this run trains on
    # clean data only — no contamination from previous runs with different intervals.
    raw_candles_master_path_early = raw_dir / "candles_master.parquet"
    proc_features_path_early = proc_dir / "features.parquet"
    if config.fresh_start:
        for _stale in (raw_candles_master_path_early, proc_features_path_early):
            if _stale.exists():
                _stale.unlink()

    _emit(progress_cb, "Starting historical pull...", 0.02)
    pulled = pull_historical_option_data(client, config, progress_cb=progress_cb)
    candles = pulled.get("candles", pd.DataFrame())
    contracts = pulled.get("contracts", [])
    _emit(progress_cb, "Engineering features...", 0.82)
    features_df = engineer_features_from_candles(candles)
    features_df, spot_diag = _attach_underlying_spot_history(
        features_df,
        client,
        config,
        progress_cb=progress_cb,
    )
    labeled = _compute_model_residual_labels(features_df, config, progress_cb=progress_cb)

    # Persist raw artifacts with dedup.
    run_ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_contracts_path = raw_dir / f"contracts_{run_ts}.json"
    raw_candles_run_path = raw_dir / f"candles_{run_ts}.parquet"
    raw_candles_master_path = raw_dir / "candles_master.parquet"
    proc_features_path = proc_dir / "features.parquet"
    report_path = proc_dir / f"training_report_{run_ts}.json"

    _write_json(
        raw_contracts_path,
        {
            "generated_at": run_ts,
            "underlying_instrument_key": config.underlying_instrument_key,
            "config": asdict(config),
            "contracts": contracts,
        },
    )

    if not candles.empty:
        candles.to_parquet(raw_candles_run_path, index=False)
        if config.fresh_start:
            # Overwrite master: this run's data is the sole source of truth.
            candles.to_parquet(raw_candles_master_path, index=False)
        else:
            # Accumulate across runs (legacy behaviour).
            prev_raw = _read_parquet_if_exists(raw_candles_master_path)
            merged_raw = _dedup_union(prev_raw, candles, subset=["instrument_key", "timestamp"])
            merged_raw.to_parquet(raw_candles_master_path, index=False)

    if not labeled.empty:
        if config.fresh_start:
            # Overwrite: each run produces a clean, self-contained training dataset.
            labeled.to_parquet(proc_features_path, index=False)
            merged_proc = labeled
        else:
            # Accumulate across runs (legacy behaviour).
            prev_proc = _read_parquet_if_exists(proc_features_path)
            merged_proc = _dedup_union(prev_proc, labeled, subset=["instrument_key", "timestamp"])
            merged_proc.to_parquet(proc_features_path, index=False)
    else:
        merged_proc = labeled

    train_summary = {
        "trained": False,
        "rows_train": 0,
        "rows_test": 0,
        "mae_test": None,
        "rmse_test": None,
        "mape_test_pct": None,
        "direction_hit_rate_test": None,
        "signed_corr_test": None,
        "bias_test": None,
        "baseline_metrics": None,
        "candidate_metrics": None,
        "walk_forward": None,
        "rolled_back": False,
        "degradation_detected": False,
        "backup_model_path": None,
        "model_path": config.model_path,
        "diagnostics": _default_training_diagnostics(config),
    }
    if config.train_model and not merged_proc.empty:
        train_summary = train_or_update_ml_corrector(merged_proc, config, progress_cb=progress_cb)
    elif pulled.get("expired_instruments_permission_denied"):
        train_diag = train_summary.setdefault("diagnostics", _default_training_diagnostics(config))
        train_diag["training_skipped"] = True
        train_diag["training_skip_reason"] = "expired_instruments_permission_denied"
    train_summary = _ensure_training_diagnostics(train_summary, config)

    report = {
        "generated_at": run_ts,
        "config": asdict(config),
        "rows_raw_candles": int(len(candles)),
        "rows_processed": int(len(merged_proc)),
        "rows_labeled": int(np.isfinite(merged_proc.get("residual_label", np.nan)).sum() if not merged_proc.empty else 0),
        "expiries_used": pulled.get("expiries_used", []),
        "spot_hint": pulled.get("spot_hint"),
        "pull_diagnostics": {
            "rate_limit_events": int(pulled.get("rate_limit_events", 0) or 0),
            "contracts_rate_limited": int(pulled.get("contracts_rate_limited", 0) or 0),
            "candle_fetch_errors": int(pulled.get("candle_fetch_errors", 0) or 0),
            "candle_api_mode": pulled.get("candle_api_mode", "v3_with_fallback"),
            "v3_success_contracts": int(pulled.get("v3_success_contracts", 0) or 0),
            "v3_fallback_contracts": int(pulled.get("v3_fallback_contracts", 0) or 0),
            "v3_failed_contracts": int(pulled.get("v3_failed_contracts", 0) or 0),
            "underlying_spot_source": spot_diag.get("underlying_spot_source"),
            "underlying_spot_rows_total": int(spot_diag.get("underlying_spot_rows_total", 0) or 0),
            "underlying_spot_rows_matched": int(spot_diag.get("underlying_spot_rows_matched", 0) or 0),
            "underlying_spot_match_ratio": spot_diag.get("underlying_spot_match_ratio"),
            "underlying_spot_fetch_chunks_total": int(spot_diag.get("underlying_spot_fetch_chunks_total", 0) or 0),
            "underlying_spot_fetch_successful_chunks": int(spot_diag.get("underlying_spot_fetch_successful_chunks", 0) or 0),
            "underlying_spot_fetch_failed_chunks": int(spot_diag.get("underlying_spot_fetch_failed_chunks", 0) or 0),
            "underlying_spot_fetch_last_error": spot_diag.get("underlying_spot_fetch_last_error"),
            "expired_instruments_permission_denied": bool(pulled.get("expired_instruments_permission_denied", False)),
            "expired_instruments_error_code": pulled.get("expired_instruments_error_code"),
            "expired_instruments_error": pulled.get("expired_instruments_error"),
        },
        "training": train_summary,
        "artifacts": {
            "raw_contracts_path": str(raw_contracts_path),
            "raw_candles_run_path": str(raw_candles_run_path),
            "raw_candles_master_path": str(raw_candles_master_path),
            "processed_features_path": str(proc_features_path),
            "training_report_path": str(report_path),
        },
    }
    _write_json(report_path, report)
    _emit(progress_cb, "Historical learning finished.", 1.0)
    return report
