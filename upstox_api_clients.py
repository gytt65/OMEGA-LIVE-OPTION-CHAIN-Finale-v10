#!/usr/bin/env python3
"""
Upstox API clients (additive module for historical learning and data ingestion).

Design goals:
- Keep integration minimal and backward compatible.
- Use documented endpoints and Bearer-token auth.
- Validate parameters and return clean Python structures.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import pandas as pd
import requests


DEFAULT_BASE_URL = "https://api.upstox.com"


class UpstoxAPIError(RuntimeError):
    """Raised when an Upstox API request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        path: Optional[str] = None,
        error_code: Optional[str] = None,
        permission_denied: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.path = path
        self.error_code = error_code
        self.permission_denied = bool(permission_denied)


def _extract_error_code(payload: Any) -> Optional[str]:
    if isinstance(payload, dict):
        for key in ("errorCode", "error_code", "code"):
            val = str(payload.get(key) or "").strip()
            if val:
                return val
        errors = payload.get("errors")
        if isinstance(errors, list):
            for item in errors:
                code = _extract_error_code(item)
                if code:
                    return code
        for value in payload.values():
            code = _extract_error_code(value)
            if code:
                return code
    if isinstance(payload, list):
        for item in payload:
            code = _extract_error_code(item)
            if code:
                return code
    return None


def _is_permission_denied_error(
    *,
    status_code: int,
    error_code: Optional[str],
    body_text: str,
) -> bool:
    msg = str(body_text or "").lower()
    code = str(error_code or "").upper()
    if code == "UDAPI100067":
        return True
    if status_code not in (401, 403):
        return False
    return "read only token" in msg or "not permitted" in msg or "permission" in msg


def _best_effort_load_env(config_env_path: Optional[Union[str, Path]] = None) -> None:
    """
    Load environment values from `config.env`.

    Priority is still controlled by callers (`os.environ` first).
    """
    env_path = Path(config_env_path) if config_env_path else Path(__file__).resolve().parent / "config.env"
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except Exception:
        pass

    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        # Fail-open: env loading should never break the app.
        return


def _validate_non_empty(value: str, name: str) -> str:
    out = str(value or "").strip()
    if not out:
        raise ValueError(f"{name} is required.")
    return out


def _validate_date_yyyy_mm_dd(value: str, name: str) -> str:
    value = _validate_non_empty(value, name)
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{name} must be in YYYY-MM-DD format.") from exc
    return value


def _expiry_date_candidates(value: str, name: str) -> List[str]:
    """
    Validate expiry date in strict YYYY-MM-DD format per Upstox API docs.

    Returns a single-element list for backward compatibility with callers
    that iterate over candidates.
    """
    value = _validate_date_yyyy_mm_dd(value, name)
    return [value]


def _normalize_instrument_keys(
    instrument_keys: Union[str, Sequence[str]],
    *,
    max_count: Optional[int] = None,
    name: str = "instrument_key",
) -> List[str]:
    if isinstance(instrument_keys, str):
        keys = [k.strip() for k in instrument_keys.split(",") if k.strip()]
    else:
        keys = [str(k).strip() for k in instrument_keys if str(k).strip()]

    if not keys:
        raise ValueError(f"At least one {name} is required.")
    if max_count is not None and len(keys) > max_count:
        raise ValueError(f"{name} supports at most {max_count} values per request.")
    return keys


def _json_success_or_raise(payload: Dict[str, Any], *, endpoint: str) -> Dict[str, Any]:
    status = payload.get("status")
    if status is not None and str(status).lower() != "success":
        err = payload.get("errors") or payload.get("message") or payload
        raise UpstoxAPIError(f"{endpoint} returned non-success status: {err}")
    return payload


def _extract_payload_items(payload: Dict[str, Any]) -> Union[List[Any], Dict[str, Any]]:
    data = payload.get("data", {})
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            return data["data"]
        if "candles" in data and isinstance(data["candles"], list):
            return data["candles"]
        return data
    if isinstance(data, list):
        return data
    return []


def _candles_to_dataframe(candles: Sequence[Sequence[Any]]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "open_interest",
            ]
        )

    raw_df = pd.DataFrame(list(candles))
    if raw_df.empty:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume", "open_interest"]
        )

    column_order = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"]
    col_count = min(raw_df.shape[1], len(column_order))
    raw_df = raw_df.iloc[:, :col_count].copy()
    raw_df.columns = column_order[:col_count]
    for missing in column_order[col_count:]:
        raw_df[missing] = 0.0

    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], utc=True, errors="coerce")
    for c in ["open", "high", "low", "close", "volume", "open_interest"]:
        raw_df[c] = pd.to_numeric(raw_df[c], errors="coerce")

    raw_df = raw_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return raw_df[column_order]


def _short_error_text(err: Any, limit: int = 240) -> Optional[str]:
    text = str(err or "").strip()
    if not text:
        return None
    return text[:limit] + ("..." if len(text) > limit else "")


@dataclass
class RetryConfig:
    retries: int = 4
    backoff_seconds: float = 1.5
    timeout_seconds: float = 20.0


class UpstoxBaseClient:
    """
    Base client with retries, validation and clean errors.
    """

    def __init__(
        self,
        access_token: Optional[str] = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        retry: Optional[RetryConfig] = None,
        config_env_path: Optional[Union[str, Path]] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        _best_effort_load_env(config_env_path)

        self.base_url = base_url.rstrip("/")
        self.retry = retry or RetryConfig()
        self.session = session or requests.Session()
        self.access_token = (
            access_token
            or os.environ.get("UPSTOX_ACCESS_TOKEN")
            or os.environ.get("UPSTOX_API_ACCESS_TOKEN")
            or ""
        )
        if not self.access_token:
            raise ValueError(
                "Upstox access token is required. Provide it explicitly or set UPSTOX_ACCESS_TOKEN."
            )

    def _headers(self, api_version: Optional[str] = None) -> Dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.access_token}",
        }
        if api_version:
            headers["Api-Version"] = api_version
        return headers

    def _get(self, path: str, *, params: Optional[Dict[str, Any]] = None, api_version: Optional[str] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Optional[Exception] = None
        retries = max(int(self.retry.retries), 0)
        timeout = max(float(self.retry.timeout_seconds), 1.0)
        backoff = max(float(self.retry.backoff_seconds), 0.0)

        for attempt in range(retries + 1):
            try:
                response = self.session.get(
                    url,
                    params=params or None,
                    headers=self._headers(api_version=api_version),
                    timeout=timeout,
                )
                if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    _sleep = min(backoff * (2 ** attempt), 30.0)  # cap at 30 s
                    if response.status_code == 429:
                        try:
                            _sleep = min(float(response.headers.get("Retry-After", _sleep)), 60.0)
                        except (ValueError, TypeError):
                            pass
                    time.sleep(_sleep)
                    continue

                if response.status_code >= 400:
                    body = (response.text or "").strip()
                    payload_for_error: Any = None
                    try:
                        payload_for_error = response.json()
                    except Exception:
                        payload_for_error = None
                    error_code = _extract_error_code(payload_for_error)
                    body_short = body[:400] + ("..." if len(body) > 400 else "")
                    raise UpstoxAPIError(
                        f"HTTP {response.status_code} for {path}: {body_short}",
                        status_code=response.status_code,
                        path=path,
                        error_code=error_code,
                        permission_denied=_is_permission_denied_error(
                            status_code=response.status_code,
                            error_code=error_code,
                            body_text=body,
                        ),
                    )

                payload = response.json()
                if not isinstance(payload, dict):
                    raise UpstoxAPIError(f"Unexpected JSON shape for {path}.")
                return payload
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as exc:
                last_error = exc
                if attempt >= retries:
                    break
                time.sleep(min(backoff * (2 ** attempt), 30.0))  # cap at 30 s

        raise UpstoxAPIError(f"Request failed for {path}: {last_error}")


class UpstoxAPIClients(UpstoxBaseClient):
    """
    Clients for Upstox endpoints used by the OMEGA historical-learning flow.
    """

    EXPIRED_CANDLE_INTERVALS = {"1minute", "3minute", "5minute", "15minute", "30minute", "day"}
    OHLC_INTERVALS = {"I1", "I30", "1d"}
    LEGACY_INTERVAL_TO_V3 = {
        "1minute": ("minutes", 1),
        "3minute": ("minutes", 3),
        "5minute": ("minutes", 5),
        "15minute": ("minutes", 15),
        "30minute": ("minutes", 30),
        "day": ("days", 1),
    }
    V3_HISTORICAL_UNITS = {"minutes", "hours", "days", "weeks", "months"}

    def get_option_contracts(
        self,
        instrument_key: str,
        *,
        expiry_date: Optional[str] = None,
        page: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        instrument_key = _validate_non_empty(instrument_key, "instrument_key")
        params: Dict[str, Any] = {"instrument_key": instrument_key}
        if expiry_date:
            params["expiry_date"] = _validate_date_yyyy_mm_dd(expiry_date, "expiry_date")
        if page is not None:
            params["page"] = int(page)

        payload = self._get("/v2/option/contract", params=params, api_version="2.0")
        _json_success_or_raise(payload, endpoint="get_option_contracts")
        data = _extract_payload_items(payload)
        return list(data) if isinstance(data, list) else []

    def get_expired_historical_candle_data(
        self,
        *,
        expired_instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
    ) -> pd.DataFrame:
        expired_instrument_key = _validate_non_empty(expired_instrument_key, "expired_instrument_key")
        interval = _validate_non_empty(interval, "interval")
        if interval not in self.EXPIRED_CANDLE_INTERVALS:
            raise ValueError(
                f"interval must be one of {sorted(self.EXPIRED_CANDLE_INTERVALS)}."
            )

        to_date = _validate_date_yyyy_mm_dd(to_date, "to_date")
        from_date = _validate_date_yyyy_mm_dd(from_date, "from_date")
        if from_date > to_date:
            raise ValueError("from_date must be <= to_date.")

        key_enc = quote(expired_instrument_key, safe="")
        path = (
            f"/v2/expired-instruments/historical-candle/"
            f"{key_enc}/{interval}/{to_date}/{from_date}"
        )
        payload = self._get(path, api_version="2.0")
        _json_success_or_raise(payload, endpoint="get_expired_historical_candle_data")
        data = _extract_payload_items(payload)
        candles = data if isinstance(data, list) else []
        return _candles_to_dataframe(candles)

    def _legacy_interval_to_v3(self, interval: str) -> Tuple[str, int]:
        interval = _validate_non_empty(interval, "interval")
        mapped = self.LEGACY_INTERVAL_TO_V3.get(interval)
        if mapped is None:
            raise ValueError(
                f"interval must be one of {sorted(self.LEGACY_INTERVAL_TO_V3)}."
            )
        return mapped

    def _validate_v3_historical_interval(self, unit: str, interval: int) -> Tuple[str, int]:
        unit = _validate_non_empty(unit, "unit").lower()
        interval = int(interval)
        if unit not in self.V3_HISTORICAL_UNITS:
            raise ValueError(f"unit must be one of {sorted(self.V3_HISTORICAL_UNITS)}.")
        if interval <= 0:
            raise ValueError("interval must be > 0.")
        if unit == "minutes" and not (1 <= interval <= 300):
            raise ValueError("minutes interval must be between 1 and 300.")
        if unit == "hours" and not (1 <= interval <= 5):
            raise ValueError("hours interval must be between 1 and 5.")
        if unit in {"days", "weeks", "months"} and interval != 1:
            raise ValueError(f"{unit} interval must be 1.")
        return unit, interval

    @staticmethod
    def _v3_chunk_days(unit: str, interval: int) -> int:
        if unit == "minutes":
            return 31 if interval <= 15 else 92
        if unit == "hours":
            return 92
        if unit == "days":
            return 3650
        # Conservative bound for week/month to keep payload sizes manageable.
        return 3650

    def _iter_v3_chunks(
        self,
        *,
        unit: str,
        interval: int,
        from_date: str,
        to_date: str,
    ) -> List[Tuple[str, str]]:
        from_date = _validate_date_yyyy_mm_dd(from_date, "from_date")
        to_date = _validate_date_yyyy_mm_dd(to_date, "to_date")
        if from_date > to_date:
            raise ValueError("from_date must be <= to_date.")

        from_dt = datetime.strptime(from_date, "%Y-%m-%d")
        to_dt = datetime.strptime(to_date, "%Y-%m-%d")
        max_days = self._v3_chunk_days(unit, interval)

        chunks: List[Tuple[str, str]] = []
        start = from_dt
        while start <= to_dt:
            end = min(start + timedelta(days=max(max_days - 1, 0)), to_dt)
            chunks.append((start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
            start = end + timedelta(days=1)
        return chunks

    def get_historical_candle_data_v3(
        self,
        *,
        instrument_key: str,
        unit: str,
        interval: int,
        to_date: str,
        from_date: str,
    ) -> pd.DataFrame:
        instrument_key = _validate_non_empty(instrument_key, "instrument_key")
        unit, interval = self._validate_v3_historical_interval(unit, interval)
        to_date = _validate_date_yyyy_mm_dd(to_date, "to_date")
        from_date = _validate_date_yyyy_mm_dd(from_date, "from_date")
        if from_date > to_date:
            raise ValueError("from_date must be <= to_date.")

        key_enc = quote(instrument_key, safe="")
        path = (
            f"/v3/historical-candle/"
            f"{key_enc}/{unit}/{int(interval)}/{to_date}/{from_date}"
        )
        payload = self._get(path)
        _json_success_or_raise(payload, endpoint="get_historical_candle_data_v3")
        data = _extract_payload_items(payload)
        candles = data if isinstance(data, list) else []
        return _candles_to_dataframe(candles)

    def get_historical_candle_data_v3_chunked(
        self,
        *,
        instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
    ) -> pd.DataFrame:
        unit, interval_num = self._legacy_interval_to_v3(interval)
        chunks = self._iter_v3_chunks(
            unit=unit,
            interval=interval_num,
            from_date=from_date,
            to_date=to_date,
        )

        frames: List[pd.DataFrame] = []
        for chunk_from, chunk_to in chunks:
            part = self.get_historical_candle_data_v3(
                instrument_key=instrument_key,
                unit=unit,
                interval=interval_num,
                to_date=chunk_to,
                from_date=chunk_from,
            )
            if part is None or part.empty:
                continue
            frames.append(part)

        if not frames:
            return _candles_to_dataframe([])

        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
        out = out.reset_index(drop=True)
        return out

    def get_historical_candle_data_v3_chunked_best_effort(
        self,
        *,
        instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        unit, interval_num = self._legacy_interval_to_v3(interval)
        chunks = self._iter_v3_chunks(
            unit=unit,
            interval=interval_num,
            from_date=from_date,
            to_date=to_date,
        )

        frames: List[pd.DataFrame] = []
        successful_chunks = 0
        failed_chunks = 0
        last_error: Optional[str] = None

        for chunk_from, chunk_to in chunks:
            try:
                part = self.get_historical_candle_data_v3(
                    instrument_key=instrument_key,
                    unit=unit,
                    interval=interval_num,
                    to_date=chunk_to,
                    from_date=chunk_from,
                )
                successful_chunks += 1
            except Exception as exc:
                failed_chunks += 1
                last_error = _short_error_text(exc)
                continue

            if part is None or part.empty:
                continue
            frames.append(part)

        if not frames:
            out = _candles_to_dataframe([])
        else:
            out = pd.concat(frames, ignore_index=True)
            out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
            out = out.reset_index(drop=True)

        return out, {
            "total_chunks": int(len(chunks)),
            "successful_chunks": int(successful_chunks),
            "failed_chunks": int(failed_chunks),
            "last_error": last_error,
        }

    def get_option_historical_candles_v3_with_fallback(
        self,
        *,
        instrument_key: str,
        interval: str,
        to_date: str,
        from_date: str,
    ) -> Tuple[pd.DataFrame, str]:
        instrument_key = _validate_non_empty(instrument_key, "instrument_key")

        v3_df = _candles_to_dataframe([])
        v3_error: Optional[Exception] = None
        try:
            v3_df = self.get_historical_candle_data_v3_chunked(
                instrument_key=instrument_key,
                interval=interval,
                to_date=to_date,
                from_date=from_date,
            )
            if not v3_df.empty:
                return v3_df, "v3"
        except Exception as exc:
            v3_error = exc

        fallback_df = _candles_to_dataframe([])
        fallback_error: Optional[Exception] = None
        try:
            fallback_df = self.get_expired_historical_candle_data(
                expired_instrument_key=instrument_key,
                interval=interval,
                to_date=to_date,
                from_date=from_date,
            )
        except Exception as exc:
            fallback_error = exc

        if fallback_error is None and not fallback_df.empty:
            return fallback_df, "v2_fallback"
        if v3_error is None and not v3_df.empty:
            return v3_df, "v3"
        if v3_error is None and fallback_error is None:
            # No data from either endpoint is a valid outcome.
            return v3_df, "v3"

        if v3_error is not None and fallback_error is not None:
            raise UpstoxAPIError(
                "Both v3 historical candles and v2 expired fallback failed: "
                f"v3={v3_error}; v2={fallback_error}"
            ) from fallback_error
        if v3_error is not None:
            raise UpstoxAPIError(f"v3 historical candles failed: {v3_error}") from v3_error
        raise UpstoxAPIError(f"v2 expired fallback failed: {fallback_error}") from fallback_error

    def get_full_market_quote(self, instrument_keys: Union[str, Sequence[str]]) -> List[Dict[str, Any]]:
        keys = _normalize_instrument_keys(instrument_keys, max_count=500)
        payload = self._get(
            "/v2/market-quote/quotes",
            params={"instrument_key": ",".join(keys)},
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_full_market_quote")
        data = _extract_payload_items(payload)
        if isinstance(data, dict):
            return [{"instrument_key": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in data.items()]
        return list(data) if isinstance(data, list) else []

    def get_market_quote_ohlc(
        self,
        instrument_keys: Union[str, Sequence[str]],
        *,
        interval: str,
    ) -> List[Dict[str, Any]]:
        keys = _normalize_instrument_keys(instrument_keys, max_count=500)
        interval = _validate_non_empty(interval, "interval")
        if interval not in self.OHLC_INTERVALS:
            raise ValueError(f"interval must be one of {sorted(self.OHLC_INTERVALS)}.")

        payload = self._get(
            "/v3/market-quote/ohlc",
            params={"instrument_key": ",".join(keys), "interval": interval},
        )
        _json_success_or_raise(payload, endpoint="get_market_quote_ohlc")
        data = _extract_payload_items(payload)
        if isinstance(data, dict):
            return [{"instrument_key": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in data.items()]
        return list(data) if isinstance(data, list) else []

    def get_option_greek(self, instrument_keys: Union[str, Sequence[str]]) -> List[Dict[str, Any]]:
        keys = _normalize_instrument_keys(instrument_keys, max_count=50)
        payload = self._get(
            "/v3/market-quote/option-greek",
            params={"instrument_key": ",".join(keys)},
        )
        _json_success_or_raise(payload, endpoint="get_option_greek")
        data = _extract_payload_items(payload)
        if isinstance(data, dict):
            return [{"instrument_key": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in data.items()]
        return list(data) if isinstance(data, list) else []

    def get_market_holidays(self) -> List[Dict[str, Any]]:
        payload = self._get(
            "/v2/market/holidays",
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_market_holidays")
        data = _extract_payload_items(payload)
        if isinstance(data, list):
            return list(data)
        if isinstance(data, dict):
            nested = data.get("holidays")
            if isinstance(nested, list):
                return list(nested)
            return [data]
        return []

    def get_market_timings(self, date: str) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        date = _validate_non_empty(date, "date")
        payload = self._get(
            f"/v2/market/timings/{quote(date, safe='')}",
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_market_timings")
        data = _extract_payload_items(payload)
        if isinstance(data, list):
            return list(data)
        if isinstance(data, dict):
            return dict(data)
        return {}

    def get_market_status(self) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        payload = self._get(
            "/v2/market/status",
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_market_status")
        data = _extract_payload_items(payload)
        if isinstance(data, list):
            return list(data)
        if isinstance(data, dict):
            return dict(data)
        return {}

    def get_market_data_feed_authorize(self) -> Dict[str, Any]:
        payload = self._get(
            "/v3/feed/market-data-feed/authorize",
        )
        _json_success_or_raise(payload, endpoint="get_market_data_feed_authorize")
        data = _extract_payload_items(payload)
        if isinstance(data, dict):
            return dict(data)
        return {"data": data}

    @staticmethod
    def _iter_nested_values(obj: Any) -> Iterable[Any]:
        if isinstance(obj, dict):
            for value in obj.values():
                yield from UpstoxAPIClients._iter_nested_values(value)
            return
        if isinstance(obj, list):
            for value in obj:
                yield from UpstoxAPIClients._iter_nested_values(value)
            return
        yield obj

    def get_market_data_feed_ws_url(self) -> str:
        data = self.get_market_data_feed_authorize()
        for value in self._iter_nested_values(data):
            if not isinstance(value, str):
                continue
            candidate = value.strip()
            if candidate.startswith(("wss://", "ws://")):
                return candidate
        raise UpstoxAPIError("Could not extract websocket URL from market data feed authorize response.")

    def get_ltp_v3(self, instrument_keys: Union[str, Sequence[str]]) -> List[Dict[str, Any]]:
        keys = _normalize_instrument_keys(instrument_keys, name="instrument_key")
        payload = self._get(
            "/v3/market-quote/ltp",
            params={"instrument_key": ",".join(keys)},
        )
        _json_success_or_raise(payload, endpoint="get_ltp_v3")
        data = _extract_payload_items(payload)
        if isinstance(data, dict):
            return [{"instrument_key": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in data.items()]
        return list(data) if isinstance(data, list) else []

    def get_pc_option_chain(self, *, instrument_key: str, expiry_date: str) -> List[Dict[str, Any]]:
        instrument_key = _validate_non_empty(instrument_key, "instrument_key")
        expiry_date = _validate_date_yyyy_mm_dd(expiry_date, "expiry_date")
        payload = self._get(
            "/v2/option/chain",
            params={"instrument_key": instrument_key, "expiry_date": expiry_date},
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_pc_option_chain")
        data = _extract_payload_items(payload)
        return list(data) if isinstance(data, list) else []

    def get_expiries(self, *, instrument_key: str) -> List[str]:
        instrument_key = _validate_non_empty(instrument_key, "instrument_key")
        payload = self._get(
            "/v2/expired-instruments/expiries",
            params={"instrument_key": instrument_key},
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_expiries")
        data = _extract_payload_items(payload)
        # API returns data as a flat list of date strings (YYYY-MM-dd).
        expiries = data if isinstance(data, list) else []
        return [str(x) for x in expiries if str(x).strip()]

    def get_expired_option_contracts(
        self,
        *,
        instrument_key: str,
        expiry_date: str,
        page: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        instrument_key = _validate_non_empty(instrument_key, "instrument_key")
        expiry_date = _validate_date_yyyy_mm_dd(expiry_date, "expiry_date")
        params: Dict[str, Any] = {"instrument_key": instrument_key, "expiry_date": expiry_date}
        if page is not None:
            params["page"] = int(page)

        payload = self._get(
            "/v2/expired-instruments/option/contract",
            params=params,
            api_version="2.0",
        )
        _json_success_or_raise(payload, endpoint="get_expired_option_contracts")
        data = _extract_payload_items(payload)
        return list(data) if isinstance(data, list) else []


class UpstoxMarketDataFeedV3:
    """
    Lightweight market-data feed helper for Upstox V3 websocket streams.

    This helper is intentionally additive and does not replace existing
    polling workflows in the application.
    """

    def __init__(
        self,
        client: UpstoxAPIClients,
        *,
        on_message: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[Any], None]] = None,
        on_open: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[Any, Any], None]] = None,
    ) -> None:
        self.client = client
        self.on_message = on_message
        self.on_error = on_error
        self.on_open = on_open
        self.on_close = on_close
        self._ws_app: Any = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    @staticmethod
    def _parse_message(raw: Any) -> Any:
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except Exception:
                return raw
        if isinstance(raw, str):
            txt = raw.strip()
            if not txt:
                return txt
            try:
                return json.loads(txt)
            except Exception:
                return raw
        return raw

    @property
    def is_running(self) -> bool:
        return bool(self._running)

    def connect(
        self,
        *,
        websocket_url: Optional[str] = None,
        run_forever_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        try:
            import websocket  # type: ignore
        except Exception as exc:
            raise UpstoxAPIError(
                "websocket-client package is required for market data feed streaming."
            ) from exc

        url = websocket_url or self.client.get_market_data_feed_ws_url()

        def _on_open(_ws: Any) -> None:
            self._running = True
            if callable(self.on_open):
                self.on_open()

        def _on_message(_ws: Any, msg: Any) -> None:
            parsed = self._parse_message(msg)
            if callable(self.on_message):
                self.on_message(parsed)

        def _on_error(_ws: Any, err: Any) -> None:
            if callable(self.on_error):
                self.on_error(err)

        def _on_close(_ws: Any, status_code: Any, close_msg: Any) -> None:
            self._running = False
            if callable(self.on_close):
                self.on_close(status_code, close_msg)

        self._ws_app = websocket.WebSocketApp(
            url,
            on_open=_on_open,
            on_message=_on_message,
            on_error=_on_error,
            on_close=_on_close,
        )

        kwargs: Dict[str, Any] = {"ping_interval": 20, "ping_timeout": 10}
        if run_forever_kwargs:
            kwargs.update(run_forever_kwargs)

        def _runner() -> None:
            try:
                self._running = True
                self._ws_app.run_forever(**kwargs)
            finally:
                self._running = False

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        return url

    def close(self, *, status: int = 1000, reason: str = "client_close") -> None:
        ws = self._ws_app
        self._ws_app = None
        self._running = False
        if ws is None:
            return
        try:
            ws.close(status=status, reason=reason)
        except TypeError:
            ws.close()


def build_upstox_client(
    access_token: Optional[str] = None,
    *,
    config_env_path: Optional[Union[str, Path]] = None,
    session: Optional[requests.Session] = None,
) -> UpstoxAPIClients:
    return UpstoxAPIClients(
        access_token=access_token,
        config_env_path=config_env_path,
        session=session,
    )


def get_session_access_token(session_state: Optional[Dict[str, Any]] = None) -> str:
    """
    Fetch access token from Streamlit session-state first, then environment.
    """
    if session_state:
        token = str(session_state.get("upstox_access_token", "") or "").strip()
        if token:
            return token
    _best_effort_load_env()
    token = (
        os.environ.get("UPSTOX_ACCESS_TOKEN")
        or os.environ.get("UPSTOX_API_ACCESS_TOKEN")
        or ""
    )
    token = str(token).strip()
    if not token:
        raise ValueError(
            "No Upstox access token found. Connect in Streamlit or set UPSTOX_ACCESS_TOKEN."
        )
    return token
