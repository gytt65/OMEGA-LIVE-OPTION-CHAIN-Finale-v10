"""
OMEGA 2.0 ML Feature Pipeline
==============================
Independent feature builder — does NOT call FeatureFactory.extract().

Mode A: Historical (from parquet row) — 23 features (20 active after dropping constants)
Mode B: Live (from market_data dict) — builds core features via field-alias normalizer,
        extends with live-only extras. Accepts BOTH OMEGA runtime keys (spot, strike, T)
        AND parquet-style keys (underlying_spot_price, strike_price, dte_seconds).

Schema versioned from day one for artifact compatibility checks.
"""

import math
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

SCHEMA_VERSION = "2.1.0"
OMEGA2_RESULTS_VERSION = "2.1.1"

# ── Feature schema ───────────────────────────────────────────────────────

# Explicit ordered feature list for Mode A (historical/parquet)
FEATURE_NAMES_V2 = [
    "moneyness",
    "log_moneyness",
    "moneyness_sq",
    "time_to_expiry",
    "sqrt_time",
    "inv_time",
    "days_to_expiry",
    "is_weekly",
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "rv_10",
    "rv_20",
    "hl_range_pct",
    "volume_ratio",
    "oi_change_norm",
    "oi_ratio",
    "ret_1",
    "log_ret_1",
    "price_to_spot",
    "surface_iv_used",
    "iv_missing_flag",
]

# Additional live-only features (Mode B) — model does NOT require these,
# they are logged for future training data collection
LIVE_EXTRA_FEATURES = [
    "iv",
    "hv_30d",
    "iv_hv_spread",
    "bid_ask_spread",
    "volume_oi_ratio",
    "delta",
    "abs_delta",
    "gamma_dollar",
    "pcr_oi",
    "pcr_deviation",
    "fii_norm",
    "dii_norm",
    "vix",
    "vix_zscore",
]

TWO_PI = 2.0 * math.pi

# ── Live field alias resolution ──────────────────────────────────────────

# Maps canonical name → list of aliases in priority order (first non-None wins).
# Supports both OMEGA runtime keys (spot, strike, T, market_price, fii_net_flow)
# and parquet-style keys (underlying_spot_price, strike_price, dte_seconds, close).
LIVE_FIELD_ALIASES: Dict[str, List[str]] = {
    "spot": ["spot", "underlying_spot_price", "spot_hint"],
    "strike": ["strike", "strike_price"],
    "time_to_expiry_years": ["T"],                   # years directly
    "dte_seconds": ["dte_seconds"],                  # converted to years if T absent
    "market_price": ["market_price", "close", "ltp"],
    "fii": ["fii_net_flow", "fii_net"],
    "dii": ["dii_net_flow", "dii_net"],
    "bid": ["bid"],
    "ask": ["ask"],
    "vix": ["india_vix", "vix"],
    "hv_30d": ["hv_30d"],
    "pcr_oi": ["pcr_oi"],
    "iv": ["iv"],
    "open_interest": ["open_interest", "oi"],
    "oi_change": ["oi_change"],
    "volume": ["volume"],
    "rv_10": ["rv_10"],
    "rv_20": ["rv_20"],
    "hl_range_pct": ["hl_range_pct"],
    "volume_ratio": ["volume_ratio"],
    "oi_ratio": ["oi_ratio"],
    "ret_1": ["ret_1"],
    "log_ret_1": ["log_ret_1"],
    "surface_iv_used": ["surface_iv_used"],
    "dow": ["dow"],
    "hour": ["hour"],
    "timestamp": ["timestamp"],
}

# spot, strike, time_to_expiry, market_price MUST be present for meaningful prediction
MANDATORY_LIVE_FIELDS = {"spot", "strike", "time_to_expiry_years", "market_price"}

# Broader set used for coverage percentage calculation
CORE_FEATURE_FIELDS = {
    "spot", "strike", "time_to_expiry_years", "market_price",
    "vix", "fii", "dii", "pcr_oi",
}

# Zero is a valid sourced value for these live inputs and should not be treated
# as "missing" during normalization.
ZERO_ALLOWED_LIVE_FIELDS = {
    "fii",
    "dii",
    "open_interest",
    "oi_change",
    "volume",
    "rv_10",
    "rv_20",
    "hl_range_pct",
    "volume_ratio",
    "oi_ratio",
    "ret_1",
    "log_ret_1",
    "dow",
    "hour",
}


def _get_field(source: Optional[Any], field_name: str) -> Any:
    """Read a field from a dict-like object or attribute-bearing object."""
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(field_name)
    return getattr(source, field_name, None)


def extract_omega_correction_units(source: Optional[Any]) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """
    Extract OMEGA correction in both decimal and percent units.

    `ml_correction_pct` is stored in percent units in OMEGA 1.0 output.
    `ml_correction` is treated as decimal if present in a dict/object source.
    """
    raw_pct = _get_field(source, "ml_correction_pct")
    if raw_pct is not None:
        try:
            pct = float(raw_pct)
            return pct / 100.0, pct, "ml_correction_pct"
        except (TypeError, ValueError):
            pass

    raw_decimal = _get_field(source, "ml_correction")
    if raw_decimal is not None:
        try:
            decimal = float(raw_decimal)
            return decimal, decimal * 100.0, "ml_correction"
        except (TypeError, ValueError):
            pass

    return None, None, None


class Omega2FeatureBuilder:
    """Builds OMEGA 2.0 feature vectors from parquet rows or live market data."""

    FEATURE_NAMES_V2 = FEATURE_NAMES_V2
    LIVE_EXTRA_FEATURES = LIVE_EXTRA_FEATURES
    SCHEMA_VERSION = SCHEMA_VERSION

    # ── Live input normalization ───────────────────────────────────────

    @staticmethod
    def _normalize_live_input(
        market_data: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Resolve field aliases from live market_data into canonical names.
        Accepts OMEGA runtime keys (spot, strike, T) AND parquet keys
        (underlying_spot_price, strike_price, dte_seconds).

        Returns:
            (normalized_dict, diagnostics_dict)
        """
        norm: Dict[str, Any] = {}
        resolved: List[str] = []
        missing: List[str] = []

        for canonical, aliases in LIVE_FIELD_ALIASES.items():
            value = None
            for alias in aliases:
                v = market_data.get(alias)
                if v is not None:
                    try:
                        fv = float(v)
                        if fv != 0 or canonical in ZERO_ALLOWED_LIVE_FIELDS:
                            value = fv
                            break
                    except (TypeError, ValueError):
                        # Non-numeric (e.g. timestamp string) — keep as-is
                        value = v
                        break
            if value is not None:
                norm[canonical] = value
                resolved.append(canonical)
            else:
                missing.append(canonical)

        # Special: time_to_expiry resolution
        # Priority: T (years) > dte_seconds (convert to years)
        if "time_to_expiry_years" not in norm and "dte_seconds" in norm:
            dte_sec = float(norm["dte_seconds"])
            norm["time_to_expiry_years"] = dte_sec / (365.25 * 86400)
            if "time_to_expiry_years" in missing:
                missing.remove("time_to_expiry_years")
            resolved.append("time_to_expiry_years")

        # Special: dow/hour from timestamp if not directly provided
        if "dow" not in norm or "hour" not in norm:
            ts = norm.get("timestamp")
            if ts is not None:
                try:
                    if isinstance(ts, str):
                        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    elif isinstance(ts, (int, float)):
                        dt = datetime.fromtimestamp(ts)
                    elif hasattr(ts, "weekday"):
                        dt = ts
                    else:
                        dt = None

                    if dt is not None:
                        if "dow" not in norm:
                            norm["dow"] = float(dt.weekday())
                        if "hour" not in norm:
                            norm["hour"] = float(dt.hour)
                except Exception:
                    pass

            # Defaults: Wednesday noon (safe mid-week, mid-day)
            if "dow" not in norm:
                norm["dow"] = 2.0
            if "hour" not in norm:
                norm["hour"] = 12.0

        # Build diagnostics
        resolved_set = set(resolved)
        synthetic_defaults_used: List[str] = []
        dow_from_source = ("dow" in resolved_set) or ("timestamp" in resolved_set)
        hour_from_source = ("hour" in resolved_set) or ("timestamp" in resolved_set)
        if not dow_from_source:
            synthetic_defaults_used.extend(["dow", "dow_sin", "dow_cos"])
        if not hour_from_source:
            synthetic_defaults_used.extend(["hour", "hour_sin", "hour_cos"])

        missing_core = [f for f in CORE_FEATURE_FIELDS if f not in resolved]
        mandatory_ok = all(f in resolved_set for f in MANDATORY_LIVE_FIELDS)
        core_coverage = len([f for f in CORE_FEATURE_FIELDS if f in resolved_set]) / len(CORE_FEATURE_FIELDS) * 100.0

        has_spot = "spot" in resolved_set
        has_strike = "strike" in resolved_set
        has_time = "time_to_expiry_years" in resolved_set
        has_market_price = "market_price" in resolved_set
        has_surface_iv = "surface_iv_used" in resolved_set
        has_oi_change_norm = ("open_interest" in resolved_set) and ("oi_change" in resolved_set)

        feature_support = {
            "moneyness": has_spot and has_strike,
            "log_moneyness": has_spot and has_strike,
            "moneyness_sq": has_spot and has_strike,
            "time_to_expiry": has_time,
            "sqrt_time": has_time,
            "inv_time": has_time,
            "days_to_expiry": has_time,
            "is_weekly": has_time,
            "dow_sin": dow_from_source,
            "dow_cos": dow_from_source,
            "hour_sin": hour_from_source,
            "hour_cos": hour_from_source,
            "rv_10": "rv_10" in resolved_set,
            "rv_20": "rv_20" in resolved_set,
            "hl_range_pct": "hl_range_pct" in resolved_set,
            "volume_ratio": "volume_ratio" in resolved_set,
            "oi_change_norm": has_oi_change_norm,
            "oi_ratio": "oi_ratio" in resolved_set,
            "ret_1": "ret_1" in resolved_set,
            "log_ret_1": "log_ret_1" in resolved_set,
            "price_to_spot": has_spot and has_market_price,
            "surface_iv_used": has_surface_iv,
            "iv_missing_flag": True,
        }
        feature_coverage = (
            len([name for name in FEATURE_NAMES_V2 if feature_support.get(name, False)]) / len(FEATURE_NAMES_V2) * 100.0
        )

        diagnostics = {
            "input_mode": "live",
            "resolved_fields": resolved,
            "missing_fields": missing,
            "missing_core_features": missing_core,
            "core_input_coverage_pct": round(core_coverage, 1),
            "feature_coverage_pct": round(feature_coverage, 1),
            "synthetic_defaults_used": synthetic_defaults_used,
            "mandatory_satisfied": mandatory_ok,
        }

        return norm, diagnostics

    # ── Mode A: Historical (from parquet row) ──────────────────────────

    @staticmethod
    def extract_from_parquet_row(row: pd.Series) -> Dict[str, float]:
        """
        Build 23 features from a single features.parquet row.
        Only uses columns that exist in the parquet (44-col schema).
        """
        strike = float(row.get("strike_price", 0))
        spot = float(row.get("underlying_spot_price", 0) or row.get("spot_hint", 0))
        if spot <= 0:
            spot = 1.0  # safety fallback

        moneyness = strike / spot
        dte_sec = float(row.get("dte_seconds", 0))
        time_to_expiry = max(dte_sec / (365.25 * 86400), 1e-8)
        days_to_expiry = dte_sec / 86400
        close = float(row.get("close", 0))
        oi = float(row.get("open_interest", 0))
        oi_change = float(row.get("oi_change", 0))
        dow = float(row.get("dow", 0))
        hour = float(row.get("hour", 0))

        surface_iv_raw = row.get("surface_iv_used", None)
        if surface_iv_raw is None or (isinstance(surface_iv_raw, float) and math.isnan(surface_iv_raw)):
            surface_iv = 0.0
            iv_missing = 1.0
        else:
            surface_iv = float(surface_iv_raw)
            iv_missing = 0.0

        return {
            "moneyness": moneyness,
            "log_moneyness": math.log(max(moneyness, 1e-8)),
            "moneyness_sq": (moneyness - 1.0) ** 2,
            "time_to_expiry": time_to_expiry,
            "sqrt_time": math.sqrt(time_to_expiry),
            "inv_time": min(1.0 / time_to_expiry, 365.0),
            "days_to_expiry": days_to_expiry,
            "is_weekly": 1.0 if days_to_expiry <= 7 else 0.0,
            "dow_sin": math.sin(TWO_PI * dow / 7.0),
            "dow_cos": math.cos(TWO_PI * dow / 7.0),
            "hour_sin": math.sin(TWO_PI * hour / 24.0),
            "hour_cos": math.cos(TWO_PI * hour / 24.0),
            "rv_10": float(row.get("rv_10", 0)),
            "rv_20": float(row.get("rv_20", 0)),
            "hl_range_pct": float(row.get("hl_range_pct", 0)),
            "volume_ratio": float(row.get("volume_ratio", 0)),
            "oi_change_norm": oi_change / max(oi, 1.0),
            "oi_ratio": float(row.get("oi_ratio", 0)),
            "ret_1": float(row.get("ret_1", 0)),
            "log_ret_1": float(row.get("log_ret_1", 0)),
            "price_to_spot": close / spot if spot > 0 else 0.0,
            "surface_iv_used": surface_iv,
            "iv_missing_flag": iv_missing,
        }

    # ── Mode B: Live (from market_data dict) ───────────────────────────

    @staticmethod
    def extract_from_live(
        market_data: Dict[str, Any],
        omega_output: Optional[Any] = None,
    ) -> Dict[str, float]:
        """
        Build features from live market data dict.
        Accepts BOTH OMEGA runtime keys (spot, strike, T, market_price,
        fii_net_flow, india_vix) AND parquet-style keys (underlying_spot_price,
        strike_price, dte_seconds, close).

        Returns Mode A features + live extras + _diagnostics key.
        The _diagnostics key is a dict (skipped by to_array).
        """
        # Normalize input: resolve field aliases
        norm, diag = Omega2FeatureBuilder._normalize_live_input(market_data)

        # Core values from normalized dict
        spot = float(norm.get("spot", 0) or 0)
        if spot <= 0:
            spot = 1.0
        strike = float(norm.get("strike", 0) or 0)
        if strike <= 0:
            strike = spot

        moneyness = strike / spot
        time_to_expiry = max(float(norm.get("time_to_expiry_years", 0) or 0), 1e-8)
        days_to_expiry = time_to_expiry * 365.25
        market_price = float(norm.get("market_price", 0) or 0)
        dow = float(norm.get("dow", 2) or 2)
        hour = float(norm.get("hour", 12) or 12)
        oi = float(norm.get("open_interest", 0) or 0)
        oi_change = float(norm.get("oi_change", 0) or 0)

        # Surface IV: typically not available in live OMEGA runtime
        surface_iv_raw = norm.get("surface_iv_used")
        if surface_iv_raw is not None:
            surface_iv = float(surface_iv_raw)
            iv_missing = 0.0
        else:
            surface_iv = 0.0
            iv_missing = 1.0

        # Build core 23 features (same order as FEATURE_NAMES_V2)
        features: Dict[str, Any] = {
            "moneyness": moneyness,
            "log_moneyness": math.log(max(moneyness, 1e-8)),
            "moneyness_sq": (moneyness - 1.0) ** 2,
            "time_to_expiry": time_to_expiry,
            "sqrt_time": math.sqrt(time_to_expiry),
            "inv_time": min(1.0 / time_to_expiry, 365.0),
            "days_to_expiry": days_to_expiry,
            "is_weekly": 1.0 if days_to_expiry <= 7 else 0.0,
            "dow_sin": math.sin(TWO_PI * dow / 7.0),
            "dow_cos": math.cos(TWO_PI * dow / 7.0),
            "hour_sin": math.sin(TWO_PI * hour / 24.0),
            "hour_cos": math.cos(TWO_PI * hour / 24.0),
            "rv_10": float(norm.get("rv_10", 0) or 0),
            "rv_20": float(norm.get("rv_20", 0) or 0),
            "hl_range_pct": float(norm.get("hl_range_pct", 0) or 0),
            "volume_ratio": float(norm.get("volume_ratio", 0) or 0),
            "oi_change_norm": oi_change / max(oi, 1.0),
            "oi_ratio": float(norm.get("oi_ratio", 0) or 0),
            "ret_1": float(norm.get("ret_1", 0) or 0),
            "log_ret_1": float(norm.get("log_ret_1", 0) or 0),
            "price_to_spot": market_price / spot if spot > 0 else 0.0,
            "surface_iv_used": surface_iv,
            "iv_missing_flag": iv_missing,
        }

        # Live-only extras — best-effort extraction from normalized keys
        greeks = market_data.get("greeks", {}) or {}
        iv_val = float(norm.get("iv", 0) or greeks.get("iv", 0) or 0)
        hv_30d = float(norm.get("hv_30d", 0) or 0)
        bid = float(norm.get("bid", 0) or 0)
        ask = float(norm.get("ask", 0) or 0)
        vol = float(norm.get("volume", 0) or 0)
        delta = float(greeks.get("delta", 0) or 0)
        gamma = float(greeks.get("gamma", 0) or 0)
        pcr = float(norm.get("pcr_oi", 0) or 0)
        fii = float(norm.get("fii", 0) or 0)
        dii = float(norm.get("dii", 0) or 0)
        vix = float(norm.get("vix", 0) or 0)

        live_extras = {
            "iv": iv_val,
            "hv_30d": hv_30d,
            "iv_hv_spread": iv_val - hv_30d if iv_val and hv_30d else 0.0,
            "bid_ask_spread": (ask - bid) / max(ask, 1e-8) if ask > 0 else 0.0,
            "volume_oi_ratio": vol / max(oi, 1.0) if oi > 0 else 0.0,
            "delta": delta,
            "abs_delta": abs(delta),
            "gamma_dollar": gamma * spot * spot * 0.01,
            "pcr_oi": pcr,
            "pcr_deviation": pcr - 1.0 if pcr > 0 else 0.0,
            "fii_norm": fii / 10000.0,  # normalize crores
            "dii_norm": dii / 10000.0,
            "vix": vix,
            "vix_zscore": 0.0,  # needs rolling mean/std, set at caller level
        }

        features.update(live_extras)

        # Attach diagnostics (underscore-prefixed, skipped by to_array)
        features["_diagnostics"] = diag

        return features

    # ── Conversion helpers ─────────────────────────────────────────────

    @staticmethod
    def to_array(features: Dict[str, float], feature_names: Optional[List[str]] = None) -> np.ndarray:
        """Convert feature dict to ordered numpy array using FEATURE_NAMES_V2."""
        names = feature_names or FEATURE_NAMES_V2
        arr = np.array([float(features.get(n, 0.0)) for n in names], dtype=np.float64)
        # Replace any NaN/inf with 0
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    @staticmethod
    def build_matrix_from_parquet(df: pd.DataFrame) -> np.ndarray:
        """
        Vectorized feature extraction from entire parquet DataFrame.
        Returns (N, 23) numpy array matching FEATURE_NAMES_V2 order.
        """
        spot = df["underlying_spot_price"].fillna(df.get("spot_hint", 1.0)).replace(0, 1.0).astype(float)
        strike = df["strike_price"].astype(float)
        moneyness = strike / spot
        dte_sec = df["dte_seconds"].astype(float)
        time_to_expiry = np.maximum(dte_sec / (365.25 * 86400), 1e-8)
        days_to_expiry = dte_sec / 86400.0
        close = df["close"].astype(float)
        oi = df["open_interest"].fillna(0).astype(float)
        oi_change = df["oi_change"].fillna(0).astype(float)
        dow = df["dow"].fillna(0).astype(float)
        hour = df["hour"].fillna(0).astype(float)

        surface_iv = df["surface_iv_used"].fillna(0).astype(float) if "surface_iv_used" in df.columns else pd.Series(np.zeros(len(df)))
        iv_missing = df["surface_iv_used"].isna().astype(float) if "surface_iv_used" in df.columns else pd.Series(np.ones(len(df)))

        X = np.column_stack([
            moneyness.values,                                     # moneyness
            np.log(np.maximum(moneyness.values, 1e-8)),           # log_moneyness
            (moneyness.values - 1.0) ** 2,                        # moneyness_sq
            time_to_expiry.values,                                # time_to_expiry
            np.sqrt(time_to_expiry.values),                       # sqrt_time
            np.minimum(1.0 / time_to_expiry.values, 365.0),      # inv_time
            days_to_expiry.values,                                # days_to_expiry
            (days_to_expiry.values <= 7).astype(float),           # is_weekly
            np.sin(TWO_PI * dow.values / 7.0),                    # dow_sin
            np.cos(TWO_PI * dow.values / 7.0),                    # dow_cos
            np.sin(TWO_PI * hour.values / 24.0),                  # hour_sin
            np.cos(TWO_PI * hour.values / 24.0),                  # hour_cos
            df["rv_10"].fillna(0).values.astype(float),           # rv_10
            df["rv_20"].fillna(0).values.astype(float),           # rv_20
            df["hl_range_pct"].fillna(0).values.astype(float),    # hl_range_pct
            df["volume_ratio"].fillna(0).values.astype(float),    # volume_ratio
            (oi_change / np.maximum(oi, 1.0)).values,             # oi_change_norm
            df["oi_ratio"].fillna(0).values.astype(float),        # oi_ratio
            df["ret_1"].fillna(0).values.astype(float),           # ret_1
            df["log_ret_1"].fillna(0).values.astype(float),       # log_ret_1
            (close / spot).values,                                # price_to_spot
            surface_iv.values,                                    # surface_iv_used
            iv_missing.values,                                    # iv_missing_flag
        ])

        # Replace NaN/inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X
