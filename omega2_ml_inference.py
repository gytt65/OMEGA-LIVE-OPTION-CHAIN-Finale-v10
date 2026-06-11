"""
OMEGA 2.0 Shadow Inference
===========================
Produces advisory predictions alongside the frozen OMEGA 1.0 engine.
Anchors corrections off nirv_fair_value (NOT fair_value which has v1 correction baked in).

Features:
- Dual-schema live input (OMEGA runtime keys + parquet-style keys)
- Mandatory field validation (returns HOLD if spot/strike/T/market_price missing)
- Feature drift detection (flags inputs outside train-time p01/p99 bounds)
- Correction-unit normalization (exposes both decimal and percent)
- Degraded-confidence scaling when inputs are incomplete or drifted
"""

import os
import math
import numpy as np
from typing import Dict, List, Optional, Any, Tuple

from omega2_ml_features import (
    Omega2FeatureBuilder,
    FEATURE_NAMES_V2,
    OMEGA2_RESULTS_VERSION,
    SCHEMA_VERSION,
    extract_omega_correction_units,
)

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

# ── Correction caps ──────────────────────────────────────────────────────

ATM_CAP = 0.04      # ±4% for near-ATM options (decimal)
OTM_CAP = 0.08      # ±8% for far OTM options (decimal)
MONEYNESS_THRESHOLD = 0.03  # |moneyness - 1| < 0.03 considered ATM

# Signal thresholds (tighter than v1)
BUY_THRESHOLD = 0.01    # correction > +1% → BUY (decimal)
SELL_THRESHOLD = -0.01   # correction < -1% → SELL (decimal)


class Omega2Inference:
    """Shadow inference engine for OMEGA 2.0 ML corrections."""

    def __init__(self, model_path: str = "omega_data/omega2_model.joblib"):
        self.model = None
        self.scaler = None
        self.active_mask = None
        self.active_features = None
        self.feature_bounds: Optional[Dict[str, Tuple[float, float]]] = None
        self.schema_version = SCHEMA_VERSION
        self.results_version = OMEGA2_RESULTS_VERSION
        self.engine = "none"
        self.train_meta: Dict[str, Any] = {}
        self._model_path = model_path

        self._load(model_path)

    def _load(self, path: str) -> None:
        """Load model artifact with validation."""
        if not HAS_JOBLIB:
            print("[OMEGA2-INF] joblib not available — inference disabled")
            return

        if not os.path.exists(path):
            print(f"[OMEGA2-INF] Model not found at {path} — inference disabled")
            return

        try:
            from omega2_ml_trainer import Omega2Trainer
            artifact = Omega2Trainer.load(path)
            self.model = artifact["model"]
            self.scaler = artifact.get("scaler", None)
            self.active_mask = np.array(
                artifact.get("active_mask", [True] * len(FEATURE_NAMES_V2)), dtype=bool
            )
            self.active_features = artifact.get("active_features", FEATURE_NAMES_V2)
            self.feature_bounds = artifact.get("feature_bounds", None)
            self.schema_version = artifact.get("schema_version", "unknown")
            self.engine = artifact.get("engine", "unknown")
            self.train_meta = artifact.get("train_meta", {})
            print(f"[OMEGA2-INF] Loaded model (engine={self.engine}, schema={self.schema_version})")
        except Exception as e:
            print(f"[OMEGA2-INF] Failed to load model: {e}")
            self.model = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    # ── Feature drift detection ────────────────────────────────────────

    def _check_feature_drift(
        self, features: Dict[str, float],
    ) -> Tuple[bool, List[str]]:
        """
        Check if live features fall outside train-time p01/p99 bounds.
        Returns (has_drift, list_of_drifted_feature_names).
        """
        if self.feature_bounds is None:
            return False, []

        drifted: List[str] = []
        active_names = self.active_features or FEATURE_NAMES_V2
        for name in active_names:
            bounds = self.feature_bounds.get(name)
            if bounds is None:
                continue
            val = features.get(name, 0.0)
            p01, p99 = bounds
            if val < p01 or val > p99:
                drifted.append(name)

        return len(drifted) > 0, drifted

    # ── Correction-unit helpers ────────────────────────────────────────

    @staticmethod
    def _to_pct(decimal_val: float) -> float:
        """Convert decimal correction to true percent (0.04 → 4.0)."""
        return decimal_val * 100.0

    # ── Main prediction ────────────────────────────────────────────────

    def predict(
        self,
        market_data: Dict[str, Any],
        omega_output: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Produce OMEGA 2.0 advisory prediction.

        Accepts both OMEGA runtime keys (spot, strike, T, market_price) and
        parquet-style keys (underlying_spot_price, strike_price, dte_seconds, close).

        Returns advisory dict with both decimal and percent correction units.
        """
        if not self.is_ready:
            return self._neutral_advisory("model_not_loaded")

        try:
            # Extract features (Mode B for live data with alias resolution)
            features = Omega2FeatureBuilder.extract_from_live(market_data, omega_output)

            # Extract and remove diagnostics (underscore-prefixed, not a feature)
            diag = features.pop("_diagnostics", {})
            input_mode = diag.get("input_mode", "live")
            core_input_coverage_pct = diag.get("core_input_coverage_pct", 100.0)
            feature_coverage_pct = diag.get("feature_coverage_pct", 100.0)
            missing_core = diag.get("missing_core_features", [])
            synthetic_defaults_used = diag.get("synthetic_defaults_used", [])
            mandatory_ok = diag.get("mandatory_satisfied", True)

            # Gate: mandatory fields must be present
            if not mandatory_ok:
                return self._neutral_advisory(
                    "insufficient_live_features",
                    input_mode=input_mode,
                    core_input_coverage_pct=core_input_coverage_pct,
                    feature_coverage_pct=feature_coverage_pct,
                    missing_core_features=missing_core,
                    synthetic_defaults_used=synthetic_defaults_used,
                )

            # Build feature array
            X = Omega2FeatureBuilder.to_array(features, FEATURE_NAMES_V2)

            # Apply active mask (drop constant features removed during training)
            if self.active_mask is not None:
                X = X[self.active_mask]

            # Apply scaler if present (None for tree models)
            X_input = X.reshape(1, -1)
            if self.scaler is not None:
                X_input = self.scaler.transform(X_input)

            # Raw prediction (decimal correction)
            raw_correction_decimal = float(self.model.predict(X_input)[0])

            # Apply moneyness-dependent cap (in decimal)
            moneyness = features.get("moneyness", 1.0)
            is_atm = abs(moneyness - 1.0) < MONEYNESS_THRESHOLD
            cap = ATM_CAP if is_atm else OTM_CAP
            correction_decimal = float(np.clip(raw_correction_decimal, -cap, cap))
            correction_pct = self._to_pct(correction_decimal)

            # Anchor off nirv_fair_value (always uses decimal internally)
            nirv_fv = self._extract_nirv_fv(omega_output, market_data)
            omega2_fv = nirv_fv * (1.0 + correction_decimal) if nirv_fv > 0 else 0.0

            # Signal
            if correction_decimal > BUY_THRESHOLD:
                signal = "BUY"
            elif correction_decimal < SELL_THRESHOLD:
                signal = "SELL"
            else:
                signal = "HOLD"

            # Feature drift check
            drift_flag, drifted_features = self._check_feature_drift(features)

            # Confidence: base from OOF MAE, scaled by coverage and drift
            oof_mae = self.train_meta.get("oof_mae", 0.1)
            base_confidence = max(0.0, min(1.0, 1.0 - oof_mae * 5))
            coverage_factor = feature_coverage_pct / 100.0
            drift_factor = max(0.5, 1.0 - 0.1 * len(drifted_features))
            confidence = base_confidence * coverage_factor * drift_factor

            # v1 comparison (percent-to-percent)
            v1_correction_decimal, v1_correction_pct, _ = extract_omega_correction_units(omega_output)
            if v1_correction_pct is not None:
                vs_omega1_pct = correction_pct - v1_correction_pct
            else:
                vs_omega1_pct = None

            return {
                # Correction in both units
                "omega2_correction_decimal": correction_decimal,
                "omega2_correction_pct": correction_pct,
                "omega2_correction_raw": raw_correction_decimal,
                # Fair value
                "omega2_fair_value": omega2_fv,
                "nirv_fair_value_used": nirv_fv,
                # Signal and confidence
                "omega2_signal": signal,
                "omega2_confidence": confidence,
                "omega2_cap_applied": cap,
                # v1 comparison (percent-to-percent)
                "vs_omega1_correction_pct": vs_omega1_pct,
                # Diagnostics
                "input_mode": input_mode,
                "core_input_coverage_pct": core_input_coverage_pct,
                "feature_coverage_pct": feature_coverage_pct,
                "missing_core_features": missing_core,
                "synthetic_defaults_used": synthetic_defaults_used,
                "feature_drift_flag": drift_flag,
                "drifted_features": drifted_features if drift_flag else [],
                # Metadata
                "schema_version": self.schema_version,
                "results_version": self.results_version,
                "engine": self.engine,
                "status": "ok",
            }

        except Exception as e:
            return self._neutral_advisory(f"prediction_error: {e}")

    def _neutral_advisory(self, reason: str, **diag_kwargs) -> Dict[str, Any]:
        """Return a neutral (zero-correction) advisory when model can't predict."""
        return {
            "omega2_correction_decimal": 0.0,
            "omega2_correction_pct": 0.0,
            "omega2_correction_raw": 0.0,
            "omega2_fair_value": 0.0,
            "nirv_fair_value_used": 0.0,
            "omega2_signal": "HOLD",
            "omega2_confidence": 0.0,
            "omega2_cap_applied": 0.0,
            "vs_omega1_correction_pct": None,
            "input_mode": diag_kwargs.get("input_mode", "unknown"),
            "core_input_coverage_pct": diag_kwargs.get("core_input_coverage_pct", 0.0),
            "feature_coverage_pct": diag_kwargs.get("feature_coverage_pct", 0.0),
            "missing_core_features": diag_kwargs.get("missing_core_features", []),
            "synthetic_defaults_used": diag_kwargs.get("synthetic_defaults_used", []),
            "feature_drift_flag": False,
            "drifted_features": [],
            "schema_version": self.schema_version,
            "results_version": self.results_version,
            "engine": self.engine,
            "status": reason,
        }

    @staticmethod
    def _extract_nirv_fv(omega_output: Optional[Any], market_data: Dict[str, Any]) -> float:
        """Extract nirv_fair_value from omega output or market data."""
        if omega_output is not None:
            if hasattr(omega_output, "nirv_fair_value"):
                return float(omega_output.nirv_fair_value or 0)
            if isinstance(omega_output, dict):
                return float(omega_output.get("nirv_fair_value", 0) or 0)

        return float(market_data.get("nirv_fair_value", 0) or 0)

    def get_status(self) -> Dict[str, Any]:
        """Return inference engine status for dashboard display."""
        return {
            "ready": self.is_ready,
            "engine": self.engine,
            "schema_version": self.schema_version,
            "results_version": self.results_version,
            "model_path": self._model_path,
            "has_feature_bounds": self.feature_bounds is not None,
            "train_meta": self.train_meta,
        }
