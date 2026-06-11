from __future__ import annotations

from math import erf, exp, log, sqrt
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from omega2_types import Omega2ActionMatrixRow, Omega2Decision

try:
    from quant_engine import GEXCalculator
except Exception:
    GEXCalculator = None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        if np.isfinite(out):
            return float(out)
    except Exception:
        pass
    return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except Exception:
        return int(default)


def _clip01(value: Any) -> float:
    return float(np.clip(_safe_float(value, 0.0), 0.0, 1.0))


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def _norm_pdf(value: float) -> float:
    value = float(value)
    return exp(-0.5 * value * value) / sqrt(2.0 * np.pi)


def _coerce_vol(value: Any, default: float = 0.15) -> float:
    vol = _safe_float(value, default)
    if vol <= 0.0:
        vol = default
    if vol > 3.0:
        vol /= 100.0
    return float(np.clip(vol, 0.02, 3.0))


def _nearest_strike(value: float, strikes: Sequence[float]) -> Optional[float]:
    if not strikes:
        return None
    arr = np.asarray([_safe_float(s, np.nan) for s in strikes], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr[np.argmin(np.abs(arr - float(value)))])


class Omega2ExecutionEngine:
    """Dealer-aware execution logic for the isolated OMEGA 2.0 module."""

    def __init__(self, lot_size: int = 65):
        self.lot_size = int(max(lot_size, 1))
        self._last_chain_context: Dict[str, Any] = {}
        self._last_action_matrix: List[Omega2ActionMatrixRow] = []

    @staticmethod
    def _bs_d1(spot: float, strike: float, T: float, r: float, q: float, sigma: float) -> float:
        T_eff = max(float(T), 1e-8)
        sigma_eff = max(float(sigma), 1e-6)
        return (
            log(max(spot, 1e-8) / max(strike, 1e-8))
            + (r - q + 0.5 * sigma_eff * sigma_eff) * T_eff
        ) / (sigma_eff * sqrt(T_eff))

    @classmethod
    def _bs_gamma(cls, spot: float, strike: float, T: float, r: float, q: float, sigma: float) -> float:
        T_eff = max(float(T), 1e-8)
        sigma_eff = max(float(sigma), 1e-6)
        d1 = cls._bs_d1(spot, strike, T_eff, r, q, sigma_eff)
        denom = max(spot * sigma_eff * sqrt(T_eff), 1e-8)
        return float(exp(-q * T_eff) * _norm_pdf(d1) / denom)

    @classmethod
    def _bs_delta(
        cls,
        spot: float,
        strike: float,
        T: float,
        r: float,
        q: float,
        sigma: float,
        option_type: str,
    ) -> float:
        T_eff = max(float(T), 1e-8)
        sigma_eff = max(float(sigma), 1e-6)
        d1 = cls._bs_d1(spot, strike, T_eff, r, q, sigma_eff)
        if str(option_type).upper() in ("CE", "CALL"):
            return float(exp(-q * T_eff) * _norm_cdf(d1))
        return float(-exp(-q * T_eff) * _norm_cdf(-d1))

    @staticmethod
    def _normalize_map(map_like: Optional[Dict[Any, Any]], decimals_to_vol: bool = False) -> Dict[float, float]:
        out: Dict[float, float] = {}
        if not isinstance(map_like, dict):
            return out
        for key, value in map_like.items():
            strike = _safe_float(key, np.nan)
            if not np.isfinite(strike):
                continue
            out[float(strike)] = _coerce_vol(value, 0.15) if decimals_to_vol else _safe_float(value, 0.0)
        return out

    @staticmethod
    def _infer_strike_step(strikes: Sequence[float]) -> float:
        arr = np.asarray(sorted({_safe_float(s, np.nan) for s in strikes if np.isfinite(_safe_float(s, np.nan))}), dtype=float)
        if arr.size < 2:
            return 100.0
        diffs = np.diff(arr)
        diffs = diffs[diffs > 0]
        if diffs.size == 0:
            return 100.0
        return float(np.median(diffs))

    def _fallback_gex_profile(
        self,
        *,
        spot: float,
        strikes: Sequence[float],
        call_oi: Dict[float, float],
        put_oi: Dict[float, float],
        call_gamma: Dict[float, float],
        put_gamma: Dict[float, float],
        step: float,
        zero_gamma_strike: Optional[float],
        total_gex: Optional[float],
    ) -> Dict[str, Any]:
        profile: Dict[float, float] = {}
        total = 0.0
        bucketed: Dict[float, float] = {}
        for strike in strikes:
            gex_at_strike = (
                (call_oi.get(strike, 0.0) * call_gamma.get(strike, 0.0))
                - (put_oi.get(strike, 0.0) * put_gamma.get(strike, 0.0))
            ) * spot * 0.01 * self.lot_size
            profile[float(strike)] = float(gex_at_strike)
            total += float(gex_at_strike)
            bucket_key = float(np.round(float(strike) / max(step, 1.0)) * max(step, 1.0))
            bucketed[bucket_key] = float(bucketed.get(bucket_key, 0.0) + gex_at_strike)

        if not profile:
            zg = _safe_float(zero_gamma_strike, spot)
            total = _safe_float(total_gex, 0.0)
            profile = {float(zg): float(total)}
            bucketed = {float(zg): float(total)}

        if total_gex is not None:
            total = float(total_gex)

        max_gex_strike = max(profile, key=profile.get)
        min_gex_strike = min(profile, key=profile.get)
        if zero_gamma_strike is None:
            zero_gamma = float(min(profile, key=lambda strike: abs(profile[strike])))
        else:
            zero_gamma = float(zero_gamma_strike)

        regime = "NEGATIVE_GAMMA" if total < 0.0 else "POSITIVE_GAMMA"
        return {
            "total_gex": float(total),
            "gex_sign": float(np.sign(total)),
            "gex_by_strike": profile,
            "bucketed_gex": bucketed,
            "gamma_flip": float(zero_gamma),
            "regime": regime,
            "strategy_hint": "Fallback gamma profile",
            "max_gamma_strike": float(max_gex_strike),
            "min_gamma_strike": float(min_gex_strike),
            "zero_gamma_strike": float(zero_gamma),
        }

    def build_chain_context(
        self,
        *,
        spot: float,
        strikes: Sequence[float],
        T: float,
        r: float = 0.065,
        q: float = 0.012,
        call_oi_map: Optional[Dict[Any, Any]] = None,
        put_oi_map: Optional[Dict[Any, Any]] = None,
        call_iv_map: Optional[Dict[Any, Any]] = None,
        put_iv_map: Optional[Dict[Any, Any]] = None,
        call_volume_map: Optional[Dict[Any, Any]] = None,
        put_volume_map: Optional[Dict[Any, Any]] = None,
        bid_quotes_ce: Optional[Dict[Any, Any]] = None,
        ask_quotes_ce: Optional[Dict[Any, Any]] = None,
        bid_quotes_pe: Optional[Dict[Any, Any]] = None,
        ask_quotes_pe: Optional[Dict[Any, Any]] = None,
        days_to_expiry: Optional[float] = None,
        market_state: Optional[Dict[str, Any]] = None,
        zero_gamma_strike: Optional[float] = None,
        total_gex: Optional[float] = None,
    ) -> Dict[str, Any]:
        market_state = dict(market_state or {})
        spot = max(_safe_float(spot, 0.0), 1e-8)
        T = max(_safe_float(T, 0.0), 1e-8)
        strikes_clean = sorted({_safe_float(s, np.nan) for s in strikes if np.isfinite(_safe_float(s, np.nan))})
        strikes_clean = [float(strike) for strike in strikes_clean]
        if not strikes_clean:
            strikes_clean = [float(round(spot / 50.0) * 50.0)]

        call_oi = self._normalize_map(call_oi_map)
        put_oi = self._normalize_map(put_oi_map)
        call_iv = self._normalize_map(call_iv_map, decimals_to_vol=True)
        put_iv = self._normalize_map(put_iv_map, decimals_to_vol=True)
        call_volume = self._normalize_map(call_volume_map)
        put_volume = self._normalize_map(put_volume_map)
        bid_ce = self._normalize_map(bid_quotes_ce)
        ask_ce = self._normalize_map(ask_quotes_ce)
        bid_pe = self._normalize_map(bid_quotes_pe)
        ask_pe = self._normalize_map(ask_quotes_pe)

        dte = max(_safe_float(days_to_expiry if days_to_expiry is not None else T * 365.0, 0.0), 0.0)
        step = self._infer_strike_step(strikes_clean)
        atm_strike = _nearest_strike(spot, strikes_clean) or float(spot)
        atm_band = max(step * 2.0, spot * (0.005 if dte <= 2.0 else 0.010))

        call_gamma: Dict[float, float] = {}
        put_gamma: Dict[float, float] = {}
        call_delta: Dict[float, float] = {}
        put_delta: Dict[float, float] = {}
        local_depth_scores: List[float] = []
        pressure_by_strike: Dict[float, float] = {}

        default_iv = _coerce_vol(market_state.get("atm_iv", market_state.get("vix", 15.0) / 100.0), 0.15)
        for strike in strikes_clean:
            iv_call = call_iv.get(strike, default_iv)
            iv_put = put_iv.get(strike, default_iv)
            gamma_call = self._bs_gamma(spot, strike, T, r, q, iv_call)
            gamma_put = self._bs_gamma(spot, strike, T, r, q, iv_put)
            delta_call = self._bs_delta(spot, strike, T, r, q, iv_call, "CE")
            delta_put = self._bs_delta(spot, strike, T, r, q, iv_put, "PE")
            call_gamma[strike] = gamma_call
            put_gamma[strike] = gamma_put
            call_delta[strike] = delta_call
            put_delta[strike] = delta_put

            pressure = call_oi.get(strike, 0.0) * max(delta_call, 0.0) - put_oi.get(strike, 0.0) * max(-delta_put, 0.0)
            pressure_by_strike[strike] = float(pressure)

            if abs(strike - atm_strike) <= atm_band:
                ce_mid = max((bid_ce.get(strike, 0.0) + ask_ce.get(strike, 0.0)) * 0.5, 0.01)
                pe_mid = max((bid_pe.get(strike, 0.0) + ask_pe.get(strike, 0.0)) * 0.5, 0.01)
                ce_spread_pct = max(ask_ce.get(strike, ce_mid) - bid_ce.get(strike, ce_mid), 0.0) / max(ce_mid, 1e-8)
                pe_spread_pct = max(ask_pe.get(strike, pe_mid) - bid_pe.get(strike, pe_mid), 0.0) / max(pe_mid, 1e-8)
                ce_voi = call_volume.get(strike, 0.0) / max(call_oi.get(strike, 0.0), 1.0)
                pe_voi = put_volume.get(strike, 0.0) / max(put_oi.get(strike, 0.0), 1.0)
                ce_depth = np.clip(1.0 - ce_spread_pct / 0.20, 0.0, 1.0) * np.clip(ce_voi / 0.15, 0.0, 1.0)
                pe_depth = np.clip(1.0 - pe_spread_pct / 0.20, 0.0, 1.0) * np.clip(pe_voi / 0.15, 0.0, 1.0)
                local_depth_scores.extend([float(ce_depth), float(pe_depth)])

        gex_profile: Dict[str, Any] = {}
        if GEXCalculator is not None and (call_oi or put_oi):
            try:
                gex_profile = GEXCalculator.compute_gex(
                    spot=spot,
                    strikes=strikes_clean,
                    call_oi=call_oi,
                    put_oi=put_oi,
                    call_gamma=call_gamma,
                    put_gamma=put_gamma,
                    lot_size=self.lot_size,
                    bucket_width=max(step, 50.0),
                )
            except Exception:
                gex_profile = {}

        if not gex_profile:
            gex_profile = self._fallback_gex_profile(
                spot=spot,
                strikes=strikes_clean,
                call_oi=call_oi,
                put_oi=put_oi,
                call_gamma=call_gamma,
                put_gamma=put_gamma,
                step=step,
                zero_gamma_strike=zero_gamma_strike,
                total_gex=total_gex,
            )

        zero_gamma = float(gex_profile.get("zero_gamma_strike", gex_profile.get("gamma_flip", atm_strike)))
        gamma_flip_distance_pct = abs(spot - zero_gamma) / max(spot, 1e-8) * 100.0
        urgency = np.clip((7.0 - dte) / 7.0, 0.0, 1.0)
        proximity_band = max(spot * (0.0025 if dte <= 1.0 else 0.0050 if dte <= 3.0 else 0.0100), step * 1.5)
        zero_gamma_proximity = float(np.exp(-abs(spot - zero_gamma) / max(proximity_band, 1.0)))
        negative_gamma = float(gex_profile.get("gex_sign", 0.0)) < 0.0
        abs_profile = np.asarray([abs(_safe_float(value, 0.0)) for value in (gex_profile.get("gex_by_strike") or {}).values()], dtype=float)
        wall_pressure = float(abs_profile.max() / max(abs_profile.sum(), 1e-8)) if abs_profile.size > 0 else 0.0
        liquidity_vacuum = float(1.0 - np.mean(local_depth_scores)) if local_depth_scores else 0.5
        pressure_values = np.asarray(list(pressure_by_strike.values()), dtype=float)
        pressure_scale = float(np.max(np.abs(pressure_values))) if pressure_values.size > 0 else 0.0
        nearest_spot_strike = _nearest_strike(spot, strikes_clean) or spot
        directional_pressure = float(
            np.clip(pressure_by_strike.get(float(nearest_spot_strike), 0.0) / max(pressure_scale, 1.0), -1.0, 1.0)
        ) if pressure_scale > 0.0 else 0.0

        cascade_core = 0.55 * zero_gamma_proximity + 0.25 * wall_pressure + 0.20 * urgency
        cascade_score = float(
            np.clip((0.15 + 0.85 * float(negative_gamma)) * cascade_core + 0.20 * liquidity_vacuum, 0.0, 1.0)
        )

        dealer_flow = {
            "total_gex": float(gex_profile.get("total_gex", 0.0)),
            "gex_sign": float(gex_profile.get("gex_sign", 0.0)),
            "gex_by_strike": gex_profile.get("gex_by_strike", {}),
            "bucketed_gex": gex_profile.get("bucketed_gex", {}),
            "regime": str(gex_profile.get("regime", "UNKNOWN")),
            "strategy_hint": str(gex_profile.get("strategy_hint", "")),
            "zero_gamma_strike": float(zero_gamma),
            "gamma_flip_distance_pct": float(gamma_flip_distance_pct),
            "max_gamma_strike": float(gex_profile.get("max_gamma_strike", atm_strike)),
            "min_gamma_strike": float(gex_profile.get("min_gamma_strike", atm_strike)),
            "zero_gamma_proximity": float(zero_gamma_proximity),
            "wall_pressure": float(wall_pressure),
            "liquidity_vacuum": float(liquidity_vacuum),
            "expiry_urgency": float(urgency),
            "cascade_score": float(cascade_score),
            "negative_gamma": bool(negative_gamma),
            "directional_pressure": float(directional_pressure),
            "pressure_by_strike": pressure_by_strike,
            "call_gamma": call_gamma,
            "put_gamma": put_gamma,
            "call_delta": call_delta,
            "put_delta": put_delta,
        }

        context = {
            "spot": float(spot),
            "T": float(T),
            "days_to_expiry": float(dte),
            "atm_strike": float(atm_strike),
            "strike_step": float(step),
            "call_oi_map": call_oi,
            "put_oi_map": put_oi,
            "call_iv_map": call_iv,
            "put_iv_map": put_iv,
            "call_volume_map": call_volume,
            "put_volume_map": put_volume,
            "bid_quotes_ce": bid_ce,
            "ask_quotes_ce": ask_ce,
            "bid_quotes_pe": bid_pe,
            "ask_quotes_pe": ask_pe,
            "dealer_flow": dealer_flow,
            "market_state": market_state,
        }
        self._last_chain_context = context
        return context

    def _structural_break_score(
        self,
        *,
        surface_iv_used: Optional[float],
        chain_atm_iv_used: Optional[float],
        local_skew_curvature: Optional[float],
        term_structure_slope: Optional[float],
        hurst: Optional[float],
        hawkes_cluster: Optional[float],
        days_to_rbi: Optional[float],
        days_to_fed: Optional[float],
        event_signal: Optional[str] = None,
        event_pct: Optional[float] = None,
    ) -> Tuple[float, Dict[str, float]]:
        gap = 0.0
        if surface_iv_used is not None and chain_atm_iv_used is not None:
            gap = _safe_float(surface_iv_used) - _safe_float(chain_atm_iv_used)
        surface_gap = _clip01(abs(gap) / 0.025)
        skew_break = _clip01(abs(_safe_float(local_skew_curvature, 0.0)) / 0.050)
        term_break = _clip01(abs(_safe_float(term_structure_slope, 0.0)) / 0.040)
        hurst_value = _safe_float(hurst, 0.5)
        rough_break = _clip01(max(0.0, 0.35 - hurst_value) / 0.20)
        hawkes_break = _clip01(_safe_float(hawkes_cluster, 0.0) / 1.50)
        days_to_event = min(_safe_float(days_to_rbi, 99.0), _safe_float(days_to_fed, 99.0))
        event_clock = 1.0 if days_to_event <= 1.0 else 0.70 if days_to_event <= 2.0 else 0.40 if days_to_event <= 5.0 else 0.0
        event_jump = _clip01(abs(_safe_float(event_pct, 0.0)) / 8.0)
        event_flag = 0.0
        if isinstance(event_signal, str) and event_signal.upper() in {"HIGH_EVENT_PREMIUM", "MODERATE_EVENT_PREMIUM"}:
            event_flag = 1.0 if event_signal.upper() == "HIGH_EVENT_PREMIUM" else 0.5

        score = float(np.clip(
            0.25 * surface_gap
            + 0.18 * skew_break
            + 0.14 * term_break
            + 0.16 * rough_break
            + 0.14 * hawkes_break
            + 0.09 * max(event_clock, event_jump)
            + 0.04 * event_flag,
            0.0,
            1.0,
        ))
        return score, {
            "surface_gap": float(surface_gap),
            "skew_break": float(skew_break),
            "term_break": float(term_break),
            "rough_break": float(rough_break),
            "hawkes_break": float(hawkes_break),
            "event_clock": float(event_clock),
            "event_jump": float(event_jump),
            "event_flag": float(event_flag),
            "raw_surface_gap": float(gap),
        }

    def _build_hold_decision(
        self,
        *,
        fair_value: float,
        market_price: float,
        option_type: str,
        strike: float,
        confidence_interval: Tuple[float, float],
        why: str,
        abstention_reason: str,
        reasons: List[str],
        dealer_flow: Dict[str, Any],
        structural_break: float,
        boring_regime_score: float,
        stackelberg_score: float,
        observed_iv: Optional[float],
        expected_iv: Optional[float],
        local_skew_curvature: float,
        term_structure_slope: float,
        hurst: float,
        hawkes_cluster: float,
        diagnostics: Dict[str, Any],
        actionability_score: float = 0.0,
    ) -> Omega2Decision:
        return Omega2Decision(
            signal="HOLD",
            action="HOLD / NO EDGE",
            conviction_score=int(np.clip(20.0 * max(actionability_score, 0.0), 0.0, 35.0)),
            expected_edge_pct=0.0,
            expected_edge_abs=0.0,
            fair_value=float(fair_value),
            market_price=float(market_price),
            option_type=str(option_type).upper(),
            strike=float(strike),
            confidence_interval=(float(confidence_interval[0]), float(confidence_interval[1])),
            why=why,
            actionability_score=float(actionability_score),
            actionability_reasons=list(dict.fromkeys([str(item) for item in reasons if item])),
            dealer_gamma_regime=str(dealer_flow.get("regime", "UNKNOWN")),
            dealer_total_gex=float(dealer_flow.get("total_gex", 0.0)),
            dealer_zero_gamma_strike=float(dealer_flow.get("zero_gamma_strike", 0.0)),
            dealer_cascade_score=float(dealer_flow.get("cascade_score", 0.0)),
            stackelberg_score=float(stackelberg_score),
            structural_break_score=float(structural_break),
            boring_regime_score=float(boring_regime_score),
            abstain=True,
            abstention_reason=abstention_reason,
            observed_iv=observed_iv,
            expected_iv=expected_iv,
            local_skew_curvature=float(local_skew_curvature),
            term_structure_slope=float(term_structure_slope),
            hurst=float(hurst),
            hawkes_cluster=float(hawkes_cluster),
            dealer_flow_state=dict(dealer_flow),
            diagnostics=dict(diagnostics),
        )

    def evaluate_option(
        self,
        *,
        spot: float,
        strike: float,
        option_type: str,
        fair_value: float,
        market_price: float,
        confidence_interval: Optional[Tuple[float, float]] = None,
        confidence_level: float = 50.0,
        profit_probability: float = 50.0,
        ml_confidence: float = 0.0,
        sentiment_score: float = 0.0,
        surface_iv_used: Optional[float] = None,
        chain_atm_iv_used: Optional[float] = None,
        local_skew_curvature: Optional[float] = None,
        term_structure_slope: Optional[float] = None,
        hurst: Optional[float] = None,
        hawkes_cluster: Optional[float] = None,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        volume_oi_ratio: Optional[float] = None,
        days_to_rbi: Optional[float] = None,
        days_to_fed: Optional[float] = None,
        regime: Optional[str] = None,
        execution_context: Optional[Dict[str, Any]] = None,
        event_signal: Optional[str] = None,
        event_pct: Optional[float] = None,
        actionability_penalty: float = 1.0,
        observed_iv: Optional[float] = None,
        expected_iv: Optional[float] = None,
    ) -> Omega2Decision:
        spot = max(_safe_float(spot, 0.0), 1e-8)
        strike = _safe_float(strike, spot)
        market = max(_safe_float(market_price, 0.0), 1e-8)
        fair = max(_safe_float(fair_value, market), 1e-8)
        confidence = confidence_interval or (fair, fair)
        ci_low = _safe_float(confidence[0], fair)
        ci_high = _safe_float(confidence[1], fair)
        spread = max(_safe_float(ask, market) - _safe_float(bid, market), 0.0)
        spread_pct = spread / max(market, 1e-8) * 100.0
        voi = max(_safe_float(volume_oi_ratio, 0.0), 0.0)
        liquidity_quality = float(np.clip((1.0 - spread_pct / 18.0), 0.0, 1.0) * np.clip(voi / 0.12, 0.0, 1.0))
        penalty = float(np.clip(actionability_penalty, 0.0, 1.0))

        context = execution_context or self._last_chain_context or {}
        dealer_flow = dict(context.get("dealer_flow") or {})
        if not dealer_flow:
            dealer_flow = {
                "total_gex": 0.0,
                "gex_sign": 0.0,
                "regime": "UNKNOWN",
                "zero_gamma_strike": float(_safe_float(strike, spot)),
                "gamma_flip_distance_pct": 999.0,
                "zero_gamma_proximity": 0.0,
                "wall_pressure": 0.0,
                "liquidity_vacuum": 0.0,
                "expiry_urgency": 0.0,
                "cascade_score": 0.0,
                "negative_gamma": False,
                "directional_pressure": 0.0,
                "pressure_by_strike": {},
            }

        nearest_pressure = dealer_flow.get("directional_pressure", 0.0)
        if isinstance(dealer_flow.get("pressure_by_strike"), dict) and dealer_flow["pressure_by_strike"]:
            nearest = _nearest_strike(strike, list(dealer_flow["pressure_by_strike"].keys()))
            if nearest is not None:
                values = np.asarray(list(dealer_flow["pressure_by_strike"].values()), dtype=float)
                scale = float(np.max(np.abs(values))) if values.size > 0 else 1.0
                nearest_pressure = _safe_float(dealer_flow["pressure_by_strike"].get(nearest), 0.0) / max(scale, 1.0)
        nearest_pressure = float(np.clip(nearest_pressure, -1.0, 1.0))

        structural_break, structural_diag = self._structural_break_score(
            surface_iv_used=surface_iv_used,
            chain_atm_iv_used=chain_atm_iv_used,
            local_skew_curvature=local_skew_curvature,
            term_structure_slope=term_structure_slope,
            hurst=hurst,
            hawkes_cluster=hawkes_cluster,
            days_to_rbi=days_to_rbi,
            days_to_fed=days_to_fed,
            event_signal=event_signal,
            event_pct=event_pct,
        )

        edge_buy_raw = (fair - market) / max(market, 1e-8) * 100.0
        edge_sell_raw = -edge_buy_raw
        ci_buy = max((ci_low - market) / max(market, 1e-8) * 100.0, 0.0)
        ci_sell = max((market - ci_high) / max(market, 1e-8) * 100.0, 0.0)
        cost_pct = 0.50 * spread_pct + max(0.0, (0.05 - voi) / 0.05) * 1.25 + max(0.0, spread_pct - 12.0) * 0.15
        if market <= 5.0:
            cost_pct += 0.75

        negative_gamma = bool(dealer_flow.get("negative_gamma", False))
        zero_gamma_proximity = _clip01(dealer_flow.get("zero_gamma_proximity", 0.0))
        liquidity_vacuum = _clip01(dealer_flow.get("liquidity_vacuum", 0.0))
        cascade_score = _clip01(dealer_flow.get("cascade_score", 0.0))

        option_type_upper = str(option_type or "").upper()
        if option_type_upper in ("CE", "CALL"):
            buy_dir_alignment = max(nearest_pressure, 0.0)
            sell_dir_alignment = max(-nearest_pressure, 0.0)
            long_action = "BUY CALL"
            short_action = "SELL CALL"
        else:
            buy_dir_alignment = max(-nearest_pressure, 0.0)
            sell_dir_alignment = max(nearest_pressure, 0.0)
            long_action = "BUY PUT"
            short_action = "SELL PUT"

        dealer_buy_score = float(np.clip(0.60 * cascade_score + 0.25 * buy_dir_alignment + 0.15 * liquidity_vacuum, 0.0, 1.0))
        dealer_sell_score = float(
            np.clip(
                0.35 * (1.0 - zero_gamma_proximity)
                + 0.30 * sell_dir_alignment
                + 0.20 * (1.0 if dealer_flow.get("gex_sign", 0.0) > 0 else 0.0)
                + 0.15 * max(0.0, 1.0 - liquidity_vacuum),
                0.0,
                1.0,
            )
        )

        confidence_norm = _clip01(_safe_float(confidence_level, 50.0) / 100.0)
        pop_buy = _clip01((_safe_float(profit_probability, 50.0) - 50.0) / 20.0)
        pop_sell = _clip01((50.0 - _safe_float(profit_probability, 50.0)) / 20.0)
        ml_norm = _clip01(_safe_float(ml_confidence, 0.0))
        sentiment = float(np.clip(_safe_float(sentiment_score, 0.0), -1.0, 1.0))
        buy_sent_alignment = max(sentiment, 0.0) if option_type_upper in ("CE", "CALL") else max(-sentiment, 0.0)
        sell_sent_alignment = max(-sentiment, 0.0) if option_type_upper in ("CE", "CALL") else max(sentiment, 0.0)

        buy_quality = float(np.clip(
            0.32 * structural_break
            + 0.23 * dealer_buy_score
            + 0.16 * confidence_norm
            + 0.11 * max(ci_buy, 0.0) / 3.0
            + 0.10 * pop_buy
            + 0.05 * ml_norm
            + 0.03 * buy_sent_alignment,
            0.0,
            1.0,
        ))
        sell_quality = float(np.clip(
            0.30 * structural_break
            + 0.25 * dealer_sell_score
            + 0.16 * confidence_norm
            + 0.12 * max(ci_sell, 0.0) / 3.0
            + 0.10 * pop_sell
            + 0.05 * ml_norm
            + 0.02 * sell_sent_alignment,
            0.0,
            1.0,
        ))

        edge_buy_net = edge_buy_raw - cost_pct
        edge_sell_net = edge_sell_raw - cost_pct
        buy_threshold = 0.65 + 0.70 * cost_pct + 1.10 * (1.0 - buy_quality)
        sell_threshold = 0.75 + 0.75 * cost_pct + 1.20 * (1.0 - sell_quality)

        boring_regime_score = float(np.clip(
            0.32 * (1.0 if dealer_flow.get("gex_sign", 0.0) > 0.0 else 0.0)
            + 0.22 * (1.0 - zero_gamma_proximity)
            + 0.18 * (1.0 - structural_break)
            + 0.12 * (1.0 - _clip01(max(ci_buy, ci_sell) / 2.0))
            + 0.10 * (1.0 - min(abs(edge_buy_raw), abs(edge_sell_raw)) / 3.0)
            + 0.06 * max(0.0, 1.0 - liquidity_vacuum),
            0.0,
            1.0,
        ))

        diagnostics = {
            "structural_diag": structural_diag,
            "liquidity_quality": float(liquidity_quality),
            "spread_pct": float(spread_pct),
            "cost_penalty_pct": float(cost_pct),
            "edge_buy_raw": float(edge_buy_raw),
            "edge_sell_raw": float(edge_sell_raw),
            "edge_buy_net": float(edge_buy_net),
            "edge_sell_net": float(edge_sell_net),
            "buy_threshold": float(buy_threshold),
            "sell_threshold": float(sell_threshold),
            "dealer_buy_score": float(dealer_buy_score),
            "dealer_sell_score": float(dealer_sell_score),
            "regime": str(regime or dealer_flow.get("regime", "UNKNOWN")),
            "penalty": float(penalty),
        }

        if penalty <= 0.0:
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="Execution guardrails explicitly blocked this contract, so OMEGA 2.0 stays flat.",
                abstention_reason="ACTIONABILITY_BLOCKED",
                reasons=["ACTIONABILITY_BLOCKED"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=0.0,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
            )

        if max(edge_buy_net, edge_sell_net) <= 0.0:
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="After spread, slippage, and liquidity penalties, the residual edge is effectively zero.",
                abstention_reason="EDGE_ERASED_BY_COSTS",
                reasons=["EDGE_ERASED_BY_COSTS"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=0.0,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
            )

        if boring_regime_score >= 0.72 and max(edge_buy_net, edge_sell_net) < 2.0 and structural_break < 0.55 and cascade_score < 0.60:
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="Positive dealer gamma, muted surface stress, and shallow executable edge point to a boring regime.",
                abstention_reason="BORING_REGIME",
                reasons=["BORING_REGIME"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=0.0,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
            )

        if ci_low <= market <= ci_high:
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="Market price is still inside the calibrated confidence band, so the modeled edge is not executable yet.",
                abstention_reason="INSIDE_CONFIDENCE_BAND",
                reasons=["INSIDE_CONFIDENCE_BAND"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=0.0,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
            )

        if liquidity_quality < 0.12 and max(edge_buy_net, edge_sell_net) < 3.0:
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="Spread and depth penalties overwhelm the modeled mispricing, so execution quality is too poor.",
                abstention_reason="LIQUIDITY_VACUUM",
                reasons=["LIQUIDITY_VACUUM"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=0.0,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
            )

        if edge_buy_net >= edge_sell_net:
            selected_signal = "BUY" if edge_buy_net > buy_threshold else "HOLD"
            selected_action = long_action if selected_signal == "BUY" else "HOLD / NO EDGE"
            selected_edge = float(max(edge_buy_net, 0.0))
            selected_quality = buy_quality
            selected_stackelberg = dealer_buy_score
            reasons = ["STRUCTURAL_UNDERPRICING", "STACKELBERG_LONG"] if selected_signal == "BUY" else ["NO_THRESHOLD_BREAK"]
        else:
            selected_signal = "SELL" if edge_sell_net > sell_threshold else "HOLD"
            selected_action = short_action if selected_signal == "SELL" else "HOLD / NO EDGE"
            selected_edge = float(max(edge_sell_net, 0.0))
            selected_quality = sell_quality
            selected_stackelberg = dealer_sell_score
            reasons = ["STRUCTURAL_OVERPRICING", "STACKELBERG_SHORT"] if selected_signal == "SELL" else ["NO_THRESHOLD_BREAK"]

        if selected_signal == "SELL" and negative_gamma and zero_gamma_proximity > 0.55:
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="Do not short premium inside a live negative-gamma pocket near the flip; dealer hedging can overpower model edge.",
                abstention_reason="SHORT_VOL_IN_NEGATIVE_GAMMA",
                reasons=["SHORT_VOL_IN_NEGATIVE_GAMMA"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=0.0,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
            )

        if selected_signal == "HOLD":
            return self._build_hold_decision(
                fair_value=fair,
                market_price=market,
                option_type=option_type_upper,
                strike=strike,
                confidence_interval=(ci_low, ci_high),
                why="Residual edge exists, but it does not clear the required threshold after costs and dealer-response penalties.",
                abstention_reason="NO_THRESHOLD_BREAK",
                reasons=["NO_THRESHOLD_BREAK"],
                dealer_flow=dealer_flow,
                structural_break=structural_break,
                boring_regime_score=boring_regime_score,
                stackelberg_score=selected_stackelberg,
                observed_iv=observed_iv,
                expected_iv=expected_iv,
                local_skew_curvature=_safe_float(local_skew_curvature, 0.0),
                term_structure_slope=_safe_float(term_structure_slope, 0.0),
                hurst=_safe_float(hurst, 0.5),
                hawkes_cluster=_safe_float(hawkes_cluster, 0.0),
                diagnostics=diagnostics,
                actionability_score=selected_quality * penalty,
            )

        selected_edge *= penalty
        selected_quality *= penalty
        selected_stackelberg *= penalty

        if selected_signal == "BUY":
            if selected_stackelberg > 0.60 and negative_gamma and zero_gamma_proximity > 0.60:
                why = (
                    f"Dealer short-gamma squeeze is building near {dealer_flow.get('zero_gamma_strike', strike):.0f}; "
                    f"modeled fair value sits {selected_edge:.1f}% above executable price after costs."
                )
                reasons.append("STACKELBERG_GAMMA_CASCADE")
            elif structural_diag.get("rough_break", 0.0) > 0.45 or structural_diag.get("hawkes_break", 0.0) > 0.45:
                why = (
                    f"Rough-vol and clustering stress imply convexity is underpriced by {selected_edge:.1f}% after costs; "
                    "dealer flow is aligned with long premium."
                )
            else:
                why = (
                    f"Surface dislocation and dealer-flow alignment leave {selected_edge:.1f}% residual edge after costs; "
                    "buy premium while the chain still lags fair value."
                )
        else:
            if structural_diag.get("event_clock", 0.0) > 0.50 or structural_diag.get("event_flag", 0.0) > 0.0:
                why = (
                    f"Event premium remains rich and dealer gamma is not forcing a squeeze; "
                    f"the option screens {selected_edge:.1f}% overpriced after execution costs."
                )
            else:
                why = (
                    f"Positive-gamma and mean-reversion conditions favor premium decay; "
                    f"the option remains {selected_edge:.1f}% rich after costs."
                )

        conviction = int(np.clip(
            100.0 * (
                0.34 * np.clip((selected_edge - (buy_threshold if selected_signal == "BUY" else sell_threshold)) / 6.0, 0.0, 1.0)
                + 0.22 * selected_quality
                + 0.18 * selected_stackelberg
                + 0.12 * confidence_norm
                + 0.08 * max(ci_buy, ci_sell) / 3.0
                + 0.06 * liquidity_quality
            ),
            1.0,
            99.0,
        ))

        return Omega2Decision(
            signal=selected_signal,
            action=selected_action,
            conviction_score=int(conviction),
            expected_edge_pct=round(float(selected_edge), 2),
            expected_edge_abs=round(float(market * selected_edge / 100.0), 2),
            fair_value=float(fair),
            market_price=float(market),
            option_type=option_type_upper,
            strike=float(strike),
            confidence_interval=(float(ci_low), float(ci_high)),
            why=why,
            actionability_score=float(selected_quality),
            actionability_reasons=list(dict.fromkeys([str(item) for item in reasons if item])),
            dealer_gamma_regime=str(dealer_flow.get("regime", "UNKNOWN")),
            dealer_total_gex=float(dealer_flow.get("total_gex", 0.0)),
            dealer_zero_gamma_strike=float(dealer_flow.get("zero_gamma_strike", 0.0)),
            dealer_cascade_score=float(dealer_flow.get("cascade_score", 0.0)),
            stackelberg_score=float(selected_stackelberg),
            structural_break_score=float(structural_break),
            boring_regime_score=float(boring_regime_score),
            abstain=False,
            abstention_reason="",
            observed_iv=observed_iv,
            expected_iv=expected_iv,
            local_skew_curvature=float(_safe_float(local_skew_curvature, 0.0)),
            term_structure_slope=float(_safe_float(term_structure_slope, 0.0)),
            hurst=float(_safe_float(hurst, 0.5)),
            hawkes_cluster=float(_safe_float(hawkes_cluster, 0.0)),
            dealer_flow_state=dict(dealer_flow),
            diagnostics=diagnostics,
        )

    def build_action_matrix(
        self,
        results: Sequence[Tuple[str, float, Any]],
        execution_context: Optional[Dict[str, Any]] = None,
    ) -> List[Omega2ActionMatrixRow]:
        rows: List[Omega2ActionMatrixRow] = []
        context = execution_context or self._last_chain_context or {}

        for option_type, strike, result in results:
            action = str(getattr(result, "action", "HOLD / NO EDGE"))
            if action.upper().startswith("HOLD"):
                continue
            row = Omega2ActionMatrixRow(
                contract=f"{str(option_type).upper()} {int(round(_safe_float(strike, 0.0)))}",
                action=action,
                conviction_score=int(getattr(result, "conviction_score", 0) or 0),
                expected_edge=round(_safe_float(getattr(result, "expected_edge_pct", 0.0), 0.0), 2),
                why=str(getattr(result, "why", "") or ""),
                fair_value=round(_safe_float(getattr(result, "fair_value", 0.0), 0.0), 2),
                market=round(_safe_float(getattr(result, "market_price", 0.0), 0.0), 2),
                signal=str(getattr(result, "signal", "HOLD")),
                strike=int(round(_safe_float(strike, 0.0))),
                option_type=str(option_type).upper(),
                dealer_regime=str(getattr(result, "dealer_gamma_regime", context.get("dealer_flow", {}).get("regime", "UNKNOWN"))),
                zero_gamma=round(
                    _safe_float(
                        getattr(result, "dealer_zero_gamma_strike", context.get("dealer_flow", {}).get("zero_gamma_strike", 0.0)),
                        0.0,
                    ),
                    2,
                ),
            )
            rows.append(row)

        rows.sort(
            key=lambda row: (_safe_int(row.conviction_score, 0), _safe_float(row.expected_edge, 0.0)),
            reverse=True,
        )
        self._last_action_matrix = rows
        return rows

    def get_last_action_matrix(self) -> List[Omega2ActionMatrixRow]:
        return list(self._last_action_matrix)

    def get_last_chain_context(self) -> Dict[str, Any]:
        return dict(self._last_chain_context)
