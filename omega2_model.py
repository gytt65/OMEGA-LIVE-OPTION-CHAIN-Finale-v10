from __future__ import annotations

from math import erf, exp, log, sqrt
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from omega2_execution_engine import Omega2ExecutionEngine
from omega2_types import Omega2ActionMatrixRow, Omega2ScanResult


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


def _coerce_vol(value: Any, default: float = 0.15) -> float:
    vol = _safe_float(value, default)
    if vol <= 0.0:
        vol = default
    if vol > 3.0:
        vol /= 100.0
    return float(np.clip(vol, 0.02, 3.0))


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def _nearest_strike(value: float, strikes: Sequence[float]) -> Optional[float]:
    if not strikes:
        return None
    arr = np.asarray([_safe_float(s, np.nan) for s in strikes], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr[np.argmin(np.abs(arr - float(value)))])


class Omega2Model:
    """Isolated, advisory-only OMEGA 2.0 execution model."""

    def __init__(self, lot_size: int = 65):
        self.lot_size = int(max(lot_size, 1))
        self.execution_engine = Omega2ExecutionEngine(lot_size=self.lot_size)
        self._last_action_matrix: List[Omega2ActionMatrixRow] = []
        self._last_chain_context: Dict[str, Any] = {}
        self._last_scan_results: List[Tuple[str, float, Omega2ScanResult]] = []

    @staticmethod
    def _bs_price(spot: float, strike: float, T: float, r: float, q: float, sigma: float, option_type: str) -> float:
        spot = max(_safe_float(spot, 0.0), 1e-8)
        strike = max(_safe_float(strike, spot), 1e-8)
        T = max(_safe_float(T, 0.0), 1e-8)
        sigma = max(_coerce_vol(sigma, 0.15), 1e-6)
        d1 = (log(spot / strike) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)
        if str(option_type).upper() in ("CE", "CALL"):
            return float(spot * exp(-q * T) * _norm_cdf(d1) - strike * exp(-r * T) * _norm_cdf(d2))
        return float(strike * exp(-r * T) * _norm_cdf(-d2) - spot * exp(-q * T) * _norm_cdf(-d1))

    @staticmethod
    def _normalize_float_map(map_like: Optional[Dict[Any, Any]], is_vol: bool = False) -> Dict[float, float]:
        out: Dict[float, float] = {}
        if not isinstance(map_like, dict):
            return out
        for key, value in map_like.items():
            strike = _safe_float(key, np.nan)
            if not np.isfinite(strike):
                continue
            out[float(strike)] = _coerce_vol(value, 0.15) if is_vol else _safe_float(value, 0.0)
        return out

    @staticmethod
    def _estimate_hurst(returns_30d: Optional[Iterable[float]]) -> float:
        try:
            raw = [] if returns_30d is None else list(returns_30d)
            arr = np.asarray(raw, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size < 16:
                return 0.50
            lags = np.array([2, 4, 8, 12], dtype=float)
            tau = []
            for lag in lags.astype(int):
                if arr.size <= lag:
                    continue
                diff = arr[lag:] - arr[:-lag]
                std = float(np.std(diff))
                if std > 0:
                    tau.append(std)
                else:
                    tau.append(1e-6)
            if len(tau) < 2:
                return 0.50
            slope = np.polyfit(np.log(lags[:len(tau)]), np.log(np.asarray(tau)), 1)[0]
            return float(np.clip(slope, 0.10, 0.90))
        except Exception:
            return 0.50

    @staticmethod
    def _estimate_hawkes_cluster(returns_30d: Optional[Iterable[float]]) -> float:
        try:
            raw = [] if returns_30d is None else list(returns_30d)
            arr = np.asarray(raw, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size < 8:
                return 0.0
            abs_arr = np.abs(arr)
            recent = float(np.mean(abs_arr[-5:]))
            base = float(np.mean(abs_arr[:-5])) if arr.size > 5 else recent
            burst = max(recent / max(base, 1e-8) - 1.0, 0.0)
            signs = np.sign(arr[-8:])
            run_lengths = []
            current = 1
            for idx in range(1, len(signs)):
                if signs[idx] != 0 and signs[idx] == signs[idx - 1]:
                    current += 1
                else:
                    run_lengths.append(current)
                    current = 1
            run_lengths.append(current)
            persistence = max(np.mean(run_lengths) - 1.0, 0.0) if run_lengths else 0.0
            return float(np.clip(0.8 * burst + 0.4 * persistence, 0.0, 2.0))
        except Exception:
            return 0.0

    @staticmethod
    def _estimate_term_structure_slope(
        market_state: Dict[str, Any],
        days_to_expiry: float,
        observed_iv: float,
        chain_atm_iv: float,
    ) -> float:
        if market_state:
            raw = market_state.get("vix_term_slope")
            if raw is not None:
                slope = _safe_float(raw, 0.0)
                if abs(slope) > 1.0:
                    slope /= 100.0
                return float(np.clip(slope, -0.15, 0.15))
        horizon_bias = np.clip((7.0 - _safe_float(days_to_expiry, 7.0)) / 30.0, -0.15, 0.15)
        return float(np.clip((observed_iv - chain_atm_iv) * 0.35 + horizon_bias * 0.20, -0.15, 0.15))

    @staticmethod
    def _estimate_event_signal(
        *,
        days_to_rbi: Optional[float],
        days_to_fed: Optional[float],
        india_vix: Optional[float],
        chain_atm_iv: float,
    ) -> Tuple[str, float]:
        d_event = min(_safe_float(days_to_rbi, 99.0), _safe_float(days_to_fed, 99.0))
        vix_level = _safe_float(india_vix, chain_atm_iv * 100.0)
        premium_pct = float(max(vix_level - chain_atm_iv * 100.0, 0.0))
        if d_event <= 2.0 and premium_pct >= 3.0:
            return "HIGH_EVENT_PREMIUM", premium_pct
        if d_event <= 5.0 and premium_pct >= 1.5:
            return "MODERATE_EVENT_PREMIUM", premium_pct
        return "NONE", premium_pct

    @staticmethod
    def _estimate_sentiment_score(market_state: Dict[str, Any], option_type: str) -> float:
        fii = _safe_float(market_state.get("fii_net_flow"), 0.0)
        dii = _safe_float(market_state.get("dii_net_flow"), 0.0)
        news = _safe_float(market_state.get("news_sentiment"), 0.0)
        pcr = _safe_float(market_state.get("pcr_oi"), 1.0)
        flow = np.clip((fii - dii) / 5000.0, -1.0, 1.0)
        sentiment = np.clip(news / 100.0, -1.0, 1.0)
        pcr_tilt = np.clip((pcr - 1.0) / 0.35, -1.0, 1.0)
        if str(option_type).upper() in ("CE", "CALL"):
            score = 0.50 * flow + 0.30 * sentiment - 0.20 * pcr_tilt
        else:
            score = -0.50 * flow - 0.20 * sentiment + 0.30 * pcr_tilt
        return float(np.clip(score, -1.0, 1.0))

    @staticmethod
    def _estimate_local_skew_curvature(iv_map: Dict[float, float], strike: float, fallback: float) -> float:
        if not iv_map:
            return 0.0
        strikes = sorted(iv_map.keys())
        if len(strikes) < 3:
            return 0.0
        nearest = _nearest_strike(strike, strikes)
        if nearest is None:
            return 0.0
        idx = strikes.index(nearest)
        if idx == 0 or idx == len(strikes) - 1:
            return 0.0
        left = strikes[idx - 1]
        mid = strikes[idx]
        right = strikes[idx + 1]
        denom = max(((right - mid) * (mid - left)), 1.0)
        curvature = (iv_map[right] - 2.0 * iv_map[mid] + iv_map[left]) / denom
        scale = max(fallback, 0.05)
        return float(np.clip(curvature * 10000.0 / scale, -0.10, 0.10))

    @staticmethod
    def _estimate_atm_iv(call_iv_map: Dict[float, float], put_iv_map: Dict[float, float], spot: float, fallback_iv: float) -> float:
        strikes = sorted(set(call_iv_map.keys()) | set(put_iv_map.keys()))
        if not strikes:
            return fallback_iv
        atm = _nearest_strike(spot, strikes)
        if atm is None:
            return fallback_iv
        ivs = []
        if atm in call_iv_map:
            ivs.append(call_iv_map[atm])
        if atm in put_iv_map:
            ivs.append(put_iv_map[atm])
        if not ivs:
            return fallback_iv
        return float(np.clip(float(np.mean(ivs)), 0.02, 3.0))

    @staticmethod
    def _expected_surface_iv(
        *,
        observed_iv: float,
        chain_atm_iv: float,
        option_type: str,
        local_skew_curvature: float,
        term_structure_slope: float,
        hurst: float,
        hawkes_cluster: float,
        dealer_flow: Dict[str, Any],
        event_signal: str,
    ) -> Tuple[float, Dict[str, float]]:
        negative_gamma = bool(dealer_flow.get("negative_gamma", False))
        positive_gamma = _safe_float(dealer_flow.get("gex_sign", 0.0), 0.0) > 0.0
        cascade = _clip01(dealer_flow.get("cascade_score", 0.0))
        proximity = _clip01(dealer_flow.get("zero_gamma_proximity", 0.0))
        wall_pressure = _clip01(dealer_flow.get("wall_pressure", 0.0))
        rough_break = _clip01(max(0.0, 0.35 - _safe_float(hurst, 0.5)) / 0.20)
        hawkes_break = _clip01(_safe_float(hawkes_cluster, 0.0) / 1.50)
        event_flag = 1.0 if str(event_signal).upper() == "HIGH_EVENT_PREMIUM" else 0.5 if str(event_signal).upper() == "MODERATE_EVENT_PREMIUM" else 0.0
        term_pos = max(_safe_float(term_structure_slope, 0.0), 0.0)
        term_neg = max(-_safe_float(term_structure_slope, 0.0), 0.0)
        skew = _safe_float(local_skew_curvature, 0.0)

        bias = (
            0.10 * (1.0 if negative_gamma else 0.0) * cascade
            + 0.06 * proximity
            + 0.05 * rough_break
            + 0.05 * hawkes_break
            + 0.04 * event_flag
            + 0.03 * wall_pressure
            + 0.03 * term_pos
            - 0.08 * (1.0 if positive_gamma else 0.0) * (1.0 - proximity)
            - 0.03 * term_neg
        )

        if str(option_type).upper() in ("PE", "PUT"):
            bias += 0.02 * np.clip(skew, -1.0, 1.0)
        else:
            bias -= 0.02 * np.clip(skew, -1.0, 1.0)

        anchor = 0.60 * observed_iv + 0.40 * chain_atm_iv
        expected_iv = float(np.clip(anchor * (1.0 + np.clip(bias, -0.18, 0.25)), 0.02, 3.0))
        return expected_iv, {
            "vol_bias": float(np.clip(bias, -0.18, 0.25)),
            "rough_break": float(rough_break),
            "hawkes_break": float(hawkes_break),
            "event_flag": float(event_flag),
            "cascade": float(cascade),
            "proximity": float(proximity),
            "positive_gamma": 1.0 if positive_gamma else 0.0,
        }

    @staticmethod
    def _confidence_band(
        *,
        fair_value: float,
        market_price: float,
        bid: Optional[float],
        ask: Optional[float],
        observed_iv: float,
        expected_iv: float,
        structural_bias: float,
        dealer_flow: Dict[str, Any],
    ) -> Tuple[Tuple[float, float], float, float]:
        market = max(_safe_float(market_price, fair_value), 0.01)
        fair = max(_safe_float(fair_value, market), 0.01)
        bid_v = _safe_float(bid, market)
        ask_v = _safe_float(ask, market)
        spread = max(ask_v - bid_v, 0.0)
        spread_ratio = spread / max(market, 0.01)
        vol_gap = abs(_safe_float(expected_iv, observed_iv) - _safe_float(observed_iv, expected_iv))
        cascade = _clip01(dealer_flow.get("cascade_score", 0.0))
        uncertainty = np.clip(
            0.05 + 0.80 * spread_ratio + 1.60 * vol_gap + 0.10 * (1.0 - _clip01(structural_bias)) + 0.10 * cascade,
            0.04,
            0.40,
        )
        band_abs = max(spread * 0.75, fair * uncertainty * 0.35, 0.15)
        conf_low = max(fair - band_abs, 0.01)
        conf_high = fair + band_abs
        confidence_level = float(np.clip(84.0 - 70.0 * uncertainty + 12.0 * structural_bias, 35.0, 96.0))
        ml_confidence = float(np.clip(confidence_level / 100.0, 0.0, 1.0))
        return (float(conf_low), float(conf_high)), confidence_level, ml_confidence

    def _build_execution_context(
        self,
        *,
        spot: float,
        strike: float,
        T: float,
        r: float,
        q: float,
        call_oi_map: Dict[float, float],
        put_oi_map: Dict[float, float],
        call_iv_map: Dict[float, float],
        put_iv_map: Dict[float, float],
        call_volume_map: Dict[float, float],
        put_volume_map: Dict[float, float],
        bid_quotes_ce: Dict[float, float],
        ask_quotes_ce: Dict[float, float],
        bid_quotes_pe: Dict[float, float],
        ask_quotes_pe: Dict[float, float],
        days_to_expiry: float,
        market_state: Dict[str, Any],
        zero_gamma_strike: Optional[float],
        total_gex: Optional[float],
    ) -> Dict[str, Any]:
        strikes = sorted(
            set(call_oi_map.keys())
            | set(put_oi_map.keys())
            | set(call_iv_map.keys())
            | set(put_iv_map.keys())
            | set(call_volume_map.keys())
            | set(put_volume_map.keys())
            | set(bid_quotes_ce.keys())
            | set(ask_quotes_ce.keys())
            | set(bid_quotes_pe.keys())
            | set(ask_quotes_pe.keys())
            | {float(strike)}
        )
        context = self.execution_engine.build_chain_context(
            spot=spot,
            strikes=strikes,
            T=T,
            r=r,
            q=q,
            call_oi_map=call_oi_map,
            put_oi_map=put_oi_map,
            call_iv_map=call_iv_map,
            put_iv_map=put_iv_map,
            call_volume_map=call_volume_map,
            put_volume_map=put_volume_map,
            bid_quotes_ce=bid_quotes_ce,
            ask_quotes_ce=ask_quotes_ce,
            bid_quotes_pe=bid_quotes_pe,
            ask_quotes_pe=ask_quotes_pe,
            days_to_expiry=days_to_expiry,
            market_state=market_state,
            zero_gamma_strike=zero_gamma_strike,
            total_gex=total_gex,
        )
        self._last_chain_context = dict(context)
        return context

    def price_option(
        self,
        *,
        spot: float,
        strike: float,
        T: float,
        option_type: str,
        market_price: float,
        r: float = 0.065,
        q: float = 0.012,
        india_vix: Optional[float] = None,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        volume_oi_ratio: Optional[float] = None,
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
        zero_gamma_strike: Optional[float] = None,
        total_gex: Optional[float] = None,
        market_state: Optional[Dict[str, Any]] = None,
        returns_30d: Optional[Iterable[float]] = None,
        days_to_rbi: Optional[float] = None,
        days_to_fed: Optional[float] = None,
        event_signal: Optional[str] = None,
        event_pct: Optional[float] = None,
        execution_context: Optional[Dict[str, Any]] = None,
        actionability_penalty: float = 1.0,
    ) -> Omega2ScanResult:
        spot = max(_safe_float(spot, 0.0), 1e-8)
        strike = _safe_float(strike, spot)
        T = max(_safe_float(T, 0.0), 1.0 / 3650.0)
        market = max(_safe_float(market_price, 0.0), 0.01)
        market_state = dict(market_state or {})
        if india_vix is not None:
            market_state.setdefault("vix", _safe_float(india_vix, 15.0) / 100.0 if _safe_float(india_vix, 15.0) > 3.0 else _safe_float(india_vix, 0.15))
        fallback_iv = _coerce_vol(market_state.get("atm_iv", market_state.get("vix", 0.15)), 0.15)

        call_oi = self._normalize_float_map(call_oi_map)
        put_oi = self._normalize_float_map(put_oi_map)
        call_iv = self._normalize_float_map(call_iv_map, is_vol=True)
        put_iv = self._normalize_float_map(put_iv_map, is_vol=True)
        call_volume = self._normalize_float_map(call_volume_map)
        put_volume = self._normalize_float_map(put_volume_map)
        bid_ce = self._normalize_float_map(bid_quotes_ce)
        ask_ce = self._normalize_float_map(ask_quotes_ce)
        bid_pe = self._normalize_float_map(bid_quotes_pe)
        ask_pe = self._normalize_float_map(ask_quotes_pe)
        dte = max(T * 365.0, 1.0)

        if execution_context is None:
            execution_context = self._build_execution_context(
                spot=spot,
                strike=strike,
                T=T,
                r=r,
                q=q,
                call_oi_map=call_oi,
                put_oi_map=put_oi,
                call_iv_map=call_iv,
                put_iv_map=put_iv,
                call_volume_map=call_volume,
                put_volume_map=put_volume,
                bid_quotes_ce=bid_ce,
                ask_quotes_ce=ask_ce,
                bid_quotes_pe=bid_pe,
                ask_quotes_pe=ask_pe,
                days_to_expiry=dte,
                market_state=market_state,
                zero_gamma_strike=zero_gamma_strike,
                total_gex=total_gex,
            )
        else:
            self._last_chain_context = dict(execution_context)

        side_iv_map = call_iv if str(option_type).upper() in ("CE", "CALL") else put_iv
        observed_iv = side_iv_map.get(float(strike))
        if observed_iv is None:
            nearest = _nearest_strike(strike, list(side_iv_map.keys()))
            if nearest is not None:
                observed_iv = side_iv_map.get(nearest)
        if observed_iv is None:
            observed_iv = fallback_iv

        chain_atm_iv = self._estimate_atm_iv(call_iv, put_iv, spot, observed_iv)
        local_skew_curvature = self._estimate_local_skew_curvature(side_iv_map, strike, observed_iv)
        term_structure_slope = self._estimate_term_structure_slope(market_state, dte, observed_iv, chain_atm_iv)
        hurst = self._estimate_hurst(returns_30d)
        hawkes_cluster = self._estimate_hawkes_cluster(returns_30d)
        event_signal = event_signal or self._estimate_event_signal(
            days_to_rbi=days_to_rbi,
            days_to_fed=days_to_fed,
            india_vix=india_vix,
            chain_atm_iv=chain_atm_iv,
        )[0]
        if event_pct is None:
            event_pct = self._estimate_event_signal(
                days_to_rbi=days_to_rbi,
                days_to_fed=days_to_fed,
                india_vix=india_vix,
                chain_atm_iv=chain_atm_iv,
            )[1]

        dealer_flow = dict(execution_context.get("dealer_flow") or {})
        expected_iv, iv_diag = self._expected_surface_iv(
            observed_iv=observed_iv,
            chain_atm_iv=chain_atm_iv,
            option_type=option_type,
            local_skew_curvature=local_skew_curvature,
            term_structure_slope=term_structure_slope,
            hurst=hurst,
            hawkes_cluster=hawkes_cluster,
            dealer_flow=dealer_flow,
            event_signal=event_signal,
        )
        fair_value = self._bs_price(spot, strike, T, r, q, expected_iv, option_type)

        if volume_oi_ratio is None:
            if str(option_type).upper() in ("CE", "CALL"):
                volume_oi_ratio = call_volume.get(float(strike), 0.0) / max(call_oi.get(float(strike), 0.0), 1.0)
            else:
                volume_oi_ratio = put_volume.get(float(strike), 0.0) / max(put_oi.get(float(strike), 0.0), 1.0)

        confidence_interval, confidence_level, ml_confidence = self._confidence_band(
            fair_value=fair_value,
            market_price=market,
            bid=bid,
            ask=ask,
            observed_iv=observed_iv,
            expected_iv=expected_iv,
            structural_bias=max(iv_diag.get("rough_break", 0.0), iv_diag.get("hawkes_break", 0.0), abs(iv_diag.get("vol_bias", 0.0))),
            dealer_flow=dealer_flow,
        )

        band_width = max(confidence_interval[1] - confidence_interval[0], 0.01)
        profit_probability = float(
            np.clip(
                50.0 + ((fair_value - market) / band_width) * 25.0,
                5.0,
                95.0,
            )
        )
        sentiment_score = self._estimate_sentiment_score(market_state, option_type)

        decision = self.execution_engine.evaluate_option(
            spot=spot,
            strike=strike,
            option_type=option_type,
            fair_value=fair_value,
            market_price=market,
            confidence_interval=confidence_interval,
            confidence_level=confidence_level,
            profit_probability=profit_probability,
            ml_confidence=ml_confidence,
            sentiment_score=sentiment_score,
            surface_iv_used=expected_iv,
            chain_atm_iv_used=chain_atm_iv,
            local_skew_curvature=local_skew_curvature,
            term_structure_slope=term_structure_slope,
            hurst=hurst,
            hawkes_cluster=hawkes_cluster,
            bid=bid,
            ask=ask,
            volume_oi_ratio=volume_oi_ratio,
            days_to_rbi=days_to_rbi,
            days_to_fed=days_to_fed,
            regime=market_state.get("regime"),
            execution_context=execution_context,
            event_signal=event_signal,
            event_pct=event_pct,
            actionability_penalty=actionability_penalty,
            observed_iv=observed_iv,
            expected_iv=expected_iv,
        )

        diagnostics = dict(decision.diagnostics or {})
        diagnostics["iv_diag"] = iv_diag
        mispricing_pct = (fair_value - market) / max(market, 1e-8) * 100.0
        return Omega2ScanResult(
            signal=decision.signal,
            action=decision.action,
            conviction_score=int(decision.conviction_score),
            expected_edge_pct=float(decision.expected_edge_pct),
            expected_edge_abs=float(decision.expected_edge_abs),
            fair_value=float(fair_value),
            market_price=float(market),
            mispricing_pct=float(mispricing_pct),
            option_type=str(option_type).upper(),
            strike=float(strike),
            confidence_interval=decision.confidence_interval,
            why=decision.why,
            actionability_score=float(decision.actionability_score),
            actionability_reasons=list(decision.actionability_reasons),
            dealer_gamma_regime=decision.dealer_gamma_regime,
            dealer_total_gex=float(decision.dealer_total_gex),
            dealer_zero_gamma_strike=float(decision.dealer_zero_gamma_strike),
            dealer_cascade_score=float(decision.dealer_cascade_score),
            stackelberg_score=float(decision.stackelberg_score),
            structural_break_score=float(decision.structural_break_score),
            boring_regime_score=float(decision.boring_regime_score),
            abstain=bool(decision.abstain),
            abstention_reason=decision.abstention_reason,
            observed_iv=observed_iv,
            expected_iv=expected_iv,
            local_skew_curvature=float(local_skew_curvature),
            term_structure_slope=float(term_structure_slope),
            hurst=float(hurst),
            hawkes_cluster=float(hawkes_cluster),
            dealer_flow_state=dict(decision.dealer_flow_state),
            diagnostics=diagnostics,
        )

    def scan_chain(
        self,
        *,
        spot: float,
        T: float,
        market_ce: Optional[Dict[Any, Any]] = None,
        market_pe: Optional[Dict[Any, Any]] = None,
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
        volume_oi_ratio_ce: Optional[Dict[Any, Any]] = None,
        bid_quotes_pe: Optional[Dict[Any, Any]] = None,
        ask_quotes_pe: Optional[Dict[Any, Any]] = None,
        volume_oi_ratio_pe: Optional[Dict[Any, Any]] = None,
        zero_gamma_strike: Optional[float] = None,
        total_gex: Optional[float] = None,
        market_state: Optional[Dict[str, Any]] = None,
        returns_30d: Optional[Iterable[float]] = None,
        days_to_rbi: Optional[float] = None,
        days_to_fed: Optional[float] = None,
        scan_strikes: Optional[Sequence[float]] = None,
        actionability_penalty: float = 1.0,
    ) -> List[Tuple[str, float, Omega2ScanResult]]:
        market_ce_map = self._normalize_float_map(market_ce)
        market_pe_map = self._normalize_float_map(market_pe)
        call_oi = self._normalize_float_map(call_oi_map)
        put_oi = self._normalize_float_map(put_oi_map)
        call_iv = self._normalize_float_map(call_iv_map, is_vol=True)
        put_iv = self._normalize_float_map(put_iv_map, is_vol=True)
        call_volume = self._normalize_float_map(call_volume_map)
        put_volume = self._normalize_float_map(put_volume_map)
        bid_ce = self._normalize_float_map(bid_quotes_ce)
        ask_ce = self._normalize_float_map(ask_quotes_ce)
        bid_pe = self._normalize_float_map(bid_quotes_pe)
        ask_pe = self._normalize_float_map(ask_quotes_pe)
        voi_ce = self._normalize_float_map(volume_oi_ratio_ce)
        voi_pe = self._normalize_float_map(volume_oi_ratio_pe)
        market_state = dict(market_state or {})

        strikes = sorted(set(market_ce_map.keys()) | set(market_pe_map.keys()))
        if scan_strikes is not None:
            strike_filter = {float(_safe_float(strike, np.nan)) for strike in scan_strikes if np.isfinite(_safe_float(strike, np.nan))}
            strikes = [strike for strike in strikes if strike in strike_filter]
        if not strikes:
            self._last_scan_results = []
            self._last_action_matrix = []
            return []

        execution_context = self._build_execution_context(
            spot=spot,
            strike=strikes[0],
            T=T,
            r=r,
            q=q,
            call_oi_map=call_oi,
            put_oi_map=put_oi,
            call_iv_map=call_iv,
            put_iv_map=put_iv,
            call_volume_map=call_volume,
            put_volume_map=put_volume,
            bid_quotes_ce=bid_ce,
            ask_quotes_ce=ask_ce,
            bid_quotes_pe=bid_pe,
            ask_quotes_pe=ask_pe,
            days_to_expiry=max(T * 365.0, 1.0),
            market_state=market_state,
            zero_gamma_strike=zero_gamma_strike,
            total_gex=total_gex,
        )

        results: List[Tuple[str, float, Omega2ScanResult]] = []
        for strike in strikes:
            ce_market = market_ce_map.get(strike)
            if ce_market and ce_market > 0.0:
                result = self.price_option(
                    spot=spot,
                    strike=strike,
                    T=T,
                    option_type="CE",
                    market_price=ce_market,
                    r=r,
                    q=q,
                    india_vix=market_state.get("vix"),
                    bid=bid_ce.get(strike),
                    ask=ask_ce.get(strike),
                    volume_oi_ratio=voi_ce.get(strike),
                    call_oi_map=call_oi,
                    put_oi_map=put_oi,
                    call_iv_map=call_iv,
                    put_iv_map=put_iv,
                    call_volume_map=call_volume,
                    put_volume_map=put_volume,
                    bid_quotes_ce=bid_ce,
                    ask_quotes_ce=ask_ce,
                    bid_quotes_pe=bid_pe,
                    ask_quotes_pe=ask_pe,
                    zero_gamma_strike=zero_gamma_strike,
                    total_gex=total_gex,
                    market_state=market_state,
                    returns_30d=returns_30d,
                    days_to_rbi=days_to_rbi,
                    days_to_fed=days_to_fed,
                    execution_context=execution_context,
                    actionability_penalty=actionability_penalty,
                )
                results.append(("CE", float(strike), result))

            pe_market = market_pe_map.get(strike)
            if pe_market and pe_market > 0.0:
                result = self.price_option(
                    spot=spot,
                    strike=strike,
                    T=T,
                    option_type="PE",
                    market_price=pe_market,
                    r=r,
                    q=q,
                    india_vix=market_state.get("vix"),
                    bid=bid_pe.get(strike),
                    ask=ask_pe.get(strike),
                    volume_oi_ratio=voi_pe.get(strike),
                    call_oi_map=call_oi,
                    put_oi_map=put_oi,
                    call_iv_map=call_iv,
                    put_iv_map=put_iv,
                    call_volume_map=call_volume,
                    put_volume_map=put_volume,
                    bid_quotes_ce=bid_ce,
                    ask_quotes_ce=ask_ce,
                    bid_quotes_pe=bid_pe,
                    ask_quotes_pe=ask_pe,
                    zero_gamma_strike=zero_gamma_strike,
                    total_gex=total_gex,
                    market_state=market_state,
                    returns_30d=returns_30d,
                    days_to_rbi=days_to_rbi,
                    days_to_fed=days_to_fed,
                    execution_context=execution_context,
                    actionability_penalty=actionability_penalty,
                )
                results.append(("PE", float(strike), result))

        results.sort(
            key=lambda item: (
                0 if item[2].signal == "HOLD" else 1,
                _safe_int(item[2].conviction_score, 0),
                _safe_float(item[2].expected_edge_pct, 0.0),
                abs(_safe_float(item[2].mispricing_pct, 0.0)),
            ),
            reverse=True,
        )
        self._last_scan_results = list(results)
        self._last_action_matrix = self.execution_engine.build_action_matrix(results, execution_context=execution_context)
        return results

    def get_last_action_matrix(self) -> List[Omega2ActionMatrixRow]:
        return list(self._last_action_matrix)

    def get_last_scan_results(self) -> List[Tuple[str, float, Omega2ScanResult]]:
        return list(self._last_scan_results)

    def get_last_chain_context(self) -> Dict[str, Any]:
        return dict(self._last_chain_context)

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "OMEGA 2.0",
            "mode": "advisory_parallel",
            "lot_size": int(self.lot_size),
            "last_actionable": len(self._last_action_matrix),
        }
