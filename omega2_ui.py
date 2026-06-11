from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from omega2_model import Omega2Model
from omega2_types import Omega2ActionMatrixRow, Omega2ScanResult, Omega2TabState
from paper_trade_ui import normalize_omega2_scan_rows, render_scan_trade_workspace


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


def _coerce_vol(value: Any, default: float = 0.15) -> float:
    vol = _safe_float(value, default)
    if vol <= 0.0:
        vol = default
    if vol > 3.0:
        vol /= 100.0
    return float(np.clip(vol, 0.02, 3.0))


def _set_session_defaults() -> None:
    defaults = {
        "omega2_auto_data": {},
        "omega2_auto_report": {},
        "omega2_result": None,
        "omega2_scan_results": [],
        "omega2_action_matrix": [],
        "omega2_scan_reason": "",
        "omega2_scan_ran": False,
        "omega2_live_overlay_results": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _build_chain_maps(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[float, float]]:
    maps = {
        "call_oi_map": {},
        "put_oi_map": {},
        "call_iv_map": {},
        "put_iv_map": {},
        "call_volume_map": {},
        "put_volume_map": {},
    }
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        strike = _safe_float(row.get("strike_price"), np.nan)
        if not np.isfinite(strike):
            continue
        ce = row.get("call_options", {}) if isinstance(row.get("call_options"), dict) else {}
        pe = row.get("put_options", {}) if isinstance(row.get("put_options"), dict) else {}
        ce_md = ce.get("market_data", {}) if isinstance(ce.get("market_data"), dict) else {}
        pe_md = pe.get("market_data", {}) if isinstance(pe.get("market_data"), dict) else {}
        ce_g = ce.get("option_greeks", {}) if isinstance(ce.get("option_greeks"), dict) else {}
        pe_g = pe.get("option_greeks", {}) if isinstance(pe.get("option_greeks"), dict) else {}

        ce_iv = _safe_float(ce_g.get("iv"), 0.0)
        pe_iv = _safe_float(pe_g.get("iv"), 0.0)
        if ce_iv > 1.0:
            ce_iv /= 100.0
        if pe_iv > 1.0:
            pe_iv /= 100.0

        maps["call_oi_map"][float(strike)] = _safe_float(ce_md.get("oi"), 0.0)
        maps["put_oi_map"][float(strike)] = _safe_float(pe_md.get("oi"), 0.0)
        maps["call_iv_map"][float(strike)] = _coerce_vol(ce_iv, 0.15)
        maps["put_iv_map"][float(strike)] = _coerce_vol(pe_iv, 0.15)
        maps["call_volume_map"][float(strike)] = _safe_float(ce_md.get("volume"), 0.0)
        maps["put_volume_map"][float(strike)] = _safe_float(pe_md.get("volume"), 0.0)
    return maps


def _build_market_state(auto_data: Dict[str, Any], spot: float, vix_decimal: float) -> Dict[str, Any]:
    return {
        "spot": float(spot),
        "vix": float(vix_decimal),
        "atm_iv": float(vix_decimal),
        "vix_term_slope": _safe_float(auto_data.get("vix_term_slope"), 0.0),
        "fii_net_flow": _safe_float(auto_data.get("fii_net_flow"), 0.0),
        "dii_net_flow": _safe_float(auto_data.get("dii_net_flow"), 0.0),
        "pcr_oi": _safe_float(auto_data.get("pcr_oi"), 1.0),
        "news_sentiment": _safe_float(auto_data.get("news_sentiment"), 0.0),
        "regime": str(auto_data.get("regime", "Unknown")),
    }


def _result_metrics(result: Omega2ScanResult) -> None:
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Action", result.action)
    with m2:
        st.metric("Conviction", f"{int(result.conviction_score)}/100")
    with m3:
        st.metric("Expected Edge", f"{float(result.expected_edge_pct):+.2f}%")
    with m4:
        st.metric("Dealer Regime", result.dealer_gamma_regime)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Fair Value", f"₹{float(result.fair_value):.2f}")
    with c2:
        st.metric("Market", f"₹{float(result.market_price):.2f}")
    with c3:
        st.metric("Observed IV", f"{float(result.observed_iv or 0.0) * 100:.2f}%")
    with c4:
        st.metric("Expected IV", f"{float(result.expected_iv or 0.0) * 100:.2f}%")

    st.info(result.why)
    if result.actionability_reasons:
        st.caption(" | ".join(result.actionability_reasons))


def _action_matrix_dataframe(rows: Sequence[Any]) -> pd.DataFrame:
    normalized: List[Dict[str, Any]] = []
    for row in rows or []:
        if isinstance(row, Omega2ActionMatrixRow):
            normalized.append(row.to_dict())
        elif isinstance(row, dict):
            normalized.append(dict(row))
    return pd.DataFrame(normalized)


def _render_action_matrix(rows: Sequence[Any], title: str = "Action Matrix") -> None:
    st.markdown(f"#### {title}")
    df = _action_matrix_dataframe(rows)
    if df.empty:
        st.info("No actionable contracts right now. OMEGA 2.0 is abstaining.")
        return

    top_rows = df.head(3).to_dict("records")
    cards = st.columns(min(len(top_rows), 3))
    for idx, row in enumerate(top_rows):
        with cards[idx]:
            st.markdown(
                (
                    "<div style='padding:14px;border:1px solid rgba(49,130,206,0.22);"
                    "border-radius:14px;background:linear-gradient(135deg, rgba(10,35,66,0.05), rgba(49,130,206,0.11));'>"
                    f"<div style='font-size:0.9rem;color:#4a5568;'>{row.get('Contract','')}</div>"
                    f"<div style='font-size:1.2rem;font-weight:700;margin-top:4px;'>{row.get('Action','')}</div>"
                    f"<div style='margin-top:6px;'>Conviction {int(row.get('Conviction Score', 0))}/100</div>"
                    f"<div>Edge {float(row.get('Expected Edge', 0.0)):+.2f}%</div>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Expected Edge": st.column_config.NumberColumn(format="%+.2f%%"),
            "Fair Value": st.column_config.NumberColumn(format="₹%.2f"),
            "Market": st.column_config.NumberColumn(format="₹%.2f"),
            "Conviction Score": st.column_config.ProgressColumn(min_value=0, max_value=100),
        },
    )


def _scan_results_dataframe(results: Sequence[Tuple[str, float, Omega2ScanResult]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for option_type, strike, result in results or []:
        rows.append(
            {
                "Type": option_type,
                "Strike": int(round(_safe_float(strike, 0.0))),
                "Action": result.action,
                "Signal": result.signal,
                "Conviction": int(result.conviction_score),
                "Expected Edge": float(result.expected_edge_pct),
                "Fair Value": float(result.fair_value),
                "Market": float(result.market_price),
                "Observed IV": float(result.observed_iv or 0.0) * 100.0,
                "Expected IV": float(result.expected_iv or 0.0) * 100.0,
                "Regime": result.dealer_gamma_regime,
                "Why": result.why,
            }
        )
    return pd.DataFrame(rows)


def _overlay_dataframe(results: Sequence[Tuple[str, float, Omega2ScanResult]], spot: float) -> pd.DataFrame:
    by_strike: Dict[int, Dict[str, Any]] = {}
    for option_type, strike, result in results or []:
        strike_i = int(round(_safe_float(strike, 0.0)))
        row = by_strike.setdefault(
            strike_i,
            {
                "Strike": strike_i,
                "Distance %": ((strike_i - float(spot)) / max(float(spot), 1e-8)) * 100.0 if spot > 0 else 0.0,
                "CE Action": "HOLD / NO EDGE",
                "CE Edge": 0.0,
                "CE Conviction": 0,
                "PE Action": "HOLD / NO EDGE",
                "PE Edge": 0.0,
                "PE Conviction": 0,
            },
        )
        side = "CE" if str(option_type).upper() == "CE" else "PE"
        row[f"{side} Action"] = result.action
        row[f"{side} Edge"] = float(result.expected_edge_pct)
        row[f"{side} Conviction"] = int(result.conviction_score)

    df = pd.DataFrame(sorted(by_strike.values(), key=lambda item: item["Strike"]))
    return df


def _current_chain_context(auto_data: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    expiry = str(auto_data.get("expiry") or st.session_state.get("selected_expiry") or "").strip() or None
    instrument = str(auto_data.get("instrument_key") or st.session_state.get("instrument_key") or "").strip() or None
    return expiry, instrument


def _run_auto_fetch(model: Omega2Model, helpers: Dict[str, Any]) -> None:
    universe = (helpers.get("nse_universe") or {}).get("indices", {})
    underlying_choices = list(universe.keys()) + ["Custom"]
    current_underlying = st.session_state.get("omega2_af_underlying", underlying_choices[0] if underlying_choices else "Custom")
    if current_underlying not in underlying_choices:
        current_underlying = underlying_choices[0] if underlying_choices else "Custom"

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        selected_underlying = st.selectbox(
            "Underlying",
            underlying_choices,
            index=underlying_choices.index(current_underlying) if underlying_choices else 0,
            key="omega2_af_underlying",
        )
    with col2:
        strike_input = st.number_input("Strike", min_value=0, step=50, value=int(st.session_state.get("omega2_af_strike", 0)), key="omega2_af_strike")
    with col3:
        option_type_label = st.selectbox("Type", ["CE (Call)", "PE (Put)"], key="omega2_af_type")

    if not st.button("Run OMEGA 2.0 Auto Fetch", type="primary", key="omega2_auto_btn", use_container_width=True):
        return

    if helpers["blocked_by_safety_controls"]("OMEGA 2.0 auto fetch"):
        st.session_state["omega2_scan_reason"] = "blocked_by_safety"
        return

    auto_fetcher_cls = helpers.get("auto_fetcher_cls")
    if auto_fetcher_cls is None:
        st.error("OmegaAutoFetcher is unavailable in this runtime.")
        return

    progress = st.progress(0, text="Initialising OMEGA 2.0...")
    status = st.empty()

    def update(message: str, pct: int) -> None:
        status.caption(f"⏳ {message}")
        progress.progress(max(min(pct, 100), 0) / 100.0, text=message)

    try:
        if selected_underlying != "Custom":
            config = universe.get(selected_underlying, {})
            instrument_key = config.get("instrument_key", "NSE_INDEX|Nifty 50")
            underlying_symbol = config.get("symbol", "NIFTY")
            lot_size = int(config.get("lot_size", 65) or 65)
        else:
            instrument_key = str(st.session_state.get("instrument_key") or "NSE_INDEX|Nifty 50")
            underlying_symbol = "NIFTY"
            lot_size = 65

        model.lot_size = int(max(lot_size, 1))
        model.execution_engine.lot_size = int(max(lot_size, 1))

        fetcher = auto_fetcher_cls()
        expiry = st.session_state.get("selected_expiry")

        update("Phase 1/4: Upstox market data", 10)
        fetcher.fetch_upstox_data(instrument_key, expiry=expiry, progress_cb=lambda msg: update(msg, 25))
        update("Phase 2/4: Global macro inputs", 40)
        fetcher.fetch_global_data(progress_cb=lambda msg: update(msg, 50))
        update("Phase 3/4: AI intelligence", 65)
        fetcher.fetch_ai_intelligence(underlying_symbol, progress_cb=lambda msg: update(msg, 75))
        update("Phase 4/4: Seasonal context", 85)
        fetcher.compute_seasonal(progress_cb=lambda msg: update(msg, 90))

        data = dict(fetcher.data or {})
        report = dict(fetcher.report or {})
        st.session_state["omega2_auto_data"] = data
        st.session_state["omega2_auto_report"] = report

        chain_rows = data.get("option_chain") if isinstance(data.get("option_chain"), list) else []
        if not chain_rows:
            st.warning("Auto fetch completed, but no option chain was returned.")
            progress.progress(1.0, text="Completed with missing chain")
            return

        spot = _safe_float(data.get("spot_price"), 0.0)
        if spot <= 0.0:
            spot = _safe_float(helpers["extract_chain_spot"](chain_rows), 0.0)
        if spot <= 0.0:
            st.error("Could not resolve spot price from fetched chain.")
            progress.progress(1.0, text="Completed with missing spot")
            return

        strike = _safe_float(strike_input, 0.0)
        if strike <= 0.0:
            strike = float(round(spot / 50.0) * 50.0)
        option_type = "CE" if "CE" in option_type_label else "PE"
        contract = helpers["extract_chain_contract"](chain_rows, strike, option_type)
        if not contract:
            st.warning("Selected contract was not found in the fetched chain. Using ATM fallback if available.")
            strikes_available = sorted([_safe_float(item.get("strike_price"), np.nan) for item in chain_rows if np.isfinite(_safe_float(item.get("strike_price"), np.nan))])
            if strikes_available:
                strike = float(min(strikes_available, key=lambda item: abs(item - strike)))
                contract = helpers["extract_chain_contract"](chain_rows, strike, option_type)
        if not contract or _safe_float(contract.get("ltp"), 0.0) <= 0.0:
            st.error("No executable market price was found for the chosen contract.")
            progress.progress(1.0, text="Completed with missing contract")
            return

        maps = _build_chain_maps(chain_rows)
        prices = helpers["extract_market_price_maps"](chain_rows, scan_strikes=None, spot=spot)
        expiry_value = data.get("expiry")
        dte = helpers["dte_from_expiry"](expiry_value) or 7
        vix_level = _safe_float(data.get("india_vix"), 14.0)
        vix_decimal = vix_level / 100.0 if vix_level > 3.0 else vix_level
        market_state = _build_market_state(data, spot, vix_decimal)
        returns_30d = data.get("returns_30d")

        update("Running OMEGA 2.0 advisory engine", 96)
        result = model.price_option(
            spot=spot,
            strike=strike,
            T=max(float(dte) / 365.0, 1.0 / 365.0),
            option_type=option_type,
            market_price=_safe_float(contract.get("ltp"), 0.0),
            bid=_safe_float(contract.get("bid"), 0.0) or None,
            ask=_safe_float(contract.get("ask"), 0.0) or None,
            volume_oi_ratio=(_safe_float(contract.get("volume"), 0.0) / max(_safe_float(contract.get("open_interest"), 0.0), 1.0)),
            call_oi_map=maps["call_oi_map"],
            put_oi_map=maps["put_oi_map"],
            call_iv_map=maps["call_iv_map"],
            put_iv_map=maps["put_iv_map"],
            call_volume_map=maps["call_volume_map"],
            put_volume_map=maps["put_volume_map"],
            bid_quotes_ce=prices["market_ce_bid"],
            ask_quotes_ce=prices["market_ce_ask"],
            bid_quotes_pe=prices["market_pe_bid"],
            ask_quotes_pe=prices["market_pe_ask"],
            zero_gamma_strike=st.session_state.get("zero_gamma_strike"),
            market_state=market_state,
            returns_30d=returns_30d,
            days_to_rbi=_safe_float(data.get("days_to_rbi"), 30.0),
            days_to_fed=_safe_float(data.get("days_to_fed"), 30.0),
        )
        st.session_state["omega2_result"] = result
        progress.progress(1.0, text="OMEGA 2.0 complete")
        st.rerun()
    except Exception as exc:
        st.error(f"OMEGA 2.0 auto fetch failed: {exc}")


def _render_live_chain_overlay(model: Omega2Model, helpers: Dict[str, Any], state: Omega2TabState) -> None:
    st.caption("Dealer-aware overlay for the current canonical option-chain snapshot. This does not touch OMEGA 1.0 state.")

    expiry, instrument = _current_chain_context(state.auto_data)
    if not expiry:
        st.info("Select or fetch an expiry to build the OMEGA 2.0 chain overlay.")
        return

    overlay_cols = st.columns([1, 1, 1])
    with overlay_cols[0]:
        overlay_window = st.slider("Visible strikes each side", min_value=4, max_value=20, value=8, key="omega2_overlay_window")
    with overlay_cols[1]:
        overlay_profile = st.selectbox("Overlay profile", ["focused", "wide_guarded"], key="omega2_overlay_profile")
    with overlay_cols[2]:
        run_overlay = st.button("Refresh Overlay", key="omega2_overlay_btn", use_container_width=True)

    if run_overlay:
        rows, ctx, error = helpers["get_chain_snapshot_for_scan"](expiry, instrument)
        if error:
            st.session_state["omega2_scan_reason"] = "overlay_error"
            st.warning(error)
        else:
            spot = _safe_float(helpers["extract_chain_spot"](rows), 0.0)
            scan_strikes = helpers["derive_scan_strikes"](
                rows,
                spot,
                scan_range_profile=overlay_profile,
                focused_steps=overlay_window,
            )
            prices = helpers["extract_market_price_maps"](rows, scan_strikes=scan_strikes, spot=spot)
            maps = _build_chain_maps(rows)
            auto_data = state.auto_data
            vix_level = _safe_float(auto_data.get("india_vix"), 14.0)
            vix_decimal = vix_level / 100.0 if vix_level > 3.0 else vix_level
            market_state = _build_market_state(auto_data, spot, vix_decimal)
            results = model.scan_chain(
                spot=spot,
                T=max(float(helpers["dte_from_expiry"](expiry) or 7) / 365.0, 1.0 / 365.0),
                market_ce=prices["market_ce"],
                market_pe=prices["market_pe"],
                call_oi_map=maps["call_oi_map"],
                put_oi_map=maps["put_oi_map"],
                call_iv_map=maps["call_iv_map"],
                put_iv_map=maps["put_iv_map"],
                call_volume_map=maps["call_volume_map"],
                put_volume_map=maps["put_volume_map"],
                bid_quotes_ce=prices["market_ce_bid"],
                ask_quotes_ce=prices["market_ce_ask"],
                volume_oi_ratio_ce=prices["market_ce_voi"],
                bid_quotes_pe=prices["market_pe_bid"],
                ask_quotes_pe=prices["market_pe_ask"],
                volume_oi_ratio_pe=prices["market_pe_voi"],
                zero_gamma_strike=st.session_state.get("zero_gamma_strike"),
                market_state=market_state,
                returns_30d=auto_data.get("returns_30d"),
                days_to_rbi=_safe_float(auto_data.get("days_to_rbi"), 30.0),
                days_to_fed=_safe_float(auto_data.get("days_to_fed"), 30.0),
                scan_strikes=scan_strikes,
            )
            st.session_state["omega2_live_overlay_results"] = results
            st.session_state["omega2_action_matrix"] = model.get_last_action_matrix()

    overlay_results = st.session_state.get("omega2_live_overlay_results") or []
    if not overlay_results:
        st.info("Run the overlay once to populate dealer-aware strike recommendations.")
        return

    rows, _, _ = helpers["get_chain_snapshot_for_scan"](expiry, instrument)
    spot = _safe_float(helpers["extract_chain_spot"](rows or []), 0.0)
    overlay_df = _overlay_dataframe(overlay_results, spot)
    st.dataframe(
        overlay_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Distance %": st.column_config.NumberColumn(format="%+.2f%%"),
            "CE Edge": st.column_config.NumberColumn(format="%+.2f%%"),
            "PE Edge": st.column_config.NumberColumn(format="%+.2f%%"),
            "CE Conviction": st.column_config.ProgressColumn(min_value=0, max_value=100),
            "PE Conviction": st.column_config.ProgressColumn(min_value=0, max_value=100),
        },
    )


def _render_chain_scanner(model: Omega2Model, helpers: Dict[str, Any], state: Omega2TabState) -> None:
    st.caption("Runs the isolated OMEGA 2.0 assistant across the selected expiry and produces an Action Matrix.")

    expiry, instrument = _current_chain_context(state.auto_data)
    sc1, sc2, sc3, sc4 = st.columns([1.2, 1.2, 1, 1])
    with sc1:
        profile = st.selectbox("Scan profile", ["focused", "wide_guarded", "all_strikes"], key="omega2_scan_profile")
    with sc2:
        include_deep_otm = st.toggle("Include deep OTM", value=False, key="omega2_scan_deep_otm")
    with sc3:
        min_moneyness = st.number_input("Min K/S", value=0.75, min_value=0.50, max_value=1.49, step=0.01, key="omega2_scan_min_m")
    with sc4:
        max_moneyness = st.number_input("Max K/S", value=1.25, min_value=0.51, max_value=1.50, step=0.01, key="omega2_scan_max_m")

    run_scan = st.button("Run OMEGA 2.0 Chain Scan", key="omega2_scan_btn", use_container_width=True)
    if run_scan:
        st.session_state["omega2_scan_ran"] = True
        if helpers["blocked_by_safety_controls"]("OMEGA 2.0 chain scan"):
            st.session_state["omega2_scan_reason"] = "blocked_by_safety"
            return
        if not expiry:
            st.session_state["omega2_scan_reason"] = "no_selected_expiry"
            st.warning("No expiry selected. Fetch or choose an expiry first.")
            return

        rows, ctx, error = helpers["get_chain_snapshot_for_scan"](expiry, instrument)
        if error:
            st.session_state["omega2_scan_reason"] = "snapshot_error"
            st.warning(error)
            return

        resolved_profile = helpers["resolve_scan_profile"](profile, include_deep_otm=include_deep_otm)
        if resolved_profile == "all_strikes":
            lower, upper = None, None
        else:
            lower, upper = helpers["resolve_moneyness_bounds"](
                resolved_profile,
                min_moneyness=min_moneyness,
                max_moneyness=max_moneyness,
            )
        spot = _safe_float(helpers["extract_chain_spot"](rows), 0.0)
        scan_strikes = helpers["derive_scan_strikes"](
            rows,
            spot,
            scan_range_profile=resolved_profile,
            min_moneyness=lower,
            max_moneyness=upper,
        )
        if not scan_strikes:
            st.session_state["omega2_scan_reason"] = "no_strikes_in_profile"
            st.warning("No strikes matched the selected scan profile.")
            return

        max_spread_pct, min_voi, min_liq = helpers["scan_guardrails_for_profile"](resolved_profile)
        prices = helpers["extract_market_price_maps"](
            rows,
            scan_strikes=scan_strikes,
            max_spread_pct=max_spread_pct,
            min_voi=min_voi,
            min_liquidity_score=min_liq,
            spot=spot,
        )
        maps = _build_chain_maps(rows)
        auto_data = state.auto_data
        vix_level = _safe_float(auto_data.get("india_vix"), 14.0)
        vix_decimal = vix_level / 100.0 if vix_level > 3.0 else vix_level
        market_state = _build_market_state(auto_data, spot, vix_decimal)
        results = model.scan_chain(
            spot=spot,
            T=max(float(helpers["dte_from_expiry"](expiry) or 7) / 365.0, 1.0 / 365.0),
            market_ce=prices["market_ce"],
            market_pe=prices["market_pe"],
            call_oi_map=maps["call_oi_map"],
            put_oi_map=maps["put_oi_map"],
            call_iv_map=maps["call_iv_map"],
            put_iv_map=maps["put_iv_map"],
            call_volume_map=maps["call_volume_map"],
            put_volume_map=maps["put_volume_map"],
            bid_quotes_ce=prices["market_ce_bid"],
            ask_quotes_ce=prices["market_ce_ask"],
            volume_oi_ratio_ce=prices["market_ce_voi"],
            bid_quotes_pe=prices["market_pe_bid"],
            ask_quotes_pe=prices["market_pe_ask"],
            volume_oi_ratio_pe=prices["market_pe_voi"],
            zero_gamma_strike=st.session_state.get("zero_gamma_strike"),
            market_state=market_state,
            returns_30d=auto_data.get("returns_30d"),
            days_to_rbi=_safe_float(auto_data.get("days_to_rbi"), 30.0),
            days_to_fed=_safe_float(auto_data.get("days_to_fed"), 30.0),
            scan_strikes=scan_strikes,
        )
        st.session_state["omega2_scan_results"] = results
        st.session_state["omega2_action_matrix"] = model.get_last_action_matrix()
        st.session_state["omega2_scan_reason"] = "ok"

    if not st.session_state.get("omega2_scan_ran", False):
        return

    scan_results = st.session_state.get("omega2_scan_results") or []
    actionable = [item for item in scan_results if item[2].signal != "HOLD"]
    s1, s2, s3 = st.columns(3)
    with s1:
        st.metric("Evaluated", len(scan_results))
    with s2:
        st.metric("Actionable", len(actionable))
    with s3:
        top_edge = max([float(item[2].expected_edge_pct) for item in actionable], default=0.0)
        st.metric("Top Edge", f"{top_edge:+.2f}%")

    _render_action_matrix(st.session_state.get("omega2_action_matrix") or [], title="Chain Scan Action Matrix")

    details_df = _scan_results_dataframe(scan_results)
    if not details_df.empty:
        st.markdown("#### Scan Details")
        st.dataframe(
            details_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Expected Edge": st.column_config.NumberColumn(format="%+.2f%%"),
                "Fair Value": st.column_config.NumberColumn(format="₹%.2f"),
                "Market": st.column_config.NumberColumn(format="₹%.2f"),
                "Observed IV": st.column_config.NumberColumn(format="%.2f%%"),
                "Expected IV": st.column_config.NumberColumn(format="%.2f%%"),
                "Conviction": st.column_config.ProgressColumn(min_value=0, max_value=100),
            },
        )
        portfolio = st.session_state.get("paper_portfolio")
        if portfolio is not None:
            st.markdown("---")
            st.markdown("#### Brokerage-Style Paper Order Entry")
            trade_rows = normalize_omega2_scan_rows(
                scan_results,
                underlying=str(st.session_state.get("underlying_name") or "Nifty 50"),
                instrument_key=str(instrument or st.session_state.get("instrument_key") or ""),
                expiry=str(expiry or st.session_state.get("selected_expiry") or ""),
                lot_size=int(getattr(model, "lot_size", st.session_state.get("lot_size", 65)) or 65),
                source_scan="OMEGA 2.0 Chain Scan",
            )
            for row in trade_rows:
                row["spot_price"] = _safe_float(state.auto_data.get("spot_price"), 0.0)
            quote_getter = helpers.get("quote_snapshot_getter")
            submitted = render_scan_trade_workspace(
                scan_rows=trade_rows,
                portfolio=portfolio,
                scan_key="omega2_chain_scan",
                quote_snapshot_getter=(
                    (lambda contract: quote_getter(contract, contract.get("market_price")))
                    if callable(quote_getter)
                    else None
                ),
            )
            if submitted:
                st.rerun()


def _render_manual_evaluator(model: Omega2Model, helpers: Dict[str, Any], state: Omega2TabState) -> None:
    st.caption("Run a fully isolated single-contract evaluation without touching the OMEGA/NIRV model stack.")

    auto_data = state.auto_data
    default_spot = _safe_float(auto_data.get("spot_price"), 23500.0)
    default_vix = _safe_float(auto_data.get("india_vix"), 14.0)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        spot = st.number_input("Spot", value=float(default_spot), key="omega2_manual_spot")
        strike = st.number_input("Strike", value=float(round(default_spot / 50.0) * 50.0), key="omega2_manual_strike")
    with m2:
        market_price = st.number_input("Market Price", value=150.0, key="omega2_manual_market")
        observed_iv_pct = st.number_input("Observed IV %", value=float(default_vix), key="omega2_manual_iv")
    with m3:
        dte = st.number_input("DTE", min_value=1, value=int(helpers["dte_from_expiry"](auto_data.get("expiry")) or 7), key="omega2_manual_dte")
        option_type = st.selectbox("Type", ["CE", "PE"], key="omega2_manual_type")
    with m4:
        bid = st.number_input("Bid", value=0.0, key="omega2_manual_bid")
        ask = st.number_input("Ask", value=0.0, key="omega2_manual_ask")
        open_interest = st.number_input("Open Interest", min_value=0, value=1000, key="omega2_manual_oi")
        volume = st.number_input("Volume", min_value=0, value=250, key="omega2_manual_vol")

    if not st.button("Run Manual OMEGA 2.0", key="omega2_manual_btn", use_container_width=True):
        return

    if helpers["blocked_by_safety_controls"]("OMEGA 2.0 manual run"):
        st.session_state["omega2_scan_reason"] = "blocked_by_safety"
        return

    manual_iv = _coerce_vol(observed_iv_pct / 100.0 if observed_iv_pct > 3.0 else observed_iv_pct, 0.15)
    call_iv_map = {float(strike): manual_iv} if option_type == "CE" else {}
    put_iv_map = {float(strike): manual_iv} if option_type == "PE" else {}
    call_oi_map = {float(strike): float(open_interest)} if option_type == "CE" else {}
    put_oi_map = {float(strike): float(open_interest)} if option_type == "PE" else {}
    call_volume_map = {float(strike): float(volume)} if option_type == "CE" else {}
    put_volume_map = {float(strike): float(volume)} if option_type == "PE" else {}
    bid_ce = {float(strike): float(bid)} if option_type == "CE" and bid > 0 else {}
    ask_ce = {float(strike): float(ask)} if option_type == "CE" and ask > 0 else {}
    bid_pe = {float(strike): float(bid)} if option_type == "PE" and bid > 0 else {}
    ask_pe = {float(strike): float(ask)} if option_type == "PE" and ask > 0 else {}
    auto_market_state = _build_market_state(auto_data, spot, manual_iv)

    result = model.price_option(
        spot=spot,
        strike=strike,
        T=max(float(dte) / 365.0, 1.0 / 365.0),
        option_type=option_type,
        market_price=market_price,
        bid=bid if bid > 0 else None,
        ask=ask if ask > 0 else None,
        volume_oi_ratio=float(volume) / max(float(open_interest), 1.0),
        call_oi_map=call_oi_map,
        put_oi_map=put_oi_map,
        call_iv_map=call_iv_map,
        put_iv_map=put_iv_map,
        call_volume_map=call_volume_map,
        put_volume_map=put_volume_map,
        bid_quotes_ce=bid_ce,
        ask_quotes_ce=ask_ce,
        bid_quotes_pe=bid_pe,
        ask_quotes_pe=ask_pe,
        zero_gamma_strike=st.session_state.get("zero_gamma_strike"),
        market_state=auto_market_state,
        returns_30d=auto_data.get("returns_30d"),
        days_to_rbi=_safe_float(auto_data.get("days_to_rbi"), 30.0),
        days_to_fed=_safe_float(auto_data.get("days_to_fed"), 30.0),
    )
    st.session_state["omega2_result"] = result


def render_omega2_tab(*, model: Omega2Model, helpers: Dict[str, Any]) -> None:
    _set_session_defaults()
    st.markdown("### OMEGA 2.0")
    st.caption("Parallel, advisory-only execution assistant. OMEGA 1.0 and NIRV stay untouched.")

    state = Omega2TabState.from_session(st.session_state)
    status = model.get_status()
    s1, s2, s3 = st.columns(3)
    with s1:
        st.metric("Mode", "Advisory / Parallel")
    with s2:
        st.metric("Last Actionable", int(status.get("last_actionable", 0)))
    with s3:
        st.metric("Lot Size", int(status.get("lot_size", 0)))

    st.markdown(
        """
        <div style="padding:14px 16px;border-radius:14px;border:1px solid rgba(43,108,176,0.18);
        background:linear-gradient(135deg, rgba(235,248,255,0.85), rgba(226,232,240,0.75));">
        <strong>Scope</strong><br>
        Stackelberg delta-gamma gate, boring-regime abstention, and an Action Matrix built as a clean parallel module.
        No OMEGA 1.0 classes are overridden, patched, or reused mutably.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("#### Auto Fetch And Run")
    _run_auto_fetch(model, helpers)

    auto_report = st.session_state.get("omega2_auto_report") or {}
    if auto_report:
        completeness = _safe_float(auto_report.get("completeness_pct"), 0.0)
        st.caption(
            f"Auto data completeness: {completeness:.1f}% | "
            f"Fetched {int(auto_report.get('fetched_count', len(auto_report.get('fetched', []))))} factors"
        )
        with st.expander("Auto Data Report", expanded=False):
            fetched = auto_report.get("fetched", []) or []
            failed = auto_report.get("failed", []) or []
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Fetched**")
                for item in fetched[:25]:
                    st.markdown(f"- {item}")
            with c2:
                st.markdown("**Failed / Unavailable**")
                for item in failed[:25]:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        st.markdown(f"- **{item[0]}**: {item[1]}")
                    else:
                        st.markdown(f"- {item}")

    if isinstance(st.session_state.get("omega2_result"), Omega2ScanResult):
        st.markdown("#### Latest Contract Decision")
        _result_metrics(st.session_state["omega2_result"])

    subtabs = st.tabs(["Live Chain Assistant", "Chain Scanner", "Manual Evaluator"])
    with subtabs[0]:
        _render_live_chain_overlay(model, helpers, Omega2TabState.from_session(st.session_state))
    with subtabs[1]:
        _render_chain_scanner(model, helpers, Omega2TabState.from_session(st.session_state))
    with subtabs[2]:
        _render_manual_evaluator(model, helpers, Omega2TabState.from_session(st.session_state))
