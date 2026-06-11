import math

import numpy as np
import pytest
from scipy.stats import norm

from app_index_utils import (
    profile_default_q,
    resolve_runtime_index_profile,
    round_to_profile_strike_step,
)
from india_vix_synth import _calculate_variance
from index_profile_calibration import calibrate_profile
from index_profiles import get_index_profile, profile_symbol_from_instrument_key, resolve_index_profile
from nirv_model import NIRVModel
from omega_model import EfficiencyHunter, FeatureFactory, OMEGAModel


def _bs_price(spot, strike, T, r, q, sigma, option_type):
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "CE":
        return spot * math.exp(-q * T) * norm.cdf(d1) - strike * math.exp(-r * T) * norm.cdf(d2)
    return strike * math.exp(-r * T) * norm.cdf(-d2) - spot * math.exp(-q * T) * norm.cdf(-d1)


def test_profile_resolution_supports_bse_aliases_and_instrument_keys():
    assert profile_symbol_from_instrument_key("BSE_INDEX|SENSEX") == "SENSEX"
    assert profile_symbol_from_instrument_key("BSE_INDEX|BANKEX") == "BANKEX"
    assert resolve_index_profile(underlying="Nifty Midcap Select").symbol == "MIDCPNIFTY"
    assert resolve_runtime_index_profile(instrument_key="BSE_INDEX|SENSEX").symbol == "SENSEX"


def test_nirv_consumes_profile_specific_lot_size_and_feature_centers():
    sensex = get_index_profile("SENSEX")
    nirv = NIRVModel(index_profile=sensex)

    features = nirv.feature_engine.compute_features(
        india_vix=sensex.vix_mean,
        fii_net_flow=0.0,
        dii_net_flow=0.0,
        days_to_expiry=7,
        days_to_rbi=10,
        pcr_oi=sensex.pcr_equilibrium,
    )

    assert nirv.lot_size == sensex.lot_size
    assert nirv.regime_detector.vix_mean == pytest.approx(sensex.vix_mean)
    assert features["vix_z"] == pytest.approx(0.0)
    assert features["pcr_deviation"] == pytest.approx(0.0)


def test_omega_feature_factory_and_parity_hunter_use_profile_defaults():
    sensex = get_index_profile("SENSEX")
    features = FeatureFactory.extract({
        "spot": sensex.spot_fallback,
        "strike": sensex.spot_fallback,
        "T": 30 / 365.0,
        "iv": 0.18,
        "hv_30d": 0.16,
        "vix": sensex.vix_mean,
        "market_price": 1200.0,
        "fii_net_flow": sensex.flow_normalizer,
        "dii_net_flow": 0.0,
        "pcr_oi": sensex.pcr_equilibrium,
        "index_profile": sensex,
        "underlying": sensex.symbol,
        "instrument_key": sensex.instrument_key,
    })

    assert features["fii_norm"] == pytest.approx(1.0)
    assert features["pcr_deviation"] == pytest.approx(0.0)

    hunter = EfficiencyHunter(index_profile=sensex)
    T = 30 / 365.0
    r = 0.065
    theoretical = sensex.spot_fallback * math.exp(-sensex.default_q * T) - sensex.spot_fallback * math.exp(-r * T)
    ce_price = 1200.0
    pe_price = ce_price - theoretical
    score = hunter.score(
        {
            "moneyness": 1.0,
            "time_to_expiry": T,
            "iv": 0.18,
            "vix": sensex.vix_mean / 100.0,
            "nirv_mispricing": 0.0,
            "profile_symbol": sensex.symbol,
        },
        ce_price=ce_price,
        pe_price=pe_price,
        market_spot=None,
        index_profile=sensex,
    )

    assert score["parity_violation"] < 1e-3


def test_omega_namespaces_tracker_state_per_index(tmp_path):
    omega = OMEGAModel(data_dir=str(tmp_path))

    omega.set_index_profile(underlying="NIFTY")
    omega.tracker.record("NIFTY_1", {}, {"signal": "HOLD", "fair_value": 1.0, "market_price": 1.0, "mispricing": 0.0})
    nifty_dir = omega.data_dir

    omega.set_index_profile(underlying="SENSEX")
    assert omega.data_dir != nifty_dir
    assert omega.data_dir.endswith("SENSEX")
    assert omega.get_status()["current_profile"] == "SENSEX"
    assert omega.tracker.predictions == []

    omega.tracker.record("SENSEX_1", {}, {"signal": "HOLD", "fair_value": 1.0, "market_price": 1.0, "mispricing": 0.0})
    omega.set_index_profile(underlying="NIFTY")
    ids = [p["id"] for p in omega.tracker.predictions]
    assert "NIFTY_1" in ids
    assert "SENSEX_1" not in ids


def test_synthetic_vix_quality_uses_non_nifty_strike_grid():
    sensex = get_index_profile("SENSEX")
    spot = 80000.0
    T = 30 / 365.0
    r = 0.065
    q = sensex.default_q
    sigma = 0.20
    options = []
    for strike in [79800, 79900, 80000, 80100, 80200]:
        options.append({"strike": strike, "option_type": "CE", "price": _bs_price(spot, strike, T, r, q, sigma, "CE")})
        options.append({"strike": strike, "option_type": "PE", "price": _bs_price(spot, strike, T, r, q, sigma, "PE")})

    vol, quality, forward = _calculate_variance(
        options,
        T,
        r,
        underlying="SENSEX",
        instrument_key=sensex.instrument_key,
    )

    assert np.isfinite(vol)
    assert np.isfinite(forward)
    assert quality > 0.9


def test_calibration_utility_produces_snapshot_fields():
    rng = np.random.default_rng(7)
    snapshot = calibrate_profile(
        "BANKNIFTY",
        returns=rng.normal(0.0004, 0.015, 252),
        vix_series=rng.normal(18.0, 4.0, 120),
        pcr_series=rng.normal(1.18, 0.08, 120),
        fii_flows=rng.normal(0.0, 2500.0, 120),
        dii_flows=rng.normal(0.0, 1800.0, 120),
        iv_series=rng.normal(0.22, 0.03, 120),
    )

    assert snapshot["pcr_equilibrium"] == pytest.approx(1.18, abs=0.05)
    assert snapshot["flow_normalizer"] > 0
    assert snapshot["vix_mean"] > 0
    assert "Bull-Low Vol" in snapshot["regime_params"]
    assert "Sideways" in snapshot["svi_params"]


def test_app_index_helpers_round_and_default_q():
    bankex = get_index_profile("BANKEX")
    assert round_to_profile_strike_step(62123.0, bankex) == 62100
    assert profile_default_q(bankex) == pytest.approx(bankex.default_q)
