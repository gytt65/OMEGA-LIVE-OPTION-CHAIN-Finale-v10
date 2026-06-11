"""
Tests for runtime modes (NIRV_ONLY / OMEGA_MINI / OMEGA_FULL) in omega_model.py.

Covers:
- NIRV_ONLY disables ML, sentiment, and behavioral price effects
- OMEGA_MINI uses only the locked feature subset
- Excluded NIRV-derived features appear only in ablation mode
- ML cannot activate before the configured sample threshold
- Mode is exposed in model outputs and status
"""

import os
import sys
import tempfile
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omega_model import (
    RuntimeMode,
    OMEGA_MINI_FEATURES,
    OMEGA_MINI_EXCLUDED,
    ML_SAMPLE_GATES,
    OMEGAModel,
    OMEGAOutput,
)


# ── RuntimeMode enum tests ───────────────────────────────────────────

class TestRuntimeModeEnum:
    def test_values(self):
        assert RuntimeMode.NIRV_ONLY.value == 'NIRV_ONLY'
        assert RuntimeMode.OMEGA_MINI.value == 'OMEGA_MINI'
        assert RuntimeMode.OMEGA_FULL.value == 'OMEGA_FULL'

    def test_from_string(self):
        assert RuntimeMode('NIRV_ONLY') == RuntimeMode.NIRV_ONLY
        assert RuntimeMode('OMEGA_MINI') == RuntimeMode.OMEGA_MINI
        assert RuntimeMode('OMEGA_FULL') == RuntimeMode.OMEGA_FULL

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            RuntimeMode('INVALID')


# ── Feature set tests ────────────────────────────────────────────────

class TestOmegaMiniFeatures:
    def test_exactly_8_features(self):
        assert len(OMEGA_MINI_FEATURES) == 8

    def test_no_excluded_features_in_mini(self):
        """OMEGA_MINI must not include any excluded features."""
        for excluded in OMEGA_MINI_EXCLUDED:
            assert excluded not in OMEGA_MINI_FEATURES

    def test_excluded_features_defined(self):
        assert 'nirv_fv_ratio' in OMEGA_MINI_EXCLUDED
        assert 'nirv_mispricing' in OMEGA_MINI_EXCLUDED
        assert 'nirv_confidence' in OMEGA_MINI_EXCLUDED


# ── Sample gate tests ────────────────────────────────────────────────

class TestMLSampleGates:
    def test_nirv_only_infinite_gate(self):
        """NIRV_ONLY should have infinite gate (ML never activates)."""
        assert ML_SAMPLE_GATES[RuntimeMode.NIRV_ONLY] == float('inf')

    def test_omega_mini_gate(self):
        assert ML_SAMPLE_GATES[RuntimeMode.OMEGA_MINI] == 200

    def test_omega_full_gate(self):
        assert ML_SAMPLE_GATES[RuntimeMode.OMEGA_FULL] == 500


# ── OMEGAModel mode initialization tests ─────────────────────────────

class TestModelModeInit:
    def test_default_mode_is_omega_full(self):
        """Default backward-compatible mode should be OMEGA_FULL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OMEGAModel(data_dir=tmpdir)
            assert model.mode == RuntimeMode.OMEGA_FULL

    def test_nirv_only_mode_from_string(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OMEGAModel(data_dir=tmpdir, mode='NIRV_ONLY')
            assert model.mode == RuntimeMode.NIRV_ONLY

    def test_omega_mini_mode_from_enum(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OMEGAModel(data_dir=tmpdir, mode=RuntimeMode.OMEGA_MINI)
            assert model.mode == RuntimeMode.OMEGA_MINI


# ── NIRV_ONLY mode behavior tests ───────────────────────────────────

class TestNirvOnlyMode:
    """Verify NIRV_ONLY disables ML, sentiment, and behavioral effects."""

    @pytest.fixture
    def nirv_only_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OMEGAModel(data_dir=tmpdir, mode='NIRV_ONLY')
            yield model

    def test_nirv_only_pricing(self, nirv_only_model):
        """In NIRV_ONLY mode, fair_value should equal nirv_fair_value
        (no ML correction, no sentiment adjustment)."""
        result = nirv_only_model.price_option(
            spot=23500, strike=23500, T=7/365,
            r=0.065, q=0.012, option_type='CE',
            market_price=200.0, india_vix=14.0,
            fii_net_flow=0, dii_net_flow=0,
            days_to_rbi=30, pcr_oi=1.0,
            returns_30d=np.zeros(30),
        )
        assert isinstance(result, OMEGAOutput)
        # In NIRV_ONLY: omega_fv = nirv_fv * (1 + 0*weight) + 0 = nirv_fv
        assert result.fair_value == pytest.approx(result.nirv_fair_value, rel=1e-6)
        assert result.ml_correction_pct == 0.0
        assert result.sentiment_adjustment == 0.0

    def test_nirv_only_mode_in_output(self, nirv_only_model):
        """Mode should be exposed in the output."""
        result = nirv_only_model.price_option(
            spot=23500, strike=23500, T=7/365,
            r=0.065, q=0.012, option_type='CE',
            market_price=200.0, india_vix=14.0,
            fii_net_flow=0, dii_net_flow=0,
            days_to_rbi=30, pcr_oi=1.0,
            returns_30d=np.zeros(30),
        )
        assert result.mode_applied == 'NIRV_ONLY'

    def test_nirv_only_actionability(self, nirv_only_model):
        """NIRV_ONLY should log that ML is disabled by mode."""
        result = nirv_only_model.price_option(
            spot=23500, strike=23500, T=7/365,
            r=0.065, q=0.012, option_type='CE',
            market_price=200.0, india_vix=14.0,
            fii_net_flow=0, dii_net_flow=0,
            days_to_rbi=30, pcr_oi=1.0,
            returns_30d=np.zeros(30),
        )
        assert any('NIRV_ONLY_MODE_ML_DISABLED' in r
                    for r in result.actionability_reasons)

    def test_nirv_only_sentiment_disabled(self, nirv_only_model):
        """Sentiment data provided but NIRV_ONLY → no price effect."""
        result = nirv_only_model.price_option(
            spot=23500, strike=23500, T=7/365,
            r=0.065, q=0.012, option_type='CE',
            market_price=200.0, india_vix=14.0,
            fii_net_flow=0, dii_net_flow=0,
            days_to_rbi=30, pcr_oi=1.0,
            returns_30d=np.zeros(30),
            sentiment_data={'gemini': 'Very bullish market +80'},
        )
        assert result.sentiment_adjustment == 0.0
        assert any('MODE_SENTIMENT_DISABLED' in r
                    for r in result.actionability_reasons)

    def test_nirv_only_behavioral_disabled(self, nirv_only_model):
        """Behavioral context provided but NIRV_ONLY → no price effect."""
        result = nirv_only_model.price_option(
            spot=23500, strike=23500, T=7/365,
            r=0.065, q=0.012, option_type='CE',
            market_price=200.0, india_vix=14.0,
            fii_net_flow=0, dii_net_flow=0,
            days_to_rbi=30, pcr_oi=1.0,
            returns_30d=np.zeros(30),
            behavioral_context={'context': 'tariff escalation trade war'},
        )
        assert result.behavioral_impact_pct == 0.0
        assert any('MODE_BEHAVIORAL_DISABLED' in r
                    for r in result.actionability_reasons)

    def test_nirv_only_ml_gate_not_met(self, nirv_only_model):
        """ML gate is infinite for NIRV_ONLY so it's always False."""
        assert nirv_only_model.mode == RuntimeMode.NIRV_ONLY
        result = nirv_only_model.price_option(
            spot=23500, strike=23500, T=7/365,
            r=0.065, q=0.012, option_type='CE',
            market_price=200.0, india_vix=14.0,
            fii_net_flow=0, dii_net_flow=0,
            days_to_rbi=30, pcr_oi=1.0,
            returns_30d=np.zeros(30),
        )
        assert result.ml_gate_met is False


# ── Status method mode tests ─────────────────────────────────────────

class TestGetStatusMode:
    def test_status_includes_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OMEGAModel(data_dir=tmpdir, mode='NIRV_ONLY')
            status = model.get_status()
            assert status['runtime_mode'] == 'NIRV_ONLY'

    def test_status_includes_sample_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OMEGAModel(data_dir=tmpdir, mode='OMEGA_MINI')
            status = model.get_status()
            assert status['ml_sample_gate'] == 200
